# SPDX-License-Identifier: GPL-3.0-or-later

"""Material coordinates for a single bending quad sleeve."""

from dataclasses import dataclass

import numpy as np


def _rows(n, edges):
    """Walk in parallel from one rim. Require one unique successor per column.

    Two degree-three rims also work with n-gon end caps. Stop on branches,
    extra components, seams, poles or a change of cross-section topology.
    """
    a, b = edges.T
    degree = np.bincount(edges.ravel(), minlength=n)
    rim = np.flatnonzero(degree == 3)
    m = len(rim) // 2
    if (
        m < 6
        or n % m
        or n < 8 * m
        or len(rim) != 2 * m
        or (degree == 4).sum() != n - 2 * m
    ):
        return None
    src = np.r_[a, b]
    dst = np.r_[b, a][np.argsort(src, kind="stable")]
    starts = degree.cumsum() - degree
    neighbors = dst[starts[rim, None] + np.arange(3)]
    border = degree[neighbors] == 3
    if not (border.sum(1) == 2).all():
        return None
    loop = dict(zip(rim, neighbors[border].reshape(-1, 2)))
    first = [rim[0]]
    prev = -1
    while len(first) < m:
        i, j = loop[first[-1]]
        prev, nxt = first[-1], i if i != prev else j
        if nxt == first[0]:
            return None
        first.append(nxt)
    if first[0] not in loop[first[-1]]:
        return None
    rows = np.empty((n // m, m), int)
    rows[0] = first
    seen = np.zeros(n, bool)
    seen[first] = True
    cols = np.arange(4)
    for k in range(1, len(rows)):
        active = rows[k - 1]
        links = dst[starts[active, None] + (cols if k > 1 else cols[:3])]
        free = ~seen[links]
        if not (free.sum(1) == 1).all():
            return None
        nxt = links[free]
        if not (degree[nxt] == (3 if k == len(rows) - 1 else 4)).all():
            return None
        rows[k] = nxt
        seen[nxt] = True
    return rows if seen.all() else None


def _stations(corners):
    """Split at the worst rail error, accounting for turns and flares together."""
    last = len(corners) - 1
    # Put one ring at a distinct bend apex before pricing additional
    # samples. A chord-only fit tends to straddle a crest with two rings.
    centers = corners.mean(1)
    window = max(1, last // 16)
    gap = int(np.ceil(0.08 * last))
    directions = centers[window:] - centers[:-window]
    directions /= np.maximum(
        np.linalg.norm(directions, axis=1, keepdims=True), np.finfo(float).tiny
    )
    turn = np.zeros(last + 1)
    turn[window:-window] = 1 - (directions[window:] * directions[:-window]).sum(1)
    keys = [0, last]
    for i in np.argsort(-turn):
        if turn[i] < 0.08 or len(keys) == 7:
            break
        if min(abs(i - k) for k in keys) < gap:
            continue
        if (
            turn[i] > 1.4 * max(turn[i - gap], turn[i + gap])
            and turn[i] == turn[i - gap : i + gap + 1].max()
        ):
            keys.append(int(i))
    keys.sort()
    radius = np.linalg.norm(corners - corners.mean(1, keepdims=True), axis=2)
    while len(keys) < 7:
        best, at = -1, None
        for a, b in zip(keys, keys[1:]):
            candidates = np.arange(a + gap, b - gap + 1)
            if not len(candidates):
                continue
            u = (candidates - a) / (b - a)
            chord = corners[a] + u[:, None, None] * (corners[b] - corners[a])
            error = np.linalg.norm(corners[candidates] - chord, axis=2).mean(1)
            # Compare to the local section size, with a small preference
            # for cuts that divide a long straight gap evenly.
            score = (
                error / radius[candidates].mean(1) + 0.04 * u * (1 - u) * (b - a) / last
            )
            j = score.argmax()
            if score[j] > best:
                best, at = score[j], int(candidates[j])
        if at is None or (len(keys) >= 4 and best < 0.55):
            break
        keys.append(at)
        keys.sort()
    return np.array(keys)


@dataclass
class Sweep:
    landmarks: np.ndarray
    corners: np.ndarray
    material: np.ndarray

    def controls(self, slots):
        u = slots / 3 * (len(self.corners) - 1)
        i = np.clip(u.astype(int), 0, len(self.corners) - 2)
        corners = self.corners[i] + (u - i)[:, None, None] * (
            self.corners[i + 1] - self.corners[i]
        )
        return corners.reshape(-1, 3)


def sweep(s, intervals, rows=None):
    """A curved, unbranched run with approximately planar sections."""
    if rows is None:
        rows = _rows(len(s.Vs), s.Es)
    if rows is None:
        return None
    return fit_sweep(s, intervals, s.Vs[rows], rows)


def fit_sweep(s, intervals, samples, rows=None):
    center = samples.mean(1)
    step = np.diff(center, axis=0)
    length = np.linalg.norm(step, axis=1)
    total = length.sum()
    if not total > 0 or length.min() < total * 1.0e-7:
        return None
    t = np.r_[0, length.cumsum()]
    t /= t[-1]
    chord = center[0] + t[:, None] * (center[-1] - center[0])
    if np.linalg.norm(center - chord, axis=1).max() < 0.075 * total:
        return None
    delta = samples - center[:, None]
    values, vectors = np.linalg.eigh(delta.transpose(0, 2, 1) @ delta)
    if (values[:, 1] < 0.06 * values[:, 2]).any() or (
        values[:, 0] > 0.04 * values[:, 1]
    ).any():
        return None
    if (
        np.median(np.linalg.norm(delta, axis=2)) > total * 0.17
        or values[:, 1].min() <= 0
    ):
        return None
    normal = vectors[:, :, 0]
    direction = step / length[:, None]
    forward = (normal * np.vstack((direction, direction[-1]))).sum(1)
    normal[forward < 0] *= -1
    if np.min(abs(forward)) < 0.8 or (normal[1:] * direction).sum(1).min() < 0.8:
        return None
    # Parallel transport a single frame. Re-fitting independent principal
    # axes at each ring would flip nearly circular sections mid-bend.
    side = np.empty_like(normal)
    side[0] = delta[0, 0]
    side[0] -= (side[0] @ normal[0]) * normal[0]
    if np.linalg.norm(side[0]) < total * 1.0e-7:
        return None
    side[0] /= np.linalg.norm(side[0])
    for i in range(1, len(side)):
        bisector = normal[i - 1] + normal[i]
        side[i] = (
            side[i - 1]
            - 2 * (side[i - 1] @ bisector) / (bisector @ bisector) * bisector
        )
    frame = np.stack((side, np.cross(normal, side)), axis=1)
    uv = delta @ frame.transpose(0, 2, 1)
    # Give the cages on rectangular sections the same roll as their sides.
    # On circular ones retain the initial material direction to break ties.
    angles = np.arange(45) * (np.pi / 90)
    c, d = np.cos(angles), np.sin(angles)
    rotations = np.stack([c, d, -d, c], axis=1).reshape(-1, 2, 2)
    support = uv[np.linspace(0, len(uv) - 1, min(19, len(uv)), dtype=int)]
    areas = np.array(
        [np.prod(np.ptp(support @ r.T, axis=1), axis=1).sum() for r in rotations]
    )
    if areas.max() > 1.025 * areas.min():
        rotation = rotations[np.argmax(areas <= areas.min() * 1.0001)]
        frame = rotation @ frame
        uv = uv @ rotation.T
    mid = (uv.max(1) + uv.min(1)) * 0.5
    half = 0.54 * np.ptp(uv, axis=1)
    signs = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]])
    corners = center[:, None] + (mid[:, None] + half[:, None] * signs) @ frame
    # Reject a fold on the inside of a very tight bend.
    if (np.diff(corners, axis=0) * direction[:, None]).sum(2).min() <= 0:
        return None
    station = np.linspace(0, 1, intervals + 1)
    sampled = np.column_stack(
        [np.interp(station, t, col) for col in corners.reshape(len(t), -1).T]
    )
    sampled = sampled.reshape(-1, 4, 3)
    if rows is None:
        from .cage_surface import project

        material, _ = project(s.V0, center, normal, t, frame, mid, half)
        return Sweep(_stations(sampled), sampled, material)
    # Store each vertex's own station. Opposite legs can come arbitrarily
    # close in space without acquiring each other's deformation.
    index = np.empty(len(s.Vs), int)
    index[rows] = np.arange(len(t))[:, None]
    if len(s.V0) != len(s.Vs):
        index = index[s.near.clip(0, len(index) - 1)]
    local = np.einsum("ij,ikj->ik", s.V0 - center[index], frame[index])
    material = np.column_stack(
        (t[index], 0.5 + 0.5 * (local - mid[index]) / half[index])
    )
    return Sweep(_stations(sampled), sampled, material)
