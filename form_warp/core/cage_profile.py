# SPDX-License-Identifier: GPL-3.0-or-later

"""Find editable cross sections on forms with a changing silhouette."""

import numpy as np


def _envelope(points, edges, intervals):
    """Measure four support planes at each slice, including long crossing edges."""
    t, yz = points[:, 0], points[:, 1:]
    bins = np.rint(t * intervals).astype(int)
    lo = np.full((intervals + 1, 2), np.inf)
    hi = -lo
    np.minimum.at(lo, bins, yz)
    np.maximum.at(hi, bins, yz)
    a, b = edges.T
    left, right = np.minimum(t[a], t[b]), np.maximum(t[a], t[b])
    # Only edges spanning a slice can add information to the vertex bins.
    for k in range(1, intervals):
        x = k / intervals
        active = (left <= x) & (right > x)
        if active.any():
            i, j = a[active], b[active]
            f = ((x - t[i]) / (t[j] - t[i]))[:, None]
            crossing = yz[i] + f * (yz[j] - yz[i])
            lo[k] = np.minimum(lo[k], crossing.min(0))
            hi[k] = np.maximum(hi[k], crossing.max(0))
    # Ignore small surface details and leave room around rounded end caps.
    sides = np.column_stack((-lo, hi))
    bands = np.maximum.reduce(
        [np.roll(sides, 1, axis=0), sides, np.roll(sides, -1, axis=0)]
    )
    bands[0] = sides[:4].max(0)
    bands[-1] = sides[-4:].max(0)
    if not np.isfinite(bands).all():
        return None  # Don't bridge a gap between disconnected pieces.
    padded = np.pad(bands, ((2, 2), (0, 0)), mode="edge")
    smoothed = np.zeros_like(bands)
    for i, weight in enumerate((1, 2, 3, 2, 1)):
        smoothed += weight * padded[i : i + len(bands)]
    return smoothed / 9


def _landmarks(sides):
    """Choose 4–7 rings jointly. Price every extra ring against fit improvement.

    Approximate each gap with an eased transition. A pronounced waist and
    adjacent shoulders then cost less than laying a straight chord over them.
    """
    y = (sides - sides[0]) / np.ptp(sides, axis=0).max()
    n = len(y)
    gap = int(np.ceil(0.08 * (n - 1)))
    cost = np.full((n, n), np.inf)
    for i in range(n - gap):
        j = np.arange(i + gap, n)
        f = np.clip((np.arange(n) - i) / (j[:, None] - i), 0, 1)
        f = f * f * (3 - 2 * f)
        diff = y[i] + (y[j, None] - y[i]) * f[:, :, None] - y
        error = np.sum(diff**2, axis=2)
        # A small spacing preference resolves ties on long straight runs.
        cost[i, j] = (
            np.where((f > 0) & (f < 1), error, 0).mean(1)
            + 0.006 * ((j - i) / (n - 1)) ** 3
        )
    best = cost[0]
    parents, scores = [], []
    for count in range(3, 8):
        paths = best[:, None] + cost
        parents.append(paths.argmin(0))
        best = paths.min(0)
        if count >= 4:
            scores.append(best[-1] + 0.003 * (count - 4))
    count = 4 + int(np.argmin(scores))
    indices = [n - 1]
    for parent in reversed(parents[: count - 2]):
        indices.append(parent[indices[-1]])
    keys = np.array([0, *reversed(indices)])
    # Prefer the actual top of a shoulder or bottom of a waist to a
    # slightly better average fit on its slope. Ignore shallow ripples.
    width = y[:, :2] + y[:, 2:]
    for i in range(1, len(keys) - 1):
        a, b, c = keys[i - 1 : i + 2]
        prominence = (width[b] - width[a]) * (width[b] - width[c])
        axis = prominence.argmax()
        if prominence[axis] > 0.03:
            direction = np.sign(width[b, axis] - width[a, axis])
            first, last = max(a + gap, b - 4), min(c - gap, b + 4)
            keys[i] = first + np.argmax(direction * width[first : last + 1, axis])
    return keys


def profile(points, edges, frame, intervals):
    """Return a shaped layout only when the cross-section change is substantial."""
    if len(points) < 12 or edges is None or not len(edges):
        return None
    p = (points - points.mean(0)) @ frame.T
    order = np.argsort(-np.ptp(p, axis=0))
    axes = frame[order].copy()
    length, width, depth = np.ptp(p[:, order], axis=0)
    if length < 1.2 * width or depth < 0.09 * length:
        return None
    # Anchor orientation to the model rather than object or camera axes.
    for i, scale in enumerate((length, width)):
        values = p[:, order[i]]
        if values[np.argmax(abs(values) > 0.05 * scale)] > 0:
            axes[i] *= -1
    # A round section has no preferred roll. Use a material landmark
    # instead of letting tiny changes in projected width swap the rails.
    if width - depth < 0.02 * width:
        radial = points - points.mean(0)
        radial -= (radial @ axes[0])[:, None] * axes[0]
        radius = np.linalg.norm(radial, axis=1)
        if radius.max() < 0.58 * width:
            k = np.argmax(radius > 0.995 * radius.max())
            axes[1] = radial[k] / radius[k]
    axes[2] = np.cross(axes[0], axes[1])
    xyz = points @ axes.T
    origin = xyz.min(0)
    extent = np.ptp(xyz, axis=0)
    local = xyz - origin
    local[:, 0] /= length
    sides = _envelope(local, edges, intervals)
    if sides is None:
        return None
    widths = sides[:, 2:] + sides[:, :2]
    # Leave boxes, flat patches and cylinders on their familiar layout.
    if np.ptp(widths[5:-5], axis=0).max() < 0.28 * width:
        return None
    indices = _landmarks(sides)
    center = (sides[:, 2:] - sides[:, :2]) * 0.5
    spans = np.column_stack(
        (center / extent[1:], np.maximum(0.53 * widths / extent[1:], 0.07))
    )
    return axes, origin, extent, indices, spans
