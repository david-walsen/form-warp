# SPDX-License-Identifier: GPL-3.0-or-later

"""Fit an existing number of handles to the visible shape in material order."""

import numpy as np

from .curve_handles import Curve
from .guide_transfer import bind_surface
from .splines import natural_basis
from .sheet_handles import grid, stations


def _layout(samples, candidates, count, gap):
    """Best ordered set of spans for a bundle of profiles, including both ends.

    A chord misses more arc length on a bend than on a straight run.
    Measure that loss across the whole family of parallel lines together.
    A small cubic length cost favors even spacing on straight runs. The
    shortest path with count-1 edges chooses all the stations together.
    """
    p = samples.reshape(len(samples), -1)
    step = np.linalg.norm(np.diff(p, axis=0), axis=1)
    length = step.sum()
    if not length > 0:
        raise ValueError("The guide has collapsed")
    t = np.r_[0.0, np.cumsum(step)] / length
    p = (p - p[0]) / length
    # Pairwise distances let each span score all profiles in one operation.
    gram = p @ p.T
    d = gram.diagonal()
    dist = d[:, None] + d - 2 * gram
    span = t[None, :] - t[:, None]
    cost = span - np.sqrt(np.maximum(0, dist)) + 0.025 * span**3
    cost[(span < 1e-8) | (candidates[None, :] - candidates[:, None] < gap - 1e-10)] = (
        np.inf
    )
    best = cost[0]
    parents = []
    for _ in range(count - 2):
        paths = best[:, None] + cost
        parents.append(paths.argmin(axis=0))
        best = paths.min(axis=0)
    if not np.isfinite(best[-1]):
        raise ValueError("No room for a stable fit")
    chosen = [len(p) - 1]
    for parent in reversed(parents):
        chosen.append(parent[chosen[-1]])
    return candidates[[0, *reversed(chosen)]]


def _correction(coords, residual, n, smooth, ends=None):
    """Fit only the miss between the guide and the mesh. Penalize second
    differences so an uneven sampling or an empty cell cannot spike the fit.
    """
    knots = stations(n)
    size = n ** coords.shape[1]
    gram = np.zeros((size, size))
    rhs = np.zeros((size, 3))
    for start in range(0, len(coords), 4096):
        sl = slice(start, start + 4096)
        a = natural_basis(coords[sl, 0], knots)[0]
        if coords.shape[1] == 2:
            b = natural_basis(coords[sl, 1], knots)[0]
            a = (a[:, :, None] * b[:, None, :]).reshape(len(a), size)
        gram += a.T @ a
        rhs += a.T @ residual[sl]
    diff = np.diff(np.eye(n), n=2, axis=0)
    bend = diff.T @ diff
    if coords.shape[1] == 2:
        bend = np.kron(bend, np.eye(n)) + np.kron(np.eye(n), bend)
    gram += (smooth * bend + 0.001 * np.eye(size)) * (len(coords) / size)
    if ends is not None:
        # Constrain the entire spline, avoiding a kink at the first sample.
        gram[[0, -1]] = np.eye(size)[[0, -1]]
        rhs[[0, -1]] = ends
    return knots, np.linalg.solve(gram, rhs)


def _curve(g, visible):
    field = g.field()
    sig = g.sig[g.s.sel]
    miss = visible - g.g1._lerp(sig, g.posed_samples())
    # Average over wider sections on tubes than on a bare edge path.
    tube = g.s.Fs is not None
    n = min(32, max(12, 2 * g.n))
    ends = None
    if not tube:
        tips = np.flatnonzero(np.bincount(g.s.Es.ravel(), minlength=len(sig)) == 1)
        if len(tips) == 2:
            ends = visible[tips[np.argsort(sig[tips])]] - field[[0, -1], :3]
    knots, motion = _correction(sig[:, None], miss, n, 0.65 if tube else 0.05, ends)
    correction = natural_basis(g.g1.sig, knots)[0] @ motion
    # Attenuate only the correction if a tight end would reverse direction.
    for _ in range(10):
        spans = np.diff(field[:, :3] + correction, axis=0)
        if np.all(np.linalg.norm(spans, axis=1) > 1e-8 * g.guide.L) and np.all(
            (spans[1:] * spans[:-1]).sum(1) > 0
        ):
            break
        correction *= 0.5
    else:
        raise ValueError("The fitted centerline folds back on itself")
    field[:, :3] += correction
    # Include section changes at their approximate physical size, so a
    # straight tube with a local roll or flare also attracts handles.
    features = field.copy()
    features[:, 3:] *= np.median(np.linalg.norm(miss, axis=1))
    ids = np.rint(np.linspace(0, len(field) - 1, 121)).astype(int)
    crown = g.crown
    g.layout(_layout(features[ids], ids, g.n, g.min_gap), field)
    if crown.any():
        g.crown = crown
        g.reference[:, :3] -= g.crown_motion()


def _sheet(g, visible):
    poses = g.posed_samples()
    miss = visible - g._edited_samples()[0]
    knots, motion = _correction(g.edit_uv, miss, 7, 0.08)

    def offset(uv):
        a, b = (natural_basis(x, knots)[0] for x in uv.T)
        return np.einsum(
            "ni,nj,ijc->nc", a, b, motion.reshape(len(knots), len(knots), 3)
        )

    t = stations(81)
    uv = grid(t, t)
    shape = (g._sample(uv, poses) + offset(uv)).reshape(len(t), len(t), 3)
    layout = tuple(
        _layout(shape.swapaxes(0, axis)[:, ::5], t, count, g.min_gap)
        for axis, count in enumerate(g.counts)
    )
    g.refit_grid(layout, offset(grid(*layout)))


def refit_surface(g, points, weights, conform):
    """Keep the dense shape and authored settings, changing the next edit."""
    visible = points[g.s.sel]
    if isinstance(g, Curve):
        _curve(g, visible)
    else:
        _sheet(g, visible)
    return bind_surface(g, points, weights, conform)
