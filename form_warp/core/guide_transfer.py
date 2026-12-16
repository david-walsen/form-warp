# SPDX-License-Identifier: GPL-3.0-or-later

"""Carry a live surface guide through edits made in a different view."""

import numpy as np

from .curve_handles import Curve
from .splines import natural_basis
from .sheet_handles import Sheet, frame
from .span_handles import span_basis


def _affine(before, after):
    """Least squares on observed directions, rigid completion on flat ones."""
    x, y = before.mean(0), after.mean(0)
    p, q = before - x, after - y
    u, _, vt = np.linalg.svd(p.T @ q)
    if np.linalg.det(u @ vt) < 0:
        u[:, -1] *= -1
    rigid = u @ vt
    # A flat patch cannot tell us the change in its thickness. Inverting a
    # barely visible third dimension can throw off-surface handles far away.
    linear = rigid + np.linalg.lstsq(p, q - p @ rigid, rcond=.01)[0]
    return linear, y - x @ linear, q - p @ linear


def _fit(basis, residual):
    # A small ridge keeps unsupported stations from amplifying noise.
    gram = basis.T @ basis
    gram.flat[::len(gram)+1] += 1e-4 * np.trace(gram) / len(gram)
    return np.linalg.solve(gram, basis.T @ residual)


def _curve_motion(g, residual):
    # Fit on material stations instead of nearest points in space. Opposite
    # sides of a hairpin can be very close but should move independently.
    t = np.linspace(0, 1, min(24, max(9, 2*g.n)))
    basis = natural_basis(g.sig[g.s.sel], t)[0]
    return natural_basis(g.g1.sig, t)[0] @ _fit(basis, residual)


def _sheet_motion(g, residual):
    u, v = g.edit_uv.T
    a, b = (span_basis(x, t)[0] for x, t in zip((u, v), g.stations))
    basis = (a[:, :, None] * b[:, None, :]).reshape(len(u), -1)
    return _fit(basis, residual)


def _evaluate(g, weights, conform):
    if isinstance(g, Curve):
        positions = g.positions(weights, conform)
        _, n, b, t, scale = g.g1.at(g.sig[g.s.sel])
        return positions, np.stack((n * scale[:, None], b * scale[:, None], t), axis=1) @ g.pose.T
    positions, axes = g.positions_with_frame(weights, conform)
    if axes is None:
        axes = frame(g.base)[1]
    return positions, np.stack(axes, axis=1)


class Attachment:
    """Exact mesh at the switch plus subsequent changes in the guide frame.

    Store only the most recent correspondence. Coordinates not representable
    by the guide, e.g. an oval cross-section, follow later twists and bends.
    """

    def __init__(self, g, points, predicted, axes):
        self.points, self.predicted = points, predicted
        self.smooth_at_bind = g.blend if isinstance(g, Sheet) else 0.
        residual = (points - predicted)[g.s.sel]
        if isinstance(g, Curve) and not np.array_equal(g.pose, np.eye(3)):
            # Nonuniform whole-guide scale can make the frame oblique.
            self.offsets = np.linalg.solve(axes.transpose(0, 2, 1), residual[..., None])[..., 0]
        else:
            self.offsets = np.einsum('nij,nj->ni', axes, residual) / np.maximum(
                np.sum(axes * axes, axis=2), 1e-20
            )

        self.bound = self._offset(axes)

    def _offset(self, axes):
        return np.einsum('ni,nij->nj', self.offsets, axes)

    def positions(self, g, weights, conform):
        positions, axes = _evaluate(g, weights, conform)
        # Difference first, so an untouched guide adds exact zeros.
        result = self.points + (positions - self.predicted)
        sel = g.s.sel
        result[sel] += weights[sel, None] * (self._offset(axes) - self.bound)
        if isinstance(g, Sheet) and g.blend > self.smooth_at_bind:
            # Preserve the exact shape at a transfer or refit. Increasing
            # Smooth afterwards also fades deviations inherited at binding.
            amount = (g.blend - self.smooth_at_bind) / (1 - self.smooth_at_bind)
            result[sel] += amount * weights[sel, None] * (positions[sel] - result[sel])
        return result


def carry_surface(g, previous, points, weights, conform):
    """Move the existing controls, without inferring new corners or a new axis."""
    sel = g.s.sel
    linear, shift, residual = _affine(previous[sel], points[sel])
    if isinstance(g, Curve):
        field = g.field()
        field[:, :3] = field[:, :3] @ linear + shift + _curve_motion(g, residual)
        spans = np.diff(field[:, :3], axis=0)
        if (np.linalg.norm(spans, axis=1).min() < 1e-8 * g.guide.L or
                np.any(np.sum(spans[1:] * spans[:-1], axis=1) <= 0)):
            raise ValueError("The edited centerline folds back on itself")
        g.rest_linear = linear.T @ g.rest_linear
        # Retain the original twist and radius baselines. Rebaking them into
        # the reference would change the response of the roll interpolator.
        g.reference = g.reference.copy()
        g.reference[:, :3] = field[:, :3]
        g.C = field[g.ids, :3].copy()
        if g.crown.any():
            g.reference[:, :3] -= g.crown_motion()
        g.limited = False
    else:
        g.C = g.C @ linear + shift + _sheet_motion(g, residual)
        g.base_linear = linear.T @ g.base_linear
        g.held_linear = linear.T @ g.held_linear
    return bind_surface(g, points, weights, conform)


def bind_surface(g, points, weights, conform):
    predicted, axes = _evaluate(g, weights, conform)
    if not np.isfinite(predicted).all() or not np.isfinite(axes).all():
        raise ValueError("The guide is degenerate")
    return Attachment(g, points, predicted, axes)
