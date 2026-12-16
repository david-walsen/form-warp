# SPDX-License-Identifier: GPL-3.0-or-later

"""Smooth local changes in a cage warp, leaving the original mesh intact."""

import numpy as np

from .falloff import smooth


def _borders(faces, count):
    """Give exposed rims extra influence without locking the boundary."""
    rim = np.zeros(count, bool)
    if faces is not None and len(faces):
        edges = np.sort(
            np.stack((faces.ravel(), np.roll(faces, 1, axis=1).ravel())), axis=0
        )
        order = np.lexsort(edges)
        same = (np.diff(edges[:, order]) == 0).all(axis=0)
        single = ~np.r_[False, same] & ~np.r_[same, False]
        rim[edges[:, order[single]]] = True
    return rim


class _LocalAffine:
    """Blend affine fits over overlapping quadratic B-spline neighborhoods.

    A fit reproduces rigid motion, scale and shear. Use rest positions so
    folds in the preview cannot bring distant parts into the same fit.
    Layers with different triangulations sample the same spatial models.
    """

    def __init__(self, points, weights):
        cell = np.floor(points + 0.5).astype(int)
        f = points - cell
        axis = np.stack(
            (0.5 * (0.5 - f) ** 2, 0.75 - f * f, 0.5 * (0.5 + f) ** 2), axis=2
        )
        self.blend = (
            axis[:, 0, :, None, None]
            * axis[:, 1, None, :, None]
            * axis[:, 2, None, None, :]
        ).reshape(len(points), 27)
        cell -= cell.min(axis=0)
        size = cell.max(axis=0) + 3
        strides = np.array([size[1] * size[2], size[2], 1])
        offsets = np.indices((3, 3, 3)).reshape(3, -1).T
        self.nodes = (cell @ strides)[:, None] + offsets @ strides
        self.sample = self.blend * weights[:, None]
        self.count = int(np.prod(size))
        self.X = np.column_stack((np.ones(len(points)), points))
        # Singular neighborhoods are normal on flat panels and thin rails.
        self.inverse = np.linalg.pinv(
            self._moments(self.X), hermitian=True, rcond=1e-10
        )

    def _sum(self, values):
        return np.bincount(
            self.nodes.ravel(),
            (self.sample * values[:, None]).ravel(),
            minlength=self.count,
        )

    def _moments(self, values):
        result = np.stack(
            [self._sum(x * y) for x in self.X.T for y in values.T], axis=1
        )
        return result.reshape(self.count, 4, values.shape[1])

    def _blend(self, values):
        return np.einsum("ij,ij->i", self.blend, values[self.nodes])

    def project(self, values):
        coeff = self.inverse @ self._moments(values)
        out = np.zeros_like(values)
        for i, x in enumerate(self.X.T):
            for j in range(3):
                out[:, j] += x * self._blend(coeff[:, i, j])
        return out

    def correction(self, motion, sensitivity=1.0):
        # Subtract the residual's smooth part too. This strongly attenuates
        # sharp bends while retaining much more of a broad arch than blur.
        residual = motion - self.project(motion)
        detail = residual - self.project(residual)
        power = self._sum(np.sum(detail**2, axis=1))
        mass = self._sum(np.ones(len(detail)))
        rms = np.sqrt(self._blend(power / mass.clip(1e-12)))
        # Blend by neighborhood error in cell units. A per-vertex cutoff
        # would create a new crease at the edge of the affected area.
        return -detail * smooth((sensitivity * rms - 0.008) / 0.047)[:, None]


def relax_steps(guide, world):
    """Two successive corrections, computed once before scrubbing the gesture."""
    s = guide.s
    motion = guide.displacement()
    result = np.zeros((2, *motion.shape), dtype=motion.dtype)
    if not np.any(motion[s.chosen]):
        return result
    origin = s.Vs.mean(axis=0)
    extent = np.ptp((s.Vs - origin) @ world.T, axis=0).max()
    if extent <= 0 or np.linalg.matrix_rank(world) < 3:
        return result
    scale = world * (7.0 / extent)

    # Include a connected halo so the same correction can fade into Reach.
    # The graph distances exclude disconnected, unselected geometry.
    points = (s.V0 - origin) @ scale.T
    weight = np.ones(len(motion))
    if len(s.chosen) < len(motion):
        weight = 1 - smooth(s.dist / (0.25 * s.size))
        # Also bound the grid in world units on nonuniformly scaled objects.
        lo, hi = points[s.chosen].min(0), points[s.chosen].max(0)
        outside = np.linalg.norm(points - np.clip(points, lo, hi), axis=1)
        weight *= 1 - smooth(outside / 2)
        weight[s.chosen] = 1.0
    active = weight > 0
    sample = weight.copy()
    rim = _borders(getattr(s, "Fs", None), len(s.chosen))
    sample[s.chosen[rim]] *= 20.0
    local = motion[active] @ scale.T
    fade = weight[active, None]
    inverse = np.linalg.inv(scale).T
    first = _LocalAffine(points[active], sample[active]).correction(local)
    result[0, active] = (first @ inverse) * fade
    # Extrapolating the first step can invert a sharp crease. Reassess the
    # eased shape on a wider, staggered grid so the two fits don't reinforce
    # the same grid boundaries. Scale both positions and motion to cell units.
    ratio = 5.0 / 7.0
    wide = _LocalAffine(points[active] * ratio + 0.5, sample[active])
    extra = wide.correction((local + first * fade) * ratio, sensitivity=1.5)
    result[1, active] = (extra @ inverse) * (fade / ratio)
    return result
