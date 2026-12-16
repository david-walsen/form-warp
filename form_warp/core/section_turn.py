# SPDX-License-Identifier: GPL-3.0-or-later

"""Balance for moves, scales and rotations of one fitted cage section."""

import numpy as np


def _laplacian(values, a, b, lengths, degree):
    """Mean outgoing slope at each vertex, accumulated from both edge ends."""
    out = np.empty_like(values)
    for col, result in zip(values.T, out.T):
        slope = (col[a] - col[b]) / lengths
        result[:] = (
            np.bincount(a, slope, minlength=len(values))
            - np.bincount(b, slope, minlength=len(values))
        ) / degree
    return out


class SectionFalloff:
    """Fair the transition of one complete section move or scale.

    Fit a single scalar multiplier to the ordinary displacement. This leaves
    the pivot, direction and axis constraints alone. A move fits a unit
    translation. Scale fits the three components of the lever about the
    pivot together. Neither fit tries to undo the intended proportions.
    """

    def __init__(self, g, ids, world, scaling):
        self.ids = ids
        self.source, self.poses = g.source, g.poses
        self.start = g.C[ids]
        self.to_source = np.linalg.inv(g.held_linear).T
        center = self.start.mean(0)
        arm = (self.start - center) @ world.T
        radius = np.linalg.norm(arm, axis=1).max()
        if radius <= 0:
            raise ValueError("Collapsed section")
        scale = world / radius

        def basis(points, weights):
            q = (points - center) @ scale.T
            w = np.clip(weights.sum(axis=1), -0.22, 1.18)
            affine = np.column_stack((np.ones(len(q)), q))
            return q, w, np.hstack((affine, (2 * w - 1)[:, None] * affine))

        weights = g.weights[:, ids]
        q, w, features = basis(g.s.V0 + g.displacement(), weights)
        response = (
            weights @ (arm / radius) if scaling else weights.sum(axis=1, keepdims=True)
        )
        chosen = g.s.chosen
        coeff, strength = self._fit(
            q[chosen], w[chosen], features[chosen], response[chosen], g.s.Es
        )

        self.field = weights * (strength * self._gain(w, features, coeff))
        hidden = g._weights(g.rest)[:, ids]
        _, w, features = basis(g.posed_samples(), hidden)
        self.hidden = hidden * (strength * self._gain(w, features, coeff))
        self.hidden[g.active] = 0

    @staticmethod
    def _gain(w, features, coeff):
        # Keep ordinary weights in [0, 1] with both endpoints exact.
        return ((1 - w) * 0.8 * np.tanh((features @ coeff) / 0.8))[:, None]

    @classmethod
    def _fit(cls, q, w, features, response, edges):
        a, b = edges.T
        lengths = np.linalg.norm(q[a] - q[b], axis=1)
        live = lengths > 1e-7
        if not live.any():
            raise ValueError("No usable edges")
        a, b, lengths = a[live], b[live], lengths[live]
        degree = np.bincount(edges[live].ravel(), minlength=len(q)).clip(1)
        # The first column is the ordinary motion. The others are smooth
        # corrections. Minimize edge gradients and changes in slope while
        # tethering the result to the original profile.
        fields = np.column_stack((np.ones(len(q)), (1 - w)[:, None] * features))
        energy = np.zeros((9, 9))
        for component in response.T:
            values = fields * component[:, None]
            slopes = (values[a] - values[b]) / lengths[:, None]
            bend = _laplacian(values, a, b, lengths, degree)
            energy += 0.5 * (slopes.T @ slopes) + 60 * (bend.T @ bend)
            correction = values[:, 1:]
            energy[1:, 1:] += 2 * (correction.T @ correction)
        regularizer = 0.002 * max(1, np.count_nonzero(w))
        coeff = np.linalg.solve(energy[1:, 1:] + regularizer * np.eye(8), -energy[1:, 0])

        # A smoother average can hide a spike on a narrow cut. Blend the
        # whole field back until the steepest unit response grows by at
        # most 8%. One blend for both layers avoids a local clipping seam.
        def peak(values):
            return np.max(np.linalg.norm(values[a] - values[b], axis=1) / lengths)

        before = peak(response)
        after = peak(response * (1 + cls._gain(w, features, coeff)))
        strength = 0.08 * before / (after - before) if after > 1.08 * before else 1.0
        return coeff, strength

    def apply(self, g):
        movement = (g.C[self.ids] - self.start) @ self.to_source
        g.source = self.source + self.field @ movement
        g.poses = self.poses + self.hidden @ movement

    def restore(self, g):
        g.source, g.poses = self.source, self.poses


class SectionTurn:
    """Fit eight smooth vector fields to the mesh as it was at R press.

    Work in world space in units of one section radius. Every preview starts
    from the same pose and samples the same edges, so scrubbing is reversible.
    The fit never changes the requested handles. Both layers of a shell
    sample one continuous correction, with no per-vertex relaxation.
    """

    def __init__(self, g, ids, world):
        self.ids = ids
        self.source, self.poses = g.source, g.poses
        self.start = g.C[ids]
        center = self.start.mean(0)
        face = (self.start - center) @ world.T
        radius = np.linalg.norm(face, axis=1).max()
        if radius <= 0:
            raise ValueError("Collapsed section")
        self.scale = world / radius
        self.to_source = np.linalg.inv(self.scale @ g.held_linear).T
        normal = np.linalg.svd(face)[2][-1]

        def fields(points, weight):
            # Both envelopes vanish at the fixed end and on the turning
            # plane (weight one). Keep small signed spline overshoots.
            q = (points - center) @ self.scale.T
            w = np.clip(weight, -0.22, 1.18)
            affine = np.column_stack((np.ones(len(q)), q))
            return np.hstack(
                (
                    (w * (q @ normal))[:, None] * affine,
                    (4 * w * (1 - w))[:, None] * affine,
                )
            )

        p = g.s.V0 + g.displacement()
        influence = g.weights[:, ids]
        w = influence.sum(axis=1)
        self.field = fields(p, w)
        self.hidden = fields(g.posed_samples(), g._weights(g.rest)[:, ids].sum(axis=1))
        self.hidden[g.active] = 0

        # Subsample only for the fit. Evaluate the result on every vertex
        # and latent cage point, so inserting a cut inherits the new shape.
        edges = g.s.chosen[g.s.Es]
        a, b = edges.T
        live = np.flatnonzero(np.any(self.field[a] != self.field[b], axis=1))
        if len(live) > 1500:
            live = np.random.default_rng(432).choice(live, 1500, replace=False)
        a, b = edges[live].T
        direction = (p[a] - p[b]) @ self.scale.T
        length = np.linalg.norm(direction, axis=1)
        valid = length > 1e-7
        if not valid.any():
            raise ValueError("No usable edges in this section")
        a, b, length = a[valid], b[valid], length[valid, None]
        self.unit = direction[valid] / length
        self.turn = np.clip((w[a] + w[b]) / 2, 0, 1)[:, None]
        self.motion = (influence[a] - influence[b]) / length
        self.D = (self.field[a] - self.field[b]) / length
        gram = self.D.T @ self.D
        # Relative edge strain plus a softer directional target to resist
        # shear and flips. Regularization also handles flat and sparse ends.
        self.direction_weight = 0.32
        penalty = 0.014 * len(a) * np.eye(8) + self.direction_weight * gram
        # Discourage the material nearest the turning section from lagging
        # behind its handles, even when the rim is tilted or nonplanar.
        rim = self.field[g.s.chosen[w[g.s.chosen] > 0.975]]
        if len(rim):
            penalty += (len(a) / len(rim)) * (rim.T @ rim)
        self.interior = not any(
            np.array_equal(ids, grid.ravel()) for grid in g.end_grids()
        )
        if self.interior:
            # An inside section pulls in opposite directions on its two
            # sides. Penalize abrupt changes in the resulting displacement,
            # including the original turn, without smoothing the rest shape.
            curvature, self.coupling = self.bend_penalty(p, edges, influence)
            penalty += curvature
        self.initial = penalty + gram
        self.penalty = np.kron(penalty, np.eye(3))

    def bend_penalty(self, p, edges, influence):
        """Precompute a mesh Laplacian on the eight fields and control weights."""
        a, b = edges.T
        lengths = np.linalg.norm((p[a] - p[b]) @ self.scale.T, axis=1)
        live = lengths > 1e-7
        a, b, lengths = a[live], b[live], lengths[live]
        degree = np.bincount(edges[live].ravel(), minlength=len(p))
        degree = np.maximum(degree, 1)

        L = _laplacian(self.field, a, b, lengths, degree)
        weight = 24 * len(self.D) / max(1, np.count_nonzero(np.any(L, axis=1)))
        return weight * (L.T @ L), weight * (
            L.T @ _laplacian(influence, a, b, lengths, degree)
        )

    def solve(self, controls, axis, angle):
        angle = (angle + np.pi) % (2 * np.pi) - np.pi
        # Fade to the ordinary rotation at a half turn, where the choice
        # of which way the material should rotate becomes ambiguous.
        fade = np.clip(3 * (1 - abs(angle) / np.pi), 0, 1)
        t = self.turn * angle
        u, c = self.unit, np.cos(t)
        goal = (
            c * u + np.sin(t) * np.cross(axis, u) + (1 - c) * (u @ axis)[:, None] * axis
        )
        movement = (controls[self.ids] - self.start) @ self.scale.T
        raw = u + self.motion @ movement
        rhs = self.D.T @ (goal - raw)
        bend = self.coupling @ movement if self.interior else 0.0
        coeff = np.linalg.solve(self.initial, rhs - bend)
        target = (self.direction_weight * rhs - bend).ravel()
        # Damped Gauss-Newton, increasingly penalizing large length errors.
        for _ in range(2 if self.interior else 4):
            y = raw + self.D @ coeff
            length = np.maximum(np.linalg.norm(y, axis=1), 1e-7)
            error = length - 1
            # A long lever on a narrow cut can stretch a few edges many
            # times over. Keep them from dominating the entire section.
            squared = np.minimum(error**2, 1.5) if self.interior else error**2
            weight = np.sqrt(1 + 2 * squared)
            grad = y * (weight / length)[:, None]
            J = (self.D[:, :, None] * grad[:, None, :]).reshape(len(y), 24)
            residual = J.T @ (weight * error) + self.penalty @ coeff.ravel() - target
            step = np.linalg.solve(J.T @ J + self.penalty, residual)
            coeff -= 0.5 * step.reshape(8, 3)
        return (coeff @ self.to_source) * (fade**2 * (3 - 2 * fade))

    def apply(self, g, axis, angle):
        coeff = self.solve(g.C, axis, angle)
        g.source = self.source + self.field @ coeff
        g.poses = self.poses + self.hidden @ coeff

    def restore(self, g):
        g.source, g.poses = self.source, self.poses
