# SPDX-License-Identifier: GPL-3.0-or-later

"""A volume guide in the object's local frame."""

from copy import copy
from typing import NamedTuple

import numpy as np

from . import falloff
from . import splines
from .cage_profile import profile
from .cage_sweep import Sweep, sweep
from .cage_fork import Fork, fork
from .cage_surface import recover
from .span_handles import group_space


def grid(t):
    return np.stack(np.meshgrid(t, t, t, indexing="ij"), axis=-1).reshape(-1, 3)


def basis(xyz, t):
    """Tensor weights for the box. The first eight controls are trilinear."""

    def axis(x):
        if len(t) == 2:
            return np.column_stack((1 - x, x))
        return splines.natural_basis(x, t)[0]

    a, b, c = map(axis, xyz.T)
    return np.einsum("ni,nj,nk->nijk", a, b, c).reshape(len(xyz), -1)


def islands(edges, n):
    """Connected components of the selection, including isolated vertices."""
    labels = np.arange(n)
    a, b = edges.T
    while True:
        p, q = labels[a], labels[b]
        if np.array_equal(p, q):
            return labels
        np.minimum.at(labels, np.maximum(p, q), np.minimum(p, q))
        labels = labels[labels]


class Cage:
    name = "Cage"
    ADJUST = {"F": "reach", "E": "protection fade", "Alt L": "relax"}
    EDITS = ("C", "held_linear", "fade")
    union = np.array([0.0, 1 / 3, 0.5, 2 / 3, 1.0])

    def __init__(self, s, previous=None):
        self.s = s
        if not s.size > 0:
            raise ValueError("Cage needs a selection with some extent")
        self.labels = np.full(len(s.V0), -1)
        self.labels[s.chosen] = islands(s.Es, len(s.chosen))
        self.n = 2 if previous is None else previous.n
        self.reset()

    def reset(self):
        self.protected = np.zeros(len(self.s.V0), bool)
        self.distance = np.full(len(self.s.V0), np.inf)
        self.fade = np.array(0.18)
        self.lining = None
        self.bind(self.s.V0)

    def bind(self, source):
        """The box always acts on the full result before pins and reach."""
        self.source = source
        self.relief = None
        self.last_fit = source
        self.fit_anchors = None
        p = source[self.s.sel]
        lo, hi = p.min(0), p.max(0)
        self.width = np.maximum(
            hi - lo, max(np.max(hi - lo), self.s.size * 0.01) * 0.075
        )
        self.lo = lo - (self.width - (hi - lo)) / 2
        self.uvw = np.clip((source - self.lo) / self.width, 0.0, 1.0)
        self.held = np.zeros((len(self.union) ** 3, 3))
        self.held_points = np.zeros_like(self.s.V0)
        self.held_linear = np.eye(3)
        self._layout()

    def _layout(self):
        knots = np.linspace(0, 1, self.n)
        uvw = grid(knots)
        self.C0 = self.lo + self.width * uvw
        self.weights = basis(self.uvw, knots)
        self.to_union = basis(grid(self.union), knots)
        self.held_controls = basis(uvw, self.union) @ self.held
        self.C = self.C0 + self.held_controls
        ids = np.arange(self.n**3).reshape((self.n,) * 3)
        self.line_ids = np.vstack(
            [np.moveaxis(ids, i, -1).reshape(-1, self.n) for i in range(3)]
        )
        t = np.linspace(0, 1, 25)
        lines = (
            uvw[self.line_ids[:, :1]] * (1 - t[None, :, None])
            + uvw[self.line_ids[:, -1:]] * t[None, :, None]
        )
        points = lines.reshape(-1, 3)
        self.rest_lines = self.lo + self.width * points
        self.line_basis = basis(points, knots)
        self.held_lines = basis(points, self.union) @ self.held

    def transform_all(self, before, matrix):
        self.held_linear = matrix[:3, :3] @ before["held_linear"]
        if before.get("relief") is not None:
            self.relief = before["relief"] @ matrix[:3, :3].T

    def relax(self, before, strength, steps):
        # The control layout, including hidden samples, remains the user's.
        # Re-evaluate from the start on every mouse move, even after a Q.
        previous = before["relief"]
        if strength == 0 or steps is None:
            self.relief = previous
        else:
            self.relief = min(strength, 1.) * steps[0]
            if strength > 1.:
                self.relief += (strength - 1.) * steps[1]
            if previous is not None:
                self.relief += previous

    def _change(self):
        return self.C - (self.C0 + self.held_controls @ self.held_linear.T)

    def resize(self, step, across) -> int | None:
        n = int(np.clip(self.n + step, 2, 4))
        if n != self.n:
            # Every permitted grid's knots occur on the union grid. This
            # preserves the complete displacement, even after reducing to 2.
            # Preserve the exact vertex samples too. Resampling the same
            # field through the union basis can round to another float32.
            change = self._change()
            self.held_points = self.weights @ change + self.held_points @ self.held_linear.T
            self.held = self.held @ self.held_linear.T + self.to_union @ change
            self.held_linear = np.eye(3)
            self.n = n
            self._layout()

    def count(self):
        return f"{self.n} x {self.n} x {self.n} (+/-)"

    def lines(self):
        points = (
            self.rest_lines
            + self.held_lines @ self.held_linear.T
            + self.line_basis @ self._change()
        )
        return points.reshape(len(self.line_ids), -1, 3)

    def markers(self):
        return np.zeros(0, int)

    def displacement(self):
        delta = (
            self.source
            - self.s.V0
            + self.weights @ self._change()
            + self.held_points @ self.held_linear.T
        )
        if self.relief is not None:
            delta += self.relief
        return delta

    def map_points(self, points):
        # Extend past the bounds so an affine box edit carries even the
        # outlying handles. Limit spline extrapolation for collapsed boxes.
        uvw = (points - self.lo) / self.width
        change = self.held @ self.held_linear.T + self.to_union @ self._change()
        if not self.held.any() and self.n == 2:
            return points + basis(uvw, np.array([0.0, 1.0])) @ self._change()
        return points + basis(np.clip(uvw, -0.25, 1.25), self.union) @ change

    def transfer_to(self, target):
        """Exchange layouts without baking a mask or binding a second time."""
        if isinstance(self, Sections):
            self.capture()
            # A layout change alone preserves both sets of controls. Refit
            # the box only when a fitted edit has produced a new shape.
            if target.last_fit is not self.source:
                target.bind(self.source)
        else:
            # Always transport from the *input* to this box. Applying each
            # successive edit to the last output would double it on every Q.
            if self.fit_anchors is None:
                self.fit_anchors = target.poses.copy()
            if self.relief is not None or self.held.any() or self._change().any():
                target.source = self.s.V0 + self.displacement()
                target.poses = self.map_points(self.fit_anchors)
                target.unfit = None
            else:
                target.source = self.source
                target.poses = self.fit_anchors.copy()
            self.last_fit = target.source
            target._layout()
        for key in ("protected", "distance", "fade", "lining"):
            setattr(target, key, getattr(self, key))

    def protection_mask(self):
        if self.fade > 0:
            return falloff.smooth(self.distance / (self.fade * self.s.size))
        return (~self.protected).astype(float)

    def positions(self, w, conform):
        return self.apply_displacement(w, self.displacement())

    def apply_displacement(self, w, delta):
        mask = self.protection_mask()
        rest = self.s.V0
        raw = rest + (w * mask)[:, None] * delta
        if self.lining is not None and np.any(raw != rest):
            followed = self.lining.follow(raw)
            idx = self.lining.indices
            # Fade just the correction. The cage motion on both layers has
            # already faded, including where an attachment is unusable.
            raw[idx] += mask[idx, None] * (followed[idx] - raw[idx])
        return raw


def principal_frame(centered):
    """Order axes by spread. Resolve repeated eigenvalues from the mesh."""
    values, vectors = np.linalg.eigh(centered.T @ centered)
    axes = vectors.T[::-1].copy()
    # A circular section has no unique second principal direction. Use
    # a radial sample from this mesh to anchor roll as the mesh turns.
    eps = values[-1] * 1e-5
    for i in range(2):
        tied = np.count_nonzero(values[::-1][i:] >= values[-1 - i] - eps)
        if tied < 2:
            continue
        space = axes[i : i + tied]
        projected = centered @ space.T
        r2 = np.sum(projected**2, axis=1)
        if r2.max() <= values[-1] * 1e-15:
            continue
        v = projected[np.argmax(r2 >= r2.max() * (1 - 1e-5))] @ space
        axes[i] = v / np.linalg.norm(v)
        if tied == 3:
            normal = np.cross(axes[0], centered)
            w = np.sum(normal**2, axis=1)
            v = normal[np.argmax(w >= w.max() * (1 - 1e-5))]
            axes[2] = v / np.linalg.norm(v)
        if i == 0:
            axes[1] = np.cross(axes[2], axes[0])
        else:
            axes[2] = np.cross(axes[0], axes[1])
    return axes


def _sample(items, limit):
    if len(items) <= limit:
        return items
    # One point per interval. Vary the offset to avoid always sampling
    # the same side of a regularly tessellated tube.
    k = np.arange(limit)
    return items[((k + (k * 0.61803398875) % 1) * (len(items) / limit)).astype(int)]


def _fit_axes(centered, edges):
    """Find a compact orthogonal frame supported by repeated mesh directions."""
    axes = principal_frame(centered)
    sample = _sample(centered, 3072)
    directions = None
    if edges is not None and len(edges):
        a, b = _sample(edges, 768).T
        lines = centered[a] - centered[b]
        lengths = np.linalg.norm(lines, axis=1)
        valid = lengths > lengths.max() * 1e-8
        if valid.any():
            directions = lines[valid] / lengths[valid, None]
    # Optimize two axes at a time. Swapping axes leaves the score
    # unchanged, so a quarter turn covers all distinct orientations.
    for step, radius in ((5.0, 9), (1.0, 5), (0.2, 5), (0.04, 5), (0.008, 5)):
        theta = np.deg2rad(step * np.arange(-radius, radius + 1))
        c, s = np.cos(theta), np.sin(theta)
        rotations = np.stack((c, s, -s, c), axis=1).reshape(-1, 2, 2)
        for pair in ([0, 1], [0, 2], [1, 2]):
            candidates = rotations.reshape(-1, 2) @ axes[pair]
            width = np.ptp(candidates @ sample.T, axis=1)
            cost = np.log(np.maximum(width, 1e-12))
            if directions is not None:
                # Reward parallel edges, regardless of their sign. Taper
                # the angular tolerance as the search narrows. This keeps
                # a neck, flange or trim from tipping the entire frame.
                parallel = candidates @ directions.T
                band = max(np.deg2rad(step), 0.012)
                support = np.maximum(0.0, 1 - (1 - parallel**2) / band**2)
                cost -= 0.45 * np.mean(support**2, axis=1)
            score = cost.reshape(-1, 2).sum(1)
            axes[pair] = rotations[score.argmin()] @ axes[pair]
    return axes


def elbow(points, edges=None, frame=None):
    """Find an occupied bend in a projection aligned to the selection."""
    points = np.asarray(points, dtype=float)
    centered = points - points.mean(0)
    scale = np.max(abs(centered))
    if not scale > 0:
        return None
    centered /= scale
    if frame is None:
        frame = _fit_axes(centered, edges)
    points = centered @ frame.T
    lo = points.min(0)
    extent = np.ptp(points, axis=0)
    if extent.min() < 0.13 * extent.max():
        return None
    p = (points - lo) / extent
    best, axes = 0.26, None
    for a, b in [(0, 1), (0, 2), (1, 2)]:
        # A shallow step in depth (e.g. a neck on a broad body) looks
        # like a right angle if the thin axis is stretched to unit size.
        if min(extent[a], extent[b]) < 0.45 * extent[3 - a - b]:
            continue
        for sa in (1, -1):
            for sb in (1, -1):
                u = p[:, a] if sa == 1 else 1 - p[:, a]
                v = p[:, b] if sb == 1 else 1 - p[:, b]
                gap = np.maximum(u, v).min()
                if gap <= best:
                    continue
                # Require support on the outside bend and both tips. A
                # diagonal rod or the corner of an ellipsoid is not an elbow.
                if all(
                    np.maximum(x, y).min() < 0.19
                    for x, y in [(u, 1 - v), (1 - u, v), (1 - u, 1 - v)]
                ):
                    axes = np.eye(3)[[a, b, 3 - a - b]] * np.array([[sa], [sb], [1]])
                    best = gap
    if axes is None:
        return None
    # Pick a consistent handedness, including when eigenvectors change sign.
    result = axes @ frame
    arms = centered @ result[:2].T
    lengths = np.ptp(arms, axis=0)
    difference = lengths[0] - lengths[1]
    if abs(difference) < lengths.max() * 1.0e-4:
        # Equal arms have no geometric ordering. Anchor to a vertex that
        # distinguishes them so roundoff cannot swap the two sets of rails.
        side = arms[:, 0] - arms[:, 1]
        difference = side[np.argmax(abs(side) > lengths.max() * 0.01)]
    if difference < 0:
        result = result[[1, 0, 2]]
    result[2] = -np.cross(result[0], result[1])
    return result


def eased_span(t, shoulder):
    """Integrate smoothstep at both ends, with a constant slope in between."""
    d = np.minimum(t, 1 - t)
    u = np.minimum(d / shoulder, 1)
    half = (shoulder * u**3 * (1 - u / 2) + np.maximum(d - shoulder, 0)) / (1 - shoulder)
    return np.where(t < 0.5, half, 1 - half)


def profile_weights(t, knots):
    """A waist or neck edit stops smoothly at its two neighboring rings."""
    i = np.clip(knots.searchsorted(t) - 1, 0, len(knots) - 2)
    f = eased_span(np.clip((t - knots[i]) / np.diff(knots)[i], 0, 1), 0.25)
    weights = np.zeros((len(t), len(knots)))
    rows = np.arange(len(t))
    weights[rows, i] = 1 - f
    weights[rows, i + 1] = f
    return weights


def longitudinal(t, knots, flat_ends=False):
    """Cardinal cubic weights with a common physical slope at each knot."""
    i = np.clip(knots.searchsorted(t) - 1, 0, len(knots) - 2)
    dx = np.diff(knots)
    f = np.clip(((t - knots[i]) / dx[i])[:, None], 0, 1)
    eye = np.eye(len(knots))
    slopes = np.diff(eye, axis=0) / dx[:, None]
    tangents = (eye[2:] - eye[:-2]) / (knots[2:] - knots[:-2])[:, None]
    d = np.vstack((slopes[0], tangents, slopes[-1]))
    if flat_ends:
        d[[0, -1]] = 0
    a = f * f * (3 - 2 * f)
    return (
        (1 - a) * eye[i]
        + a * eye[i + 1]
        + (f * (1 - f) * dx[i, None]) * ((1 - f) * d[i] - f * d[i + 1])
    )


class Profile:
    """Fit adjoining volumes to the two arms of a recessed silhouette."""

    def __init__(self, points, axes):
        axes = -axes.copy()
        self.axes = axes
        projected = points @ axes.T
        self.lo = projected.min(0)
        self.span = np.ptp(projected, axis=0)
        x, h, z = self.project(points).T

        # Find the high arm from the top of the silhouette, then look just
        # past its front edge to measure the height of the lower volume.
        high = h > 0.78
        self.front = np.clip(x[high].max() + 0.012, 0.18, 0.7)
        self.join = self.front + 0.13 * (1 - self.front)
        stations = np.linspace(self.join, 1, 9)
        heights, widths = [], []
        for u in stations:
            dx = abs(x - u)
            take = dx <= max(0.04, dx.min() + 0.01)
            heights.append(h[take].max())
            wide = dx <= max(0.115, dx.min() + 0.01)
            widths.append([z[wide].min(), z[wide].max()])
        # Fit the main slope across the silhouette. A local ridge should
        # not create a new handle or a kink in the weights.
        top = np.array(heights)
        self.level = np.clip(0.25 * top[0] + 0.5 * top[1] + 0.25 * top[2], 0.27, 0.64)
        self.tip = np.clip(top[-1] + 0.035, 0.14, self.level)
        self.bulge = np.clip(
            np.median(top[2:7]) - (self.level + self.tip) * 0.5, -0.07, 0.08
        )
        self.widths = np.array(widths)
        self.cuff = np.array([z[high].min(), z[high].max()])
        rear = x < self.front * 0.65
        self.rear = np.array([z[rear].min(), z[rear].max()])

    def project(self, xyz):
        return (xyz @ self.axes.T - self.lo) / self.span

    def roof(self, x):
        u = np.clip((x - self.join) / (1 - self.join), 0, 1)
        # Ease the start of the slope where it meets the upright block.
        u = np.where(u < 0.2, u * u * (10 - 25 * u), u)
        return self.level + (self.tip - self.level) * u + 4 * self.bulge * u * (1 - u)

    def sides(self, x):
        u = np.clip((x - self.join) / (1 - self.join), 0, 1)
        span = splines.cr_basis(u, len(self.widths)) @ self.widths
        span += (1 - falloff.smooth(x / self.join))[:, None] * (
            self.rear - self.widths[0]
        )
        return span + [-0.025, 0.025]

    def knots(self, slots):
        return np.interp(slots, [1, 2, 4], [0.0, self.join, 1.0])

    def controls(self, slots):
        # Slots 0..1 descend from the top to the shared four corners.
        # Slots 1..2 cross the heel, and 2..4 run out along the foot.
        levels = slots[slots < 1]
        x = self.knots(slots[slots >= 1])
        sides = self.sides(x)
        rows = []
        for u, h, side in zip(x, self.roof(x), sides):
            for height in (h, 0.0):
                rows.extend((u, height, b) for b in side)
        cuff = np.array(
            [
                (u, 1.0, b)
                for u in (0.0, self.front)
                for b in self.cuff + [-0.025, 0.025]
            ]
        )
        shared = np.array(
            [
                (u, self.level, b)
                for u in (0.0, self.join)
                for b in self.sides(np.array([u]))[0]
            ]
        )
        upper = cuff + levels[:, None, None] * (shared - cuff)
        local = np.vstack((upper.reshape(-1, 3), rows))
        return (self.lo + local * self.span) @ self.axes

    def weights(self, points, slots):
        x, h, b = self.project(points).T
        x = np.clip(x, 0, 1)
        knots = self.knots(slots[slots >= 1])
        along = longitudinal(x, knots)
        side = self.sides(x)
        v = np.clip((b - side[:, 0]) / np.maximum(side[:, 1] - side[:, 0], 0.01), 0, 1)
        u = np.clip(h / self.roof(x), 0.0, 1.0)
        # Round the join to the upper block instead of creasing it.
        u = np.where(
            u > 0.8, 1 - 0.2 * (1 - (u - 0.8) / 0.2) ** 2 * (1 + (u - 0.8) / 0.2), u
        )
        cross = np.column_stack((u * (1 - v), u * v, (1 - u) * (1 - v), (1 - u) * v))
        base = (along[:, :, None] * cross[:, None, :]).reshape(len(x), -1)
        levels = slots[slots < 1]
        # Keep the original quick fit. With a new ring, interpolate down
        # the upright to the same shared junction, independently of the foot.
        if len(levels) == 1:
            rise = np.clip((h - 0.78 * self.level) / (0.815 - 0.78 * self.level), 0, 1)
            upper = rise * rise * (3 - 2 * rise)
            # A wide cuff has a long lever arm. A short blend concentrates
            # its rotation into one band at the ankle. Spread the load down
            # the upright, keeping a constant middle slope and easing both
            # ends with the integral of smoothstep (C2 at the joins).
            aspect = self.front * self.span[0] / ((0.815 - 0.78 * self.level) * self.span[1])
            blend = falloff.smooth(aspect - 1)
            if blend > 0:
                # Extend down the back, tapering back to the original
                # height over the instep so the foot keeps its profile.
                forward = falloff.smooth((x / self.front - 0.35) / 0.65)
                start = (0.45 + 0.33 * forward) * self.level
                fade = falloff.smooth((x - self.front) / (self.join - self.front))
                t = np.clip((h - start) / (0.815 - start), 0, 1)
                wide = eased_span(t, 0.18)
                upper += blend * (1 - fade) * (wide - upper)
            upper = upper[:, None]
        else:
            height = (1 - h) / (1 - self.level)
            upper = longitudinal(height, np.r_[levels, 1.0], flat_ends=True)[:, :-1]
        upper *= (1 - falloff.smooth((x - self.front) / (0.65 * (1 - self.front))))[
            :, None
        ]
        a = np.clip(x / self.front, 0, 1)
        v = np.clip((b - self.cuff[0] + 0.025) / (np.ptp(self.cuff) + 0.05), 0, 1)
        cross = np.column_stack(((1 - a) * (1 - v), (1 - a) * v, a * (1 - v), a * v))
        cuff = (upper[:, :, None] * cross[:, None, :]).reshape(len(x), -1)
        return np.column_stack((cuff, (1 - upper.sum(axis=1, keepdims=True)) * base))


class Straight:
    """An ordinary tapered run for shapes without a clear inside corner."""

    def __init__(self, points, fit=None):
        self.landmarks = None
        if fit is not None:
            self.axes, self.origin, self.extent, self.landmarks, self.spans = fit
            return
        centered = points - points.mean(0)
        x, _, y = principal_frame(centered)
        # Anchor the start at the first substantial sample. The third
        # principal axis measures thickness, including on flat selections.
        for axis in (x, y):
            along = centered @ axis
            if along[np.argmax(abs(along) > 0.05 * np.max(abs(along)))] > 0:
                axis *= -1
        self.axes = np.array([x, y, np.cross(x, y)])
        projected = points @ self.axes.T
        width = np.ptp(projected, axis=0)
        self.extent = np.maximum(width, 0.075 * width.max())
        self.origin = projected.min(0) - (self.extent - np.ptp(projected, axis=0)) / 2
        uvw = self.project(points)
        spans = []
        for u in np.linspace(0, 1, 4):
            dist = abs(uvw[:, 0] - u)
            k = min(len(dist) - 1, 7)
            band = 0.168 if u in (0.0, 1.0) else 0.055
            data = uvw[dist <= max(band, np.partition(dist, k)[k]), 1:]
            low, high = data.min(0), data.max(0)
            spans.append(np.r_[(low + high) / 2, np.maximum((high - low) * 0.53, 0.08)])
        self.spans = np.array(spans)

    def project(self, points):
        return (points @ self.axes.T - self.origin) / self.extent

    def bounds(self, t):
        if self.landmarks is not None:
            # Retain the fine outline independently of the editable rings.
            # Narrow transitions are then still available to the next cut.
            u = np.clip(t, 0, 1) * (len(self.spans) - 1)
            i = np.minimum(u.astype(int), len(self.spans) - 2)
            spans = self.spans[i] + (u-i)[:, None] * (self.spans[i+1] - self.spans[i])
        else:
            spans = splines.cr_basis(t, len(self.spans)) @ self.spans
        return spans[:, :2], np.maximum(spans[:, 2:], 0.065)

    def controls(self, slots):
        t = np.repeat(slots / 3, 4)
        center, half = self.bounds(t)
        side = np.tile([[-1, -1], [-1, 1], [1, -1], [1, 1]], (len(slots), 1))
        uvw = np.column_stack((t, center + side * half))
        return (self.origin + uvw * self.extent) @ self.axes

    def weights(self, points, slots):
        uvw = self.project(points)
        t = np.clip(uvw[:, 0], 0, 1)
        center, half = self.bounds(t)
        a, b = np.clip(0.5 + 0.5 * (uvw[:, 1:] - center) / half, -0.25, 1.25).T
        cross = np.column_stack(((1 - a) * (1 - b), (1 - a) * b, a * (1 - b), a * b))
        interpolate = profile_weights if self.landmarks is not None else longitudinal
        along = interpolate(t, slots / 3)
        return (along[:, :, None] * cross[:, None, :]).reshape(len(t), -1)


class SurfaceHandle(NamedTuple):
    vertex: int
    minimum: float
    width: float = 1.0


class Sections(Cage):
    """Transport a small set of fitted handles alongside the actual vertices."""

    divisions = 32

    @classmethod
    def infer(cls, s):
        centered = s.Vs - s.Vs.mean(0)
        size = np.max(abs(centered))
        if not size > 0:
            raise ValueError("Cage needs a selection with some extent")
        path = sweep(s, 3 * cls.divisions)
        if path is None:
            path = fork(s, cls.divisions)
        if path is None:
            path = recover(s, cls.divisions)
        if path is not None:
            return None, path
        frame = _fit_axes(centered / size, s.Es)
        axes = elbow(s.Vs, s.Es, frame)
        if axes is not None:
            return axes, None
        return None, profile(s.Vs, s.Es, frame, 3 * cls.divisions)

    def __init__(self, s, axes, previous=None, fit=None):
        self.s = s
        self.lo = s.Vs.min(0)
        self.labels = np.full(len(s.V0), -1)
        self.labels[s.chosen] = islands(s.Es, len(s.chosen))
        self.bent = axes is not None
        if self.bent:
            self.shape = Profile(s.Vs, axes)
            landmarks = None
        else:
            self.shape = fit if isinstance(fit, (Sweep, Fork)) else Straight(s.Vs, fit)
            landmarks = self.shape.landmarks
        # A split only reveals a ring. Its neighbours never have to move.
        self.adaptive = landmarks is not None
        initial = 5 if self.bent else 4
        self.keys: np.ndarray = (
            landmarks if landmarks is not None else np.arange(initial) * self.divisions
        )
        self.fixed = {0, int(self.keys[-1])}
        if self.bent:
            self.fixed.update((self.divisions, 2 * self.divisions))
        if isinstance(self.shape, Fork):
            stride = self.shape.stride
            self.fixed = {int(k) for k in self.keys if k % stride in (0, stride - 1)}
            self.junctions = {int(k) for addresses, _, _ in self.shape.joints for k in addresses}
        self.added = []
        # Integer addresses keep a stable correspondence to stored poses.
        # Their material coordinates can slide continuously between neighbours.
        self.coords = [
            np.arange(n + 1, dtype=float)
            for n in (self.divisions, self.divisions, self.keys[-1])
        ]
        # Only five material samples across each face are needed at a time.
        # Move unused samples to the chosen slide positions on demand.
        self.across = [np.array([0, self.divisions]) for _ in range(2)]
        self.pool = [np.linspace(0, self.divisions, 5, dtype=int) for _ in range(3)]
        if previous is not None and self.bent == previous.bent and self.forked == previous.forked and self.fixed == previous.fixed:
            self.keys, self.added = previous.keys, previous.added.copy()
            self.coords, self.across = previous.coords.copy(), previous.across.copy()
            self.pool = previous.pool.copy()
        # These controls follow material vertices, independent of loop addresses.
        self.local: tuple[SurfaceHandle, ...] = previous.local if previous is not None else ()
        self.rest = self._sample_profile()
        self.reset()

    def _sample_profile(self):
        # Preserve fractional loop positions when fitting to an edited mesh.
        # On a bend the upright shares one coordinate with the base.
        d = self.divisions
        corners = self.shape.controls(
            self.coords[2] / d
        ).reshape(-1, 4, 3)

        def sample(rows, across):
            side = self.coords[1][self.pool[1]] / d
            u, v = np.stack(np.meshgrid(across, side, indexing="ij")).reshape(2, -1)
            cross = np.column_stack(((1-u)*(1-v), (1-u)*v, u*(1-v), u*v))
            return (cross @ rows).reshape(-1, 3)

        body = sample(corners[d if self.bent else 0:], self.coords[0][self.pool[0]] / d)
        if not self.bent:
            return body
        upper = sample(corners[:d], self.coords[2][self.pool[2]+d] / d - 1)
        return np.vstack((upper, body))

    @property
    def forked(self):
        return isinstance(self.shape, Fork)

    @property
    def maximum(self):
        return 6 * self.shape.count if isinstance(self.shape, Fork) else 12

    @property
    def minimum(self):
        return len(self.fixed) if self.forked else 4 if self.bent else 3

    @property
    def n(self):
        return len(self.keys)

    def bind(self, source):
        self.source = source
        self.relief = None
        self.poses = self.rest.copy()
        self.binding = {}
        self.unfit = None
        self._layout()

    def _layout(self, preview=False):
        self.held_linear = np.eye(3)
        self.slots = self.coords[2][self.keys] / self.divisions
        self.first = int(np.searchsorted(self.slots, 1.0)) if self.bent else 0
        joint = int(np.searchsorted(self.slots, 2.0))
        # A bent cage consists of two blocks sharing a face. The upright's
        # bottom edge shares the top of the base, including every cut in it.
        heel = self.keys[self.first : joint + 1] - self.divisions
        self.faces = [
            (heel if i < self.first else self.across[0], self.across[1])
            for i in range(self.n)
        ]
        active, self.grids = [], []
        offset = 0
        for i, (u, v) in enumerate(self.faces):
            a = np.searchsorted(self.pool[2 if i < self.first else 0], u)
            b = np.searchsorted(self.pool[1], v)
            ids = self.keys[i] * 25 + a[:, None] * 5 + b
            active.append(ids.ravel())
            self.grids.append(np.arange(offset, offset + ids.size).reshape(ids.shape))
            offset += ids.size
        self.active = np.concatenate(active)
        if isinstance(self.shape, Fork):
            # Weld the common edges of the three faces. Each handle gets
            # one screen position and one editable degree of freedom.
            shared = np.arange(len(self.active))
            for roots in self.shape.seams(self.keys):
                for r, nxt in zip(roots, np.roll(roots,-1)):
                    shared[self.grids[r][-1]] = self.grids[nxt][0]
            unique, self.weld = np.unique(shared, return_inverse=True)
            self.active = self.active[unique]
            self.grids = [self.weld[grid] for grid in self.grids]
        self.C0 = self.rest[self.active]
        self.reference = self.poses[self.active]
        if self.local:
            vertices = [h.vertex for h in self.local]
            self.C0 = np.vstack((self.C0, self.s.V0[vertices]))
            self.reference = np.vstack((self.reference, self.source[vertices]))
        self.C = self.reference.copy()
        self._layout_wires(joint)
        if not preview:
            self.weights = self._weights(self.s.V0)

    def _layout_wires(self, joint):
        self.rings = np.array([f[[0, 0, -1, -1], [0, -1, 0, -1]] for f in self.grids])
        self.line_ids, self.directions = [], []

        def line(ids, axis, start=0):
            self.line_ids.append(ids)
            self.directions.append((axis, start))

        def column(i, j):
            if i < self.first:
                line(self.grids[i][:, j], 2, self.first)
            else:
                line(self.grids[i][:, j], 0)

        # Perimeters stay first so picking one can select the whole face.
        for i, face in enumerate(self.grids):
            line(face[0], 1)
            column(i, -1)
            line(face[-1], 1)
            column(i, 0)
        for i, face in enumerate(self.grids):
            for row in face[1:-1]:
                line(row, 1)
            for j in range(1, face.shape[1] - 1):
                column(i, j)
        self.rail_start = len(self.line_ids)

        def rails(block, start):
            for a in range(block.shape[1]):
                for b in range(block.shape[2]):
                    if a in (0, block.shape[1] - 1) or b in (0, block.shape[2] - 1):
                        line(block[:, a, b], 2, start)

        base = np.stack(self.grids[self.first :])
        if self.forked:
            self.spans = []
            for start, stop in self.runs():
                if stop - start < 2:  # standalone side of a shared palm
                    continue
                rails(base[start:stop],start)
                self.spans.extend(zip(self.rings[start:stop-1], self.rings[start+1:stop]))
            return
        rails(base, self.first)
        if self.bent:
            shared = base[: joint - self.first + 1, 0]
            rails(np.stack(self.grids[: self.first] + [shared]), 0)
        runs = self.rings[self.first :]
        self.spans = list(zip(runs[:-1], runs[1:]))
        if self.bent:
            cap = np.vstack(
                (self.rings[: self.first], self.rings[[self.first, joint], :2].ravel())
            )
            self.spans = list(zip(cap[:-1], cap[1:])) + self.spans

    def runs(self):
        starts = self.shape.roots(self.keys) if isinstance(self.shape, Fork) else [0]
        return zip(starts, [*starts[1:],self.n])

    def end_grids(self):
        if self.forked:
            return [self.grids[stop-1] for _,stop in self.runs() if self.keys[stop-1] not in self.junctions]
        return self.grids[0],self.grids[-1]

    def knots(self, axis):
        return self.keys if axis == 2 else self.across[axis]

    def face_coordinates(self, i, u, v):
        if i < self.first:
            a = self.coords[2][u + self.divisions] - self.divisions
        else:
            a = self.coords[0][u]
        return a, self.coords[1][v]

    def slide_targets(self):
        for axis in range(3):
            for index, key in enumerate(self.knots(axis)[1:-1], 1):
                # The last interior control can slide even when the cage
                # would be too sparse to dissolve it.
                if axis != 2 or key not in self.fixed:
                    yield axis, index

    def is_section(self, ids):
        """One perimeter selection or one complete cut, including a shared heel."""
        if any(np.array_equal(ids, np.sort(face.ravel())) for face in self.grids):
            return True
        return any(
            np.array_equal(ids, np.sort(self.slice_ids(axis, index)))
            for axis, index in self.slide_targets()
        )

    def slice_ids(self, axis, index):
        if axis == 2:
            parts = [self.grids[index].ravel()]
            if self.bent and self.divisions < self.keys[index] < 2 * self.divisions:
                parts.extend(
                    face[index - self.first] for face in self.grids[: self.first]
                )
        else:
            parts = [
                np.take(f, index, axis=axis)
                for f in self.grids[self.first if axis == 0 else 0 :]
            ]
        ids = np.concatenate(parts)
        return np.unique(ids) if self.forked else ids

    def _section_weights(self, points):
        if not isinstance(self.shape, (Sweep,Fork)):
            return self.shape.weights(points, self.slots)
        if points is self.s.V0:
            t, a, b = self.shape.material.T
            if self.forked:
                t = t / self.keys[-1]
        else:
            # Hidden samples already have exact material coordinates, even
            # after a slide. Never search for their nearest bend in space.
            t = np.repeat(self.coords[2] / self.keys[-1], 25)
            u, v = [self.coords[i][self.pool[i]] / self.divisions for i in (0, 1)]
            a = np.tile(np.repeat(u, 5), len(self.coords[2]))
            b = np.tile(v, len(t) // 5)
        along = profile_weights(t, self.coords[2][self.keys] / self.keys[-1])
        cross = np.column_stack(((1-a)*(1-b), (1-a)*b, a*(1-b), a*b))
        raw = (along[:, :, None] * cross[:, None, :]).reshape(len(t), -1)
        if isinstance(self.shape, Fork) and points is self.s.V0:
            self.shape.blend(raw, self.keys)
        return raw

    def add_surface_handle(self, vertex):
        for i, handle in enumerate(self.local):
            if handle.vertex == vertex:
                return len(self.active) + i
        edges = self.s.E
        neighbors = edges[(edges == vertex).any(1)].ravel()
        step = np.linalg.norm(self.s.V0[neighbors] - self.s.V0[vertex], axis=1)
        if not (step > 0).any():
            raise ValueError("Choose a point on a selected face")
        self.capture()
        self.local += (SurfaceHandle(vertex, 2 * np.median(step[step > 0])),)
        self._layout()
        return len(self.C) - 1

    def remove_surface_handles(self, selected):
        remove = selected[len(self.active):]
        if not remove.any():
            return False
        self.capture()
        self.local = tuple(h for h, drop in zip(self.local, remove) if not drop)
        self._layout()
        return True

    def scale_surface_handles(self, selected, factor):
        self.local = tuple(
            h._replace(width=float(np.clip(h.width * factor, 0.4, 3.0))) if change else h
            for h, change in zip(self.local, selected[len(self.active):])
        )
        self.weights = self._weights(self.s.V0)

    def _arch(self, base, handle):
        """Measure progress to the surrounding cage controls in each direction."""
        v = handle.vertex
        x = self.s.V0 - self.s.V0[v]
        arms = self.C0[:len(self.active)] - self.s.V0[v]
        lengths2 = (arms * arms).sum(1)
        # Each control defines a stopping plane perpendicular to its span.
        # The eighth norm rounds the corners where two stops meet. A distant
        # control in the same direction as a near one has little effect.
        axes = arms / np.maximum(lengths2, handle.minimum**2)[:, None]
        # A wide rail can pass close to the new handle with both of its
        # ends far away. Give the midpoint a softer stop, letting an arch
        # flow a little past the wire before it settles.
        edges = np.vstack([np.column_stack((line[:-1], line[1:])) for line in self.line_ids])
        a, b = arms[np.unique(np.sort(edges, axis=1), axis=0).T]
        mid = (a + b) / 2
        distance = np.linalg.norm(mid, axis=1)
        reach = distance + 0.2 * np.linalg.norm(a - b, axis=1)
        stops = mid / np.maximum(distance * reach, handle.minimum**2)[:, None]
        axes = np.vstack((axes, stops))

        squared = np.empty(len(x))
        for start in range(0, len(x), 8192):
            rows = slice(start, start + 8192)
            progress = x[rows] @ axes.T
            np.clip(progress, 0, 1, out=progress)
            for _ in range(3):
                np.square(progress, out=progress)
            squared[rows] = np.sqrt(np.sqrt(progress.sum(1)))
        t = np.minimum(squared, 1)
        # Zero slope at the crown and at the stops. The wheel adjusts
        # fullness without moving the boundary or changing peak travel.
        arch = (1 - t)**2 / (1 - 0.64 * t)
        arch /= arch + (1 - arch) / handle.width**3

        # Subdivide the field already carried by the surrounding cage.
        # Give a full vote to the main parents, fading out weak spline
        # tails. This keeps a wide opening from reaching through the back
        # or into another limb whose controls are nearby in space.
        parents = falloff.smooth(8 * base[v] / base[v].max())
        supply = base @ parents
        t = np.clip((supply - 0.1) / max(supply[v] - 0.1, 1e-12), 0, 1)
        arch *= eased_span(t, 0.12)
        arch[self.labels != self.labels[v]] = 0
        return arch

    def _weights(self, points):
        base = self._grid_weights(points)
        if not self.local or points is not self.s.V0:
            return base
        arches = np.column_stack([self._arch(base, h) for h in self.local])
        # Each arch reaches one at its own vertex. Their union keeps the
        # same height for a group drag, even where several arches overlap.
        if len(self.local) == 1:
            return np.column_stack((base * (1 - arches), arches))
        share = 1 - np.prod(1 - arches, axis=1, keepdims=True)
        split = arches.copy()
        # The difference of distances varies linearly on the segment and
        # blends more gently off it. Ease its endpoints so each handle owns
        # its vertex without a sharp change in slope right under the dot.
        vertices = [h.vertex for h in self.local]
        distances = [np.linalg.norm(points - points[v], axis=1) for v in vertices]
        for i, v in enumerate(vertices):
            for j in range(i):
                span = distances[j][v]
                if span == 0:
                    continue
                u = np.clip(0.5 + 0.5 * (distances[i] - distances[j]) / span, 0, 1)
                blend = u * u * (3 - 2 * u)
                split[:, i] *= 1 - blend * arches[:, j]
                split[:, j] *= 1 - (1 - blend) * arches[:, i]
        split /= np.maximum(split.sum(1, keepdims=True), 1e-30)
        return np.column_stack((base * (1 - share), split * share))

    def relax(self, before, strength, steps):
        super().relax(before, strength, steps)
        if self.local and self.relief is not None and self.relief is not before["relief"]:
            # Remove the motion at each handle across its entire arch.
            # Snapping just its vertex back would leave a small spike.
            at = self.relief[[h.vertex for h in self.local]]
            self.relief = self.relief - self.weights[:, len(self.active):] @ at

    def _grid_weights(self, points):
        raw = self._section_weights(points)
        if not self.binding and len(self.active) == self.n * 4:
            return raw
        mesh = points is self.s.V0
        result = np.empty((len(points),len(self.weld) if self.forked else len(self.active)))
        start = 0
        for i, key in enumerate(self.keys):
            block = raw[:, 4 * i : 4 * i + 4]
            weight = block.sum(1)
            keep = np.flatnonzero(np.abs(weight) > 1e-12)
            w = weight[keep, None]
            if key in self.binding:
                uv = self.binding[key][0 if mesh else 1][keep]
            else:
                uv = (
                    np.column_stack(
                        (
                            block[keep, 2] + block[keep, 3],
                            block[keep, 1] + block[keep, 3],
                        )
                    )
                    / w
                )

            def axis(t, knots):
                if len(knots) == 2:
                    return np.column_stack((1 - t, t))
                return longitudinal(t, knots / self.divisions)

            a, b = [
                axis(t, knots)
                for t, knots in zip(uv.T, self.face_coordinates(i, *self.faces[i]))
            ]
            width = a.shape[1] * b.shape[1]
            out = result[:, start : start + width]
            start += width
            out.fill(0)
            if len(keep):
                out[keep] = w * (a[:, :, None] * b[:, None, :]).reshape(
                    len(keep), width
                )
        if self.forked:
            # A vertex on the saddle can receive contributions from more
            # than one face of the same handle.
            combined = np.zeros((len(points),len(self.active)))
            for i, column in enumerate(self.weld):
                combined[:,column] += result[:,i]
            return combined
        return result

    def capacity(self, axis, index):
        lo, hi = self.knots(axis)[index : index + 2]
        limit = self.maximum - self.n if axis == 2 else 5 - len(self.across[axis])
        if axis == 2 and self.bent and self.divisions <= lo < 2 * self.divisions:
            limit = min(limit, 5 - len(self.faces[0][0]))
        return min(limit, int(hi - lo) - 1)

    def cut_values(self, axis, index, count=1, slide=0.0):
        lo, hi = self.knots(axis)[index : index + 2]
        n = min(self.capacity(axis, index), count)
        # Translate the group as a unit, keeping a sample clear of each end.
        values = np.rint(np.linspace(lo, hi, n + 2)[1:-1]).astype(int)
        if n:
            room = hi - values[-1] - 1 if slide > 0 else values[0] - lo - 1
            values += int(round(np.clip(slide, -1, 1) * room))
        return values

    def posed_samples(self):
        delta = self._change()
        # Surface handles shape the mesh inside a span, leaving its rails alone.
        delta = delta[:len(self.active)]
        poses = self.poses @ self.held_linear.T
        if delta.any():
            poses += self._weights(self.rest) @ delta
        poses[self.active] = self.C[:len(self.active)]
        if isinstance(self.shape, Fork):
            self.shape.join(poses)
        return poses

    def _sample_rows(self, axis, required, preview):
        # Keep the old rows where possible, including a dissolved row when
        # re-cutting. Only the unused rows may move. Remap the box reference
        # and refit coordinates too, so switching Q never replays an edit.
        old = self.pool[axis]
        if np.isin(required, old).all():
            return
        new = list(required)
        while len(new) < 5:
            new.append(
                max(
                    (k for k in old if k not in new),
                    key=lambda k: min(abs(k - j) for j in new),
                )
            )
        new = np.sort(new)
        pos = self.coords[axis]
        if axis == 2:
            pos = pos[self.divisions :]
        matrix = longitudinal(pos[new], pos[old])
        arm = slice(None)
        if axis == 2:
            arm = slice(None, self.divisions)
        elif axis == 0 and self.bent:
            arm = slice(self.divisions, None)

        def sample(data):
            out = data.copy()
            rows = np.moveaxis(
                out.reshape(-1, 5, 5, data.shape[1])[arm], 2 if axis == 1 else 1, -1
            )
            rows[:] = rows @ matrix.T
            return out

        self.pool[axis] = new
        self.poses = sample(self.poses)
        if preview:
            return
        self.rest = sample(self.rest)
        self.binding = {
            k: (mesh, sample(rest)) for k, (mesh, rest) in self.binding.items()
        }
        box = getattr(self.s, "other_cage", None)
        if isinstance(box, Cage) and box.fit_anchors is not None:
            box.fit_anchors = sample(box.fit_anchors)

    def _insert(self, axis, index, values, preview=False):
        knots = np.insert(self.knots(axis), index + 1, values)
        if axis == 2:
            self.keys = knots
            if self.bent:
                heel = knots[(knots >= self.divisions) & (knots <= 2 * self.divisions)]
                self._sample_rows(2, heel - self.divisions, preview)
            if not preview:
                self.added.extend(values)
        else:
            self.across[axis] = knots
            self._sample_rows(axis, knots, preview)
        self.unfit = None
        self._layout(preview)
        return np.concatenate(
            [self.slice_ids(axis, i) for i in range(index + 1, index + 1 + len(values))]
        )

    def _slide_blocks(self, axis, index):
        """Rows of corresponding material samples, including hidden ones.

        A rail of the upright ends on the top face of the base. A slide
        under the heel must propagate into that upright as well.
        """
        d = self.divisions
        ids = np.arange(len(self.rest)).reshape(-1, 5, 5)
        base = d if self.bent else 0
        if axis < 2:
            block = ids[base:] if axis == 0 else ids
            yield (
                self.pool[axis],
                self.across[axis],
                np.moveaxis(block, axis + 1, 0),
                False,
            )
        elif self.forked:
            for start,stop in self.runs():
                if start <= index < stop:
                    keys = self.keys[start:stop]
                    labels = np.arange(keys[0], keys[-1]+1)
                    yield labels, keys, ids[labels], False
        elif index < self.first:
            shared = ids[d + self.pool[2], 0, :]
            block = np.concatenate((ids[:d], shared[None]))
            yield np.arange(d + 1), self.keys[: self.first + 1], block, True
        else:
            yield (
                np.arange(base, len(ids)),
                self.keys[self.first :],
                ids[base:],
                self.bent,
            )
            if self.bent and self.keys[index] < 2 * d:
                heel = self.keys[(self.keys >= d) & (self.keys <= 2 * d)]
                yield self.pool[2] + d, heel, ids[:d].transpose(1, 0, 2), False

    def _slide_map(self, axis, index, fraction, preview):
        indices = np.atleast_1d(index)
        valid = set(self.slide_targets())
        if not all((axis, i) in valid for i in indices):
            raise ValueError("Choose an interior cage loop")
        old = self.coords[axis]
        labels_at_knots = self.knots(axis)
        new = old.copy()
        if fraction is None:
            # Dissolve one loop and recenter its hidden samples.
            left, _, right = labels_at_knots[index - 1 : index + 2]
            new[left : right + 1] = np.linspace(old[left], old[right], right - left + 1)
        else:
            if not np.isfinite(fraction):
                raise ValueError("Invalid slide position")
            # Move the group rigidly in material coordinates. Transport
            # hidden samples from the original cage once, even for adjacent cuts.
            at = old[labels_at_knots]
            space = group_space(at, indices, 1 if fraction > 0 else -1)
            offset = np.sign(fraction) * min(
                abs(fraction) * space, max(0.0, space - 0.25)
            )
            shifted = at.copy()
            shifted[indices] += offset
            new = np.interp(old, at, shifted)

        maps = []
        # Bent cages can span several blocks. Visit each affected block once.
        blocks = {}
        for i in indices:
            for block in self._slide_blocks(axis, i):
                blocks[tuple(block[0])] = block
        for labels, active, ids, linear in blocks.values():
            mask = (
                np.isin(labels, labels_at_knots[indices])
                if preview
                else new[labels] != old[labels]
            )
            if axis == 2 and self.adaptive:
                # Slide along the sampled silhouette, even between sparse rings.
                active = labels
            knots = old[active]
            t = new[labels[mask]]
            if linear:
                k = np.clip(knots.searchsorted(t) - 1, 0, len(knots) - 2)
                f = ((t - knots[k]) / (knots[k + 1] - knots[k]))[:, None]
                eye = np.eye(len(active))
                matrix = (1 - f) * eye[k] + f * eye[k + 1]
            else:
                matrix = longitudinal(t, knots)
            maps.append((ids[mask], ids[labels.searchsorted(active)], matrix))

        def remap(data):
            result = data.copy()
            for dst, src, matrix in maps:
                result[dst] = np.einsum("ij,j...->i...", matrix, data[src])
            return result

        return new, remap

    def slide_preview(self, axis, index, fraction, poses):
        coord, remap = self._slide_map(axis, index, fraction, True)
        trial = copy(self)
        trial.coords = self.coords.copy()
        trial.coords[axis] = coord
        trial.C = np.vstack((remap(poses)[self.active], self.C[len(self.active):]))
        return trial

    def slide_loop(self, axis, index, fraction):
        self._reposition(axis, index, fraction)
        self._layout()

    def _reposition(self, axis, index, fraction):
        # Capture once, before either moving or dissolving the loop.
        coord, remap = self._slide_map(axis, index, fraction, False)
        self.capture()
        if np.array_equal(coord, self.coords[axis]):
            return
        self.coords[axis] = coord
        self.poses = remap(self.poses)
        self.rest = remap(self.rest)
        self.binding = {
            key: (mesh, remap(samples)) for key, (mesh, samples) in self.binding.items()
        }
        # As for refit, a new fitted reference invalidates the box's old
        # anchor positions without changing the underlying deformation.
        self.source = self.source.copy()
        self.unfit = None

    def cut_preview(self, axis, index, values, poses):
        # Share immutable mesh data. Only build the prospective cage wire,
        # never the vertex weight matrix, while the pointer is moving.
        trial = copy(self)
        trial.poses = poses
        trial.across = self.across.copy()
        trial.pool = self.pool.copy()
        ids = trial._insert(axis, index, values, preview=True)
        return trial.wires(ids)

    def wires(self, ids):
        selected = np.zeros(len(self.C), bool)
        selected[ids] = True
        return self.lines(
            [i for i, line in enumerate(self.line_ids) if selected[line].all()]
        )

    def cut(self, axis, index, values):
        if not len(values):
            return None
        self.capture()
        return self._insert(axis, index, values)

    def resize_across(self, axis, step, index):
        if step > 0:
            return self.cut(axis, index, self.cut_values(axis, index))
        if not 0 < index < len(self.across[axis]) - 1:
            return None
        self._reposition(axis, index, None)
        self.across[axis] = np.delete(self.across[axis], index)
        self.unfit = None
        self._layout()
        return np.array([], int)

    def can_restore(self):
        return (
            self.unfit is not None
            and not self._change().any()
            and np.array_equal(self.held_linear, np.eye(3))
        )

    def refit(self, shown=None):
        """Rebind transverse coordinates to a local envelope at each station.

        Keep the deformation before reach and protection. The measured frame
        follows the edited control plane, so rotated and bent poses work too.
        """
        self.capture()
        if self.unfit is not None:
            self.poses, self.binding = self.unfit
            self.unfit = None
        else:
            # History and the previous fit may still use the old arrays.
            before = self.poses, self.binding
            self.poses, self.binding = self.poses.copy(), self.binding.copy()
            visible = self.source if shown is None else shown
            profile = (
                self._section_weights(self.s.V0)
                .reshape(len(self.s.V0), self.n, 4)
                .sum(2)
            )
            for i, key in enumerate(self.keys):
                if self.forked and key in self.junctions:
                    # Moving a shared edge to fit just one arm would
                    # separate it from the other face of the junction.
                    continue
                ids = self.rings[i]
                corners = self.C[ids]
                center = corners.mean(0)
                frame = np.array([[-1, -1, 1, 1], [-1, 1, -1, 1]]) @ corners / 4
                singular = np.linalg.svd(frame, compute_uv=False)
                if singular[-1] < max(self.s.size * 1e-5, singular[0] * 0.03):
                    continue
                inverse = np.linalg.pinv(frame)
                influence = profile[self.s.chosen, i]
                members = self.s.chosen[influence >= max(0.08, 0.89 * influence.max())]
                if len(members) < 5:
                    continue
                sample = (visible[members] - center) @ inverse
                lo, hi = sample.min(0), sample.max(0)
                if np.any(hi - lo < 0.25):
                    continue
                mid = np.clip(0.5 * (lo + hi), -0.35, 0.35)
                half = np.clip(0.525 * (hi - lo), 0.55, 1.45)
                norm = (sample - mid) / half
                # Use diagonal support to distinguish a square section from
                # a rounded one. Round only sides that have interior handles.
                support = np.max(np.abs(norm).sum(1))
                bend = np.clip((1.92 - support) * 0.7, 0, 0.4)
                k = bend * np.array(
                    [len(self.faces[i][1]) > 2, len(self.faces[i][0]) > 2]
                )

                def coords(points):
                    q = ((points - center) @ inverse - mid) / half
                    uv = np.clip(q, -1, 1)
                    for _ in range(6):
                        uv = np.clip(q / np.sqrt(1 - k * uv[:, ::-1] ** 2), -1, 1)
                    return 0.5 * (uv + 1)

                u, v = self.pool[2 if i < self.first else 0], self.pool[1]
                u, v = self.face_coordinates(i, u, v)
                square = (
                    np.stack(np.meshgrid(u, v, indexing="ij"), axis=-1).reshape(-1, 2)
                    * (2 / self.divisions)
                    - 1
                )
                cross = square * np.sqrt(1 - k * square[:, ::-1] ** 2)
                self.poses[25 * key : 25 * (key + 1)] = (
                    center + (mid + half * cross) @ frame
                )
                self.binding[key] = coords(visible), coords(before[0])
            if self.adaptive:
                # Carry the adjustment down the hidden rails as well. A
                # change at just one sample would draw a spike at the ring.
                delta = (self.poses - before[0]).reshape(-1, 25*3)[self.keys]
                blend = profile_weights(self.coords[2] / self.divisions, self.slots)
                self.poses = before[0] + (blend @ delta).reshape(-1, 3)
            self.unfit = before
        # Mark a new box input even if only the controls changed. Keep the
        # exact same coordinates so Q never replays a previous box edit.
        self.source = self.source.copy()
        self._layout()

    def _change(self):
        return self.C - self.reference @ self.held_linear.T

    def capture(self):
        delta = self._change()
        if not delta.any() and np.array_equal(self.held_linear, np.eye(3)):
            if self.relief is not None:
                self.source = self.source + self.relief
                self.relief = None
            return
        self.source = self.s.V0 + self.displacement()
        self.relief = None
        self.unfit = None
        self.poses = self.posed_samples()
        self.reference = self.C.copy()
        self.held_linear = np.eye(3)

    def removable(self):
        return (
            [i for i, key in enumerate(self.keys) if key not in self.fixed]
            if self.n > self.minimum
            else []
        )

    def resize(self, step, across=False, index=None):
        if step > 0:
            if self.n >= self.maximum:
                return None
            if index is None:
                index = int(np.argmax(np.diff(self.keys)))
            return (
                index + 1
                if self.cut(2, index, self.cut_values(2, index)) is not None
                else None
            )
        else:
            choices = self.removable()
            if not choices:
                return None
            if index is None:
                index = (
                    int(np.searchsorted(self.keys, self.added[-1]))
                    if self.added
                    else choices[-1]
                )
            if index not in choices:
                return None
            self._reposition(2, index, None)
            key = self.keys[index]
            self.keys = np.delete(self.keys, index)
            if key in self.added:
                self.added.remove(key)
        self.unfit = None
        self._layout()
        return index

    def count(self):
        return f"Fitted    {len(self.C)} handles"

    def line_knots(self, i):
        axis, start = self.directions[i]
        values = self.knots(axis)[start : start + len(self.line_ids[i])]
        values = self.coords[axis][values]
        return (values - values[0]) / (values[-1] - values[0])

    def lines(self, indices=None):
        t = np.linspace(0, 1, 49)
        # Parallel wires have the same knots. Share their interpolation
        # within this draw, including temporary cut and slide previews.
        bases = {}

        def weights(i, interpolate):
            key = (*self.directions[i], len(self.line_ids[i]), interpolate)
            if key not in bases:
                bases[key] = interpolate(t, self.line_knots(i))
            return bases[key]

        lines = []
        for i in range(len(self.line_ids)) if indices is None else indices:
            ids = self.line_ids[i]
            if len(ids) == 2 and not (self.forked and i >= self.rail_start):
                lines.append(
                    self.C[ids[0]] + t[:, None] * (self.C[ids[1]] - self.C[ids[0]])
                )
            elif self.adaptive and i >= self.rail_start:
                # Include hidden sections so the wire shows where a new
                # control will land even at a sharp change in width.
                start = self.directions[i][1]
                lo, hi = self.keys[[start,start+len(ids)-1]]
                # Both endpoints of an internal span can be welded. Read
                # the column from this rail's local face before welding.
                if self.forked:
                    a, b = np.argwhere(self.grids[start] == ids[0])[0]
                    column = 5 * np.searchsorted(self.pool[0], self.across[0][a])
                    column += np.searchsorted(self.pool[1], self.across[1][b])
                else:
                    column = self.active[ids[-1]] % 25
                samples = self.poses[lo*25+column:(hi+1)*25:25] @ self.held_linear.T
                at = (self.coords[2][lo:hi+1] - lo) / (hi-lo)
                delta = self.C[ids] - self.reference[ids] @ self.held_linear.T
                rail = np.column_stack([np.interp(t, at, c) for c in samples.T])
                lines.append(rail + weights(i, profile_weights) @ delta)
            elif self.bent and i >= self.rail_start:
                knots = self.line_knots(i)
                lines.append(
                    np.column_stack([np.interp(t, knots, c) for c in self.C[ids].T])
                )
            else:
                lines.append(weights(i, longitudinal) @ self.C[ids])
        return np.array(lines)

    def displacement(self):
        delta = (
            self.source @ self.held_linear.T - self.s.V0 + self.weights @ self._change()
        )
        if self.relief is not None:
            delta += self.relief
        return delta
