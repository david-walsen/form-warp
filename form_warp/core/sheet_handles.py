# SPDX-License-Identifier: GPL-3.0-or-later

"""Editable Sheet for Form Warp."""

from copy import copy

import numpy as np

from . import falloff
from . import sheet_fit
from .splines import natural_basis
from .span_handles import Spans, shoulder, span_basis, tight_profile


IDENTITY = np.eye(3)


def grid(u, v):
    return np.stack(np.meshgrid(u, v, indexing="ij"), axis=-1).reshape(-1, 2)


def stations(count):
    return np.arange(count) / (count - 1)


def subdivide(t):
    out = np.empty(2 * len(t) - 1)
    out[::2] = t
    out[1::2] = (t[1:] + t[:-1]) * 0.5
    return out


def fair_patch(uv, displacements, n=17):
    """Interpolate irregular pins in the original patch coordinates.

    Minimize squared second differences along both directions. Diagonalize
    each axis separately, leaving just the pin constraints and four free
    bilinear modes. A uniform spline grid keeps the result editable as a
    normal retained layer regardless of how the user slid the lines.
    """
    t = stations(n)
    second = np.diff(np.eye(n), n=2, axis=0)
    energy, modes = np.linalg.eigh(second.T @ second)
    u, v = (natural_basis(x, t)[0] @ modes for x in uv.T)
    pins = (u[:, :, None] * v[:, None, :]).reshape(len(uv), -1)
    costs = (energy[:, None] + energy[None, :]).ravel()
    free = costs < 1e-10
    null = pins[:, free]
    response = np.divide(pins, costs, out=np.zeros_like(pins), where=~free)
    system = np.block([[response @ pins.T, null], [null.T, np.zeros((4, 4))]])
    rhs = np.vstack((displacements, np.zeros((4, 3))))
    solution = np.linalg.solve(system, rhs)
    coeff = response.T @ solution[:-4]
    coeff[free] = solution[-4:]
    # Coalescent pins can make an exact smooth interpolant ill-conditioned.
    # In that case use the existing interpolating grid.
    if not np.allclose(pins @ coeff, displacements, atol=1e-9):
        raise np.linalg.LinAlgError("Unresolved patch pins")
    values = np.einsum("ia,abk,jb->ijk", modes, coeff.reshape(n, n, 3), modes)
    return t, values.reshape(-1, 3)


class PointSlide:
    """Move one crossing along a rail, easing to zero at the four neighbors.

    A new grid coordinate maps into the previous grid by a smooth shear.
    The maximum derivative of smootherstep is 1.875. Limiting one slide
    to 40% of the gap leaves the map strictly increasing everywhere.
    """

    def __init__(self, stations, indices, axis, delta):
        self.axis = axis
        self.delta = delta
        self.center = np.array([t[i] for t, i in zip(stations, indices)])
        self.left = np.array(
            [t[i] - t[i - 1] if i else 1 for t, i in zip(stations, indices)]
        )
        self.right = np.array(
            [
                t[i + 1] - t[i] if i + 1 < len(t) else 1
                for t, i in zip(stations, indices)
            ]
        )

    def bump(self, x, k):
        d = x - self.center[k]
        width = np.where(d < 0, -self.left[k], self.right[k])
        u = np.clip(d / width, 0.0, 1.0)
        return 1 - falloff.smooth(u), -30 * u**2 * (1 - u) ** 2 / width

    def previous(self, uv):
        a = self.axis
        out = uv.copy()
        out[:, a] += (
            self.delta * self.bump(uv[:, a], a)[0] * self.bump(uv[:, 1 - a], 1 - a)[0]
        )
        return out

    def bind(self, uv, jac):
        """Invert once per slide, carrying the original surface derivatives."""
        a = self.axis
        inside = np.all(
            (uv > self.center - self.left) & (uv < self.center + self.right), axis=1
        )
        t = uv[inside, a]
        side, ds = self.bump(uv[inside, 1 - a], 1 - a)
        lo = t - max(self.delta, 0) * side
        hi = t - min(self.delta, 0) * side
        for _ in range(44):
            mid = (lo + hi) * 0.5
            below = mid + self.delta * side * self.bump(mid, a)[0] < t
            lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
        out = uv.copy()
        out[inside, a] = (lo + hi) * 0.5
        w, dw = self.bump(out[inside, a], a)
        result = jac.copy()
        result[inside, a] = (
            jac[inside, a] - (self.delta * w * ds)[:, None] * jac[inside, 1 - a]
        ) / (1 + self.delta * dw * side)[:, None]
        return out, result


class EditSamples:
    """Sample a tensor product of natural cubic splines through the handle displacements."""

    def __init__(self, uv, stations, subdivisions):
        u, v = stations
        self.bands = {}
        self.u, self.du = span_basis(uv[:, 0], u, subdivisions)
        self.v, self.dv = span_basis(uv[:, 1], v, subdivisions)

    def points(self, values):
        return sheet_fit.sample(self.u, self.v, values - values[0]) + values[0]

    def tangents(self, values, rows=slice(None)):
        return np.stack(sheet_fit.sample_tangents(
            self.u[rows], self.v[rows], self.du[rows], self.dv[rows], values
        ))


def frame(samples, rest=None):
    p, du, dv = samples
    normal = np.cross(du, dv)
    length = np.sqrt(np.einsum("ij,ij->i", du, du))
    area = np.sqrt(np.einsum("ij,ij->i", normal, normal))
    # A scale gesture can pass through zero. Drop offsets along missing
    # directions on the patch. Outside, an undefined turn means no rotation.
    flat = area <= 1e-12 * length * np.sqrt(np.einsum("ij,ij->i", dv, dv))
    if flat.any():
        if rest is None:
            length[length == 0] = 1.
            normal[flat] = 0
        else:
            du = du.copy()
            du[flat], normal[flat] = rest[0][flat], rest[2][flat]
            length[flat] = 1.
        area[flat] = 1.
    along = du / length[:, None]
    normal /= area[:, None]
    return p, (along, np.cross(normal, along), normal)


def _tangents(basis, jac, values, rows=slice(None)):
    samples = basis.tangents(values, rows)
    if jac is not None:
        samples[1:] = np.einsum("nij,inc->jnc", jac[rows], samples[1:])
    return samples


class ReachBand:
    """Bind a block outside the patch only when Reach first covers it."""

    SIZE = 8192

    def __init__(self, guide, uv):
        fit = sheet_fit.SurfaceFit(uv, guide.fit_shape)
        self.base = np.stack(fit.samples(guide.base_controls))
        self.smooth = EditSamples(uv, guide.uniform, 1).tangents(guide.smooth_controls)
        if guide.fidelity != 1:
            self.base = self.smooth + guide.fidelity * (self.base - self.smooth)
        self.rest = frame(self.base)
        # A point slide changes the coordinates in which all later edits
        # were authored. Replay it in order when sampling retained layers.
        self.domains = [(uv, None)]
        jac = np.broadcast_to(np.eye(2), (len(uv), 2, 2))
        for slide in guide.slides:
            uv, jac = slide.bind(uv, jac)
            self.domains.append((uv, jac))
        self.jac = self.domains[-1][1]
        self.active = EditSamples(uv, guide.stations, guide.subdivisions)
        self.layers = None
        self.held = None

    def retain(self, layers):
        if self.layers is layers:
            return
        held = None
        for (level, u, v, n), values in layers.items():
            uv, jac = self.domains[level]
            basis = EditSamples(uv, (np.asarray(u), np.asarray(v)), n)
            samples = _tangents(basis, jac, values)
            held = samples if held is None else held + samples
        self.layers, self.held = layers, held


class Sheet(Spans):
    """A grid of controls spanning the patch between four corners on its rim."""

    min_gap = 0.055
    name, RANGE, EDITS, ADJUST = (
        "Sheet",
        (3, 6),
        ("C", "base_linear", "held_linear", "crown"),
        {"B": "crown", "L": "relax"},
    )
    DETAIL, ENDS, HINT = (
        ("smooth", "fine height"),
        "rim",
        "    Alt+click line    K place corners",
    )

    def __init__(self, s, previous=None):
        if s.Fs is None:
            raise ValueError("A Sheet needs faces")
        if previous is not None:
            # Keep the corner choices and the material locations of cuts
            # and individual point slides. Only the underlying surface changes.
            self.s, self.detail = s, previous.detail
            self.rim, self.corners = previous.rim, previous.corners.copy()
            self.infer(previous=previous)
            return
        try:
            self.rim = sheet_fit.topology(s.Fs, len(s.Vs))[1]
        except ValueError:
            raise ValueError(
                "A Sheet needs a selection whose open rim is one loop"
            ) from None
        if len(s.Vs) == len(self.rim):
            raise ValueError("A Sheet needs a patch more than one face wide")
        # A capped limb is also a disk topologically. Beyond a hemisphere's
        # area for this perimeter, a square boundary map crowds the far end
        # into a tiny region and leaves whole rows of the fit unsupported.
        rim = s.Vs[self.rim]
        perimeter = np.linalg.norm(rim - np.roll(rim, 1, axis=0), axis=1).sum()
        a, b, c = s.Vs[s.Fs].transpose(1, 0, 2)
        twice_area = np.linalg.norm(np.cross(b - a, c - a), axis=1).sum()
        if np.pi * twice_area > perimeter**2:
            raise ValueError("Selection wraps around an end. Select an open patch for Sheet")
        self.corners = sheet_fit.find_corners(rim)[0]
        # Two sharp turns may refine to the same vertex. Fit all four
        # sides together in that case, with distinct endpoints by design.
        if len(set(self.corners.tolist())) < 4:
            self.corners = sheet_fit.find_corners(rim, "chords")[0]
        self.s, self.detail = s, True
        self.infer()

    def infer(self, counts=None, previous=None):
        """Fit the neutral surface and bind the mesh, including its surroundings."""
        s = self.s
        sides = sheet_fit.sides(self.rim, self.corners)
        uv = sheet_fit.stations(s.Es, len(s.Vs), sides, "perimeter")[0]
        spans = sheet_fit.spans(s.Vs, sides)
        self.long = int(spans.argmax())
        self.elongated = spans.max() >= 1.5 * spans.min()
        self.base_counts = counts or sheet_fit.counts(uv, s.Vs, spans)
        # The editable grid controls the broad form. A separate, fair fit
        # follows curvature between those controls, even on a reopened warp.
        self.fit_shape = tuple(max(7, n + 3) for n in self.base_counts)
        fitted = sheet_fit.SurfaceFit(uv, self.fit_shape)
        self.base_controls = fitted.fit(s.Vs)
        self.uniform = tuple(stations(n) for n in self.base_counts)
        self.smooth_controls = sheet_fit.SurfaceFit(
            grid(*self.uniform), self.fit_shape
        ).points(self.base_controls)
        # Check the fitted grid before extrapolating to the surrounding mesh.
        center = (s.Vs.min(0) + s.Vs.max(0)) / 2
        diameter = np.linalg.norm(np.ptp(s.Vs, axis=0))
        if not (np.linalg.norm(self.smooth_controls - center, axis=1) <= diameter).all():
            raise ValueError("Sheet controls extend too far outside the selection")
        self.origin = self.smooth_controls[0]
        u, v = uv.T
        self.edge = np.minimum.reduce([u, 1 - u, v, 1 - v])[s.near]
        self.out = np.flatnonzero(~s.sel)
        # A growing Reach then visits a contiguous prefix of the samples.
        # Mesh indices, the selected patch and its UV order stay unchanged.
        if len(self.out) and hasattr(s, "dist"):
            self.out = self.out[np.argsort(s.dist[self.out], kind="stable")]
        self.uv = uv
        # Validate projection while fitting, but keep only two coordinates
        # per outside vertex. Never build full-mesh spline matrices here.
        self.around = np.empty((len(self.out), 2))
        for start in range(0, len(self.out), ReachBand.SIZE):
            rows = slice(start, start + ReachBand.SIZE)
            ids = self.out[rows]
            self.around[rows] = sheet_fit.project(
                self.base_controls, self.fit_shape, s.V0[ids], uv[s.near[ids]],
                surface=sheet_fit.SurfaceFit,
            )
        self.base = np.stack(fitted.samples(self.base_controls))
        del fitted
        self.smooth = EditSamples(self.uv, self.uniform, 1).tangents(self.smooth_controls)
        self.blend = 0.
        # Tangential jitter in the parameterization is not curvature.
        # Shrink the extra fit when its lateral correction is no larger
        # than the unexplained scatter. Keep resolved normal detail.
        delta = self.base[0] - self.smooth[0]
        noise = s.Vs - self.base[0]
        normal = frame(self.smooth)[1][2]
        energy = np.sum(delta * delta)
        lateral = noise - normal * sheet_fit.dots(noise, normal)[:, None]
        scatter = np.sum(lateral * lateral)
        self.fidelity = 1.
        if energy and scatter:
            height = np.sum(sheet_fit.dots(delta, normal)**2)
            self.fidelity = 1 - min(1., scatter / energy) * max(0., 1 - height / energy)
            self.base = self.smooth + self.fidelity * (self.base - self.smooth)
        p, axes = frame(self.base)
        if not np.all(np.any(axes[2], axis=1)):
            raise ValueError("Sheet has no stable tangent plane")
        self.offsets = np.column_stack([((s.Vs - p) * axis).sum(1) for axis in axes])

        self.slides = []
        self.edit_uv, self.jac = self.uv, None
        self._clear_edits()
        if previous is None:
            self._set_grid(tuple(stations(n) for n in self.base_counts))
        else:
            self.slides = previous.slides.copy()
            for slide in self.slides:
                jac = self.jac if self.jac is not None else np.broadcast_to(
                    np.eye(2), (len(self.uv), 2, 2)
                )
                self.edit_uv, self.jac = slide.bind(self.edit_uv, jac)
            self._set_grid(previous.stations)

    def _clear_edits(self):
        self.base_linear = IDENTITY.copy()
        self.held_linear = IDENTITY.copy()
        self.held = None
        self.layers = {}
        self.preview_lines = None

    def _surface(self, uv):
        # Keep one compact spline per edited layout. Arbitrary slide
        # positions need not belong to a predetermined sampling lattice.
        result = np.zeros((len(uv), 3))
        for depth in range(len(self.slides), -1, -1):
            for (level, u, v, n), values in self.layers.items():
                if level == depth:
                    result += EditSamples(uv, (np.asarray(u), np.asarray(v)), n).points(
                        values
                    )
            if depth:
                uv = self.slides[depth - 1].previous(uv)
        base = sheet_fit.SurfaceFit(uv, self.fit_shape).points(self.base_controls)
        if self.blend or self.fidelity != 1:
            smooth = EditSamples(uv, self.uniform, 1).points(self.smooth_controls)
            base = smooth + (1 - self.blend) * self.fidelity * (base - smooth)
        return base, result

    def set_profile(self, conform):
        """After a cut or slide, a new knot may lie between the original pins."""
        blend = 0. if self.detail else conform
        if self.blend == blend:
            return
        self.blend = blend
        knots = grid(*self.stations)
        base, _ = self._surface(np.vstack((knots, self.line_uv)))
        controls, self.drawn_base = np.split(base, [len(knots)])
        # Keep the authored displacement independent of the Conform dial.
        self.C = self.C + (controls - self.C0) @ self.base_linear.T
        self.C0 = controls

    def _set_grid(self, locations):
        self.stations = locations
        u, v = locations
        counts = self.counts = [len(u), len(v)]
        self.directions = [(1, 0)] * len(u) + [(0, 0)] * len(v)
        knots = grid(u, v)
        # Refine in uniform spline coordinates. Evaluate at physical
        # stations only when sampling the surface and its tangents.
        uniform = tuple(stations(n) for n in counts)
        self.refined = tuple(subdivide(t) for t in uniform)
        self.refine = tuple(
            natural_basis(t, k)[0] for t, k in zip(self.refined, uniform)
        )
        self.crown = np.zeros((*counts, 2))
        t = self.line_t = np.linspace(0, 1, 33)
        lines = np.concatenate((grid(u, t), grid(v, t)[:, ::-1]))
        self.line_uv = lines
        self._sample_grid(1)

        on_guide, held_guide = self._surface(np.concatenate((knots, lines)))
        self.C0, self.drawn_base = np.split(on_guide, [len(knots)])
        self.held_controls, self.drawn_held = np.split(held_guide, [len(knots)])
        self.C = self._anchor()

    def _sample_grid(self, subdivisions):
        self.subdivisions = subdivisions
        self.active = EditSamples(self.edit_uv, self.stations, subdivisions)
        self.guide_lines = EditSamples(self.line_uv, self.stations, subdivisions)

    def _anchor(self):
        return self._base_points(self.C0) + self.held_controls @ self.held_linear.T

    def _base_points(self, points):
        if np.array_equal(self.base_linear, IDENTITY):
            return points
        return (points - self.origin) @ self.base_linear.T + self.origin

    def transform_all(self, before, matrix):
        """Carry the shape between handles through an all-handle rotation or scale."""
        linear = matrix[:3, :3]
        self.base_linear = linear @ before["base_linear"]
        self.held_linear = linear @ before["held_linear"]

    def prepare_relax(self, before):
        # Uniform grids already interpolate smoothly in the original domain.
        if not self.slides and all(
            np.allclose(t, stations(len(t))) for t in self.stations
        ):
            return None

        uv = np.vstack((grid(*self.stations), self.line_uv))
        for slide in reversed(self.slides):
            uv = slide.previous(uv)
        controls = self.C - self._base_points(self.C0)
        try:
            t, values = fair_patch(uv[: len(self.C)], controls)
        except np.linalg.LinAlgError:
            return None
        wires = EditSamples(uv[len(self.C) :], (t, t), 1).points(values)
        # Evaluate the high-resolution target only once per adjustment.
        # Bound temporary memory for dense meshes.
        samples = np.empty_like(self.base)
        for i in range(0, len(self.uv), 8192):
            part = slice(i, i + 8192)
            samples[:, part] = EditSamples(self.uv[part], (t, t), 1).tangents(values)
        # Preserve references for right-click. Preview always replaces
        # these arrays and never modifies the originals.
        for name in ("layers", "held", "drawn_held", "held_controls"):
            before[name] = getattr(self, name)
        return (0, tuple(t), tuple(t), 1), values, samples, controls, wires

    def relax(self, before, strength, target=None):
        """Ease retained bends into a smooth surface pinned at visible controls."""
        keep = 1 - strength
        self.crown = keep * before["crown"]
        linear = keep * before["held_linear"]
        if target is None:
            # _movement adds the missing displacement back through the
            # visible controls, so only the shape between them changes.
            self.held_linear = linear
            return
        if not strength:
            for name in (
                "layers",
                "held",
                "drawn_held",
                "held_controls",
                "held_linear",
            ):
                setattr(self, name, before[name])
            return
        key, values, samples, controls, wires = target
        self.held_linear = IDENTITY.copy()
        self.layers = (
            {k: v @ linear.T for k, v in before["layers"].items()} if keep else {}
        )
        self.layers[key] = self.layers.get(key, 0) + strength * values
        self.held = strength * samples
        if before["held"] is not None and keep:
            self.held += before["held"] @ linear.T
        self.drawn_held = before["drawn_held"] @ linear.T + strength * wires
        self.held_controls = before["held_controls"] @ linear.T + strength * controls

    def crown_targets(self, chosen):
        """A selected ridge controls its cross section. Single handles affect both axes."""
        mask = np.zeros(self.counts, bool)
        mask.flat[chosen] = True
        rows, cols = mask.all(axis=1), mask.all(axis=0)
        single = mask & ~rows[:, None] & ~cols[None, :]
        targets = np.stack((single | rows[:, None], single | cols[None, :]), axis=2)
        targets[[0, -1], :, 0] = False
        targets[:, [0, -1], 1] = False
        return targets

    def _ridge_height(self, net, axis):
        # Distance above the chord at the actual station. Sliding a row
        # on a tilted plane must not give the plane an artificial crown.
        net = net.swapaxes(0, axis)
        t = self.stations[axis]
        f = ((t[1:-1] - t[:-2]) / (t[2:] - t[:-2]))[:, None, None]
        height = net[1:-1] - ((1 - f) * net[:-2] + f * net[2:])
        if not self.slides:
            return height
        # A single crossing can move sideways from the chord. Only its
        # normal component is arch height. Ignore collapsed neighborhoods.
        along = net[2:] - net[:-2]
        across = np.gradient(net[1:-1], axis=1)
        normal = np.cross(along, across)
        length = np.linalg.norm(normal, axis=-1, keepdims=True)
        normal = np.divide(normal, length, out=np.zeros_like(normal), where=length > 0)
        return normal * np.sum(height * normal, axis=-1, keepdims=True)

    def _tighten(self, moved):
        # Past the old limit, lowering the midpoints alone causes an
        # inflection near the feet. Add quarter stations only when needed.
        if self.subdivisions < 4:
            self._sample_grid(4)
            self.quarters = tuple(
                natural_basis(t, k)[0]
                for t, k in zip(map(subdivide, self.refined), self.refined)
            )
            self.across = tuple(q @ r for q, r in zip(self.quarters, self.refine))
        moved = np.einsum("ia,abk,jb->ijk", self.quarters[0], moved, self.quarters[1])
        # Target curvature falls linearly to zero a quarter-span from the
        # apex. Matching the straight flanks there gives slope 12/11.
        _, correction = tight_profile()
        net = self.C.reshape(*self.counts, 3)
        for axis in (0, 1):
            amount = self.crown[:, :, axis].swapaxes(0, axis)[1:-1, :, None]
            height = self._ridge_height(net, axis)
            lift = height * np.maximum(-1 - amount, 0)
            across = np.einsum("ijc,kj->ikc", lift, self.across[1 - axis])
            view = moved.swapaxes(0, axis)
            for k, weight in enumerate(correction, 1):
                view[k:-4:4] += weight * across
                view[8 - k :: 4] += weight * across
        return moved

    def _movement(self):
        delta = self.C - self._anchor()
        # A natural cubic through its own midpoint samples is the same
        # spline. Only Crown needs to move those samples independently.
        if self.subdivisions == 1:
            if not np.any(self.crown):
                return delta
            self._sample_grid(2)
        u, v = self.refine
        moved = np.einsum("ia,abk,jb->ijk", u, delta.reshape(*self.counts, 3), v)
        if np.any(self.crown):
            # Extend each arch height toward the two neighboring midpoints.
            # Keep transverse profiles independent, even where two ridges cross.
            net = self.C.reshape(*self.counts, 3)
            for axis in (0, 1):
                height = self._ridge_height(net, axis)
                amount = self.crown[:, :, axis].swapaxes(0, axis)[1:-1, :, None]
                lift = height * shoulder(amount)
                shoulders = np.einsum("ijc,kj->ikc", lift, self.refine[1 - axis])
                view = moved.swapaxes(0, axis)
                view[1:-2:2] += shoulders
                view[3::2] += shoulders
        if self.subdivisions == 4 or np.any(self.crown < -1):
            moved = self._tighten(moved)
        return moved.reshape(-1, 3)

    def resize(self, step, across):
        counts = list(self.counts)
        axis = self.long ^ across
        counts[axis] = int(np.clip(counts[axis] + step, *self.RANGE))
        if counts == self.counts:
            return
        self.set_stations(axis, stations(counts[axis]))

    def set_stations(self, axis, knots):
        locations = list(self.stations)
        locations[axis] = knots
        self._capture()
        self._set_grid(tuple(locations))

    def refit_grid(self, locations, correction):
        crown = self.crown
        self._capture()
        self._set_grid(locations)
        self.C += correction
        if np.any(crown):
            # The old shape already includes the crown. Cancel just the new
            # layout's initial crown contribution so the dial stays live
            # without applying that bend twice. It is zero at every handle.
            self.crown = crown
            posed = self._movement()
            self.crown = np.zeros_like(crown)
            cancel = self._movement() - posed
            self._capture(cancel)
            self.drawn_held += self.guide_lines.points(cancel)
            self.crown = crown

    def _capture(self, moved=None):
        if moved is None:
            moved = self._movement()
        if self.held is not None and not np.array_equal(self.held_linear, IDENTITY):
            self.layers = {
                key: v @ self.held_linear.T for key, v in self.layers.items()
            }
            self.held = self.held @ self.held_linear.T
        self.held_linear = IDENTITY.copy()
        if np.any(moved):
            key = (len(self.slides), *map(tuple, self.stations), self.subdivisions)
            self.layers[key] = self.layers.get(key, 0) + moved
            # Cache the actual per-vertex positions and tangent changes.
            # Drag cost stays independent of the prior layouts.
            samples = _tangents(self.active, self.jac, moved)
            self.held = samples if self.held is None else self.held + samples

    def line_knots(self, i):
        return self.stations[self.directions[i][0]]

    def slice_ids(self, axis, index):
        return np.take(np.arange(len(self.C)).reshape(self.counts), index, axis=axis)

    def posed_samples(self):
        return self._movement()

    def _sample(self, uv, poses):
        base, held = self._surface(uv)
        held = held @ self.held_linear.T
        return (
            self._base_points(base)
            + held
            + EditSamples(uv, self.stations, self.subdivisions).points(poses)
        )

    def point_rails(self, k, poses):
        ij = np.unravel_index(k, self.counts)
        at = np.array([t[i] for t, i in zip(self.stations, ij)])
        rails = {}
        for axis, (t, i) in enumerate(zip(self.stations, ij)):
            if 0 < i < len(t) - 1:
                offsets = np.linspace(-0.4, 0.4, 101)
                offsets *= np.where(offsets < 0, t[i] - t[i - 1], t[i + 1] - t[i])
                uv = np.tile(at, (len(offsets), 1))
                uv[:, axis] += offsets
                rails[axis] = offsets, self._sample(uv, poses)
        return rails

    def point_preview(self, k, axis, delta, poses):
        ij = np.unravel_index(k, self.counts)
        slide = PointSlide(self.stations, ij, axis, delta)
        trial = copy(self)
        trial.C = self.C.copy()
        trial.preview_lines = self.lines()
        lines = [ij[0], self.counts[0] + ij[1]]
        paths = self.line_uv.reshape(sum(self.counts), -1, 2)[lines]
        uv = np.vstack((slide.center, paths.reshape(-1, 2)))
        points = self._sample(slide.previous(uv), poses)
        trial.C[k] = points[0]
        trial.preview_lines[lines] = points[1:].reshape(2, -1, 3)
        return trial

    def slide_point(self, k, axis, delta):
        if not delta:
            return
        ij = np.unravel_index(k, self.counts)
        i, t = ij[axis], self.stations[axis]
        if not 0 < i < len(t) - 1 or not -0.4 * (t[i] - t[i - 1]) <= delta <= 0.4 * (
            t[i + 1] - t[i]
        ):
            raise ValueError("Slide must stay inside the adjacent spans")
        slide = PointSlide(self.stations, ij, axis, delta)
        self._capture()
        jac = (
            self.jac
            if self.jac is not None
            else np.broadcast_to(np.eye(2), (len(self.uv), 2, 2))
        )
        self.edit_uv, self.jac = slide.bind(self.edit_uv, jac)
        self.slides.append(slide)
        self._set_grid(self.stations)

    def cut_preview(self, axis, index, values, poses):
        uv = grid(values, self.line_t)
        return self._sample(uv[:, ::-1] if axis else uv, poses).reshape(
            len(values), -1, 3
        )

    def wires(self, ids):
        # Rows run along v. Columns run along u.
        i, j = divmod(ids[0], self.counts[1])
        k = i if ids[1] - ids[0] == 1 else self.counts[0] + j
        return self.lines()[k : k + 1]

    def slide_preview(self, axis, index, fraction, poses):
        trial = copy(self)
        indices = np.atleast_1d(index)
        values = self.slide_value(axis, indices, fraction)
        trial.C = self.C.copy()
        trial.preview_lines = self.lines()
        uv = grid(values, np.r_[self.stations[1 - axis], self.line_t])
        rows = self._sample(uv[:, ::-1] if axis else uv, poses).reshape(
            len(indices), -1, 3
        )
        for i, points in zip(indices, rows):
            ids = self.slice_ids(axis, i)
            trial.C[ids] = points[: len(ids)]
            trial.preview_lines[i + axis * self.counts[0]] = points[len(ids) :]
        return trial

    def count(self):
        return f"{self.counts[1 - self.long]} x {self.counts[self.long]} (Ctrl +/- along, Ctrl Shift +/- across)"

    def reset(self):
        self._clear_edits()
        self.set_profile(0.)
        self.crown.fill(0)
        self.drawn_held = np.zeros_like(self.drawn_held)
        self.held_controls = np.zeros_like(self.held_controls)
        self.C = self.C0.copy()

    def _edited_samples(self):
        return self._pose(self, self._movement(), slice(None))

    def _pose(self, binding, moved, rows):
        base = binding.base[:, rows]
        if self.blend == 1:
            base = binding.smooth[:, rows]
        elif self.blend:
            base = base + self.blend * (binding.smooth[:, rows] - base)
        base_at_rest = np.array_equal(self.base_linear, IDENTITY)
        if base_at_rest and binding.held is None and not np.any(moved):
            return base
        samples = _tangents(binding.active, binding.jac, moved, rows)
        if base_at_rest:
            samples += base
        else:
            samples[0] += self._base_points(base[0])
            samples[1:] += base[1:] @ self.base_linear.T
        if binding.held is not None:
            samples += (
                binding.held[:, rows]
                if np.array_equal(self.held_linear, IDENTITY)
                else binding.held[:, rows] @ self.held_linear.T
            )
        return samples

    def _patch_positions(self, posed, conform):
        p, (a, b, normal) = posed
        if not self.detail and conform == 1:
            return p
        # Fine Height retains tangential spacing. In Smooth even those
        # offsets must vanish or the mesh leaves the curved surface.
        tangent = a * self.offsets[:, [0]] + b * self.offsets[:, [1]]
        if not self.detail:
            tangent *= 1 - conform
        return p + tangent + normal * ((1 - conform) * self.offsets[:, [2]])

    def patch_positions(self, conform):
        """Evaluate the selected patch before applying reach or hold rim."""
        self.set_profile(conform)
        return self._patch_positions(frame(self._edited_samples()), conform)

    def positions(self, w, conform):
        return self.positions_with_frame(w, conform)[0]

    def positions_with_frame(self, w, conform):
        """The edited patch, optionally followed by a band of surrounding vertices."""
        s = self.s
        self.set_profile(conform)
        posed = patch = None
        if np.any(w[s.sel]):
            edited = self._edited_samples()
            if not conform and np.shares_memory(edited, self.base):
                return s.V0.copy(), None
            posed = frame(edited)
            patch = self._patch_positions(posed, conform)
            if not len(self.out) and (w == 1).all():
                return patch, posed[1]
        X = s.V0.copy()
        if patch is not None:
            X[s.sel] = s.Vs + w[s.sel, None] * (patch - s.Vs)
        active = np.flatnonzero(w[self.out] > 0)
        if len(active):
            moved = self._movement()
            count = active[-1] + 1
            for start in range(0, count, ReachBand.SIZE):
                stop = start + ReachBand.SIZE
                bands = self.active.bands
                if start not in bands:
                    bands[start] = ReachBand(self, self.around[start:stop])
                band = bands[start]
                band.retain(self.layers)
                self._follow(X, w, conform, self.out[start:min(stop, count)], band, moved)
        return X, None if posed is None else posed[1]

    def _follow(self, X, w, conform, i, band, moved):
        """Carry offsets with the sheet frame up to the last affected station."""
        s = self.s
        count = len(i)
        p0, axes = band.rest
        A0 = [axis[:count] for axis in axes]
        edited = self._pose(band, moved, slice(count))
        if not conform and np.shares_memory(edited, band.base):
            return
        p1, A1 = frame(edited, A0)
        R = np.stack(A1, axis=2) @ np.stack(A0, axis=1)
        p0 = p0[:count]
        offset = X[i] - p0
        if conform:
            # Continue the fitted tangent plane. Carrying a rim vertex's
            # correction instead preserves any crease just outside the patch.
            normal = A0[2]
            height = sheet_fit.dots(offset, normal)
            near = s.near[i]
            rim = self.offsets[near, 2]
            extra = height - rim
            height = rim + extra * falloff.continuation(extra, X[i] - s.Vs[near])
            offset -= (conform * w[i] * height)[:, None] * normal
        moved = p0 + w[i, None] * (p1 - p0) + falloff.turned(R, w[i], offset)
        # Hold Rim can leave zeros inside the band. Preserve them exactly.
        unchanged = w[i] == 0
        moved[unchanged] = X[i[unchanged]]
        X[i] = moved

    def lines(self):
        if self.preview_lines is not None:
            return self.preview_lines
        points = (
            self._base_points(self.drawn_base) + self.drawn_held @ self.held_linear.T
        )
        moved = self._movement()
        points += self.guide_lines.points(moved)
        return points.reshape(sum(self.counts), -1, 3)

    def markers(self):
        """The corners, as indices into the selection."""
        return self.rim[self.corners]

    def slots(self, k):
        """Where corner k can go: the rim vertices between its two neighbours."""
        a, b = int(self.corners[k - 1]), int(self.corners[(k + 1) % 4])
        m = len(self.rim)
        return self.rim[(a + np.arange(1, (b - a) % m)) % m]

    def move_corner(self, k, vertex):
        self.corners[k] = np.flatnonzero(self.rim == vertex)[0]
        self.infer(self.counts)
