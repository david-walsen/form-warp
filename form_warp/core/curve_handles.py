# SPDX-License-Identifier: GPL-3.0-or-later

"""Interpolate edits over a fixed inferred Curve."""
from copy import copy
from typing import NamedTuple

import numpy as np

from . import falloff
from . import curve_fit, mesh_graph
from .span_handles import Spans, crown_weights, span_basis


def pose_rotation(linear, previous):
    """Rotation part of the whole edit, continued across a half turn for Reach."""
    u, _, vt = np.linalg.svd(linear)
    rotation = u @ vt
    cross = np.array([rotation[2, 1] - rotation[1, 2],
                      rotation[0, 2] - rotation[2, 0],
                      rotation[1, 0] - rotation[0, 1]])
    length = np.linalg.norm(cross)
    cosine = np.trace(rotation) - 1
    if length > 1e-9:
        axis = cross / length
    elif cosine < 0:
        # R + I is twice the projection onto the rotation axis at pi.
        axis = curve_fit.unit((rotation + np.eye(3))[rotation.diagonal().argmax()])
    elif np.linalg.norm(previous) > np.pi:
        axis = curve_fit.unit(previous)
    else:
        return np.zeros(3)
    angle = np.arctan2(length, cosine)
    angle += 2 * np.pi * np.rint((previous @ axis - angle) / (2 * np.pi))
    return axis * angle


def posed_offset(offset, linear, spin, weights):
    """Apply the exact map at full strength. Fade stretch and rotation separately."""
    out = offset @ linear.T
    partial = weights < 1
    if not partial.any():
        return out
    v, w = offset[partial], weights[partial, None]
    angle = np.linalg.norm(spin)
    if angle == 0:
        out[partial] = v + w * (out[partial] - v)
        return out
    axis = spin / angle

    def rotate(p, theta):
        return (np.cos(theta) * p + np.sin(theta) * np.cross(axis, p)
                + (1 - np.cos(theta)) * (p @ axis)[:, None] * axis)

    stretched = rotate(out[partial], -angle)
    out[partial] = rotate(v + w * (stretched - v), w * angle)
    return out


def section_roll(s, knots, angles):
    """Monotone cubic in unwrapped radians. A flat interval stays untwisted."""
    h = np.diff(knots)
    rate = np.diff(angles)/h
    a, b = rate[:-1], rate[1:]
    avg = np.divide(2*a*b, a+b, out=np.zeros_like(a), where=a*b > 0)
    slopes = np.r_[rate[0], avg, rate[-1]]
    i = np.clip(knots.searchsorted(s) - 1, 0, len(h) - 1)
    t = (s - knots[i]) / h[i]
    return (angles[i]*(1 + 2*t)*(1-t)**2 + angles[i+1]*(3 - 2*t)*t**2
            + h[i]*t*(1-t)*((1-t)*slopes[i] - t*slopes[i+1]))


def fair_displacement(s, delta, pins, radius):
    """Smooth the artist's displacement, pinning all visible handles.

    Minimize integral |y-delta|² + radius⁴ |y''|² in rest arc length. Solve
    for the correction y-delta, so pinning is just fixing entries to zero.
    The three-point second derivative gives a symmetric five-diagonal system.
    """
    h = np.diff(s)
    mass = (h[:-1] + h[1:]) * .5
    a = radius**2 / (np.sqrt(mass) * h[:-1])
    c = radius**2 / (np.sqrt(mass) * h[1:])
    b = -a - c
    # Diagonal and two upper diagonals of mass + D.T @ D.
    diag = np.r_[0., mass, 0.]
    diag[:-2] += a*a
    diag[1:-1] += b*b
    diag[2:] += c*c
    near = np.r_[a*b, 0.] + np.r_[0., b*c]
    far = a*c
    bend = a[:, None]*(delta[:-2]-delta[1:-1]) + c[:, None]*(delta[2:]-delta[1:-1])
    rhs = np.zeros_like(delta)
    for k, coeff in enumerate((a, b, c)):
        rhs[k:k+len(bend)] -= coeff[:, None]*bend
    free = np.ones(len(s), bool)
    free[pins] = False
    diag[pins] = 1
    near *= free[1:] & free[:-1]
    far *= free[2:] & free[:-2]
    rhs[pins] = 0

    # The last two samples include a pinned end, so their coupling vanishes.
    for i in range(len(s)-2):
        u, v = near[i]/diag[i], far[i]/diag[i]
        diag[i+1] -= u*near[i]
        diag[i+2] -= v*far[i]
        near[i+1] -= u*far[i]
        rhs[i+1] -= u*rhs[i]
        rhs[i+2] -= v*rhs[i]
    rhs[-2:] /= diag[-2:, None]
    for i in range(len(s)-3, -1, -1):
        rhs[i] = (rhs[i] - near[i]*rhs[i+1] - far[i]*rhs[i+2])/diag[i]
    return rhs


class _BendBinding(NamedTuple):
    source: np.ndarray
    conform: float
    detail: bool
    influence: np.ndarray
    sampler: falloff.Bend


class Curve(Spans):
    """A curve through the selection, with a twist and a cross-section scale at each control.

    Both guides offer: C0 and C (controls), resize(step, across) and count() (for + and -), reset(),
    EDITS (the attributes an edit changes), ADJUST (their own adjustment keys), edge (each vertex's
    distance from the guide's ends, 0 to 0.5), positions(w, conform), lines() to draw, and markers()
    (none here).
    """
    name, RANGE, EDITS = "Curve", (3, 24), ("C", "twist", "scale", "crown", "reference", "rest_linear", "pose", "spin")
    ADJUST = {"B": "crown", "L": "relax", "Ctrl T": "twist", "Alt S": "section scale"}
    DETAIL, ENDS, HINT = ("simple section", "detailed section"), "ends", "    Ctrl+click add    X remove"

    def __init__(self, s, previous=None):
        self.s, self.detail = s, False
        self.attached = False
        self.infer()
        if previous is not None:
            # Endpoint inference may reverse after a large edit. Match
            # material stations before restoring the user's handle spacing.
            a, b = self.sig[s.sel], previous.sig[s.sel]
            reverse = (a - a.mean()) @ (b - b.mean()) < 0
            self.ids = len(self.guide.P)-1-previous.ids[::-1] if reverse else previous.ids
            self.attached, self.detail = previous.attached, previous.detail
            self.reset()

    def infer(self):
        """The fit describes the form independently of the editable handles."""
        s = self.s
        _, guide, sig = curve_fit.infer(s.Vs, s.Es, s.Fs, first=0)
        if s.Fs is not None:
            # Sparse stations near a cap can introduce turns tighter than a
            # single mesh edge. Fair only a sub-edge bend that would also
            # fold a typical cross section. Keep both inferred endpoints.
            edge = np.linalg.norm(s.Vs[s.Es[:, 0]] - s.Vs[s.Es[:, 1]], axis=1).mean()
            curvature = np.linalg.norm(guide.curv, axis=1).max()
            if curvature * edge > 1:
                radius = np.linalg.norm(s.Vs - guide.at(sig)[0], axis=1).mean()
                if curvature * radius > 1:
                    correction = fair_displacement(guide.sig, guide.P, [0, -1], .65 * radius / guide.L)
                    smooth = curve_fit.Guide(guide.P + correction)
                    guess = np.interp(sig, guide.sig, smooth.sig)
                    sig = smooth.project(s.Vs, guess, curve_fit.WINDOW)
                    guide = smooth
        self.guide = guide
        self.bend = None
        self.bound = curve_fit.bind(self.guide, s.Vs, sig)
        # Selected vertices already have exact stations from inference.
        self.sig = sig[s.near]
        outside = ~s.sel
        if outside.any():
            self.sig[outside] = guide.project(s.V0[outside], self.sig[outside], curve_fit.WINDOW)
        self.sig[s.sel] = sig
        self.edge = np.minimum(self.sig, 1 - self.sig)
        self.ideal, self.profiles = {}, {}
        if s.Fs is None:                             # a bare path: the ideal form is the curve itself
            self.ideal[False] = self.ideal[True] = np.zeros(len(s.Vs))
        else:
            w = mesh_graph.vertex_weights(s.Vs, s.Es, s.Fs)
            for detailed, (stations, harmonics) in ((False, (6, 2)), (True, (16, 6))):
                if len(s.Vs) < 3 * stations * (2 * harmonics + 1):
                    stations, harmonics = 4, 1
                self.ideal[detailed], self.profiles[detailed] = curve_fit.fit_radius(
                    self.bound, w, stations, harmonics
                )
        self.ids = np.searchsorted(self.guide.sig, [0, .5, 1])
        self.reset()

    def crown_targets(self, chosen):
        mask = np.zeros(self.n, bool)
        mask[chosen] = True
        mask[[0, -1]] = False
        return mask

    def crown_motion(self):
        # Measure height perpendicular to the chord. A slid control on a
        # straight segment must never cause a sideways stretch. Undo whole
        # guide scaling first so the authored arch transforms exactly.
        p = (self.C - self.C[0]) @ np.linalg.inv(self.pose).T
        chord = p[2:] - p[:-2]
        h = p[1:-1] - p[:-2]
        length2 = np.sum(chord * chord, axis=1)
        t = np.divide(np.sum(h * chord, axis=1), length2, out=np.zeros_like(length2), where=length2 > 0)
        height = (h - t[:, None] * chord) @ self.pose.T
        offsets = np.zeros((4 * (self.n - 1) + 1, 3))
        for i, w in enumerate(crown_weights(self.crown[1:-1]).T, 1):
            offsets[i:-4:4] += height * w[:, None]
            offsets[8-i::4] += height * w[:, None]
        if self.crown_basis is None:
            self.crown_basis = span_basis(self.guide.sig, self.guide.sig[self.ids], 4)[0]
        return self.crown_basis @ offsets

    def field(self):
        handles = np.column_stack((self.C, self.twist, np.log(self.scale)))
        delta = handles - self.reference[self.ids]
        field = self.reference + self.basis @ delta
        if self.crown.any():
            field[:, :3] += self.crown_motion()
        if np.any(delta[:, 3]):
            s = self.guide.sig
            field[:, 3] = self.reference[:, 3] + section_roll(s, s[self.ids], delta[:, 3])
        return field

    def layout(self, ids, field):
        # Retain the entire evaluated guide, including twists and log radii.
        # Relayout changes only which samples act as handles on the next edit.
        self.ids = np.array(ids, dtype=int)
        self.n = len(ids)
        self.crown = np.zeros(self.n)
        self.crown_basis = None
        self.stations = (self.ids,)
        self.min_gap = max(1,int(np.ceil(.025*(len(self.guide.P)-1))))
        self.directions = [(0,0)]
        self.C0 = self.guide.P[self.ids]
        self.basis = span_basis(self.guide.sig, self.guide.sig[self.ids])[0]
        self.reference = field
        self.C = field[self.ids, :3].copy()
        self.twist = field[self.ids, 3].copy()
        self.scale = np.exp(field[self.ids, 4])
        self.limited = False

    def snap(self, value):
        return np.rint(value).astype(int)

    def line_knots(self, i):
        return self.ids / (len(self.guide.P)-1)

    def slice_ids(self, axis, index):
        return np.array([index])

    def posed_samples(self):
        return self.path

    def wires(self, ids):
        return self.C[ids, None, :]

    def cut_preview(self, axis, index, values, poses):
        return poses[values, None, :]

    def slide_preview(self, axis, index, fraction, poses):
        trial = copy(self)
        trial.C = self.C.copy()
        trial.C[index] = poses[self.slide_value(axis,index,fraction)]
        return trial

    def set_stations(self, axis, knots):
        self.layout(knots, self.field())

    def insert(self, i):
        if self.n >= self.RANGE[1] or np.min(np.abs(self.guide.sig[self.ids] - self.guide.sig[i])) < .025:
            return None
        pos = self.ids.searchsorted(i)
        self.layout(np.insert(self.ids, pos, i), self.field())
        return pos

    def remove(self, chosen):
        keep = np.ones(self.n, bool)
        keep[chosen] = False
        keep[[0, -1]] = True
        if self.RANGE[0] <= keep.sum() < self.n:
            self.layout(self.ids[keep], self.field())
            return True
        return False

    def resize(self, step, across):
        # +/- redistributes the available handles evenly. Ctrl+click and X
        # preserve all the other placements.
        n = int(np.clip(self.n + step, *self.RANGE))
        if n != self.n:
            ids = np.searchsorted(self.guide.sig, np.linspace(0, 1, n))
            if len(np.unique(ids)) == n:
                self.layout(ids, self.field())

    def count(self):
        motion = "attached" if self.attached else "smooth"
        return f"{self.n}    M {motion}" + ("    compression limit" if self.limited else "")

    def reset(self):
        self.pose, self.spin = np.eye(3), np.zeros(3)
        self.path = self.guide.P
        self.rest_linear = np.eye(3)
        self.layout(self.ids, np.column_stack((self.guide.P, np.zeros((len(self.guide.P), 2)))))
        self.g1 = self.guide

    def transform_all(self, before, matrix):
        # A tangent alone cannot encode a roll about that tangent. Keep
        # the common motion separate from bending between the handles.
        self.pose = matrix[:3, :3] @ before["pose"]
        self.spin = pose_rotation(self.pose, self.spin)
        self.rest_linear = matrix[:3, :3] @ before["rest_linear"]
        self.reference[:, :3] = before["reference"][:, :3] @ matrix[:3, :3].T + matrix[:3, 3]

    def relax(self, before, strength):
        # Evaluate every mouse position from the start of this adjustment.
        self.reference = before["reference"].copy()
        self.crown = before["crown"].copy()
        self.limited = False
        if strength <= 0:
            return
        p = self.guide.P
        neutral = (p - p[0]) @ self.rest_linear.T
        authored = self.field()[:, :3]
        delta = (authored - authored[0]) - neutral
        # Keep the gentle end of the dial. At full strength the original
        # form and current pins completely determine the bend, in one pass.
        blend = falloff.smooth(2*strength - 1)
        if strength < 1:
            local = fair_displacement(self.guide.sig, delta, self.ids, .085 * strength)
            self.reference[:, :3] += (1-blend)*local
        if blend > 0:
            self.reference[:, :3] += blend*(self.basis @ delta[self.ids] - delta)
        if blend and self.crown.any():
            # Transfer the disappearing part into the sampled field. The
            # smoothing above already includes the live crown contribution.
            self.reference[:, :3] += self.crown_motion()
            self.crown *= 1 - blend
            self.reference[:, :3] -= self.crown_motion()
        self.guard(before)

    def guard(self, before):
        """Stop a drag before a sampled span stalls or turns back on itself."""
        def safe():
            if np.linalg.cond(self.pose) > 1e10:
                return False
            d = np.diff(self.field()[:, :3], axis=0)
            lengths = np.linalg.norm(d, axis=1)
            return (np.all(lengths >= .15 * np.diff(self.guide.sig) * self.guide.L)
                    and np.all((d[:-1] * d[1:]).sum(1) > 0))

        self.limited = not safe()
        if not self.limited:
            return
        delta = self.C - before["C"]
        residual = self.reference - before["reference"]
        crown = self.crown - before["crown"]
        linear = self.rest_linear - before["rest_linear"]
        pose = self.pose
        lo, hi = 0., 1.
        for _ in range(12):
            t = (lo + hi) / 2
            self.C = before["C"] + t * delta
            self.reference = before["reference"] + t * residual
            self.crown = before["crown"] + t * crown
            self.pose = before["pose"] + t * (pose - before["pose"])
            if safe():
                lo = t
            else:
                hi = t
        self.pose = before["pose"] + lo * (pose - before["pose"])
        self.spin = pose_rotation(self.pose, self.spin)
        self.rest_linear = before["rest_linear"] + lo * linear
        self.C = before["C"] + lo * delta
        self.reference = before["reference"] + lo * residual
        self.crown = before["crown"] + lo * crown

    def _conform_motion(self, live):
        s = self.s
        moved = curve_fit.evaluate(self.guide, self.bound, 1., self.ideal[self.detail]) - s.Vs
        delta = moved[s.near[live]]
        outside = ~s.sel[live]
        if not self.profiles or not outside.any():
            return delta
        # A tube can continue its profile beyond either rim. A bare edge
        # has no cross-section and still carries neighboring geometry along.
        i = np.flatnonzero(live)[outside]
        bound = curve_fit.bind(self.guide, s.V0[i], self.sig[i])
        radius = curve_fit.extended_radius(bound, self.profiles[self.detail], self.guide.L)
        target = curve_fit.evaluate(self.guide, bound, 1., radius)
        extra = target - s.V0[i] - delta[outside]
        factor = falloff.continuation(np.linalg.norm(extra, axis=1), s.V0[i] - s.Vs[s.near[i]])
        delta[outside] += factor[:, None] * extra
        return delta

    def _sampler(self, w, live, conform):
        # Reach and Hold can change weights without moving the rest points.
        # With Conform, each weight also moves the point we sample from.
        s, cached = self.s, self.bend
        influence = w if conform else live
        if (cached is not None and cached.source is s.V0 and cached.conform == conform
                and cached.detail == self.detail and np.array_equal(cached.influence, influence)):
            return cached.sampler
        points = s.V0[live]
        if conform:
            points += (conform * w[live, None]) * self._conform_motion(live)
        sampler = falloff.Bend(self.guide, points, self.sig[live])
        self.bend = _BendBinding(s.V0, conform, self.detail, w.copy() if conform else live, sampler)
        return sampler

    def positions(self, w, conform):
        s = self.s
        field = self.field()
        self.path = field[:, :3]
        posed = not np.array_equal(self.pose, np.eye(3)) or self.spin.any()
        if not posed and not conform and not field[:, 3:].any() and np.array_equal(self.path, self.guide.P):
            self.g1 = self.guide
            return s.V0.copy()
        # Evaluate in the moving coordinate system. The public path stays
        # in object space for picking, fitting and drawing.
        local = self.path
        centers = (self.guide.P.mean(0), self.path.mean(0)) if posed else None
        if centers is not None:
            origin, center = centers
            local = origin + (self.path - center) @ np.linalg.inv(self.pose).T
        self.g1 = curve_fit.Guide(local, field[:, 3], np.exp(field[:, 4]),
                              seed=(self.guide.T[0], self.guide.N[0]))
        if self.attached:
            # Sample by original distance instead of redistributing along the edited arc.
            self.g1.sig = self.guide.sig
        live = w > 0
        weights = w[live]
        moved = self._sampler(w, live, conform).apply(self.g1, weights)
        if centers is not None:
            moved = self._pose_points(moved, weights, *centers)
        if live.all():
            return moved
        X = s.V0.copy()
        X[live] = moved
        return X

    def _pose_points(self, moved, weights, origin, center):
        delta = posed_offset(moved - origin, self.pose, self.spin, weights)
        return origin + weights[:, None] * (center - origin) + delta

    def held_path(self):
        """Bend the centerline with the mesh, keeping the editable path intact."""
        if not self.s.ends or np.array_equal(self.path, self.guide.P):
            return None
        sig = self.guide.sig
        w = self.s.hold_weights(np.minimum(sig, 1 - sig))
        # At zero radius the bend has no offset to twist, turn or scale.
        rest = self.guide.P
        moved = rest + w[:, None] * (self.g1._lerp(sig, self.g1.P) - rest)
        if not np.array_equal(self.pose, np.eye(3)) or self.spin.any():
            moved = self._pose_points(moved, w, rest.mean(0), self.path.mean(0))
        return moved

    def lines(self):
        return self.path[None, :, :]

    def markers(self):
        return np.zeros(0, int)
