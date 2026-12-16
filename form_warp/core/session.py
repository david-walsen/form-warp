# SPDX-License-Identifier: GPL-3.0-or-later

"""One numeric Form Warp edit. No viewport, mesh handles or Blender callbacks."""

import numpy as np

from . import falloff
from . import mesh_graph
from .cage_candidates import fit_cage
from .cage_handles import Cage, Sections, islands
from .curve_handles import Curve
from .guide_refit import refit_surface
from .guide_transfer import carry_surface
from .sheet_handles import Sheet
from .history import View


def snapshot(values, dtype):
    """History and guide transfers can safely share the result across edits."""
    a = np.asarray(values, dtype=dtype)
    return np.frombuffer(a.tobytes(), dtype=a.dtype).reshape(a.shape)


class Session:
    """Own edit coordinates, guide state and the last accepted mesh."""

    def __init__(self, points, edges, triangles, selected, cage=False):
        self.shown = self.baseline = self.V0 = snapshot(points, float)
        self.sel = snapshot(selected, bool)
        if self.sel.sum() < 3:
            raise ValueError("Select at least three vertices" if cage else "Select at least three connected vertices")
        if not np.isfinite(self.V0).all():
            raise ValueError("Form Warp needs finite mesh coordinates")
        self.E = snapshot(edges, int)
        self.F = snapshot(triangles, int)
        index = np.full(len(self.V0), -1)
        index[self.sel] = np.arange(self.sel.sum())
        self.Es = index[self.E[self.sel[self.E].all(1)]]
        Fs = index[self.F[self.sel[self.F].all(1)]] if len(self.F) else self.F
        self.Fs = Fs if len(Fs) else None
        self.Vs = self.V0[self.sel]
        if not np.ptp(self.Vs, axis=0).any():
            raise ValueError("Select vertices at distinct positions")
        if not cage and not self.connected():
            raise ValueError("Select one connected piece or use Form Warp Cage for separate pieces")
        self.chosen = np.flatnonzero(self.sel)
        if self.sel.all():
            self.dist, self.near = np.zeros(len(self.sel)), self.chosen
        else:
            self.dist, near = falloff.spread(mesh_graph.graph(self.V0, self.E), self.chosen, np.arange(len(self.chosen)))
            self.near = near.astype(int)
        # Mesh edges zigzag on uneven triangles. Ease the excess length only
        # when the chord agrees with the connected route. Never bridge a gap.
        self.detour = np.zeros_like(self.dist)
        valid = (self.dist > 0) & np.isfinite(self.dist)
        d = self.dist[valid]
        chord = np.linalg.norm(self.V0[valid] - self.Vs[self.near[valid]], axis=1)
        self.detour[valid] = np.maximum(d - chord, 0) * np.clip(2 * chord / d - 1, 0, 1)
        self.reach, self.ends, self.conform = 0.0, 0.0, 0.0
        self.size = float(np.ptp(self.Vs, axis=0).max())
        self.cage_axes = self.other_cage = None
        self.views, self.surface = {}, None
        self.attachment = self.previous_fit = None
        if cage:
            self.guide = self.make_cage()
            return
        self.guide = self.auto_surface()

    def connected(self):
        return len(self.Es) > 0 and not islands(self.Es, len(self.Vs)).any()

    def auto_surface(self):
        try:
            sheet = Sheet(self)
        except (ValueError, np.linalg.LinAlgError, FloatingPointError):
            return Curve(self)
        return sheet

    def make_cage(self, previous=None):
        self.cage_axes, guide = fit_cage(self, previous)
        return guide

    def swap_fit(self):
        old = self.guide
        if self.other_cage is None:
            self.other_cage = Cage(self) if isinstance(old, Sections) else Sections(self, self.cage_axes)
        old.transfer_to(self.other_cage)
        self.guide, self.other_cage = self.other_cage, old

    def fit_view(self, kind, points, prior=None):
        """Start a fresh deformation on the visible shape, keeping material layout."""
        self.attachment = self.previous_fit = None
        self.V0, self.Vs = points, points[self.sel]
        self.size = float(np.ptp(self.Vs, axis=0).max())
        if not self.size > 0:
            raise ValueError("The selection has collapsed")
        self.ends = self.conform = 0.
        self.other_cage = None
        if kind is Cage:
            if prior is None:
                self.guide = self.make_cage()
            else:
                self.cage_axes = None
                def fit(layout):
                    if isinstance(layout, Sections):
                        return self.make_cage(layout)
                    return Cage(self, layout)
                old = prior.guide.layout
                self.guide = fit(old)
                if prior.other is not None:
                    self.other_cage = fit(prior.other.layout)
                # Protection is tied to vertex identity. The distance field
                # and lining use their original material correspondence.
                self.guide.protected, self.guide.distance = old.protected, old.distance
                self.guide.fade, self.guide.lining = old.fade.copy(), old.lining
        elif kind is None:
            if not self.connected():
                raise ValueError("Curve and Sheet need one connected selection")
            self.guide = self.auto_surface()
        else:
            self.guide = kind(self, prior.guide.layout if prior is not None else None)
        if not np.isfinite(self.guide.C).all():
            raise ValueError("Could not fit a stable guide")

    def switch(self, cage, selected):
        """Change tools without writing a vertex. An untouched round trip
        restores the exact guide, including crowns, twists and hidden samples.
        After an edit elsewhere, carry the surface's authored fields with it.
        """
        current = Cage if isinstance(self.guide, Cage) else type(self.guide)
        if cage:
            target = self.surface if current is Cage else Cage
        else:
            target = Curve if current is Sheet else Sheet
        previous = View(self, selected)
        prior = self.views.get(target)
        if prior is not None and np.array_equal(self.shown, prior.shown):
            prior.activate(self)
        else:
            try:
                if prior is not None and target is not Cage:
                    prior.activate(self)
                    self.previous_fit = None
                    self.attachment = carry_surface(
                        self.guide, prior.shown, self.shown, self.weights(), self.conform
                    )
                else:
                    self.fit_view(target, self.shown, prior)
            except (ValueError, np.linalg.LinAlgError, FloatingPointError):
                previous.activate(self)
                raise
        self.views = {**self.views, current: previous}
        self.views.pop(target, None)
        if current is not Cage:
            self.surface = current
        if prior is not None and len(prior.selected) == len(self.guide.C):
            return prior.selected.copy()
        return np.zeros(len(self.guide.C), bool)

    def refit(self):
        if self.previous_fit is not None:
            self.previous_fit.activate(self)
            return
        previous = View(self)
        try:
            self.attachment = refit_surface(
                self.guide, self.shown, self.weights(), self.conform
            )
        except (ValueError, np.linalg.LinAlgError, FloatingPointError):
            previous.activate(self)
            raise
        self.previous_fit = previous

    def reset(self):
        if self.V0 is not self.baseline:
            previous = View(self)
            kind = Cage if isinstance(self.guide, Cage) else type(self.guide)
            try:
                self.fit_view(kind, self.baseline, previous)
            except (ValueError, np.linalg.LinAlgError, FloatingPointError):
                previous.activate(self)
                raise
        self.views = {}
        self.attachment = self.previous_fit = None
        if isinstance(self.guide, Cage):
            self.other_cage = None
        self.reach = self.ends = self.conform = 0.0
        self.guide.reset()

    def reach_weights(self):
        """Full influence on the selection, fading over the reach."""
        if self.reach > 0:
            t = 1 - self.dist / self.reach
            if isinstance(self.guide, Sheet):
                # Taper the correction to zero at the original reach cutoff.
                t += self.detour / self.reach * falloff.smooth(4 * t)
            w = falloff.smooth(t)
        else:
            w = (self.dist == 0).astype(float)
        return w

    def hold_weights(self, edge):
        # A short end fade is also a weak one, so it never arrives as a crease.
        if self.ends <= 0:
            return np.ones_like(edge)
        inside = falloff.smooth(edge / self.ends)
        return 1 - falloff.smooth(self.ends / 0.25) * (1 - inside)

    def weights(self, reach=None):
        w = self.reach_weights() if reach is None else reach
        if self.ends > 0 and isinstance(self.guide, (Curve, Sheet)):
            return w * self.hold_weights(self.guide.edge)
        return w

    def positions(self, weights=None):
        if weights is None:
            weights = self.weights()
        if self.attachment is not None:
            return self.attachment.positions(self.guide, weights, self.conform)
        return self.guide.positions(weights, self.conform)

    def prepare(self, points):
        """Validate the complete edit before the first vertex is touched."""
        if points.shape != self.baseline.shape:
            raise ValueError("The preview has a different vertex count")
        if not np.all(np.abs(points) <= np.finfo(np.float32).max):
            raise ValueError("The edit exceeds Blender's coordinate range")
        return snapshot(points, float)
