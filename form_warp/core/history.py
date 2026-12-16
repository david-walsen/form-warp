# SPDX-License-Identifier: GPL-3.0-or-later

"""Session-local history. No Blender data or evaluated mesh copies per mouse move."""

from collections import deque
from copy import copy
from weakref import ref

import numpy as np

from .cage_handles import Cage, Sections, basis
from .curve_handles import Curve
from .sheet_handles import EditSamples, Sheet


Guide = Curve | Sheet | Cage


def _clone(guide: Guide) -> Guide:
    """Copy writable controls and share immutable samples.

    The session owns the original mesh. Stored layouts keep pointing to that
    same session, and box.last_fit and fitted.source must keep their identity.
    Guide views can be revisited many times, including after branching.
    """
    saved = copy(guide)
    for name in guide.EDITS:
        setattr(saved, name, getattr(guide, name).copy())
    if isinstance(saved, Sheet):
        saved.corners = saved.corners.copy()
        saved.slides = saved.slides.copy()
        saved.layers = saved.layers.copy()
    if isinstance(saved, Sections):
        saved.added = saved.added.copy()
        saved.across = saved.across.copy()
        saved.coords = saved.coords.copy()
        saved.pool = saved.pool.copy()
    return saved


class _SavedGuide:
    """Keep editable state separate from weak references to dense samples."""

    def __init__(self, guide: Guide):
        layout = _clone(guide)
        if isinstance(layout, Curve):
            layout.bend = None
        elif isinstance(layout, Sheet):
            self.samples = ref(layout.active)
            del layout.active
        elif isinstance(layout, Cage):
            self.weights = ref(layout.weights)
            del layout.weights
        self.layout = layout

    def restore(self):
        # Most steps share a layout. Rebuild only after a cut, slide or refit
        # has displaced the last live user of the large per-vertex basis.
        guide = _clone(self.layout)
        if isinstance(guide, Sheet):
            samples = self.samples()
            guide.active = samples if samples is not None else EditSamples(
                guide.edit_uv, guide.stations, guide.subdivisions
            )
        elif isinstance(guide, Cage):
            weights = self.weights()
            if weights is None:
                weights = (guide._weights(guide.s.V0) if isinstance(guide, Sections)
                           else basis(guide.uvw, np.linspace(0, 1, guide.n)))
            guide.weights = weights
        return guide


def _different(a, b):
    return a is not b and not np.array_equal(a, b)


class View:
    """A reusable guide and the exact surface on which it was last shown."""

    def __init__(self, s, selected=None):
        self.selected = None if selected is None else selected.copy()
        self.guide = _SavedGuide(s.guide)
        self.other = _SavedGuide(s.other_cage) if s.other_cage is not None else None
        self.rest = s.V0, s.Vs, s.size, s.cage_axes
        self.settings = s.reach, s.ends, s.conform
        self.attachment = s.attachment
        self.previous_fit = s.previous_fit
        self.shown = s.shown

    def activate(self, s):
        s.V0, s.Vs, s.size, s.cage_axes = self.rest
        s.guide = self.guide.restore()
        s.other_cage = self.other.restore() if self.other is not None else None
        s.reach, s.ends, s.conform = self.settings
        s.attachment = self.attachment
        s.previous_fit = self.previous_fit


class Checkpoint(View):
    def __init__(self, s, selected, placing):
        super().__init__(s, selected)
        self.views, self.surface = s.views, s.surface
        self.placing = placing

    def changed(self, s):
        # Selection and overlay visibility travel with edits, but picking a
        # handle, hovering, or backing out of a preview must not consume redo.
        a, b = self.guide.layout, s.guide
        if self.attachment is not s.attachment or self.rest[0] is not s.V0 or type(a) is not type(b) or self.settings != (s.reach, s.ends, s.conform):
            return True
        if any(_different(getattr(a, k), getattr(b, k)) for k in a.EDITS):
            return True
        if isinstance(a, Cage):
            if a.lining is not b.lining or _different(a.protected, b.protected):
                return True
            if _different(a.source, b.source) or _different(a.relief, b.relief):
                return True
            if isinstance(a, Sections) and (a.local is not b.local or a.unfit is not b.unfit or
                    any(_different(x, y) for x, y in zip(a.coords, b.coords))):
                return True
        else:
            if a.detail != b.detail or any(_different(x, y) for x, y in zip(a.stations, b.stations)):
                return True
            if isinstance(a, Sheet):
                if _different(a.corners, b.corners) or a.slides != b.slides or _different(a.held, b.held):
                    return True
            elif a.attached != b.attached:
                return True
        return False

    def restore(self, s):
        self.activate(s)
        s.views, s.surface = self.views, self.surface
        s.shown = self.shown
        return self.selected, self.placing


class History:
    """One entry per confirmed gesture, including multi-stage cuts and GG."""

    def __init__(self, s):
        # Limit retained vertex frames on dense meshes. Additional samples
        # (e.g. a balanced section's field) are shared until replaced.
        limit = min(32, max(1, (128 << 20) // s.V0.nbytes))
        self.undo = deque(maxlen=limit)
        self.redo = deque(maxlen=limit)
        self.pending = None

    def begin(self, s, selected, placing):
        self.pending = Checkpoint(s, selected, placing)

    def finish(self, s):
        if self.pending is not None and self.pending.changed(s):
            # Only offer a fit comparison until the first real edit. Hover,
            # selection changes and aborted gestures leave it intact.
            if s.previous_fit is self.pending.previous_fit:
                s.previous_fit = None
            self.undo.append(self.pending)
            self.redo.clear()
        self.pending = None

    def travel(self, s, selected, placing, redo):
        if self.pending is not None:
            # An unfinished adjustment is provisional, never a redo step.
            target, self.pending = self.pending, None
        else:
            src, dst = (self.redo, self.undo) if redo else (self.undo, self.redo)
            if not src:
                return None
            dst.append(Checkpoint(s, selected, placing))
            target = src.pop()
        return target.restore(s)
