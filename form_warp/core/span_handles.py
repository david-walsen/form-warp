# SPDX-License-Identifier: GPL-3.0-or-later

"""Local control edits shared by Curve and Sheet."""

from abc import ABC, abstractmethod

import numpy as np

from . import falloff
from . import splines


def span_basis(s, knots, subdivisions=1):
    """Use even spline knots, easing between unequal spans in rest distance.

    A tiny gap next to a wide one can make a cubic in physical distance
    overshoot the user's move several times over. Map each gap monotonically
    to one spline interval with shared speed and zero acceleration at joins.
    """
    h = np.diff(knots)
    speed = 1 / np.r_[h[0], np.maximum(h[:-1], h[1:]), h[-1]]
    i = np.clip(np.searchsorted(knots, s) - 1, 0, len(h) - 1)
    t = (s - knots[i]) / h[i]
    a, b = speed[i] * h[i], speed[i + 1] * h[i]
    u = a * t + (b - a) * t**3 * (1 - t / 2) + (1 - (a + b) / 2) * falloff.smooth(t)
    slope = (
        a + (b - a) * t**2 * (3 - 2 * t) + (1 - (a + b) / 2) * 30 * t**2 * (1 - t) ** 2
    ) / h[i]
    nodes = np.arange(subdivisions * len(h) + 1) / subdivisions
    weights, derivatives = splines.natural_basis(i + u, nodes)
    return weights, derivatives * slope[:, None]


def shoulder(amount):
    return np.where(amount >= 0, .125 * amount, .085 * np.maximum(amount, -1))


def tight_profile():
    t = np.array([.25, .5, .75])
    basis = splines.natural_basis(t / 2, np.linspace(0, 1, 5))[0]
    return basis[:, 1] + basis[:, 3], t * (12 / 11) - basis @ [0, .6025, 1, .6025, 0]


def crown_weights(amount):
    """Changes at the six inner quarter stations beside each fixed peak.

    At -100% the midpoint is .6025 of the height. At -200% curvature
    vanishes a quarter span from the apex. The flanks have slope 12/11.
    Refining a cubic at its own samples preserves it exactly.
    """
    broad, tight = tight_profile()
    return shoulder(amount)[..., None] * broad + np.maximum(-1 - amount, 0)[..., None] * tight


def slide_selection(guide, selected):
    """Accept only exact unions of complete, parallel, movable lines."""
    if not selected.any():
        return None
    groups = {}
    for axis, index in guide.slide_targets():
        ids = guide.slice_ids(axis, index)
        if selected[ids].all():
            groups.setdefault(axis, []).append(index)
    for axis, indices in groups.items():
        ids = np.concatenate([guide.slice_ids(axis, i) for i in indices])
        if np.array_equal(np.sort(ids), np.flatnonzero(selected)):
            return axis, np.array(indices)
    return None


def group_space(knots, indices, direction):
    """Distance to the nearest unselected neighbor in the slide direction."""
    indices = np.atleast_1d(indices)
    ends = indices[~np.isin(indices + direction, indices)]
    return np.min(np.abs(knots[ends + direction] - knots[ends]))


class Spans(ABC):
    """A cut splits one gap. A slide changes one existing station."""

    RANGE: tuple[int, int]
    min_gap: float
    stations: tuple[np.ndarray, ...]

    @abstractmethod
    def set_stations(self, axis, knots) -> None:
        """Replace one axis of knots and preserve the current deformation."""

    @abstractmethod
    def slice_ids(self, axis, index) -> np.ndarray:
        """Return the handles on one station along an axis."""

    def slide_targets(self):
        for axis, knots in enumerate(self.stations):
            for i in range(1, len(knots) - 1):
                yield axis, i

    def can_remove(self, axis):
        return len(self.stations[axis]) > self.RANGE[0]

    def capacity(self, axis, index):
        knots = self.stations[axis]
        space = (knots[index + 1] - knots[index]) / self.min_gap
        return max(0, min(self.RANGE[1] - len(knots), int(space + 1e-9) - 1))

    def cut_values(self, axis, index, count=1, slide=0.0):
        lo, hi = self.stations[axis][index : index + 2]
        count = min(count, self.capacity(axis, index))
        values = np.linspace(lo, hi, count + 2)[1:-1]
        room = max(0.0, (hi - lo) / (count + 1) - self.min_gap)
        return self.snap(values + room * np.clip(slide, -1.0, 1.0))

    def slide_value(self, axis, index, fraction):
        knots = self.stations[axis]
        step = max(
            0.0, group_space(knots, index, 1 if fraction > 0 else -1) - self.min_gap
        )
        return self.snap(knots[index] + step * np.clip(fraction, -1.0, 1.0))

    def snap(self, value):
        return value

    def cut(self, axis, index, values):
        self.set_stations(axis, np.insert(self.stations[axis], index + 1, values))
        return np.concatenate(
            [self.slice_ids(axis, index + 1 + i) for i in range(len(values))]
        )

    def dissolve(self, axis, index):
        if self.can_remove(axis) and 0 < index < len(self.stations[axis]) - 1:
            self.set_stations(axis, np.delete(self.stations[axis], index))

    def slide_loop(self, axis, index, fraction):
        knots = self.stations[axis].copy()
        knots[index] = self.slide_value(axis, index, fraction)
        if not np.array_equal(knots, self.stations[axis]):
            self.set_stations(axis, knots)
