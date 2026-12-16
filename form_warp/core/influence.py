# SPDX-License-Identifier: GPL-3.0-or-later

"""Reach previews, read-only translation response and overlapping hover fades."""

from copy import copy
from dataclasses import dataclass

import numpy as np

from .cage_handles import Cage, Sections
from .section_turn import SectionFalloff


def prepare_reach(session):
    """Bind just the work that stays fixed throughout one Reach gesture."""
    guide = session.guide
    if session.attachment is not None:
        # A view transfer also transports the residual in the guide frame.
        return session.positions
    if isinstance(guide, Cage):
        delta = guide.displacement()
        return lambda w: guide.apply_displacement(w, delta)

    # Reach never changes a selected weight, even with Hold enabled.
    # Start every evaluation from the same selection to avoid feedback.
    ids = session.chosen
    fixed = session.shown[ids]

    def surroundings(weights):
        outside = weights.copy()
        outside[ids] = 0.
        moved = guide.positions(outside, session.conform)
        moved[ids] = fixed
        return moved

    return surroundings


def response(session, target, world):
    """Magnitude of the local response to grabbing the indicated controls.

    The cage displacement is linear except for lining transport. For nonlinear
    frames use the RMS of three small independent translations. Keep even
    temporary evaluated curve frames off the live guide.
    """
    guide = session.guide
    ids = np.asarray(target, dtype=int)
    balance = None
    if isinstance(guide, Sections) and guide.is_section(ids):
        try:
            balance = SectionFalloff(guide, ids, world, scaling=False)
        except (ValueError, np.linalg.LinAlgError):
            pass  # Same ordinary move fallback as FormWarp.begin.
    if isinstance(guide, Cage) and guide.lining is None:
        power = guide.weights[:, ids].sum(axis=1)
        if balance is not None:
            power += balance.field.sum(axis=1)
        return np.abs(power) * session.weights() * guide.protection_mask()

    trial = copy(session)
    trial.guide = copy(guide)
    step = 1e-5 * session.size
    power = np.zeros(len(session.shown))
    for offset in np.eye(3) * step:
        trial.guide.C = guide.C.copy()
        trial.guide.C[ids] += offset
        if balance is not None:
            balance.apply(trial.guide)
        delta = trial.positions() - session.shown
        power += np.einsum("ij,ij->i", delta, delta)
    return np.sqrt(power / 3) / step


def ease(t, curve):
    """Invert the time component of a cubic Bezier, as in the timing study."""
    if t <= 0 or t >= 1:
        return min(1.0, max(0.0, t))
    x1, y1, x2, y2 = curve

    def component(u, p, q):
        return 3 * u * (1 - u) ** 2 * p + 3 * u * u * (1 - u) * q + u**3

    lo, hi = 0.0, 1.0
    for _ in range(13):
        u = (lo + hi) / 2
        if component(u, x1, x2) < t:
            lo = u
        else:
            hi = u
    return component((lo + hi) / 2, y1, y2)


@dataclass
class Layer:
    ids: tuple
    values: np.ndarray
    start: float
    duration: float
    initial: float
    goal: float
    curve: tuple

    def opacity(self, now):
        return self.initial + (self.goal - self.initial) * ease(
            (now - self.start) / self.duration, self.curve
        )


class Hover:
    """Only a settled target needs a field. Never evaluate one per mouse event."""

    def __init__(self):
        self.hit = self.pending = self.active = self.anchor = None
        self.layers = []
        self.last_exit = -np.inf
        self.last_ids = None

    def point(self, now, hit, ids, xy, tolerance):
        self.hit = hit
        if self.active is not None and self.active.ids == ids:
            return
        if self.active is None and self.pending == ids:
            if ids is None or np.linalg.norm(xy - self.anchor) <= tolerance:
                return
        if self.active is not None:
            layer = self.active
            opacity = layer.opacity(now)
            self.last_ids = layer.ids
            self.last_exit = now if opacity > 0.12 else -np.inf
            layer.initial, layer.goal = opacity, 0.0
            layer.start = now + (0.025 if ids else 0.065)
            layer.duration, layer.curve = 0.210, (0.43, 0.0, 0.58, 1.0)
            self.active = None
        self.pending = ids
        if ids is not None:
            self.anchor = xy
            warm = now - self.last_exit < 0.275
            returning = warm and ids == self.last_ids
            self.due = now + (0.0 if returning else 0.085 if warm else 0.120)
            self.duration = 0.145 if returning else 0.414 if warm else 0.900
            self.curve = (0.18, 0.38, 0.35, 1.0) if warm else (0.48, 0.0, 0.38, 1.0)

    def tick(self, now, evaluate):
        self.layers = [l for l in self.layers if l.goal or now < l.start + l.duration]
        if self.pending is not None and now >= self.due:
            ids, self.pending = self.pending, None
            old = next((l for l in self.layers if l.ids == ids), None)
            if old is not None:
                self.layers.remove(old)
            elif len(self.layers) == 2:
                self.layers.sort(key=lambda l: l.opacity(now))
                self.layers.pop(0)
            try:
                field = old.values if old else evaluate(ids)
            except (ValueError, np.linalg.LinAlgError, FloatingPointError):
                # Degenerate trial frames must never cancel a user's edit.
                return
            self.active = Layer(
                ids, field, self.due, self.duration, old.opacity(now) if old else 0.0, 1.0, self.curve
            )
            self.layers.append(self.active)

    def animating(self, now):
        return self.pending is not None or any(now < l.start + l.duration for l in self.layers)

    def field(self, now):
        if not self.layers:
            return None
        # Keep clipping and contrast local to each highlight before blending.
        result = np.zeros_like(self.layers[0].values)
        for layer in self.layers:
            t = np.clip(layer.values * 1.65, 0.0, 1.0)
            result += layer.opacity(now) * t * t * (3.0 - 2.0 * t)
        return np.minimum(result, 1.0)
