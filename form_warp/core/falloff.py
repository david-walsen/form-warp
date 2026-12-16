# SPDX-License-Identifier: GPL-3.0-or-later

"""Surface-distance influence and weighted frame transport."""
import heapq

import numpy as np

from .curve_fit import Guide, norm, unit


def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * x * (x * (6 * x - 15) + 10)


def continuation(change, travel):
    """Ease back to carrying the rim when projecting would flatten a wall or cap.

    Compare the extra correction with the chord to the rim. Keep the full
    continuation up to 30 degrees and stop just short of a right angle.
    """
    distance = norm(travel, axis=1)
    slope = np.divide(abs(change), distance, out=np.ones_like(change), where=distance > 0)
    return smooth((.95 - slope) / .45)


def spread(g, sources, labels):
    """Surface distance from the nearest source, and that source's label carried along."""
    # Keep the adjacency packed. Converting both directions of every
    # edge into Python integers and floats dwarfs a small selection.
    ptr, nbr, w = map(memoryview, g)
    d = [np.inf] * (len(ptr) - 1)
    lab = [0.0] * (len(ptr) - 1)
    heap = []
    for s, l in zip(sources.tolist(), labels.tolist()):
        d[s], lab[s] = 0.0, l
        heap.append((0.0, s))
    heapq.heapify(heap)
    while heap:
        du, u = heapq.heappop(heap)
        if du > d[u]:
            continue
        for k in range(ptr[u], ptr[u + 1]):
            nd = du + w[k]
            if nd < d[nbr[k]]:
                d[nbr[k]], lab[nbr[k]] = nd, lab[u]
                heapq.heappush(heap, (nd, nbr[k]))
    return np.array(d), np.array(lab)


def surface_distances(graph, step):
    """Prepare a solver shared by the point probes and the whole end rings.

    Surface edges have nonnegative lengths. Process the nearest pending
    vertices together, revisiting any vertex whose distance improves.
    The band width only schedules work. It never rounds a path length.
    """
    ptr, neighbors, lengths = graph
    degree = np.diff(ptr)
    n = len(degree)
    width = degree.max(initial=0)

    def heap(sources):
        ids = np.atleast_1d(sources)
        return spread(graph, ids, ids)[0]

    # Pad short rows to let NumPy visit a whole wave of neighbors at once.
    # A single high-valence pole must not make this allocation quadratic.
    if width > 16 or not step > 0:
        return heap
    target = np.zeros((n, width), dtype=np.intp)
    cost = np.full((n, width), np.inf)
    valid = np.arange(width) < degree[:, None]
    target[valid] = neighbors
    cost[valid] = lengths

    def distances(sources):
        d = np.full(n, np.inf)
        pending = np.zeros(n, bool)
        d[sources] = 0
        active = np.atleast_1d(sources)
        # Bound both repeated relaxations and full pending-mask scans.
        # Very long thin strips and irregular weights can favor the heap.
        budget = 6 * n
        while active.size:
            budget -= active.size + 16 + n // 256
            if budget < 0:
                return heap(sources)
            values = d[active]
            front = active[values <= values.min() + 1.5 * step]
            pending[front] = False
            j = target[front]
            proposal = d[front, None] + cost[front]
            better = proposal < d[j]
            changed = j[better]
            # Several paths can reach the same vertex in one wave.
            np.minimum.at(d, changed, proposal[better])
            pending[changed] = True
            active = np.flatnonzero(pending)
        return d

    return distances


def _axis_angle(R):
    angle = np.arccos(np.clip((np.trace(R, axis1=1, axis2=2) - 1) / 2, -1, 1))
    axis = np.stack([R[:, 2, 1] - R[:, 1, 2], R[:, 0, 2] - R[:, 2, 0], R[:, 1, 0] - R[:, 0, 1]], 1)
    length = norm(axis, axis=1, keepdims=True)
    # At a half turn the skew part vanishes. R + I is twice the
    # projector onto the rotation axis. Take its best-supported column.
    half = (length[:, 0] <= 1e-12) & (angle > np.pi / 2)
    if half.any():
        projector = R[half] + np.eye(3)
        k = np.argmax(projector.diagonal(axis1=1, axis2=2), axis=1)
        axis[half] = projector[np.arange(len(k)), :, k]
        length[half] = norm(axis[half], axis=1, keepdims=True)
        angle[half] = np.pi
    return np.divide(axis, length, out=np.zeros_like(axis), where=length > 1e-12), angle


def turned(R, w, v):
    """Vectors v turned by the fraction w of each rotation R (axis-angle)."""
    axis, angle = _axis_angle(R)
    return _rotate(axis, (w * angle)[:, None], v)


class Bend:
    """How the rest mesh samples a bend, independent of the moving handles.

    A point a distance d from the guide averages motion over a window of
    radius blur * d. Very narrow windows use the exact local motion.
    """

    def __init__(self, guide, points, sig, blur=1.0):
        self.guide, self.sig = guide, sig
        self.u = np.linspace(0, 1, Guide.M)
        self.here = guide._lerp(sig, guide.P)
        self.offset = points - self.here
        half = blur * norm(self.offset, axis=1) / guide.L
        lo, hi = np.clip(sig - half, 0, 1), np.clip(sig + half, 0, 1)
        wide = hi - lo > 2 * self.u[1]
        self.narrow = np.flatnonzero(~wide)
        self.width = np.where(wide, hi - lo, 1)[:, None]
        self.lo, self.hi = self._interval(lo), self._interval(hi)
        self.rest = guide.at(self.u, twisted=False)
        self.center = self.average(self.rest[0])
        self.tangent = unit(guide._lerp(sig, guide.T))

    def _interval(self, s):
        at = s * (len(self.u) - 1)
        i = np.minimum(at.astype(int), len(self.u) - 2)
        return i, (at - i)[:, None]

    def average(self, field):
        """Integrate once along the guide. Interpolate all channels together."""
        total = np.zeros_like(field)
        np.cumsum((field[1:] + field[:-1]) * (.5 * self.u[1]), axis=0, out=total[1:])

        def at(interval):
            i, fraction = interval
            a = total.take(i, axis=0)
            return a + (total.take(i + 1, axis=0) - a) * fraction

        mean = (at(self.hi) - at(self.lo)) / self.width
        if len(self.narrow):
            i, t = self._interval(self.sig[self.narrow])
            mean[self.narrow] = field[i] + (field[i + 1] - field[i]) * t
        return mean

    def apply(self, guide, w):
        _, n0, b0, t0, _ = self.rest
        p, n, b, t, scale = guide.at(self.u, twisted=False)
        R = n[:, :, None] * n0[:, None, :] + b[:, :, None] * b0[:, None, :] + t[:, :, None] * t0[:, None, :]
        axis, angle = _axis_angle(R)
        spin = axis * angle[:, None]
        field = self.average(np.column_stack((p, spin, np.log(scale))))

        # Scale and roll about the actual cross-section center before
        # rotating about the averaged center, which can lie inside the bend.
        v = self.offset
        if np.any(field[:, 6]):
            grow = np.expm1(w * field[:, 6])[:, None]
            v = v + grow * (v - np.einsum("ij,ij->i", v, self.tangent)[:, None] * self.tangent)
        if guide.twist.any() or self.guide.twist.any():
            roll = np.interp(self.sig, guide.sig, guide.twist) - np.interp(self.sig, self.guide.sig, self.guide.twist)
            v = _rotate(self.tangent, (w * roll)[:, None], v)
        v = v + (self.here - self.center)
        spin = field[:, 3:6] * w[:, None]
        th = norm(spin, axis=1, keepdims=True)
        axis = np.divide(spin, th, out=np.zeros_like(spin), where=th > 1e-12)
        return self.center + w[:, None] * (field[:, :3] - self.center) + _rotate(axis, th, v)


def _rotate(axis, theta, v):
    c = np.cos(theta)
    return v * c + np.cross(axis, v) * np.sin(theta) + axis * np.einsum("ij,ij->i", axis, v)[:, None] * (1 - c)
