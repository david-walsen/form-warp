# SPDX-License-Identifier: GPL-3.0-or-later

"""Choose a fitted cage by testing independent motion at surface extremities."""

import numpy as np

from . import mesh_graph
from .falloff import surface_distances
from .cage_handles import Cage, Sections
from .cage_surface import _cap, _round_end, _IncompleteBand, rims, trace_from_ends
from .cage_tree import _fields, tree_from_ends


def _prominence(graph, height):
    """Flood down from high points. At a merge the lower summit dies.

    The drop before its region meets a taller summit measures how far an
    apparent extremity persists. Individual sharp triangles die quickly.
    """
    ptr, nbr, _ = graph
    order = np.argsort(-height, kind="stable")
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))

    # Visit each edge from its later endpoint, retaining neighbor order.
    src = np.repeat(np.arange(len(order)), np.diff(ptr))
    uphill = rank[nbr] < rank[src]
    i, j = src[uphill], nbr[uphill]

    # At its first strictly upward merge a new vertex always loses.
    # Collapse these chains together. Keep ties for the ordered pass
    # below so a plateau retains exactly the same representative.
    basin = np.arange(len(order))
    first = np.flatnonzero(np.diff(i, prepend=-1))
    u, v = i[first], j[first]
    basin[u] = np.where(height[v] > height[u], v, u)
    while True:
        higher = basin[basin]
        if np.array_equal(basin, higher):
            break
        basin = higher

    crossing = basin[i] != basin[j]
    i, j = i[crossing], j[crossing]
    merges = np.argsort(rank[i], kind="stable")
    parent = basin.tolist()

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    peaks = []
    for point, neighbor in zip(i[merges].tolist(), j[merges].tolist()):
        current, other = root(point), root(neighbor)
        if other == current:
            continue
        if height[other] > height[current]:
            current, other = other, current
        if height[other] > height[point]:
            peaks.append((height[other] - height[point], other))
        parent[other] = current
    peaks.append((height[order[0]] - height[order[-1]], root(order[-1])))
    return sorted(peaks, reverse=True)


def _probes(graph, step, distance):
    # Keep the two distance fields used for discovery. Their sources
    # are usually two of the peaks that the builders will need.
    first = distance(0)
    if not np.isfinite(first).all():
        return np.empty(0, int), {}
    a = first.argmax()
    cache = {a: distance(a)}
    b = cache[a].argmax()
    cache[b] = distance(b)
    peaks = _prominence(graph, np.maximum(cache[a], cache[b]))
    ids = [i for drop, i in peaks if drop > step][:8]
    return np.array(ids, int), cache


def _matches(guide, ids):
    """Match surface probes to rings by both proximity and motion.

    Two peaks on the same broad cap may legitimately move together.
    Every proposed ring still needs a separate witness. Remote peaks
    outside a ring must stay still when that ring moves.
    """
    rings = np.array([x.ravel() for x in guide.end_grids()])
    corners = guide.C0[rings]
    center = corners.mean(1)
    radius = np.linalg.norm(corners - center[:, None], axis=2).max(1)
    gap = np.linalg.norm(guide.s.Vs[ids, None] - center, axis=2)
    near = gap <= radius
    response = guide.weights[ids][:, rings].sum(2)
    # Simulate moving each ring by a unit. Its nearby samples must
    # follow it more than they follow any of the other rings.
    valid = np.linalg.norm(response - near, axis=1) < 0.5
    return near & valid[:, None] & (near.sum(1) == 1)[:, None], valid


def _build(s, distance, area, ids, distances, bridge, previous):
    fields = _fields(ids, distances)
    if fields is None or (len(ids) == 3 and bridge):
        return None
    # A short, poorly supported limb can rule out the entire candidate.
    # Test these first, keeping the original order for the layout.
    ends = [None] * len(ids)
    for k in sorted(range(len(ids)), key=lambda k: fields[k][1]):
        tip = ids[k]
        field, length = fields[k]
        # Dropping one peak can change other tips' independent lengths.
        # Only reuse a fitted end if its entire input is unchanged.
        last = previous.get(tip)
        if last is not None and length == last[0] and np.array_equal(field, last[1]):
            end = last[2]
        else:
            end = _cap(s.Vs, s.Fs, area, field, length)
            if end is None or end.radius < 0.055 * length:
                end = _round_end(
                    s.Vs,
                    area,
                    field,
                    length,
                    shoulder=None,
                    max_radius_fraction=1 / 1.25,
                )
            previous[tip] = length, field, end
        if end is None:
            return None
        ends[k] = end
    if len(ends) > 3:
        return tree_from_ends(
            s, Sections.divisions, ends, area, distance, fan_only=bridge
        )
    return trace_from_ends(s, Sections.divisions, ends, area, distance)


def _surface_edges(s):
    # A triangle diagonal absent from the original edge set splits a
    # polygon. Add both diagonals across a quadrilateral to avoid bias.
    n = len(s.Vs)

    def code(e):
        a, b = e.T
        return np.minimum(a, b).astype(np.int64) * n + np.maximum(a, b)

    edges = np.vstack([s.Fs[:, [1, 2]], s.Fs[:, [2, 0]], s.Fs[:, [0, 1]]])
    ids = code(edges)
    # A sentinel above any valid edge keeps lookups past the end safe.
    boundary = np.append(np.sort(code(s.Es)), n * n)
    diagonal = (boundary[np.searchsorted(boundary, ids)] != ids).reshape(3, -1)
    # Larger polygons may have several internal diagonals. Only join
    # triangle pairs with precisely one non-boundary edge on each side.
    missing = np.flatnonzero(diagonal & (diagonal.sum(0) == 1))
    if not len(missing):
        return s.Es
    chosen = missing[np.argsort(ids[missing])]
    pair = np.flatnonzero(np.diff(ids[chosen]) == 0)
    first = chosen[pair]
    far = s.Fs.T.ravel()[chosen]
    return np.vstack((s.Es, edges[first], np.column_stack((far[pair], far[pair + 1]))))


def discover(s, incumbent=None):
    """Try one shared discovery pass for a fully selected branching mesh.

    Without an incumbent this runs before any layout is built. Return None
    to defer to the usual fitter. With one, require a strict improvement
    without merging or losing previously independent responses.
    """
    if len(s.Vs) != len(s.V0) or len(s.Vs) < 100 or getattr(s, "Fs", None) is None:
        return None
    loops, bridge = rims(s.Vs, s.Fs)
    if loops is None or loops:
        return None
    edges = _surface_edges(s)
    i, j = edges.T
    lengths = np.linalg.norm(s.Vs[i] - s.Vs[j], axis=1)
    graph = mesh_graph.graph(s.Vs, edges, lengths=lengths)
    # Extra diagonals must not change the mesh resolution estimate.
    step = np.median(lengths[: len(s.Es)])
    distance = surface_distances(graph, step)
    ids, cache = _probes(graph, step, distance)
    minimum = 2 if incumbent is None else len(incumbent.end_grids())
    if len(ids) <= minimum:
        return None
    old = _matches(incumbent, ids)[0] if incumbent is not None else None
    area = mesh_graph.vertex_weights(s.Vs, s.Es, s.Fs)
    distances = [cache[i] if i in cache else distance(i) for i in ids]
    previous = {}
    for n in range(len(ids), minimum, -1):
        try:
            fit = _build(s, distance, area, ids[:n], distances[:n], bridge, previous)
        except _IncompleteBand:
            continue
        if fit is None:
            continue
        candidate = Sections(s, None, fit=fit)
        matches, valid = _matches(candidate, ids)
        if not valid.all() or not matches[:n].any(0).all():
            continue
        if old is not None:
            if (old.any(1) & ~matches.any(1)).any() or (
                (old.T @ matches).sum(0) > 1
            ).any():
                continue
        return candidate
    return None


def fit_cage(s, previous=None):
    """Reuse a validated cage directly. Keep compatible edits on a changed surface."""
    candidate = discover(s)
    if candidate is not None:
        if previous is None:
            return None, candidate
        axes, fit = None, candidate.shape
    else:
        axes, fit = Sections.infer(s)
        if axes is None and fit is None and previous is None:
            return None, Cage(s)
    return axes, Sections(s, axes, previous, fit)


def compare(s, incumbent):
    if isinstance(incumbent, Sections):
        candidate = discover(s, incumbent)
        if candidate is not None:
            return candidate
    return incumbent
