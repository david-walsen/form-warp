# SPDX-License-Identifier: GPL-3.0-or-later

"""Recover a small tree of linked sections from surface distances."""

from itertools import combinations

import numpy as np

from .cage_fork import Fork
from .cage_surface import _cap, _open_end, _round_end, _IncompleteBand, unit
from .falloff import smooth


def more_tips(distance, ids, distances):
    """Extra distance off the union of all known tip-to-tip paths."""
    diameter = distances[0][ids[1]]
    excess = np.full(len(distances[0]), np.inf)
    strong = None
    for k in range(1, 9):
        for i in range(k):
            np.minimum(
                excess, distances[i] + distances[k] - distances[i][ids[k]], out=excess
            )
        if k < 2:
            continue
        tip = excess.argmax()
        if strong is None and excess[tip] < 0.22 * diameter:
            strong = len(ids)
        if excess[tip] < 0.14 * diameter or (strong is not None and k < 3):
            break
        if k == 8:
            if strong is None:
                return
            break
        ids.append(tip)
        distances.append(distance(tip))
    # Short tips are useful for tightly spaced fingers. Only let the
    # palm fit use them, then retry the original tree if it rejects them.
    if strong is not None and len(ids) > strong and len(ids) >= 5:
        yield _fields(ids, distances), True
    if strong is None or strong >= 4:
        yield _fields(ids[:strong], distances[:strong]), False


def _fields(ids, distances):
    # The closest path excluding a given tip bounds its independent limb.
    d = np.array(distances)
    pair = d[:, ids]
    fields = []
    for k in range(len(ids)):
        length, i, j = min(
            ((pair[k, i] + pair[k, j] - pair[i, j]) / 2, i, j)
            for i, j in combinations(range(len(ids)), 2)
            if k not in (i, j)
        )
        if length <= 0:
            return None
        t = length + (d[i] + d[j] - pair[k, i] - pair[k, j] - 2 * d[k]) / 4
        fields.append((t, length))
    return fields


def topology(D):
    """Neighbor joining on the matrix of surface distances between tips."""
    n = len(D)
    adj = {i: {} for i in range(n)}
    ids = list(range(n))

    def link(a, b, l):
        adj[a][b] = adj[b][a] = l

    while len(ids) > 2:
        u = len(adj)
        adj[u] = {}
        m = len(ids)
        total = D.sum(0) / (m - 2)
        i, j = min(
            combinations(range(m), 2),
            key=lambda ij: D[ij] - total[ij[0]] - total[ij[1]],
        )
        a, b = ids[i], ids[j]
        x = (D[i, j] + total[i] - total[j]) * 0.5
        link(u, a, x)
        link(u, b, D[i, j] - x)
        idx = [k for k in range(m) if k not in (i, j)]
        row = (D[i, idx] + D[j, idx] - D[i, j]) * 0.5
        D = np.pad(D[np.ix_(idx, idx)], (0, 1))
        D[-1, :-1] = D[:-1, -1] = row
        ids = [ids[k] for k in idx] + [u]
    link(ids[0], ids[1], D[0, 1])
    return adj


def metric(adj, n):
    """Distances from every node to every leaf in the inferred tree."""
    dist = np.full((len(adj), n), np.inf)

    def visit(u, i, d, parent):
        dist[u, i] = d
        for v, l in adj[u].items():
            if v != parent:
                visit(v, i, d + l, u)

    for i in range(n):
        visit(i, i, 0, None)
    return dist


def centers(p, ends, d, area, adj):
    """Estimate nodes by arrival-time differences, then intersect limb axes."""
    n = len(ends)
    dist = metric(adj, n)
    scale = np.median([next(iter(adj[i].values())) for i in range(n)]) * 0.17
    centers = {i: end.center for i, end in enumerate(ends)}

    def sample(at):
        e = np.std(d - at[:, None], axis=0)
        w = area * np.exp(-(e**2 - e.min() ** 2) / scale**2)
        return np.average(p, weights=w, axis=0)

    for k in range(n, len(adj)):
        centers[k] = sample(dist[k])
    lines = {}
    for k in range(n, len(adj)):
        for i in adj[k]:
            if i < n:
                lines[k, i] = ends[i].center, ends[i].normal
            else:
                m = sample(0.5 * (dist[k] + dist[i]))
                h = sample(0.7 * dist[k] + 0.3 * dist[i])
                j = sample(0.3 * dist[k] + 0.7 * dist[i])
                lines[k, i] = m, unit(j - h)
    for k in range(n, len(adj)):
        x = centers[k]
        M = 0.18 * np.eye(3)
        b = M @ x
        for i in adj[k]:
            c, v = lines[k, i]
            a = np.eye(3) - np.outer(v, v)
            M += a
            b += a @ c
        centers[k] = np.linalg.solve(M, b)

    return centers


def _merge_close(nodes, adj, n, points):
    """Two forks inside one another form a single four-way junction."""
    radii = {
        k: np.percentile(np.linalg.norm(points - nodes[k], axis=1), 0.5)
        for k in adj
        if k >= n
    }
    for i in list(radii):
        if i not in adj or len(adj[i]) != 3:
            continue
        for j in list(adj[i]):
            if j < i or len(adj[j]) != 3:
                continue
            if np.linalg.norm(nodes[i] - nodes[j]) >= radii[i] + radii[j]:
                continue
            del adj[i][j]
            del adj[j][i]
            for k, l in adj.pop(j).items():
                del adj[k][j]
                adj[k][i] = adj[i][k] = l
            nodes[i] = (nodes[i] + nodes.pop(j)) * 0.5
            break


def _junction(center, neighbors, points, radius):
    """Bisect incident directions in a plane separating all the limbs."""
    rays = unit(np.array([points[i] - center for i in neighbors]))
    options = []
    axes = [np.cross(b - a, c - a) for a, b, c in combinations(rays, 3)]
    if len(rays) > 3:
        axes.extend(np.cross(a, b) for a, b in combinations(rays, 2))
        axes.extend(a + b for a, b in combinations(rays, 2))
        axes.extend(
            np.cross(a - b, c - d)
            for (a, b), (c, d) in combinations(list(combinations(rays, 2)), 2)
        )
    for axis in axes:
        up = unit(axis)
        norm = np.linalg.norm(rays - np.outer(rays @ up, up), axis=1)
        if norm.min() < 0.24 or np.linalg.norm(up) < 0.9:
            continue
        projected = unit(rays - np.outer(rays @ up, up))
        angle = np.arctan2(
            projected @ np.cross(up, projected[0]), projected @ projected[0]
        )
        idx = angle.argsort()
        gap = np.diff(angle[idx], append=angle[idx[0]] + 2 * np.pi)
        if gap.min() > 0.48:
            options.append((gap.min() * norm.min(), idx, projected[idx], up))
    if not options:
        return None
    _, idx, rays, up = max(options, key=lambda item: item[0])
    neighbors[:] = [neighbors[k] for k in idx]
    radial = unit(np.cross(rays - np.roll(rays, 1, 0), up))
    return center + radius * (
        1.24 * radial[:, None] + 1.09 * np.array([-1, 1])[:, None] * up
    )


def _faces(p, adj, nodes, n):
    """Each shared edge is directed consistently along a connector."""
    faces, radii, order = {}, {}, {}
    queue = [(n, None)]
    while queue:
        i, parent = queue.pop()
        neighbors = list(adj[i])
        center = nodes[i]
        size = np.percentile(np.linalg.norm(p - center, axis=1), 1.5)
        if size <= 0:
            return None
        prism = _junction(center, neighbors, nodes, size)
        if prism is None:
            return None
        if parent is not None:
            # Choose the orientation of this whole junction so the four
            # rails run to corresponding corners without crossing.
            j = neighbors.index(parent)
            prism = np.roll(prism, -j, axis=0)
            neighbors = neighbors[j:] + neighbors[:j]
            near = faces[parent, i].reshape(2, 2, 3)
            if (near[0, 1] - near[0, 0]) @ (prism[0, 1] - prism[0, 0]) < 0:
                prism = prism[:, ::-1]
            if (near[1, 0] - near[0, 0]) @ (prism[1, 0] - prism[0, 0]) < 0:
                prism = np.roll(prism[::-1], 2, axis=0)
                neighbors = [parent, *neighbors[:0:-1]]
        radii[i] = size
        order[i] = neighbors
        for j, k in enumerate(neighbors):
            faces[i, k] = prism[[j, (j + 1) % len(neighbors)]].reshape(4, 3)
            if k >= n and k != parent:
                queue.append((k, i))
    return faces, radii, order


def _sections(p, ends, adj, nodes, divisions, size):
    n = len(ends)
    result = _faces(p, adj, nodes, n)
    if result is None:
        return None
    faces, radii, order = result
    edges = [(i, j) for i in order for j in order[i] if j < n or j > i]
    stride = 2 * divisions + 1
    addresses = {}
    corners, local, errors, keys = [], [], [], []
    for index, (i, j) in enumerate(edges):
        a, b = nodes[i], nodes[j]
        length = np.linalg.norm(b - a)
        if length < (1.7 * radii[i] if j < n else 1.15 * (radii[i] + radii[j])):
            return None
        direction = (b - a) / length
        root = faces[i, j]
        addresses[i, j] = index * stride
        if j < n:
            end = ends[j]
            ray = end.normal
            if ray @ direction < 0.52:
                return None
            # Give a terminal ring the orientation of its own limb.
            high = unit(root[1] - root[0])
            side = unit(np.cross(ray, high))
            if (root[2] - root[0]) @ side < 0:
                side = -side
            high = unit(high - (high @ ray) * ray)
            if np.linalg.norm(side) < 0.9:
                return None
            last = b + 1.1 * end.radius * (
                np.array([-1, -1, 1, 1])[:, None] * side
                + np.array([-1, 1, -1, 1])[:, None] * high
            )
        else:
            last = faces[j, i]
            addresses[j, i] = (index + 1) * stride - 1
        # The profile has a middle section even when its controls are
        # hidden. A new cut can reveal it without changing the surface.
        t = np.clip((p - a) @ direction / length, 0, 1)
        delta = p - a - t[:, None] * (b - a)
        error = np.linalg.norm(delta, axis=1)
        errors.append(error)
        middle = 0.5 * (root + last)
        # Nearby feet often lie in the very same slice. Only measure
        # the surface belonging to this limb, even on opposite sides
        # of a bulky hip.
        nearby = (abs(t - 0.5) < 0.09) & (error < 2.35 * radii[i])
        for k in adj[i]:
            if k == j:
                continue
            v = nodes[k] - a
            u = np.clip((p - a) @ v / (v @ v), 0, 1)
            nearby &= error < np.linalg.norm(p - a - u[:, None] * v, axis=1)
        if j < n:
            nearby &= error < 1.95 * ends[j].radius
        if nearby.sum() < 6:
            return None
        side = unit(middle[2] - middle[0])
        high = unit(middle[1] - middle[0])
        side = unit(side - (side @ direction) * direction)
        other = unit(np.cross(direction, side))
        high = other if other @ high > 0 else -other
        basis = np.array([side, high])
        uv = delta[nearby] @ basis.T
        lo, hi = np.percentile(uv, [1, 99], axis=0)
        if min(hi - lo) < size * 1.0e-4:
            return None
        mid = (lo + hi) / 2
        half = (hi - lo) * 0.54
        signs = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]])
        middle = 0.5 * (a + b) + (mid + half * signs) @ basis
        s = np.linspace(0, 1, stride)[:, None, None]
        block = (
            (1 - s) * root + s * last + 4 * s * (1 - s) * (middle - 0.5 * (root + last))
        )
        corners.append(block)
        keys.append(index * stride)
        if j >= n or np.linalg.norm(mid) > 0.32 * min(half):
            keys.append(index * stride + divisions)
        keys.append((index + 1) * stride - 1)
        local.append(np.clip(0.5 + 0.5 * ((delta @ basis.T - mid) / half), 0, 1))
    return (
        edges,
        addresses,
        radii,
        order,
        np.array(keys),
        np.vstack(corners),
        np.array(errors),
        np.array(local),
    )


def _bind(s, ends, nodes, divisions, result):
    edges, addresses, radii, order, keys, corners, errors, local = result
    n = len(ends)
    p = s.Vs
    stride = 2 * divisions + 1
    # Approach the same joint on either side of a boundary between
    # adjacent limbs. Only real tips count as ends for protection.
    label = errors.argmin(0)
    material = np.empty_like(p)
    blends = {i: np.zeros(len(p)) for i in order}
    for index, (i, j) in enumerate(edges):
        take = np.flatnonzero(label == index)
        if not len(take):
            return None
        axis = nodes[j] - nodes[i]
        t = np.clip((p[take] - nodes[i]) @ axis / (axis @ axis), 0, 1)

        # Distance to the angular bisector is linear across the
        # surface. A difference of radial distances would concentrate
        # almost the entire bend into a narrow strip beside the split.
        def clearance(u, v, x):
            axis = nodes[v] - nodes[u]
            ray = unit(axis)
            other = unit(np.array([nodes[k] - nodes[u] for k in order[u] if k != v]))
            normal = ray - other
            plane = ((p[take] - nodes[u]) @ normal.T) / (normal @ axis)
            return np.maximum(0, np.minimum(x, plane.min(1)))

        left = clearance(i, j, t)
        right = clearance(j, i, 1 - t) if j >= n else 1 - t
        total = left + right
        t = np.divide(left, total, out=t, where=total > 1e-8)
        material[take, 0] = index * stride + t * (stride - 1)
        material[take, 1:] = local[index, take]
        blends[i][take] = 1 - smooth(t / 0.46)
        if j >= n:
            blends[j][take] = 1 - smooth((1 - t) / 0.46)
    if len(s.V0) != len(p):
        material = material[s.near]
    joints = []
    for i, neighbors in order.items():
        addr = np.array([addresses[i, j] for j in neighbors])
        fade = blends[i] if len(s.V0) == len(p) else blends[i][s.near]
        rows = np.flatnonzero(fade > 0)
        vertices = corners[addr, :2].reshape(-1, 3)
        distance = np.linalg.norm(s.V0[rows, None] - vertices, axis=2)
        power = -((distance / radii[i]) ** 2)
        weights = np.exp(power - power.max(1, keepdims=True))
        weights *= fade[rows, None] / weights.sum(1, keepdims=True)
        joints.append((addr, rows, weights))
    return Fork(keys, corners, material, joints, stride)


def tree_fit(s, divisions, loops, area, distance, fields, fan_only=False):
    p = s.Vs
    ends = []
    for field, length in fields:
        loop = next((idx for idx in loops if field[idx].mean() > 0.72 * length), None)
        try:
            if loop is not None:
                end = _open_end(p, loop, field)
            else:
                end = _cap(p, s.Fs, area, field, length)
                if end is None or end.radius < length * 0.055:
                    end = _round_end(p, area, field, length)
        except _IncompleteBand:
            end = None
        if end is not None and end.radius < 0.34 * length:
            ends.append(end)
    if len(ends) < 4:
        return None
    return tree_from_ends(s, divisions, ends, area, distance, fan_only)


def tree_from_ends(s, divisions, ends, area, distance, fan_only=False):
    p = s.Vs
    d = np.array([distance(end.seeds) for end in ends])
    D = np.array([d[:, q.seeds].min(1) for q in ends])
    from .cage_fan import fan_fit

    fan = fan_fit(s, divisions, ends, d, D, area)
    if fan is not None or fan_only:
        return fan
    adj = topology(D)
    if min(l for edges in adj.values() for l in edges.values()) <= 0:
        return None
    nodes = centers(p, ends, d, area, adj)
    _merge_close(nodes, adj, len(ends), p)
    result = _sections(p, ends, adj, nodes, divisions, s.size)
    if result is None:
        return None
    return _bind(s, ends, nodes, divisions, result)
