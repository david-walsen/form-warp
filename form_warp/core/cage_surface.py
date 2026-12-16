# SPDX-License-Identifier: GPL-3.0-or-later

"""Find swept and branching cages when the mesh has lost its quad loops."""

from typing import NamedTuple

import numpy as np
from . import mesh_graph
from .falloff import surface_distances


def rims(p, f):
    """Return rim loops and whether a closed bridge requires the fan layout."""
    e = np.sort(np.stack((f, np.roll(f, 1, 1)), axis=-1).reshape(-1, 2), axis=1)
    codes = e[:, 0] * len(p) + e[:, 1]
    order = codes.argsort()
    same = np.diff(codes[order]) == 0
    if np.any(same[:-1] & same[1:]):
        return None, False
    chi = len(p) + len(f) - (len(order) - same.sum())
    if not -6 <= chi <= 2:
        return None, False
    i, j = order[:-1][same], order[1:][same]
    n = np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]])
    n = unit(n)
    sharp = np.abs((n[i // 3] * n[j // 3]).sum(1)) < 0.68
    boundary = order[~np.r_[False, same] & ~np.r_[same, False]]
    edges = e[np.r_[boundary, i[sharp]]]
    adj = {}
    for a, b in edges.tolist():
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)
    loops = []
    while adj:
        stack = [next(iter(adj))]
        comp = []
        valid = True
        while stack:
            node = stack.pop()
            if node not in adj:
                continue
            nbr = adj.pop(node)
            valid &= len(nbr) == 2
            comp.append(node)
            stack.extend(nbr)
        if valid and len(comp) >= 6:
            loops.append(np.array(comp))
    if not loops and chi == 0 and not len(boundary):
        # A single narrow bridge in a voxel remesh can close the gap
        # between two tips. Only admit it for a validated fan.
        return [], True
    if len(loops) < 2 - chi:
        return None, False
    return loops, False


def _layers(n, edges, loops):
    """Layer by minimum edge count. Either diagonal crosses exactly one row."""
    from collections import deque

    neighbors = [[] for _ in range(n)]
    for a, b in edges.tolist():
        neighbors[a].append(b)
        neighbors[b].append(a)
    distances = []
    for loop in loops:
        levels = [-1] * n
        queue = deque(loop.tolist())
        for k in queue:
            levels[k] = 0
        while queue:
            k = queue.popleft()
            d = levels[k] + 1
            for j in neighbors[k]:
                if levels[j] == -1:
                    levels[j] = d
                    queue.append(j)
        if -1 in levels:
            return None
        distances.append(np.array(levels))
    if len(loops) == 2:
        a, b = distances
        m = len(loops[0])
        if (
            a.max() < 7
            or not (a + b == a.max()).all()
            or not (np.bincount(a) == m).all()
        ):
            return None
        return a.argsort(kind="stable").reshape(-1, m)
    pairs = np.array([d[loops[(i + 1) % 3]].min() for i, d in enumerate(distances)])
    if pairs.sum() % 2:
        return None
    spans = pairs.sum() // 2 - np.roll(pairs, -1)
    if spans.min() < 7:
        return None
    arms = []
    used = np.zeros(n, int)
    for d, loop, span in zip(distances, loops, spans):
        if d.max() < span or not (np.bincount(d)[: span + 1] == len(loop)).all():
            return None
        rows = d.argsort(kind="stable")[: (span + 1) * len(loop)].reshape(
            -1, len(loop)
        )[::-1]
        used[rows] += 1
        arms.append(rows)
    poles = np.flatnonzero(used == 3)
    if len(poles) != 2 or not used.all():
        return None
    for arm in arms:
        if not (used[arm[1:]] == 1).all() or (used[arm[0]] < 2).any():
            return None
    return arms, poles


def _candidates(p, edges, area):
    """The excess distance via a third tip distinguishes a Y from a bend."""
    graph = mesh_graph.graph(p, edges)
    distance = surface_distances(graph, np.median(graph[2]) if len(edges) else 0)
    first = distance(0)
    if not np.isfinite(first).all():
        return None
    i = first.argmax()
    a = distance(i)
    j = a.argmax()
    b = distance(j)
    diameter = a[j]
    if diameter <= 0 or area.sum() > 0.85 * diameter**2:
        return None
    k = (a + b).argmax()
    excess = (a[k] + b[k]) / diameter
    if excess >= 1.23:
        c = distance(k)
        from .cage_tree import more_tips

        for extra, fan_only in more_tips(distance, [i, j, k], [a, b, c]):
            if extra is not None:
                yield distance, extra, fan_only
        lengths = 0.5 * np.array(
            [diameter + a[k] - b[k], diameter + b[k] - a[k], a[k] + b[k] - diameter]
        )
        q = np.stack([a, b, c]) - lengths[:, None]
        fields = 0.75 * (q.mean(0) - q)
        yield distance, list(zip(fields, lengths)), False
    # A short branch can have the same detour as a broad bend. Keep
    # the two-ended interpretation if the three arms fail validation.
    if excess < 1.36:
        t = (a - b + diameter) * 0.5
        yield distance, [(diameter - t, diameter), (t, diameter)], False


class _IncompleteBand(Exception):
    pass


class _End(NamedTuple):
    center: np.ndarray
    normal: np.ndarray
    radius: float
    seeds: np.ndarray
    rounded: bool = False


def _round_end(p, area, field, length, *, shoulder: float | None = 1.55, max_radius_fraction=0.4):
    """Walk a support plane onto a rounded pole using the shoulder behind it."""
    u = field / length
    # A quarter of a tube of length L has approximately pi*r*L/2 area.
    radius = area[u > 0.75].sum() / (0.5 * np.pi * length)

    # Avoid finding the opposite tip on the same support plane of a U.
    # Include the junction for short arms whose shoulder lies inside it.
    local = u > max(-0.15, 0.5 - 2.5 * radius / length)
    x, weight = p[local], area[local]
    outer = u[local] > 0.60

    def mean(mask):
        if area[mask].sum() <= 0:
            raise _IncompleteBand
        return np.average(p[mask], axis=0, weights=area[mask])

    ray = unit(mean(u > 0.9) - mean((u > 0.45) & (u < 0.64)))
    remaining = 18
    while True:
        if not 0.01 * length < radius < max_radius_fraction * length:
            return None
        # A narrow band at the tip and a second band across the shaft
        # estimate the local tangent. Weight by area even on dense caps.
        z = x @ ray
        depth = z[outer].max() - z
        pole = weight * np.exp(-0.5 * (depth / (0.32 * radius)) ** 2)
        pole_mass = pole.sum()
        if pole_mass <= 0:
            return None
        offset = depth[:, None] * ray
        tip = ((x + offset) * pole[:, None]).sum(0) / pole_mass
        side = np.linalg.norm(x - tip + offset, axis=1)
        # The offline discovery trial samples closer to the pole if
        # the usual shoulder would reach into the junction. Re-evaluate
        # as the initial area estimate converges on the section radius.
        at = shoulder if shoulder is not None else min(1.55, max(1.25, 0.375 * length / radius))
        band = weight * np.exp(-0.5 * ((depth / radius - at) / 0.27) ** 2)
        band[side > 2.6 * radius] = 0
        band_mass = band.sum()
        if band_mass <= 0:
            return None
        mid = (x * band[:, None]).sum(0) / band_mass
        tangent = unit(tip - mid)
        width = np.sqrt((side**2 * band).sum() / band_mass)
        if np.linalg.norm(tangent - ray) < 1e-4 and abs(width - radius) < 1e-3 * radius:
            break
        ray = tangent
        radius = (radius + width) * 0.5
        remaining -= 1
        if not remaining:
            break
    seeds = np.flatnonzero(local)[(depth < 0.13 * radius) & (side < radius)]
    if len(seeds) < 3 or np.linalg.norm(ray) < 0.9:
        return None
    return _End(tip, ray, radius, seeds, rounded=True)


def _cap(p, tri, area, field, length):
    """Estimate the dominant terminal plane using area, not vertex count."""

    def avg(a, b):
        mask = (field >= a * length) & (field <= b * length)
        if area[mask].sum() == 0:
            raise _IncompleteBand
        return np.average(p[mask], weights=area[mask], axis=0)

    i, j, k = tri.T
    end = (field[i] + field[j] + field[k]) / 3 > 0.68 * length
    patch = p[tri[end]]
    normals = np.cross(patch[:, 1] - patch[:, 0], patch[:, 2] - patch[:, 0])
    masses = np.linalg.norm(normals, axis=1)
    if not masses.sum() > 0:
        return None
    c = patch.mean(1)
    b = unit(normals)
    samples = np.searchsorted(
        masses.cumsum(), np.linspace(0.01, 0.99, 60) * masses.sum()
    )
    axes = b[samples]
    dist = np.abs(axes @ c.T - (axes * c[samples]).sum(1)[:, None])
    score = ((dist < length * 0.009) & (np.abs(axes @ b.T) > 0.96)) @ masses
    hint = unit(avg(0.9, 1.1) - avg(0.68, 0.77))
    error = abs(axes @ p[field.argmax()] - (axes * c[samples]).sum(1))
    score *= (0.17 + abs(axes @ hint) ** 2) / (1 + (error / (0.045 * length)) ** 2)
    best = score.argmax()
    ray = axes[best]
    pos = c[samples[best]]
    mass = 0.
    for _ in range(3):
        cos = b @ ray
        mask = (abs(cos) > 0.96) & (abs((c - pos) @ ray) < length * 0.012)
        mass = masses[mask].sum()
        if not mass > 0:
            return None
        ray = unit((b[mask] * np.sign(cos[mask, None]) * masses[mask, None]).sum(0))
        pos = np.average(c[mask], weights=masses[mask], axis=0)
    radius = np.sqrt(mass / (2 * np.pi))
    if ray @ (pos - avg(0.5, 0.66)) < 0:
        ray = -ray
    if radius < 0.014 * length or radius > 0.36 * length or np.linalg.norm(ray) < 0.9:
        return None
    offset = p - pos
    ids = np.flatnonzero(abs(offset @ ray) < 0.07 * radius)
    ids = ids[np.linalg.norm(offset[ids], axis=1) < 1.32 * radius]
    if len(ids) < 5:
        return None
    # The tangent plane on the side of a dome can look deceptively flat.
    # Require a supporting face near the end of the limb.
    if ray @ hint < 0.25 or ((p[field > 0.7 * length] - pos) @ ray).max() > 0.035 * radius:
        return None
    return _End(pos, ray, radius, ids)


def _open_end(p, idx, field):
    x = p[idx]
    side = np.linalg.norm(x - np.roll(x, 1, axis=0), axis=1)
    center = np.average(x, weights=side + np.roll(side, -1), axis=0)
    _, values, axes = np.linalg.svd(x - center, full_matrices=False)
    if values[1] < 0.35 * values[0] or values[2] > 0.25 * values[1]:
        return None
    normal = axes[-1]
    if normal @ (center - p[field.argmin()]) < 0:
        normal = -normal
    return _End(center, normal, np.mean(np.linalg.norm(x - center, axis=1)), idx)


def _bands(p, ends, area, distance):
    """Use distances from the entire rim to remove angular bias."""
    ids = [end.seeds for end in ends]
    d = np.array([distance(i) for i in ids])
    if len(ends) == 2:
        if (d[0] + d[1]).min() <= 0:
            return None
        return None, [d[0] / (d[0] + d[1])]
    pairs = np.array([d[i, ids[(i + 1) % 3]].min() for i in range(3)])
    lengths = pairs.sum() * 0.5 - np.roll(pairs, -1)
    if lengths.min() <= 0:
        return None
    q = d - lengths[:, None]
    fields = (q.mean(axis=0) - q) * 0.75
    # The sum of distances is smallest near the junction. Sample its
    # two sides separately to avoid a bias toward the wider branch.
    total = d.sum(0)
    weights = area * np.exp(-(total - total.min()) / (0.09 * lengths.min()))
    tips = np.stack([end.center for end in ends])
    normal = unit(np.cross(tips[1] - tips[0], tips[2] - tips[0]))
    if np.linalg.norm(normal) < 0.9 or weights.sum() <= 0:
        return None
    middle = np.average(p, weights=weights, axis=0)
    z = (p - middle) @ normal
    poles = []
    for sign in (-1, 1):
        support = weights * np.maximum(sign * z, 0) ** 3
        if support.sum() <= 0:
            return None
        poles.append(np.average(p, weights=support, axis=0))
    center = np.mean(poles, axis=0)
    return center, fields / lengths[:, None]


def unit(v):
    return v / np.maximum(
        np.linalg.norm(v, axis=-1, keepdims=True), np.finfo(float).tiny
    )


def _resample(line, f):
    t = np.r_[0, np.linalg.norm(np.diff(line, axis=0), axis=1).cumsum()]
    return np.column_stack([np.interp(f * t[-1], t, v) for v in line.T])


def _smoothline(line):
    out = line.copy()
    out[1:-1] = (line[:-2] + 2 * line[1:-1] + line[2:]) / 4
    return out


def _trace(s, area, field, ends, hub):
    """Refine a coarse surface path with actual plane/edge intersections."""
    p = s.Vs
    start = ends[0].center if hub is None else hub
    finish, ray = ends[-1].center, ends[-1].normal
    bins = np.linspace(0.09, 0.91, 23) if hub is None else np.linspace(0.26, 0.82, 10)
    weight = np.exp(-(((field[None] - bins[:, None]) / 0.047) ** 2)) * area
    if weight.sum(1).min() < 1e-8 * area.sum():
        return None
    points = weight @ p / weight.sum(1)[:, None]
    n = 41 if hub is None else 21
    ts = np.linspace(0, 1, n)
    line = _resample(_smoothline(np.vstack([start, points, finish])), ts)
    a, b = s.Es.T
    tolerance = 0.21 if hub is None else 0.37
    position = field[a]
    if hub is not None:
        # Only stations 4 onward intersect the arm. Discard edges outside
        # every station's window once, preserving the angular reference.
        keep = (ts[4] - position < tolerance) & (position - ts[-1] < tolerance)
        a, b, position = a[keep], b[keep], position[keep]
    angles = np.arange(32) * np.pi / 16
    rows = np.empty((n, len(angles), 3))
    for _ in range(3):
        direction = unit(np.gradient(line, axis=0))
        direction[-1] = ray
        if hub is None:
            direction[0] = -ends[0].normal
            if direction[0] @ direction[1] < 0:
                direction[0] *= -1
        if direction[-1] @ direction[-2] < 0:
            direction[-1] *= -1
        for i, (point, axis) in enumerate(zip(line, direction)):
            if hub is not None and i < 4:
                continue
            pos = (p - point) @ axis
            if i == 0:
                pos -= ends[0].radius * (0.55 if ends[0].rounded else 0.11)
            if i == n - 1:
                pos += ends[-1].radius * (0.55 if ends[-1].rounded else 0.11)
            cut = (pos[a] < 0) != (pos[b] < 0)
            cut &= abs(position - ts[i]) < tolerance
            u, v = a[cut], b[cut]
            w = pos[u] / (pos[u] - pos[v])
            q = p[u] + w[:, None] * (p[v] - p[u]) - point
            q -= np.outer(q @ axis, axis)
            if len(q) < 5:
                return None
            size = np.linalg.norm(q, axis=1)
            q = q[(size < np.median(size) * 1.85) & (size > 1.0e-8 * s.size)]
            if len(q) < 5:
                return None
            x = unit(q[0])
            y = np.cross(axis, x)
            angle = np.arctan2(q @ y, q @ x)
            if np.diff(np.sort(angle), append=angle.min() + 2 * np.pi).max() > 2.7:
                return None
            cloud = np.column_stack(
                [np.interp(angles, angle, c, period=2 * np.pi) for c in q.T]
            )
            rows[i] = point + cloud
        if hub is not None:
            origin = rows[4].mean(0)
            for i in range(4):
                rows[i] = rows[4] - origin + start + (origin - start) * i / 4
        center = rows.mean(1)
        center[0] = start
        center[-1] = finish
        line = _resample(_smoothline(center), ts)
    return rows - rows.mean(1, keepdims=True) + line[:, None]


def project(points, center, normal, t, frame, mid, half):
    """Locate vertices between neighboring section planes on a traced sleeve."""
    P = center - center[0]
    v = points - center[0]
    distance = (v * v).sum(1)[:, None] + (P * P).sum(1) - 2 * v @ P.T
    j = distance.argmin(1)
    near = np.sqrt(np.maximum(distance[np.arange(len(v)), j], 0))
    side = ((points - center[j]) * normal[j]).sum(1)
    i = np.clip(j - (side < 0), 0, len(t) - 2)
    a = ((points - center[i]) * normal[i]).sum(1)
    b = ((points - center[i + 1]) * normal[i + 1]).sum(1)
    f = np.clip(np.divide(a, a - b, out=(j - i).astype(float), where=a > b), 0, 1)

    def local(k):
        q = np.einsum("ij,ikj->ik", points - center[k], frame[k])
        return np.column_stack((t[k], 0.5 + 0.5 * (q - mid[k]) / half[k]))

    coords = (1 - f[:, None]) * local(i) + f[:, None] * local(i + 1)
    return np.clip(coords, 0, 1), near


def _trace_surface(s, divisions, loops, area, distance, fields):
    p = s.Vs
    ends = []
    for t, l in fields:
        loop = next((idx for idx in loops if t[idx].mean() > 0.72 * l), None)
        if loop is not None:
            end = _open_end(p, loop, t)
        else:
            end = _cap(p, s.Fs, area, t, l)
            if end is None:
                end = _round_end(p, area, t, l)
        if end is None:
            return None
        ends.append(end)
    return trace_from_ends(s, divisions, ends, area, distance)


def trace_from_ends(s, divisions, ends, area, distance):
    from .cage_sweep import fit_sweep
    from .cage_fork import fit_fork

    p = s.Vs
    result = _bands(p, ends, area, distance)
    if result is None:
        return None
    hub, fields = result
    if hub is None:
        rows = _trace(s, area, fields[0], ends, None)
        if rows is None:
            return None
        return fit_sweep(s, 3 * divisions, rows)
    arms = [_trace(s, area, t, [end], hub) for end, t in zip(ends, fields)]
    if any(a is None for a in arms):
        return None
    rays = unit(np.array([end.center - hub for end in ends]))
    up = unit(np.cross(rays[1] - rays[0], rays[2] - rays[0]))
    radial = np.linalg.norm(p - hub, axis=1)
    local = radial < np.quantile(radial, 0.13)
    if local.sum() < 6:
        return None
    radius = np.percentile(abs((p[local] - hub) @ up), 98)
    return fit_fork(s, divisions, arms, hub, up * radius)


def recover(s, divisions):
    faces = getattr(s, "Fs", None)
    if faces is None or len(faces) < 80:
        return None
    loops, bridge = rims(s.Vs, faces)
    if loops is None:
        return None
    loops.sort(key=np.min)
    if len(loops) in (2, 3):
        rows = _layers(len(s.Vs), s.Es, loops)
        if rows is not None:
            if len(loops) == 2:
                from .cage_sweep import sweep

                return sweep(s, 3 * divisions, rows)
            from .cage_fork import fork

            return fork(s, divisions, rows)
    if len(loops) > 8 or len(s.Vs) < 100:
        return None
    area = mesh_graph.vertex_weights(s.Vs, s.Es, s.Fs)
    for distance, fields, fan_only in _candidates(s.Vs, s.Es, area):
        try:
            if len(fields) >= 4:
                from .cage_tree import tree_fit

                fit = tree_fit(s, divisions, loops, area, distance, fields, fan_only=bridge or fan_only)
            elif bridge:
                return None
            else:
                fit = _trace_surface(s, divisions, loops, area, distance, fields)
        except _IncompleteBand:
            continue
        if fit is not None:
            return fit
    return None
