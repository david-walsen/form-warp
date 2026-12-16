# SPDX-License-Identifier: GPL-3.0-or-later

"""A broad shared base for a row of narrow, closely spaced limbs."""

import numpy as np
from .cage_surface import unit
from .cage_fork import Fork
from .falloff import smooth


def _frame(ends):
    # The broadest end must lead to a row of smaller ends on one side.
    # A regular branching tree or a pair of legs lacks this arrangement.
    if len(ends) < 5:
        return None
    widths = np.array([e.radius for e in ends])
    wrist = widths.argmax()
    fingers = np.delete(np.arange(len(ends)), wrist)
    radius = np.median(widths[fingers])
    if widths[wrist] < 1.65 * radius or widths[fingers].max() > 0.78 * widths[wrist]:
        return None
    forward = -ends[wrist].normal
    q = np.array([ends[i].center - ends[wrist].center for i in fingers])
    z = q @ forward
    if z.min() < 0.53 * z.max() or z.max() < 6 * widths[wrist]:
        return None
    flat = q - np.outer(z, forward)
    _, values, axes = np.linalg.svd(flat - flat.mean(0), full_matrices=False)
    if values[1] > 0.48 * values[0] or values[0] < 4 * radius:
        return None
    side = axes[0]
    order = np.argsort(q @ side)
    if z[order[0]] > z[order[-1]]:
        side, order = -side, order[::-1]
    gaps = np.diff(q[order] @ side)
    if gaps.min() < 0.95 * radius or np.median(gaps) > 8 * radius:
        return None
    return np.r_[wrist, fingers[order]], side, forward


def _profiles(p, area, ends, d, pair):
    # Compare arrival from the wrist and the tip. Subtract the detour
    # through the nearest other finger to locate the web between them.
    span = pair[0, 1:]
    gap = pair[1:, 1:] - span
    np.fill_diagonal(gap, np.inf)
    length = 0.5 * (span + gap.min(1))
    if length.min() <= 0:
        return None
    along = 0.5 * (d[0] - d[1:] + (2 * length - span)[:, None])
    owner = along.argmax(0)
    paths = []
    for i, (t, end) in enumerate(zip(along, ends[1:])):
        use = (owner == i) & (t > 0)
        if use.sum() < 16:
            return None
        u = t[use] / length[i]
        sample = np.linspace(0.16, 0.84, 9)
        w = area[use] * np.exp(-0.5 * ((u - sample[:, None]) / 0.06) ** 2)
        if w.sum(1).min() <= 0:
            return None
        cloud = (w @ p[use]) / w.sum(1)[:, None]
        axis = unit(cloud[3] - cloud[0])
        start = cloud[0] - axis * (0.16 * length[i] + 1.55 * end.radius)
        paths.append(np.vstack((start, cloud, end.center)))
    return np.array(paths), along, length


def _row(paths, ends, side, forward, up):
    base = paths[:, 0]
    radius = np.array([e.radius for e in ends[1:]])
    # A low outer limb (such as the thumb) leaves from the side of
    # the palm. The other limbs share the arch of the knuckles.
    low = (base[1] - base[0]) @ forward > 2.3 * radius[0]
    edges = 0.5 * (base[1:] + base[:-1])
    if low:
        edges[0] = base[1] - 1.38 * radius[1] * side
        first = edges[0] - 1.58 * ends[0].radius * forward - 0.1 * radius[0] * side
    else:
        first = base[0] - 1.35 * radius[0] * side - 0.83 * radius[0] * forward
    inset = 0.51 if low else 1.13
    last = base[-1] + radius[-1] * (1.45 * side - inset * forward)
    row = np.vstack((first, edges, last))
    depth = np.r_[radius[0], np.maximum(radius[:-1], radius[1:]), radius[-1]] * 1.53
    depth[[0, -1]] = np.maximum(depth[[0, -1]], 0.62 * ends[0].radius)
    if low:
        # Close the little-finger side independently so the wrist can
        # start square to the palm instead of slanting up to the knuckle.
        row = np.vstack((row, last + ((first - last) @ forward) * forward))
        depth = np.r_[depth, depth[0]]
    return row[:, None] + depth[:, None, None] * np.array([-1, 1])[:, None] * up


def _strip(path, axis, side, up, root, width, divisions):
    # Follow a curled limb with a transported rectangular section. The
    # last plane is at the actual tip, with enough width to pick it.
    step = np.linalg.norm(np.diff(path, axis=0), axis=1)
    t = np.r_[0, step.cumsum()]
    if t[-1] <= 0 or step.min() < 1e-6 * t[-1]:
        return None
    t /= t[-1]
    tangents = unit(np.gradient(path, axis=0))
    tangents[-1] = axis
    x = unit(side - (tangents @ side)[:, None] * tangents)
    y = unit(np.cross(tangents, x))
    if (y[0] @ up) < 0:
        y = -y
    if (np.linalg.norm(x, axis=1) < 0.9).any():
        return None
    axes = np.stack((x, y), axis=1)
    signs = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]])
    corners = path[:, None] + (width[:, None] * signs) @ axes
    blend = smooth(t / 0.38)[:, None, None]
    corners = blend * corners + (1 - blend) * (root + path[:, None] - path[0])
    u = np.linspace(0, 1, 2 * divisions + 1)
    block = np.stack(
        [np.interp(u, t, col) for col in corners.reshape(len(t), -1).T], axis=1
    )
    return block.reshape(-1, 4, 3)


def _palm_weights(points, row, up, radius):
    centers = row.mean(1)
    delta = points[:, None] - centers
    z = delta @ up
    square = np.maximum((delta * delta).sum(2) - z * z, 0)
    # The heel is a much wider span than the knuckles. A normalized
    # Gaussian there abruptly switches sides along the palm midline.
    # A rational falloff keeps the transition broad across empty space.
    weight = (1 + square / (1.9 * radius) ** 2) ** -2
    weight /= weight.sum(1, keepdims=True)
    depth = (row[:, 1] - row[:, 0]) @ up
    v = np.clip(0.5 + z / depth, 0, 1)
    return (weight[:, :, None] * np.stack((1 - v, v), axis=2)).reshape(len(points), -1)


def fan_fit(s, divisions, ends, d, pair, area):
    frame = _frame(ends)
    if frame is None:
        return None
    order, side, forward = frame
    ends = [ends[k] for k in order]
    up = np.cross(forward, side)
    p = s.Vs
    profiles = _profiles(p, area, ends, d[order], pair[np.ix_(order, order)])
    if profiles is None:
        return None
    paths, along, length = profiles
    wrist = ends[0]
    radius = np.median([e.radius for e in ends[1:]])
    row = _row(paths, ends, side, forward, up)
    roots = np.stack([np.vstack((a, b)) for a, b in zip(row, np.roll(row, -1, axis=0))])
    stride = 2 * divisions + 1
    keys, blocks = [], []
    for i, (path, end) in enumerate(zip(paths, ends[1:])):
        width = np.linspace(1.34, 1.1, len(path))[:, None] * end.radius * np.ones(2)
        block = _strip(path, end.normal, side, up, roots[i], width, divisions)
        if block is None:
            return None
        blocks.append(block)
        keys.append(i * stride)
        chord = path[-1] - path[0]
        bend = np.linalg.norm(np.cross(path - path[0], unit(chord)), axis=1).max()
        if bend > 1.05 * end.radius:
            keys.append(i * stride + divisions)
        keys.append(i * stride + stride - 1)
    # A broad heel ring lies between the palm and the narrow wrist.
    heel = roots[-1].mean(0)
    arm = wrist.center - heel
    if -arm @ forward < 2 * wrist.radius:
        return None
    basis = np.stack((-side, up))
    signs = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]])
    u = np.linspace(0, 1, stride)[:, None, None]
    last = wrist.center + wrist.radius * (signs * [1.28, 0.96]) @ basis
    mid = heel + 0.5 * arm + wrist.radius * (signs * [1.25, 0.91]) @ basis
    blocks.append(
        (1 - u) * roots[-1]
        + u * last
        + 4 * u * (1 - u) * (mid - 0.5 * (roots[-1] + last))
    )
    keys.extend((len(paths) * stride + np.array([0, divisions, stride - 1])).tolist())
    addresses = np.arange(len(row)) * stride
    if len(row) > len(ends):
        # A single side panel connects two seams without growing a limb.
        keys.append(len(ends) * stride)
        blocks.append(roots[-2][None])
        addresses[[-2, -1]] = addresses[[-1, -2]]
    corners = np.vstack(blocks)
    label = along.argmax(0)
    two = np.partition(along, -2, axis=0)[-2:]
    top = two[-1]
    t = np.clip(top / length[label], 0, 1) * smooth((top - two[0]) / (2 * radius))
    body = np.clip((p - heel) @ arm / (arm @ arm), 0, 1)
    base = body > t
    label[base] = len(paths)
    t[base] = body[base]
    # Locate each point across the actual section, including curved runs.
    station = label * stride + t * (stride - 1)
    lo = station.astype(int)
    section = corners[lo] + (station - lo)[:, None, None] * (
        corners[np.minimum(lo + 1, len(corners) - 1)] - corners[lo]
    )
    frame = np.array([[-1, -1, 1, 1], [-1, 1, -1, 1]]) @ section / 4
    cross = np.einsum("ijk,ik->ij", frame, p - section.mean(1))
    cross /= np.maximum((frame * frame).sum(2), 1e-15)
    material = np.column_stack((station, np.clip(0.5 + 0.5 * cross, 0, 1)))
    if len(p) != len(s.V0):
        material = material[s.near]
        t = t[s.near]
    fade = 1 - smooth(t / 0.47)
    rows = np.flatnonzero(fade > 0)
    weights = _palm_weights(s.V0[rows], row, up, radius) * fade[rows, None]
    joints = [(addresses, rows, weights)]
    return Fork(np.array(keys), corners, material, joints, stride)
