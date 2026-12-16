# SPDX-License-Identifier: GPL-3.0-or-later

"""Three quad sleeves meeting at a shared triangular prism."""

from dataclasses import dataclass

import numpy as np

from .falloff import smooth


def _arms(n, edges):
    """Walk the three terminal cycles inward to their shared saddle.

    Require complete rings, including the final shared arcs. In particular
    three nearby disconnected pipes must never become one fork.
    """
    degree = np.bincount(edges.ravel(), minlength=n)
    rim = np.flatnonzero(degree == 3)
    poles = np.flatnonzero(degree == 6)
    if len(poles) != 2 or len(rim) < 18 or len(rim) + 2 + (degree == 4).sum() != n:
        return None
    a, b = edges.T
    dst = np.r_[b, a][np.argsort(np.r_[a, b], kind="stable")]
    start = np.cumsum(degree) - degree
    near = dst[start[rim, None] + np.arange(3)]
    boundary = degree[near] == 3
    if not (boundary.sum(1) == 2).all():
        return None
    links = dict(zip(rim, near[boundary].reshape(-1, 2)))
    arms = []
    used = np.zeros(n, int)
    while links:
        if len(arms) == 3:
            return None
        first = next(iter(links))
        row = []
        k = first
        while True:
            row.append(k)
            i, j = links.pop(k)
            if i in links:
                k = i
            elif j in links:
                k = j
            else:
                break
        if len(row) < 6 or first not in (i, j):
            return None
        rows = [np.array(row)]
        visited = np.zeros(n, bool)
        while True:
            active = rows[-1]
            visited[active] = True
            neighbors = dst[start[active, None] + np.arange(3 if len(rows) == 1 else 4)]
            free = ~visited[neighbors]
            if not (free.sum(1) == 1).all():
                return None
            nxt = neighbors[free]
            if len(np.unique(nxt)) != len(nxt):
                return None
            rows.append(nxt)
            if not (degree[nxt] == 4).all():
                if len(rows) < 8 or not np.isin(poles, nxt).all():
                    return None
                break
        arm = np.array(rows[::-1])
        used[arm] += 1
        arms.append(arm)
    if len(arms) != 3 or not used.all():
        return None
    for arm in arms:
        if not (used[arm[1:]] == 1).all() or (used[arm[0]] < 2).any():
            return None
    return arms, poles


@dataclass
class Fork:
    landmarks: np.ndarray
    corners: np.ndarray
    material: np.ndarray
    joints: list[tuple[np.ndarray, np.ndarray, np.ndarray]]
    stride: int

    def controls(self, slots):
        u = slots * ((self.stride - 1) // 2)
        i = np.minimum(u.astype(int), len(self.corners) - 2)
        return (
            self.corners[i]
            + (u - i)[:, None, None] * (self.corners[i + 1] - self.corners[i])
        ).reshape(-1, 3)

    @property
    def count(self):
        return len(range(0, len(self.corners), self.stride))

    def seams(self, keys):
        for addresses, _, _ in self.joints:
            yield np.searchsorted(keys, addresses)

    def join(self, poses):
        blocks = poses.reshape(-1, 5, 5, 3)
        for addresses, _, _ in self.joints:
            blocks[addresses, -1] = blocks[np.roll(addresses, -1), 0]

    def roots(self, keys):
        return np.searchsorted(keys, self.stride * np.arange(self.count))

    def blend(self, raw, keys):
        """Replace the arm-specific motion at the seam with one shared field.

        Put each prism weight on the leading edge of its face. The trailing
        edge of the previous arm is the very same pair of handles.
        """
        for addresses, rows, weights in self.joints:
            self._share(raw, np.searchsorted(keys, addresses), rows, weights)

    @staticmethod
    def _share(raw, roots, rows, weights):
        # Only redistribute the share already assigned to a root. A new
        # cut near the joint must still move its own section at full strength.
        cols = 4 * roots[:, None] + np.arange(4)
        block = np.ix_(rows, cols.ravel())
        share = raw[block].sum(1, keepdims=True)
        raw[block] *= 1 - weights.sum(1, keepdims=True)
        raw[np.ix_(rows, cols[:, :2].ravel())] += share * weights


def fork(s, divisions, data=None):
    if data is None:
        data = _arms(len(s.Vs), s.Es)
    if data is None:
        return None
    arms, poles = data
    p = s.Vs
    origin = p[poles].mean(0)
    up = p[poles[1]] - origin
    return fit_fork(s, divisions, [p[a] for a in arms], origin, up, arms)


def fit_fork(s, divisions, clouds, origin, up, arms=None):
    p = s.Vs
    radius = np.linalg.norm(up)
    if radius <= s.size * 1.0e-6:
        return None
    up /= radius
    # From any one of the three tip cycles, look out of the junction
    # towards its first clear section. Use the bisectors between adjacent
    # arms to place the prism, independent of vertex order and world axes.
    def direction(cloud):
        centers = cloud.mean(1) - origin
        i = len(cloud) // 3
        if arms is None:
            # A short limb's first third may still be inside the junction.
            # Look out to the first section clear of the shared controls.
            while i < len(cloud) // 2 and np.linalg.norm(centers[i]) < radius:
                i += 1
        return centers[i]

    rays = np.array([direction(cloud) for cloud in clouds])
    rays -= np.outer(rays @ up, up)
    lengths = np.linalg.norm(rays, axis=1)
    if lengths.min() < 0.65 * radius:
        return None
    rays /= lengths[:, None]
    previous = np.roll(rays, 1, axis=0)
    if (previous * rays).sum(1).max() > 0.71:
        return None
    # An obtuse junction may have two exactly opposing directions. Use
    # the outward normal to each chord instead of normalizing their sum.
    radial = np.cross(rays - previous, up)
    orientation = np.sign(radial[0] @ (rays[1] - rays[0]))
    radial *= -orientation / np.linalg.norm(radial, axis=1)[:, None]
    triangle = radial * (1.14 * radius)
    matrix = np.stack(
        [triangle[1] - triangle[0], triangle[2] - triangle[0], up * radius]
    )
    if np.linalg.cond(matrix) > 12:
        return None
    vertices = (
        origin + triangle[:, None] + np.array([-1, 1])[:, None] * up * radius * 1.07
    )
    stride = 2 * divisions + 1
    material = np.zeros((len(p), 3))
    fade = np.ones(len(p))
    corners = []
    projected = []
    for i, samples in enumerate(clouds):
        root = vertices[[i, (i + 1) % 3]].reshape(4, 3)
        centers = samples.mean(1)
        delta = samples - centers[:, None]
        lengths = np.linalg.norm(np.diff(centers, axis=0), axis=1)
        if lengths.min() < s.size * 1e-7 or lengths.sum() < 1.5 * radius:
            return None
        t = np.r_[0, lengths.cumsum()]
        t /= t[-1]
        # Fit the local section plane, ignoring the distorted half-ring
        # at the saddle. Keep the dual edges aligned with the two poles.
        values, vectors = np.linalg.eigh(delta.transpose(0, 2, 1) @ delta)
        if (values[:, 1] < 0.025 * values[:, 2]).any() or values[:, 1].min() <= 0:
            return None
        normal = vectors[:, :, 0]
        forward = (normal * np.gradient(centers, axis=0)).sum(1)
        normal[forward < 0] *= -1
        blend = smooth((t - 0.08) / 0.22)[:, None]
        normal = (1 - blend) * rays[i] + blend * normal
        size = np.linalg.norm(normal, axis=1)
        if size.min() < 0.2:
            return None
        normal /= size[:, None]
        side = np.cross(normal, up)
        if np.linalg.norm(side, axis=1).min() < 0.3:
            return None
        side /= np.linalg.norm(side, axis=1)[:, None]
        if side[0] @ (root[2] - root[0]) < 0:
            side *= -1
        high = up - (normal @ up)[:, None] * normal
        high /= np.linalg.norm(high, axis=1)[:, None]
        frame = np.stack((side, high), axis=1)
        uv = delta @ frame.transpose(0, 2, 1)
        mid = (uv.max(1) + uv.min(1)) * 0.5
        half = 0.54 * np.ptp(uv, axis=1)
        signs = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]])
        rails = centers[:, None] + (mid[:, None] + half[:, None] * signs) @ frame
        # The three cages have a common root. Interpolate through the
        # underspecified transition instead of tracing a collapsed half-ring.
        start = np.searchsorted(t, 0.29)
        stations = np.linspace(0, 1, stride)
        source = np.vstack((root[None], rails[start:]))
        block = np.column_stack(
            [
                np.interp(stations, np.r_[0, t[start:]], col)
                for col in source.reshape(len(source), -1).T
            ]
        )
        corners.append(block.reshape(stride, 4, 3))
        if arms is None:
            from .cage_surface import project

            projected.append(project(p, centers, normal, t, frame, mid, half))
            continue
        arm = arms[i]
        material[arm, 0] = i * stride + t[:, None] * (stride - 1)
        material[arm, 1:] = 0.5 + 0.5 * (uv - mid[:, None]) / half[:, None]
        fade[arm] = 1 - smooth(t[:, None] / 0.42)
    if arms is None:
        # In a remesh there is no explicit seam. Approach the same prism
        # coordinates on either side of the bisector between nearby limbs.
        distances = np.stack([r for _, r in projected])
        first, second, _ = np.sort(distances, axis=0)
        label = distances.argmin(0)
        material = np.stack([m for m, _ in projected])[label, np.arange(len(p))]
        u = material[:, 0] * smooth((second - first) / (0.7 * radius))
        material[:, 0] = label * stride + u * (stride - 1)
        fade = 1 - smooth(u / 0.42)
    if len(s.V0) != len(p):
        material, fade = material[s.near], fade[s.near]
    rows = np.flatnonzero(fade > 0)
    a, b, z = ((s.V0[rows] - origin - triangle[0]) @ np.linalg.inv(matrix)).T
    planar = np.column_stack((1 - a - b, a, b))
    # Smoothly saturate outside the prism to limit extrapolated pulls.
    planar = 0.5 * (planar + np.sqrt(planar**2 + 0.015))
    planar /= planar.sum(1, keepdims=True)
    height = 0.5 + 0.5 * np.clip(z / 1.07, -1, 1)
    pair = np.column_stack((1 - height, height))
    weights = (planar[:, :, None] * pair[:, None]).reshape(len(rows), 6) * fade[
        rows, None
    ]
    keys = (np.arange(3)[:, None] * stride + [0, divisions, stride - 1]).ravel()
    return Fork(keys, np.vstack(corners), material, [(keys[::3], rows, weights)], stride)
