# SPDX-License-Identifier: GPL-3.0-or-later

"""Parameterize a patch and fit its broad and detailed surfaces."""
import numpy as np

from .graph_solve import Laplacian
from .curve_fit import norm, unit
from .mesh_graph import face_edges
from .splines import cr_basis


def topology(faces, n):
    """Get true graph edges (including for quads) and the disc's oriented rim."""
    edges, boundary = face_edges(faces, n)
    after = np.full(n, -1)
    after[boundary[:, 0]] = boundary[:, 1]
    rim = [int(boundary.min())]
    for _ in range(len(boundary) - 1):
        rim.append(after[rim[-1]])
    if len(set(rim)) != len(boundary) or after[rim[-1]] != rim[0]:
        raise ValueError("expected one rim")
    return edges, np.array(rim)


def rim_sample(q, s, t):
    return np.column_stack([np.interp(t % 1, s, np.r_[c, c[0]]) for c in q.T])


def rim_geometry(x):
    """Lightly smooth normal noise before measuring multi-edge chords.

    turn is over chords of 6.5% of the rim. sharp is a vertex's weakest turn over those, over chords to its
    unsmoothed neighbours, and over smoothed chords to the vertices 2 to 6.5% of the rim away: a true corner
    turns at every length, while a long chord alone runs both corners of a short end into one turn at its
    middle.
    """
    half = max(1, round(0.009 * len(x)))
    p = x - x.mean(0)
    q = sum((half + 1 - abs(k)) * np.roll(p, k, axis=0)
            for k in range(-half, half + 1)) / (half + 1)**2
    walk = np.r_[0, np.cumsum(norm(np.roll(q, -1, axis=0) - q, axis=1))]
    s = walk / walk[-1]
    chords = [(q, *(rim_sample(q, s, s[:-1] + d) for d in (-0.065, 0.065)))]
    chords += [(p, np.roll(p, 1, axis=0), np.roll(p, -1, axis=0))]
    chords += [(q, np.roll(q, k, axis=0), np.roll(q, -k, axis=0)) for k in range(2, round(0.065 * len(x)))]
    turns = [np.degrees(np.arccos(np.clip((unit(at - before) * unit(after - at)).sum(1), -1, 1)))
             for at, before, after in chords]
    return p, q, s, turns[0], np.min(turns, axis=0)


def chord_corners(p, q, s):
    """Find the four chords with least squared rim deviation by dynamic programming."""
    candidates = np.unique(np.searchsorted(s, np.linspace(0, 1, 96, endpoint=False)) % len(p))
    k = len(candidates)
    # Integrate chord error using the first and second moments of the raw boundary samples.
    # Smoothed candidate endpoints keep noise at a single vertex from setting a chord.
    x = np.concatenate((p, p))
    arclength = np.r_[s[:-1], s + 1]
    w = (np.roll(s[:-1], -1) - np.roll(s[:-1], 1)) % 1 / 2
    w = np.tile(w, 2)
    h = np.r_[0, np.cumsum(w)]
    m = np.vstack((np.zeros(3), np.cumsum(w[:, None] * x, axis=0)))
    g = np.concatenate((np.zeros((1, 3, 3)), np.cumsum(w[:, None, None] * x[:, :, None] * x[:, None, :], axis=0)))
    ix = np.r_[candidates, candidates + len(p)]
    i, j = ix[:, None], ix[None, :]
    q = np.tile(q, (2, 1))
    a = q[i]
    d = q[j] - a
    span = arclength[j] - arclength[i]
    direction = d / np.maximum(norm(d, axis=2, keepdims=True), 1e-14)
    length, moment = h[j] - h[i], m[j] - m[i]
    centered = g[j] - g[i] - a[..., :, None] * moment[..., None, :] - moment[..., :, None] * a[..., None, :]
    centered += length[..., None, None] * a[..., :, None] * a[..., None, :]
    cost = np.trace(centered, axis1=2, axis2=3) - np.einsum("ijk,ijkl,ijl->ij", direction, centered, direction)
    cost[(span < 0.10) | (span > 0.48)] = np.inf
    best, corners = np.inf, None
    for start in range(k):
        here = cost[start:start + k + 1, start:start + k + 1]
        score = here[0]
        parents = []
        for _ in range(3):
            steps = score[:, None] + here
            parents.append(steps.argmin(0))
            score = steps.min(0)
        if score[-1] < best:
            best = score[-1]
            end = k
            corners = [start]
            for parent in reversed(parents):
                end = parent[end]
                corners.append(start + end)
    if corners is None:
        raise ValueError("Could not divide the rim into four sides")
    return np.sort(ix[corners] % len(p))


def turn_corners(turn, sharp):
    """The four sharpest turns at least two rim edges apart, so a short end can hold two. Each then moves
    to the neighbour that turns most over 6.5% of the rim, among those at least half as sharp: noise at
    one vertex sways sharpness more."""
    corners, n = [], len(turn)
    allowed = np.ones(n, bool)
    for _ in range(4):
        k = np.where(allowed, sharp, -np.inf).argmax()
        allowed &= np.abs((np.arange(n) - k + n / 2) % n - n / 2) >= 2
        near = (k + np.arange(-1, 2)) % n
        near = near[sharp[near] >= sharp[k] / 2]
        corners.append(near[turn[near].argmax()])
    return np.sort(corners), turn[corners].min()


def find_corners(x, method="auto"):
    """Compare 3D turns, global chords, and turns seen in a best-fit rim plane."""
    p, q, s, turn, sharp = rim_geometry(x)
    if method == "chords":
        corners = chord_corners(p, q, s)
        return corners, turn[corners].min()
    direct = turn_corners(turn, sharp)
    if method == "turns":
        return direct

    plane = np.linalg.svd(q, full_matrices=False)[2][:2].T
    projected = turn_corners(*rim_geometry(p @ plane)[3:])
    samples = np.linspace(0, 1, 128, endpoint=False)
    chord = rim_sample(q, s, samples + .02) - rim_sample(q, s, samples - .02)
    retention = np.quantile(norm(chord @ plane, axis=1) / norm(chord, axis=1), .10)
    # Projection denoises nearly planar rims, but can turn a bent side into a false corner.
    if retention > .90 or (retention > .38 and projected[1] > direct[1] + 5):
        return projected
    return direct


def sides(rim, corners):
    """Four full side chains, with corners shared by their two adjacent sides."""
    corners = corners[0] + (corners - corners[0]) % len(rim)
    corners = np.r_[corners, corners[0] + len(rim)]
    return [rim[np.arange(a, b + 1) % len(rim)] for a, b in zip(corners, corners[1:])]


def _grid_coordinates(edges, n, chains):
    """Recover linear harmonic coordinates on a rectangular quad lattice.

    Each row has three known neighbors per interior vertex (two on the
    row, one behind). Subtract their indices from the neighbor sum to
    discover the next row, independent of numbering and 3D shape.
    """
    bottom, right, top, left = chains
    m, k = len(bottom), len(right)
    if (m * k != n or len(top) != m or len(left) != k
            or len(edges) != 2 * n - m - k or min(m, k) < 3):
        return None
    i, j = edges.T
    def neighbor_sum(x):
        return np.bincount(i, x[j], n) + np.bincount(j, x[i], n)

    total = neighbor_sum(np.arange(n)).astype(np.intp)
    rows = np.empty((k, m), dtype=np.intp)
    rows[0], rows[-1] = bottom, top[::-1]
    rows[:, 0], rows[:, -1] = left[::-1], right
    for r in range(k - 2):
        row = rows[r]
        step = total[row[1:-1]] - row[:-2] - row[2:]
        if r:
            step -= rows[r - 1, 1:-1]
        if step.min() < 0 or step.max() >= n:
            return None
        rows[r + 1, 1:-1] = step

    # Counts alone cannot certify connectivity. Check a bijection and
    # the exact integer Dirichlet equations before skipping the solver.
    if not np.bincount(rows.ravel(), minlength=n).all():
        return None
    interior = rows[1:-1, 1:-1].ravel()
    degree = np.bincount(edges.ravel(), minlength=n)
    uv = np.empty((n, 2))
    uv[rows, 0] = np.arange(m)
    uv[rows, 1] = np.arange(k)[:, None]
    for x in uv.T:
        if not np.array_equal(neighbor_sum(x)[interior], degree[interior] * x[interior]):
            return None
    uv /= (m - 1, k - 1)
    return uv


def stations(edges, n, chains, mode="mixed", lengths=None):
    """Harmonic coordinates with either four prescribed sides or two per axis."""
    if mode == "perimeter" and lengths is None:
        uv = _grid_coordinates(edges, n, chains)
        if uv is not None:
            return uv, [0, 0]
    weight = None if lengths is None else 1 / lengths
    system = None
    out, iterations = [], []
    for axis in (0, 1):
        x = np.full(n, 0.5)
        fixed = np.zeros(n, bool)
        low, high = chains[axis - 1], chains[axis + 1]
        x[low], x[high] = 0, 1
        fixed[low] = fixed[high] = True
        if mode == "perimeter":
            for k, start in ((axis, 0), (axis + 2, 1)):
                side = chains[k]
                x[side], fixed[side] = np.linspace(start, 1 - start, len(side)), True
        # Both perimeter solves have identical free vertices. Mixed
        # boundaries instead pin a different pair of sides on each axis.
        if system is None or mode != "perimeter":
            # A near-full Jacobi step speeds convergence on broad sheets.
            # Stay below 1 so alternating modes on quad grids still decay.
            system = Laplacian(edges, n, weight, fixed, relaxation=.9)
        r = -system.apply(x)
        r[fixed] = 0
        x, steps = system.solve(x, r, 1e-11 * max(1, norm(r)), 4000)
        if steps is None:
            raise ValueError("Sheet coordinates did not converge")
        iterations.append(steps)
        out.append(np.clip(x, 0, 1))
    return np.column_stack(out), iterations


def tensor(a, b):
    return (a[:, :, None] * b[:, None, :]).reshape(len(a), a.shape[1] * b.shape[1])


def slope(t, n):
    """Catmull–Rom derivative with the same extrapolated ends as cr_basis."""
    s = np.clip(t, 0, 1) * (n - 1)
    i = np.minimum(s.astype(int), n - 2)
    f = s - i
    w = np.stack((-1 + 4 * f - 3 * f**2, -10 * f + 9 * f**2,
                  1 + 8 * f - 9 * f**2, -2 * f + 3 * f**2), 1) * ((n - 1) / 2)
    padded = np.zeros((len(t), n + 2))
    padded[np.arange(len(t))[:, None], i[:, None] + np.arange(4)] = w
    out = padded[:, 1:-1]
    out[:, 0] += 2 * padded[:, 0]
    out[:, 1] -= padded[:, 0]
    out[:, -1] += 2 * padded[:, -1]
    out[:, -2] -= padded[:, -1]
    return out


def _fit(u, v, values, penalty=None):
    """Fit a small control net to many samples, in local coordinates."""
    mean = values.mean(0)
    local = values - mean
    width = u.shape[1] * v.shape[1]
    if penalty is not None or len(u) >= 8 * width:
        # Stream rows in blocks. This avoids the full vertex-by-control
        # matrix and strided column products in Blender's NumPy builds.
        gram = np.zeros((width, width))
        rhs = np.zeros((width, *values.shape[1:]))
        for start in range(0, len(u), 4096):
            rows = slice(start, start + 4096)
            basis = tensor(u[rows], v[rows])
            gram += np.einsum("ij,ik->jk", basis, basis)
            rhs += np.einsum("ij,i...->j...", basis, local[rows])
        if penalty is not None:
            return np.linalg.solve(gram + penalty, rhs) + mean
        # Normal equations square the condition number. Keep the original
        # least-squares solve for weakly supported or missing control rows.
        spectrum = np.linalg.eigvalsh(gram)
        if spectrum[0] > 1e-6 * spectrum[-1]:
            return np.linalg.solve(gram, rhs) + mean
    return np.linalg.lstsq(tensor(u, v), local, rcond=None)[0] + mean


def sample(u, v, values):
    """Apply the two spline directions separately to scalar or vector controls."""
    along = u @ values.reshape(u.shape[1], -1)
    return np.einsum("ij,ij...->i...", v, along.reshape(len(u), v.shape[1], *values.shape[1:]))


def sample_tangents(u, v, du, dv, controls):
    """Position and both tangents share the same first directional evaluation."""
    # Keep the direction being summed contiguous, including on dense grids.
    local = (controls - controls[0]).reshape(u.shape[1], v.shape[1], 3)
    local = local.transpose(0, 2, 1).reshape(u.shape[1], -1)
    along = np.einsum("ij,jk->ik", u, local).reshape(len(u), 3, v.shape[1])
    slope_u = np.einsum("ij,jk->ik", du, local).reshape(along.shape)
    return (np.einsum("ij,ikj->ik", v, along) + controls[0],
            np.einsum("ij,ikj->ik", v, slope_u),
            np.einsum("ij,ikj->ik", dv, along))


def _cubic(t, n):
    """Uniform cubic B-spline with free boundary slopes on [0, 1]."""
    x = t * (n - 3)
    i = np.clip(x.astype(int), 0, n - 4)
    f = x - i
    rows = np.arange(len(t))[:, None], i[:, None] + np.arange(4)
    w = np.zeros((len(t), n))
    d = np.zeros_like(w)
    w[rows] = np.stack(((1-f)**3, 4-6*f**2+3*f**3, 1+3*f+3*f**2-3*f**3, f**3), 1) / 6
    d[rows] = np.stack((-(1-f)**2, 3*f**2-4*f, 1+2*f-3*f**2, f**2), 1) * ((n-3)/2)
    return w, d


class SurfaceFit:
    """Fit the form between handles without exposing extra rows to the artist."""

    def __init__(self, uv, shape):
        self.u, self.du = _cubic(uv[:, 0], shape[0])
        self.v, self.dv = _cubic(uv[:, 1], shape[1])

    def fit(self, x):
        # Light curvature regularization stabilizes unsupported spans and
        # boundary extrapolation. Linear ramps and planes cost nothing.
        m, n = self.u.shape[1], self.v.shape[1]
        a, b = (np.diff(np.eye(k), n=2, axis=0) for k in (m, n))
        bend = np.kron(a.T @ a, np.eye(n)) + np.kron(np.eye(m), b.T @ b)
        return _fit(self.u, self.v, x, penalty=.00005 * len(x) / (m*n) * bend)

    def points(self, controls):
        return sample(self.u, self.v, controls - controls[0]) + controls[0]

    def samples(self, controls):
        return sample_tangents(self.u, self.v, self.du, self.dv, controls)


class Sheet:
    """Keep one set of weights per direction for the fitted surface."""

    def __init__(self, uv, n):
        """n controls along both u and v, or a pair (along u, along v); control (i, j) is row i * nv + j."""
        u, v = uv.T
        self.shape = np.broadcast_to(n, 2).tolist()
        self.u, self.v = cr_basis(u, self.shape[0]), cr_basis(v, self.shape[1])
        self.uv, self.n = uv, n
        self.du = self.dv = None

    def fit(self, x):
        return _fit(self.u, self.v, x)

    def points(self, controls):
        return sample(self.u, self.v, controls)

    def samples(self, controls):
        if self.du is None:
            self.du = slope(self.uv[:, 0], self.shape[0])
            self.dv = slope(self.uv[:, 1], self.shape[1])
        return sample_tangents(self.u, self.v, self.du, self.dv, controls)

    def frame(self, controls):
        p, du, dv = self.samples(controls)
        along = unit(du)
        normal = unit(np.cross(du, dv))
        return p, (along, np.cross(normal, along), normal)

    def bind(self, controls, x):
        p, axes = self.frame(controls)
        return np.column_stack([((x - p) * axis).sum(1) for axis in axes])

    def edit(self, controls, offsets, conform=0, height=0):
        p, (a, b, normal) = self.frame(controls)
        last = offsets[:, 2] + conform * (height - offsets[:, 2])
        return p + a * offsets[:, [0]] + b * offsets[:, [1]] + normal * last[:, None]


def spans(x, sides):
    """The patch's size along u and along v: the mean length of the two rim sides that run that way."""
    length = [norm(np.diff(x[side], axis=0), axis=1).sum() for side in sides]
    return np.array([length[0] + length[2], length[1] + length[3]]) / 2


def counts(uv, x, spans, tolerance=0.03, most=6):
    """Controls along u and along v. For each, the fewest from 3 whose fit stays within `tolerance` of the
    span along it of the fit with `most` controls both ways, the other count held at `most`.

    The distance is along the reference's normal: sliding within the surface does not change its shape.
    Measured at the vertices only: between them a fit with more controls than rows of vertices may wander.
    """
    reference = Sheet(uv, most)
    best, du, dv = reference.samples(reference.fit(x))
    normal = unit(np.cross(du, dv))

    def choose(axis, span):
        # Only the varying direction needs new spline weights.
        for k in range(3, most):
            weights = [reference.u, reference.v]
            weights[axis] = cr_basis(uv[:, axis], k)
            u, v = weights
            controls = _fit(u, v, x)
            error = dots(sample(u, v, controls) - best, normal)
            if np.abs(error).max() < tolerance * span:
                return k
        return most

    return [choose(axis, span) for axis, span in enumerate(spans)]


def project(controls, shape, x, uv, steps=4, surface: type[Sheet] | type[SurfaceFit] = Sheet):
    """Stations of points x on the sheet extended linearly past its edges, by Gauss-Newton from uv; clamped."""
    for _ in range(steps):
        inside = np.clip(uv, 0, 1)
        p, du, dv = surface(inside, shape).samples(controls)
        r = x - p - du * (uv - inside)[:, [0]] - dv * (uv - inside)[:, [1]]
        a, b, c, g, h = dots(du, du), dots(du, dv), dots(dv, dv), dots(du, r), dots(dv, r)
        det = a * c - b * b
        if not (det > 1e-12 * a * c).all():
            raise ValueError("Sheet directions collapse near the rim")
        uv = uv + np.column_stack((c * g - b * h, a * h - b * g)) / det[:, None]
    return np.clip(uv, 0, 1)


def dots(a, b):
    return np.sum(a * b, axis=1)
