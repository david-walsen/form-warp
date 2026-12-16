# SPDX-License-Identifier: GPL-3.0-or-later

"""Infer a curve, transport its frame and fit the cross-section."""

import numpy as np

from .graph_solve import Laplacian
from .mesh_graph import distances, face_edges, graph
from .splines import cr_basis

norm = np.linalg.norm


def unit(v):
    return v / norm(v, axis=-1, keepdims=True)


# ------------------------------------------------------------------ the guide
def turn(a, b, v):
    """Rotate v by the smallest rotation that takes unit a to unit b."""
    axis = np.cross(a, b)
    s, c = norm(axis), a @ b
    if s < 1e-14:
        return v.copy()
    axis /= s
    return v * c + np.cross(axis, v) * s + axis * (axis @ v) * (1 - c)


def transport(points, tangents, initial):
    """Double-reflection transport with an ordered prefix product of rotations."""
    def reflection(v, minimum=0.):
        squared = np.einsum("ij,ij->i", v, v)
        factor = np.divide(2., squared, out=np.zeros_like(squared), where=(squared > 0) & (squared >= minimum))
        return np.eye(3) - (factor[:, None] * v)[:, :, None] * v[:, None, :]

    first = reflection(np.diff(points, axis=0))
    reflected = np.einsum("nij,nj->ni", first, tangents[:-1])
    rotations = reflection(tangents[1:] - reflected, 1e-30) @ first
    # Each pass doubles the span covered by every product. Matrix
    # multiplication is associative but order matters along the path.
    stride = 1
    while stride < len(rotations):
        rotations[stride:] = rotations[stride:] @ rotations[:-stride]
        stride *= 2
    return np.vstack((initial, rotations @ initial))


class Guide:
    """A densely sampled curve with a rotation-minimizing frame, twist and cross-section scale."""
    M = 600

    def __init__(self, P, twist=None, scale=None, seed=None):
        self.P = P = np.asarray(P, float)
        m = len(P)
        s = np.concatenate([[0], np.cumsum(norm(np.diff(P, axis=0), axis=1))])
        self.L, self.sig = s[-1], s / s[-1]
        T = unit(np.gradient(P, s, axis=0))
        if seed is None:
            n0 = np.cross(T[0], np.eye(3)[np.argmin(np.abs(T[0]))])
        else:
            n0 = turn(seed[0], T[0], seed[1])
        N = transport(P, T, unit(n0 - (n0 @ T[0]) * T[0]))
        self.T, self.N = T, N
        self.twist = np.zeros(m) if twist is None else twist
        self.scale = np.ones(m) if scale is None else scale
        self.curv = np.gradient(T, s, axis=0)       # curvature vector

    @classmethod
    def through(cls, controls, twist=None, scale=None, seed=None):
        u = np.linspace(0, 1, cls.M)
        B = cr_basis(u, len(controls))
        return cls(B @ controls, None if twist is None else B @ twist,
                   None if scale is None else np.exp(B @ np.log(scale)), seed)   # in log, so never below 0

    def _lerp(self, sig, a):
        return np.stack([np.interp(sig, self.sig, a[:, k]) for k in range(a.shape[1])], 1)

    def at(self, sig, twisted=True):
        """Origin, frame (N, B, T) and cross-section scale at arc-length fractions sig."""
        sig = np.clip(sig, 0, 1)
        P, T, N = self._lerp(sig, self.P), unit(self._lerp(sig, self.T)), self._lerp(sig, self.N)
        N = unit(N - (N * T).sum(1, keepdims=True) * T)
        B = np.cross(T, N)
        th = np.interp(sig, self.sig, self.twist)[:, None] if twisted else 0
        N, B = np.cos(th) * N + np.sin(th) * B, np.cos(th) * B - np.sin(th) * N
        return P, N, B, T, np.interp(sig, self.sig, self.scale)

    def project(self, X, guess=None, window=None, extend=False):
        """Station of the nearest curve point; with a guess, only within +-window of it.

        With extend, points past an end get a station below 0 or above 1 along the end tangent.
        """
        out = np.empty(len(X))
        P = self.P - self.P[0]                      # a local origin preserves precision far from zero
        X = X - self.P[0]
        half_norm = .5 * (P**2).sum(1)
        # Nearby guesses share most of their search interval. Visit them
        # in small batches and retain the exact per-point window inside it.
        order = np.argsort(guess) if guess is not None else np.arange(len(X))
        for lo in range(0, len(X), 512):
            rows = order[lo:lo + 512]
            x = X[rows]
            left, right = 0, len(P)
            t = guess[rows] if guess is not None else None
            if t is not None:
                # Include a neighbor on either side for roundoff at a window endpoint.
                left = max(0, self.sig.searchsorted(t[0] - window) - 1)
                right = min(len(P), self.sig.searchsorted(t[-1] + window, side="right") + 1)
            # Nearest sample maximizes x.P - |P|²/2 since |x|² is constant.
            score = x @ P[left:right].T
            score -= half_norm[left:right]
            if t is not None:
                score[np.abs(self.sig[None, left:right] - t[:, None]) > window] = -np.inf
            j = score.argmax(1) + left
            bd = np.full(len(x), np.inf)
            bs = np.zeros(len(x))
            for k in (j - 1, j):
                k = np.clip(k, 0, len(P) - 2)
                a, ab = P[k], P[k + 1] - P[k]
                f = np.clip(((x - a) * ab).sum(1) / (ab * ab).sum(1), 0, 1)
                dd = ((x - a - f[:, None] * ab)**2).sum(1)
                s = self.sig[k] + f * (self.sig[k + 1] - self.sig[k])
                bs, bd = np.where(dd < bd, s, bs), np.minimum(dd, bd)
            if extend:
                bs = np.where(bs <= 0, np.minimum(0, (x - P[0]) @ self.T[0] / self.L), bs)
                bs = np.where(bs >= 1, np.maximum(1, 1 + (x - P[-1]) @ self.T[-1] / self.L), bs)
            out[rows] = bs
        return out


# ------------------------------------------------------------------ inference
WINDOW = 0.12


def long_axis(V, E, first=None, rounds=4):
    """A field over the vertices that runs 0 to 1 along the shape's longest direction.

    It is the slowest non-constant vibration of the shape (the Fiedler vector of its edge graph,
    edges stiffer the shorter they are), which needs no ends picked in advance: its extremes are
    the two ends, whether those are rims, caps, corners or single vertices. It only chooses the
    ends; stations between them come from connectivity alone.
    """
    i, j, n = E[:, 0], E[:, 1], len(V)
    d2 = ((V[i] - V[j])**2).sum(1)
    w = 1 / np.maximum(d2, (1e-3 * np.sqrt(d2).mean())**2)
    system = Laplacian(E, n, w)
    g = graph(V, E)
    da = distances(g, int(np.argmax(distances(g, 0))))
    x = da - distances(g, int(np.argmax(da)))
    x -= x.mean()
    x /= norm(x)
    for _ in range(rounds):                         # inverse iteration, each solve by conjugate gradients
        y, _ = system.solve(np.zeros(n), x.copy(), 1e-4, 1000)
        y -= y.mean()
        y /= norm(y)
        settled = 1 - abs(x @ y) < 1e-9
        x = y
        if settled:
            break
    t = (x - x.min()) / (x.max() - x.min())
    h = np.arccos(1 - 2 * t) / np.pi                # a vibration is a cosine along the length
    return 1 - h if first is not None and h[first] > 0.5 else h


def between(E, n, zero, one, start):
    """The smoothest field that is 0 on one end set and 1 on the other (conjugate gradients)."""
    fixed = np.zeros(n, bool)
    fixed[zero] = fixed[one] = True
    system = Laplacian(E, n, fixed=fixed)
    x = start.copy()
    x[zero], x[one] = 0, 1
    x, _ = system.solve(x, -system.apply(x), 1e-9 * norm(system.degree), 2000)
    return x


def _rims(faces, n):
    """Collect boundary components once for both ends, including irregular cuts."""
    if faces is None:
        return [], False
    edges, boundary = face_edges(faces, n)
    simple = len(edges) == n + len(faces)   # Euler characteristic of an open sleeve
    neighbors = {}
    for a, b in boundary.tolist():
        neighbors.setdefault(a, []).append(b)
        neighbors.setdefault(b, []).append(a)
    result = []
    while neighbors:
        stack = [next(iter(neighbors))]
        rim = []
        while stack:
            i = stack.pop()
            other = neighbors.pop(i, None)
            if other is not None:
                simple &= len(other) == 2
                rim.append(i)
                stack.extend(other)
        result.append(np.array(sorted(rim)))
    return result, simple


def _direct_stations(V, E, rims, first):
    """Try the two observed ends before searching for implicit ones."""
    if len(rims) != 2:
        return None
    a, b = rims
    ends = V[a].mean(0), V[b].mean(0)
    width = max(norm(V[ids] - c, axis=1).max() for ids, c in zip((a, b), ends))
    if norm(ends[1] - ends[0]) <= 2 * width:
        return None
    h = between(E, len(V), a, b, np.full(len(V), .5))
    # A tiny side hole or a bottleneck can concentrate the entire change
    # near one opening. Require support along the length and both openings
    # to coincide with the extremes of the resulting guide.
    if np.diff(np.sort(h)).max() > 1 / 15:
        return None
    rough = fit(h, V, 5)
    for ids, tip, next_tip in ((a, 0, 1), (b, -1, -2)):
        tangent = rough[tip] - rough[next_tip]
        # Check the corresponding half only. On a hairpin the far arm
        # can project past this end along its tangent.
        local = h < .5 if tip == 0 else h > .5
        if np.argmax(np.where(local, (V - rough[tip]) @ tangent, -np.inf)) not in ids:
            return None
    if first is not None and h[first] > .5:
        return 1 - h
    return h


def _stations(V, E, F, first):
    rims, simple = _rims(F, len(V))
    if simple:
        h = _direct_stations(V, E, rims, first)
        if h is not None:
            return h, None

    axis = long_axis(V, E, first)
    rough = Guide.through(fit(axis, V, int(np.clip(len(np.unique(axis.round(6))), 3, 5))))
    s = rough.project(V, np.interp(axis, np.linspace(0, 1, Guide.M), rough.sig), WINDOW, extend=True) * rough.L
    a, b = int(np.argmin(s)), int(np.argmax(s))
    half = norm(V[E[:, 0]] - V[E[:, 1]], axis=1).mean() / 2
    start = next((ids for ids in rims if a in ids), None)
    end = next((ids for ids in rims if b in ids), None)
    if start is end:
        start = end = None
    if start is None:
        start = np.flatnonzero(s <= s[a] + half)
    if end is None:
        end = np.flatnonzero(s >= s[b] - half)
    return between(E, len(V), start, end, axis), s


def fit(h, V, controls):
    """Fit in local coordinates, guarding unsupported spans against runaway extrapolation."""
    mean = V.mean(0)
    local = V - mean
    C = np.linalg.lstsq(cr_basis(h, controls), local, rcond=None)[0]
    if not (norm(C, axis=1) <= norm(np.ptp(V, axis=0))).all():
        # Fill gaps between occupied bins with straight segments. Every
        # fallback control is a convex combination of selected vertices.
        bins = np.rint(np.clip(h, 0, 1) * (controls - 1)).astype(int)
        counts = np.bincount(bins, minlength=controls)
        used = np.flatnonzero(counts)
        for j, x in enumerate(local.T):
            centers = np.bincount(bins, x, minlength=controls)[used] / counts[used]
            C[:, j] = np.interp(np.arange(controls), used, centers)
    return C + mean


def _candidate_fitter(h, V, most):
    """Reduce every candidate's least-squares problem with one shared QR.

    Between consecutive knots of *all* the candidates, each spline is
    cubic. Its values at four sites determine it everywhere in the interval.
    Compress the observations against those four interpolation weights once.
    """
    if most == 3 or len(h) < 4096:
        return lambda n: fit(h, V, n)

    knots = np.unique(np.concatenate([np.arange(n) / (n - 1) for n in range(3, most + 1)]))
    h = np.clip(h, 0, 1)
    sites = np.linspace(0, 1, 4)
    samples = knots[:-1, None] + np.diff(knots)[:, None] * sites
    mean = V.mean(0)
    order = np.argsort(h)
    cuts = np.searchsorted(h[order], knots[1:-1])
    blocks = np.zeros((len(samples), 7, 7))
    # Factor the four Lagrange weights and three target coordinates together.
    for i, rows in enumerate(np.split(order, cuts)):
        if len(rows):
            x = 3 * (h[rows] - knots[i]) / (knots[i + 1] - knots[i])
            a, b, c = x - 1, x - 2, x - 3
            weights = np.column_stack((-a*b*c / 6, x*b*c / 2, -x*a*c / 2, x*a*b / 6))
            r = np.linalg.qr(np.column_stack((weights, V[rows] - mean)), mode="r")
            blocks[i, :len(r)] = r
    rhs = blocks[:, :, 4:].reshape(-1, 3)
    extent = norm(np.ptp(V, axis=0))

    def candidate(n):
        basis = cr_basis(samples.ravel(), n).reshape(-1, 4, n)
        design = (blocks[:, :, :4] @ basis).reshape(-1, n)
        c, _, rank, _ = np.linalg.lstsq(design, rhs, rcond=np.finfo(float).eps * len(h))
        if rank == n and (norm(c, axis=1) <= extent).all():
            return c + mean
        return fit(h, V, n)

    return candidate


def infer(V, E, F=None, controls=None, first=None):
    """Guide and per-vertex station from connectivity and shape. No rules about faces or rows.

    The two ends are the shape's last slices along its long axis (an open rim, if the end is
    one), and stations run smoothly between them. The curve is the mean position as a function of station, with controls at even
    steps of it. With no control count given, it is the fewest that follow a many-control fit to
    within 3% of its length; for a shape with faces, also within a tenth of its vertices' mean
    distance from that fit, so the guide keeps to the centre line of a thin section.
    """
    h, s = _stations(V, E, F, first)
    stations = np.unique(h.round(6))
    most = max(3, len(stations))       # no more controls than distinct stations
    if controls is None:
        most = int(np.clip(len(V) // (2 if F is None else 6), 3, min(most, 16)))   # and enough vertices behind each
        # Near a narrow connection the harmonic field can spend whole
        # spans crossing one edge. Use the preliminary guide's distances
        # when they cover those spans more evenly.
        if F is not None and s is not None and len(stations) > 1 and np.ptp(s) > 0:
            gap = np.diff(stations).max()
            if gap > 1 / (most - 1):
                projected = (s - s.min()) / np.ptp(s)
                if np.diff(np.sort(projected)).max() < gap:
                    h = projected
        u = np.linspace(0, 1, 200)
        candidate = _candidate_fitter(h, V, most)
        reference = candidate(most)
        best = cr_basis(u, most) @ reference
        tolerance = 0.03 * norm(np.diff(best, axis=0), axis=1).sum()
        if F is not None:
            tolerance = min(tolerance, 0.1 * norm(V - cr_basis(h, most) @ reference, axis=1).mean())
        C = reference
        for n in range(3, most):
            trial = candidate(n)
            if norm(cr_basis(u, n) @ trial - best, axis=1).max() < tolerance:
                C = trial
                break
    else:
        C = fit(h, V, min(controls, most))
    guide = Guide.through(C)                        # controls sit at even steps of the field
    guess = np.interp(h, np.linspace(0, 1, Guide.M), guide.sig)
    return C, guide, guide.project(V, guess, WINDOW)


# ------------------------------------------------------------------ bind, section, evaluate
def bind(guide, V, sig):
    P, N, B, T, _ = guide.at(sig)
    o = V - P
    return dict(sig=sig, a=(o * N).sum(1), b=(o * B).sum(1), c=(o * T).sum(1))


def _angular_basis(bound, harmonics):
    phi = np.arctan2(bound["b"], bound["a"])
    angular = [np.ones_like(phi)]
    for h in range(1, harmonics + 1):
        angular += [np.cos(h * phi), np.sin(h * phi)]
    return np.column_stack(angular)


def fit_radius(bound, w, stations=6, harmonics=2):
    """Fit radius over station and angle, retaining the surface for Reach."""
    sig = bound["sig"]
    rho = np.hypot(bound["a"], bound["b"])
    around = _angular_basis(bound, harmonics)
    along = cr_basis(sig, stations)
    sw = np.sqrt(w)
    n, width = around.shape
    columns = stations * width

    # A cubic span touches at most four stations. On dense meshes, QR
    # compresses each span's equations (including the RHS) before the
    # global fit. Orthogonality preserves the original least-squares norm.
    if n > 4 * columns:
        order = np.argsort(sig)
        cuts = np.searchsorted(sig[order], np.linspace(0, 1, stations)[1:-1])
        blocks = []
        for i, rows in enumerate(np.split(order, cuts)):
            if not len(rows):
                continue
            a, b = max(i - 1, 0), min(i + 3, stations)
            local = (along[rows, a:b, None] * around[rows, None, :]).reshape(len(rows), -1)
            system = np.column_stack((local, rho[rows])) * sw[rows, None]
            r = np.linalg.qr(system, mode="r")
            block = np.zeros((len(r), columns + 1))
            block[:, a*width:b*width] = r[:, :-1]
            block[:, -1] = r[:, -1]
            blocks.append(block)
        packed = np.vstack(blocks)
        design, target = packed[:, :-1], packed[:, -1]
    else:
        design = (along[:, :, None] * around[:, None, :]).reshape(n, columns)
        design *= sw[:, None]
        target = sw * rho
    # Rank tolerance must use the original sample count even after QR.
    fit = np.linalg.lstsq(design, target, rcond=np.finfo(float).eps * max(n, columns))[0]
    profile = fit.reshape(stations, width)
    return np.maximum(((along @ profile) * around).sum(1), 0), profile


def extended_radius(bound, profile, length):
    """Continue end taper, saturating the extrapolation within one fitted span."""
    n, width = profile.shape
    sig = bound["sig"]
    radius = cr_basis(sig, n) @ profile
    for end in (0, 1):
        rows = sig == end
        slope = (profile[-1] - profile[-2]) if end else (profile[1] - profile[0])
        step = bound["c"][rows] * ((n - 1) / length)
        radius[rows] += np.tanh(step)[:, None] * slope
    return np.maximum((radius * _angular_basis(bound, width // 2)).sum(1), 0)


def evaluate(guide, bound, conform=0.0, ideal=None):
    P, N, B, T, sc = guide.at(bound["sig"])
    a, b = bound["a"], bound["b"]
    if conform:
        rho = np.hypot(a, b)
        k = np.where(rho > 0, (rho + conform * (ideal - rho)) / np.where(rho > 0, rho, 1), 1)
        a, b = a * k, b * k
    return P + (sc * a)[:, None] * N + (sc * b)[:, None] * B + bound["c"][:, None] * T
