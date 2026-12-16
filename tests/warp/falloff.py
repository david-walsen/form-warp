"""Compare alternative ways to extend warp influence."""
import sys
import time

import numpy as np

from form_warp.core.falloff import Bend, smooth, spread, turned
from .probe import (bind, edges_of, edited, evaluate, graph, infer, norm, normals, rng, tube, unit,
                   WINDOW)


def motion(g0, g1, sig):
    P0, N0, B0, T0, _ = g0.at(sig)
    P1, N1, B1, T1, _ = g1.at(sig)
    R = N1[:, :, None] * N0[:, None, :] + B1[:, :, None] * B0[:, None, :] + T1[:, :, None] * T0[:, None, :]
    return P0, P1, R


def warp(g0, g1, V, sig, w, rule):
    P0, P1, R = motion(g0, g1, sig)
    if rule == "lerp":
        return V + w[:, None] * (P1 + np.einsum("nij,nj->ni", R, V - P0) - V)
    return P0 + w[:, None] * (P1 - P0) + turned(R, w, V - P0)


def follow(g0, g1, X, sig, w, blur=1.0):
    return Bend(g0, X, sig, blur).apply(g1, w)


def bind_everything(V, E, selected, guide, sig_sel):
    """Stations for all vertices: the selection's own, carried outward along the surface."""
    dist, carried = spread(graph(V, E), np.flatnonzero(selected), sig_sel)
    sig = guide.project(V, carried, WINDOW)
    sig[selected] = sig_sel
    return sig, dist


def submesh(V, F, selected):
    keep = selected[F].all(1)
    index = np.full(len(V), -1)
    index[selected] = np.arange(selected.sum())
    return V[selected], index[F[keep]]


def quality(V0, V1, F, g0, g1, sig, w):
    e = edges_of(F)
    stretch = norm(V1[e[:, 0]] - V1[e[:, 1]], axis=1) / norm(V0[e[:, 0]] - V0[e[:, 1]], axis=1)
    _, _, R = motion(g0, g1, sig[F[:, 0]])
    expect = turned(R, w[F].mean(1), normals(V0, F))
    return stretch.min(), stretch.max(), int(((normals(V1, F) * expect).sum(1) < 0).sum())


def section_radius(V, u, bins=40):
    """Mean distance of each station slice's vertices from the slice's centre."""
    k = np.minimum((u * bins).astype(int), bins - 1)
    centre = np.stack([np.bincount(k, V[:, a], bins) for a in range(3)], 1) / np.bincount(k, minlength=bins)[:, None]
    return np.bincount(k, norm(V - centre[k], axis=1), bins) / np.bincount(k, minlength=bins)


def bowed(C, amount):
    """Controls pushed sideways in a bow; the first and last stay where they are."""
    side = unit(np.cross(unit(C[-1] - C[0]), [0, 0, 1.0]))
    return C + amount * np.sin(np.linspace(0, np.pi, len(C)))[:, None] * side


def probe_partial_tube():
    print("\nA. middle of a long tube selected, guide bowed sideways by 0.25 (0.6 radii); the rest follows over a reach of 1.5")
    V, F, t = tube("straight", nu=100, noise=0.02)
    E, u = edges_of(F), t["u"]
    selected = (u > 0.35) & (u < 0.65)
    Vs, Fs = submesh(V, F, selected)
    C, guide, sig_sel = infer(Vs, edges_of(Fs), Fs, 5, first=int(np.argmin(u[selected])))
    sig, dist = bind_everything(V, E, selected, guide, sig_sel)
    g1 = edited(guide, bowed(C, 0.25))
    full = evaluate(g1, bind(guide, V[selected], sig_sel))
    base = section_radius(V, u)
    out = {}
    print(f"{'rule':6}{'reach':>7}{'edge stretch min':>18}{'max':>7}{'flipped':>9}{'thinnest section':>18}{'far end moved':>15}{'selection matches plain warp':>30}")
    for rule, reach in (("lerp", 1e-9), ("lerp", 1.5), ("turn", 1.5)):
        w = smooth(1 - dist / reach)
        W = warp(guide, g1, V, sig, w, rule)
        lo, hi, flips = quality(V, W, F, guide, g1, sig, w)
        thin = (section_radius(W, u) / base).min()
        far = norm(W - V, axis=1)[(u < 0.05) | (u > 0.95)].max()
        print(f"{rule:6}{reach if reach > 1e-6 else 0:7.1f}{lo:18.2f}{hi:7.2f}{flips:9d}{thin:18.2f}{far:15.1e}{norm(W[selected] - full, axis=1).max():30.1e}")
        out[(rule, reach)] = W
    return V, F, selected, guide, g1, out


def grid(n=61, size=3.0, jitter=0.3):
    i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    xy = np.stack([i, j], -1).reshape(-1, 2).astype(float)
    inner = ((i > 0) & (i < n - 1) & (j != n // 2)).ravel()   # keep the selected row straight in index space
    xy[inner] += rng.uniform(-jitter, jitter, (inner.sum(), 2))
    V = np.concatenate([(xy / (n - 1) * 2 - 1) * size, np.zeros((n * n, 1))], 1)
    V[:, 1] += 0.25 * np.sin(V[:, 0] * 1.3) * (np.arange(n * n) % n == n // 2)   # a gently wavy path
    q = np.stack([i[:-1, :-1] * n + j[:-1, :-1], (i[:-1, :-1] + 1) * n + j[:-1, :-1],
                  (i[:-1, :-1] + 1) * n + j[:-1, :-1] + 1, i[:-1, :-1] * n + j[:-1, :-1] + 1], -1).reshape(-1, 4)
    flip = rng.random(len(q)) < 0.5
    F = np.concatenate([np.where(flip[:, None], q[:, [0, 1, 3]], q[:, [0, 1, 2]]),
                        np.where(flip[:, None], q[:, [1, 2, 3]], q[:, [0, 2, 3]])])
    return V, F


def probe_path_on_surface():
    print("\nB. an edge path across a triangulated sheet; guide lifted by 1 and rolled 70 degrees; sheet follows over a reach of 2")
    V, F = grid()
    n = 61
    E = edges_of(F)
    chain = np.arange(12, 49) * n + n // 2
    selected = np.zeros(len(V), bool)
    selected[chain] = True
    Vs = V[chain]
    Es = np.stack([np.arange(len(chain) - 1), np.arange(1, len(chain))], 1)
    C, guide, sig_sel = infer(Vs, Es, None, 5, first=0)
    sig, dist = bind_everything(V, E, selected, guide, sig_sel)
    lifted = C + np.array([0, 0, 1.0]) * np.sin(np.linspace(0, np.pi, 5))[:, None]
    g1 = edited(guide, lifted, twist=np.full(5, np.radians(70)))
    w = smooth(1 - dist / 2.0)
    out = {}
    P0 = guide.at(sig)[0]
    print(f"{'rule':6}{'edge stretch min':>18}{'max':>7}{'flipped':>9}{'distance to guide kept (min, at half weight)':>46}{'moved beyond reach':>20}")
    for rule in ("lerp", "turn"):
        W = warp(guide, g1, V, sig, w, rule)
        lo, hi, flips = quality(V, W, F, guide, g1, sig, w)
        P1 = P0 + w[:, None] * (g1.at(sig)[0] - P0)
        half = (w > 0.3) & (w < 0.7) & (sig > 0.05) & (sig < 0.95)
        kept = (norm(W - P1, axis=1)[half] / norm(V - P0, axis=1)[half]).min()
        print(f"{rule:6}{lo:18.2f}{hi:7.2f}{flips:9d}{kept:46.2f}{norm(W - V, axis=1)[dist > 2.0].max():20.1e}")
        out[rule] = W
    return V, F, selected, guide, g1, out


def probe_inward():
    print("\nC. whole tube selected, bowed sideways by 1.2 (3 radii), inward fade over 1.2 at each end (the ends must not move)")
    V, F, t = tube("straight", nu=80, noise=0.02)
    E, u = edges_of(F), t["u"]
    C, guide, sig = infer(V, E, F, 7, first=int(np.argmin(u)))
    g1 = edited(guide, bowed(C, 1.2))
    w = smooth(np.minimum(sig, 1 - sig) * guide.L / 1.2)
    base = section_radius(V, u)
    out = {}
    print(f"{'rule':6}{'edge stretch min':>18}{'max':>7}{'flipped':>9}{'thinnest section':>18}{'end rings moved':>17}")
    for rule in ("lerp", "turn"):
        W = warp(guide, g1, V, sig, w, rule)
        lo, hi, flips = quality(V, W, F, guide, g1, sig, w)
        ends = norm(W - V, axis=1)[(u == 0) | (u == 1)].max()
        print(f"{rule:6}{lo:18.2f}{hi:7.2f}{flips:9d}{(section_radius(W, u) / base).min():18.2f}{ends:17.1e}")
        out[rule] = W
    return V, F, np.ones(len(V), bool), guide, g1, out


def probe_speed():
    V, F, t = tube("straight", nu=320, nv=320)
    E, u = edges_of(F), t["u"]
    selected = (u > 0.35) & (u < 0.65)
    Vs, Fs = submesh(V, F, selected)
    C, guide, sig_sel = infer(Vs, edges_of(Fs), Fs, 5, first=int(np.argmin(u[selected])))
    t0 = time.perf_counter()
    sig, dist = bind_everything(V, E, selected, guide, sig_sel)
    t1 = time.perf_counter()
    w = smooth(1 - dist / 1.5)
    best = np.inf
    for _ in range(5):
        s = time.perf_counter()
        live = w > 0
        warp(guide, edited(guide, bowed(C, 0.25)), V[live], sig[live], w[live], "turn")
        best = min(best, time.perf_counter() - s)
    print(f"\nD. speed at {len(V)} vertices ({int(selected.sum())} selected, {int((w > 0).sum())} inside the reach): "
          f"binding the surroundings {1e3 * (t1 - t0):.0f} ms once, drag {1e3 * best:.1f} ms")


def pictures(folder, a, b, c):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    panels = [("A. middle selected (orange), bowed: no reach", a, a[5][("lerp", 1e-9)]),
              ("A. reach 1.5, straight-line blend", a, a[5][("lerp", 1.5)]),
              ("A. reach 1.5, move-and-turn blend", a, a[5][("turn", 1.5)]),
              ("B. path on a sheet, lifted and rolled: straight-line blend", b, b[5]["lerp"]),
              ("B. move-and-turn blend", b, b[5]["turn"]),
              ("C. whole tube bowed, ends held (move-and-turn)", c, c[5]["turn"])]
    fig = plt.figure(figsize=(16, 9.5))
    for k, (title, (V, F, selected, g0, g1, _), W) in enumerate(panels):
        ax = fig.add_subplot(2, 3, k + 1, projection="3d")
        surf = ax.plot_trisurf(W[:, 0], W[:, 1], W[:, 2], triangles=F, edgecolor="#33415530", linewidth=0.2, alpha=0.95)
        face_selected = selected[F].all(1) if selected.sum() > 100 else selected[F].any(1)
        surf.set_facecolors(np.where(face_selected[:, None], [0.93, 0.62, 0.30, 0.95], [0.62, 0.72, 0.84, 0.95]))
        ax.plot(*g1.P.T, color="#d1495b", linewidth=2)
        lo, hi = W.min(0), W.max(0)
        mid, half = (lo + hi) / 2, (hi - lo).max() / 2
        ax.set_xlim(mid[0] - half, mid[0] + half); ax.set_ylim(mid[1] - half, mid[1] + half); ax.set_zlim(mid[2] - half, mid[2] + half)
        ax.set_axis_off(); ax.set_title(title, fontsize=10)
        ax.view_init(elev=55 if k < 3 or k == 5 else 28, azim=-80 if k < 3 or k == 5 else -60)
    fig.tight_layout()
    fig.savefig(f"{folder}/form_warp_falloff.png", dpi=110)
    print(f"\npicture: {folder}/form_warp_falloff.png")


if __name__ == "__main__":
    a = probe_partial_tube()
    b = probe_path_on_surface()
    c = probe_inward()
    probe_speed()
    if "--png" in sys.argv:
        pictures(sys.argv[sys.argv.index("--png") + 1], a, b, c)
