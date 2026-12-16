"""Curve fixtures, benchmarks and comparison experiments."""
import sys
import time
import numpy as np

from form_warp.core.mesh_graph import distances as distances, graph as graph, vertex_weights
from form_warp.core.splines import cr_basis
from form_warp.core.curve_fit import (
    Guide, WINDOW as WINDOW, bind, evaluate, fit_radius,
    infer, norm, unit as unit,
)

rng = np.random.default_rng(7)


def edges_of(F):
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    return np.unique(np.sort(e, 1), axis=0)


def ideal_radius(bound, w, stations=6, harmonics=2):
    return fit_radius(bound, w, stations, harmonics)[0]


def edited(base, controls, twist=None, scale=None):
    return Guide.through(controls, twist, scale, seed=(base.T[0], base.N[0]))


# ------------------------------------------------------------------ test shapes
def centerline(kind, m=Guide.M):
    u = np.linspace(0, 1, m)
    z = np.zeros(m)
    if kind == "straight":
        return np.stack([6 * u, z, z], 1)
    if kind == "arc":
        t = u * np.pi / 2
        return 3 * np.stack([np.sin(t), 1 - np.cos(t), z], 1)
    if kind == "s":
        return np.stack([5 * u, 0.9 * np.sin(2 * np.pi * u), 0.7 * np.cos(1.5 * np.pi * u)], 1)
    if kind == "hairpin":                            # arms 0.3 apart, tube radius 0.4, bend radius 0.55
        rb, arm = 0.55, 2.5
        s = u * (2 * arm + np.pi * rb)
        t = np.clip((s - arm) / rb, 0, np.pi)
        x = np.where(s < arm, s, np.where(s > arm + np.pi * rb, 2 * arm + np.pi * rb - s, arm + rb * np.sin(t)))
        return np.stack([x, rb * (1 - np.cos(t)), z], 1)
    raise ValueError(kind)


def tube(kind, r=0.4, nu=60, nv=24, jitter=0.35, noise=0.0, taper=0.0, ellipse=0.0, bump=0.0):
    """An unevenly spaced, randomly triangulated tube. Returns V, F and the truth it was built from."""
    truth = Guide(centerline(kind))
    ju = rng.uniform(-jitter, jitter, (nu, nv))
    ju[[0, -1]] = 0
    u = np.clip((np.arange(nu)[:, None] + ju) / (nu - 1), 0, 1).ravel()
    phi = (2 * np.pi * (np.arange(nv)[None, :] + rng.uniform(-jitter, jitter, (nu, nv))) / nv).ravel()
    P, N, B, T, _ = truth.at(u)
    clean = r * (1 + taper * u) * (1 + ellipse * np.cos(2 * phi))
    feature = bump * r * np.exp(-((u - 0.5) / 0.06)**2 - (np.angle(np.exp(1j * (phi - 1.0))) / 0.5)**2)
    rho = clean + feature + noise * r * rng.standard_normal(len(u))

    def surface(radius):
        return P + radius[:, None] * (np.cos(phi)[:, None] * N + np.sin(phi)[:, None] * B)

    i, j = np.meshgrid(np.arange(nu - 1), np.arange(nv), indexing="ij")
    q = np.stack([i * nv + j, (i + 1) * nv + j, (i + 1) * nv + (j + 1) % nv, i * nv + (j + 1) % nv], -1).reshape(-1, 4)
    flip = rng.random(len(q)) < 0.5
    F = np.concatenate([np.where(flip[:, None], q[:, [0, 1, 3]], q[:, [0, 1, 2]]),
                        np.where(flip[:, None], q[:, [1, 2, 3]], q[:, [0, 2, 3]])])
    return surface(rho), F, dict(guide=truth, u=u, r=r, clean=surface(clean), with_feature=surface(clean + feature),
                                 apex=int(np.argmax(feature)))


def normals(V, F):
    return np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])


# ------------------------------------------------------------------ probes
def probe_inference_and_binding():
    print("\n1+2. inference and binding   (errors in tube radii; mesh: uneven, random triangles, 3% noise)")
    print(f"{'shape':10}{'controls':>9}{'centerline err':>16}{'station err':>14}{'wrong arm: nearest':>20}{'field-seeded':>14}")
    for kind, controls in (("straight", 7), ("arc", 7), ("s", 7), ("s", 13), ("hairpin", 7), ("hairpin", 13)):
        V, F, t = tube(kind, noise=0.03)
        C, guide, sig = infer(V, edges_of(F), F, controls)
        truth = t["guide"]
        if abs(sig - t["u"]).mean() > abs(1 - sig - t["u"]).mean():
            sig_cmp = 1 - sig
        else:
            sig_cmp = sig
        samples = guide.P[::10]
        cerr = norm(samples - truth.at(truth.project(samples))[0], axis=1).max() / t["r"]
        serr = np.abs(sig_cmp - t["u"]).max() * truth.L / t["r"]
        near = guide.project(V)
        wrong_near = int((np.abs(near - sig) > 0.25).sum())
        wrong_field = int((np.abs(sig_cmp - t["u"]) > 0.25).sum())
        print(f"{kind:10}{controls:9d}{cerr:16.3f}{serr:14.3f}{wrong_near:20d}{wrong_field:14d}")
    # a path: a bare edge chain, no faces
    P = centerline("s", 200) + 0.01 * rng.standard_normal((200, 3))
    E = np.stack([np.arange(199), np.arange(1, 200)], 1)
    C, guide, sig = infer(P, E, controls=7)
    truth = Guide(centerline("s"))
    print(f"edge chain (200 vertices, no faces): guide within {norm(guide.P[::10] - truth.at(truth.project(guide.P[::10]))[0], axis=1).max():.3f} units of the true curve (curve is 5 units long)")


def probe_warp():
    print("\n3. warp")
    V, F, t = tube("arc", noise=0.03, taper=0.3, ellipse=0.15)
    C, guide, sig = infer(V, edges_of(F), F)
    bound = bind(guide, V, sig)
    same = evaluate(edited(guide, C), bound)
    print(f"unedited guide moves the mesh by {norm(same - V, axis=1).max() / t['r']:.1e} radii")
    target = np.linalg.lstsq(cr_basis(np.linspace(0, 1, 200), 7), centerline("s", 200), rcond=None)[0]
    W = evaluate(edited(guide, target), bound)
    e = edges_of(F)
    stretch = norm(W[e[:, 0]] - W[e[:, 1]], axis=1) / norm(V[e[:, 0]] - V[e[:, 1]], axis=1)
    print(f"arc reshaped into an S: edge length ratio min {stretch.min():.2f}, median {np.median(stretch):.2f}, max {stretch.max():.2f}; "
          f"flipped triangles {int(((normals(W, F) * mapped_normals(guide, edited(guide, target), V, F, sig)).sum(1) < 0).sum())}")
    return V, F, t, C, guide, sig, bound, target, W


def mapped_normals(g0, g1, V, F, sig):
    """Each triangle's original normal carried by the guide frame, for detecting flips."""
    s = sig[F].mean(1)
    _, N0, B0, T0, _ = g0.at(s)
    _, N1, B1, T1, _ = g1.at(s)
    n = normals(V, F)
    return (n * N0).sum(1)[:, None] * N1 + (n * B0).sum(1)[:, None] * B1 + (n * T0).sum(1)[:, None] * T1


def probe_fold_rule():
    print("\n4. fold rule: bend a straight tube (radius 0.5) tighter until it folds")
    V, F, t = tube("straight", r=0.5, nu=90, jitter=0.2)
    C, guide, sig = infer(V, edges_of(F), F)
    bound = bind(guide, V, sig)
    last = None
    for kr in np.arange(0.30, 0.60, 0.004):         # nominal tightness of the bend
        R = 0.5 / kr
        ang = np.linspace(0, guide.L / R, 7)
        g1 = edited(guide, R * np.stack([np.sin(ang), 1 - np.cos(ang), 0 * ang], 1))
        W = evaluate(g1, bound)
        P, N, B, T, _ = g1.at(sig)
        offset = bound["a"][:, None] * N + bound["b"][:, None] * B
        peak = (offset * g1._lerp(sig, g1.curv)).sum(1).max()   # largest offset x curvature on the mesh
        flips = int(((normals(W, F) * mapped_normals(guide, g1, V, F, sig)).sum(1) < 0).sum())
        if flips:
            print(f"last bend with no flipped triangle: offset x curvature peaks at {last:.3f}; "
                  f"first bend with flips ({flips} triangles): {peak:.3f}.  The rule says folds start at 1.")
            break
        last = peak


def probe_conform():
    print("\n5. conform: noisy tapered oval tube (5% noise) with one deliberate bump (25% of radius)")
    V, F, t = tube("arc", noise=0.05, taper=0.3, ellipse=0.15, bump=0.25)
    C, guide, sig = infer(V, edges_of(F), F)
    bound = bind(guide, V, sig)
    w = vertex_weights(V, edges_of(F), F)
    print(f"{'section model':28}{'conform':>9}{'noise left':>12}{'bump left':>11}")
    for stations, harmonics in ((6, 2), (24, 8)):
        ideal = ideal_radius(bound, w, stations, harmonics)
        for amount in (0.0, 0.5, 1.0):
            W = evaluate(guide, bound, amount, ideal)
            away = np.ones(len(V), bool)
            away[norm(V - V[t["apex"]], axis=1) < 0.6] = False
            noise = np.sqrt(((W - t["clean"])[away]**2).sum(1).mean()) / t["r"]
            bumph = norm(W[t["apex"]] - t["clean"][t["apex"]]) / t["r"]
            print(f"{f'{stations} stations x {harmonics} harmonics':28}{amount:9.1f}{noise:12.3f}{bumph:11.3f}")


def probe_reuse():
    print("\n6. reuse: warp arc -> S -> arc -> ... inferring afresh every time (in radii)")
    V0, F, t = tube("arc", noise=0.03, taper=0.3, ellipse=0.15)
    E = edges_of(F)
    w0 = vertex_weights(V0, E, F)

    def roughness(X):                               # how far the surface is from its own smooth section
        C, guide, sig = infer(X, E, F, 13, 0)
        bound = bind(guide, X, sig)
        return np.sqrt(((np.hypot(bound["a"], bound["b"]) - ideal_radius(bound, w0, 8, 2))**2).mean()) / t["r"]

    print(f"{'controls':>9}{'trips':>7}{'moved from start: max':>23}{'mean':>8}{'roughness':>11}   (start roughness {roughness(V0):.4f})")
    for n in (7, 13):
        C_arc = infer(V0, E, F, n, 0)[0]
        C_s = np.linalg.lstsq(cr_basis(np.linspace(0, 1, 200), n), centerline("s", 200), rcond=None)[0]
        V = V0
        for cycle in range(1, 6):
            for target in (C_s, C_arc):
                C, guide, sig = infer(V, E, F, n, 0)
                V = evaluate(edited(guide, target), bind(guide, V, sig))
            if cycle in (1, 5):
                d = norm(V - V0, axis=1) / t["r"]
                print(f"{n:9d}{cycle:7d}{d.max():23.3f}{d.mean():8.3f}{roughness(V):11.4f}")
    print("   conform 30% on every use, fresh inference each time (noise = distance to the clean surface):")
    V = V0
    w = vertex_weights(V0, E, F)
    for use in range(0, 9):
        if use in (0, 1, 2, 4, 8):
            e = norm(V[E[:, 0]] - V[E[:, 1]], axis=1)
            print(f"   use {use}: noise {np.sqrt(((V - t['clean'])**2).sum(1).mean()) / t['r']:.4f}, edge length spread {e.std() / e.mean():.3f}")
        C, guide, sig = infer(V, E, F)
        bound = bind(guide, V, sig)
        V = evaluate(guide, bound, 0.3, ideal_radius(bound, w))


def probe_speed(big):
    print("\n7. speed (single thread, NumPy plus one pure-Python shortest-path search)")
    print(f"{'vertices':>10}{'infer':>10}{'bind':>10}{'section fit':>13}{'drag (evaluate)':>17}")
    for nu, nv in ((100, 100), (320, 320))[:2 if big else 1]:
        V, F, t = tube("arc", nu=nu, nv=nv, noise=0.02)
        E = edges_of(F)
        t0 = time.perf_counter(); C, guide, sig = infer(V, E, F)
        t1 = time.perf_counter(); bound = bind(guide, V, sig)
        t2 = time.perf_counter(); ideal = ideal_radius(bound, vertex_weights(V, E, F))
        t3 = time.perf_counter()
        best = np.inf
        for _ in range(5):
            s = time.perf_counter()
            evaluate(edited(guide, C + 0.1), bound, 0.5, ideal)
            best = min(best, time.perf_counter() - s)
        print(f"{len(V):10d}{(t1 - t0) * 1e3:9.0f}ms{(t2 - t1) * 1e3:8.1f}ms{(t3 - t2) * 1e3:11.1f}ms{best * 1e3:15.1f}ms")


def pictures(folder, warp):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    V, F, t, C, guide, sig, bound, target, W = warp
    Vb, Fb, tb = tube("arc", noise=0.05, taper=0.3, ellipse=0.15, bump=0.25)
    Cb, gb, sb = infer(Vb, edges_of(Fb), Fb)
    bb = bind(gb, Vb, sb)
    conformed = evaluate(gb, bb, 1.0, ideal_radius(bb, vertex_weights(Vb, edges_of(Fb), Fb)))
    Vh, Fh, th = tube("hairpin", noise=0.03)
    Ch, gh, sh = infer(Vh, edges_of(Fh), Fh)
    spread = Ch.copy()
    spread[:, 1] = (spread[:, 1] - 0.55) * 3 + 0.55
    g2 = edited(gh, spread, twist=np.linspace(0, np.pi / 2, 7), scale=np.linspace(1, 0.5, 7))
    Wh = evaluate(g2, bind(gh, Vh, sh))
    panels = [("selection (uneven triangles, noisy) + inferred guide", V, F, guide.P, C),
              ("guide edited into an S", W, F, edited(guide, target).P, target),
              ("noisy tube with a bump", Vb, Fb, gb.P, Cb),
              ("conform 100%", conformed, Fb, gb.P, Cb),
              ("hairpin, arms 0.3 apart", Vh, Fh, gh.P, Ch),
              ("hairpin spread, twisted, tapered", Wh, Fh, g2.P, spread)]
    fig = plt.figure(figsize=(15, 9))
    for k, (title, X, faces, curve, ctrl) in enumerate(panels):
        ax = fig.add_subplot(2, 3, k + 1, projection="3d")
        ax.plot_trisurf(X[:, 0], X[:, 1], X[:, 2], triangles=faces, color="#9db7d5", edgecolor="#33415522", linewidth=0.2, alpha=0.9)
        ax.plot(*curve.T, color="#d1495b", linewidth=2)
        ax.scatter(*ctrl.T, color="#d1495b", s=18)
        lo, hi = X.min(0), X.max(0)
        mid, half = (lo + hi) / 2, (hi - lo).max() / 2
        ax.set_xlim(mid[0] - half, mid[0] + half); ax.set_ylim(mid[1] - half, mid[1] + half); ax.set_zlim(mid[2] - half, mid[2] + half)
        ax.set_axis_off(); ax.set_title(title, fontsize=10); ax.view_init(elev=38, azim=-62)
    fig.tight_layout()
    path = f"{folder}/form_warp_probe.png"
    fig.savefig(path, dpi=110)
    print(f"\npicture: {path}")


if __name__ == "__main__":
    probe_inference_and_binding()
    warp = probe_warp()
    probe_fold_rule()
    probe_conform()
    probe_reuse()
    probe_speed("--big" in sys.argv)
    if "--png" in sys.argv:
        pictures(sys.argv[sys.argv.index("--png") + 1], warp)
