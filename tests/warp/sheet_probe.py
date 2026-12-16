"""Sheet fixtures and surface studies."""
from pathlib import Path
from time import perf_counter

import numpy as np

from form_warp.core.curve_fit import norm, unit
from form_warp.core.sheet_fit import Sheet, dots, find_corners, sides, stations, topology


def triangles(quads, alternate):
    """Split consistently wound quads along either diagonal."""
    return np.concatenate([
        np.where(alternate[:, None], quads[:, [0, 1, 3]], quads[:, [0, 1, 2]]),
        np.where(alternate[:, None], quads[:, [1, 2, 3]], quads[:, [0, 2, 3]]),
    ])


def shape(name, uv):
    """Known smooth geometry, including the rounded square chart for the blob."""
    a, b = (2 * uv - 1).T
    z = np.zeros(len(a))
    if name in ("square", "quad", "pole", "uneven"):
        return np.column_stack((a / 2, b / 2, z))
    if name in ("cylinder", "overbend"):
        radius, angle = (0.85, 1.10) if name == "cylinder" else (0.55, 2.05)
        return np.column_stack((radius * np.sin(angle * a), b / 2, radius * (1 - np.cos(angle * a))))
    if name == "saddle":
        return np.column_stack((0.8 * a, b / 2, 0.38 * (a**2 - b**2)))
    if name == "twist":
        return np.column_stack((a, b / 2 * np.cos(a), b / 2 * np.sin(a)))
    if name == "trapezoid":
        return np.column_stack((a * (0.82 + 0.25 * b) + 0.38 * b, b / 2, z))
    if name == "blob":
        return np.column_stack((0.55 * a * np.sqrt(1 - b**2 / 2),
                                0.55 * b * np.sqrt(1 - a**2 / 2), z))
    return np.column_stack((a, b / 2, z))


def fixture(name, nu=29, nv=25, seed=7):
    """Jitter parameter positions, randomize diagonals, and insert a 12-spoke fan."""
    rng = np.random.default_rng(seed)
    i, j = np.indices((nu, nv))
    ij = np.column_stack((i.ravel(), j.ravel())).astype(float)
    limits = np.array([nu - 1, nv - 1])
    if name != "quad":
        inside = (ij > 0) & (ij < limits)
        ij += inside * rng.uniform(-0.26, 0.26, ij.shape)
    uv = ij / limits
    if name == "uneven":
        uv[:, 0] = 0.16 * uv[:, 0] + 0.84 * uv[:, 0] ** 2.3
    ids = i * nv + j
    cells = np.stack((ids[:-1, :-1], ids[1:, :-1], ids[1:, 1:], ids[:-1, 1:]), -1)
    faces = cells.reshape(-1, 4)
    if name == "pole":
        a, b = nu // 2 - 2, nv // 2 - 2
        ring = ids[a:a + 4, b:b + 4]
        rim = np.r_[ring[:-1, 0], ring[-1, :-1], ring[:0:-1, -1], ring[0, :0:-1]]
        faces = triangles(faces[~((i[:-1, :-1] >= a) & (i[:-1, :-1] < a + 3)
                                  & (j[:-1, :-1] >= b) & (j[:-1, :-1] < b + 3)).ravel()],
                          rng.random(len(faces) - 9) < 0.5)
        hub = ring[1, 1]
        uv[hub] = (uv[ring[0, 0]] + uv[ring[-1, -1]]) / 2
        fan = np.column_stack((np.full(12, hub), rim, np.roll(rim, -1)))
        keep, inverse = np.unique(np.r_[faces, fan], return_inverse=True)
        faces, uv = inverse.reshape(-1, 3), uv[keep]
    elif name != "quad":
        faces = triangles(faces, rng.random(len(faces)) < 0.5)
    clean = shape(name, uv)
    up, vp = 1e-5 * np.eye(2)
    mu = (shape(name, uv + up) - shape(name, uv - up))
    mv = (shape(name, uv + vp) - shape(name, uv - vp))
    # The disc chart is singular at its four generating corners; its plane is regular.
    normal = np.broadcast_to([0., 0., 1.], clean.shape) if name == "blob" else unit(np.cross(mu, mv))
    return clean, uv, normal, rng.standard_normal(len(uv)), faces


def rms(x):
    return np.sqrt(np.mean(x**2))


def aligned(uv, truth):
    """Measure stations modulo the eight square symmetries."""
    pairs = (uv, uv[:, ::-1])
    return min(rms((x * signs + (1 - signs) / 2) - truth)
               for x in pairs for signs in (np.array([1, 1]), np.array([1, -1]),
                                            np.array([-1, 1]), np.array([-1, -1])))


def corner_error(rim, corners, truth):
    keys = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
    known = ((truth[rim, None, :] - keys[None, :, :])**2).sum(2).argmin(0)
    offset = abs(corners[:, None] - known)
    dist = np.minimum(offset, len(rim) - offset)
    return dist.min(0).max()


def uv_folds(uv, faces):
    f = faces if faces.shape[1] == 3 else triangles(faces, np.zeros(len(faces), bool))
    a, b = uv[f[:, 1]] - uv[f[:, 0]], uv[f[:, 2]] - uv[f[:, 0]]
    return int((a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0] <= 1e-12).sum())


def edge_lengths(x, edges):
    return norm(x[edges[:, 0]] - x[edges[:, 1]], axis=1)


def case(name, noise=0.03, seed=7, nu=29, nv=25):
    clean, truth, normal, sample, faces = fixture(name, nu, nv, seed)
    x = clean + noise * sample[:, None] * normal
    edges, rim = topology(faces, len(clean))
    return x, clean, truth, normal, faces, edges, rim


NAMES = ("rectangle", "square", "cylinder", "overbend", "saddle", "twist", "trapezoid", "blob", "pole", "uneven", "quad")


def inference():
    print("1. Inference across five seeds. Medians, except maximum corner miss and bad UV triangles.")
    print("   Nominal short span = 1. Noise is normal Gaussian sigma 0 or .03. UV RMS per coordinate.")
    print("   Corner miss is in rim steps. Weakest turn in degrees. Bad UV includes collapsed triangles.")
    print("   Blob corner/UV scores compare to its arbitrary generating chart.")
    print("   Auto uses projected turns when projection retains rim chords and sharpens the corner signal.")
    print("shape       noise  3D turns UV/steps/deg/bad   chords UV/steps/deg/bad    auto+rim UV/steps/deg/bad   auto mixed UV/bad")
    grid_rows, all_neutral = [], []
    for name in NAMES:
        for noise in (0, .03):
            runs, fits = [], []
            for seed in (7, 11, 19, 23, 31):
                x, clean, truth, normal, faces, edges, rim = case(name, noise, seed)
                row = []
                for method in ("turns", "chords", "auto"):
                    corners, strength = find_corners(x[rim], method)
                    chains = sides(rim, corners)
                    uv, _ = stations(edges, len(x), chains, "perimeter" if method == "auto" else "mixed")
                    row.extend((aligned(uv, truth), corner_error(rim, corners, truth),
                                strength, uv_folds(uv, faces)))
                    if method == "auto":
                        fitted_uv = uv
                        mixed, _ = stations(edges, len(x), chains)
                        row.extend((aligned(mixed, truth), uv_folds(mixed, faces)))
                runs.append(row)
                fit_row = []
                for n in (3, 4, 5):
                    sheet = Sheet(fitted_uv, n)
                    c = sheet.fit(x)
                    error = sheet.points(c) - clean
                    fit_row.extend((rms(norm(error, axis=1)), rms(dots(error, normal))))
                    if n == 4:
                        offsets = sheet.bind(c, x)
                        all_neutral.append(norm(sheet.edit(c, offsets) - x, axis=1).max())
                        fit_row.append(rms(norm(offsets[:, :2], axis=1)))
                fits.append(fit_row)
            u0, _, t0, _, u1, _, t1, _, up, _, tp, _, um, _ = np.median(runs, axis=0)
            _, k0, _, b0, _, k1, _, b1, _, kp, _, bp, _, bm = np.max(runs, axis=0)
            print(f"{name:11} {noise:5.2f}    {u0:.3f}/{k0:2.0f}/{t0:4.0f}/{b0:2.0f}"
                  f"                 {u1:.3f}/{k1:2.0f}/{t1:4.0f}/{b1:2.0f}"
                  f"              {up:.3f}/{kp:2.0f}/{tp:4.0f}/{bp:2.0f}             {um:.3f}/{bm:.0f}")
            grid_rows.append((name, noise, np.median(fits, axis=0)))
    x, _, truth, _, _, edges, rim = case("uneven", 0)
    real_corners = np.flatnonzero(np.isin(truth[rim], [0, 1]).all(1))
    chains = sides(rim, real_corners)
    print("   Uneven, clean, true corners. UV error by station solve and weights.")
    print("                        uniform       inverse length")
    for mode in ("mixed", "perimeter"):
        uv, _ = stations(edges, len(x), chains, mode)
        weighted, _ = stations(edges, len(x), chains, mode, edge_lengths(x, edges))
        print(f"   {mode:18}   {aligned(uv, truth):.3f}             {aligned(weighted, truth):.3f}")
    print("   Auto + pinned rim, fit RMS (point error / true-normal component); tangent is bind RMS at 4x4.")
    print("shape        noise     3x3           4x4           5x5      tangent")
    for name, noise, (p3, n3, p4, n4, tangent, p5, n5) in grid_rows:
        print(f"{name:11}  {noise:4.2f}   {p3:.4f}/{n3:.4f}  {p4:.4f}/{n4:.4f}  {p5:.4f}/{n5:.4f}  {tangent:.4f}")
    print(f"\n2. Neutral edit across {len(all_neutral)} triangle/quad fixture runs, 4x4.")
    print("          median max error     worst max error")
    print(f"neutral       {np.median(all_neutral):.2e}             {max(all_neutral):.2e}")


def infer(x, edges, rim, n=4, corners=None, mode="perimeter", weighted=False):
    if corners is None:
        corners, _ = find_corners(x[rim])
    lengths = edge_lengths(x, edges) if weighted else None
    uv, steps = stations(edges, len(x), sides(rim, corners), mode, lengths)
    sheet = Sheet(uv, n)
    return sheet, sheet.fit(x), steps


def smooth_height(uv, height, n=7):
    """The bound normal height fitted by a finer n x n sheet: the Conform target that keeps detail."""
    detail = Sheet(uv, n)
    return detail.points(detail.fit(height))


def control_edits(sheet, controls):
    """Probe comparable edits in the local frame at a control."""
    n = sheet.n
    ij = np.stack(np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n), indexing="ij"), -1)
    knots = Sheet(ij.reshape(-1, 2), n)
    _, (along, _, normal) = knots.frame(controls)
    k = n * (n // 2) + n // 2
    lift, slide, row = (controls.copy() for _ in range(3))
    lift[k] += 0.20 * normal[k]
    slide[k] += 0.20 * along[k]
    sl = slice(k - n // 2, k - n // 2 + n)
    row[sl] += 0.30 * normal[sl] * np.sin(np.linspace(0, np.pi, n))[:, None]
    return (("lift .20", lift), ("slide .20", slide), ("bend row .30", row))


def warp():
    print("\n3. Drag quality on .03-noise meshes, 4x4. Flips relative to the guide-rotated original orientation.")
    print("shape       edit             edge min/median/max       flipped")
    for name in ("saddle", "twist", "uneven"):
        x, _, _, _, faces, edges, rim = case(name)
        sheet, controls, _ = infer(x, edges, rim)
        offsets = sheet.bind(controls, x)
        face_sheet = Sheet(sheet.uv[faces].mean(1), sheet.n)
        _, axes = face_sheet.frame(controls)
        original_normal = np.cross(x[faces[:, 1]] - x[faces[:, 0]], x[faces[:, 2]] - x[faces[:, 0]])
        components = [dots(original_normal, axis) for axis in axes]
        for label, target in control_edits(sheet, controls):
            y = sheet.edit(target, offsets)
            ratios = edge_lengths(y, edges) / edge_lengths(x, edges)
            _, moved_axes = face_sheet.frame(target)
            expected = sum(axis * part[:, None] for axis, part in zip(moved_axes, components))
            moved = np.cross(y[faces[:, 1]] - y[faces[:, 0]], y[faces[:, 2]] - y[faces[:, 0]])
            flips = np.count_nonzero(dots(moved, expected) <= 0)
            print(f"{name:11} {label:15}  {ratios.min():.3f}/{np.median(ratios):.3f}/{ratios.max():.3f}"
                  f"          {flips:3d}/{len(faces)}")


def conform():
    print("\n4. Cylinder with .03 normal noise and a .18 Gaussian bump (width .11 spans).")
    print("   Noise is true-normal RMS beyond 2.7 widths. Bump is signed height averaged over the core.")
    print("ideal                conform    noise RMS (% left)    bump (% left)")
    x, clean, _, normal, _, edges, rim = case("cylinder", nu=45, nv=35)
    center = shape("cylinder", np.array([[.56, .49]]))[0]
    d = norm(clean - center, axis=1)
    x += 0.18 * np.exp(-0.5 * (d / .11)**2)[:, None] * normal
    away, core = d > .30, d < .055

    def measure(y):
        height = dots(y - clean, normal)
        return rms(height[away]), height[core].mean()

    noise0, bump0 = measure(x)
    print(f"{'input':20}    0.0     {noise0:.4f} (100%)       {bump0:.4f} (100%)")
    sheet, c, _ = infer(x, edges, rim, 3)
    offsets = sheet.bind(c, x)
    height = smooth_height(sheet.uv, offsets[:, 2])
    for label, target in (("3x3 sheet", 0), ("3x3 + 7x7 height", height)):
        for amount in (.5, 1.):
            noise, bump = measure(sheet.edit(c, offsets, amount, target))
            print(f"{label:20}    {amount:.1f}     {noise:.4f} ({noise / noise0:4.0%})       {bump:.4f} ({bump / bump0:4.0%})")


def match_corners(corners, reference, count):
    """Preserve handle labels in the reuse test while allowing corner vertices to change."""
    rolls = np.array([np.roll(corners, j) for j in range(4)])
    distance = np.abs((rolls - reference + count / 2) % count - count / 2)
    k = np.argmin(distance.sum(1))
    return rolls[k], int(distance[k].max())


def reuse():
    print("\n5. Reuse. Drift and roughness in short spans. Edge spread is length CV.")
    print("   Roughness is RMS normal height above the one-ring mean, referenced to the fixture normal.")
    print("   UV change is max absolute station change at any rebind. Rim change is max steps.")
    print("shape/method               use  drift RMS/max      roughness   edge CV   UV change  rim change")
    for name in ("saddle", "uneven", "blob"):
        x, clean, _, normal, _, edges, rim = case(name)
        i, j = edges.T
        n = len(x)
        degree = np.bincount(i, minlength=n) + np.bincount(j, minlength=n)
        start, _ = find_corners(x[rim])

        def report(label, y, step, delta, shift):
            drift = norm(y - x, axis=1)
            height = dots(y - clean, normal)
            near = (np.bincount(i, height[j], n) + np.bincount(j, height[i], n)) / degree
            lengths = edge_lengths(y, edges)
            print(f"{label:26} {step:3}  {rms(drift):.5f}/{drift.max():.5f}"
                  f"     {rms(height - near):.5f}     {lengths.std() / lengths.mean():.3f}"
                  f"     {delta:9.2g}   {shift:4}")

        report(name + " input", x, 0, 0, 0)
        for label, weighted, redetect in (("fixed uniform", False, False),
                                          ("fixed 1/length", True, False),
                                          ("auto uniform", False, True)):
            initial, c, _ = infer(x, edges, rim, corners=start, weighted=weighted)
            target = control_edits(initial, c)[-1][1]
            y, delta, shift = x, 0, 0
            for trip in range(1, 6):
                for goal in (target, c):
                    corners = find_corners(y[rim])[0] if redetect else start
                    corners, move = match_corners(corners, start, len(rim))
                    sheet, fit, _ = infer(y, edges, rim, corners=corners, weighted=weighted)
                    delta = max(delta, np.abs(sheet.uv - initial.uv).max())
                    shift = max(shift, move)
                    y = sheet.edit(goal, sheet.bind(fit, y))
                if trip in (1, 5):
                    report(name + " " + label, y, trip, delta, shift)

        if name != "saddle":
            continue
        initial, _, _ = infer(x, edges, rim, 3, start)
        for redetect in (False, True):
            y, delta, shift = x, 0, 0
            for use in range(1, 9):
                corners = find_corners(y[rim])[0] if redetect else start
                corners, move = match_corners(corners, start, len(rim))
                sheet, c, _ = infer(y, edges, rim, 3, corners)
                delta = max(delta, np.abs(sheet.uv - initial.uv).max())
                shift = max(shift, move)
                y = sheet.edit(c, sheet.bind(c, y), conform=.30)
                if use in (1, 2, 4, 8):
                    kind = "auto" if redetect else "fixed"
                    report(f"saddle 30% {kind}", y, use, delta, shift)


def speed():
    print("\n6. Speed, one BLAS thread, 4x4, .03 noise. Inference includes edges, rim, sides, CG and fit.")
    print(" vertices     infer ms     bind ms    drag ms (median of 7)    CG steps")
    for count in (100, 320):
        clean, _, normal, sample, faces = fixture("cylinder", count, count)
        x = clean + .03 * sample[:, None] * normal
        t0 = perf_counter()
        edges, rim = topology(faces, len(x))
        sheet, c, steps = infer(x, edges, rim)
        t1 = perf_counter()
        offsets = sheet.bind(c, x)
        t2 = perf_counter()
        target = control_edits(sheet, c)[0][1]
        drag = []
        for _ in range(7):
            start = perf_counter()
            sheet.edit(target, offsets)
            drag.append(perf_counter() - start)
        print(f"{len(x):9,d}    {1e3 * (t1 - t0):9.1f}   {1e3 * (t2 - t1):9.1f}"
              f"   {1e3 * np.median(drag):9.1f}                 {steps[0]}/{steps[1]}")


def picture():
    from matplotlib import use
    use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from mpl_toolkits.mplot3d.art3d import Line3DCollection

    fig = plt.figure(figsize=(12, 4.6), layout="constrained")
    for k, name in enumerate(("cylinder", "saddle", "blob"), 1):
        x, _, _, _, faces, edges, rim = case(name, nu=23, nv=19)
        corners, confidence = find_corners(x[rim])
        sheet, c, _ = infer(x, edges, rim, corners=corners)
        ax = fig.add_subplot(1, 3, k, projection="3d")
        ax.plot_trisurf(*x.T, triangles=faces, color="#c9d5df", alpha=.34, linewidth=0.15,
                        edgecolor="#7890a0", shade=False)
        grid = c.reshape(4, 4, 3)
        for lines in (grid, grid.swapaxes(0, 1)):
            ax.add_collection3d(Line3DCollection(lines, colors="#b45127", linewidths=1.4))
        ax.scatter(*c.T, color="#ad411d", s=17, depthshade=False)
        ax.scatter(*x[rim[corners]].T, color="#20252c", s=20, marker="s", depthshade=False)
        tail, head = faces, np.roll(faces, -1, axis=1)
        for base, color in ((0, "#176f76"), (1, "#4e52a3")):
            a, b = sheet.uv[tail, base], sheet.uv[head, base]
            for level in np.arange(1, 7) / 7:
                cross = (a <= level) != (b <= level)
                f = ((level - a[cross]) / (b[cross] - a[cross]))[:, None]
                coords = (1 - f) * x[tail[cross]] + f * x[head[cross]]
                ax.add_collection3d(Line3DCollection(coords.reshape(-1, 2, 3), colors=color,
                                                     linewidths=1.05))
        all_points = np.vstack((x, c))
        center = (all_points.min(0) + all_points.max(0)) / 2
        half = np.ptp(all_points, axis=0).max() * .55
        ax.set(xlim=(center[0] - half, center[0] + half),
               ylim=(center[1] - half, center[1] + half),
               zlim=(center[2] - half, center[2] + half))
        ax.set_box_aspect((1, 1, 1), zoom=1.13)
        ax.view_init(elev=58 if name == "blob" else 29, azim=-65)
        ax.set_axis_off()
        title = {"cylinder": "Cylindrical bend", "saddle": "Noisy saddle", "blob": "Round rim, forced corners"}[name]
        ax.set_title(f"{title}\nWeakest selected turn {confidence:.0f}°", fontsize=11, y=.93)
    handles = [Line2D([0], [0], color=c, marker=m, label=label)
               for c, m, label in (("#b45127", "o", "Control grid"), ("#176f76", None, "Fixed u"),
                                   ("#4e52a3", None, "Fixed v"), ("#20252c", "s", "Rim corners"))]
    fig.legend(handles=handles, loc="outside lower center", ncol=4, frameon=False)
    path = Path(__file__).with_name("form_warp_sheet.png")
    fig.savefig(path, dpi=150)


if __name__ == "__main__":
    inference()
    warp()
    conform()
    reuse()
    speed()
    picture()
