"""Run directly to stress local cuts and re-evaluation at unequal spacing."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np

from . import falloff
from . import probe
from . import sheet_probe
from form_warp.core.curve_handles import Curve
from form_warp.core.guide_refit import refit_surface
from form_warp.core.guide_transfer import carry_surface
from form_warp.core.sheet_handles import Sheet
from form_warp.core.span_handles import span_basis


def panel():
    v, f = falloff.grid(n=33, jitter=0)
    v[:, 1] = np.tile(np.linspace(-3, 3, 33), 33)
    chosen = np.ones(len(v), bool)
    return Sheet(
        SimpleNamespace(
            V0=v, Vs=v, Fs=f, Es=probe.edges_of(f), sel=chosen, near=np.arange(len(v))
        )
    )


def spacing():
    knots = np.array([0.0, 0.055, 0.34, 0.945, 1.0])
    x = np.r_[np.linspace(0.001, 0.999, 1000), knots[1:-1]]
    for n in (1, 2, 4):
        eps = 1e-7
        _, slope = span_basis(x, knots, n)
        diff = (span_basis(x + eps, knots, n)[0] - span_basis(x - eps, knots, n)[0]) / (
            2 * eps
        )
        np.testing.assert_allclose(diff, slope, atol=2e-6)
    g = panel()
    g.slide_loop(0, 1, -1.0)
    g.C[g.slice_ids(0, 1), 2] += 1
    xyz = g.patch_positions(0)
    z = g._edited_samples()[0, :, 2]
    assert 0.98 <= z.max() <= 1.00001 and z.min() >= -1e-9
    # Mesh vertices also retain their local tangent-frame offsets.
    assert 0.98 <= xyz[:, 2].max() <= 1.02 and xyz[:, 2].min() > -0.05
    print("Peak after one-unit drag next to the narrowest span:", xyz[:, 2].max())


def edits():
    g = panel()
    g.C[[3, 4, 5], 2] += 1
    g.C[[1, 4, 7], 2] += 0.3
    g.crown[[1], :, 0] = -2
    g.crown[:, 1, 1] = 0.7
    rng = np.random.default_rng(33)
    uv = rng.random((207, 2))

    def sample():
        return g._edited_samples(), g._sample(uv, g.posed_samples())

    for i in range(10):
        axis = i % 2
        saved, wire = sample()
        values = g.cut_values(axis, 0, 2, 0.4)
        ids = g.cut(axis, 0, values)
        assert len(ids) == 6
        preview = g.slide_preview(axis, 2, -0.7, g.posed_samples())
        g.slide_loop(axis, 2, -0.7)
        np.testing.assert_allclose(g.C, preview.C, atol=1e-12)
        np.testing.assert_allclose(g.lines(), preview.lines(), atol=1e-12)
        np.testing.assert_allclose(g._edited_samples(), saved, atol=1e-12)
        np.testing.assert_allclose(g._sample(uv, g.posed_samples()), wire, atol=1e-12)
        g.C[ids] += rng.normal(size=(6, 3)) * 0.01
        g.crown[1, 1, axis] = -1.5
        moved, wire = sample()
        assert np.abs(saved - moved).max() > 0.002
        g.dissolve(axis, 2)
        g.dissolve(axis, 1)
        np.testing.assert_allclose(g._edited_samples(), moved, atol=1e-12)
        np.testing.assert_allclose(g._sample(uv, g.posed_samples()), wire, atol=1e-12)
    print(
        "Repeated crossed cuts, previews, slides and dissolves preserve positions and tangents."
    )


def single_points():
    flat = panel()
    flat.slide_point(4, 1, 0.15)
    flat.crown[1, 1, :] = 1
    np.testing.assert_allclose(flat.patch_positions(0), flat.s.V0, atol=1e-12)
    g = panel()
    g.C[[3, 4, 5], 2] += 0.7
    g.C[[1, 4, 7], 2] += 0.22
    g.crown[1, :, 0] = -1.7
    for k, axis, step in ((4, 1, 0.16), (4, 0, -0.15), (1, 1, 0.11)):
        saved, controls = g._edited_samples(), g.C.copy()
        preview = g.point_preview(k, axis, step, g.posed_samples())
        g.slide_point(k, axis, step)
        np.testing.assert_allclose(g.C, preview.C, atol=1e-12)
        np.testing.assert_allclose(g.lines(), preview.lines(), atol=1e-12)
        np.testing.assert_allclose(
            np.delete(g.C, k, 0), np.delete(controls, k, 0), atol=1e-12
        )
        np.testing.assert_allclose(g._edited_samples(), saved, atol=1e-12)
        assert np.linalg.norm(g.C[k] - controls[k]) > 0.1
        g.C[k, 2] += 0.25
        moved = g._edited_samples()
        # The peak of influence should follow the relocated dot.
        peak = np.argmax(moved[0, :, 2] - saved[0, :, 2])
        assert np.linalg.norm(moved[0, peak] - g.C[k]) < 0.23
        assert np.linalg.det(g.jac).min() > 0
        g.cut(1, 0, [0.23])
        g.dissolve(1, 1)
        np.testing.assert_allclose(g._edited_samples(), moved, atol=1e-12)
    print("Single-dot slides move the next edit with the dot and preserve both arches.")


def patch_relax():
    # Use the quad edges for binding, as in Blender. Uniform steps in
    # both directions let second differences measure actual bending.
    s = panel().s
    i, j = s.Es.T
    s.Es = s.Es[np.isin(j - i, [1, 33])]
    g = Sheet(s)
    g.C[[3, 4, 5], 2] += 1
    g.C[[1, 4, 7], 2] += 0.3
    g.slide_point(4, 1, 0.2)
    g.C[4, 2] += 0.6
    pins = g.C.copy()
    raw = g._edited_samples()

    def peak_bend(samples):
        z = samples[0, :, 2].reshape(33, 33)
        return max(np.abs(np.diff(z, n=2, axis=i)).max() for i in (0, 1))

    def start():
        before = {k: getattr(g, k).copy() for k in g.EDITS}
        return before, g.prepare_relax(before)

    before, target = start()
    g.relax(before, 0.75, target)
    g.relax(before, 0.0, target)
    np.testing.assert_array_equal(g._edited_samples(), raw)
    g.relax(before, 1.0, target)
    smooth = g._edited_samples()
    np.testing.assert_array_equal(g.C, pins)
    assert peak_bend(smooth) < 0.65 * peak_bend(raw)
    before, target = start()
    g.relax(before, 1.0, target)
    np.testing.assert_allclose(g._edited_samples(), smooth, atol=1e-10)
    g.cut(1, 0, [0.15, 0.3])
    g.slide_loop(1, np.array([1, 2]), 0.6)
    np.testing.assert_allclose(np.diff(g.stations[1][1:3]), 0.15, atol=1e-12)
    g.dissolve(1, 2)
    g.dissolve(1, 1)
    np.testing.assert_allclose(g.C, pins, atol=1e-10)
    np.testing.assert_allclose(g._edited_samples(), smooth, atol=1e-10)
    print(
        "Relax with a slid pin, peak second difference",
        peak_bend(raw),
        peak_bend(smooth),
    )


def live_guides():
    def arch():
        g = panel()
        g.C[[3, 4, 5], 2] += 1
        g.C[[1, 4, 7], 2] += 0.3
        g.crown[1, :, 0] = 0.8
        g.crown[:, 1, 1] = -0.6
        return g

    g = arch()
    control = deepcopy(g)
    w = np.ones(len(g.s.V0))
    before = g.positions(w, 0)
    scale, offset = np.array([1.4, 0.8, 1.2]), np.array([0.4, 0.2, -0.5])
    wider = before * scale + offset
    handles, wires = g.C.copy(), g.lines().copy()
    link = carry_surface(g, before, wider, w, 0)
    np.testing.assert_array_equal(link.positions(g, w, 0), wider)
    np.testing.assert_allclose(g.C, handles * scale + offset, atol=1e-10)
    np.testing.assert_allclose(g.lines(), wires * scale + offset, atol=1e-10)
    g.crown[1, :, 0] = control.crown[1, :, 0] = 0
    np.testing.assert_allclose(g.lines(), control.lines() * scale + offset, atol=1e-10)
    # Mesh offsets rotate with the new tangent frame under non-uniform scaling.
    np.testing.assert_allclose(
        link.positions(g, w, 0), control.positions(w, 0) * scale + offset, atol=0.002
    )

    g.slide_point(4, 1, 0.14)
    before = link.positions(g, w, 0)
    local = before.copy()
    local[:, 2] += 0.4 * np.sin(before[:, 0] * 2) * np.cos(before[:, 1])
    link = carry_surface(g, before, local, w, 0)
    np.testing.assert_array_equal(link.positions(g, w, 0), local)
    g.cut(0, 0, [0.2])
    np.testing.assert_allclose(link.positions(g, w, 0), local, atol=1e-10)

    v, f, _ = probe.tube("arc")
    g = Curve(
        SimpleNamespace(
            V0=v,
            Vs=v,
            Fs=f,
            Es=probe.edges_of(f),
            sel=np.ones(len(v), bool),
            near=np.arange(len(v)),
        )
    )
    w = np.ones(len(v))
    g.scale[:] = 1.2
    plain = g.positions(w, 0)
    g.twist[1] = 0.45
    before = g.positions(w, 0)
    large = before * 1.35 + offset
    link = carry_surface(g, before, large, w, 0)
    np.testing.assert_array_equal(link.positions(g, w, 0), large)
    g.twist[1] = 0
    np.testing.assert_allclose(
        link.positions(g, w, 0), plain * 1.35 + offset, atol=0.002
    )
    print("Live crowns, local cage detail and twist survived guide changes.")


def refits():
    # An off-centre ridge survives removal of its line. Refit should bring
    # an existing line back within reach of the ridge, without adding one.
    g = panel()
    w = np.ones(len(g.s.V0))
    corners = g.markers().copy()
    g.cut(0, 0, [0.21])
    g.C[3:6, 2] += 1
    g.dissolve(0, 1)
    g.crown[:, 1, 1] = -1.7
    g.C[1::3, 2] += 0.38
    shown = g.positions(w, 0)
    crown = g.crown.copy()
    link = refit_surface(g, shown, w, 0)
    assert g.counts == [3, 3] and g.C[4, 2] > 1.25
    np.testing.assert_array_equal(g.markers(), corners)
    np.testing.assert_array_equal(g.crown, crown)
    np.testing.assert_array_equal(link.positions(g, w, 0), shown)
    g.crown[:] = 0
    softened = link.positions(g, w, 0)
    assert np.max(softened[:, 2] - shown[:, 2]) > 0.025
    g.crown[:] = crown
    np.testing.assert_array_equal(link.positions(g, w, 0), shown)
    g.cut(1, 0, [0.18])
    np.testing.assert_allclose(link.positions(g, w, 0), shown, atol=1e-10)
    g.slide_point(5, 0, 0.025)
    np.testing.assert_allclose(link.positions(g, w, 0), shown, atol=1e-10)
    # Fit to actual visible geometry, including local detail outside the
    # current guide's field. The new control should be near the lifted area.
    g = panel()
    shown = g.positions(w, 0)
    shown[:, 2] += np.exp(-(((shown[:, 0] + 1.55) / 0.8) ** 2))
    link = refit_surface(g, shown, w, 0)
    assert g.C[:, 2].max() > 0.65
    np.testing.assert_array_equal(link.positions(g, w, 0), shown)

    v, f, _ = probe.tube("straight", jitter=0)
    g = Curve(
        SimpleNamespace(
            V0=v,
            Vs=v,
            Fs=f,
            Es=probe.edges_of(f),
            sel=np.ones(len(v), bool),
            near=np.arange(len(v)),
        )
    )
    w = np.ones(len(v))
    g.scale[:] = 1.2
    g.twist[:] = 0.45
    g.slide_loop(0, 1, 0.85)
    shown = g.positions(w, 0)
    shown[:, 2] += np.exp(-(((shown[:, 0] - 1.55) / 0.82) ** 2))
    field = g.field()
    link = refit_surface(g, shown, w, 0)
    assert g.n == 3 and abs(g.C[1, 0] - 1.55) < 0.45 and g.C[1, 2] > 0.6
    np.testing.assert_allclose(g.field()[:, 3:], field[:, 3:], atol=1e-12)
    np.testing.assert_array_equal(link.positions(g, w, 0), shown)
    g.C[1, 2] += 0.3
    moved = link.positions(g, w, 0)
    assert np.max(moved[:, 2] - shown[:, 2]) > 0.2
    print(
        "Refit recovers hidden ridges and off-center bends with the same control count."
    )


def refit_path_and_hairpin():
    v = probe.centerline("s", 6)
    edges = np.column_stack((np.arange(5), np.arange(1, 6)))
    g = Curve(
        SimpleNamespace(
            V0=v, Vs=v, Fs=None, Es=edges, sel=np.ones(6, bool), near=np.arange(6)
        )
    )
    w = np.ones(6)
    shown = g.positions(w, 0)
    link = refit_surface(g, shown, w, 0)
    tips = g.C[[0, -1]]
    if tips[0, 0] > tips[1, 0]:
        tips = tips[::-1]
    np.testing.assert_allclose(tips, v[[0, -1]], atol=1e-10)
    steps = np.linalg.norm(np.diff(g.lines()[0], axis=0), axis=1)
    assert steps.max() < 2 * steps.mean()
    np.testing.assert_array_equal(link.positions(g, w, 0), shown)

    v, f, _ = probe.tube("hairpin", jitter=0)
    g = Curve(
        SimpleNamespace(
            V0=v,
            Vs=v,
            Fs=f,
            Es=probe.edges_of(f),
            sel=np.ones(len(v), bool),
            near=np.arange(len(v)),
        )
    )
    g.resize(1, False)
    g.twist[1:3] = [0.15, 0.48]
    g.scale[1:3] = [1.2, 0.9]
    w = np.ones(len(v))
    shown = g.positions(w, 0)
    sections = g.field()[:, 3:].copy()
    link = refit_surface(g, shown, w, 0)
    # Both interior handles should reach the turn beyond the straight arms.
    assert g.n == 4 and g.C[1:3, 0].min() > 2.5
    np.testing.assert_array_equal(link.positions(g, w, 0), shown)
    np.testing.assert_allclose(g.field()[:, 3:], sections, atol=1e-12)
    print("Sparse path tips and rolled, tapered hairpin survive refit.")


def rail_patches():
    """Move the selection boundary across rings of the same rounded branch."""
    from .cage_candidate_probe import rail_shape
    from .cage_probe import branch_mesh

    points, quads, _ = branch_mesh(*rail_shape(), 0.105)
    triangles = np.vstack((quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]))
    pairs = np.stack((quads, np.roll(quads, 1, axis=1)), axis=2).reshape(-1, 2)
    edges = np.unique(np.sort(pairs, axis=1), axis=0)

    def selection(mask):
        index = mask.cumsum() - 1
        x = points[mask]
        return SimpleNamespace(
            V0=x, Vs=x, sel=np.ones(len(x), bool), near=np.arange(len(x)),
            Fs=index[triangles[mask[triangles].all(1)]],
            Es=index[edges[mask[edges].all(1)]],
        )

    for height in (-.49, -.60, -.67, -.71, -.75, -.79, -.83, -.87, -.94, -1.05):
        below = points[:, 2] < height
        branch = selection(below)
        with np.testing.assert_raises(ValueError):
            Sheet(branch)
        curve = Curve(branch)
        assert 3 <= len(curve.C) <= 5 and np.ptp(curve.C, axis=0).max() < 2.5
        # The whole path should follow the nearly straight limb. Check
        # between the dots as a noisy fit can hide sharp curls there.
        chord = np.linalg.norm(curve.C[0] - curve.C[-1])
        assert curve.guide.L < 1.01 * chord
        side = Sheet(selection(below & (points[:, 1] < .12)))
        assert np.ptp(side.C, axis=0).max() < 2.5
    # A steep cut across a junction can leave just one vertex at
    # the last station, far beyond the preceding cluster of samples.
    x, y, z = points.T
    slope = .55 * ((x + 1.13) * np.cos(np.pi / 3) + y * np.sin(np.pi / 3))
    oblique = selection((z < -.6 + slope) & (x < -.5) & (x > -1.85))
    curve = Curve(oblique)
    assert 2 < curve.guide.L < 3.2
    assert np.ptp(curve.guide.P, axis=0).max() < 2.8
    print("Rounded branch and side patch keep distinct, bounded guides at ten heights.")


def session_history():
    """The input mesh and a caller's evaluation buffer can both be reused."""
    from form_warp.core.session import Session
    from form_warp.core.history import History

    points, faces = falloff.grid(n=17, jitter=0)
    base = points.copy()
    s = Session(points, probe.edges_of(faces), faces, np.ones(len(points), bool))
    points.fill(33.)
    np.testing.assert_array_equal(s.baseline, base)
    history = History(s)
    selected = np.zeros(len(s.guide.C), bool)
    history.begin(s, selected, False)
    s.guide.C[len(selected) // 2, 2] += .7
    output = s.positions()
    lifted = output.copy()
    assert np.max(abs(lifted - base)) > .6
    s.shown = s.prepare(output)
    history.finish(s)
    output.fill(-17.)
    np.testing.assert_array_equal(s.shown, lifted)
    history.travel(s, selected, False, False)
    np.testing.assert_array_equal(s.shown, base)
    history.travel(s, selected, False, True)
    np.testing.assert_array_equal(s.shown, lifted)
    for invalid in (np.inf, np.nan, 1e50):
        output[-1, 1] = invalid
        with np.testing.assert_raises(ValueError):
            s.prepare(output)
        np.testing.assert_array_equal(s.shown, lifted)
    print("Local Undo and Redo preserve exact meshes across buffer reuse and invalid input.")


def layout_history():
    """After changing the layout, undo and redo must restore editable guides."""
    from form_warp.core.history import History
    from form_warp.core.session import Session

    panel_mesh = falloff.grid(n=17, jitter=0)
    tube_mesh = probe.tube("s")[:2]
    for (points, faces), cage in ((panel_mesh, False), (panel_mesh, True), (tube_mesh, True)):
        s = Session(points, probe.edges_of(faces), faces, np.ones(len(points), bool), cage)
        history = History(s)
        s.guide.C[0, 2] += .25
        before = s.shown = s.prepare(s.positions())
        original = s.guide.C.copy()
        selected = np.zeros(len(original), bool)
        history.begin(s, selected, False)
        s.guide.resize(1, False)
        assert len(s.guide.C) > len(original)
        s.guide.C[len(s.guide.C) // 2, 0] -= .35
        after = s.shown = s.prepare(s.positions())
        assert np.max(abs(after - before)) > .01
        history.finish(s)

        for redo, expected in ((False, before), (True, after), (False, before)):
            selected, _ = history.travel(s, np.zeros(len(s.guide.C), bool), False, redo)
            np.testing.assert_array_equal(s.positions(), expected)
        np.testing.assert_array_equal(s.guide.C, original)
        history.begin(s, selected, False)
        s.guide.C[0, 2] -= .25
        s.shown = s.prepare(s.positions())
        np.testing.assert_allclose(s.shown, points, atol=1e-12, rtol=0)
        history.finish(s)
        assert history.travel(s, selected, False, True) is None


def collapsed_sheet():
    """Passing through zero scale must not inject invalid mesh coordinates."""
    g = panel()
    before = {k: getattr(g, k).copy() for k in g.EDITS}
    g.C.fill(0.)
    g.transform_all(before, np.diag([0., 0., 0., 1.]))
    with np.errstate(divide="raise", invalid="raise"):
        moved = g.positions(np.ones(len(g.s.V0)), 0.)
    np.testing.assert_allclose(moved, 0., atol=1e-10)
    g.C = before["C"]
    g.transform_all(before, np.eye(4))
    np.testing.assert_array_equal(g.positions(np.ones(len(g.s.V0)), 0.), g.s.V0)


def half_turn():
    """A half-weight turn preserves both radius and the component along the axis."""
    axis = np.array([2., -1., 1.]) / np.sqrt(6.)
    R = 2 * np.outer(axis, axis) - np.eye(3)
    x = np.eye(3)
    result = falloff.turned(np.broadcast_to(R, (3, 3, 3)), np.array([.5, 1., .5]), x)
    np.testing.assert_allclose(result[1], R @ x[1], atol=1e-10)
    np.testing.assert_allclose(np.linalg.norm(result, axis=1), 1., atol=1e-10)
    np.testing.assert_allclose(result @ axis, x @ axis, atol=1e-10)


def curve_crown():
    """Tighten an arch, then check Relax, a cut and a straight segment."""
    from form_warp.core.session import Session

    x = np.linspace(-2, 2, 121)
    points = np.column_stack((x, np.zeros((len(x), 2))))
    edges = np.column_stack((np.arange(120), np.arange(120)+1))
    s = Session(points, edges, np.empty((0, 3), int), np.ones(len(x), bool))
    g = s.guide
    g.C[1, 2] = 1
    g.twist[1], g.scale[1] = .6, 1.2
    plain = g.field()
    at = np.array([150, 450])
    for amount, height in ((1, .8125), (-1, .6025), (-2, 6/11)):
        g.crown[1] = amount
        line = g.field()
        np.testing.assert_allclose(line[at, 2], height, atol=.002)
        np.testing.assert_array_equal(line[g.ids], plain[g.ids])
        np.testing.assert_array_equal(line[:, 3:], plain[:, 3:])
    before = {k: getattr(g, k).copy() for k in g.EDITS}
    g.relax(before, 1)
    np.testing.assert_allclose(g.field(), plain, atol=1e-10)
    g.relax(before, 0)
    np.testing.assert_array_equal(g.field(), line)
    g.insert(180)
    np.testing.assert_allclose(g.field(), line, atol=1e-10)
    g.reset()
    g.crown[1] = 1
    np.testing.assert_allclose(g.field()[:, :3], g.guide.P, atol=1e-10)
    print("Curve Crown changes only shoulders, even on an uneven guide.")


def reopened_arch():
    """Restart on a partial double arch. Sparse controls should sit on the form."""
    from form_warp.core.session import Session

    n = 65
    t = np.linspace(-1, 1, n)
    x, y = np.meshgrid(t, t, indexing="ij")
    profile = 1 - 1.5*t**2 + .5*abs(t)**3
    z = .75*profile[:, None] + .2*profile[None, :]
    p = np.column_stack((x.ravel(), y.ravel(), z.ravel()))
    q = sheet_probe.fixture("quad", n, n)[-1]
    edges, _ = sheet_probe.topology(q, len(p))
    tri = sheet_probe.triangles(q, np.arange(len(q)) % 2 == 0)
    mask = (np.maximum(abs(x), abs(y)) <= .875).ravel()
    g = Session(p, edges, tri, mask).guide
    assert isinstance(g, Sheet) and g.counts == [3, 3]
    for points in (g.C, g.lines().reshape(-1, 3)):
        u, v = abs(points[:, :2]).T
        ideal = .75*(1-1.5*u**2+.5*u**3) + .2*(1-1.5*v**2+.5*v**3)
        error = np.max(abs(points[:, 2]-ideal))
        assert error < .003, error
    print("Restarted double arch follows both profiles at the handles and between them.")


def conform_reach():
    """A flare just outside a clean selection should ease in over the whole band."""
    from form_warp.core.influence import prepare_reach
    from form_warp.core.session import Session

    p, _, _, _, q = sheet_probe.fixture("quad", 65, 65)
    edges, _ = sheet_probe.topology(q, len(p))
    tri = sheet_probe.triangles(q, np.arange(len(q)) % 2 == 0)
    gap = np.max(abs(p[:, :2]), axis=1) - .25
    p[:, 2] = .4 * np.maximum(gap, 0)
    s = Session(p, edges, tri, gap <= 0)
    assert isinstance(s.guide, Sheet)
    for detail in (True, False):
        s.guide.detail = detail
        for amount in (0., .5, 1.):
            s.conform, s.reach = amount, .22
            expected = p.copy()
            expected[:, 2] *= 1 - amount * s.weights()
            result = s.positions()
            np.testing.assert_allclose(result, expected, atol=1e-9)
            np.testing.assert_allclose(prepare_reach(s)(s.weights()), result, atol=1e-9)
            np.testing.assert_array_equal(result[s.dist >= s.reach], p[s.dist >= s.reach])

    # The end of a flat patch can turn down into a vertical wall.
    p[:, :2] = np.clip(p[:, :2], -.25, .25)
    wall = Session(p, edges, tri, gap <= 0)
    wall.reach, wall.conform = 1., 1.
    np.testing.assert_allclose(wall.positions(), p, atol=1e-9)

    p, faces, truth = probe.tube("straight", nu=121, nv=24, jitter=0)
    gap = abs(p[:, 0] - 3) - 1.5
    p[:, 1:] *= 1 + .3 * np.maximum(gap, 0)[:, None]
    # Use the actual quad edges to keep the fitted axis exactly centered.
    rings = np.arange(len(p)).reshape(-1, 24)
    edges = np.vstack((np.column_stack((rings[:-1].ravel(), rings[1:].ravel())),
                       np.column_stack((rings.ravel(), np.roll(rings, 1, axis=1).ravel()))))
    s = Session(p, edges, faces, gap <= 1e-10)
    assert isinstance(s.guide, Curve)
    s.reach, s.conform = 1., 1.
    for detail in (True, False):
        s.guide.detail = detail
        result = s.positions()
        radius = np.linalg.norm(result[:, 1:], axis=1)
        expected = truth["r"] * (1 + .3 * np.maximum(gap, 0) * (1 - s.weights()))
        np.testing.assert_allclose(radius, expected, atol=1e-10)
        np.testing.assert_array_equal(result[s.dist >= s.reach], p[s.dist >= s.reach])
    cap = gap > 1e-10
    p[cap, 0] = np.clip(p[cap, 0], 1.5, 4.5)
    p[cap, 1:] = truth["clean"][cap, 1:] * (1 - gap[cap, None] / 1.5)
    s = Session(p, edges, faces, ~cap)
    s.reach, s.conform = 1., 1.
    np.testing.assert_allclose(s.positions(), p, atol=1e-9)
    print("Conform carries Sheet and Curve profiles through Reach with an exact cutoff.")


def smooth_reflection():
    """Full Smooth removes corrugation and interpolates a continuous arch."""
    from form_warp.core.session import Session

    n = 65
    p, uv, _, _, q = sheet_probe.fixture("quad", n, n)
    u, v = uv.T
    p[:, 2] = .25*np.sin(np.pi*u) + .06*np.sin(np.pi*v) + .012*np.sin(8*np.pi*u)*np.cos(6*np.pi*v)
    edges, _ = sheet_probe.topology(q, len(p))
    tri = sheet_probe.triangles(q, np.arange(len(q)) % 2 == 0)
    s = Session(p, edges, tri, np.ones(len(p), bool))
    g = s.guide
    assert g.counts == [3, 3]
    g.detail = False
    s.conform = 1.
    g.C[4, 2] += .04
    clean = s.positions()
    # At each rail the analytic natural cubic is fixed by three visible
    # heights. Test the whole patch against the two crossing profiles.
    t = abs(np.linspace(-1, 1, n))
    mid = 1 - 1.5*t**2 + .5*t**3
    b = np.column_stack(((1-mid-np.linspace(-1, 1, n))/2, mid, (1-mid+np.linspace(-1, 1, n))/2))
    z = clean[:, 2].reshape(n, n)
    expect = b @ z[::32, ::32] @ b.T
    error = np.max(abs(z-expect))
    assert error < 1e-8, error
    np.testing.assert_allclose(g.lines()[1, 16], clean[len(clean)//2], atol=1e-9)
    g.cut(0, 0, g.cut_values(0, 0, 1))
    np.testing.assert_allclose(s.positions(), clean, atol=1e-10)
    # Refit keeps the current view exact. The next deliberate increase to
    # full Smooth must be able to discard its remaining surface deviations.
    s.conform = 0.
    s.shown = s.prepare(s.positions())
    s.refit()
    np.testing.assert_array_equal(s.positions(), s.shown)
    s.conform = 1.
    conformed = s.positions()
    np.testing.assert_allclose(conformed, s.guide.patch_positions(1.), atol=1e-10)
    # Reopen only the middle of the rippled arch. Compare the two
    # face normals on either side of each rim, including a new lift.
    mask = np.maximum(abs(u - .5), abs(v - .5)) <= .25
    s = Session(p, edges, tri, mask)
    s.conform, s.reach = 1., .32
    s.guide.C[4, 2] += .04
    for detail in (True, False):
        s.guide.detail = detail
        patch = s.positions().reshape(n, n, 3)
        for grid in (patch, patch.transpose(1, 0, 2)):
            for i in (16, 48):
                across = grid[i, 17:49] - grid[i, 15:47]
                normals = np.cross(across, np.diff(grid[i-1:i+2, 16:48], axis=0))
                normals /= np.linalg.norm(normals, axis=2, keepdims=True)
                jump = np.linalg.norm(normals[0] - normals[1], axis=1).max()
                angle = np.degrees(2 * np.arcsin(jump / 2))
                assert angle < (6. if detail else 1.), angle
    print("Smooth Conform follows the two cubic profiles through the controls.")


def harmonic_sheet():
    """Rim stations and harmonic balance survive reindexing and irregular wiring."""
    m, n = 73, 49
    p, uv, _, _, q = sheet_probe.fixture("quad", m, n)
    edges, rim = sheet_probe.topology(q, len(p))
    ids = np.random.default_rng(54).permutation(len(p))
    corners = np.array([0, m - 1, m + n - 2, 2 * m + n - 3])
    sides = sheet_probe.sides(ids[rim], corners)
    edges = ids[edges[::-1, ::-1]]
    xy, _ = sheet_probe.stations(edges, len(p), sides, "perimeter")
    np.testing.assert_allclose(xy[ids], uv, atol=1e-9)

    # Replace an interior edge with a diagonal, keeping rim, vertex count
    # and edge count unchanged. The solution must follow the actual mesh.
    a = ids[len(p) // 2]
    k = np.flatnonzero((edges == a).any(1))[0]
    edges[k] = a, ids[len(p) // 2 + n + 1]
    changed, _ = sheet_probe.stations(edges, len(p), sides, "perimeter")
    np.testing.assert_allclose(changed[ids[rim]], uv[rim], atol=1e-10)
    assert np.max(abs(changed - xy)) > .001
    balance = np.zeros_like(changed)
    i, j = edges.T
    np.add.at(balance, i, changed[j] - changed[i])
    np.add.at(balance, j, changed[i] - changed[j])
    balance[ids[rim]] = 0
    np.testing.assert_allclose(balance, 0, atol=1e-9)


def outward_sheet():
    """Expanding Reach after cuts and a slide must carry the original bend."""
    from form_warp.core.history import View
    from form_warp.core.session import Session

    p, _, _, _, quads = sheet_probe.fixture("quad", 119, 113)
    edges, _ = sheet_probe.topology(quads, len(p))
    tris = sheet_probe.triangles(quads, np.arange(len(quads)) % 2 == 0)
    p[:, 2] = .07 * np.sin(6 * p[:, 0]) + .15 * p[:, 1] ** 2
    s = Session(p, edges, tris, np.max(abs(p[:, :2]), axis=1) < .18)
    g = s.guide
    g.C[4] += [.02, -.01, .05]
    g.crown[1, 1] = [-1.5, .2]
    s.reach, s.conform = .65, .4
    broad = s.positions()
    s.reach = .04
    g.slide_point(4, 0, .05)
    g.resize(1, False)
    narrow = s.positions()
    np.testing.assert_array_equal(narrow[s.dist >= s.reach], p[s.dist >= s.reach])
    s.reach = .65
    np.testing.assert_allclose(s.positions(), broad, atol=1e-10, rtol=0)
    g.C[-2, 2] += .04
    changed = s.positions()
    previous = View(s)
    g.slide_loop(1, 1, .25)
    np.testing.assert_allclose(s.positions(), changed, atol=1e-10, rtol=0)
    previous.activate(s)
    np.testing.assert_allclose(s.positions(), changed, atol=1e-10, rtol=0)


def dense_sheet():
    """Perpendicular arches remain independent across a dense quad panel."""
    nu, nv = 73, 65
    v, _, _, _, quads = sheet_probe.fixture("quad", nu, nv)
    edges, _ = sheet_probe.topology(quads, len(v))
    triangles = sheet_probe.triangles(quads, np.arange(len(quads)) % 2 == 0)
    g = Sheet(SimpleNamespace(
        V0=v, Vs=v, Fs=triangles, Es=edges, sel=np.ones(len(v), bool), near=np.arange(len(v))
    ))
    assert g.counts == [3, 3]
    g.C[[3, 4, 5], 2] += .4
    g.C[[1, 4, 7], 2] += .12
    plain = g.patch_positions(0)
    g.crown[1, :, 0] = .8
    g.crown[:, 1, 1] = -.4
    z = g.patch_positions(0)[:, 2].reshape(nu, nv)
    np.testing.assert_allclose(sorted([z[nu // 2, 0], z[0, nv // 2]]), [.12, .4], atol=1e-8)
    np.testing.assert_allclose(z, z[:, :1] + z[:1, :], atol=1e-8, rtol=0)

    g.crown.fill(0)
    np.testing.assert_allclose(g.patch_positions(0), plain, atol=1e-11, rtol=0)

    # A long narrow band has many samples but too few transverse rows to
    # determine the full fine-height surface. Preserve its linear taper.
    u, v = np.meshgrid(np.linspace(0, 1, 257), [0., .5, 1.])
    uv = np.column_stack((u.ravel(), v.ravel()))
    height = uv @ [.12, -.35]
    np.testing.assert_allclose(sheet_probe.smooth_height(uv, height), height, atol=1e-10)
    print("Dense crossed arches and a narrow tapered band retain their profiles.")


def dense_curve():
    # A long path used to exhaust the solver budget and bunch up at the ends.
    n = 5001
    v = probe.centerline("s", n)
    edges = np.column_stack((np.arange(n - 1), np.arange(1, n)))
    g = Curve(SimpleNamespace(
        V0=v, Vs=v, Fs=None, Es=edges, sel=np.ones(n, bool), near=np.arange(n)
    ))
    assert np.linalg.norm(g.lines()[0] - probe.centerline("s"), axis=1).max() < .11

    # Reverse the orientation hint. Even on adjacent arms, each vertex
    # must stay near its own station along the bend.
    v, f, truth = probe.tube("hairpin", nu=161, nv=32, r=.25, jitter=.15)
    edges = probe.edges_of(f)
    controls, _, sig = probe.infer(v, edges, f, first=len(v) - 1)
    assert np.max(abs(sig - (1 - truth["u"]))) < .04
    # Choosing the same control count explicitly must give the same fit.
    explicit, _, stations = probe.infer(v, edges, f, controls=len(controls), first=len(v) - 1)
    np.testing.assert_allclose(controls, explicit, atol=1e-10, rtol=0)
    np.testing.assert_allclose(sig, stations, atol=1e-10, rtol=0)

    # On each ring, an evenly sampled six-lobed detail is orthogonal
    # to the simple profile. Vary the ring weights and taper along it.
    sig = np.repeat(np.linspace(0, 1, 61), 32)
    phi = np.tile(np.arange(32) * (2 * np.pi / 32), 61)
    smooth = .3 + .1 * sig + .04 * np.sin(2 * phi)
    radius = smooth + .02 * np.cos(6 * phi)
    bound = dict(sig=sig, a=radius * np.cos(phi), b=radius * np.sin(phi))
    for settings, expected in (((6, 2), smooth), ((16, 6), radius)):
        fitted = probe.ideal_radius(bound, 1 + sig, *settings)
        np.testing.assert_allclose(fitted, expected, atol=1e-10, rtol=0)
    print("Dense paths, hairpin stations and both Conform profiles verified.")


def whole_curve():
    """Changing the pose of all handles carries even an already edited profile."""
    v, f, _ = probe.tube("s", nu=51, nv=16, ellipse=0.24)
    g = Curve(
        SimpleNamespace(
            V0=v,
            Vs=v,
            Fs=f,
            Es=probe.edges_of(f),
            sel=np.ones(len(v), bool),
            near=np.arange(len(v)),
        )
    )
    g.C[1] += [0.11, -0.25, 0.15]
    g.twist[1], g.scale[1] = 0.42, 1.25
    weights = np.ones(len(v))
    for attached in (False, True):
        g.attached = attached
        # Include a residual from an edit in another guide.
        live = deepcopy(g)
        plain = live.positions(weights, 0.3)
        extra = plain + 0.04 * np.sin(plain * 3)
        binding = carry_surface(live, plain, extra, weights, 0.3)
        for degrees in (90, 179.99, 180, 180.01, 270):
            t = np.deg2rad(degrees)
            linear = np.array(
                [[1.0, 0, 0], [0, np.cos(t), -np.sin(t)], [0, np.sin(t), np.cos(t)]]
            )
            if degrees == 270:
                linear = np.diag([0.65, 1.35, 0.82]) @ linear
            for source, link in ((g, None), (live, binding)):
                trial = deepcopy(source)
                c = trial.C.mean(0)
                transform = np.eye(4)
                transform[:3, :3], transform[:3, 3] = linear, c - linear @ c

                def apply(points):
                    return (points - c) @ linear.T + c

                trial.C = apply(trial.C)
                trial.transform_all(vars(source), transform)
                if link is None:
                    expected = apply(source.positions(weights, 0.3))
                    result = trial.positions(weights, 0.3)
                else:
                    expected = apply(extra)
                    result = link.positions(trial, weights, 0.3)
                np.testing.assert_allclose(result, expected, atol=1e-9)
                np.testing.assert_allclose(
                    trial.lines(), apply(source.lines()), atol=1e-9
                )
    # Follow a single drag across the half-turn seam. Partial influence
    # should interpolate along the same arc on both sides of the seam.
    trial = deepcopy(g)
    partial = np.linspace(0, 1, len(v))
    last = None
    for angle in np.deg2rad([179.99, 180, 180.01]):
        matrix = np.eye(4)
        matrix[:2, :2] = [
            [np.cos(angle), -np.sin(angle)],
            [np.sin(angle), np.cos(angle)],
        ]
        trial.C = g.C @ matrix[:3, :3].T
        trial.transform_all(vars(g), matrix)
        shown = trial.positions(partial, 0)
        np.testing.assert_array_equal(shown[0], v[0])
        if last is not None:
            assert np.linalg.norm(shown - last, axis=1).max() < 0.002
        last = shown
    print(
        "Whole-curve rotation and scale carry the edited mesh and its attached detail."
    )


def hover_timing():
    """Sample visible intensities on a deterministic clock, independent of frame rate."""
    from form_warp.core.influence import Hover

    preview = Hover()
    calls = []

    def field(ids):
        calls.append(ids)
        return np.array([1., 0.] if 0 in ids else [0., 1.])

    def sample(t):
        preview.tick(t, field)
        return preview.field(t)

    xy = np.zeros(2)
    preview.point(0., 2, (2,), xy, 4)
    preview.point(.080, 0, (0, 1), xy, 4)
    assert sample(.199) is None and not calls
    first = sample(.245)[0]
    assert 0 < first < .03
    assert .25 < sample(.65)[0] < .85
    np.testing.assert_allclose(sample(1.10), [1, 0])
    preview.point(1.11, 1, (0, 1), xy+20, 4)
    np.testing.assert_allclose(sample(1.15), [1, 0])
    assert calls == [(0, 1)]
    preview.point(1.20, 2, (2,), xy, 4)
    assert sample(1.284)[1] == 0.
    both = sample(1.34)
    assert np.all((both > 0) & (both < 1))
    np.testing.assert_allclose(sample(1.71), [0, 1])
    assert not preview.animating(1.71)
    preview.point(1.75, None, None, xy, 4)
    assert 0 < sample(1.92)[1] < 1
    assert sample(2.03) is None and not preview.animating(2.03)
    print("Hover waits for intent, holds the selection, overlaps its neighbor and comes to rest.")


if __name__ == "__main__":
    hover_timing()
    spacing()
    edits()
    single_points()
    patch_relax()
    live_guides()
    refits()
    refit_path_and_hairpin()
    rail_patches()
    whole_curve()
    dense_curve()
    dense_sheet()
    harmonic_sheet()
    outward_sheet()
    curve_crown()
    reopened_arch()
    conform_reach()
    smooth_reflection()
    session_history()
    layout_history()
    collapsed_sheet()
    half_turn()
