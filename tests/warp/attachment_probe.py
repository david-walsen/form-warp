"""Throwaway experiment. Should details follow a control or keep their fraction of total length?

Run .venv/bin/python -m tests.warp.attachment_probe from the repo root.
Assume an ideal inferred guide so the experiment isolates attachment from inference.
Compare the actual Curve evaluator with the same evaluator sampling the edited
curve at the original material stations. A third variant also shortens tangents
between unequal spans. The fixture starts straight with uniform spacing, where
all three rest curves coincide. The later checks use the production evaluator.
"""
import numpy as np

from . import falloff
from . import probe


def balanced_curve(c):
    """Cubic Hermite with a smaller shared tangent where span lengths differ."""
    d = np.diff(c, axis=0)
    a, b = np.linalg.norm(d[:-1], axis=1), np.linalg.norm(d[1:], axis=1)
    balance = 4 * a * b / (a + b)**2
    m = np.vstack([d[0], (d[:-1] + d[1:]) * balance[:, None] / 2, d[-1]])
    u = np.linspace(0, len(d), probe.Guide.M)
    i = np.minimum(u.astype(int), len(d) - 1)
    t = (u - i)[:, None]
    return (c[i] + (3 - 2*t)*t**2*d[i] + t*(1-t)**2*m[i] - (1-t)*t**2*m[i+1])


def evaluate(controls, moved, x, stations, mode):
    base = probe.Guide.through(controls)
    edit = probe.edited(base, moved)
    if mode == "balanced":
        edit = probe.Guide(balanced_curve(moved), seed=(base.T[0], base.N[0]))
    if mode != "current":
        # Both guides use the same uniform spline parameter samples. Address
        # the edited samples by *rest* arc length, preserving their correspondence.
        edit.sig = base.sig
    return falloff.follow(base, edit, x, stations, np.ones(len(x)))


def experiment(n, index, delta, radius=0.3):
    controls = np.zeros((n, 3))
    controls[:, 0] = np.linspace(0, 6, n)
    moved = controls.copy()
    moved[index] += delta
    x, _, truth = probe.tube("straight", r=radius, nu=121, nv=24, jitter=0)
    for mode in ("current", "attached", "balanced"):
        y = evaluate(controls, moved, x, truth["u"], mode)
        rings = y.reshape(121, 24, 3)
        centers = rings.mean(axis=1)
        stretch = np.linalg.norm(np.diff(rings, axis=0), axis=2) / 0.05
        print(mode,
              "middle ring dx", round(float(centers[60, 0] - 3), 5),
              "first quarter max motion", round(float(np.linalg.norm((y-x)[:31*24], axis=1).max()), 5),
              "axial edge ratios", np.round([stretch.min(), stretch.max()], 3),
              "reversed x intervals", int((np.diff(centers[:, 0]) < 0).sum()))
        yield centers


def handle_checks():
    """Exercise the actual 0.0.8 controls and mesh on a straight sleeve."""
    from types import SimpleNamespace
    from form_warp.core.curve_handles import Curve

    x, f, _ = probe.tube("straight", r=.3, nu=121, nv=24, jitter=0)
    # Real ring and longitudinal edges of the quad sleeve.
    grid = np.arange(len(x)).reshape(121, 24)
    edges = np.vstack((np.column_stack((grid.ravel(), np.roll(grid, 1, axis=1).ravel())),
                       np.column_stack((grid[:-1].ravel(), grid[1:].ravel()))))
    g = Curve(SimpleNamespace(V0=x, Vs=x, Fs=f, Es=edges, near=np.arange(len(x)), sel=np.ones(len(x), bool)))
    w = np.ones(len(x))
    initial = {k: getattr(g, k).copy() for k in g.EDITS}
    g.C[1, 0] += 1
    smooth = g.positions(w, 0)
    g.attached = True
    attached = g.positions(w, 0)
    dx = (attached - x).reshape(121, 24, 3)[60, :, 0].mean()
    print("0.0.8 smooth max motion, attached middle ring dx", np.abs(smooth-x).max(), dx)
    assert np.abs(smooth-x).max() < 1e-6 and .97 < dx <= 1
    g.C[1, 0] += 1.6
    g.guard(initial)
    edited = g.positions(w, 0).reshape(121, 24, 3)
    stretch = np.diff(edited[:, :, 0], axis=0) / .05
    print("guarded 2.6 slide, minimum axial edge ratio", stretch.min())
    assert stretch.min() > .12

    g.reset()
    g.twist[0] = np.pi
    y = g.positions(w, 0).reshape(121, 24, 3)
    untouched = slice(68, None) if g.C[0, 0] < 3 else slice(0, 53)
    leak = np.abs(y[untouched] - x.reshape(y.shape)[untouched]).max()
    print("twist beyond the stationary handle", leak)
    assert leak < 1e-6

    g.reset()
    k = g.insert(276)
    g.C[k, 2] += .02
    y = g.positions(w, 0)
    dz = np.abs((y-x).reshape(121, 24, 3)[:, :, 2].mean(1))
    print("bend from a 0.02 pull beside another handle", dz.max())
    assert .01 < dz.max() < .023


def relax_checks():
    """Removing a nearby temporary handle leaves a ripple on a broad bow."""
    from types import SimpleNamespace
    from form_warp.core.curve_handles import Curve

    for name in ("straight", "arc", "s", "hairpin"):
        x, f, _ = probe.tube(name, nu=85, nv=20, r=.23, jitter=.12)
        g = Curve(SimpleNamespace(V0=x, Vs=x, Es=probe.edges_of(f), Fs=f,
                                  near=np.arange(len(x)), sel=np.ones(len(x), bool)))

        def snapshot():
            return {k: getattr(g, k).copy() for k in g.EDITS}

        g.relax(snapshot(), 1)
        assert np.max(abs(g.field()[:, :3] - g.guide.P)) < 1e-9
        g.C[1, 2] += .72
        g.scale[1] = 1.15
        g.twist[1] = 1.7
        k = g.insert(275)
        g.C[k, 2] += .16
        g.remove([k])
        before = snapshot()
        start = g.field()

        def sharpness(y):
            displacement = y[:, :3] - g.guide.P
            slope = np.diff(displacement, axis=0) / np.diff(g.guide.sig)[:, None]
            return np.linalg.norm(np.diff(slope, axis=0), axis=1).max()

        g.relax(before, .5)
        after = g.field()
        print(name, "peak slope change before/after Relax", sharpness(start), sharpness(after))
        assert sharpness(after) < .2 * sharpness(start)
        assert np.array_equal(start[:, 3:], after[:, 3:])
        assert np.array_equal(start[g.ids], after[g.ids])
        g.relax(before, 0)
        assert np.array_equal(g.field(), start)
        g.relax(before, 1)
        once = g.field()
        g.relax(snapshot(), 1)
        drift = np.max(abs(g.field() - once))
        print(name, "second full Relax changes the guide by", drift)
        assert drift < 1e-10
        assert np.array_equal(start[:, 3:], once[:, 3:])
        assert np.array_equal(start[g.ids], once[g.ids])


def drag_checks():
    """Reach, Hold and Conform edits during a bend match a fresh evaluation."""
    from copy import copy
    from types import SimpleNamespace
    from form_warp.core.curve_handles import Curve

    x, f, _ = probe.tube("s", nu=71, nv=24, noise=.025, ellipse=.22)
    rest = Curve(SimpleNamespace(V0=x, Vs=x, Fs=f, Es=probe.edges_of(f),
                                 sel=np.ones(len(x), bool), near=np.arange(len(x))))
    g = copy(rest)
    g.C, g.twist = rest.C.copy(), rest.twist.copy()
    w = np.ones(len(x))
    for i, (conform, detail, weight) in enumerate((
        (0., False, 1.), (0., False, .7), (0., False, 0.),
        (.5, False, .8), (.5, False, .4), (.5, True, .4),
        (.8, True, .4), (.8, True, .4), (0., True, 1.),
    )):
        w[::3] = weight
        g.detail = detail
        g.C[1] = rest.C0[1] + [.03 * i, .25, .12]
        g.twist[1] = .15 * i
        fresh = copy(rest)
        fresh.C, fresh.twist, fresh.detail = g.C.copy(), g.twist.copy(), detail
        moved = g.positions(w, conform)
        np.testing.assert_allclose(moved, fresh.positions(w, conform), rtol=0, atol=1e-11)
        np.testing.assert_array_equal(moved[w == 0], x[w == 0])


def twist_checks():
    """Opposite points stay centered and turn in the section plane, even in a bend."""
    for name in ("arc", "s", "hairpin"):
        base = probe.Guide(probe.centerline(name))
        s = np.linspace(0, 1, 151)
        p, n, b, _, _ = base.at(s)
        x = np.vstack((p + .32*n, p - .32*n))
        for turns in (.25, .5, 1.25):
            rolled = probe.Guide(base.P, np.full(len(base.P), 2*np.pi*turns),
                                 seed=(base.T[0], base.N[0]))
            moved = falloff.follow(base, rolled, x, np.tile(s, 2), np.ones(len(x)))
            expected = -n if turns == .5 else b
            error = abs(moved - np.vstack((p + .32*expected, p - .32*expected))).max()
            print(name, turns, "turns, max point error", error)
            assert error < 1e-4


if __name__ == "__main__":
    for case in ((3, 1, [1, 0, 0]), (5, -1, [0, 2, 0]), (3, 1, [2.6, 0, 0])):
        print("controls, moved index, delta", case)
        list(experiment(*case))
    handle_checks()
    relax_checks()
    twist_checks()
    drag_checks()
