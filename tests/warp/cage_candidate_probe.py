"""Reproduce the offline cage comparison with known endpoints and no Blender.

Run .venv/bin/python -m tests.warp.cage_candidate_probe
"""

from types import SimpleNamespace
import numpy as np
from . import probe
from form_warp.core.cage_candidates import _prominence, compare, discover, fit_cage
from form_warp.core.falloff import surface_distances
from form_warp.core.cage_handles import Cage, Sections
from form_warp.core.cage_relax import relax_steps
from .cage_probe import branch_mesh, hand_mesh


def rail_shape():
    return (
        [
            [-3.5, 0, 0],
            [-1, 0, 0],
            [1, 0, 0.1],
            [3.35, 0, 0.1],
            [-1.35, 0.15, -2.5],
            [1.2, 0.3, 1.3],
        ],
        [(0, 1), (1, 2), (2, 3), (1, 4), (2, 5)],
        [0.4, 0.44, 0.44, 0.38, 0.28, 0.27],
    )


def samples():
    # Lengths, radii and true endpoints come from the analytic shape,
    # independently of anything discovered on the sampled surface.
    rail = rail_shape()
    peg = (
        [[-4, 0, 0], [0, 0, 0], [3, 0, 0], [0.15, 0.08, 1.3]],
        [(0, 1), (1, 2), (1, 3)],
        [0.42, 0.49, 0.41, 0.245],
    )
    cross = (peg[0] + [[-0.3, 0, -2.35]], peg[1] + [(1, 4)], peg[2] + [0.325])
    rotation = np.linalg.qr(np.random.default_rng(121).normal(size=(3, 3)))[0]
    for name, (p, links, radii) in zip(("rail", "peg", "cross"), (rail, peg, cross)):
        for step in (0.08, 0.095, 0.12, 0.135):
            for pose in (np.eye(3), rotation):
                yield name, branch_mesh(np.asarray(p) @ pose, links, radii, step)


def mesh_sample(p, q):
    edges = np.stack((q, np.roll(q, 1, axis=1)), axis=2).reshape(-1, 2)
    return SimpleNamespace(
        V0=p,
        Vs=p,
        Es=np.unique(np.sort(edges, axis=1), axis=0),
        Fs=np.vstack((q[:, [0, 1, 2]], q[:, [0, 2, 3]])),
        chosen=np.arange(len(p)),
        sel=np.ones(len(p), bool),
        size=np.ptp(p, axis=0).max(),
    )


def independent(g, tips):
    ends = np.array([x.ravel() for x in g.end_grids()])
    if len(ends) != len(tips):
        return False
    distance = np.linalg.norm(tips[:, None] - g.C0[ends].mean(1), axis=2)
    nearest = distance.argmin(1)
    if len(np.unique(nearest)) != len(tips) or distance.min(1).max() > 0.1:
        return False
    vertices = np.linalg.norm(tips[:, None] - g.s.Vs, axis=2).argmin(1)
    try:
        for i, ring in enumerate(ends[nearest]):
            g.C = g.C0.copy()
            g.C[ring, 2] += 0.25
            actual = g.displacement()[vertices, 2]
            if actual[i] < 0.225 or abs(np.delete(actual, i)).max() > 1e-8:
                return False
    finally:
        g.C = g.C0.copy()
    return True


def check_distances():
    # A warped grid offers competing paths. Include a zero-length edge
    # and an isolated vertex. Also exercise a strip and a high-valence hub.
    ids = np.arange(32 * 32).reshape(32, 32)
    grid = np.vstack(
        [
            np.stack((a.ravel(), b.ravel()), axis=1)
            for a, b in ((ids[1:], ids[:-1]), (ids[:, 1:], ids[:, :-1]))
        ]
    )
    row = ids.ravel()[1:]
    points = np.random.default_rng(832).normal(size=(ids.size + 1, 3))
    points[1] = points[0]
    for edges in (
        grid,
        np.column_stack((row, row - 1)),
        np.column_stack((row, row * 0)),
    ):
        graph = probe.graph(points, edges)
        solve = surface_distances(graph, np.median(graph[2]))
        sources = np.array([0, 4, 35, 35])
        expected = np.min([probe.distances(graph, i) for i in sources], axis=0)
        np.testing.assert_array_equal(solve(sources), expected)
        np.testing.assert_array_equal(solve(35), probe.distances(graph, 35))


def check_peaks():
    # Equal peaks meet at a saddle. The saddle meets vertex 2 first,
    # so that peak survives. A flat summit uses stable vertex order.
    edges = np.array([[1, 2], [1, 0], [1, 3]])
    graph = probe.graph(np.zeros((4, 3)), edges)
    assert _prominence(graph, np.array([5, 2, 5, 0])) == [(5, 2), (3, 0)]
    assert _prominence(graph, np.array([5, 5, 2, 0])) == [(5, 1)]


def check_surface_handles(s, guide, tips):
    """Personalize a sparse fit without inserting entire rows of controls."""
    points = s.V0
    s.E = s.Es  # This fixture selects the whole mesh.
    original = guide.C.copy()
    front = np.linalg.norm(points - [0, -0.8, -0.6], axis=1).argmin()
    back = np.linalg.norm(points - [0, 0.8, -0.6], axis=1).argmin()
    beside = np.linalg.norm(points - [0.45, -0.75, -0.6], axis=1).argmin()
    first = guide.add_surface_handle(front)
    assert guide.add_surface_handle(front) == first
    # A surface handle carries its own vertex and a broad arch around it.
    guide.C[first, 1] -= 1
    lift = -guide.displacement()[:, 1]
    np.testing.assert_allclose(lift[front], 1, atol=1e-12)
    assert 0.6 * lift[front] < lift[beside] < lift[front]
    # The open span to either side of the middle should rise with the
    # arch, even where the surface curves away from the picked point.
    flanks = [np.linalg.norm(points - [x, -0.75, -0.6], axis=1).argmin()
              for x in (-0.92, 0.92)]
    assert np.min(lift[flanks]) > 0.6 * lift[front], "palm falls away inside the span"
    np.testing.assert_array_equal(lift[back], 0)
    guide.C[:first, 1] -= 1
    np.testing.assert_allclose(guide.displacement()[:, 1], -1, atol=1e-10)
    guide.C[:] = guide.reference
    second = guide.add_surface_handle(beside)
    np.testing.assert_array_equal(guide.C[:-2], original)
    np.testing.assert_array_equal(guide.displacement(), np.zeros_like(points))

    guide.C[[first, second], 1] -= 1
    crest = -guide.displacement()[:, 1]
    between = [np.linalg.norm(points - location, axis=1).argmin()
               for location in np.linspace(points[front], points[beside], 9)]
    assert np.ptp(crest[between]) < 0.03
    np.testing.assert_allclose(crest[front], lift[front], atol=1e-6)
    guide.C[:] = guide.reference
    guide.C[first, 1] -= 0.2
    guide.C[second, 1] += 0.05
    moved = guide.displacement()
    # Each picked vertex follows its own point even when the two move
    # in opposite directions. The transition should use the whole span.
    np.testing.assert_allclose(moved[[front, beside], 1], [-.2, .05], atol=1e-12)
    rise = np.diff(moved[between, 1])
    assert rise.min() >= -1e-9 and rise.max() < .1
    np.testing.assert_allclose(points[[front, beside]] + moved[[front, beside]],
                               guide.C[-2:], atol=1e-12)
    handles = guide.C[-2:].copy()
    # Relax can soften this slope without undoing either handle placement.
    steps = relax_steps(guide, np.eye(3))
    guide.relax({"relief": None}, 1., steps)
    relaxed = guide.displacement()
    assert np.max(abs(relaxed - moved)) > 1e-4
    np.testing.assert_allclose(points[[front, beside]] + relaxed[[front, beside]],
                               handles, atol=1e-12)
    guide.relax({"relief": None}, 0., steps)
    np.testing.assert_array_equal(guide.displacement(), moved)
    np.testing.assert_array_equal(moved[back], np.zeros(3))
    ends = np.linalg.norm(points[:, None] - tips, axis=2).min(1) < 0.12
    np.testing.assert_array_equal(moved[ends], np.zeros_like(moved[ends]))
    assert np.count_nonzero(moved[:, 1] < -0.05) > 30
    np.testing.assert_allclose(guide.weights.sum(1), 1, atol=1e-10)

    # An intervening loop edit must not change either surface handle.
    guide.cut(2, 0, guide.cut_values(2, 0))
    guide.slide_loop(2, 1, 0.25)
    guide.resize(-1, index=1)
    np.testing.assert_allclose(guide.displacement(), moved, atol=1e-12)
    np.testing.assert_allclose(guide.C[-2:], handles)
    guide.remove_surface_handles(np.arange(len(guide.C)) == first)
    np.testing.assert_allclose(guide.displacement(), moved, atol=1e-12)
    np.testing.assert_allclose(guide.C[-1], handles[-1])
    box = Cage(s)
    guide.transfer_to(box)
    step = np.array([0.5, -0.25, 0.75])
    box.C += step
    box.transfer_to(guide)
    np.testing.assert_allclose(guide.C[-1], handles[-1] + step)
    np.testing.assert_allclose(guide.displacement(), moved + step, atol=1e-12)
    guide.transfer_to(box)
    box.transfer_to(guide)
    np.testing.assert_allclose(guide.C[-1], handles[-1] + step)
    guide.add_surface_handle(front)
    guide.transfer_to(box)
    box.transfer_to(guide)
    np.testing.assert_allclose(guide.C[-2], handles[-1] + step)
    np.testing.assert_allclose(guide.C[-1], points[front] + moved[front] + step)

    # Even inside the minimum arch width, touching the next vertex must
    # not pull the first handle off the mesh.
    neighbors = s.Es[(s.Es == front).any(1)].ravel()
    adjacent = neighbors[neighbors != front][0]
    third = guide.add_surface_handle(adjacent)
    guide.C[third] += [.01, .02, -.01]
    attached = [beside, front, adjacent]
    np.testing.assert_allclose((points + guide.displacement())[attached],
                               guide.C[-3:], atol=1e-12)


def check_off_center_arch():
    # The middle panel of this flat cage runs from x = -1 to +1. A dot
    # offset toward the right should reach farther toward the left rail.
    x, y = np.meshgrid(np.linspace(-3, 3, 121), np.linspace(-1, 1, 41))
    points = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
    i = np.arange(x.size).reshape(x.shape)[:-1, :-1].ravel()
    s = mesh_sample(points, i[:, None] + [0, 1, 122, 121])
    s.E = s.Es
    guide = Sections(s, None)
    vertex = np.linalg.norm(points - [.45, 0, 0], axis=1).argmin()
    handle = guide.add_surface_handle(vertex)
    guide.C[handle, 2] += 1
    z = guide.displacement()[:, 2].reshape(x.shape)[20]
    left, right = np.interp([-.3, 1.2], x[20], z)
    assert left > 0.55 * z.max() and right < 0.35 * z.max(), (left, right)
    assert np.all(np.diff(z[:70]) >= -1e-8) and np.all(np.diff(z[69:]) <= 1e-8)
    np.testing.assert_array_equal(z[np.abs(x[20]) > 2], 0)


def run():
    check_off_center_arch()
    check_peaks()
    check_distances()
    p, q, tips = branch_mesh(*rail_shape(), 0.105)
    s = mesh_sample(p, q)
    _, guide = fit_cage(s)
    assert independent(guide, tips), "short branch merged into the rail"
    _, restored = fit_cage(s, guide)
    assert independent(restored, tips), "lost a tip on returning to the cage"
    totals = {}
    for name, (points, cells, tips) in samples():
        s = mesh_sample(points, cells)
        axes, fit = Sections.infer(s)
        current = Sections(s, axes, fit=fit)
        proposed = compare(s, current)
        direct = discover(s)
        solved = direct is not None and independent(direct, tips)
        before, after = independent(current, tips), independent(proposed, tips)
        assert not before or after, f"lost an independent edit on {name}"
        assert not after or solved, f"direct fit lost a verified edit on {name}"
        totals.setdefault(name, np.zeros(4, int))[:] += [before, after, solved, 1]
    for name, (before, after, solved, n) in totals.items():
        print(
            f"{name}  default {before}/{n}  comparison {after}/{n}  direct {solved}/{n}"
        )
        assert after >= n // 2, f"too few independent ends on {name}"

    # Shortening the wrist must not take independent edits away from the fingers.
    for cut in (0.0, 0.75, 1.2):
        p, q, tips = hand_mesh()
        for cloud in (p, tips):
            cloud[:, 2] += cut * np.clip((-cloud[:, 2] - 1.1) / 1.65, 0, 1)
        direct = discover(mesh_sample(p, q))
        assert direct is not None and independent(direct, tips)
        if cut == 0:
            check_surface_handles(direct.s, direct, tips)
    print("Three wrist lengths kept independent fingertips.")

    # Negative controls. A bulge or a bend alone should not gain a branch.
    for radius in (0.25, 0.4, 0.65):
        for z in (0, 0.35, 0.7, 1.0, 1.6):
            p, q, _ = branch_mesh(
                [[-3, 0, 0], [0, 0.1, z], [3, 0, 0]],
                [(0, 1), (1, 2)],
                [radius, 0.6, radius],
                0.105,
            )
            s = mesh_sample(p, q)
            axes, fit = Sections.infer(s)
            current = Sections(s, axes, fit=fit)
            assert discover(s) is None, "spurious branch on a bent tube"
            _, ordinary = fit_cage(s)
            # The operator starts in the box when there is no fitted profile.
            expected = Cage(s) if axes is None and fit is None else current
            np.testing.assert_array_equal(ordinary.C0, expected.C0)
            np.testing.assert_array_equal(ordinary.weights, expected.weights)
            proposed = compare(s, current)
            assert len(proposed.end_grids()) == 2
            np.testing.assert_array_equal(proposed.C0, current.C0)
    print("15 unbranched shapes kept their layouts.")


if __name__ == "__main__":
    run()
