"""Independent study of mirrored moves on uneven guides. No add-on registration.

Run directly with the repository Python. Pass an optional exported Playground
boot NPZ with points, sel, edges and faces to exercise the detailed mesh too.
"""

import sys
from types import SimpleNamespace

import numpy as np

from . import probe
from form_warp.core.cage_handles import Sections, elbow, longitudinal
from form_warp.core.curve_handles import Curve, section_roll
from form_warp.core.sheet_handles import Sheet
from form_warp.core.span_handles import span_basis


def virtual_layout(knots, source):
    """Build the *motion* spline from the picked half in guide coordinates.

    Opposite-side controls still describe the original shape. They do not
    define the spacing of the mirrored stroke. The temporary stations never
    need to be inserted into the artist's layout.
    """
    u = knots[source]
    if abs(u - 0.5) < 1.0e-6:
        raise ValueError("Pick a side of the guide")
    side = knots[(knots - 0.5) * (u - 0.5) > 1.0e-6]
    center = [0.5] if np.any(np.abs(knots - 0.5) <= 1.0e-6) else []
    return np.sort(np.r_[side, center, 1 - side])


def stroke(knots, source, delta, normal, mirror=True):
    """Compare the opposite index with the same offset across the guide."""
    t = virtual_layout(knots, source) if mirror else knots
    picked = int(np.argmin(abs(t - knots[source])))
    opposite = len(t) - 1 - picked
    if picked == opposite:
        raise ValueError("No opposite control in this layout")
    changes = np.zeros((len(t), 3))
    changes[picked] = delta
    changes[opposite] = delta - 2 * (delta @ normal) * normal
    return t, changes


def sample(t, changes, x, fitted=False, limited=False):
    if limited:
        return np.column_stack([section_roll(x, t, c) for c in changes.T])
    basis = longitudinal(x, t) if fitted else span_basis(x, t)[0]
    return basis @ changes


def session(v, e, f=None, selection=None):
    sel = np.ones(len(v), bool) if selection is None else selection
    return SimpleNamespace(
        V0=v,
        Vs=v[sel],
        Es=e,
        Fs=f,
        sel=sel,
        chosen=np.flatnonzero(sel),
        size=np.ptp(v[sel], axis=0).max(),
        near=np.arange(len(v)),
    )


def roof():
    # A slightly asymmetric pre-existing arch. Triangulation alternates
    # diagonals. No vertex pairs or opposite-side lookup are used in the fit.
    x, y = np.meshgrid(
        np.linspace(-3, 3, 65), np.linspace(-1.8, 1.8, 25), indexing="ij"
    )
    v = np.stack((x, y, 0 * x), axis=2).reshape(-1, 3)
    k = np.arange(len(v)).reshape(x.shape)[:-1, :-1].ravel()
    a = np.stack((k, k + 25, k + 26, k + 1), axis=1)
    f = np.vstack((a[:, [0, 1, 2]], a[:, [2, 3, 0]]))
    g = Sheet(session(v, probe.edges_of(f), f))
    axis = g.long
    # Raise both crossing arches and leave one side deliberately lower.
    g.C[:, 2] += (
        0.64 * (1 - (g.C[:, 0] / 3) ** 2)
        + 0.22 * (1 - (g.C[:, 1] / 1.8) ** 2)
        + 0.07 * g.C[:, 0]
    )
    g.cut(axis, 1, [0.75])
    return g


def path():
    v = np.column_stack((np.linspace(-3, 3, 101), np.zeros((101, 2))))
    g = Curve(session(v, np.column_stack((np.arange(100), np.arange(1, 101)))))
    g.C[1, 2] = 0.47
    g.C[0, 2] = -0.14
    g.cut(0, 1, [449])
    return g


def boot(data=None):
    if data is None:
        # A tapered foot with a bent upper. The two sides differ in shape.
        h, a = np.meshgrid(
            np.linspace(0, 1, 33), np.arange(64) * np.pi / 32, indexing="ij"
        )
        b = np.clip((h - 0.17) / 0.47, 0, 1)
        front = 1 - 0.58 * b * b * (3 - 2 * b)
        p = np.stack(
            (
                front * (1 + np.cos(a)) / 2,
                0.18 * np.sin(a) + 0.015 * np.sin(a) ** 2,
                h * (0.5 - 0.05 * np.sin(a) ** 2),
            ),
            axis=2,
        ).reshape(-1, 3)
        s = session(p, np.empty((0, 2), int))
    else:
        s = session(data["points"], data["edges"], selection=data["sel"])
    axes = elbow(s.Vs, s.Es if len(s.Es) else None)
    assert axes is not None
    g = Sections(s, axes)
    g.cut(1, 0, np.array([24]))
    return g


def toe_stroke(g, knots, changes):
    """Evaluate a monotone width profile at each of the two toe stations.

    A cubic through two stationary handles can pull the material between
    them in the wrong direction. Limit the profile, not the final positions.
    The longitudinal envelope also stays between zero and full strength.
    """
    raw = g.shape.weights(g.s.V0, g.slots).reshape(len(g.s.V0), -1, 4)[:, -2:]
    weights = raw.sum(2)
    side = np.divide(
        raw[:, :, 1] + raw[:, :, 3],
        weights,
        out=np.zeros_like(weights),
        where=np.abs(weights) > 1.0e-10,
    )
    profiles = sample(knots, changes, np.clip(side, 0, 1).ravel(), limited=True)
    positive = np.maximum(0.0, weights)
    blend = positive / np.maximum(positive.sum(1, keepdims=True), 1.0e-10)
    move = (profiles.reshape(len(side), 2, 3) * blend[:, :, None]).sum(axis=1)
    # Ease into the stationary and fully moved rings with zero slope.
    start, full = g.shape.knots(g.slots[-3:-1])
    x = g.shape.project(g.s.V0)[:, 0]
    u = np.clip((x - start) / (full - start), 0, 1)
    return move * (u * u * (3 - 2 * u))[:, None]


def trial(g, mirror, limited=True):
    """Apply an incremental translation. Return the mesh and motion profile."""
    w = np.ones(len(g.s.V0))
    before = g.positions(w, 0)
    if isinstance(g, Curve):
        normal = probe.unit(g.C[-1, :2] - g.C[0, :2])
        normal = np.r_[normal, 0.0]
        t = g.guide.sig[g.ids].copy()
        # The 600 guide samples straddle the central handle.
        t[1] = 0.5
        delta = 0.12 * normal + [0.0, 0.0, 0.56]
        knots, change = stroke(t, 2, delta, normal, mirror)
        field = g.field()
        field[:, :3] += sample(knots, change, g.guide.sig)
        g.layout(g.ids, field)
    elif isinstance(g, Sheet):
        axis = g.long
        t = g.stations[axis]
        normal = np.array([1.0, 0.0, 0.0])
        delta = np.array(
            [0.12 * np.sign(g.C[g.slice_ids(axis, 2), 0].mean()), 0.0, 0.62]
        )
        knots, change = stroke(t, 2, delta, normal, mirror)
        # Use a throwaway layout to evaluate the motion with the real Sheet
        # evaluator, on top of its retained arch and tangent-frame offsets.
        g.set_stations(axis, knots)
        for j, move in enumerate(change):
            g.C[g.slice_ids(axis, j)] += move
    else:
        normal = g.shape.axes[2]
        t = g.coords[1][g.across[1]] / g.divisions
        delta = g.s.size * (0.055 * normal + 0.018 * g.shape.axes[1])
        knots, change = stroke(t, -1, delta, normal, mirror)
        if mirror and limited:
            # Route the temporary displacement through normal pin and Reach masks.
            g.relief = toe_stroke(g, knots, change)
            return before, g.positions(w, 0), knots, change, normal
        if mirror:
            g.cut(1, 0, np.array([8]))
        for ring in g.grids[-2:]:
            g.C[ring] += change
    after = g.positions(w, 0)
    return before, after, knots, change, normal


def measure(g, mirror):
    before, after, knots, change, normal = trial(g, mirror)
    assert np.isfinite(after).all() and np.max(abs(after - before)) > 0
    x = np.linspace(0, 1, 1001)
    cage = isinstance(g, Sections)
    motion = sample(knots, change, x, cage, limited=cage and mirror)
    if cage and mirror:
        assert np.min((motion @ normal) * (x - 0.5)) >= -1e-12
    reflected = motion[::-1] - 2 * (motion[::-1] @ normal)[:, None] * normal
    amplitude = np.linalg.norm(change, axis=1).max()
    error = np.linalg.norm(motion - reflected, axis=1).max() / amplitude
    drift = abs(motion[len(x) // 2] @ normal) / amplitude
    if mirror:
        assert error < 1.0e-10 and drift < 1.0e-10
        np.testing.assert_allclose(
            sample(knots, change, knots, cage, limited=cage and mirror),
            change,
            atol=1.0e-10,
        )
    return error, drift


def check_surfaces():
    # Guide parity and mesh parity differ when a Curve redistributes its
    # vertices in arc length. Compare displacements relative to each
    # vertex's own starting position, never the absolute mirrored shape.
    for label, factory in (("Sheet", roof), ("Curve", path), ("Attached Curve", path)):
        errors = []
        for mirror in (False, True):
            g = factory()
            if isinstance(g, Curve):
                g.attached = label == "Attached Curve"
            p, q, _, _, normal = trial(g, mirror)
            moves = q - p
            if isinstance(g, Sheet):
                moves = moves.reshape(65, 25, 3)
            reflected = moves[::-1] - 2 * (moves[::-1] @ normal)[..., None] * normal
            errors.append(np.linalg.norm(moves - reflected, axis=-1).max())
        print(label, "peak mismatch", *errors)
        assert errors[1] < 0.1 * errors[0]
        if label != "Curve":
            assert errors[1] < 1.0e-9


def check_boot(data):
    """Hold the sample set fixed for every comparison on the Playground boot."""
    for case, mirror, limit in (
        ("Index", False, False),
        ("Virtual", True, False),
        ("Limited", True, True),
    ):
        g = boot(data)
        p, q, _, delta, n = trial(g, mirror, limit)
        x, _, b = g.shape.project(p).T
        bounds = g.shape.sides(x)
        width = (b - bounds[:, 0]) / np.ptp(bounds, axis=1)
        toe = x > 0.72
        center = toe & (np.abs(width - 0.5) < 0.025)
        assert center.any()
        lateral = (q - p) @ n
        drift = np.abs(lateral[center]).mean()
        inward = np.count_nonzero(toe & (lateral * (width - 0.5) < -1.0e-6))
        f = data["faces"]

        def normals(v):
            a, b, c = v[f].transpose(1, 0, 2)
            return np.cross(b - a, c - a)

        reversed_faces = np.count_nonzero((normals(p) * normals(q)).sum(1) < 0)
        print(
            case,
            "central vertices",
            center.sum(),
            "mean sideways drift",
            drift,
            "inward",
            inward,
            "reversed faces",
            reversed_faces,
            "of",
            len(f),
        )
        if limit:
            assert drift < 1.0e-9 and inward == reversed_faces == 0
            assert np.min(lateral[toe]) < -0.7 * (delta[-1] @ n)
            assert np.max(lateral[toe]) > 0.7 * (delta[-1] @ n)
            np.testing.assert_array_equal(q[x < 0.3], p[x < 0.3])
            # The protection mask still applies to the mirrored side.
            g.protected = toe & (width < 0.25)
            g.distance[g.protected] = 0
            protected = g.positions(np.ones(len(p)), 0)
            np.testing.assert_array_equal(protected[g.protected], p[g.protected])
            np.testing.assert_array_equal(protected[~g.protected], q[~g.protected])


if __name__ == "__main__":
    for guide in (path, roof, boot):
        for enabled in (False, True):
            error, drift = measure(guide(), enabled)
            print(
                f"{guide.__name__}, mirror={enabled}: mismatch {error:.5g}, center drift {drift:.5g}"
            )
    check_surfaces()
    if len(sys.argv) > 1:
        with np.load(sys.argv[1]) as data:
            check_boot(data)
