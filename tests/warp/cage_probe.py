"""Compare one-corner edits on a synthetic boot toe, in millimeters.

The frame is supplied, as if placed by the artist. The shell and sole approximate
an asymmetric toe with a rounded, low tip. No fixture surface reaches the edited
corner. This measures a displacement field, not a cage fitting algorithm.
"""
import numpy as np

from form_warp.core.cage_lining import Lining


HANDLE_MOVE = np.array([0.0, 16.0, 24.0])
CAGE_LOW = np.array([0.0, -45.0, 0.0])
CAGE_HIGH = np.array([124.0, 56.0, 50.0])


def outline(x):
    taper = np.sqrt(np.maximum(0, 1 - (x / 124) ** 4))
    return -42 * taper + 0.035 * x, 53 * taper + 0.035 * x


def sole_height(x, y):
    return 2 + 11 * (x / 124) ** 3 + 1.8 * (y / 53) ** 2


def shell(x, angle, variant=0):
    inner, outer = outline(x)
    y = (inner + outer + (outer - inner) * np.sin(angle)) / 2
    rise = (38 + 5 * np.sin(np.pi * x / 124)) * (1 - (x / 124) ** 4)
    y += variant * 4 * np.sin(np.pi * x / 124) * np.cos(angle)
    z = sole_height(x, y) + rise * np.cos(angle)
    z += variant * 5 * np.cos(angle) * np.sin(2 * angle + x / 38)
    return np.stack((x, y, z), axis=-1)


def ramp(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def weights(points, method):
    u, v, w = np.clip((points - CAGE_LOW) / (CAGE_HIGH - CAGE_LOW), 0, 1).T
    if method == "trilinear":
        return u * v * w
    if method == "smoothstep":
        return ramp(u) * ramp(v) * ramp(w)
    # This version is supplied the sole profile and inside outline. A shared
    # spatial field gives matching treatment to skin and lining near each other.
    x, y, z = points.T
    inner, outer = outline(x)
    inside_band = inner + 0.1 * (outer - inner)
    floor = sole_height(x, y)
    return (ramp((x - 8) / (CAGE_HIGH[0] - 8))
            * ramp((y - inside_band) / (CAGE_HIGH[1] - inside_band))
            * ramp((z - floor) / (CAGE_HIGH[2] - floor)))


def max_move(displacement):
    return np.linalg.norm(displacement, axis=1).max()


def sampled_volume_range(points, method, scale):
    """For p -> p + d*w(p), det(J) = 1 + d·grad(w)."""
    offset = 0.001 * HANDLE_MOVE
    along_edit = (weights(points + offset, method)
                  - weights(points - offset, method)) / 0.002
    determinant = 1 + scale * along_edit
    return determinant.min(), determinant.max()


def report(method, scale, points, lining, sole, crest, side, rear, paired):
    outer_move = weights(points, method)[:, None] * HANDLE_MOVE * scale
    inner_move = weights(lining, method)[:, None] * HANDLE_MOVE * scale
    sole_move = weights(sole, method)[:, None] * HANDLE_MOVE * scale
    original_gap = points[paired] - lining[paired]
    gap = original_gap + (outer_move - inner_move)[paired]
    gap_length = np.linalg.norm(gap, axis=1)
    gap_change = gap_length - np.linalg.norm(original_gap, axis=1)
    direction = np.einsum("ij,ij->i", original_gap, gap) / (gap_length * 2.5)
    max_angle = np.degrees(np.arccos(np.clip(direction, -1, 1))).max()
    lift = np.median(outer_move[crest, 2])
    widen = np.median(outer_move[crest, 1])
    volume_min, volume_max = sampled_volume_range(np.vstack((points, lining, sole)), method, scale)
    print(f"{method:12} {scale:5.2f} {lift:5.2f}/{widen:4.2f}"
          f"   {max_move(sole_move):6.2f} {max_move(outer_move[side]):6.2f}"
          f" {max_move(outer_move[rear]):6.2f}  {gap_change.min():+.2f}/{gap_change.max():+.2f}"
          f"   {max_angle:5.1f}   {volume_min:.2f}/{volume_max:.2f}")


def main():
    x, angle = (axis.ravel() for axis in np.meshgrid(
        np.linspace(0, 123.5, 96), np.linspace(-np.pi / 2, np.pi / 2, 95)))
    points = shell(x, angle)
    tangent_x = shell(x + 0.01, angle) - shell(x - 0.01, angle)
    tangent_angle = shell(x, angle + 0.001) - shell(x, angle - 0.001)
    normal = np.cross(tangent_x, tangent_angle)
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    lining = points - 2.5 * normal
    sole = points.copy()
    sole[:, 2] = sole_height(*sole[:, :2].T)
    crest = (x >= 50) & (x <= 95) & (angle >= 0.25) & (angle <= 0.75)
    side = np.sin(angle) <= -0.8
    rear = x <= 8
    paired = (x >= 8) & (x <= 113) & (np.abs(angle) <= 1.35)
    handle = CAGE_HIGH.reshape(1, 3)
    print("Edited corner distance from nearest shell sample:",
          f"{np.linalg.norm(points - handle, axis=1).min():.1f} mm")
    print("Max displacement for sole, inside band, and rear 8 mm. "
          "Gap is change from 2.5 mm over paired shell and lining samples.")
    print("Determinant range samples local volume change on the shell, lining, and sole.")
    print("method       scale lift/widen     sole inside   rear    gap min/max   angle°   det min/max")
    methods = ("trilinear", "smoothstep", "profile")
    for method in methods:
        assert np.isclose(weights(handle, method)[0], 1)
        report(method, 1, points, lining, sole, crest, side, rear, paired)
    print("Edit strength adjusted to match 10 mm median crest lift:")
    for method in methods:
        scale = 10 / np.median(weights(points, method)[crest] * HANDLE_MOVE[2])
        report(method, scale, points, lining, sole, crest, side, rear, paired)

def unit(vector):
    return vector / np.linalg.norm(vector, axis=-1, keepdims=True)


def sample_mesh(nx, na, start, stop, variant, seed):
    rng = np.random.default_rng(seed)
    x, angle = np.meshgrid(np.linspace(0, stop, nx), np.linspace(-start, start, na))
    x[:, 1:-1] += rng.uniform(-0.25, 0.25, (na, nx - 2)) * stop / (nx - 1)
    angle[1:-1] += rng.uniform(-0.25, 0.25, (na - 2, nx)) * 2 * start / (na - 1)
    x, angle = x.ravel(), angle.ravel()
    a = np.arange(nx * na).reshape(na, nx)[:-1, :-1].ravel()
    faces = np.vstack((
        np.column_stack((a, a + 1, a + nx)),
        np.column_stack((a + 1, a + nx + 1, a + nx)),
    ))
    return shell(x, angle, variant), faces, x, angle


def triangle_basis(mesh, faces):
    a, b, c = mesh[faces].transpose(1, 0, 2)
    tangent = unit(b - a)
    normal = unit(np.cross(b - a, c - a))
    return np.stack((tangent, np.cross(normal, tangent), normal), axis=1)


def smooth_basis(mesh, faces, face_ids, barycentric):
    """Interpolate area-weighted vertex normals at each surface attachment."""
    a, b, c = mesh[faces].transpose(1, 0, 2)
    face_normals = np.cross(b - a, c - a)
    vertex_normals = np.zeros_like(mesh)
    np.add.at(vertex_normals, faces.ravel(), np.repeat(face_normals, 3, axis=0))
    normal = unit(surface_position(unit(vertex_normals), faces, face_ids, barycentric))
    guide = np.array([1., 0., 0.])
    tangent = unit(guide - normal * normal[:, :1])
    return np.stack((tangent, np.cross(normal, tangent), normal), axis=1)


def nearest_surface(points, mesh, faces):
    """Find a closest triangle point by testing its plane interior and three edges."""
    triangles = mesh[faces]
    a, b, c = triangles.transpose(1, 0, 2)
    ab, ac = b - a, c - a
    ab2, ac2, cross = (ab * ab).sum(1), (ac * ac).sum(1), (ab * ac).sum(1)
    determinant = ab2 * ac2 - cross**2

    face_ids, barycentric = [], []
    for start in range(0, len(points), 48):
        p = points[start:start + 48, None, :]
        offset = p - a
        along_ab = np.einsum("ijk,jk->ij", offset, ab)
        along_ac = np.einsum("ijk,jk->ij", offset, ac)
        v = (ac2 * along_ab - cross * along_ac) / determinant
        w = (ab2 * along_ac - cross * along_ab) / determinant
        plane = np.stack((1 - v - w, v, w), axis=-1)
        distance = np.sum((offset - v[..., None] * ab - w[..., None] * ac)**2, axis=-1)
        distance[(v < 0) | (w < 0) | (v + w > 1)] = np.inf
        bary = plane
        for i, j in ((0, 1), (1, 2), (2, 0)):
            tail = triangles[:, i]
            edge = triangles[:, j] - tail
            relative = p - tail
            t = np.clip(np.einsum("ijk,jk->ij", relative, edge) / (edge * edge).sum(1), 0, 1)
            edge_distance = np.sum((relative - t[..., None] * edge)**2, axis=-1)
            better = edge_distance < distance
            distance[better] = edge_distance[better]
            bary[better] = (1 - t[better, None]) * np.eye(3)[i] + t[better, None] * np.eye(3)[j]
        index = distance.argmin(1)
        face_ids.append(index)
        barycentric.append(bary[np.arange(len(p)), index])
    return np.concatenate(face_ids), np.vstack(barycentric)


def surface_position(mesh, faces, face_ids, barycentric):
    return np.einsum("ijk,ij->ik", mesh[faces[face_ids]], barycentric)


def signed_gap(points, mesh, faces):
    face_ids, barycentric = nearest_surface(points, mesh, faces)
    relative = points - surface_position(mesh, faces, face_ids, barycentric)
    normals = triangle_basis(mesh, faces)[face_ids, 2]
    return np.linalg.norm(relative, axis=-1) * np.sign((relative * normals).sum(1))


def protection(points, marks):
    """The artist's spatial marks are sampled vertices on the protected regions."""
    distances = np.empty(len(points))
    for start in range(0, len(points), 64):
        chunk = points[start:start + 64]
        distances[start:start + len(chunk)] = np.sqrt(
            ((chunk[:, None, :] - marks[None, :, :])**2).sum(2).min(1))
    return ramp(distances / 24)


def surface_quality(rest, edited, faces):
    normal_change = np.sum(
        triangle_basis(rest, faces)[:, 2] * triangle_basis(edited, faces)[:, 2], axis=1)
    rest_edges = rest[faces] - np.roll(rest[faces], -1, axis=1)
    new_edges = edited[faces] - np.roll(edited[faces], -1, axis=1)
    ratio = np.linalg.norm(new_edges, axis=-1) / np.linalg.norm(rest_edges, axis=-1)
    return np.percentile(np.abs(ratio - 1), 95) * 100, np.count_nonzero(normal_change < 0)


def check_lining(binding, rest, skin_count, lining_count):
    np.testing.assert_allclose(binding.follow(rest), rest, atol=1e-11)
    rotation, _ = np.linalg.qr(np.array([[.3, .9, -.4], [-.5, .2, .7], [.4, .5, .3]]))
    assert np.linalg.det(rotation) > 0
    moved = rest @ rotation + [101., -40., 12.]
    np.testing.assert_allclose(binding.follow(moved), moved, atol=1e-11)

    collapsed = rest.copy()
    collapsed[:skin_count] = collapsed[0]
    np.testing.assert_array_equal(binding.follow(collapsed), collapsed)
    rigid_with_raw_lining = moved.copy()
    rigid_with_raw_lining[skin_count:skin_count + lining_count] = 0
    np.testing.assert_allclose(binding.follow(rigid_with_raw_lining), moved, atol=1e-11)


def check_folded_binding():
    rest = np.array([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.],
                     [.5, .5, 0.], [.5, 1 / 6, -.2], [.2, .7, -.3]])
    faces = np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]])
    folded = rest.copy()
    folded[4, 1] = -.3
    # A local inversion against its neighbors falls back to the raw result.
    for scale in (1e-7, 1., 1e7):
        binding = Lining(scale * rest, faces, [5], [0], [[1 / 3] * 3])
        np.testing.assert_array_equal(binding.follow(scale * folded), scale * folded)
        neutral = binding.follow(scale * rest)
        np.testing.assert_allclose(neutral, scale * rest, rtol=1e-12, atol=1e-12 * scale)
    empty = Lining(rest, [], [], [], [])
    np.testing.assert_array_equal(empty.follow(folded), folded)


def protected_shell_trial(variant):
    skin, faces, x, angle = sample_mesh(36, 35, np.pi / 2, 123.5, variant, 7)
    lining, lining_faces, lx, la = sample_mesh(31, 29, 1.43, 121.5, variant, 19)
    normal = unit(np.cross(shell(lx + .01, la, variant) - shell(lx - .01, la, variant),
                           shell(lx, la + .01, variant) - shell(lx, la - .01, variant)))
    lining -= (2.5 + variant * 0.6 * np.sin(la * 2 + lx / 25))[:, None] * normal

    sole = skin.copy()
    sole[:, 2] = sole_height(*sole[:, :2].T)
    rear = x <= 8
    inside = np.sin(angle) <= -.8
    crest = (x >= 50) & (x <= 95) & (angle >= .25) & (angle <= .75)
    lining_seam = (lx <= 8) | (np.sin(la) <= -.8)
    marks = np.vstack((sole, skin[rear | inside]))

    face_ids, barycentric = nearest_surface(lining, skin, faces)
    bind_position = surface_position(skin, faces, face_ids, barycentric)
    original_gap = signed_gap(lining, skin, faces)
    whole = np.vstack((skin, lining, sole))
    binding = Lining(whole, faces, np.arange(len(skin), len(skin) + len(lining)),
                     face_ids, barycentric)
    check_lining(binding, whole, len(skin), len(lining))

    print(f"Fixture {variant + 1}, {len(skin)} skin vertices / {len(lining)} independently sampled lining vertices")
    print("mode           sole/skin seam  lining seam   gap error p95/max   lining edge p95   turned faces skin/lining  crossings")
    for method in ("shared", "marked", "flat frames", "smooth frames", "guarded"):
        field_skin = weights(skin, "smoothstep")
        field_sole = weights(sole, "smoothstep")
        field_lining = weights(lining, "smoothstep")
        if method != "shared":
            field_skin *= protection(skin, marks)
            field_sole *= protection(sole, marks)
            field_lining *= protection(lining, marks)
        move = HANDLE_MOVE * (10 / np.median(field_skin[crest] * HANDLE_MOVE[2]))
        edited_skin = skin + field_skin[:, None] * move
        edited_sole = sole + field_sole[:, None] * move
        edited_lining = lining + field_lining[:, None] * move
        if method in ("flat frames", "smooth frames"):
            if method == "flat frames":
                bind_basis = triangle_basis(skin, faces)[face_ids]
                moved_basis = triangle_basis(edited_skin, faces)[face_ids]
            else:
                bind_basis = smooth_basis(skin, faces, face_ids, barycentric)
                moved_basis = smooth_basis(edited_skin, faces, face_ids, barycentric)
            local_offset = np.einsum("ijk,ik->ij", bind_basis, lining - bind_position)
            moved_position = surface_position(edited_skin, faces, face_ids, barycentric)
            edited_lining = moved_position + np.einsum("ij,ijk->ik", local_offset, moved_basis)

        if method == "guarded":
            follow = binding.follow(np.vstack((edited_skin, edited_lining, edited_sole)))
            edited_lining = follow[len(skin):len(skin) + len(lining)]

        new_gap = signed_gap(edited_lining, edited_skin, faces)
        gap_error = np.abs(new_gap - original_gap)
        crossings = np.count_nonzero((original_gap < 0) & (new_gap >= 0))
        _, skin_turned = surface_quality(skin, edited_skin, faces)
        lining_stretch, lining_turned = surface_quality(lining, edited_lining, lining_faces)
        print(f"{method:13} {max_move(edited_sole - sole):5.2f}/{max_move((edited_skin - skin)[rear | inside]):5.2f}"
              f"     {max_move((edited_lining - lining)[lining_seam]):6.2f}"
              f"         {np.percentile(gap_error, 95):.2f}/{gap_error.max():.2f}"
              f"             {lining_stretch:5.1f}%"
              f"              {skin_turned:2}/{lining_turned:<2}"
              f"                {crossings}")


def check_cage_relax(sample, axes, rings):
    """Fair a retained kink without sanding the original two shells."""
    from form_warp.core.cage_handles import Cage, Sections
    from form_warp.core.cage_relax import relax_steps

    left = rings[:, :-1].ravel()
    right = np.roll(rings[:, :-1], -1, axis=2).ravel()
    n = rings.shape[-1]
    sample.Fs = np.vstack((np.column_stack((left, right, left+n)),
                           np.column_stack((right, right+n, left+n))))
    p = sample.V0
    cage = Sections(sample, axes)
    world = np.eye(3)
    before = {"relief": None}
    cage.C[:4, 2] += .08
    for _ in range(2):
        cage.resize(1, index=0)
    cage.C[4:8, 0] += .085
    cage.resize(-1, index=1)
    raw, handles = cage.displacement(), cage.C.copy()
    target = relax_steps(cage, world)
    cage.relax(before, 1., target)
    eased = cage.displacement()

    def sharpest(delta):
        return np.max(np.linalg.norm(np.diff(delta[rings], n=2, axis=1), axis=-1))

    print("Sharpest change in row displacement, before and after Relax", sharpest(raw), sharpest(eased))
    assert sharpest(eased) < .5 * sharpest(raw)
    assert np.max(eased[:, 0]) > .7 * np.max(raw[:, 0])
    assert abs(np.max(eased[:, 2]) - .08) < .005
    np.testing.assert_array_equal(cage.C, handles)
    np.testing.assert_array_equal(eased[p[:, 0] > .85], raw[p[:, 0] > .85])
    cage.relax(before, 2., target)
    strong = cage.displacement()
    print("Sharpest at 200%, retained cuff height", sharpest(strong), np.max(strong[:, 2]))
    assert sharpest(strong) < sharpest(eased)
    assert abs(np.max(strong[:, 2]) - .08) < .005
    np.testing.assert_array_equal(strong[p[:, 0] > .85], raw[p[:, 0] > .85])
    np.testing.assert_array_equal(cage.C, handles)
    cage.relax(before, 1.5, target)
    np.testing.assert_allclose(cage.displacement(), (eased + strong)/2, atol=1e-12)
    cage.relax(before, .35, target)
    np.testing.assert_allclose(cage.displacement(), raw + .35 * target[0], atol=1e-12)
    cage.relax(before, 0., target)
    np.testing.assert_array_equal(cage.displacement(), raw)
    cage.relax(before, 1., target)
    cage.resize(1, index=0)
    np.testing.assert_allclose(cage.displacement(), eased, atol=1e-12)
    cage.resize(-1, index=1)
    cage.refit()
    np.testing.assert_allclose(cage.displacement(), eased, atol=1e-12)

    # A general affine change to the entire box must survive unaltered.
    box = Cage(sample)
    box.C = box.C @ np.array([[1.2, .05, 0], [0, .9, .1], [.2, 0, .75]]) + [1, 2, 3]
    np.testing.assert_array_equal(relax_steps(box, world), 0)
    # A concentrated edit in a reduced box should still be adjustable.
    box.reset()
    box.resize(1, False)
    box.resize(1, False)
    box.C[22, 0] += .15
    box.resize(-1, False)
    box.resize(-1, False)
    delta = relax_steps(box, world)
    assert np.max(abs(delta)) > 1e-4
    box.relax(before, 1., delta)
    shape = p + box.displacement()
    rot = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    box.C = box.C @ rot.T
    box.transform_all({"held_linear": box.held_linear, "relief": box.relief}, rot)
    box.resize(1, False)
    for _ in range(2):
        box.transfer_to(cage)
        np.testing.assert_allclose(p + cage.displacement(), shape @ rot.T, atol=1e-12)
        cage.transfer_to(box)
        np.testing.assert_allclose(p + box.displacement(), shape @ rot.T, atol=1e-12)


def check_sections():
    """A bent two-layer form with an uneven open end and a low toe."""
    from types import SimpleNamespace

    from form_warp.core.cage_handles import Cage, Sections, elbow

    rows = []
    for inset in (0., .025):
        for h in np.linspace(0, 1, 29):
            front = 1-.58*ramp((h-.17)/.47)
            for a in np.arange(48)*2*np.pi/48:
                x = front/2+(front/2-inset)*np.cos(a)
                rows.append((x, (.18-inset)*np.sin(a), h*(.5-.05*np.sin(a)**2)))
    p = np.array(rows)
    chosen = np.arange(len(p))
    s = SimpleNamespace(V0=p, Vs=p, size=1., chosen=chosen, sel=np.ones(len(p), bool),
                        Es=np.empty((0,2), int))
    axes = elbow(p)
    assert axes is not None
    # Change the actual mesh coordinates, leaving the object axes alone.
    # The same cuff edit should produce the rotated deformation, including
    # the lining and the stationary toe.
    upright = Sections(s, axes)
    upright.C[:4, 2] += .1
    for angle in (10, 27, 71):
        a, b = np.deg2rad([angle, angle*.61])
        c, t = np.cos(a), np.sin(a)
        d, u = np.cos(b), np.sin(b)
        rot = np.array([[c,0,t],[0,1,0],[-t,0,c]]) @ np.array([[1,0,0],[0,d,u],[0,-u,d]])
        shifted = (p @ rot + [1.,-.8,.2]).astype('f4').astype(float)
        frame = elbow(shifted)
        assert frame is not None, f"Lost the bend at {angle} degrees"
        other = Sections(SimpleNamespace(**{**vars(s),"V0":shifted,"Vs":shifted}),frame)
        np.testing.assert_allclose(other.C, upright.C0 @ rot + [1.,-.8,.2],atol=2e-4)
        other.C[:4] += .1 * rot[2]
        np.testing.assert_allclose(other.displacement(), upright.displacement() @ rot,atol=2e-4)
    # At a sharp turn the short, wide upper arm should distribute the
    # rotation over enough material to avoid an isolated strain spike.
    tilt = Sections(s, axes)
    c,t = np.cos(np.pi/3), np.sin(np.pi/3)
    rotation = np.array([[c,0,-t],[0,1,0],[t,0,c]])
    center = tilt.C[:4].mean(0)
    tilt.C[:4] = (tilt.C[:4]-center) @ rotation + center
    def edges(points):
        rings = points.reshape(2,29,48,3)
        return np.linalg.norm(np.diff(rings,axis=1),axis=-1)
    ratios = edges(p+tilt.displacement())/edges(p)
    print("Cuff at 60 degrees, minimum and maximum edge ratios",ratios.min(),ratios.max())
    assert ratios.max()<2.00 and ratios.min()>.15
    np.testing.assert_allclose(tilt.displacement()[p[:,0]>.8],0,atol=1e-12)
    # Compare to the same gesture with Balance on. Both surfaces share
    # one fit. The actual mesh may ease, but no handles may move.
    from form_warp.core.section_turn import SectionFalloff, SectionTurn

    rings = chosen.reshape(2, 29, 48)
    along = np.column_stack((rings[:, :-1].ravel(), rings[:, 1:].ravel()))
    around = np.column_stack((chosen, np.roll(rings, 1, axis=2).ravel()))
    sample = SimpleNamespace(**{**vars(s), "Es": np.vstack((along, around))})
    check_cage_relax(sample, axes, rings)
    balanced = Sections(sample, axes)
    fit = SectionTurn(balanced, np.arange(4), np.eye(3))
    balanced.C = tilt.C.copy()
    fit.apply(balanced, np.array([0., 1., 0.]), np.pi/3)
    new = balanced.displacement()
    eased = edges(p+new)/edges(p)
    print("Balanced cuff, minimum and maximum edge ratios", eased.min(), eased.max())
    assert np.mean((eased-1)**2) < np.mean((ratios-1)**2)
    np.testing.assert_array_equal(balanced.C, tilt.C)
    np.testing.assert_allclose(new[p[:,0]>.8], 0, atol=1e-12)
    fit.restore(balanced)
    np.testing.assert_array_equal(balanced.displacement(), tilt.displacement())
    fit.apply(balanced, np.array([0., 1., 0.]), np.pi/3)
    np.testing.assert_array_equal(balanced.displacement(), new)
    # A later cut reveals the balanced pose without changing the mesh.
    balanced.resize(1, index=0)
    np.testing.assert_allclose(balanced.displacement(), new, atol=1e-12)
    balanced.resize(-1, index=1)
    np.testing.assert_allclose(balanced.displacement(), new, atol=1e-12)
    # Scale and orientation of the Blender object must not change the fit.
    guide = Sections(sample, axes)
    fit = SectionTurn(guide, np.arange(4), rot.T * 23)
    guide.C = tilt.C.copy()
    fit.apply(guide, rot.T @ [0., 1., 0.], np.pi/3)
    np.testing.assert_allclose(guide.displacement(), new, atol=1e-11)
    # A fresh cut in any direction is a complete section. At the heel
    # it spans both blocks and its selection order differs from mesh order.
    for axis, slot in ((0, 0), (1, 0), (2, 0), (2, 1)):
        inside = Sections(sample, axes)
        section = np.sort(inside.cut(axis, slot, inside.cut_values(axis, slot)))
        assert inside.is_section(section)
        assert not inside.is_section(section[:-1])
        assert not inside.is_section(np.arange(len(inside.C)))
        turn = SectionTurn(inside, section, np.eye(3))
        center = inside.C[section].mean(0)
        inside.C[section] = (inside.C[section]-center) @ rotation + center
        ordinary = inside.displacement()
        handles = inside.C.copy()
        turn.apply(inside, np.array([0., 1., 0.]), np.pi/3)
        adjusted = inside.displacement()
        np.testing.assert_array_equal(inside.C, handles)
        assert np.isfinite(adjusted).all()
        assert np.max(abs(adjusted-ordinary)) > 1e-5
        if axis == 2 and slot == 0:
            # Both sides of the new upright ring should take part, and
            # neither the distant toe nor the opposite end should drift.
            change = np.linalg.norm(adjusted-ordinary, axis=1)
            height = center[2]
            assert change[p[:,2]<height].max() > 1e-4
            assert change[p[:,2]>height].max() > 1e-4
            np.testing.assert_allclose(adjusted[p[:,0]>.8], 0, atol=1e-12)
            # The fitted cuff plane is slightly tilted from world Z.
            a, b, c = inside.C[:3]
            normal = np.cross(b-a, c-a)
            at_cuff = abs((p-a) @ normal) < 1e-12
            assert at_cuff.any()
            np.testing.assert_allclose(adjusted[at_cuff], 0, atol=1e-12)
        inside.capture()
        np.testing.assert_allclose(inside.displacement(), adjusted, atol=1e-12)
    # Moves and scales fair only the transition. The shared scalar gain
    # must preserve the requested direction, fixed toe, and full cuff.
    for scaling in (False, True):
        for i in (0, 1):
            guide = Sections(sample, axes)
            ids = guide.grids[i].ravel()
            fit = SectionFalloff(guide, ids, np.eye(3), scaling)
            if scaling:
                guide.C[ids, 1] *= 1.6
            else:
                guide.C[ids, 2] += .15
            before = guide.C.copy()
            ordinary = guide.displacement()
            fit.apply(guide)
            edited = guide.displacement()
            np.testing.assert_array_equal(guide.C, before)
            np.testing.assert_allclose(edited[:, [0, 2 if scaling else 1]], 0, atol=1e-12)
            np.testing.assert_allclose(edited[p[:, 0] > .8], 0, atol=1e-12)
            np.testing.assert_allclose(edited[rings[:, -1]], ordinary[rings[:, -1]], atol=1e-12)
            assert np.max(abs(edited - ordinary)) > 1e-4
            if i == 1:
                # Compare how abruptly neighboring rows change direction.
                def roughness(delta):
                    return np.linalg.norm(np.diff(delta[rings], n=2, axis=1))
                assert roughness(edited) < roughness(ordinary)
            fit.restore(guide)
            np.testing.assert_array_equal(guide.displacement(), ordinary)
            fit.apply(guide)
            guide.resize(1, index=0)
            np.testing.assert_allclose(guide.displacement(), edited, atol=1e-12)
            guide.resize(-1, index=1)
            np.testing.assert_allclose(guide.displacement(), edited, atol=1e-12)
    # Equal lengths should not swap the upright and base when a tiny
    # rounding error changes which arm measures longer.
    right_angle = np.array([(a,b,z) for a in range(21) for b in range(21)
                            for z in (-3,3) if min(a,b)<=6],float)
    paired = elbow(right_angle)
    assert paired is not None
    for angle in (.15, .37, .83, 1.11, 1.7):
        c, t = np.cos(angle),np.sin(angle)
        r = rot @ np.array([[c,-t,0],[t,c,0],[0,0,1]])
        rotated = elbow((right_angle@r).astype("f4").astype(float))
        assert rotated is not None
        np.testing.assert_allclose(rotated,paired@r,atol=2e-4)
    # A cut across a section must leave the new row exactly where its
    # preview was, including after edits to the lengthwise sections.
    for frame in (axes, None):
        grid = Sections(s, frame)
        grid.resize(1, index=0)
        grid.C[grid.rings[1]] += [.01, .02, -.03]
        shape = grid.displacement()
        for axis in (0, 1):
            values = grid.cut_values(axis, 0)
            preview = grid.cut_preview(axis, 0, values, grid.posed_samples())
            chosen = grid.cut(axis, 0, values)
            np.testing.assert_allclose(grid.wires(chosen), preview, atol=1e-12)
            # The lower arm's height cut stops at the join. A width cut
            # travels into both arms.
            expected = (8,16) if frame is not None else (10,15)
            assert len(chosen) == expected[axis]
            np.testing.assert_allclose(grid.displacement(), shape, atol=1e-12)
        before = grid.C.copy()
        grid.refit()
        assert np.max(np.abs(before-grid.C)) > 1e-3
        np.testing.assert_allclose(grid.displacement(), shape, atol=1e-12)
        grid.refit()
        np.testing.assert_array_equal(grid.C, before)
        grid.refit()
        grid.C[grid.grids[1][0, 1]] += [.02, .01, 0.]
        edited = grid.displacement()
        assert np.max(np.abs(edited-shape)) > 1e-4
        grid.resize_across(0, -1, 1)
        grid.resize_across(1, -1, 1)
        np.testing.assert_allclose(grid.displacement(), edited, atol=1e-12)
        np.testing.assert_allclose(grid.weights.sum(1), 1., atol=1e-12)
    # Slide a freshly edited cuff down the four visible rails. Its far
    # neighbour is shared by the heel and instep. Test a fractional
    # distance smaller than one step of the original sample grid.
    cuff = Sections(s, axes)
    cuff.resize(1, index=0)
    cuff.C[4:8] += [.02, -.01, .04]
    original = cuff.C.copy()
    edited = cuff.displacement()
    expected = original.copy()
    expected[4:8] += .017 * (original[[8,9,12,13]] - original[4:8])
    view = cuff.slide_preview(2, 1, .017, cuff.posed_samples())
    np.testing.assert_allclose(view.C, expected, atol=1e-12)
    np.testing.assert_array_equal(cuff.C, original)
    cuff.slide_loop(2, 1, .017)
    np.testing.assert_array_equal(view.C, cuff.C)
    np.testing.assert_allclose(cuff.displacement(), edited, atol=1e-12)
    for frozen in [0,2,3,5]:
        with np.testing.assert_raises(ValueError):
            cuff.slide_loop(2, frozen, .5)
    # On a straight bar, moving a row after GG must exert its maximum
    # influence at its new location, even after the original row is gone.
    bar = np.array([(x,y,z) for x in np.linspace(-3,3,121)
                    for y in (-.5,.5) for z in (-.5,.5)])
    fixture = SimpleNamespace(V0=bar, Vs=bar, size=6., chosen=np.arange(len(bar)),
                              sel=np.ones(len(bar),bool), Es=np.empty((0,2),int))
    straight = Sections(fixture, None)
    straight.resize(-1,index=2)
    straight.slide_loop(2,1,.5)
    middle = straight.C[4:8].mean(0)[0]
    assert abs(abs(middle)-1.) < 1e-10
    straight.C[4:8,2] += .125
    response = straight.displacement()[:,2]
    np.testing.assert_allclose(response[bar[:,0]==round(middle)],.125,atol=1e-12)
    assert response[bar[:,0]==-round(middle)].max() < .1
    # A dissolved loop must not leave its slide offset in the sample
    # pool. A new centered cut belongs midway between the surviving rails.
    for axis in (0, 1, 2):
        bar_cage = Sections(fixture, None)
        existing = bar_cage.C.copy()
        chosen = bar_cage.cut(axis, 0, bar_cage.cut_values(axis,0))
        midpoint = bar_cage.C[chosen].copy()
        bar_cage.slide_loop(axis, 1, .62)
        assert np.max(abs(bar_cage.C[chosen]-midpoint))>.1
        if axis == 2:
            bar_cage.resize(-1,index=1)
        else:
            bar_cage.resize_across(axis,-1,1)
        np.testing.assert_array_equal(bar_cage.C,existing)
        new = bar_cage.cut(axis,0,bar_cage.cut_values(axis,0))
        np.testing.assert_allclose(bar_cage.C[new],midpoint,atol=1e-12)
    # The two loops made by a double cut remain selected together.
    # Slide them together without changing their separation or the mesh.
    for axis in (0, 1, 2):
        group = Sections(fixture,None)
        ids = group.cut(axis,0,group.cut_values(axis,0,2))
        before = group.C.copy()
        indices = np.array([1,2])
        preview = group.slide_preview(axis,indices,.6,group.posed_samples())
        group.slide_loop(axis,indices,.6)
        np.testing.assert_allclose(group.C,preview.C,atol=1e-12)
        np.testing.assert_array_equal(np.delete(group.C,ids,0),np.delete(before,ids,0))
        change = group.C[ids]-before[ids]
        assert np.min(np.linalg.norm(change,axis=1))>.01
        np.testing.assert_allclose(change-change[0],0,atol=1e-12)
        np.testing.assert_array_equal(group.displacement(),0.)
    # Each of the four original gaps must be independently splittable,
    # including the vertical arm and the region below its shared corners.
    for gap in range(4):
        local = Sections(s, axes)
        old = local.C.copy()
        inserted = local.resize(1, index=gap)
        assert inserted == gap + 1
        ring = local.rings[inserted]
        if gap == 1:
            # The top of the heel and the bottom of the cuff are shared.
            np.testing.assert_array_equal(ring, [10,11,12,13])
            ring = np.r_[2,3,ring]
        np.testing.assert_array_equal(np.delete(local.C, ring, axis=0), old)
        np.testing.assert_array_equal(local.displacement(), 0.)
        local.C[ring, 2] += .045
        edit = local.displacement()
        assert edit[:, 2].max() > .02
        if gap == 0:
            np.testing.assert_allclose(edit[p[:, 0] > .8], 0., atol=1e-12)
        local.resize(-1, index=inserted)
        np.testing.assert_array_equal(local.C, old)
        np.testing.assert_allclose(local.displacement(), edit, atol=1e-12)
        local.resize(1, index=gap)
        np.testing.assert_allclose(local.displacement(), edit, atol=1e-12)
        np.testing.assert_allclose(local.C[ring, 2], local.C0[ring, 2] + .045, atol=1e-12)
    for frame in (axes, None):
        g = Sections(s, frame)
        box = Cage(s)
        s.other_cage = box
        box.C *= [1.12, .92, 1.2]
        box.transfer_to(g)
        for axis, gap, count in [(2,1,2),(1,0,3),(0,0,2),(2,0,1)]:
            values = g.cut_values(axis,gap,count,.55)
            assert len(values) == count
            before = g.C.copy()
            shape = g.displacement()
            preview = g.cut_preview(axis,gap,values,g.posed_samples())
            np.testing.assert_array_equal(g.C,before)
            new = g.cut(axis,gap,values)
            np.testing.assert_array_equal(np.delete(g.C,new,axis=0),before)
            np.testing.assert_array_equal(g.wires(new),preview)
            np.testing.assert_allclose(g.displacement(),shape,atol=1e-12)
            fitted = g.C.copy()
            g.transfer_to(box)
            box.transfer_to(g)
            np.testing.assert_allclose(g.C,fitted,atol=1e-12)
            np.testing.assert_allclose(g.displacement(),shape,atol=1e-12)
            g.refit()
            np.testing.assert_allclose(g.displacement(),shape,atol=1e-12)
            g.C[new] += [.01,.01,.02]
            assert np.max(abs(g.displacement()-shape)) > .001
    del s.other_cage
    guide = Sections(s, axes)
    guide.C[guide.rings[0], 2] += .1
    lift = guide.displacement()
    assert np.max(abs(lift[p[:,0] > .8])) < 1e-12
    assert np.min(lift[p[:,2] >= .45, 2]) > .095
    moved = p + lift
    # Fit detail, stretch the whole box, then adjust the toe. A Q switch
    # must transport both the vertices and the original fitted controls.
    box = Cage(s)
    handles = guide.C.copy()
    guide.transfer_to(box)
    np.testing.assert_allclose(p + box.displacement(), moved, atol=1e-12)
    stretch = np.array([1.25, .90, 1.1])
    box.C *= stretch
    moved *= stretch
    for _ in range(4):
        box.transfer_to(guide)
        np.testing.assert_allclose(p + guide.displacement(), moved, atol=1e-12)
        np.testing.assert_allclose(guide.C, handles*stretch, atol=1e-12)
        guide.transfer_to(box)
    guide.C[guide.rings[-1], 2] += .025
    combined = p + guide.displacement()
    np.testing.assert_allclose(combined[p[:,2] >= .45], moved[p[:,2] >= .45], atol=1e-12)
    assert np.max((combined-moved)[p[:,0] > .9, 2]) > .02
    guide.transfer_to(box)
    np.testing.assert_allclose(p + box.displacement(), combined, atol=1e-12)
    box.transfer_to(guide)
    moved = combined
    rotate = np.array([[0.,-1,0],[1,0,0],[0,0,1]])
    for step in (1,1,1,-1,-1,-1,-1,-1):
        guide.C = guide.C @ rotate.T
        guide.transform_all({"held_linear": guide.held_linear}, rotate)
        moved = moved @ rotate.T
        guide.resize(step, False)
        np.testing.assert_allclose(p + guide.displacement(), moved, atol=1e-12)
        for line, ids in zip(guide.lines(), guide.line_ids):
            np.testing.assert_allclose(line[[0,-1]], guide.C[ids[[0,-1]]], atol=1e-12)


def check_triangles():
    from types import SimpleNamespace
    from form_warp.core.cage_handles import Sections
    from .probe import edges_of

    def fit(p, edges, faces):
        s = SimpleNamespace(V0=p, Vs=p, Es=edges, Fs=faces, chosen=np.arange(len(p)),
                            sel=np.ones(len(p),bool), size=np.ptp(p,axis=0).max())
        axes, fit = Sections.infer(s)
        assert axes is not None or fit is not None, "lost the fitted cage on triangles"
        return Sections(s, axes, fit=fit)

    bend, _ = return_bend()
    i = np.arange(len(bend)).reshape(-1,24)
    j = np.roll(i,-1,axis=1)
    quads = np.stack((i[:-1],j[:-1],j[1:],i[1:]),axis=2).reshape(-1,4)
    rng = np.random.default_rng(917)
    for p,cells in (split_pipe(), (bend,quads)):
        pairs = np.stack((cells,np.roll(cells,1,axis=1)),axis=2).reshape(-1,2)
        edges = np.unique(np.sort(pairs,axis=1),axis=0)
        split = rng.random(len(cells))<.5
        cells[split] = np.roll(cells[split],1,axis=1)
        faces = np.vstack((cells[:,[0,1,2]],cells[:,[0,2,3]]))
        original = fit(p,edges,faces)
        triangles = fit(p,edges_of(faces),faces)
        np.testing.assert_allclose(triangles.C,original.C,atol=1e-8)
        for g in (original,triangles):
            g.C[g.rings[-1],2] += .25
        np.testing.assert_allclose(triangles.displacement(),original.displacement(),atol=1e-8)

        # Add vertices inside faces on just one side. The surface stays
        # identical, but rows no longer have equal numbers of vertices.
        dense = p[faces,0].mean(1) > 0
        tri = faces[dense]
        points = np.vstack((p,p[tri].mean(1)))
        ids = np.broadcast_to(np.arange(len(p),len(points))[:,None],tri.shape)
        split = np.stack((tri,np.roll(tri,1,1),ids),axis=2).reshape(-1,3)
        uneven = np.vstack((faces[~dense],split))
        g = fit(points,edges_of(uneven),uneven)
        np.testing.assert_array_equal(g.displacement(),0)
        centers = g.C[g.rings].mean(1)
        reference = original.C0[original.rings].mean(1)
        assert len(centers) == len(reference)
        error = np.linalg.norm(centers[:,None]-reference,axis=2)
        assert error.min(0).max() < .18, error.min(0)
        if original.forked:
            j = centers[:,0].argmax()
            g.C[g.rings[j],2] += .35
            motion = g.displacement()
            tip = np.linalg.norm(points-[1.75,0,2.25],axis=1) < .38
            assert motion[tip,2].min() > .30
            np.testing.assert_array_equal(motion[(points[:,0]<0)|(points[:,2]<-.55)],0)
    print("Random diagonals preserve the fork and return bend, including the edit.")
    print("Uneven triangles keep the sections in place and the fork edit local.")


def split_pipe(n=28, m=24, rounded=False, left_rows=None):
    """Three quad tubes sharing arcs between the two poles of a Y."""
    a = np.arange(m) * (2*np.pi/m)
    z = np.linspace(0, 1, n+1)[:, None]
    x, y = np.sin(a), np.cos(a)
    stem = np.stack(np.broadcast_arrays(.58*x, .58*y, 2.5*(z-1)), axis=-1)
    parts = [stem]
    for sign in (-1, 1):
        row = stem[-1].copy()
        row[m//2:, 0] = 0
        row[m//2:, 1] = np.linspace(-.58, .58, m//2+1)[:-1]
        u = np.minimum(3*z, 1)
        f = u*u*(3-2*u)
        arm = np.stack([sign * (row[:, 0]*(1-f) + f*.29*x + 1.75*z),
                        row[:, 1]*(1-f) + f*.34*y, 2.25*z-f*.22*x], axis=-1)
        parts.append(arm if sign>0 else arm[:,(-np.arange(m))%m])
    points, idx = np.unique(np.round(np.vstack(parts).reshape(-1,3),9),axis=0,return_inverse=True)
    rows = idx.reshape(3,n+1,m)
    cells = np.stack((rows[:,:-1], np.roll(rows[:,:-1],-1,2),
                      np.roll(rows[:,1:],-1,2), rows[:,1:]),axis=-1).reshape(-1,4)
    rings = np.array([rows[0,0],rows[1,-1],rows[2,-1]])
    if left_rows is not None:
        cells = np.delete(cells, np.s_[(n+left_rows)*m:2*n*m], axis=0)
        rings[1] = rows[1,left_rows]
        used = np.unique(cells)
        points = points[used]
        rings = np.searchsorted(used,rings)
        cells = np.searchsorted(used,cells)
    if not rounded:
        return points, cells
    return domes(points, cells, rings, [[0,0,-.58],[-.21,0,.27],[.21,0,.27]])


def domes(points, cells, rings, offsets):
    """Close each end with a hemisphere sampled more densely near the pole."""
    faces = [cells[:,[0,1,2]], cells[:,[0,2,3]]]
    for ring, offset in zip(rings, offsets):
        rim = points[ring]
        c = rim.mean(0)
        for t in np.arange(1,9) * (np.pi / 18):
            row = c + np.cos(t)*(rim-c) + np.sin(t)*np.array(offset)
            ids = np.arange(len(points),len(points)+len(row))
            points = np.vstack((points,row))
            faces.append(np.column_stack((ring,np.roll(ring,-1),ids)))
            faces.append(np.column_stack((ids,np.roll(ring,-1),np.roll(ids,-1))))
            ring = ids
        faces.append(np.column_stack((ring,np.roll(ring,-1),np.full(len(ring),len(points)))))
        points = np.vstack((points,c+offset))
    return points, np.vstack(faces)


def check_round_ends():
    from types import SimpleNamespace
    from form_warp.core.cage_handles import Sections
    from .probe import edges_of

    bend,_ = return_bend()
    i = np.arange(len(bend)).reshape(-1,24)
    j = np.roll(i,-1,axis=1)
    quads = np.stack((i[:-1],j[:-1],j[1:],i[1:]),axis=2).reshape(-1,4)
    rail = domes(bend,quads,[i[0],i[-1]],[[-.31,0,0],[-.39,0,0]])
    short = split_pipe(n=30,rounded=True,left_rows=10)
    for (p,f), tips in ((rail,[[-3.31,0,1],[-3.39,0,-1]]),
                         (short,[[1.96,0,2.52],[-1.75/3-.21,0,1.02],[0,0,-3.08]]),
                         (split_pipe(rounded=True),[[1.96,0,2.52],[-1.96,0,2.52],[0,0,-3.08]])):
        s = SimpleNamespace(V0=p, Vs=p, Es=edges_of(f), Fs=f, chosen=np.arange(len(p)),
                            sel=np.ones(len(p),bool), size=np.ptp(p,axis=0).max())
        axes, fit = Sections.infer(s)
        assert fit is not None, "lost the end rings on a closed rounded mesh"
        g = Sections(s,axes,fit=fit)
        centers = g.C[g.rings].mean(1)
        distance = np.linalg.norm(centers[:,None]-tips,axis=2)
        assert distance.min(0).max() < .07, distance.min(0)
        for k in range(len(tips)):
            g.C = g.C0.copy()
            g.C[g.rings[distance[:,k].argmin()],2] += .3
            motion = g.displacement()[:,2]
            for j, end in enumerate(tips):
                cap = np.linalg.norm(p-end,axis=1)<.14
                assert cap.any()
                if j==k:
                    assert motion[cap].min() > .27
                else:
                    np.testing.assert_array_equal(motion[cap],0)
    print("Rounded ends get separate rings and move independently, even across a narrow gap.")


def hand_mesh():
    """A smooth closed wrist with five close, unequal fingers on a shared palm."""
    points = [[0,0,-3.5],[0,0,-.8]]
    radii = [.68,.85]
    links = [(0,1)]
    for j,h in zip(range(-2,3),[1.85,3.12,3.62,3.1,2.48]):
        points.extend([[.53*j,0,.14],[.72*j,0,h]])
        radii.extend([.44,.22])
        links.extend([(1,len(points)-2),(len(points)-2,len(points)-1)])
    return branch_mesh(points, links, radii, .072)


def branch_mesh(points, links, radii, h):
    """Sample a blended union of tapered segments and track its true ends."""
    p = np.array(points,dtype=float)
    lo = p.min(0)-1.2
    axes = [np.arange(a,b+1.2,h) for a,b in zip(lo,p.max(0))]
    grid = np.stack(np.meshgrid(*axes,indexing="ij"),-1)
    d = np.full(grid.shape[:3],np.inf)
    tips = []
    for i,point in enumerate(p):
        adjacent = [a+b-i for a,b in links if i in (a,b)]
        if len(adjacent)==1:
            ray = point-p[adjacent[0]]
            tips.append(point+radii[i]*ray/np.linalg.norm(ray))
    for a,b in links:
        v = p[b]-p[a]
        u = grid-p[a]
        t = np.clip((u@v)/(v@v),0,1)
        tube = np.linalg.norm(u-t[...,None]*v,axis=3)-radii[a]-t*(radii[b]-radii[a])
        d = np.minimum(d,tube)-np.maximum(0,.22-abs(d-tube))**2/.88


    # Surface nets. Average all zero crossings in a cell, then join the
    # four cells incident on each crossing into a quad.
    co = np.zeros_like(grid)
    count = np.zeros_like(d)
    faces = []
    for k in range(3):
        a = np.argwhere((d<0)!=(np.roll(d,-1,k)<0))
        b = a.copy()
        b[:,k] += 1
        value = d[tuple(a.T)]
        crossings = a.astype(float)
        crossings[:,k] += value/(value-d[tuple(b.T)])
        ids = []
        for u,v in [(0,0),(1,0),(1,1),(0,1)]:
            cell = a.copy()
            cell[:,(k+1)%3] -= u
            cell[:,(k+2)%3] -= v
            idx = tuple(cell.T)
            ids.append(np.ravel_multi_index(idx,d.shape))
            co[idx] += crossings
            count[idx] += 1
        face = np.stack(ids,1)
        face[value>0] = face[value>0,::-1]
        faces.append(face)
    _,ids = np.unique(np.vstack(faces),return_inverse=True)
    vertices = co[count>0]/count[count>0,None]*h+lo
    return vertices,ids.reshape(-1,4),np.array(tips)


def check_fan():
    from types import SimpleNamespace
    from form_warp.core.cage_handles import Sections

    p,q,tips = hand_mesh()
    edges = np.unique(np.sort(np.stack((q,np.roll(q,1,axis=1)),axis=2).reshape(-1,2)),axis=0)
    faces = np.vstack((q[:,[0,1,2]],q[:,[0,2,3]]))
    s = SimpleNamespace(V0=p, Vs=p, Es=edges, Fs=faces, chosen=np.arange(len(p)),
                        sel=np.ones(len(p),bool), size=np.ptp(p,axis=0).max())
    axes,fit = Sections.infer(s)
    assert fit is not None
    g = Sections(s,axes,fit=fit)
    np.testing.assert_array_equal(g.displacement(),0)
    ends = np.array(g.end_grids()).reshape(-1,4)
    assert len(ends)==len(tips)
    # A small pull on one corner of the broad heel should have a
    # gradual transition across the palm, including the centerline.
    corner = np.linalg.norm(g.C0 - [1.5, -.45, .9], axis=1).argmin()
    g.C = g.C0.copy()
    g.C[corner,1] += .2
    pull = g.displacement()[:,1]
    a,b = edges.T
    strain = abs(pull[a]-pull[b])/np.linalg.norm(p[a]-p[b],axis=1)
    assert pull.max() > .12 and strain.max() < .55, (pull.max(), strain.max())

    caps = np.linalg.norm(p[:,None]-tips,axis=2)<.12
    for i,tip in enumerate(tips):
        centers = g.C0[ends].mean(1)
        k = np.linalg.norm(centers-tip,axis=1).argmin()
        np.testing.assert_allclose(centers[k],tip,atol=.04)
        g.C = g.C0.copy()
        g.C[ends[k],1] += .25
        motion = g.displacement()[:,1]
        assert motion[caps[:,i]].min()>.22
        np.testing.assert_array_equal(motion[np.delete(caps,i,axis=1).any(1)],0)
    moved = g.displacement()
    index = next(i for i,r in enumerate(g.rings) if set(r)==set(ends[k]))-1
    for axis,j in [(2,index),(0,0),(1,0)]:
        values = g.cut_values(axis,j)
        preview = g.cut_preview(axis,j,values,g.posed_samples())
        ids = g.cut(axis,j,values)
        np.testing.assert_allclose(g.wires(ids),preview,atol=1e-10)
        g.slide_loop(axis,j+1,.2)
        np.testing.assert_allclose(g.displacement(),moved,atol=1e-10)
    print("Five close fingers and the wrist move independently and keep edits across cuts and slides.")


def double_fork():
    """Two Y joints sharing one open stem, with four independent rims."""
    p,q = split_pipe()
    p[:,2] += 2.5
    points, ids = np.unique(np.vstack((p,p*[1,1,-1])),axis=0,return_inverse=True)
    cells = ids.ravel()[np.vstack((q,q[:,::-1]+len(p)))]
    return points,cells


def check_double_fork():
    from types import SimpleNamespace
    from form_warp.core.cage_handles import Sections, Cage
    from .probe import edges_of

    p,q = double_fork()
    edges = np.unique(np.sort(np.stack((q,np.roll(q,1,axis=1)),axis=2).reshape(-1,2)),axis=0)
    faces = np.vstack((q[:,[0,1,2]],q[:,[0,2,3]]))
    tips = np.array([[x,0,z] for x in (-1.75,1.75) for z in (-4.75,4.75)])
    for e in (edges,edges_of(faces)):
        s = SimpleNamespace(V0=p, Vs=p, Es=e, Fs=faces, chosen=np.arange(len(p)),
                            sel=np.ones(len(p),bool), size=np.ptp(p,axis=0).max())
        axes,fit = Sections.infer(s)
        assert fit is not None, "lost the connected forks"
        g = Sections(s,axes,fit=fit)
        np.testing.assert_array_equal(g.displacement(),0)
        centers = g.C[g.rings].mean(1)
        assert len(g.end_grids()) == 4
        for tip in tips:
            k = np.linalg.norm(centers-tip,axis=1).argmin()
            np.testing.assert_allclose(centers[k],tip,atol=.02)
            g.C = g.C0.copy()
            g.C[g.rings[k],1] += .25
            motion = g.displacement()[:,1]
            rim = np.linalg.norm(p-tip,axis=1)<.38
            assert motion[rim].min() > .22
            np.testing.assert_array_equal(motion[(p[:,2]*tip[2]<0)|(p[:,0]*tip[0]<0)],0)

        # The connector is editable, but its two shared faces are not tips.
        g.C = g.C0.copy()
        waist = np.linalg.norm(centers,axis=1).argmin()
        g.C[g.rings[waist],0] += .30
        moved = g.displacement()
        assert moved[p[:,2]==0,0].min() > .28
        np.testing.assert_array_equal(moved[abs(p[:,2])>4],0)
        a,b = e.T
        strain = abs(moved[a,0]-moved[b,0])/np.linalg.norm(p[a]-p[b],axis=1)
        assert strain.max() < .4, strain.max()

        for axis,index in [(2,waist),(0,0),(1,0)]:
            values = g.cut_values(axis,index)
            preview = g.cut_preview(axis,index,values,g.posed_samples())
            ids = g.cut(axis,index,values)
            np.testing.assert_allclose(g.wires(ids),preview,atol=1e-10)
            g.slide_loop(axis,index+1,.25)
            np.testing.assert_allclose(g.displacement(),moved,atol=1e-10)
        g.refit()
        g.refit()
        box = Cage(s)
        g.transfer_to(box)
        box.transfer_to(g)
        g.resize(-1,index=waist+1)
        np.testing.assert_allclose(g.displacement(),moved,atol=1e-10)
    print("Four tips and the connecting stem edit independently through cuts, slides, Q and refit.")


def check_fork():
    from types import SimpleNamespace
    from form_warp.core.cage_handles import Sections, Cage

    p, faces = split_pipe()
    edges = np.unique(np.sort(np.stack((faces,np.roll(faces,1,axis=1)),axis=-1).reshape(-1,2)),axis=0)
    def build(points):
        s = SimpleNamespace(V0=points, Vs=points, Es=edges, chosen=np.arange(len(points)),
                            sel=np.ones(len(points),bool), size=np.ptp(points,axis=0).max())
        axes, fit = Sections.infer(s)
        assert axes is not None or fit is not None, "fork started with a box"
        return Sections(s, axes, fit=fit)

    g = build(p)
    np.testing.assert_array_equal(g.displacement(),0)
    centers = g.C[g.rings].mean(1)
    tips = np.array([[1.75,0,2.25],[-1.75,0,2.25],[0,0,-2.5]])
    rings = np.argmin(np.linalg.norm(centers[:,None]-tips,axis=2),axis=0)
    np.testing.assert_allclose(centers[rings], tips, atol=.015)
    for i,j in enumerate(rings):
        g.C[g.rings[j],2] += .35
        motion = g.displacement()
        for k,tip in enumerate(tips):
            end = np.linalg.norm(p-tip,axis=1) < (.6 if k==2 else .38)
            assert end.any()
            if i==k:
                assert np.min(motion[end,2])>.30
            else:
                np.testing.assert_array_equal(motion[end],0)
        g.C = g.C0.copy()
    # The six shared points translate the entire seam together, with
    # vanishing influence at all three tips and no abrupt first step.
    joint = np.flatnonzero((abs(g.C[:,0]) < .8) & (abs(g.C[:,2]) < .8))
    assert len(joint) == 6
    g.C[joint,1] += .20
    move = g.displacement()[:,1]
    seam = p[:,2] == 0
    np.testing.assert_allclose(move[seam],.20,atol=1e-12)
    np.testing.assert_array_equal(move[abs(p[:,2])>1.8],0)
    a,b = edges[seam[edges].any(1)].T
    slope = abs(move[a]-move[b])/np.linalg.norm(p[a]-p[b],axis=1)
    assert slope.max() < .1
    g.C = g.C0.copy()
    # Carry a change through a loop on one arm, through both layouts,
    # and through an independent across cut and refit.
    j = rings[0]
    g.C[g.rings[j],0] += .4
    changed = g.displacement()
    assert np.max(abs(changed[p[:,0]<0])) == 0
    for axis,index in [(2,j-1),(0,0),(1,0)]:
        values = g.cut_values(axis,index)
        preview = g.cut_preview(axis,index,values,g.posed_samples())
        ids = g.cut(axis,index,values)
        np.testing.assert_allclose(g.wires(ids),preview,atol=1.e-10)
        g.slide_loop(axis,index+1,.25)
        np.testing.assert_allclose(g.displacement(),changed,atol=1.e-10)
    old = g.C.copy()
    g.refit()
    np.testing.assert_allclose(g.displacement(),changed,atol=1.e-10)
    g.refit()
    np.testing.assert_array_equal(g.C,old)
    box = Cage(g.s)
    g.transfer_to(box)
    box.transfer_to(g)
    np.testing.assert_allclose(g.displacement(),changed,atol=1.e-10)
    g.resize(-1,index=j)
    np.testing.assert_allclose(g.displacement(),changed,atol=1.e-10)
    # A new section halfway to the split must retain full authority.
    g = build(p)
    for _ in range(2):
        ids = g.cut(2,0,g.cut_values(2,0))
        g.C[ids,0] += .1
        assert g.displacement()[:,0].max() > .095
        g.C[ids,0] -= .1
    print("All three tips move independently through cuts, slides, refit and Q.")


def return_bend():
    """A continuous quad sleeve whose two ends line up side by side."""
    t = np.linspace(-3, 3 + np.pi, 97)
    angle = t.clip(0, np.pi)
    center = np.stack((np.sin(angle) + t - angle, 0*t, np.cos(angle)), axis=1)
    center[t > np.pi, 0] *= -1
    u = np.arange(24) * (2*np.pi / 24)
    radius = .35 + .04*np.cos(t)
    radial = np.stack((np.sin(angle), 0*t, np.cos(angle)), axis=1)
    pts = center[:, None] + radius[:, None, None] * (
        np.cos(u)[None, :, None] * radial[:, None]
        + np.sin(u)[None, :, None] * np.array([0, 1, 0])
    )
    ids = np.arange(len(t)*len(u)).reshape(len(t), -1)
    edges = np.vstack((
        np.stack((ids, np.roll(ids, 1, axis=1)), -1).reshape(-1, 2),
        np.stack((ids[:-1], ids[1:]), -1).reshape(-1, 2),
    ))
    return pts.reshape(-1, 3), edges


def check_return_bend():
    from types import SimpleNamespace
    from form_warp.core.cage_handles import Sections

    p, edges = return_bend()
    def build(points, edges):
        s = SimpleNamespace(V0=points, Vs=points, Es=edges, chosen=np.arange(len(points)),
                            sel=np.ones(len(points),bool), size=np.ptp(points,axis=0).max())
        axes, fit = Sections.infer(s)
        return Sections(s, axes, fit=fit)

    # Shuffle vertex and edge order to rule out following mesh indices.
    rng = np.random.default_rng(7)
    order = rng.permutation(len(p))
    g = build(p[order], np.argsort(order)[rng.permutation(edges)])
    centers = g.C[g.rings].mean(1)
    tip = np.argmin(np.linalg.norm(centers-[-3,0,1],axis=1))
    np.testing.assert_allclose(centers[tip], [-3,0,1], atol=1e-5)
    assert centers[:,0].max() > .9
    assert np.min(np.linalg.norm(centers-[-3,0,-1],axis=1)) < 1e-5
    g.C[g.rings[tip],2] += .25
    moved = g.displacement()[np.argsort(order)]
    np.testing.assert_allclose(moved[:24], np.tile([0,0,.25], (24,1)), atol=1.e-10)
    np.testing.assert_array_equal(moved[p[:,2] < 0], 0)
    cut = g.cut_values(2,1)
    guide = g.cut_preview(2,1,cut,g.posed_samples())
    ids = g.cut(2,1,cut)
    np.testing.assert_allclose(g.wires(ids), guide, atol=1e-10)
    g.slide_loop(2,2,.4)
    g.refit()
    g.refit()
    g.resize(-1,index=2)
    np.testing.assert_allclose(g.displacement()[np.argsort(order)], moved, atol=1.e-10)
    print("A swept cage follows the return bend and keeps the opposite leg fixed.")


def vessel():
    """A wide belly, a narrow neck and a flaring rim."""
    t = np.linspace(0, 1, 81)
    theta = np.arange(32)*2*np.pi/32
    radius = .44 + .82*np.exp(-((t-.32)/.245)**2) + .29*ramp((t-.83)/.17)
    x = radius[:,None]*np.cos(theta)
    y = radius[:,None]*np.sin(theta)
    p = np.stack([x,y,np.broadcast_to(4*t[:,None],x.shape)],axis=-1).reshape(-1,3)
    ring = np.arange(len(p)).reshape(len(t),-1)
    edges = np.vstack((np.column_stack((ring.ravel(),np.roll(ring,1,axis=1).ravel())),
                       np.column_stack((ring[:-1].ravel(),ring[1:].ravel()))))
    return p,edges


def check_profiles():
    from types import SimpleNamespace
    from form_warp.core.cage_handles import Sections, Cage

    p,edges = vessel()

    def fit(points, links=edges):
        s = SimpleNamespace(V0=points,Vs=points,Es=links,E=links,chosen=np.arange(len(points)),
                            sel=np.ones(len(points),bool),size=np.ptp(points,axis=0).max())
        axes, profile = Sections.infer(s)
        return Sections(s,axes,fit=profile)

    g = fit(p)
    centers = g.C[g.rings].mean(1)
    assert 4 <= g.n <= 6
    neck = np.argmin(abs(centers[:,2]-3.2))
    belly = np.argmin(abs(centers[:,2]-1.28))
    assert abs(centers[neck,2]-3.2)<.32 and abs(centers[belly,2]-1.28)<.25
    radii = np.linalg.norm(g.C[g.rings[:,0]]-centers,axis=1)
    assert radii[neck] < .5*radii[belly]
    t = np.deg2rad(37)
    c,s = np.cos(t),np.sin(t)
    rotation = np.array([[c,0,s],[0,1,0],[-s,0,c]])
    moved = fit(p@rotation + [2,-3,7])
    np.testing.assert_allclose(moved.C,g.C@rotation+[2,-3,7],atol=1.e-5)
    np.testing.assert_array_equal(g.displacement(),0)
    g.C[g.rings[neck],0] += .15
    edited = g.displacement()
    assert np.min(edited[abs(p[:,2]-centers[neck,2])<.05,0]) > .14
    assert np.max(abs(edited[p[:,2]==0])) < 1.e-10
    np.testing.assert_array_equal(edited[p[:,2] < centers[belly,2]-.01],0)
    assert np.min(edited[:,0]) >= -1.e-12
    # The new loop should follow the drawn rail across a changing section.
    idx = min(neck,belly)
    cut = g.cut_values(2,idx)
    preview = g.cut_preview(2,idx,cut,g.posed_samples())
    selected = g.cut(2,idx,cut)
    np.testing.assert_allclose(g.wires(selected),preview,atol=1.e-10)
    np.testing.assert_allclose(g.displacement(),edited,atol=1.e-10)
    expected = g.slide_preview(2,idx+1,.35,g.posed_samples()).C
    g.slide_loop(2,idx+1,.35)
    np.testing.assert_allclose(g.C,expected)
    old = g.C.copy()
    g.refit()
    np.testing.assert_allclose(g.displacement(),edited,atol=1.e-10)
    g.refit()
    np.testing.assert_array_equal(g.C,old)
    box = Cage(g.s)
    g.transfer_to(box)
    box.transfer_to(g)
    np.testing.assert_array_equal(g.C,old)
    np.testing.assert_allclose(g.displacement(),edited,atol=1.e-10)
    # The inserted control should follow the fitted frame on an ordinary
    # vessel too, and leave a nearly coincident disconnected layer alone.
    vertex = np.linalg.norm(p - [-.6, -1, 1.85], axis=1).argmin()
    def lift(guide, step):
        handle = guide.add_surface_handle(vertex)
        guide.C[handle] += step
        return guide.displacement()

    step = np.array([.1, .2, .1])
    delta = lift(fit(p), step)
    assert np.linalg.norm(delta[vertex]) > .1
    np.testing.assert_allclose(lift(moved, step @ rotation), delta @ rotation, atol=1e-6)
    pair = fit(np.vstack((p, .999 * p)), np.vstack((edges, edges + len(p))))
    response = lift(pair, step)
    assert np.linalg.norm(response[vertex]) > .1
    np.testing.assert_array_equal(response[len(p):], 0)
    print("Variable-width cage keeps shape through cuts, slides, refit and box switching.")


def check_protection_geometry():
    from form_warp.core.mesh_graph import protection_geometry

    # Two quads and a loose wire. Leave the right quad unfilled, with a
    # pinned top edge, and keep one pin isolated at the far end of the wire.
    edges = np.array([[0,1], [1,2], [3,4], [4,5], [0,3], [1,4], [2,5], [5,6], [6,7]])
    triangles = np.array([[0,1,4], [0,4,3], [1,2,4], [2,5,4]], dtype=np.int32)
    polygons = np.array([0,0,1,1])
    mask = np.array([True, True, True, True, True, False, False, True])
    faces, lines, dots = protection_geometry(edges, triangles, polygons, mask)
    np.testing.assert_array_equal(faces, triangles[:2])
    assert sorted(tuple(sorted(line)) for line in lines) == [(0,1), (0,3), (1,2), (1,4), (3,4)]
    np.testing.assert_array_equal(dots, [7])

    # Opposite corners do not draw a tessellation diagonal between them.
    mask[:] = False
    mask[[0,4]] = True
    faces, lines, dots = protection_geometry(edges, triangles, polygons, mask)
    assert not len(faces) and not len(lines)
    np.testing.assert_array_equal(dots, [0,4])


if __name__ == "__main__":
    check_protection_geometry()
    check_fan()
    check_double_fork()
    check_round_ends()
    check_triangles()
    check_fork()
    check_return_bend()
    check_profiles()
    check_sections()
    main()
    check_folded_binding()
    print("\nArtist marks and independently bound lining at 10 mm median crest lift.")
    for variant in (0, 1):
        protected_shell_trial(variant)
