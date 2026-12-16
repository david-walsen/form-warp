"""Drive the installed Form Warp extension in a real Blender window."""
import importlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import tomllib
import traceback
from zipfile import ZipFile

import bmesh
import bpy
import gpu
import numpy as np
from bpy_extras import view3d_utils
from mathutils import Vector

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(here)))
from tests.warp import probe, sheet_probe

checks = []


def check(label, ok, detail=""):
    checks.append({"check": label, "passed": bool(ok), "detail": str(detail)})
    if not ok:
        raise AssertionError(f"{label}: {detail}")


def version_key(value):
    """Order the stable and release-candidate versions used by this package."""
    base, _, rc = value.partition("-rc.")
    return tuple(map(int, base.split("."))), not rc, int(rc or 0)


def install(archive, previous=None):
    """Use Blender's installer and verify the package it enabled in this profile."""
    import addon_utils

    repo = next(r for r in bpy.context.preferences.extensions.repos if r.module == "user_default")
    namespace = f"bl_ext.{repo.module}.form_warp"
    with ZipFile(archive) as package:
        info = tomllib.loads(package.read("blender_manifest.toml").decode())
        version = info["version"]
        check("stable warp package ID", info["id"] == "form_warp", version)
        if archive == os.environ["FORM_WARP_ZIP"]:
            check("extension is listed as Form Warp", info["name"] == "Form Warp", info["name"])
        if previous:
            old = version_key(previous)
            new = version_key(version)
            check("upgrade targets a newer release", new > old, f"{previous} to {version}")
        result = bpy.ops.extensions.package_install_files(filepath=archive, repo=repo.module,
                                                          enable_on_install=True)
        check(f"Blender installed and enabled {version}",
              result == {"FINISHED"} and addon_utils.check(namespace)[1], result)
        module = importlib.import_module(namespace)
        root = Path(module.__file__).resolve().parent
        profile = Path(os.environ["FORM_WARP_RUNNER_STATE"]).resolve()
        check("installed in disposable profile", root.is_relative_to(profile), root)
        changed = [entry.filename for entry in package.infolist() if not entry.is_dir()
                   and (root / entry.filename).read_bytes() != package.read(entry)]
        check(f"installed files match {version}", not changed, changed)
    return module, version


archive = os.environ.get("FORM_WARP_ZIP")
previous = None
if older := os.environ.get("FORM_WARP_UPGRADE_FROM"):
    if not archive:
        raise ValueError("FORM_WARP_UPGRADE_FROM requires FORM_WARP_ZIP")
    extension, previous = install(older)
    if version_key(previous) < version_key("0.1.6"):
        # Older packages have no preferences to carry through the upgrade.
        extension, _ = install(archive, previous)
        previous = None
elif archive:
    extension, _ = install(archive)
else:
    import form_warp as extension
    extension.register()
tool = importlib.import_module(extension.__name__ + ".adapters.controller")
window = bpy.context.window
area = next(a for a in window.screen.areas if a.type == "VIEW_3D")
region = next(r for r in area.regions if r.type == "WINDOW")


def context():
    return bpy.context.temp_override(window=window, area=area, region=region)


def send(key, value=None, at=None, ctrl=False, shift=False, alt=False):
    x, y = (region.width // 2, region.height // 2) if at is None else at
    for phase in ((value,) if value else ("NOTHING",) if key == "MOUSEMOVE" else ("PRESS",) if key.startswith("WHEEL") else ("PRESS", "RELEASE")):
        window.event_simulate(type=key, value=phase, ctrl=ctrl, shift=shift, alt=alt, x=int(round(region.x + x)), y=int(round(region.y + y)))


def strip_position(key):
    """Center of a visible command in the real viewport."""
    with context():
        item = next(b for b in tool.overlay.strip(tool.host.active, bpy.context) if b.key == key)
    return np.array((item.x + item.w / 2, item.y + item.h / 2))


def check_key_group(name, group, *commands):
    """Each requested key must appear once, under the expected heading."""
    columns = tool.overlay.shortcuts(tool.host.active)
    entries = [(heading, row) for col in columns for heading, rows in col for row in rows]
    for key, label in commands:
        found = [heading for heading, row in entries if row.key == key and row.label == label]
        check(f"{name} lists {key} {label} under {group}", found == [group], found)


def check_protection_keys(name):
    check_key_group(name, "Protection", ("P", "Hold for border"), ("L", "Hold for loop"),
                    ("Ctrl+drag", "Protect through mesh"), ("+ Shift", "Erase protection"),
                    ("E", "Protection fade"), ("Alt+P", "Clear protection"))


def guide_tools():
    with context():
        return [b.label for b in tool.overlay.strip(tool.host.active, bpy.context) if b.key != "G"]


def coords(obj):
    bm = bmesh.from_edit_mesh(obj.data)
    return np.array([v.co[:] for v in bm.verts])


def make(name, V, F, select):
    if bpy.context.mode != "OBJECT":                 # removing an object in Edit Mode leaks its edit mesh
        with context():
            bpy.ops.object.mode_set(mode="OBJECT")
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(V.tolist(), [], F if isinstance(F, list) else F.tolist())
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    with context():
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_mode(type="VERT")
    bm = bmesh.from_edit_mesh(mesh)
    bm.verts.ensure_lookup_table()
    for v in bm.verts:
        v.select = bool(select[v.index])
    bm.select_flush_mode()
    bmesh.update_edit_mesh(mesh)
    with context():
        bpy.ops.view3d.view_all()
        bpy.ops.ed.undo_push(message="fixture ready")
    return obj


def control_on_screen(obj, k):
    """Where the tool's k-th control sits in the region (same inference as the tool), and how many there are."""
    C = tool.EditMesh(obj.data).session.guide.C0
    p = view3d_utils.location_3d_to_region_2d(region, area.spaces.active.region_3d, obj.matrix_world @ Vector(C[k]))
    return p.x, p.y, len(C)


def dial(key, pixels, keep=True, **modifiers):
    """Press an adjust key, move the mouse sideways, then keep or put back."""
    x, y = region.width // 2, region.height // 2
    send(key, **modifiers)
    yield
    send("MOUSEMOVE", at=(x + pixels, y))
    yield
    field = tool.host.active.adjustment_field
    send("LEFTMOUSE" if keep else "RIGHTMOUSE", "PRESS", (x + pixels, y))
    yield
    return field


def drag(x, y, dx, dy):
    send("LEFTMOUSE", "PRESS", (x, y))
    yield
    send("MOUSEMOVE", at=(x + dx, y + dy))
    yield
    send("LEFTMOUSE", "RELEASE", (x + dx, y + dy))
    yield


def controls():
    """The running tool's controls, in world coordinates."""
    M = np.array(tool.host.active.to_world)
    return tool.host.active.s.guide.C @ M[:3, :3].T + M[:3, 3]


def to_screen(p):
    return np.array(view3d_utils.location_3d_to_region_2d(region, area.spaces.active.region_3d, Vector(p))[:])


def transform(obj, key, at, dx, dy, constrain=(), shift=False):
    """Press G, R or S at `at`, maybe constrain, move the mouse by (dx, dy); return the controls and mesh, then put them back."""
    send(key, at=at)
    for axis in constrain:
        send(axis[-1], at=at, shift=axis.startswith("Shift"))
    yield
    send("MOUSEMOVE", at=(at[0] + dx, at[1] + dy), shift=shift)
    yield
    result = controls(), coords(obj)
    send("RIGHTMOUSE", "PRESS", (at[0] + dx, at[1] + dy))
    yield
    return result


def start(label):
    with context():
        check(label, bpy.ops.mesh.form_warp("INVOKE_DEFAULT") == {"RUNNING_MODAL"})


def shot(name):
    if os.environ.get("FORM_WARP_SHOTS"):
        with context():
            bpy.ops.screen.screenshot(filepath=os.path.join(os.environ["FORM_WARP_SHOTS"], name + ".png"))
        yield


def covered_rim(point):
    """Cover a pinned edge with a separate opaque object and sample the visible stroke."""
    view = area.spaces.active.region_3d
    center = to_screen(point)
    depth = Vector(point) + view.view_rotation @ Vector((0, 0, 0.8))
    corners = [view3d_utils.region_2d_to_location_3d(region, view, center + offset, depth)
               for offset in ((-50, -50), (50, -50), (50, 50), (-50, 50))]
    mesh = bpy.data.meshes.new("Rim cover")
    mesh.from_pydata(corners, [], [(0, 1, 2, 3)])
    cover = bpy.data.objects.new("Rim cover", mesh)
    bpy.context.collection.objects.link(cover)
    try:
        yield
        yield from shot("covered_rim")
        x, y = np.rint(center).astype(int)
        patch = viewport_pixels()[y-12:y+13, x-12:x+13]
        blue = patch[:, :, 2] - patch[:, :, 0] > .15
        check("protected rim stays blue behind another object", blue.sum() >= 12, blue.sum())
    finally:
        bpy.data.objects.remove(cover, do_unlink=True)
        bpy.data.meshes.remove(mesh)
    yield


def quads(nx, ny):
    return [[y * nx + x, y * nx + x + 1, (y + 1) * nx + x + 1, (y + 1) * nx + x] for y in range(ny - 1) for x in range(nx - 1)]


def flat_sheet(n=31, spacing=0.1, seed=3):
    """A flat n x n vertex sheet, jittered inside, quads split along random diagonals; and each vertex's grid (i, j)."""
    rng = np.random.default_rng(seed)
    i, j = (a.ravel() for a in np.meshgrid(np.arange(n), np.arange(n), indexing="ij"))
    ij = np.column_stack([i, j]).astype(float)
    inside = (i > 0) & (i < n - 1) & (j > 0) & (j < n - 1)
    ij[inside] += rng.uniform(-0.3, 0.3, (inside.sum(), 2))
    cells = np.array([[a * n + b, (a + 1) * n + b, (a + 1) * n + b + 1, a * n + b + 1] for a in range(n - 1) for b in range(n - 1)])
    return np.column_stack([ij * spacing, np.zeros(n * n)]), sheet_probe.triangles(cells, rng.random(len(cells)) < 0.5), i, j


def lift(at, pixels):
    """G, then Z, then the mouse moved `pixels` up the Z axis as drawn at `at`; kept."""
    up = to_screen(np.array(at) + (0, 0, 1)) - to_screen(at)
    end = np.round(middle() + pixels * up / np.linalg.norm(up))
    send("G", at=middle())
    send("Z", at=middle())
    yield
    send("MOUSEMOVE", at=end)
    yield
    send("LEFTMOUSE", "PRESS", end)
    yield


def middle():
    return np.array((region.width // 2, region.height // 2))


def history(steps=1, redo=False):
    for _ in range(steps):
        send("Z", ctrl=True, shift=redo)
        yield


def compare(obj, base):
    preview, layout = coords(obj), controls()
    send("TAB", "PRESS")
    yield
    check("hold Tab shows the original mesh", np.array_equal(coords(obj), base)
          and "Original mesh" in " ".join(tool.host.active.hud()))
    send("BACK_SPACE")
    yield
    send("TAB", "RELEASE")
    yield
    check("release Tab restores the exact edit and ignores reset during comparison",
          np.array_equal(coords(obj), preview) and np.array_equal(controls(), layout))


def try_refit(obj, name):
    before, mesh = controls(), coords(obj)
    selected = tool.host.active.selected.copy()
    send("F", shift=True)
    yield
    fitted = controls()
    check(name + " refit redistributes the existing controls in one gesture",
          before.shape == fitted.shape and np.max(abs(fitted-before)) > .001
          and np.array_equal(coords(obj), mesh) and np.array_equal(selected, tool.host.active.selected)
          and "Shift+F Restore previous fit" in " ".join(tool.host.active.hud()), tool.host.active.hud())
    send("A")
    yield
    check(name + " refit survives reevaluation", np.array_equal(coords(obj), mesh))
    yield from dial("F", 28, keep=False)
    check(name + " cancelled Reach leaves refit comparison available",
          "Shift+F Restore previous fit" in " ".join(tool.host.active.hud()) and np.array_equal(coords(obj), mesh))
    yield from lift(fitted[0], 23)
    check(name + " edit uses the new fit and ends comparison",
          np.max(abs(coords(obj)-mesh)) > .01 and "Shift+F Refit guide" in " ".join(tool.host.active.hud()))
    yield from history()
    check(name + " undo edit restores fit comparison", np.array_equal(coords(obj), mesh)
          and np.array_equal(controls(), fitted) and "Shift+F Restore previous fit" in " ".join(tool.host.active.hud()))
    yield from history()
    check(name + " undo refit restores prior layout and selection",
          np.array_equal(controls(), before) and np.array_equal(selected, tool.host.active.selected))
    yield from history(1, redo=True)
    check(name + " redo refit", np.array_equal(controls(), fitted) and np.array_equal(coords(obj), mesh))
    send("F", shift=True)
    yield
    check(name + " second Shift+F restores the exact prior layout",
          np.array_equal(controls(), before) and np.array_equal(coords(obj), mesh))
    yield from history(2)


def inspect_influence(obj, name, k):
    """A real mouse hover should settle without a click or another mouse move."""
    op = tool.host.active
    base, before, selection = coords(obj), controls(), op.selected.copy()
    history_size = len(op.history.undo), len(op.history.redo)
    send("MOUSEMOVE", at=to_screen(before[k]))
    yield
    deadline = time.monotonic()+4
    while op.hover_timer is not None and time.monotonic() < deadline:
        yield
    field = op.hover.field(time.monotonic())
    check(name+" hover shows local influence", field is not None and field.max() > .2
          and field.min() < .1 and np.isfinite(field).all() and op.hover_timer is None)
    check(name+" hover preserves geometry, selection and history", np.array_equal(base, coords(obj))
          and np.array_equal(before, controls()) and np.array_equal(selection, op.selected)
          and history_size == (len(op.history.undo),len(op.history.redo)))
    yield from shot(name+"-influence")


def partial_write(obj):
    """Fail before the mesh update, then recover even the first changed vertex."""
    base = coords(obj)
    mesh = tool.EditMesh(obj.data)
    original = mesh._write

    def fail(points):
        mesh.bm.verts[0].co = points[0]
        raise RuntimeError("injected write failure")

    mesh._write = fail
    try:
        with np.testing.assert_raises_regex(RuntimeError, "injected write failure"):
            mesh.publish(base + [0., 0., 1.])
    finally:
        mesh._write = original
    check("fault reached the mesh without accepting a partial edit",
          not np.array_equal(base, coords(obj)) and np.array_equal(mesh.session.shown, base))
    mesh.cancel()
    check("cancel repairs every vertex after an interrupted write", np.array_equal(base, coords(obj)))


def save_preview(obj, baseline):
    """Inspect mesh data read back from a real copy saved mid-gesture."""
    path = os.path.join(os.environ["FORM_WARP_RUNNER_STATE"], f"mid-warp-{len(checks)}.blend")
    shown, handles = coords(obj), controls()
    with context():
        check("save a copy during Warp", bpy.ops.wm.save_as_mainfile(
            filepath=path, copy=True, check_existing=False) == {"FINISHED"})
    yield
    check("saving preserves the visible mesh and controls",
          np.array_equal(coords(obj), shown) and np.array_equal(controls(), handles))
    with bpy.data.libraries.load(path) as (_, target):
        target.meshes = [obj.data.name]
    saved = target.meshes[0]
    try:
        stored = np.array([v.co[:] for v in saved.vertices])
        check("saved mesh contains the original coordinates", np.array_equal(stored, baseline),
              np.max(np.abs(stored - baseline)))
    finally:
        bpy.data.meshes.remove(saved)


def failed_save(obj, base, moved):
    """Blender can reach save_pre and then fail before writing a file."""
    overlay = area.spaces.active.overlay
    observed = []

    def at_save(*_):
        observed.append(overlay.show_overlays and np.array_equal(coords(obj), base))

    # A file cannot be the parent directory, even with elevated permissions.
    blocker = Path(os.environ["FORM_WARP_RUNNER_STATE"]) / "not-a-directory"
    blocker.touch()
    bpy.app.handlers.save_pre.append(at_save)
    try:
        with context():
            try:
                outcome = bpy.ops.wm.save_as_mainfile(
                    filepath=str(blocker / "failed-save.blend"), copy=True, check_existing=False)
            except RuntimeError as error:
                check("Blender reports the failed save", "failed-save.blend" in str(error), error)
            else:
                check("Blender refuses the invalid destination", outcome == {"CANCELLED"})
    finally:
        bpy.app.handlers.save_pre.remove(at_save)
    yield
    check("save failure saw original mesh and overlay setting", observed == [True])
    check("failed save resumes the accepted edit and temporary overlay setting",
          tool.host.active is not None and not overlay.show_overlays and np.array_equal(coords(obj), moved))


def overlay_toggle():
    """Visibility is local to the view. Blender keeps evaluating the real object."""
    view = area.spaces.active
    overlay = view.overlay
    initial = overlay.show_overlays
    x, _, _, _, faces = sheet_probe.fixture("quad", 13, 13)
    obj = make("visible", x, faces, np.ones(len(x), bool))
    modifier = obj.modifiers.new("Thickness", "SOLIDIFY")
    modifier.thickness = .04
    modifier.show_in_editmode = True
    overlay.show_overlays = True
    yield

    def evaluated():
        mesh = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
        return np.array([v.co[:] for v in mesh.vertices])

    before = evaluated()
    base = coords(obj)
    shading = view.shading.type
    start("warp with a live modifier")
    yield
    check_key_group("Sheet", "Session", ("Shift+Alt+Z", "Toggle overlays"))
    send("G", at=middle())
    yield
    send("Z", shift=True, alt=True)
    yield
    send("MOUSEMOVE", at=middle() + (48, 24))
    yield
    send("LEFTMOUSE", "PRESS", middle() + (48, 24))
    yield
    moved = coords(obj)
    check("toggle during grab preserves shading and evaluates the original modified object",
          not overlay.show_overlays and view.shading.type == shading and len(bpy.data.objects) == 1
          and len(before) == 2 * len(base) and np.max(abs(evaluated() - before)) > .01
          and np.max(abs(moved[:, :2] - base[:, :2])) > .01)
    yield from shot("clean-sheet")
    yield from failed_save(obj, base, moved)
    send("RET")
    yield
    check("Apply restores overlays without changing the edit",
          overlay.show_overlays and np.array_equal(moved, coords(obj)))
    overlay.show_overlays = False
    start("warp with overlays already hidden")
    yield
    send("Z", shift=True, alt=True)
    yield
    check("hidden overlays can be revealed", overlay.show_overlays)
    send("ESC")
    yield
    check("Cancel restores initially hidden overlays", not overlay.show_overlays)
    overlay.show_overlays = initial


def reopen_edit():
    """Open the saved copy with an uncommitted warp still running."""
    global window, area, region
    v, f, _ = probe.tube("arc")
    obj = make("reopen", v, f, np.ones(len(v), bool))
    yield
    base = coords(obj)
    overlays = area.spaces.active.overlay.show_overlays
    start("start a warp before file load")
    yield
    send("Z", shift=True, alt=True)
    yield
    yield from drag(*to_screen(controls()[1]), 50, 40)
    check("live edit before reopening", np.max(abs(coords(obj) - base)) > .05)
    path = os.path.join(os.environ["FORM_WARP_RUNNER_STATE"], "reopen.blend")
    with context():
        check("save before file load", bpy.ops.wm.save_as_mainfile(
            filepath=path, copy=True, check_existing=False) == {"FINISHED"})
    yield
    with context():
        check("saving resumes the temporary overlay setting", area.spaces.active.overlay.show_overlays != overlays)
        check("open the copy during Warp", bpy.ops.wm.open_mainfile(filepath=path) == {"FINISHED"})
    yield
    window = bpy.context.window_manager.windows[0]
    area = next(a for a in window.screen.areas if a.type == "VIEW_3D")
    region = next(r for r in area.regions if r.type == "WINDOW")
    obj = bpy.data.objects["reopen"]
    check("saved file retains original overlays", area.spaces.active.overlay.show_overlays == overlays)
    check("file load restores the original mesh", obj.mode == "EDIT" and np.array_equal(coords(obj), base))
    start("a new Warp starts after file load")
    yield
    yield from drag(*to_screen(controls()[1]), 45, 32)
    check("the reopened mesh accepts edits", np.max(abs(coords(obj) - base)) > .05)
    send("ESC")
    yield
    check("new edit cancels after file load", np.array_equal(coords(obj), base))


def transformed_edits():
    """Run the same world gesture with the reflection baked and unapplied."""
    view = area.spaces.active.region_3d
    grid, uv, _, _, faces = sheet_probe.fixture("quad", 25, 25)
    grid[:, 2] = .24 * np.sin(uv[:, 0]*np.pi) + .055 * np.sin(uv[:, 1]*np.pi)
    patch = (abs(uv-.5) <= .375).all(1)
    tube, triangles, _ = probe.tube("arc", nu=65, nv=20)
    for name, points, polygons, mask in (
        ("Sheet", grid, faces, patch),
        ("Curve", tube, triangles, np.ones(len(tube), bool)),
        ("Cage", tube, triangles, np.ones(len(tube), bool)),
    ):
        for baked in (True, False):
            scale = np.ones(3) if baked else np.array([-2., .5, 4.])
            obj = make("mirror", points / scale, polygons, mask)
            obj.scale = scale
            view.view_location = points.mean(0)
            view.view_distance = 2 * np.ptp(points, axis=0).max()
            yield
            base = coords(obj)
            with context():
                op = bpy.ops.mesh.form_warp_with_cage if name == "Cage" else bpy.ops.mesh.form_warp
                check(name + " starts on scaled geometry", op("INVOKE_DEFAULT") == {"RUNNING_MODAL"})
            yield
            handles = controls()
            if baked:
                reference = handles
            else:
                check(name + " world handles agree before and after applying scale",
                      handles.shape == reference.shape and np.allclose(handles, reference, atol=2e-6))
            k = len(handles)//2
            send("LEFTMOUSE", at=to_screen(handles[k]))
            yield
            yield from lift(handles[k], 32)
            if name == "Sheet":
                yield from dial("F", 65)
            moved = coords(obj)*scale
            check(name + " lift moves vertices", np.max(abs(moved-base*scale)) > .01)
            if baked:
                target = moved
            else:
                check(name + " scaled lift matches baked geometry", np.max(abs(moved-target)) < 3e-6)
            send("ESC")
            yield
            check(name + " cancel restores local coordinates exactly", np.array_equal(base, coords(obj)))


def parented_edits():
    """Shear, reflection and a distant origin must survive a full native undo step."""
    view = area.spaces.active.region_3d
    grid, _, _, _, faces = sheet_probe.fixture("quad", 25, 25)
    tube, tri, _ = probe.tube("arc", nu=65, nv=20)
    for name, points, polygons in (("Sheet", grid, faces), ("Curve", tube, tri), ("Cage", tube, tri)):
        obj = make("parented", points, polygons, np.ones(len(points), bool))
        parent = bpy.data.objects.new("parent", None)
        bpy.context.collection.objects.link(parent)
        obj.parent = parent
        parent.location = (65536., -131072., 32768.)
        parent.scale = (1.42, .83, 1.15)
        obj.rotation_euler.z = .31
        obj.scale.x = -1
        window.view_layer.update()
        world = np.array(obj.matrix_world)
        linear = world[:3, :3]
        view.view_location = linear @ points.mean(0) + world[:3, 3]
        view.view_distance = 2.3 * np.ptp(points @ linear.T, axis=0).max()
        yield
        base = coords(obj)
        with context():
            bpy.ops.ed.undo_push(message="parented mesh")
            op = bpy.ops.mesh.form_warp_with_cage if name == "Cage" else bpy.ops.mesh.form_warp
            check(name + " starts under parent shear", op("INVOKE_DEFAULT") == {"RUNNING_MODAL"})
        yield
        check(name + " neutral under parent shear", np.array_equal(coords(obj), base))
        at = controls()[len(controls())//2]
        send("LEFTMOUSE", at=to_screen(at))
        yield
        yield from lift(at, 34)
        moved = coords(obj)
        send("RET")
        yield
        check(name + " Apply keeps the parented preview", tool.host.active is None
              and np.max(abs(moved-base)) > .005 and np.array_equal(coords(obj), moved))
        with context():
            bpy.ops.ed.undo()
        yield
        restored = bpy.data.objects["parented"]
        check(name + " one Undo restores local coordinates and world transform",
              np.array_equal(coords(restored), base) and np.array_equal(restored.matrix_world, world))


def viewport_interruption():
    """Input in another view must not start an invisible grab in the first."""
    global region
    other = next(a for a in window.screen.areas if a.type == "PROPERTIES")
    x, _, _, _, cells = sheet_probe.fixture("quad", 13, 13)
    obj = make("views", x, cells, np.ones(len(x), bool))
    other.type = "VIEW_3D"
    try:
        yield
        base = coords(obj)
        start("warp with two 3D views")
        yield
        yield from lift(controls()[4], 42)
        moved = coords(obj)
        original = area.spaces.active.overlay.show_overlays
        untouched = other.spaces.active.overlay.show_overlays
        send("Z", shift=True, alt=True)
        yield
        check("only the initiating view toggles", area.spaces.active.overlay.show_overlays != original
              and other.spaces.active.overlay.show_overlays == untouched)
        check("first view has a preview", np.max(abs(moved-base)) > .01)
        there = np.array((other.x + other.width//2 - region.x, other.y + other.height//2 - region.y))
        send("G", at=there)
        yield
        send("MOUSEMOVE", at=there+[32, 32])
        yield
        check("a second viewport cannot grab the first view's handles",
              tool.host.active is not None and np.array_equal(coords(obj), moved))
        area.type = "TEXT_EDITOR"
        yield
        send("MOUSEMOVE", at=there)
        yield
        check("replacing the owning viewport restores the original mesh",
              tool.host.active is None and np.array_equal(coords(obj), base))
    finally:
        area.type = "VIEW_3D"
        other.type = "PROPERTIES"
    yield
    region = next(r for r in area.regions if r.type == "WINDOW")
    check("interrupted view restores overlays", area.spaces.active.overlay.show_overlays == original)
    start("a fresh warp starts in the restored viewport")
    yield
    send("ESC")
    yield
    yield from narrow_reference()


def narrow_reference():
    """Wrapping a tip must not move the shortcut out from under the pointer."""
    global area, region
    with context():
        bpy.ops.screen.area_split(direction="VERTICAL", factor=.345)
    yield
    area = min((a for a in window.screen.areas if a.type == "VIEW_3D"), key=lambda a: a.width)
    region = next(r for r in area.regions if r.type == "WINDOW")
    start("start Sheet in a narrow split view")
    yield
    send("H")
    yield
    yield
    op = tool.host.active
    panel = op.help_bounds
    check("shortcut reference fits inside the split view",
          panel.x + panel.w <= region.width and panel.y + panel.h <= region.height)
    row = next(r for r in op.help_rows if r.key == "D")
    send("MOUSEMOVE", at=(row.x + row.w / 2, row.y + row.h / 2))
    yield
    deadline = time.monotonic() + 3
    while op.hover_timer is not None and time.monotonic() < deadline:
        yield
    yield
    check("wrapped Detail help leaves the reference and key in place",
          "Fine height" in op.hud()[0] and op.help_bounds == panel and row in op.help_rows)
    yield from shot("split-keys")
    send("ESC")
    yield
    send("ESC")
    yield


def changed_connections():
    v, f, _ = probe.tube("arc", nu=41, nv=12)
    obj = make("rewired", v, f, np.ones(len(v), bool))
    mesh = tool.EditMesh(obj.data)
    base = coords(obj)
    mesh.publish(base + [0., 0., .2])
    edge = next(e for e in mesh.bm.edges if e.is_manifold)
    rotated = bmesh.ops.rotate_edges(mesh.bm, edges=[edge], use_ccw=False)
    check("rewire one diagonal without changing counts", len(rotated["edges"]) == 1
          and (len(mesh.bm.verts), len(mesh.bm.edges), len(mesh.bm.faces)) == mesh.counts)
    with np.testing.assert_raises_regex(RuntimeError, "topology changed"):
        mesh.apply()
    mesh.cancel()
    check("rejected warp restores the original vertices", np.array_equal(coords(obj), base))


def mesh_ownership():
    """Two edit meshes, one linked copy and a change of object transform."""
    x, _, _, _, cells = sheet_probe.fixture("quad", 13, 13)
    obj = make("source", x, cells, np.ones(len(x), bool))
    with context():
        bpy.ops.object.mode_set(mode="OBJECT")
    linked = obj.copy()
    separate = obj.copy()
    separate.data = obj.data.copy()
    for other in (linked, separate):
        bpy.context.collection.objects.link(other)
    separate.select_set(True)
    with context():
        bpy.ops.object.mode_set(mode="EDIT")
    yield
    base, untouched = coords(obj), coords(separate)
    start("start with two edit meshes and a shared datablock")
    yield
    yield from lift(controls()[4], 48)
    check("only the active mesh and its linked copy change",
          np.max(abs(coords(obj)-base)) > .01 and np.array_equal(coords(obj), coords(linked))
          and np.array_equal(coords(separate), untouched))
    obj.scale.x *= 1.2
    window.view_layer.update()
    send("MOUSEMOVE")
    yield
    check("a change in transform withdraws the warp and preserves the outside transform",
          tool.host.active is None and np.array_equal(coords(obj), base)
          and abs(obj.scale.x - 1.2) < 1e-6 and np.array_equal(coords(separate), untouched))


def key_boundaries():
    """A forced mode exit must not bake the preview into shape keys."""
    for active in (0, 1):
        x, _, _, _, cells = sheet_probe.fixture("quad", 13, 13)
        obj = make("keys", x, cells, np.ones(len(x), bool))
        with context():
            bpy.ops.object.mode_set(mode="OBJECT")
        basis = obj.shape_key_add(name="Basis")
        key = obj.shape_key_add(name="Arch")
        key.data[6].co.z = .125
        def keys():
            return np.array([[v.co[:] for v in block.data] for block in (basis, key)])
        before = keys()
        obj.active_shape_key_index = active
        obj.use_shape_key_edit_mode = True
        with context():
            bpy.ops.object.mode_set(mode="EDIT")
        yield
        # Blender may set an unanimated key to one when entering Edit Mode.
        key.value = 0
        start(f"start on shape key {active}")
        yield
        op = tool.host.active
        check("only a zero-weight relative key needs the visibility hint",
              ("Shape Key Edit Mode" in " ".join(op.hud())) == bool(active))
        if active:
            check("hint leaves the artist's blend intact", obj.use_shape_key_edit_mode and key.value == 0)
            yield from shot("key-visibility")
            key.value = 1
            yield
            check("a visible key clears the hint", "Shape Key Edit Mode" not in " ".join(op.hud()))
            key.value = 0
        obj.use_shape_key_edit_mode = False
        yield
        check("editing the isolated key needs no hint", "Shape Key Edit Mode" not in " ".join(op.hud()))
        yield from lift(controls()[4], 40)
        check("shape-key preview changed", np.max(abs(coords(obj)-before[active])) > .01)
        with context():
            bpy.ops.object.mode_set(mode="OBJECT")
        send("MOUSEMOVE")
        yield
        check(f"forced exit on shape key {active} preserves all key coordinates",
              np.array_equal(before, keys()) and np.array_equal([v.co[:] for v in obj.data.vertices], before[0]))


def stacked_keys():
    """Preserve earlier edits and every generation of a branched relative key stack."""
    def points(data):
        return np.array([[v.co[:] for v in key.data] for key in data.shape_keys.key_blocks])

    for active, switch in ((0, False), (1, True)):
        x, _, _, _, cells = sheet_probe.fixture("quad", 13, 13)
        obj = make("stack", x, cells, np.ones(len(x), bool))
        with context():
            bpy.ops.object.mode_set(mode="OBJECT")
        keys = [obj.shape_key_add(name=n, from_mix=False) for n in ("Basis", "Arch", "Top", "Tip", "Side")]
        for i, parent in enumerate((0, 0, 1, 2, 1)):
            keys[i].relative_key = keys[parent]
            keys[i].data[6+i].co.z += .125 * i
        obj.active_shape_key_index = active
        before = points(obj.data)
        with context():
            bpy.ops.object.mode_set(mode="EDIT")
        yield
        bm = bmesh.from_edit_mesh(obj.data)
        bm.verts.ensure_lookup_table()
        bm.verts[25].co.z = .25
        before[active:, 25, 2] = .25
        bmesh.update_edit_mesh(obj.data)
        start(f"warp on edited relative shape key {active}")
        yield
        yield from lift(controls()[4], 40)
        check("stacked key preview moved", np.max(abs(coords(obj) - before[active])) > .01)
        if switch:
            obj.active_shape_key_index = 2
            # Save immediately, before another event can tell Warp the mesh was replaced.
            path = os.path.join(os.environ["FORM_WARP_RUNNER_STATE"], "key-switch.blend")
            with context():
                check("save immediately after switching keys", bpy.ops.wm.save_as_mainfile(
                    filepath=path, copy=True, check_existing=False) == {"FINISHED"})
            yield
            check("key switch restores the newly active edit layer", tool.host.active is None
                  and obj.active_shape_key_index == 2 and np.array_equal(coords(obj), before[2]))
            with bpy.data.libraries.load(path) as (_, target):
                target.meshes = [obj.data.name]
            saved = target.meshes[0]
            try:
                check("saved shape key stack contains only pre-warp edits", np.array_equal(points(saved), before))
            finally:
                bpy.data.meshes.remove(saved)
        with context():
            bpy.ops.object.mode_set(mode="OBJECT")
        send("MOUSEMOVE")
        yield
        check(f"all descendants restored after interruption on key {active}",
              tool.host.active is None and np.array_equal(points(obj.data), before)
              and np.array_equal([v.co[:] for v in obj.data.vertices], before[0]))


def interrupted_edits():
    """Exercise changes made by Blender outside Warp's local undo history."""
    x, _, _, _, cells = sheet_probe.fixture("quad", 13, 13)
    obj = make("interrupt", x, cells, np.ones(len(x), bool))
    yield
    first = coords(obj)
    bm = bmesh.from_edit_mesh(obj.data)
    bm.verts.ensure_lookup_table()
    bm.verts[6].co.z += .2
    bmesh.update_edit_mesh(obj.data)
    with context():
        bpy.ops.ed.undo_push(message="edit before Warp")
    base = coords(obj)
    for action, expected in ((bpy.ops.ed.undo, first), (bpy.ops.ed.redo, base)):
        start("warp before external history change")
        yield
        yield from lift(controls()[4], 45)
        with context():
            check("native history changed during warp", action() == {"FINISHED"})
        yield
        obj = bpy.data.objects["interrupt"]
        check("native history takes ownership of the mesh", tool.host.active is None
              and np.array_equal(coords(obj), expected))

    start("warp before immediate mode round trip")
    yield
    yield from lift(controls()[4], 45)
    check("mode round trip has a preview", np.max(abs(coords(obj) - base)) > .01)
    with context():
        bpy.ops.object.mode_set(mode="OBJECT")
        bpy.ops.object.mode_set(mode="EDIT")
    send("MOUSEMOVE")
    yield
    check("immediate mode round trip withdraws the preview", tool.host.active is None
          and np.array_equal(coords(obj), base))

    start("warp before vertex removal")
    yield
    yield from lift(controls()[4], 45)
    bm = bmesh.from_edit_mesh(obj.data)
    bm.verts.ensure_lookup_table()
    bm.verts.remove(bm.verts[0])
    bmesh.update_edit_mesh(obj.data)
    send("MOUSEMOVE")
    yield
    check("topology interruption restores survivors only", tool.host.active is None
          and np.array_equal(coords(obj), base[1:]))

    start("warp before mesh removal")
    yield
    yield from lift(controls()[4], 45)
    with context():
        bpy.ops.object.mode_set(mode="OBJECT")
    bpy.data.meshes.remove(obj.data, do_unlink=True)
    send("MOUSEMOVE")
    yield
    check("mesh deletion releases Warp", tool.host.active is None and not tool.host._pending)


def retry_after_apply():
    """A committed edit still belongs to Blender Undo if the viewport release fails."""
    x, _, _, _, cells = sheet_probe.fixture("quad", 13, 13)
    obj = make("cleanup", x, cells, np.ones(len(x), bool))
    yield
    start("start before failed release")
    yield
    base = coords(obj)
    yield from lift(controls()[4], 54)
    accepted = coords(obj)
    space = bpy.types.SpaceView3D
    remove = space.draw_handler_remove
    failed, retried = set(), set()
    failing = True

    def release(handle, region_type):
        if failing:
            failed.add(handle)
            raise RuntimeError("Injected draw handler release failure")
        remove(handle, region_type)
        retried.add(handle)

    space.draw_handler_remove = staticmethod(release)
    try:
        send("RET")
        yield
        check("failed release keeps the committed mesh", len(failed) == 2 and tool.host.active is None
              and np.array_equal(coords(obj), accepted) and not np.array_equal(accepted, base))
        failing = False
        start("retry cleanup on the next invocation")
        yield
        check("retry removed both outstanding handlers", retried == failed and not tool.host._pending)
    finally:
        failing = False
        del space.draw_handler_remove
    send("ESC")
    yield
    with context():
        bpy.ops.ed.undo()
    yield
    check("one Undo after the failed release restores the original",
          np.array_equal(coords(bpy.data.objects["cleanup"]), base))


def edit_boundaries():
    """A preview must never accept coordinates written by a different operation."""
    x, _, _, _, cells = sheet_probe.fixture("quad", 13, 13)
    obj = make("boundary", x, cells, np.ones(len(x), bool))
    yield
    base = coords(obj)
    mesh = tool.EditMesh(obj.data)
    mesh.publish(base + [0., 0., .3])
    mesh.bm.verts[0].co.z += .2
    with np.testing.assert_raises_regex(RuntimeError, "coordinates changed"):
        mesh.apply()
    mesh.cancel()
    check("outside coordinates are refused at Apply, then rollback is exact",
          np.array_equal(coords(obj), base))

    bm = bmesh.from_edit_mesh(obj.data)
    bm.verts.ensure_lookup_table()
    bm.select_history.clear()
    bm.select_history.add(bm.verts[7])
    bm.select_history.add(bm.verts[5])
    start("start before an outside selection change")
    yield
    yield from lift(controls()[4], 42)
    bm.select_history.clear()
    for v in bm.verts:
        v.select = False
    bm.select_flush_mode()
    send("ESC")
    yield
    check("Cancel restores selection and ordered history", all(v.select for v in bm.verts)
          and [v.index for v in bm.select_history] == [7, 5] and np.array_equal(coords(obj), base))

    start("start before leaving Edit Mode")
    yield
    yield from lift(controls()[4], 42)
    check("mode change has an edit to undo", np.max(abs(coords(obj)-base)) > .01)
    with context():
        bpy.ops.object.mode_set(mode="OBJECT")
    send("MOUSEMOVE", at=middle())
    yield
    check("leaving Edit Mode withdraws the edit", tool.host.active is None
          and np.array_equal([v.co[:] for v in obj.data.vertices], base))


def viewport_pixels():
    """Read the owning viewport, including POST_VIEW and POST_PIXEL draws."""
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "viewport.png")
        with context():
            bpy.ops.screen.screenshot(filepath=path)
        image = bpy.data.images.load(path)
        try:
            pixels = np.empty(len(image.pixels), np.float32)
            image.pixels.foreach_get(pixels)
            return pixels.reshape(-1, image.size[0], 4)[region.y:region.y + region.height,
                                                       region.x:region.x + region.width, :3]
        finally:
            bpy.data.images.remove(image)


def hud_blending():
    """A neighboring pixel callback must get its blend mode back, even on a failed draw."""
    from unittest.mock import patch

    observed = []

    def probe():
        if observed or bpy.context.region != region:
            return
        previous = gpu.state.blend_get()
        try:
            gpu.state.blend_set("ADDITIVE")
            tool.host.active.draw_hud()
            observed.append(gpu.state.blend_get())
            failure = RuntimeError("Injected HUD batch failure")
            gpu.state.blend_set("ADDITIVE")
            with patch.object(tool.overlay, "batch_for_shader", side_effect=failure):
                try:
                    tool.host.active.draw_hud()
                except RuntimeError as error:
                    if error is failure:
                        observed.append(gpu.state.blend_get())
        except Exception:
            observed.append(traceback.format_exc())
        finally:
            gpu.state.blend_set(previous)

    space = bpy.types.SpaceView3D
    handle = space.draw_handler_add(probe, (), "WINDOW", "POST_PIXEL")
    try:
        area.tag_redraw()
        yield
    finally:
        space.draw_handler_remove(handle, "WINDOW")
    check("box HUD restores the incoming blend mode after drawing and on error",
          observed == ["ADDITIVE", "ADDITIVE"], observed)


def customization():
    """Exercise the installed add-on's preferences and the resulting input and pixels."""
    global extension, tool
    config = Path(bpy.utils.user_resource("CONFIG")).resolve()
    check("Blender preferences directory is ready inside the disposable profile",
          config.is_dir() and config.is_relative_to(Path(os.environ["FORM_WARP_RUNNER_STATE"]).resolve()), config)
    prefs = bpy.context.preferences.addons[extension.__name__].preferences
    x, _, _, _, faces = sheet_probe.fixture("quad", 13, 13)
    obj = make("Preferences", x, faces, np.ones(len(x), bool))
    yield
    base = coords(obj)
    mesh = bpy.context.window_manager.keyconfigs.user.keymaps["Mesh"]
    entries = [i for i in mesh.keymap_items if i.idname in {"mesh.form_warp", "mesh.form_warp_with_cage"}]
    check("two optional Edit Mesh shortcuts start unassigned",
          sorted(i.idname for i in entries) == ["mesh.form_warp", "mesh.form_warp_with_cage"]
          and all(i.type == "NONE" for i in entries))
    for item in entries:
        item.type = "J" if item.idname == "mesh.form_warp" else "U"
        item.ctrl = item.alt = True
    yield

    def bind(group, default, letter):
        with context():
            check("record shortcut for " + default, bpy.ops.preferences.form_warp_shortcut(
                "INVOKE_DEFAULT", group=group, default=default) == {"RUNNING_MODAL"})
        yield
        send(letter, shift=True)
        yield

    yield from bind("Curve & Sheet", "B", "J")
    yield from bind("Cage", "P", "J")
    if previous:
        # Exercise the very first invocation of the new code with the
        # previous version's preferences, before any manual script reload.
        prefs.guide = (.125, .25, .5)
        extension, _ = install(archive, previous)
        tool = importlib.import_module(extension.__name__ + ".adapters.controller")
        yield
        prefs = bpy.context.preferences.addons[extension.__name__].preferences
        mesh = bpy.context.window_manager.keyconfigs.user.keymaps["Mesh"]
        check("upgrade preserves the custom guide color", tuple(prefs.guide) == (.125, .25, .5))
        check("upgrade leaves exactly two launchers", sorted(i.idname for i in mesh.keymap_items
              if i.idname in {"mesh.form_warp", "mesh.form_warp_with_cage"}) ==
              ["mesh.form_warp", "mesh.form_warp_with_cage"])
    names = {i.idname: i.name for i in mesh.keymap_items
             if i.idname in {"mesh.form_warp", "mesh.form_warp_with_cage"}}
    check("Mesh launchers show the Form Warp names",
          names == {"mesh.form_warp": "Form Warp", "mesh.form_warp_with_cage": "Form Warp Cage"}, names)
    send("U", ctrl=True, alt=True)
    yield
    check("custom Cage launcher", "Protection" in tool.host.active.hud())
    send("J", "PRESS", shift=True)
    yield
    check("rebound border key starts protection", "Shift+J Release to toggle border protection" in tool.host.active.hud())
    send("J", "RELEASE")
    yield
    check("release ends protection after Shift is lifted", tool.host.active.mode is None)
    send("ESC")
    yield
    send("J", ctrl=True, alt=True)
    yield
    op = tool.host.active
    check("custom Sheet launcher and matching strip and Keys labels",
          "Shift+J Crown" in op.hud() and "Shift+J Crown +0%" in op.hud())
    send("B")
    yield
    check("custom shortcut replaces the original", op.mode is None)
    send("J", shift=True)
    yield
    check("custom shortcut starts Crown", op.hud()[0] == "Shift+J Crown +0%")
    send("ESC")
    yield
    send("LEFTMOUSE", at=strip_position("B"))
    yield
    check("Crown button still works after remapping", op.hud()[0] == "Shift+J Crown +0%")
    send("ESC")
    yield

    ui = bpy.context.preferences.themes[0].user_interface
    button = ui.wcol_tool
    original = tuple(button.inner_sel), button.roundness, tuple(ui.axis_x), tuple(ui.axis_y), tuple(ui.axis_z)
    prefs.guide = (0., 1., 0.)
    button.inner_sel, button.roundness = (1., 0., 1., 1.), 0.
    send("H")
    yield
    yield from shot("custom-keys")
    rgb = viewport_pixels()
    bx, by = np.rint(strip_position("?")).astype(int)
    patch = rgb[by-12:by+12, bx-32:bx+32]
    magenta = (patch[:, :, 0] > .65) & (patch[:, :, 2] > .65) & (patch[:, :, 1] < .1)
    check("active Keys button follows live theme color", magenta.sum() > 120, magenta.sum())
    cx, cy = np.rint(to_screen(controls()[4])).astype(int)
    dot = rgb[cy-5:cy+6, cx-5:cx+6]
    check("custom handle color reaches the viewport", (dot[:, :, 1] - dot[:, :, 0] > .6).sum() > 18)
    button.inner_sel, button.roundness = original[:2]
    send("H")
    yield
    with context():
        prefs.tab = "COLORS"
        bpy.ops.preferences.form_warp_reset()
        prefs.tab = "KEYS"
        bpy.ops.preferences.form_warp_reset()
    yield
    check("restore warp defaults", "B Crown" in op.hud() and prefs.guide[0] > .8)
    ui.axis_x, ui.axis_y, ui.axis_z = np.eye(3).tolist()
    pivot = controls()[0]
    send("LEFTMOUSE", at=to_screen(pivot))
    yield

    def visible_axes():
        pixels = viewport_pixels()
        found = ""
        for i, unit in enumerate(np.eye(3)):
            center = to_screen(pivot)
            line = to_screen(pivot + unit) - center
            sample = center + np.arange(75, 175)[:, None] * line / np.linalg.norm(line)
            x, y = np.rint(sample).astype(int).T
            rgb = pixels[y, x]
            contrast = rgb[:, i] - np.max(np.delete(rgb, i, axis=1), axis=1)
            if (contrast > .25).sum() > 45:
                found += "XYZ"[i]
        return found

    for key, axis, plane, expected in (("G", "X", False, "X"), ("S", "Z", True, "XY"), ("R", "Y", False, "Y")):
        send(key, at=middle() + (120, 0))
        send(axis, shift=plane, at=middle() + (120, 0))
        yield
        yield from shot("constraint-" + key)
        found = visible_axes()
        check(key + " draws only " + expected + " through the selected pivot", found == expected, found)
        send(axis, shift=plane, at=middle() + (120, 0))
        yield
        check(key + " releases constraint lines", visible_axes() == "")
        send("ESC")
        yield
    ui.axis_x, ui.axis_y, ui.axis_z = original[2:]
    send("ESC")
    yield
    check("testing preferences leaves the mesh intact", np.array_equal(coords(obj), base))
    for item in list(mesh.keymap_items):
        if item.idname in {"mesh.form_warp", "mesh.form_warp_with_cage"}:
            mesh.restore_item_to_default(item)
    yield


def hidden_pivot():
    """A perspective view can move past the controls without leaving the tool."""
    x, _, _, _, faces = sheet_probe.fixture("quad", 13, 13)
    obj = make("Pivot", x, faces, np.ones(len(x), bool))
    yield
    base = coords(obj)
    start("start before navigating past the guide")
    yield
    yield from lift(controls()[4], 42)
    moved = coords(obj)
    check("a bend is visible before navigation", np.max(abs(moved - base)) > .01)
    view = area.spaces.active.region_3d
    original, projection = view.view_location.copy(), view.view_perspective
    try:
        view.view_perspective = "PERSP"
        view.view_location -= (view.view_rotation @ Vector((0, 0, 1))) * view.view_distance * 3
        view.update()
        yield
        check("pivot is behind the eye", view3d_utils.location_3d_to_region_2d(
            region, view, Vector(controls().mean(0))) is None)
        for key in ("R", "G", "S"):
            send(key)
            yield
            check(key + " preserves the live edit behind the eye", tool.host.active is not None
                  and tool.host.active.mode is None and np.array_equal(coords(obj), moved))
    finally:
        view.view_location, view.view_perspective = original, projection
        view.update()
    yield
    yield from history()
    check("one local Undo still removes the bend after navigation", np.array_equal(coords(obj), base))
    yield from lift(controls()[4], 42)
    check("the same warp can resume after navigation", np.max(abs(coords(obj) - base)) > .01)
    send("ESC")
    yield
    check("Cancel restores the original after navigation", np.array_equal(coords(obj), base))


def reload_installed():
    """Refresh the real installed package and disable with a preview visible."""
    import addon_utils

    namespace = extension.__name__
    previous = tool.FormWarp
    with context():
        check("Reload Scripts", bpy.ops.script.reload() == {"FINISHED"})
    yield
    yield
    check("Reload refreshes the controller", previous is not tool.FormWarp)
    x, _, _, _, cells = sheet_probe.fixture("quad", 13, 13)
    obj = make("disable", x, cells, np.ones(len(x), bool))
    yield
    start("start after Reload Scripts")
    yield
    base = coords(obj)
    yield from lift(controls()[4], 45)
    check("an edit is visible before disable", np.max(abs(coords(obj)-base)) > .01)
    errors = []
    addon_utils.disable(namespace, default_set=True, handle_error=lambda exc: errors.append(str(exc)))
    yield
    check("disable cancels and releases every edit resource",
          not errors and tool.host.active is None and not tool.host._pending
          and np.array_equal(coords(obj), base), errors)
    check("re-enable Form Warp", addon_utils.enable(namespace, default_set=True) is not None)
    yield
    start("start after re-enable")
    yield
    send("ESC")
    yield


def journey():
    send("ESC")                                      # close the splash screen, which covers the middle of every screenshot
    yield

    if archive:
        yield from customization()
    yield from hidden_pivot()
    yield from overlay_toggle()
    yield from edit_boundaries()
    yield from mesh_ownership()
    yield from key_boundaries()
    yield from stacked_keys()
    yield from interrupted_edits()
    yield from retry_after_apply()
    if archive:
        yield from reload_installed()

    # 1. whole tube: conform, twist, drag, apply, undo
    V, F, t = probe.tube("arc", noise=0.04)
    obj = make("tube", V, F, np.ones(len(V), bool))
    yield
    base = coords(obj)
    x, y, count = control_on_screen(obj, 1)
    check("a quarter-circle tube gets few controls", 3 <= count <= 5, count)
    start("invoke on a triangulated tube")
    yield
    with context():
        check("both entry points are unavailable during a live edit",
              not bpy.ops.mesh.form_warp.poll() and not bpy.ops.mesh.form_warp_with_cage.poll())
    check("a tube gets a Curve", tool.host.active.s.guide.name == "Curve", tool.host.active.s.guide.name)
    check("invocation leaves the mesh unchanged", np.abs(coords(obj) - base).max() < 1e-5, np.abs(coords(obj) - base).max())
    check("idle status gives the scope of a transform", f"All {count} controls" in tool.host.active.hud()[0])
    op = tool.host.active
    slide = strip_position("GG")
    send("MOUSEMOVE", at=slide)
    yield
    deadline = time.monotonic() + 3
    while op.hover_timer is not None and time.monotonic() < deadline:
        yield
    check("Slide explains the required selection without opening Keys",
          "interior" in op.hud()[0] and not op.help_open and op.hover_timer is None)
    send("MOUSEMOVE", at=strip_position("B"))
    yield
    check("moving between tools immediately explains Crown", "fuller" in op.hud()[0])
    yield from shot("strip-tip")
    send("LEFTMOUSE", at=slide)
    yield
    check("blocked slide gives local guidance without moving the mesh or buttons",
          op.mode is None and "interior" in op.hud()[1] and np.array_equal(slide, strip_position("GG"))
          and not op.history.undo and np.array_equal(coords(obj), base))
    yield from shot("slide-guidance")
    send("F")
    yield
    check("Reach explains a fully selected mesh without tinting it",
          "No connected mesh outside selection" in tool.host.active.hud() and tool.host.active.adjustment_field is None)
    send("ESC")
    yield
    yield from inspect_influence(obj, "Curve", 1)
    send("H")
    yield
    check("Keys offers Curve shortcuts", tool.host.active.help_open and "Ctrl+T" in " ".join(tool.host.active.hud()))
    send("ESC")
    yield
    check("Esc closes only the shortcut list", not tool.host.active.help_open and np.array_equal(base, coords(obj)))
    keys = strip_position("?")
    check("Curve strip prioritizes editing the guide",
          guide_tools() == ["Keys", "Insert", "Dissolve", "Slide", "Relax", "Twist", "Crown"])
    send("LEFTMOUSE", at=keys)
    yield
    check_key_group("Curve", "Influence", ("F", "Reach"), ("E", "Hold ends"))
    check_key_group("Curve", "Conform", ("C", "Conform"), ("D", "Detail"))
    check_key_group("Curve", "Shape", ("Ctrl+T", "Twist"), ("Alt+S", "Thickness"), ("B", "Crown"))
    reference = tool.host.active.hud()
    check("clicking Keys offers compare and reset without universal shortcuts",
          tool.host.active.help_open and "Tab Hold to compare" in reference and "Backspace Reset edits" in reference
          and not any(row.startswith(("Ctrl+Z ", "Ctrl+Shift+Z ", "Enter ", "Esc ", "X/Y/Z ", "Alt+A "))
                      for row in reference))
    send("LEFTMOUSE", at=keys)
    yield
    check("clicking Keys again closes just the reference", not tool.host.active.help_open)
    send("LEFTMOUSE", at=strip_position("+"))
    yield
    check("strip Insert waits for the cursor without cutting under the HUD",
          tool.host.active.mode == "cut" and len(controls()) == count and np.array_equal(base,coords(obj)))
    send("ESC")
    yield
    at = strip_position("Ctrl+T")
    send("LEFTMOUSE", at=at)
    yield
    send("MOUSEMOVE", at=at + (52,0))
    yield
    check("strip Twist shows a live angle, fine control and revert",
          "Ctrl+T Twist 26.0°" in tool.host.active.hud() and "Shift Fine" in tool.host.active.hud()
          and "Esc Revert" in tool.host.active.hud() and not np.array_equal(coords(obj),base))
    send("ESC")
    yield
    check("strip adjustments revert exactly", np.array_equal(coords(obj),base))
    move = strip_position("G")
    send("LEFTMOUSE", at=move)
    yield
    send("MOUSEMOVE", at=(move[0]+42,move[1]+30))
    yield
    check("strip Move moves controls and clears the tint", not np.array_equal(base,coords(obj))
          and tool.host.active.hover.field(time.monotonic()) is None)
    send("ESC")
    yield
    check("Esc cancels strip Move", np.array_equal(base, coords(obj)))
    pins = controls()
    yield from dial("B", 160)
    rounded = coords(obj)
    check("Curve Crown changes the bend without moving any handles",
          np.max(abs(rounded-base)) > .01 and np.array_equal(controls(), pins))
    yield from dial("B", -350, keep=False)
    check("cancel tighter Curve Crown", np.array_equal(coords(obj), rounded))
    yield from history()
    check("local Undo restores the original Curve before Crown", np.array_equal(base, coords(obj)))
    yield from dial("C", 150)
    conformed = coords(obj)
    noise = lambda X: np.sqrt(((X - t["clean"])**2).sum(1).mean())
    check("C then mouse conforms: noise drops", noise(conformed) < 0.75 * noise(base), f"{noise(base):.4f} -> {noise(conformed):.4f}")
    yield from dial("T", 60, ctrl=True)
    twisted = coords(obj)
    turn = norm_rows(twisted - conformed).max()
    check("Ctrl+T then mouse twists by the angle shown (30 degrees, radius 0.4)", 0.15 < turn < 0.3, turn)
    send("V")
    yield
    yield from lift(controls()[0], 25)
    raised = coords(obj)
    send("V")
    yield
    check("return to the lifted Curve retains twist and conform",
          np.array_equal(coords(obj), raised) and "Twist 30.0°" in " ".join(tool.host.active.hud())
          and tool.host.active.s.conform > 0)
    yield from dial("T", -60, ctrl=True)
    check("subtracting the old twist keeps the Cage lift and conform",
          (raised - twisted)[:, 2].mean() > .01
          and np.allclose(coords(obj), conformed + (raised - twisted), atol=2e-6))
    yield from history(4)
    check("undo the Curve and Cage sequence", np.array_equal(coords(obj), twisted))
    yield from history()
    check("local Undo removes only twist", np.array_equal(coords(obj), conformed))
    yield from compare(obj, base)
    yield from history()
    original = coords(obj)
    yield from history()
    check("no local history left stays in the warp", np.array_equal(coords(obj), original)
          and np.allclose(original, base) and obj.mode == "EDIT")
    yield from history(2, redo=True)
    check("redo through compare recovers the twist", np.array_equal(coords(obj), twisted))
    yield from dial("S", 80, keep=False, alt=True)
    check("right click puts an adjustment back", np.abs(coords(obj) - twisted).max() < 1e-6, np.abs(coords(obj) - twisted).max())
    send("LEFTMOUSE", "PRESS", (x, y))              # grab a control, then start an adjustment and release mid-way
    yield
    send("T", ctrl=True)
    yield
    send("LEFTMOUSE", "RELEASE", (x, y))
    yield
    send("RIGHTMOUSE", "PRESS", (x, y))
    yield
    send("MOUSEMOVE", at=(x + 60, y + 40))
    yield
    check("a drag interrupted by an adjustment does not resume", np.abs(coords(obj) - twisted).max() < 1e-6,
          np.abs(coords(obj) - twisted).max())
    yield from drag(x, y, 60, 40)
    dragged = coords(obj)
    pull = norm_rows(dragged - twisted).max()
    check("dragging a control moves the mesh, and no further than the control", 0.05 < pull < 1.0, pull)
    yield from shot("tube")
    # Place a handle away from the default three on the already twisted, bowed tube.
    line = tool.host.active.s.guide.lines()[0]
    at = to_screen(line[len(line) // 4])
    send("LEFTMOUSE", at=at, ctrl=True)
    yield
    check("Ctrl+click adds one selected control on the line and keeps the mesh",
          len(controls()) == count + 1 and tool.host.active.selected.sum() == 1
          and np.linalg.norm(to_screen(controls()[tool.host.active.selected][0]) - at) < 4
          and np.array_equal(coords(obj), dragged), controls())
    yield from drag(*at, 15, 18)
    refined = coords(obj)
    check("the new control can shape the tube", np.abs(refined - dragged).max() > 0.01)
    send("X")
    yield
    check("X removes the new handle and keeps its bend", len(controls()) == count and np.array_equal(coords(obj), refined))
    yield from history()
    check("undo dissolve restores the selected handle", len(controls()) == count + 1
          and tool.host.active.selected.sum() == 1 and np.array_equal(coords(obj), refined))
    yield from history()
    check("a full drag is one undo step", np.array_equal(coords(obj), dragged))
    yield from history(2, redo=True)
    check("redo retains the bend after removing the handle", len(controls()) == count
          and np.array_equal(coords(obj), refined))
    yield from try_refit(obj, "Curve")
    pins = controls().copy()
    g = tool.host.active.s.guide
    field = g.field().copy()
    at = to_screen(g.lines()[0, len(g.lines()[0])//4])
    send("R", at=at, ctrl=True)
    yield
    check("Curve cut previews a single point", np.shape(tool.host.active.cut_preview) == (1, 1, 3))
    send("RET", at=at)
    yield
    check("Curve cut keeps all existing handles", np.array_equal(np.delete(controls(), 1, axis=0), pins))
    send("LEFTMOUSE", at=strip_position("GG"))
    yield
    check("strip Slide targets the selected handle without a provisional grab",
          tool.host.active.mode == "loop_slide" and tool.host.active.slide_ids.tolist() == [1])
    send("ESC")
    yield
    check("cancel strip Slide keeps the selected insertion",
          np.flatnonzero(tool.host.active.selected).tolist() == [1]
          and np.array_equal(coords(obj),refined) and len(controls()) == len(pins)+1)
    original_handle = to_screen(controls()[1])
    at = to_screen(controls()[2])  # A different, equally slideable handle.
    travel = to_screen(controls()[2]) - to_screen(controls()[0])
    send("G", at=at)
    yield
    send("G", at=at)
    yield
    send("MOUSEMOVE", at=at + 40*travel/np.linalg.norm(travel))
    yield
    yield from shot("curve_slide")
    send("RET")
    yield
    check("GG slides a single handle along the twisted tube without changing it",
          np.linalg.norm(to_screen(controls()[1])-original_handle)>4
          and np.flatnonzero(tool.host.active.selected).tolist()==[1] and np.array_equal(coords(obj),refined)
          and np.allclose(g.field(),field) and np.array_equal(np.delete(controls(),1,axis=0),pins))
    send("MINUS", at=to_screen(controls()[1]))
    yield
    check("hover minus retains the bend, twist and thickness", np.array_equal(controls(),pins)
          and np.allclose(g.field(),field) and np.array_equal(coords(obj),refined))
    away = (35, region.height-50)
    at = to_screen(g.lines()[0,len(g.lines()[0])//7])
    send("EQUAL", at=away)
    yield
    send("MOUSEMOVE", at=at)
    yield
    check("plus away previews a handle under the mouse without editing",
          np.array_equal(controls(),pins) and np.linalg.norm(to_screen(tool.host.active.cut_preview[0,0])-at)<4)
    send("LEFTMOUSE", at=at)
    yield
    check("click places the previewed handle",len(controls())==count+1
          and np.linalg.norm(to_screen(controls()[1])-at)<4 and np.array_equal(coords(obj),refined))
    send("MINUS", at=away)
    yield
    send("MOUSEMOVE", at=at)
    yield
    check("minus away previews one handle",len(controls())==count+1 and len(tool.host.active.cut_preview)==1)
    send("LEFTMOUSE", at=at)
    yield
    check("click removes the previewed handle",np.array_equal(controls(),pins) and np.array_equal(coords(obj),refined))
    yield from dial("L", 165, keep=False)
    check("cancelling Relax restores the retained bend", np.array_equal(coords(obj), refined))
    yield from dial("L", 165)
    relaxed = coords(obj)
    check("Relax changes the bend but holds every remaining handle",
          np.array_equal(controls(), pins) and np.abs(relaxed - refined).max() > .001,
          np.abs(relaxed - refined).max())
    yield from shot("relaxed")
    yield from dial("L", 270)
    full = coords(obj)
    check("full Relax carries on past a partial pass", np.abs(full-relaxed).max() > 1e-4)
    yield from dial("L", 270)
    check("a second full Relax keeps the shape and pins", np.max(abs(coords(obj)-full)) < 1e-6
          and np.array_equal(controls(), pins))
    refined = coords(obj)
    send("NUMPAD_PLUS", ctrl=True, at=(35, region.height-50))
    yield
    check("+ preserves twist and local changes", len(controls()) == count + 1 and np.array_equal(coords(obj), refined))
    send("M")
    yield
    check("attached mode changes the spacing", np.abs(coords(obj) - refined).max() > 1e-4)
    send("M")
    yield
    check("returning to smooth spacing is reversible", np.array_equal(coords(obj), refined))
    yield from history()
    attached = coords(obj)
    send("A")
    yield
    send("G")
    yield
    send("MOUSEMOVE", at=(x+40, y+40))
    yield
    yield from history()
    check("undo mid-grab cancels just the pending edit", np.array_equal(coords(obj), attached)
          and tool.host.active.mode is None)
    yield from dial("S", 50, keep=False, alt=True)
    yield from history(redo=True)
    check("selection and cancelled edits leave redo intact", np.array_equal(coords(obj), refined))
    yield from history()
    yield from dial("S", 45, alt=True)
    branch = coords(obj)
    yield from history(redo=True)
    check("confirmed edit discards redo branch", np.array_equal(coords(obj), branch)
          and not np.array_equal(branch, refined))
    yield from history()
    send("M")
    yield
    dragged = refined
    send("RET")
    yield
    check("apply keeps the result", np.abs(coords(obj) - dragged).max() < 1e-6)
    with context():
        bpy.ops.ed.undo()
    yield
    obj = bpy.data.objects["tube"]
    check("still in Edit Mode after Undo", obj.mode == "EDIT", obj.mode)
    check("one Undo restores the mesh", np.abs(coords(obj) - base).max() < 1e-5, np.abs(coords(obj) - base).max())

    # 2. transforms of the controls: select, G, R, S, constraints, box select, A, precision
    V, F, t = probe.tube("arc")
    obj = make("controls", V, F, np.ones(len(V), bool))
    yield
    base = coords(obj)
    start("invoke for transforms")
    yield
    C0 = controls()
    P = [to_screen(c) for c in C0]
    middle = (region.width // 2, region.height // 2)
    others = lambda C, chosen: np.abs(np.delete(C - C0, chosen, 0)).max()
    send("LEFTMOUSE", at=P[1])
    yield
    check("click selects that control only", tool.host.active.selected.tolist() == [k == 1 for k in range(len(C0))], tool.host.active.selected)
    send("G", at=middle)
    yield
    send("MOUSEMOVE", at=(middle[0] + 50, middle[1] + 30))
    yield
    moved = controls()
    first_drag = coords(obj)
    yield from save_preview(obj, base)
    send("MOUSEMOVE", at=(middle[0] + 90, middle[1] + 40))
    yield
    check("continued drag updates the mesh", np.max(abs(coords(obj) - first_drag)) > .01)
    send("MOUSEMOVE", at=(middle[0] + 50, middle[1] + 30))
    yield
    check("returning to the same cursor restores the same mesh", np.array_equal(coords(obj), first_drag))
    send("RIGHTMOUSE", "PRESS", middle)
    yield
    check("G then mouse moves the selected control and no other",
          norm_rows(moved - C0)[1] > 0.05 and others(moved, [1]) < 1e-9, f"{norm_rows(moved - C0)} ")
    check("right click puts the controls and mesh back", np.abs(controls() - C0).max() < 1e-9 and np.abs(coords(obj) - base).max() < 1e-6,
          np.abs(coords(obj) - base).max())
    x_on_screen = to_screen(C0[1] + (1, 0, 0)) - P[1]                  # pixels per unit of world X there
    (C, _) = yield from transform(obj, "G", middle, *np.round(60 * x_on_screen / np.linalg.norm(x_on_screen)), ["X"])
    d = C[1] - C0[1]
    check("G X moves along world X only, following the mouse along X as drawn",
          abs(d[0] / (60 / np.linalg.norm(x_on_screen)) - 1) < 0.02 and np.abs(d[1:]).max() < 1e-6, d)
    (C, _) = yield from transform(obj, "G", middle, 40, 25, ["Shift Z"])
    d = C[1] - C0[1]
    check("G Shift+Z moves within the XY plane only", np.abs(d[:2]).max() > 0.05 and abs(d[2]) < 1e-6, d)
    (C, _) = yield from transform(obj, "G", middle, 40, 25, ["X", "X"])
    d = C[1] - C0[1]
    check("pressing X twice removes the constraint", np.abs(d[1:]).max() > 0.01, d)

    pair = [0, len(C0) - 1]
    send("LEFTMOUSE", at=P[0])
    send("LEFTMOUSE", at=P[-1], shift=True)
    yield
    check("Shift+click adds a control", tool.host.active.selected.tolist() == [k in pair for k in range(len(C0))], tool.host.active.selected)
    centre = C0[pair].mean(0)
    c2 = to_screen(centre)
    a, b = np.round(c2 + (60, 0)), np.round(c2 + (120, 10))
    (C, _) = yield from transform(obj, "S", a, *(b - a))
    factor = np.linalg.norm(b - c2) / np.linalg.norm(a - c2)
    spread = np.linalg.norm(C[pair[1]] - C[pair[0]]) / np.linalg.norm(C0[pair[1]] - C0[pair[0]])
    check("S scales the selected controls' separation by the mouse distance ratio", abs(spread / factor - 1) < 1e-3,
          f"{spread:.4f} vs {factor:.4f}")
    check("S keeps their centre and the other controls", np.abs(C[pair].mean(0) - centre).max() < 1e-6 and others(C, pair) < 1e-9,
          np.abs(C[pair].mean(0) - centre).max())
    a = np.round(c2 + (80, 0))
    (C, _) = yield from transform(obj, "R", a, *(np.round(c2 + (0, 80)) - a))
    w = -np.array(view3d_utils.region_2d_to_vector_3d(region, area.spaces.active.region_3d, Vector(c2)))   # toward the viewer
    u, v = C0[pair[0]] - centre, C[pair[0]] - centre
    u, v = u - u @ w * w, v - v @ w * w
    turn = np.degrees(np.arctan2(w @ np.cross(u, v), u @ v))
    check("R rotates the selection about its centre, keeping each control's distance from it",
          np.abs(norm_rows(C[pair] - centre) - norm_rows(C0[pair] - centre)).max() < 1e-6
          and np.abs(C[pair].mean(0) - centre).max() < 1e-6, norm_rows(C[pair] - centre) - norm_rows(C0[pair] - centre))
    check("R turns as far as the mouse sweeps, the same way (90 degrees counterclockwise)", abs(turn - 90) < 1, turn)

    send("A", alt=True)
    yield
    check("Alt+A deselects all", not tool.host.active.selected.any(), tool.host.active.selected)
    lo, hi = np.minimum(P[0], P[1]) - 30, np.maximum(P[0], P[1]) + 30
    inside = [bool(((p >= lo) & (p <= hi)).all()) for p in P]
    check("fixture: the box holds the first two controls and starts on empty space",
          inside == [k < 2 for k in range(len(P))] and min(np.linalg.norm(p - lo) for p in P) > 24, f"{inside} {P}")
    send("LEFTMOUSE", "PRESS", lo)
    yield
    send("MOUSEMOVE", at=hi)
    yield
    yield from shot("box_select")
    yield from hud_blending()
    send("LEFTMOUSE", "RELEASE", hi)
    yield
    check("box select picks the controls inside the box", tool.host.active.selected.tolist() == inside, tool.host.active.selected)
    (C, _) = yield from transform(obj, "G", middle, 30, -40)
    shift = norm_rows(C - C0)
    check("then G moves exactly those", shift[:2].min() > 0.05 and others(C, [0, 1]) < 1e-9, shift)

    send("A")
    yield
    check("A selects all", tool.host.active.selected.all(), tool.host.active.selected)
    (C, X) = yield from transform(obj, "G", middle, 50, 30)
    offset = C[0] - C0[0]
    check("G with all selected moves every control equally", norm_rows(offset[None])[0] > 0.05 and np.abs(C - C0 - offset).max() < 1e-6,
          np.abs(C - C0 - offset).max())
    check("and the whole selected mesh translates with them", np.abs(X - base - offset).max() < 1e-5, np.abs(X - base - offset).max())
    # Turn a whole curved tube. Two axes of the starting tangent alone
    # cannot tell us how the outside of the elbow should turn.
    pivot = C0.mean(0)
    center = to_screen(pivot)
    at = np.round(center + [100, 0])
    send("R", at=at)
    send("X", at=at)
    yield
    dest = np.round(center + [0, 100])
    send("MOUSEMOVE", at=dest)
    yield
    send("RET", at=dest)
    yield
    rotated = coords(obj)
    check("full Curve rotation preserves all distances to the pivot",
          np.max(abs(norm_rows(rotated-pivot) - norm_rows(base-pivot))) < 2e-5
          and np.max(abs(rotated-base)) > .2)
    yield from history()
    check("undo whole Curve rotation", np.array_equal(coords(obj), base))
    yield from history(redo=True)
    check("redo whole Curve rotation", np.array_equal(coords(obj), rotated))
    send("V")
    yield
    send("V")
    yield
    check("Cage round trip keeps the rotated tube", np.array_equal(coords(obj), rotated))
    C, scaled = yield from transform(obj, "S", at, 50, 0)
    factor = np.linalg.norm(at + [50, 0] - center) / np.linalg.norm(at - center)
    check("whole Curve scale includes the thickness of the rotated mesh",
          np.max(abs(scaled - pivot - (rotated-pivot)*factor)) < 3e-5)
    yield from history(3)
    check("undo both guide changes and the rotation", np.array_equal(coords(obj), base))
    (C, _) = yield from transform(obj, "G", middle, 100, 0)
    full = np.linalg.norm(C[0] - C0[0])
    (C, _) = yield from transform(obj, "G", middle, 100, 0, shift=True)
    fine = np.linalg.norm(C[0] - C0[0])
    check("Shift makes the same mouse travel move a tenth as far", abs(fine / full - 0.1) < 0.002, f"{fine:.5f} of {full:.5f}")
    send("G", at=middle)
    send("MOUSEMOVE", at=(middle[0] + 50, middle[1]))
    yield
    send("MOUSEMOVE", at=(middle[0] + 100, middle[1]), shift=True)
    yield
    both = np.linalg.norm(controls()[0] - C0[0])
    send("RIGHTMOUSE", "PRESS", middle)
    yield
    check("pressing Shift mid-move does not make it jump (half full, half fine)", abs(both / full - 0.55) < 0.01, f"{both:.5f} of {full:.5f}")
    send("ESC")
    yield
    check("cancel after transforms restores the mesh", np.abs(coords(obj) - base).max() < 1e-6, np.abs(coords(obj) - base).max())

    # 3. partial selection: reach, conform within the reach, hold ends, cancel
    V, F, t = probe.tube("straight", nu=80, noise=0.02)
    selected = (t["u"] > 0.35) & (t["u"] < 0.65)
    near = ~selected & (t["u"] > 0.27) & (t["u"] < 0.73)
    far = (t["u"] < 0.05) | (t["u"] > 0.95)
    obj = make("partial", V, F, selected)
    yield
    base = coords(obj)
    x, y, count = control_on_screen(obj, 1)
    start("invoke on a partial selection")
    yield
    reach = yield from dial("F", 250)
    check("Reach previews the selection, falloff and cutoff, then clears on confirm",
          np.all(reach[selected] == 1) and np.any((reach[near] > 0) & (reach[near] < 1))
          and np.all(reach[far] == 0) and tool.host.active.adjustment_field is None)
    yield from dial("C", 300)
    moved = norm_rows(coords(obj) - base)
    check("conform reaches unselected geometry inside the reach", moved[near].max() > 1e-3, moved[near].max())
    check("conform leaves geometry beyond the reach", moved[far].max() < 1e-6, moved[far].max())
    simple = coords(obj)
    send("D")
    yield
    detailed = coords(obj)
    check("idle D distinguishes the Curve profile from motion",
          tool.host.active.hud()[1] == "D Conform Detailed section")
    check("Detailed Conform changes the selected profile and respects Reach",
          np.max(abs(detailed[selected] - simple[selected])) > 1e-4
          and np.array_equal(detailed[far], base[far]))
    send("D")
    yield
    check("returning to Simple Conform restores the preview", np.array_equal(coords(obj), simple))
    yield from dial("C", -400)
    yield from drag(x, y, 0, 50)
    moved = norm_rows(coords(obj) - base)
    check("the selection moved", moved[selected].max() > 0.05, moved[selected].max())
    check("unselected geometry inside the reach follows", moved[near].max() > 0.01, moved[near].max())
    check("geometry beyond the reach stays", moved[far].max() < 1e-6, moved[far].max())
    path = tool.host.active.s.guide.lines().copy()
    send("E")
    yield
    send("MOUSEMOVE", at=(region.width // 2 + 270, region.height // 2))
    yield
    check("Hold ends shows the provisional adjustment", tool.host.active.adjustment_field.max() > .9)
    g = tool.host.active.s.guide
    held_path = g.held_path()
    check("Hold preview pins the centerline ends without changing the editable path",
          np.array_equal(g.lines(), path) and held_path is not None
          and np.allclose(held_path[[0,-1]], g.guide.P[[0,-1]])
          and np.max(abs(held_path - g.guide.P)) > .01)
    yield from shot("curve_hold")
    yield from history()
    check("undo during Hold ends clears its preview and restores the last edit",
          tool.host.active.mode is None and tool.host.active.adjustment_field is None
          and np.array_equal(norm_rows(coords(obj) - base), moved))
    yield from dial("E", 12)
    eased = norm_rows(coords(obj) - base)
    check("a little hold ends changes the result only a little", 0 < np.abs(eased - moved).max() < 0.1 * moved.max(),
          f"{np.abs(eased - moved).max():.4f} of {moved.max():.4f}")
    hold = yield from dial("E", 400)
    held = norm_rows(coords(obj) - base)
    edge = selected & ((t["u"] < 0.36) | (t["u"] > 0.64))
    check("Hold ends previews the held fraction inside the active reach",
          hold[edge].min() > .95 and hold[selected].min() < .05 and hold[far].max() == 0)
    check("full hold ends pins the selection's ends", held[edge].max() < 0.02 * moved.max(), held[edge].max())
    yield from shot("partial")
    send("BACK_SPACE")
    yield
    check("Backspace undoes reach, conform and hold ends too", np.abs(coords(obj) - base).max() < 1e-5,
          np.abs(coords(obj) - base).max())
    send("ESC")
    yield
    check("cancel restores the mesh", np.abs(coords(obj) - base).max() < 1e-6, np.abs(coords(obj) - base).max())

    # 4. a bare edge path on a sheet, bent sharply with a wide reach
    from tests.warp import falloff
    V, F = falloff.grid(41)
    chain = np.zeros(len(V), bool)
    chain[np.arange(12, 29) * 41 + 20] = True
    obj = make("sheet", V, F, chain)
    yield
    base = coords(obj)
    x, y, count = control_on_screen(obj, 1)
    start("invoke on an edge path")
    yield
    check("an edge path gets a Curve", tool.host.active.s.guide.name == "Curve", tool.host.active.s.guide.name)
    yield from dial("F", 150)
    yield from drag(x, y, 0, 70)
    X = coords(obj)
    up = np.cross(X[F[:, 1]] - X[F[:, 0]], X[F[:, 2]] - X[F[:, 0]])[:, 2]
    flat = np.cross(base[F[:, 1]] - base[F[:, 0]], base[F[:, 2]] - base[F[:, 0]])[:, 2]
    check("a sharp bend with a wide reach folds few triangles", (up * flat < 0).mean() < 0.01, f"{(up * flat < 0).sum()} of {len(F)}")
    yield from shot("sheet")
    send("NUMPAD_PLUS", ctrl=True, at=(35, region.height-50))
    send("D")
    yield
    send("RET")
    yield
    check("edge path edit applied without error", np.isfinite(coords(obj)).all())

    # 5. shapes from the hand test: a capped cylinder, face bands inside a sheet, an edge ring
    nv, nu = 24, 31
    ring = 2 * np.pi * np.arange(nv) / nv
    V = np.array([[0.5 * np.cos(a), 0.5 * np.sin(a), 0.2 * i] for i in range(nu) for a in ring] + [[0, 0, 0], [0, 0, 0.2 * (nu - 1)]])
    F = ([[i * nv + j, i * nv + (j + 1) % nv, (i + 1) * nv + (j + 1) % nv, (i + 1) * nv + j] for i in range(nu - 1) for j in range(nv)]
         + [[nu * nv, (j + 1) % nv, j] for j in range(nv)] + [[nu * nv + 1, (nu - 1) * nv + j, (nu - 1) * nv + (j + 1) % nv] for j in range(nv)])
    nx = 21
    sheet = np.array([[0.2 * x, 0.2 * y, 0.0] for y in range(nx) for x in range(nx)])
    cols, rows = np.arange(nx * nx) % nx, np.arange(nx * nx) // nx
    for name, V, F, select, axis, width, kind in (
            ("capped cylinder", V, F, np.ones(len(V), bool), 2, 1.0, "Curve"),
            ("face band in a sheet", sheet, quads(nx, nx), cols < 6, 1, 1.0, "Sheet"),
            ("edge ring in a sheet", sheet, quads(nx, nx), (cols == 8) | (cols == 9), 1, 0.2, "Curve")):
        obj = make(name, V, F, select)
        yield
        C = tool.Curve(tool.EditMesh(obj.data).session).C0
        lo, hi = V[select][:, axis].min(), V[select][:, axis].max()
        along = np.sort(C[[0, -1], axis])
        side = np.delete(C - V[select].mean(0), axis, 1)
        check(f"{name}: the Curve's ends stay within the selection", lo - 1e-6 <= along[0] < lo + 0.1 * (hi - lo)
              and hi - 0.1 * (hi - lo) < along[1] <= hi + 1e-6, f"{along.round(3)} in {lo:.3f}..{hi:.3f}")
        check(f"{name}: the Curve runs down the middle", np.abs(side).max() < 0.05 * width, np.abs(side).max())
        start(f"invoke on {name}")
        yield
        check(f"{name}: gets a {kind}", tool.host.active.s.guide.name == kind, tool.host.active.s.guide.name)
        if name == "face band in a sheet":
            check("a flat 5 x 20 face band's Sheet is 3 x 3", tool.host.active.s.guide.counts == [3, 3], tool.host.active.s.guide.count())
            send("W")
            yield
            check("W switches the band to a Curve", tool.host.active.s.guide.name == "Curve", tool.host.active.s.guide.name)
            send("W")
            yield
            check("and W again back to a 3 x 3 Sheet", tool.host.active.s.guide.name == "Sheet" and len(tool.host.active.s.guide.C) == 9,
                  f"{tool.host.active.s.guide.name} {len(tool.host.active.s.guide.C)}")
            send("LEFTMOUSE", at=to_screen(controls()[4]))
            yield
            yield from lift(controls()[4], 58)
            arched, grid = coords(obj), controls()
            send("W")
            yield
            check("W binds a Curve to the edited band", tool.host.active.s.guide.name == "Curve"
                  and np.array_equal(coords(obj), arched))
            send("W")
            yield
            check("an untouched round trip restores the exact Sheet guide",
                  np.array_equal(controls(), grid) and np.array_equal(coords(obj), arched))
            send("W")
            yield
            yield from lift(controls()[1], 25)
            raised, curve = coords(obj), controls()
            check("Curve adds height to the arch without flattening the band",
                  np.min(raised[select, 2] - arched[select, 2]) > .01
                  and np.ptp(raised[select, 2] - arched[select, 2]) < 1e-5)
            send("W")
            yield
            send("A")
            yield
            check("Sheet inherits both edits after a refresh", len(controls()) == 9
                  and np.array_equal(coords(obj), raised))
            yield from history()
            check("undo W restores live Curve on the arch",
                  np.array_equal(controls(), curve) and np.array_equal(coords(obj), raised))
            yield from history()
            check("undo Curve edit stops at the Sheet result", np.array_equal(coords(obj), arched))
            yield from history(2, redo=True)
            check("redo across W restores both edits", np.array_equal(coords(obj), raised))
        if name == "edge ring in a sheet":
            send("W")
            yield
            check("W cannot make a Sheet of a band one face wide: it stays a Curve", tool.host.active.s.guide.name == "Curve",
                  tool.host.active.s.guide.name)
            check("W explains the width requirement without opening Keys",
                  "more than one face wide" in tool.host.active.hud()[1] and not tool.host.active.help_open)
        yield from shot(name.replace(" ", "_"))
        send("ESC")
        yield
    obj = make("narrow band", sheet, quads(nx, nx), (cols >= 3) & (cols <= 7) & (rows >= 2) & (rows <= 19))
    yield
    session = tool.EditMesh(obj.data).session
    guide = session.guide
    check("a face band 4 wide and 17 long inside a sheet gets a Sheet", guide.name == "Sheet", guide.name)
    at = sorted((int(round(x / 0.2)), int(round(y / 0.2))) for x, y, _ in sheet[session.chosen[guide.markers()]])
    check("its four corner markers sit on its four corners", at == [(3, 2), (3, 19), (7, 2), (7, 19)], at)

    # 6. Sheet: a square patch of faces inside a larger jittered, triangulated flat sheet
    V, F, i, j = flat_sheet()
    patch = (i >= 8) & (i <= 22) & (j >= 8) & (j <= 22)
    obj = make("patch", V, F, patch)
    yield
    base = coords(obj)
    partial_write(obj)
    start("invoke on a square patch")
    yield
    s = tool.host.active.s
    check("a flat square patch gets a 3 x 3 Sheet", s.guide.name == "Sheet" and s.guide.counts == [3, 3],
          f"{s.guide.name} {s.guide.count()}")
    send("LEFTMOUSE", at=to_screen(controls()[0]))
    yield
    send("NUMPAD_MINUS", ctrl=True)
    yield
    check("minimum grid size explains the limit and keeps the selected corner",
          "minimum" in tool.host.active.hud()[1] and np.flatnonzero(tool.host.active.selected).tolist() == [0]
          and not tool.host.active.history.undo and np.array_equal(coords(obj), base))
    send("B")
    yield
    check("Crown explains how to target one direction on a Sheet",
          "Alt+click" in tool.host.active.hud()[1] and tool.host.active.mode is None)
    send("G")
    send("G")
    yield
    check("a fixed corner points to K and preserves the selection",
          "K" in tool.host.active.hud()[1] and np.flatnonzero(tool.host.active.selected).tolist() == [0]
          and np.array_equal(coords(obj), base))
    send("A", alt=True)
    yield
    yield from inspect_influence(obj, "Sheet", 4)
    send("MOUSEMOVE", at=(35, region.height-50))
    yield
    deadline = time.monotonic()+3
    while tool.host.active.hover_timer is not None and time.monotonic() < deadline:
        yield
    check("leaving the Sheet clears the hover and stops animation",
          tool.host.active.hover.field(time.monotonic()) is None and tool.host.active.hover_timer is None)
    check("Sheet strip keeps Keys anchored and offers Crown",
          np.allclose(keys, strip_position("?"))
          and guide_tools() == ["Keys", "Insert", "Dissolve", "Slide", "Relax", "Crown"])
    check_key_group("Sheet", "Influence", ("F", "Reach"), ("E", "Hold rim"))
    check_key_group("Sheet", "Conform", ("C", "Conform"), ("D", "Detail"))
    hud = " / ".join(tool.host.active.hud())
    check("the HUD shows the grid and mentions K for a Sheet", "Sheet    3 × 3" in hud and "K Place corners" in hud, hud)
    check("corner markers start hidden and ungrabbable", not tool.host.active.placing
          and tool.host.active.pick_marker(bpy.context, Vector(to_screen(base[s.chosen[s.guide.markers()[0]]]))) is None)
    check("invoking the Sheet leaves the mesh unchanged", np.abs(coords(obj) - base).max() < 1e-6, np.abs(coords(obj) - base).max())
    corners = s.chosen[s.guide.markers()]
    miss = [min(max(abs(i[m] - a), abs(j[m] - b)) for m in corners) for a, b in ((8, 8), (22, 8), (22, 22), (8, 22))]
    check("the four corner markers sit on the patch's four corners, within one rim vertex", max(miss) <= 1,
          f"{[(int(i[m]), int(j[m])) for m in corners]}")
    rim = s.chosen[s.guide.rim]
    inner = patch & (i >= 11) & (i <= 19) & (j >= 11) & (j <= 19)
    hold = yield from dial("E", 165, keep=False)
    check("Hold rim marks the border and leaves the middle clear, even before editing",
          hold[rim].min() > .99 and hold[inner].min() == 0 and not hold[~patch].any())
    check("reverting Hold rim clears the color without moving the sheet",
          tool.host.active.adjustment_field is None and np.array_equal(coords(obj), base))
    send("LEFTMOUSE", at=to_screen(controls()[4]))
    yield
    check("click selects the interior control", np.flatnonzero(tool.host.active.selected).tolist() == [4], tool.host.active.selected)
    yield from lift(controls()[4], 80)
    moved = coords(obj) - base
    rise = moved[inner, 2].max()
    check("G Z on an interior control lifts the patch", rise > 0.05, rise)
    check("the patch's rim moves less than its middle", norm_rows(moved[rim]).max() < 0.5 * rise,
          f"rim {norm_rows(moved[rim]).max():.4f}, middle {rise:.4f}")
    check("with no reach, unselected vertices stay", np.abs(moved[~patch]).max() < 1e-9, np.abs(moved[~patch]).max())
    yield from save_preview(obj, base)
    yield from shot("sheet_lift")
    yield from dial("F", 150)
    moved = coords(obj) - base
    check("with reach, the interior lift reaches the surroundings", norm_rows(moved[~patch]).max() > 0.1 * rise,
          f"{norm_rows(moved[~patch]).max():.4f} of {rise:.4f}")
    yield from shot("sheet_interior_reach")
    reached = coords(obj)
    x, y = region.width // 2, region.height // 2
    send("F")
    yield
    send("MOUSEMOVE", at=(x - 150, y))
    yield
    short = coords(obj)
    check("shrinking Reach restores the surroundings without changing the patch",
          np.array_equal(short[~patch], base[~patch]) and np.array_equal(short[patch], reached[patch]))
    send("MOUSEMOVE", at=(x, y))
    yield
    check("extending Reach again reproduces the edit", np.array_equal(coords(obj), reached))
    send("RIGHTMOUSE", "PRESS", (x, y))
    yield
    check("cancelled Reach clears the highlight and retains the edit",
          tool.host.active.adjustment_field is None and np.array_equal(coords(obj), reached))
    send("K")
    yield
    yield from shot("sheet_interior_reach_corners")
    send("K")
    yield
    reach = s.reach
    gap = np.min(np.linalg.norm(base[:, None, :2] - base[None, patch, :2], axis=2), axis=1)   # straight-line distance to the patch
    send("LEFTMOUSE", at=to_screen(controls()[1]))
    yield
    yield from lift(controls()[1], 80)
    moved = norm_rows(coords(obj) - base)
    near, far = ~patch & (gap < 0.3 * reach), ~patch & (gap > reach)
    check("with reach, unselected vertices near the patch follow a lifted rim", moved[near].max() > 0.02,
          f"{moved[near].max():.4f} (reach {reach:.3f})")
    check("and those beyond the reach stay", far.any() and moved[far].max() < 1e-9, moved[far].max())
    yield from shot("sheet_reach")
    send("BACK_SPACE")
    yield
    check("Backspace puts the patch back", np.abs(coords(obj) - base).max() < 1e-6, np.abs(coords(obj) - base).max())

    # the surroundings, on edits of known size with the reach half the patch's size; the old rule (each
    # unselected vertex copying its nearest selected vertex's displacement by its weight) for comparison
    g = s.guide
    E = s.E
    cross = patch[E[:, 0]] != patch[E[:, 1]]
    outside = np.zeros(len(base), bool)
    outside[E[cross].ravel()] = True
    outside &= ~patch                                # just outside the rim
    touching = patch[E].all(1) & np.isin(E, rim).any(1)
    length = norm_rows(base[E[:, 0]] - base[E[:, 1]])
    beyond = ~patch & (s.dist > s.size / 2)

    def edit(C, ends=0.0):
        g.C, s.reach, s.ends = C, s.size / 2, ends
        tool.host.active.refresh()
        w = s.weights()
        old = w[:, None] * (g.patch_positions(0) - s.Vs)[s.near]
        return coords(obj) - base, old

    def slopes(d, edges):
        return norm_rows(d[E[edges, 0]] - d[E[edges, 1]]) / length[edges]

    def roughness(d):
        """RMS of each surrounding vertex's displacement from a quadratic fitted to it within 0.25: creases, not slopes."""
        out = []
        for v in np.flatnonzero(~patch & (s.weights() > 0)):
            o = base[:, :2] - base[v, :2]
            nb = np.flatnonzero((o**2).sum(1) < 0.25**2)
            A = np.column_stack([np.ones(len(nb)), o[nb], o[nb]**2, o[nb, 0] * o[nb, 1]])
            out.append(np.linalg.norm(d[v] - np.linalg.lstsq(A, d[nb], rcond=None)[0][0]))
        return np.sqrt(np.mean(np.square(out)))

    def raised(k):
        C = g.C0.copy()
        C[k, 2] += 0.3
        return C

    still, _ = edit(g.C0.copy())
    check("an unedited Sheet with reach moves nothing", np.abs(s.positions() - s.V0).max() < 1e-12 and np.abs(still).max() < 1e-6,
          np.abs(s.positions() - s.V0).max())
    d, old = edit(raised(4))
    peak = norm_rows(d).max()
    check("lifting the interior control moves the surroundings just outside the rim (old rule: barely)",
          norm_rows(d[outside]).max() > 0.1 * peak > norm_rows(old[outside]).max(),
          f"{norm_rows(d[outside]).max():.4f}, old {norm_rows(old[outside]).max():.4f}, peak {peak:.4f}")
    check("there, continuing the bulge's slope outward: downward", d[outside, 2].mean() < 0, d[outside, 2].mean())
    jump = norm_rows(d[E[cross, 0]] - d[E[cross, 1]]).max()
    check("and continuous with the rim: per unit length, no edge across it changes more than the patch's own edges at the rim",
          slopes(d, cross).max() <= slopes(d, touching).max(),
          f"jump {jump:.4f} ({jump / peak:.1%} of peak; old {norm_rows(old[E[cross, 0]] - old[E[cross, 1]]).max():.4f}), "
          f"slope {slopes(d, cross).max():.2f} vs {slopes(d, touching).max():.2f}")
    check("vertices beyond the reach stay", np.abs(d[beyond]).max() < 1e-9, np.abs(d[beyond]).max())
    d, _ = edit(raised(4), ends=0.5)
    check("full hold rim keeps the rim still under an interior lift", norm_rows(d[rim]).max() < 1e-6 and d.max() > 0.1,
          norm_rows(d[rim]).max())
    turn = np.radians(20)
    Rx = np.array([[1, 0, 0], [0, np.cos(turn), -np.sin(turn)], [0, np.sin(turn), np.cos(turn)]])
    centre = g.C0.mean(0)
    d, old = edit((g.C0 - centre) @ Rx.T + centre)
    expect = s.weights() * (((base - centre) @ Rx.T + centre - base)[:, 2])    # the tilted plane extended, by the falloff
    near = ~patch & (s.weights() > 0)
    miss, old_miss = np.abs(d[:, 2] - expect), np.abs(old[:, 2] - expect)
    check("tilting the patch 20 degrees: just outside the rim the surroundings continue its plane",
          miss[outside].max() < 0.002, f"{miss[outside].max():.5f} (old {old_miss[outside].max():.4f}) of rim height "
          f"{np.abs(expect[outside]).max():.3f}")
    check("and over the whole reach, weighted by the falloff", miss[near].max() < 0.005,
          f"{miss[near].max():.5f} (old {old_miss[near].max():.4f})")
    d, old = edit(raised(1))
    new_rough, old_rough = roughness(d), roughness(old)
    check("lifting a rim control leaves the surroundings smoother than the old rule did", new_rough < 0.9 * old_rough,
          f"{new_rough:.5f} vs old {old_rough:.5f}")
    send("BACK_SPACE")
    yield
    check("Backspace after the measured edits puts the patch back", np.abs(coords(obj) - base).max() < 1e-6,
          np.abs(coords(obj) - base).max())

    # dragging a corner marker to another rim vertex: only with K
    target = g.rim[(g.corners[0] + 3) % len(g.rim)]
    mark = to_screen(base[s.chosen[g.markers()[0]]])
    send("LEFTMOUSE", "PRESS", mark)
    yield
    check("without K, pressing a corner does not grab it", tool.host.active.mode == "press", tool.host.active.mode)
    send("LEFTMOUSE", "RELEASE", mark)
    send("A", alt=True)
    send("K")
    yield
    check("K turns corner placing on, and the HUD says so", tool.host.active.placing and "K Place corners On" in " ".join(tool.host.active.hud()),
          tool.host.active.hud())
    send("LEFTMOUSE", "PRESS", mark)
    yield
    check("with K, pressing a corner's mark grabs the corner", tool.host.active.mode == "corner", tool.host.active.mode)
    to = to_screen(base[s.chosen[target]])
    send("MOUSEMOVE", at=to)
    yield
    send("LEFTMOUSE", "RELEASE", to)
    yield
    check("releasing it moves that corner to the rim vertex under the mouse", g.markers()[0] == target and tool.host.active.mode is None,
          f"{g.markers()[0]} vs {target}")
    check("the Sheet re-inferred there leaves the mesh unchanged", np.abs(coords(obj) - base).max() < 1e-6,
          np.abs(coords(obj) - base).max())
    send("LEFTMOUSE", at=to_screen(controls()[4]))
    yield
    yield from lift(controls()[4], 80)
    lifted = coords(obj)
    yield from shot("sheet_corner_moved")
    send("RET")
    yield
    check("Sheet: apply keeps the result", np.abs(coords(obj) - lifted).max() < 1e-6 and np.abs(lifted - base).max() > 0.05)
    with context():
        bpy.ops.ed.undo()
    yield
    obj = bpy.data.objects["patch"]
    check("Sheet: still in Edit Mode after Undo", obj.mode == "EDIT", obj.mode)
    check("Sheet: one Undo restores the mesh", np.abs(coords(obj) - base).max() < 1e-5, np.abs(coords(obj) - base).max())

    # 7. Sheet conform: a cylinder-bend patch with 3% normal noise
    x, clean, _, normal, faces, _, _ = sheet_probe.case("cylinder", 0.03)
    obj = make("cylinder bend", x, faces, np.ones(len(x), bool))
    yield
    base = coords(obj)
    start("invoke on a noisy cylinder-bend patch")
    yield
    check("the cylinder-bend patch gets a Sheet, conforming to the fine height", tool.host.active.s.guide.name == "Sheet" and tool.host.active.s.guide.detail,
          tool.host.active.s.guide.name)
    yield from dial("C", 400)
    noise = lambda X: np.sqrt(np.mean(((X - clean) * normal).sum(1) ** 2))
    check("C to 100% at least halves the normal noise", tool.host.active.s.conform == 1 and noise(coords(obj)) < 0.5 * noise(base),
          f"{noise(base):.4f} -> {noise(coords(obj)):.4f}")
    yield from shot("sheet_conform")
    fine = coords(obj)
    send("C")
    yield
    send("D")
    yield
    smooth = coords(obj)
    bm = bmesh.from_edit_mesh(obj.data)
    shown_normals = np.array([v.normal[:] for v in bm.verts])
    bm.normal_update()
    check("Smooth updates reflection normals during the live preview",
          np.allclose(shown_normals, [v.normal[:] for v in bm.verts], atol=1e-6))
    check("D during Conform previews Smooth on the sheet",
          "D Detail Smooth" in " ".join(tool.host.active.hud())
          and np.max(abs(smooth-fine)) > .001)
    send("ESC")
    yield
    check("cancel Conform restores Fine Height and its shape",
          tool.host.active.s.guide.detail and np.array_equal(coords(obj), fine))
    send("D")
    yield
    check("D from idle gives the same Smooth result", np.array_equal(coords(obj), smooth))
    op = tool.host.active
    check("idle D announces the profile beside the Sheet status with Keys closed",
          not op.help_open and op.hud()[1] == "D Conform Smooth")
    yield from shot("sheet_detail")
    send("D")
    yield
    check("next toggle replaces the previous profile", op.hud()[1] == "D Conform Fine height")
    deadline = time.monotonic() + 4
    while op.hover_timer is not None and time.monotonic() < deadline:
        yield
    check("shortcut feedback clears without another event or mesh change",
          op.hover_timer is None and op.notice is None and np.array_equal(coords(obj), fine))
    send("ESC")
    yield
    check("cancel restores the cylinder-bend patch", np.abs(coords(obj) - base).max() < 1e-6, np.abs(coords(obj) - base).max())

    # A dense patch has enough vertices to exercise the multilevel solver.
    x, _, _, _, faces, _, _ = sheet_probe.case("saddle", .001, nu=73, nv=65)
    obj = make("dense saddle", x, faces, np.ones(len(x), bool))
    yield
    base = coords(obj)
    start("invoke on a dense saddle")
    yield
    check("dense saddle opens as a compact Sheet without moving the mesh",
          tool.host.active.s.guide.name == "Sheet" and len(controls()) == 9
          and np.array_equal(coords(obj), base))
    send("LEFTMOUSE", at=to_screen(controls()[4]))
    yield
    check("the saddle center is selected", np.flatnonzero(tool.host.active.selected).tolist() == [4])
    yield from lift(controls()[4], 45)
    raised_saddle = coords(obj)
    check("the central lift follows the saddle and holds its corners",
          norm_rows(raised_saddle - base).max() > .01
          and np.max(abs((raised_saddle - base)[[0, 64, -65, -1]])) < .001)
    yield from history()
    check("dense Sheet undo restores the mesh exactly", np.array_equal(coords(obj), base))
    send("ESC")
    yield

    # 8. a band bent along its length: 3 controls across, more along; + and - along, with Shift across
    x = np.linspace(0, 4.8, 25)
    V = np.array([[x[k], 0.2 * a, np.sin(2 * np.pi * x[k] / 4.8)] for k in range(25) for a in range(9)])
    obj = make("bent band", V, quads(9, 25), np.ones(len(V), bool))
    yield
    base = coords(obj)
    start("invoke on a band bent along its length")
    yield
    g = tool.host.active.s.guide
    across, along = (lambda: g.counts[1 - g.long]), (lambda: g.counts[g.long])
    check("a band bent along its length gets a Sheet 3 across and more along", g.name == "Sheet" and across() == 3 and along() > 3,
          g.count())
    yield from shot("bent_band")
    n = along()
    yield from lift(controls()[0], 60)
    check("fixture: the lift moved the band", np.abs(coords(obj) - base).max() > 0.05)
    lifted = coords(obj)
    send("EQUAL", ctrl=True, at=(35, region.height-50))
    yield
    check("+ adds a control along and keeps the edit", (across(), along()) == (3, n + 1)
          and np.array_equal(coords(obj), lifted), f"{g.count()} {np.abs(coords(obj) - lifted).max()}")
    check("the HUD shows the grid across x along", f"Sheet    3 × {n + 1}" in " ".join(tool.host.active.hud()), tool.host.active.hud()[1])
    send("MINUS", ctrl=True, at=(35, region.height-50))
    yield
    check("- takes it away again", (across(), along()) == (3, n), g.count())
    for key, want in (("EQUAL", 4), ("PLUS", 5), ("NUMPAD_PLUS", 6), ("NUMPAD_PLUS", 6), ("NUMPAD_MINUS", 5), ("MINUS", 4)):
        send(key, shift=True, ctrl=True, at=(35, region.height-50))
        yield
        check(f"Shift+{key} sets the count across to {want}, leaving along", (across(), along()) == (want, n), g.count())
    for _ in range(4):
        send("NUMPAD_MINUS", ctrl=True, at=(35, region.height-50))
    yield
    check("- stops at 3 along", along() == 3, g.count())
    check("resizing both axes keeps the bent band", np.array_equal(coords(obj), lifted))
    yield from lift(controls()[5], 32)
    check("the new grid remains editable", np.abs(coords(obj) - lifted).max() > 0.01)
    send("ESC")
    yield
    check("cancel restores the bent band", np.abs(coords(obj) - base).max() < 1e-6, np.abs(coords(obj) - base).max())

    # 9. The two intersecting midlines of a panel should lift independently.
    nx = 33
    V = np.array([(x/8, y/8, 0.) for y in range(nx) for x in range(nx)])
    obj = make("crossed arches", V, quads(nx, nx), np.ones(len(V), bool))
    yield
    start("invoke on the arch panel")
    yield
    for group, amount in (((3, 4, 5), 115), ((1, 4, 7), 38)):
        # Click between handles on the visible curve, away from the intersection.
        line = tool.host.active.s.guide.lines()[1 if group[0] == 3 else 4]
        send("LEFTMOUSE", at=to_screen(line[8]), alt=True)
        yield
        check(f"Alt+click selects just the midline {group}", tuple(np.flatnonzero(tool.host.active.selected)) == group)
        yield from lift(controls()[4], amount)
    heights = coords(obj)[:, 2].reshape(nx, nx)
    a, b = sorted([heights[nx//2, 0], heights[0, nx//2]])
    check("a high arch and a shallower transverse arch", .05 < a < .5 * b, (a,b))
    miss = np.abs(heights - heights[:, :1] - heights[:1, :]).max()
    check("the cross section stays the same along the arch", miss < 1e-5, miss)
    yield from shot("double_arch")
    send("LEFTMOUSE", at=to_screen(tool.host.active.s.guide.lines()[1, 8]), alt=True, shift=True)
    yield
    check("Shift+Alt+click combines the two midlines", np.flatnonzero(tool.host.active.selected).tolist() == [1, 3, 4, 5, 7])
    g = tool.host.active.s.guide
    clean, pins = coords(obj), controls()
    crossed = tool.host.active.selected.copy()
    for _ in range(2):
        send("G",at=to_screen(pins[4]))
        yield
    check("GG never substitutes a point for a mixed selection",
          tool.host.active.mode is None and np.array_equal(crossed,tool.host.active.selected)
          and np.array_equal(coords(obj),clean))
    send("EQUAL",at=to_screen(g.lines()[0,8]))
    yield
    yield from lift(controls()[1],50)
    crease = coords(obj)
    send("MINUS",at=to_screen(g.lines()[4,8]))
    yield
    check("removing an edited row leaves an extra bend",
          np.allclose(controls(),pins) and np.array_equal(coords(obj),crease) and abs(crease-clean).max()>.02)
    yield from shot("patch_kink")
    yield from try_refit(obj, "Sheet")
    yield from dial("L",190,keep=False)
    check("cancelling Patch Relax restores the bend",np.array_equal(coords(obj),crease))
    yield from dial("L",125)
    partial = coords(obj)
    check("partial Patch Relax eases the retained crease without moving the controls",
          np.allclose(controls(),pins) and 0 < np.linalg.norm(partial-clean) < np.linalg.norm(crease-clean))
    yield from dial("L",260)
    check("full Patch Relax restores both original arch profiles",
          np.allclose(controls(),pins) and np.max(abs(coords(obj)-clean))<1e-6)
    yield from shot("patch_relaxed")
    send("LEFTMOUSE", at=to_screen(tool.host.active.s.guide.lines()[1, 8]), alt=True)
    yield
    anchors = controls().copy()
    yield from dial("B", 185, keep=False)
    check("cancelling crown restores both arches", np.array_equal(coords(obj)[:, 2], heights.ravel()))
    yield from dial("B", 200)
    fuller = coords(obj)[:, 2].reshape(nx, nx)
    diff = fuller - heights
    check("a fuller crown lifts both shoulders, leaving the handles, feet and peak alone",
          np.array_equal(controls(), anchors) and abs(diff[::16, ::16]).max() < 1e-6
          and diff.max() > .08 and diff.min() > -1e-6 and abs(fuller.max()-heights.max()) < 1e-6,
          (diff.min(),diff.max()))
    check("a change in one crown leaves the other profile intact",
          min(np.ptp(diff, axis=0).max(), np.ptp(diff, axis=1).max()) < 1e-6)
    yield from shot("fuller")
    crowned = coords(obj)
    selected_row = tool.host.active.selected.copy()
    send("V")
    yield
    box = controls()
    pivot = box.mean(0)
    start_at = to_screen(pivot) + [160, 0]
    send("S", at=start_at)
    send("X", at=start_at)
    yield
    send("MOUSEMOVE", at=start_at + [50, 0])
    yield
    send("RET")
    yield
    wide = coords(obj)
    stretch = np.ptp(controls()[:, 0]) / np.ptp(box[:, 0])
    expected = (anchors - pivot) * [stretch, 1, 1] + pivot
    send("V")
    yield
    check("wider Sheet has its original live crown and selected row",
          stretch > 1.2 and np.array_equal(coords(obj), wide)
          and np.allclose(controls(), expected, atol=2e-6)
          and np.array_equal(selected_row, tool.host.active.selected)
          and "Crown +100%" in " ".join(tool.host.active.hud()), tool.host.active.hud())
    g = tool.host.active.s.guide
    target = g.rim[(g.corners[0] + 3) % len(g.rim)]
    send("K")
    yield
    send("LEFTMOUSE", "PRESS", to_screen(wide[g.markers()[0]]))
    yield
    send("MOUSEMOVE", at=to_screen(wide[target]))
    yield
    send("LEFTMOUSE", "RELEASE", to_screen(wide[target]))
    yield
    check("remapping a Sheet corner keeps the widened arch",
          tool.host.active.s.guide.markers()[0] == target and np.array_equal(coords(obj), wide))
    yield from history()
    send("K")
    yield
    check("undo corner placement returns to the live crown",
          "Crown +100%" in " ".join(tool.host.active.hud()) and np.array_equal(coords(obj), wide))
    send("F", shift=True)
    yield
    check("refitting after Cage keeps the selected row and its live crown",
          np.array_equal(coords(obj), wide) and np.array_equal(selected_row, tool.host.active.selected)
          and "Crown +100%" in " ".join(tool.host.active.hud()) and "Shift+F Restore previous fit" in " ".join(tool.host.active.hud()))
    yield from dial("B", -200)
    check("undoing the crown by hand keeps Cage width and both original profiles",
          np.allclose(coords(obj)[:, :2], wide[:, :2], atol=2e-6)
          and np.allclose(coords(obj)[:, 2], heights.ravel(), atol=2e-6))
    yield from history(5)
    check("undo through both switches restores the original arch and row",
          np.array_equal(coords(obj), crowned) and np.array_equal(selected_row, tool.host.active.selected))
    yield from dial("B", -400)
    tighter = coords(obj)[:, 2].reshape(nx, nx)
    check("a tighter crown lowers the shoulders without lowering the apex",
          (heights - tighter).max() > .05 and abs(tighter.max() - heights.max()) < 1e-6)
    yield from shot("tighter")
    yield from dial("B", -200, keep=False)
    check("cancel returns from the extended range to the original tight arch",
          np.array_equal(coords(obj)[:, 2], tighter.ravel()))
    yield from dial("B", -200)
    peaked = coords(obj)[:, 2].reshape(nx, nx)
    check("crown tightens past the previous limit without moving the peak or feet",
          (tighter - peaked).max() > .035 and abs(peaked.max()-heights.max()) < 1e-6
          and np.array_equal(controls(), anchors) and abs(peaked[::16,::16]-heights[::16,::16]).max() < 1e-6)
    check("no secondary bends on either profile", all(np.diff(peaked, n=2, axis=i).max() < 1e-6 for i in (0,1)))
    yield from shot("peaked")
    tighter = peaked
    g = tool.host.active.s.guide
    shaped = coords(obj)
    direct = to_screen(g.lines()[0,5])
    send("EQUAL",at=(35, region.height-50))
    yield
    send("MOUSEMOVE",at=direct)
    yield
    check("plus away previews a transverse line at the pointer",
          np.array_equal(controls(),anchors) and len(tool.host.active.cut_preview)==1
          and np.linalg.norm(to_screen(tool.host.active.cut_preview[0,0])-direct)<4)
    send("ESC")
    yield
    send("EQUAL", at=direct)
    yield
    check("hover plus splits only one span of the peaked double arch",
          g.counts == [3,4] and np.flatnonzero(tool.host.active.selected).tolist()==[1,5,9]
          and np.allclose(controls()[~tool.host.active.selected],anchors) and np.array_equal(coords(obj),shaped))
    before = controls()
    check("direct cut lands at the pointer", np.linalg.norm(to_screen(before[1])-direct)<4)
    at = to_screen(before[6])  # Hover another crossing while a whole line is selected.
    travel = to_screen(before[2]) - to_screen(before[0])
    for key in ("ESC", "RET"):
        send("G", at=at)
        yield
        send("G", at=at)
        yield
        send("MOUSEMOVE", at=at + 40*travel/np.linalg.norm(travel))
        yield
        preview = tool.host.active.display_guide().C.copy()
        if key == "RET":
            yield from shot("sheet_slide")
        send(key)
        yield
        check(f"GG {key} slides only the new line and keeps both arches",
              np.allclose(controls(),before if key=="ESC" else preview)
              and np.max(abs(preview-before))>.01 and np.allclose(preview[~tool.host.active.selected],anchors)
              and np.array_equal(coords(obj),shaped))
    send("MINUS", at=to_screen(g.lines()[4,8]))
    yield
    check("hover minus keeps the asymmetric crowns and original grid",
          np.allclose(controls(),anchors) and np.array_equal(coords(obj),shaped))
    # Nothing selected, even with the pointer on the middle crossing.
    at = to_screen(controls()[4])
    send("G",at=at)
    yield
    send("MOUSEMOVE",at=at+(8,3))
    yield
    send("G",at=at+(8,3))
    yield
    check("GG without selection restores G and stays idle", tool.host.active.mode is None
          and not tool.host.active.selected.any() and np.allclose(controls(),anchors)
          and np.array_equal(coords(obj),shaped))
    send("LEFTMOUSE",at=at)
    yield
    move = to_screen(g.lines()[1,20])-at
    center = at
    at = to_screen(controls()[1])
    for key in ("ESC","RET"):
        send("G", at=at)
        yield
        send("G", at=at)
        yield
        send("MOUSEMOVE",at=at+move)
        yield
        candidate = tool.host.active.display_guide().C.copy()
        check("GG keeps the selected dot when another is under the cursor",
              np.linalg.norm(to_screen(candidate[4])-center)>5 and np.flatnonzero(tool.host.active.selected).tolist()==[4] and np.allclose(np.delete(candidate,4,0),np.delete(anchors,4,0))
              and np.array_equal(coords(obj),shaped))
        send(key,at=at+move)
        yield
        check(f"single slide {key} keeps the canopy",np.allclose(controls(),anchors if key=="ESC" else candidate)
              and np.array_equal(coords(obj),shaped))
    slid = controls()
    yield from dial("L", 250, keep=False)
    check("cancel Relax after a point slide restores mesh and pins",
          np.array_equal(coords(obj),shaped) and np.array_equal(controls(),slid))
    send("NUMPAD_PLUS", ctrl=True, at=(35, region.height-50))
    yield
    check("resizing preserves the adjusted crowns", np.array_equal(coords(obj)[:, 2], tighter.ravel()))
    resized = controls()
    yield from dial("L", 250)
    check("Relax accepts an irregular grid and keeps every pin",
          np.array_equal(controls(),resized) and np.max(abs(coords(obj)-shaped))>.001)
    relaxed_panel = coords(obj)
    wires = tool.host.active.s.guide.lines().copy()
    send("BACK_SPACE")
    yield
    check("reset clears the arches and crowns", np.abs(coords(obj)-V).max() < 1e-6)
    yield from history()
    check("undo reset restores relaxed surface and wires", np.array_equal(coords(obj), relaxed_panel)
          and np.array_equal(tool.host.active.s.guide.lines(), wires))
    yield from compare(obj, V)
    yield from history(2)
    check("undo relax and resize restores the slid crossing", np.array_equal(controls(), slid)
          and np.array_equal(coords(obj), shaped))
    yield from history()
    check("undo point slide keeps the sharp double arch", np.allclose(controls(), anchors)
          and np.array_equal(coords(obj), shaped))
    yield from history(4, redo=True)
    check("redo through reset restores the flat panel", np.array_equal(coords(obj), V))
    send("V")
    yield
    check("V opens an eight-corner Cage at rest", len(controls()) == 8 and np.allclose(coords(obj), V))
    send("LEFTMOUSE", at=to_screen(controls()[7]))
    yield
    yield from lift(controls()[7], 48)
    cage_edit = coords(obj)
    check("a Cage edit moves the panel", abs(cage_edit - V).max() > .04)
    send("V")
    yield
    check("V refits the previous Sheet grid to the Cage edit",
          len(controls()) == 12 and np.array_equal(coords(obj), cage_edit))
    send("V")
    yield
    check("returning to Cage keeps its edits", np.array_equal(coords(obj), cage_edit))
    yield from history()
    check("undo V restores Sheet and the Cage edit", len(controls()) == 12 and np.array_equal(coords(obj), cage_edit))
    yield from history(redo=True)
    check("redo V restores Cage", np.array_equal(coords(obj), cage_edit))
    send("NUMPAD_PLUS")
    yield
    send("V")
    yield
    send("A")
    yield
    check("resting Sheet keeps the cage shape through reevaluation", np.array_equal(coords(obj), cage_edit))
    yield from lift(controls()[4], 30)
    layered = coords(obj)
    check("Sheet adds to the Cage edit", np.min(layered[:,2]-cage_edit[:,2]) > .02
          and np.ptp(layered[:,2]-cage_edit[:,2]) < 1e-5)
    send("V")
    yield
    send("A")
    yield
    check("Cage keeps both edits and its extra spans", len(controls()) == 27
          and np.array_equal(coords(obj), layered))
    yield from compare(obj, V)
    send("BACK_SPACE")
    yield
    check("reset reaches the original panel across guides", np.array_equal(coords(obj), V))
    yield from history()
    check("undo restores the combined shape", np.array_equal(coords(obj), layered))
    send("ESC")
    yield
    check("cancel restores panel", np.allclose(coords(obj), V))

    # 10. Two separate surfaces with a 0.12 gap. Move just the upper far
    # corner, attach the lining, then protect a region through both layers.
    nx = 21
    outer = np.array([(x/5, y/5, .32*np.sin(x*np.pi/20)) for y in range(nx) for x in range(nx)])
    N = len(outer)
    V = np.vstack((outer, outer - [0, 0, .12]))
    faces = quads(nx, nx)
    obj = make("shell", V, faces + [[v+N for v in f] for f in faces], np.ones(len(V), bool))
    yield
    base = coords(obj)
    with context():
        check("direct Cage accepts separate pieces",
              bpy.ops.mesh.form_warp_with_cage("INVOKE_DEFAULT") == {"RUNNING_MODAL"})
    yield
    check("direct Cage opens at rest", len(controls()) == 8 and np.array_equal(coords(obj), base))
    send("V")
    yield
    check("a disconnected selection keeps its cage on V", len(controls()) == 8
          and np.array_equal(coords(obj), base) and tool.host.active.s.guide.name == "Cage")
    send("P", at=to_screen(base[10]))
    yield
    rim = np.zeros((2,nx,nx), bool)
    rim[:, [0,-1], :] = True
    rim[:, :, [0,-1]] = True
    check("border pick pairs matching rims only", np.array_equal(tool.host.active.s.guide.protected, rim.ravel()))
    yield from shot("protected_rims")
    yield from covered_rim(base[10])
    send("Q")
    yield
    check("straight sections preserve pins", len(controls()) == 16
          and np.array_equal(tool.host.active.s.guide.protected, rim.ravel()) and np.array_equal(coords(obj), base))
    check("Fitted strip keeps Keys anchored and offers refit and box",
          np.allclose(keys, strip_position("?"))
          and guide_tools() == ["Keys", "Cut", "Dissolve", "Slide", "Refit", "Box"])
    check_protection_keys("Fitted cage")
    check_key_group("Fitted cage", "Select & move", ("Alt+click", "Select line"),
                    ("Drag edge", "Move together"), ("B", "Balance in transform"))
    send("LEFTMOUSE", at=strip_position("GG"))
    yield
    check("fitted slide explains loop selection in the viewport",
          "loop" in tool.host.active.hud()[1] and tool.host.active.mode is None and np.array_equal(coords(obj), base))
    # A selected fitted end can switch rotation models mid-gesture.
    first = controls()[:4]
    edge_ids = max(([0, 1], [0, 2]), key=lambda pair:
                   np.linalg.norm(to_screen(first[pair[0]]) - to_screen(first[pair[1]])))
    send("LEFTMOUSE", at=to_screen(first[edge_ids].mean(0)))
    yield
    check("a cage edge reports the number of selected controls",
          "4 selected" in tool.host.active.hud()[0] and "section" not in tool.host.active.hud()[0].lower())
    pivot = to_screen(first.mean(0))
    turn_start, end = pivot + [80, 0], pivot + [40, 69]
    send("R", at=turn_start)
    send("Y", at=turn_start)
    yield
    send("MOUSEMOVE", at=end)
    yield
    balanced, handles = coords(obj), controls()
    check("balance starts on for an end section", "B Balance On" in " ".join(tool.host.active.hud()))
    send("B", at=end)
    yield
    raw = coords(obj)
    check("balance changes only the interpolated mesh and respects pins",
          "B Balance Off" in " ".join(tool.host.active.hud())
          and np.array_equal(controls(), handles) and np.max(abs(balanced-raw)) > 1e-4
          and np.array_equal(balanced[rim.ravel()], base[rim.ravel()]))
    send("B", at=end)
    yield
    check("restoring balance returns the initial preview exactly", np.array_equal(coords(obj), balanced))
    send("B", at=end)
    yield
    check("turning balance off returns the ordinary rotation exactly", np.array_equal(coords(obj), raw))
    send("B", at=end)
    yield
    check("repeating balance does not accumulate", np.array_equal(coords(obj), balanced))
    send("ESC", at=end)
    yield
    check("cancel balanced turn restores the shell", np.array_equal(coords(obj), base)
          and np.array_equal(controls()[:4], first))
    for key, constraint in (("G", "Z"), ("S", None)):
        initial = controls()
        send(key, at=turn_start)
        if constraint:
            send(constraint, at=turn_start)
        yield
        stop = pivot + [125, 48]
        send("MOUSEMOVE", at=stop)
        yield
        balanced, handles = coords(obj), controls()
        check(key + " balances a complete fitted section by default",
              "B Balance On" in " ".join(tool.host.active.hud())
              and np.max(abs(balanced-base)) > 1e-4
              and np.array_equal(balanced[rim.ravel()], base[rim.ravel()]))
        if constraint:
            check("balanced move follows Z", np.max(abs(balanced[:, :2]-base[:, :2])) < 1e-6)
        send("B", at=stop)
        yield
        check(key + " toggles the falloff without moving handles",
              "B Balance Off" in " ".join(tool.host.active.hud())
              and np.array_equal(controls(), handles) and np.max(abs(coords(obj)-balanced)) > 1e-5)
        send("B", at=stop)
        yield
        check(key + " restores the same balanced result", np.array_equal(coords(obj), balanced))
        send("ESC", at=stop)
        yield
        check(key + " cancel restores the exact starting pose",
              np.array_equal(coords(obj), base) and np.array_equal(controls(), initial))
    send("A", alt=True)
    yield
    # The two-click cage cut has its own cancellation boundary. The
    # first click locks a direction without writing any geometry.
    original = controls()
    edge = to_screen(original[[0, 4]].mean(0))
    send("R", ctrl=True, at=edge)
    yield
    check("Ctrl+R offers a cage loop", "Loop cut" in " ".join(tool.host.active.hud()))
    send("WHEELUPMOUSE", at=edge)
    yield
    check("wheel chooses two loops", "2 cuts" in " ".join(tool.host.active.hud()))
    send("LEFTMOUSE", at=edge)
    yield
    send("MOUSEMOVE", at=edge + (47, 15))
    yield
    check("slide preview preserves pins and geometry", "Slide" in " ".join(tool.host.active.hud())
          and np.array_equal(coords(obj), base) and np.array_equal(tool.host.active.s.guide.protected, rim.ravel()))
    send("ESC")
    yield
    check("Esc discards only the cut", np.array_equal(controls(), original)
          and np.array_equal(coords(obj), base) and "GG Slide loop" in " ".join(tool.host.active.hud()))
    send("R", ctrl=True, at=edge)
    yield
    send("LEFTMOUSE", at=edge)
    yield
    send("RIGHTMOUSE", at=edge + (47, 15))
    yield
    check("right click centers a loop and selects it", len(controls()) == 20
          and np.array_equal(np.flatnonzero(tool.host.active.selected), np.arange(4, 8))
          and np.array_equal(coords(obj), base))
    inserted = controls()
    pivot = to_screen(inserted[4:8].mean(0))
    turn_start, end = pivot + [80, 0], pivot + [68, 42]
    send("R", at=turn_start)
    send("Y", at=turn_start)
    yield
    send("MOUSEMOVE", at=end)
    yield
    balanced, handles = coords(obj), controls()
    check("balance starts on for a new internal cut", "B Balance On" in " ".join(tool.host.active.hud()))
    send("B", at=end)
    yield
    raw = coords(obj)
    check("balance works on the selected interior cut and preserves pins",
          "B Balance Off" in " ".join(tool.host.active.hud())
          and np.array_equal(controls(), handles) and np.max(abs(balanced-raw)) > 1e-4
          and np.array_equal(balanced[rim.ravel()], base[rim.ravel()]))
    send("ESC", at=end)
    yield
    send("R", at=turn_start)
    yield
    check("turning balance off lasts for just one rotation", "B Balance On" in " ".join(tool.host.active.hud()))
    send("ESC", at=turn_start)
    yield
    check("cancel restores the cut and keeps it selected for sliding",
          np.array_equal(coords(obj), base) and np.array_equal(controls(), inserted)
          and np.array_equal(np.flatnonzero(tool.host.active.selected), np.arange(4, 8)))
    point = to_screen(inserted[[8, 9]].mean(0))  # Hover an unselected loop.
    rail = to_screen(inserted[8])-to_screen(inserted[0])
    move = np.round(rail/max(np.linalg.norm(rail),1.)*38)
    send("G", at=point)
    yield
    send("MOUSEMOVE", at=point+(6, 3))
    yield
    check("single G still deforms", np.max(abs(coords(obj)-base)) > 1e-5)
    send("G",at=point+(6, 3))
    yield
    check("GG removes preliminary G motion", "Slide loop" in " ".join(tool.host.active.hud())
          and np.array_equal(coords(obj),base))
    send("MOUSEMOVE",at=point+move)
    yield
    check("moving the loop leaves mesh coordinates exact", np.array_equal(coords(obj),base))
    send("RIGHTMOUSE",at=point+move)
    yield
    check("right click cancels only GG",np.array_equal(controls(),inserted)
          and np.array_equal(np.flatnonzero(tool.host.active.selected), np.arange(4,8)))
    for fine in (True, False):
        send("G",at=point)
        yield
        send("G",at=point)
        yield
        send("MOUSEMOVE",at=point+move,shift=fine)
        yield
        send("LEFTMOUSE",at=point+move)
        yield
        distance = np.linalg.norm(controls()[4:8]-inserted[4:8])
        if fine:
            precision = distance
            check("Shift slides the selected loop a small distance",distance>1e-6,distance)
        else:
            check("GG moves farther without Shift",distance>5*precision,(distance,precision))
        check("loop slide preserves pins, other handles and vertices",
              np.array_equal(tool.host.active.s.guide.protected,rim.ravel())
              and np.array_equal(controls()[np.r_[0:4,8:20]],inserted[np.r_[0:4,8:20]])
              and np.array_equal(coords(obj),base))
    point = to_screen(controls()[[4, 5]].mean(0))
    send("R", ctrl=True, at=point)
    yield
    send("X", at=point)
    yield
    send("LEFTMOUSE", at=point)
    yield
    check("dissolve restores the controls with the mesh intact", np.array_equal(controls(), original)
          and np.array_equal(coords(obj), base))
    send("P", alt=True)
    yield
    send("Q")
    yield
    check("return to box shares cleared protection", len(controls()) == 8 and not tool.host.active.s.guide.protected.any())
    yield from history(2)
    check("undo switch and unprotect restores both fitted rims",
          np.array_equal(controls(), original) and np.array_equal(tool.host.active.s.guide.protected, rim.ravel()))
    yield from history()
    check("undo fitted dissolve restores the slid cut", len(controls()) == 20
          and np.array_equal(np.flatnonzero(tool.host.active.selected), np.arange(4, 8)))
    yield from history(2)
    check("each GG takes one step, excluding cancelled gestures", np.array_equal(controls(), inserted))
    yield from history()
    check("insert and center take a single step", np.array_equal(controls(), original))
    yield from history(6, redo=True)
    check("redo to box restores cleared protection", len(controls()) == 8
          and not tool.host.active.s.guide.protected.any() and np.array_equal(coords(obj), base))
    check("Cage HUD offers protection and lining", "Ctrl+drag" in " ".join(tool.host.active.hud())
          and "T Over shell" in " ".join(tool.host.active.hud()))
    send("H")
    yield
    check_protection_keys("Box cage")
    check("Keys shows protection fade as a value", tool.host.active.help_open
          and "E Protection fade 18%" in tool.host.active.hud())
    row = next(r for r in tool.host.active.help_rows if r.key == "E")
    send("MOUSEMOVE", at=(row.x + row.w/2, row.y + row.h/2))
    yield
    deadline = time.monotonic() + 3
    while tool.host.active.hover_timer is not None and time.monotonic() < deadline:
        yield
    check("resting on Fade explains the preview without editing or leaving a timer",
          "pinned vertices" in tool.host.active.hud()[0] and tool.host.active.hover_timer is None and np.array_equal(coords(obj), base))
    send("MOUSEMOVE", at=middle)
    yield
    check("leaving Keys returns to the selection readout", "Box cage" in tool.host.active.hud()[0])
    send("E", at=middle)
    yield
    send("MOUSEMOVE", at=np.asarray(middle) + (88, 0))
    yield
    check("Fade explains why there is no protection to preview",
          "No protected vertices" in tool.host.active.hud() and tool.host.active.adjustment_field is None)
    check("active strip and Keys agree on the live protection fade",
          tool.host.active.hud().count("E Protection fade 40%") == 2
          and abs(tool.host.active.s.guide.fade - .4) < 1e-6)
    send("ESC")
    yield
    check("reverting the adjustment restores the readout and keeps Keys open",
          tool.host.active.help_open and "E Protection fade 18%" in tool.host.active.hud()
          and np.array_equal(coords(obj), base))
    send("H")
    yield
    send("LEFTMOUSE", at=to_screen(controls()[7]))
    yield
    check("select one Cage corner", np.flatnonzero(tool.host.active.selected).tolist() == [7])
    yield from lift(controls()[7], 55)
    raw = coords(obj)
    check("lifting a corner leaves the opposite side planted", (raw-base)[:, 2].max() > .12
          and abs((raw-base)[base[:, 0] == 0]).max() < 1e-6)
    mid = N//2
    send("T", at=to_screen(raw[mid]))
    yield
    bound = coords(obj)
    def gap_error(x):
        return np.abs(norm_rows(x[:N] - x[N:]) - .12)
    check("T picks the visible shell and follows it with the other layer", np.array_equal(bound[:N], raw[:N])
          and np.max(abs(bound[N:]-raw[N:])) > .02, np.max(abs(bound[N:]-raw[N:])))
    check("T reduces lining gap drift at the lifted end", np.percentile(gap_error(bound), 95)
          < .4 * np.percentile(gap_error(raw), 95), (np.percentile(gap_error(bound), 95), np.percentile(gap_error(raw), 95)))
    send("T")
    yield
    check("T again restores free deformation", np.array_equal(coords(obj), raw))
    send("T", at=to_screen(raw[mid]))
    yield
    yield from shot("cage")
    def protect(point, erase=False):
        send("LEFTMOUSE", "PRESS", point - 45, ctrl=True, shift=erase)
        yield
        send("MOUSEMOVE", at=point + 45, ctrl=True, shift=erase)
        yield
        send("LEFTMOUSE", "RELEASE", point + 45, ctrl=True, shift=erase)
        yield

    yield from protect(to_screen(bound[mid]))
    frozen = coords(obj)
    check("protection holds both layers at baseline",
          np.array_equal(frozen[[mid, N+mid]], base[[mid, N+mid]]) and abs(frozen-base).max() > .08)
    send("T")
    yield
    free = coords(obj)
    check("following the protected shell reduces gap drift",
          np.percentile(gap_error(frozen), 95) < np.percentile(gap_error(free), 95),
          (np.percentile(gap_error(frozen), 95), np.percentile(gap_error(free), 95)))
    send("T", at=to_screen(free[mid]))
    yield
    check("rebinding preserves protection", np.array_equal(coords(obj), frozen))
    yield from shot("protected")
    fade = yield from dial("E", 45)
    check("Fade shows protected vertices, the soft boundary and the unaffected mesh",
          fade[mid] == 1 and np.any((fade > 0) & (fade < 1)) and fade.min() == 0
          and tool.host.active.adjustment_field is None)
    check("E widens protection without moving the pins", np.array_equal(coords(obj)[mid], base[mid])
          and np.max(abs(coords(obj) - frozen)) > .002)
    yield from protect(to_screen(base[mid]), True)
    check("Shift erases protection under the cursor", not tool.host.active.s.guide.protected[mid])
    send("P", alt=True)
    yield
    check("clearing protection recovers edits", np.array_equal(coords(obj), bound))
    send("NUMPAD_PLUS")
    yield
    check("adding Cage controls preserves the edited lining", len(controls()) == 27
          and np.max(abs(coords(obj)-bound)) < 1e-6)
    send("LEFTMOUSE", at=to_screen(controls()[13]))
    yield
    yield from lift(controls()[13], 32)
    local = coords(obj)
    check("center control can shape the volume", np.max(abs(local-bound)) > .01)
    yield from shot("cage_grid")
    send("NUMPAD_MINUS")
    yield
    check("returning to eight corners keeps the local deformation", len(controls()) == 8
          and np.max(abs(coords(obj)-local)) < 1e-6)
    box, reduced = controls(), coords(obj)
    for _ in range(2):
        send("Q")
        yield
        check("fitted view retains reduced box edits and lining", len(controls()) == 16
              and np.array_equal(coords(obj), reduced))
        send("Q")
        yield
        check("Q returns to the same box without doubling edits", np.array_equal(controls(), box)
              and np.array_equal(coords(obj), reduced))
    send("RET")
    yield
    check("applying Cage keeps both surfaces", np.max(abs(coords(obj)-local)) < 1e-6)
    with context():
        bpy.ops.ed.undo()
    yield
    check("one native Undo restores both surfaces", np.array_equal(coords(bpy.data.objects["shell"]), base))
    yield from cage_relax(bpy.data.objects["shell"], base, rim)
    yield from rotated_cage()
    yield from adaptive_cage()
    yield from swept_cage()
    yield from forked_cage()
    yield from forked_cage(triangles=True)
    yield from forked_cage(rounded=True)
    yield from forked_cage(double=True)
    yield from hand_cage()
    yield from split_rail_cage()
    yield from toe_example()


def cage_relax(obj, base, rim):
    """Dissolve a moved loop. Compare the two layouts of the same warp."""
    with context():
        check("launch Cage for Relax", bpy.ops.mesh.form_warp_with_cage("INVOKE_DEFAULT") == {"RUNNING_MODAL"})
    yield
    send("L", alt=True)
    yield
    check("Relax at rest is a no-op", "No local bends" in " ".join(tool.host.active.hud())
          and np.array_equal(coords(obj), base))
    send("ESC")
    yield
    send("P", at=to_screen(base[10]))
    yield
    send("Q")
    yield
    saved = controls()
    send("EQUAL", at=to_screen(saved[[0, 4]].mean(0)))
    yield
    check("temporary loop for Relax", len(controls()) == 20)
    yield from lift(controls()[4], 76)
    crease = coords(obj)
    send("NUMPAD_MINUS", at=to_screen(controls()[[4, 5]].mean(0)))
    yield
    check("temporary loop leaves a bend", np.array_equal(controls(), saved)
          and np.array_equal(coords(obj), crease) and np.max(abs(crease-base)) > .01)
    start_at = middle() - [250, 0]
    send("L", alt=True, at=start_at)
    yield
    send("MOUSEMOVE", at=start_at + [125, 0])
    yield
    half = coords(obj)
    send("MOUSEMOVE", at=start_at + [250, 0])
    yield
    full = coords(obj)
    check("Relax previews continuously without losing handles or pins",
          "Relax 100%" in " ".join(tool.host.active.hud()) and np.max(abs(full-crease)) > 1e-4
          and np.allclose(half, (full+crease)/2, atol=5e-7) and np.array_equal(controls(), saved)
          and np.array_equal(full[rim.ravel()], base[rim.ravel()]))
    send("MOUSEMOVE", at=start_at + [375, 0])
    yield
    between = coords(obj)
    send("MOUSEMOVE", at=start_at + [500, 0])
    yield
    strong = coords(obj)
    check("Relax continues to 200% with the same pins and handles",
          "Relax 200%" in " ".join(tool.host.active.hud()) and np.max(abs(strong-full)) > 1e-4
          and np.allclose(between, (full+strong)/2, atol=5e-7) and np.array_equal(controls(), saved)
          and np.array_equal(strong[rim.ravel()], base[rim.ravel()]))
    send("MOUSEMOVE", at=start_at + [250, 0])
    yield
    check("back to the original 100% exactly", np.array_equal(coords(obj), full))
    send("MOUSEMOVE", at=start_at)
    yield
    check("Relax back to zero is exact", np.array_equal(coords(obj), crease))
    send("MOUSEMOVE", at=start_at + [250, 0])
    yield
    check("scrubbing Relax does not accumulate", np.array_equal(coords(obj), full))
    send("MOUSEMOVE", at=start_at + [500, 0])
    yield
    check("repeat maximum is exact", np.array_equal(coords(obj), strong))
    send("ESC")
    yield
    check("cancel Relax restores retained crease", np.array_equal(coords(obj), crease))
    send("Q")
    yield
    box = controls()
    send("L", alt=True, at=start_at)
    yield
    send("MOUSEMOVE", at=start_at + [500, 0])
    yield
    send("LEFTMOUSE", "PRESS", at=start_at + [500, 0])
    yield
    check("box Relax matches fitted Relax", np.array_equal(controls(), box)
          and np.array_equal(coords(obj), strong))
    send("Q")
    yield
    check("return to fitted keeps Relax", np.array_equal(controls(), saved)
          and np.array_equal(coords(obj), strong))
    yield from compare(obj, base)
    yield from history(2)
    check("undo fitted switch and Relax recovers retained crease",
          np.array_equal(controls(), box) and np.array_equal(coords(obj), crease))
    yield from history(2, redo=True)
    check("redo 200% Relax restores protected fitted warp",
          np.array_equal(controls(), saved) and np.array_equal(coords(obj), strong))
    send("RET")
    yield
    check("apply keeps relaxed mesh", np.array_equal(coords(obj), strong))
    with context():
        bpy.ops.ed.undo()
    yield
    check("one undo restores pre-Relax mesh", np.array_equal(coords(bpy.data.objects["shell"]), base))


def rotated_cage():
    """Rotate vertices in Edit Mode, with the object transform unchanged."""
    from mathutils import Euler

    outline = [(0,0),(4,0),(4,1),(1.25,1),(1.25,3),(0,3)]
    vertices = np.array([(x,y,z) for y in (-.6,.6) for x,z in outline])
    faces = [list(range(6)), list(reversed(range(6,12)))]
    for i in range(6):
        j = (i+1)%6
        faces.append([i,i+6,j+6,j])
    rotation = np.array(Euler((.37,-.48,.26)).to_matrix())
    points = (vertices- [2,0,1.5]) @ rotation.T
    obj = make("rotated bend", points, faces, np.ones(len(points),bool))
    yield
    base = coords(obj)
    with context():
        check("launch rotated cage", bpy.ops.mesh.form_warp_with_cage("INVOKE_DEFAULT") == {"RUNNING_MODAL"})
    yield
    check("rotated L opens fitted with no mesh change", len(controls())==20
          and np.array_equal(coords(obj),base))
    local = controls() @ rotation + [2,0,1.5]
    check("first and last handles follow the rotated tips",
          np.max(abs(local[:4,2]-3)) < .002 and np.max(abs(local[-4:,0]-4)) < .002)
    send("LEFTMOUSE", at=to_screen(controls()[[0,2]].mean(0)))
    yield
    yield from lift(controls()[0],32)
    moved = coords(obj)
    check("moving the upright of a rotated L keeps its foot fixed",
          np.min(norm_rows((moved-base)[vertices[:,2]==3])) > .02
          and np.array_equal(moved[vertices[:,0]==4],base[vertices[:,0]==4]))
    send("ESC")
    yield
    check("cancel restores the rotated L", np.array_equal(coords(obj),base))


def split_rail_cage():
    """A short spur and a long branch need separate rings on the same rail."""
    from tests.warp.cage_candidate_probe import rail_shape
    from tests.warp.cage_probe import branch_mesh

    points, faces, tips = branch_mesh(*rail_shape(), 0.105)
    obj = make("split rail", points, faces, np.ones(len(points), bool))
    yield
    view = area.spaces.active.region_3d
    view.view_rotation = Vector((-.22, 1, -.28)).to_track_quat("-Z", "Y")
    view.view_location = Vector((0, 0, -.8))
    view.view_distance = 13.4
    yield
    base = coords(obj)
    with context():
        check("launch on split rail", bpy.ops.mesh.form_warp_with_cage("INVOKE_DEFAULT") == {"RUNNING_MODAL"})
    yield
    check("neutral rail", np.array_equal(coords(obj), base))
    rings = tool.host.active.s.guide.end_grids()
    before = controls()
    centers = np.array([before[ring.ravel()].mean(0) for ring in rings])
    gaps = np.linalg.norm(tips[:, None] - centers, axis=2)
    nearest = gaps.argmin(1)
    check("separate rings on both branches and both ends",
          len(rings) == len(set(nearest)) == 4 and gaps.min(1).max() < .12)
    short = tips[:, 2].argmax()
    ring = rings[nearest[short]]
    xy = np.array([to_screen(pt) for pt in before])
    edges = [ring[0], ring[1], ring[:, 0], ring[:, 1]]
    clicks = [xy[a] + t * (xy[b] - xy[a]) for a, b in edges for t in np.linspace(.18, .82, 17)]
    send("LEFTMOUSE", at=max(clicks, key=lambda q: np.linalg.norm(xy - q, axis=1).min()))
    yield
    check("pick just the short spur", np.array_equal(np.flatnonzero(tool.host.active.selected), np.sort(ring.ravel())))
    yield from lift(before[ring[0, 0]], 53)
    changed = coords(obj)
    near = np.linalg.norm(tips[:, None] - base, axis=2) < .12
    fixed = np.delete(near, short, axis=0).any(0)
    check("lifting the spur holds the other three ends",
          np.array_equal(changed[fixed], base[fixed]) and (changed-base)[near[short], 2].min() > .1)
    for _ in range(2):
        send("Q")
        yield
        check("rail keeps the edit across layouts", np.array_equal(coords(obj), changed))
    send("RET")
    yield
    check("apply short spur", np.array_equal(coords(obj), changed))
    with context():
        bpy.ops.ed.undo()
    yield
    check("undo short spur", np.array_equal(coords(window.view_layer.objects.active), base))

    # One rim can bound either a whole capped limb or a patch on its side.
    for side in (False, True):
        mask = points[:, 2] < (-.75 if side else -.71)
        if side:
            mask &= points[:, 1] < .12
        obj = make("rail selection", points, faces, mask)
        yield
        base = coords(obj)
        start("rail side patch" if side else "one capped rail branch")
        yield
        guide = tool.host.active.s.guide
        if side:
            check("the side patch keeps a compact Sheet", guide.name == "Sheet"
                  and np.ptp(controls(), axis=0).max() < 2.5)
        else:
            c = controls()
            check("a capped branch gets a short centered Curve", guide.name == "Curve"
                  and 3 <= len(c) <= 5 and 1.7 < np.ptp(c[:, 2]) < 2.3
                  and np.max(abs(c[:, 0]+1.2)) < .35 and np.max(abs(c[:, 1])) < .25)
            send("W")
            yield
            check("an unsuitable Sheet override retains the Curve and mesh",
                  tool.host.active.s.guide.name == "Curve" and np.array_equal(c, controls())
                  and np.array_equal(base, coords(obj)))
        send("ESC")
        yield
        check("cancel rail selection", np.array_equal(base, coords(obj)))


def palm_edit(obj, base, point):
    with context():
        bpy.ops.ed.undo_push(message="palm ready")
        check("open fitted palm", bpy.ops.mesh.form_warp_with_cage("INVOKE_DEFAULT") == {"RUNNING_MODAL"})
    yield
    before = controls()
    at = to_screen(point)
    send("LEFTMOUSE", at=at, ctrl=True)
    yield
    initial = controls()
    check("one selected handle on the palm", len(initial) == len(before) + 1
          and np.array_equal(initial[:-1], before) and np.array_equal(coords(obj), base)
          and np.array_equal(np.flatnonzero(tool.host.active.selected), [len(before)]))
    anchor = np.linalg.norm(base - initial[-1], axis=1).argmin()
    check("dot follows the visible face", np.linalg.norm(base[anchor] - initial[-1]) < 1e-5
          and np.linalg.norm(to_screen(initial[-1]) - at) < 18)
    mouse = to_screen(initial[-1])
    send("LEFTMOUSE", at=to_screen(point + np.array([.55, 0., 0.])), ctrl=True)
    yield
    pair = controls()
    check("add a second point without changing the palm", len(pair) == len(initial) + 1
          and np.array_equal(pair[:-1], initial) and np.array_equal(coords(obj), base))
    other = np.linalg.norm(base - pair[-1], axis=1).argmin()
    send("G", at=to_screen(pair[-1]))
    yield
    send("MOUSEMOVE", at=to_screen(pair[-1]) + (0, 35))
    yield
    check("one point moves and the neighboring palm point stays put",
          np.linalg.norm(controls()[-1] - pair[-1]) > .04
          and np.allclose(coords(obj)[[anchor, other]], controls()[-2:], atol=1e-6)
          and np.array_equal(coords(obj)[anchor], base[anchor]))
    send("ESC")
    yield
    send("LEFTMOUSE", at=mouse, shift=True)
    yield
    check("select both palm controls", np.array_equal(np.flatnonzero(tool.host.active.selected),
                                                      [len(before), len(before) + 1]))
    send("G", at=mouse)
    yield
    send("MOUSEMOVE", at=mouse + (45, 0))
    yield
    delta = controls() - pair
    check("grab both points with the original cage fixed", np.linalg.norm(delta[-1]) > .05
          and np.allclose(delta[-2], delta[-1]) and not delta[:-2].any()
          and not np.array_equal(coords(obj), base)
          and np.allclose(coords(obj)[[anchor, other]], controls()[-2:], atol=1e-6))
    send("ESC")
    yield
    yield from history()
    check("undo second insertion restores first point", np.array_equal(controls(), initial)
          and np.array_equal(coords(obj), base) and np.array_equal(np.flatnonzero(tool.host.active.selected), [len(before)]))
    send("G", at=mouse)
    yield
    dest = mouse + (39, 0)
    send("MOUSEMOVE", at=dest)
    yield
    narrow = coords(obj)
    travel = np.linalg.norm(controls()[-1] - initial[-1])
    check("the palm stays on the moving handle", travel > .04
          and np.allclose(narrow[anchor], controls()[-1], atol=1e-6))
    send("WHEELUPMOUSE", at=dest)
    send("WHEELUPMOUSE", at=dest)
    yield
    wide = coords(obj)
    check("wheel broadens the same move", np.linalg.norm(wide - base) > 1.1 * np.linalg.norm(narrow - base)
          and np.array_equal(wide[anchor], narrow[anchor]))
    yield from shot("palm-influence")
    send("ESC")
    yield
    check("cancel restores dot and mesh", np.array_equal(controls(), initial) and np.array_equal(coords(obj), base))
    send("G", at=mouse)
    yield
    send("MOUSEMOVE", at=dest)
    yield
    check("cancel restores the previous influence", np.array_equal(coords(obj), narrow))
    send("LEFTMOUSE", at=dest)
    yield
    changed = coords(obj)
    check("lifting the palm holds the ends", np.linalg.norm(changed[anchor] - base[anchor]) > .04
          and np.array_equal(changed[abs(base[:, 2]) > 2.2], base[abs(base[:, 2]) > 2.2]))
    moved = controls()
    for key in ("Q", "Q", "F", "F"):
        send(key, shift=key == "F")
        yield
        check("palm edit survives " + key, np.array_equal(coords(obj), changed))
    check("dot follows refit and box round trips", np.allclose(controls(), moved, atol=1e-6))
    send("LEFTMOUSE", at=to_screen(moved[-1]))
    yield
    send("X")
    yield
    check("dissolve dot keeps palm", len(controls()) == len(before) and np.array_equal(coords(obj), changed))
    yield from history()
    check("undo restores the dot", np.allclose(controls(), moved, atol=1e-6))
    yield from history(redo=True)
    check("redo keeps the shape", len(controls()) == len(before) and np.array_equal(coords(obj), changed))
    send("RET")
    yield
    check("apply palm edit", np.array_equal(coords(obj), changed))
    with context():
        bpy.ops.ed.undo()
    yield
    check("undo palm edit", np.array_equal(coords(window.view_layer.objects.active), base))


def hand_cage():
    """Pick the tallest finger by an edge and lift it away from its neighbors."""
    from tests.warp.cage_probe import hand_mesh

    points, faces, tips = hand_mesh()
    obj = make("glove", points, faces, np.ones(len(points), bool))
    yield
    # Frame the fingertips so the short edge is clear of the handle discs.
    view = area.spaces.active.region_3d
    view.view_rotation = Vector((-.27, 1, -.19)).to_track_quat("-Z", "Y")
    view.view_location = Vector((0, 0, 2.65))
    view.view_distance = 7
    yield
    base = coords(obj)
    with context():
        check("open on close fingers", bpy.ops.mesh.form_warp_with_cage("INVOKE_DEFAULT") == {"RUNNING_MODAL"})
    yield
    before = controls()
    check("hand starts neutral", np.array_equal(coords(obj), base))
    high = tips[:, 2].argmax()
    tip = np.argsort(np.linalg.norm(before - tips[high], axis=1))[:4]
    check("middle fingertip ring", np.max(np.linalg.norm(before[tip] - tips[high], axis=1)) < .45)
    xy = np.array([to_screen(point) for point in before])
    # The perimeter is shorter than either diagonal. Click the edge
    # whose midpoint has the most space around it in this projection.
    pairs = [(a,b) for a in tip for b in tip if a < b]
    pairs.sort(key=lambda pair: np.linalg.norm(before[pair[0]] - before[pair[1]]))
    midpoints = [.5*(xy[a]+xy[b]) for a,b in pairs[:4]]
    click = max(midpoints, key=lambda pt: np.linalg.norm(xy-pt, axis=1).min())
    send("LEFTMOUSE", at=click)
    yield
    check("select just the middle finger", np.array_equal(np.flatnonzero(tool.host.active.selected), np.sort(tip)),
          (xy[tip], click, np.flatnonzero(tool.host.active.selected), tip))
    yield from inspect_influence(obj, "Fitted cage", tip[0])
    influence = tool.host.active.hover.field(time.monotonic())
    send("MOUSEMOVE", at=xy[tip[1]])
    yield
    check("same fingertip stays lit", np.array_equal(influence, tool.host.active.hover.field(time.monotonic())))
    yield from lift(before[tip[0]], 42)
    changed = coords(obj)
    cap = np.linalg.norm(base[:,None]-tips, axis=2) < .12
    other = np.delete(cap, high, axis=1).any(1)
    check("lift leaves neighboring fingers and wrist fixed",
          np.min(changed[cap[:,high],2]-base[cap[:,high],2]) > .05
          and np.array_equal(changed[other],base[other]))
    send("ESC")
    yield
    check("cancel hand edit", np.array_equal(coords(obj),base))
    view.view_location = Vector((0, 0, -.55))
    view.view_distance = 10
    yield
    yield from palm_edit(obj, base, (0, -.7, -.6))


def forked_cage(triangles=False, rounded=False, double=False):
    """Select just one arm of a three-ended tube, commit and undo."""
    from tests.warp.cage_probe import double_fork, split_pipe
    points, faces = double_fork() if double else split_pipe(rounded=rounded)
    if triangles:
        faces = np.vstack((faces[:,[0,1,2]],faces[:,[0,2,3]]))
    obj = make("branch joint", points, faces, np.ones(len(points), bool))
    yield
    base = coords(obj)
    with context():
        check("open on a Y joint", bpy.ops.mesh.form_warp_with_cage("INVOKE_DEFAULT") == {"RUNNING_MODAL"})
    yield
    before = controls()
    check("fork starts fitted without moving vertices",
          "Fitted" in " ".join(tool.host.active.hud()) and np.array_equal(coords(obj),base))
    if double:
        check("one shared waist across two junctions", np.count_nonzero(abs(before[:,2])<.1)==4)
    tip = np.flatnonzero((before[:,0]>1.35) & (before[:,2]>1.9))
    check("four controls at the right tip", len(tip)==4, before)
    # Click the wire just outside a disc, inside its old 24px hit radius.
    # Pick a visible edge of the rectangular section, not a diagonal.
    xy = np.array([to_screen(point) for point in before])
    candidates = []
    for a,b in ((0,1),(1,3),(3,2),(2,0)):
        x,y = xy[tip[[a,b]]]
        v = y-x
        if np.linalg.norm(v)>38:
            candidates.append(x+18*v/np.linalg.norm(v))
    click = max(candidates,key=lambda pt:np.linalg.norm(xy-pt,axis=1).min())
    send("LEFTMOUSE",at=click)
    yield
    check("pick right tip alone by a short wire", np.array_equal(np.flatnonzero(tool.host.active.selected),tip))
    yield from lift(before[tip[0]], 38)
    changed = coords(obj)
    other = (base[:,0]<0) | (base[:,2]<0)
    active = base[:,0]>1.55
    if double:
        active &= base[:,2]>0
    check("fork lift leaves the other limbs fixed",
          active.any() and np.min(changed[active,2]-base[active,2])>.01
          and np.array_equal(changed[other],base[other]))
    after = controls()
    for _ in range(2):
        send("Q")
        yield
        check("fork keeps the edit across Q", np.array_equal(coords(obj),changed))
    check("same fork after Q",np.array_equal(controls(),after))
    yield from history(3)
    check("undo through fork layouts",np.array_equal(coords(obj),base) and np.array_equal(controls(),before))
    yield from history(3,redo=True)
    check("redo individual branch edit",np.array_equal(coords(obj),changed) and np.array_equal(controls(),after))
    send("RET")
    yield
    check("apply fork",np.array_equal(coords(obj),changed))
    with context():
        bpy.ops.ed.undo()
    yield
    check("one Blender Undo restores fork", np.array_equal(coords(bpy.data.objects["branch joint"]),base))


def swept_cage():
    """Pick the top end of a return bend while both ends share the same X."""
    from tests.warp.cage_probe import return_bend
    points, _ = return_bend()
    faces = [[24*i+j,24*i+(j+1)%24,24*(i+1)+(j+1)%24,24*(i+1)+j]
             for i in range(len(points)//24-1) for j in range(24)]
    obj = make("return rail", points, faces, np.ones(len(points), bool))
    yield
    base = coords(obj)
    with context():
        check("launch on a return bend", bpy.ops.mesh.form_warp_with_cage("INVOKE_DEFAULT") == {"RUNNING_MODAL"})
    yield
    before = controls()
    check("bend starts fitted without edits", "Fitted" in " ".join(tool.host.active.hud())
          and np.array_equal(coords(obj),base))
    top = np.flatnonzero((abs(before[:,0]+3)<.01) & (before[:,2]>0))
    check("top end has a separate ring", len(top)==4, before)
    for i,k in enumerate(top):
        send("LEFTMOUSE", at=to_screen(before[k]), shift=i>0)
        yield
    check("pick top end alone", np.array_equal(np.flatnonzero(tool.host.active.selected),top))
    yield from lift(before[top[0]], 32)
    changed = coords(obj)
    check("lift only the upper arm", np.min(changed[:24,2]-base[:24,2])>.02
          and np.array_equal(changed[base[:,2]<0],base[base[:,2]<0]))
    send("Q")
    yield
    send("Q")
    yield
    check("return bend survives a box switch", np.array_equal(coords(obj),changed))
    send("ESC")
    yield
    check("cancel restores the whole rail", np.array_equal(coords(obj),base))


def adaptive_cage():
    """A flared neck should be editable without manual section placement."""
    from tests.warp.cage_probe import vessel
    points, _ = vessel()
    faces = [[32*i+j,32*i+(j+1)%32,32*(i+1)+(j+1)%32,32*(i+1)+j]
             for i in range(80) for j in range(32)]
    obj = make("flared vessel", points, faces, np.ones(len(points), bool))
    yield
    base = coords(obj)
    with context():
        check("launch variable-width cage", bpy.ops.mesh.form_warp_with_cage("INVOKE_DEFAULT") == {"RUNNING_MODAL"})
    yield
    before = controls()
    check("vessel opens fitted on the original mesh", "Fitted" in " ".join(tool.host.active.hud())
          and np.array_equal(coords(obj), base))
    neck = np.flatnonzero(abs(before[:, 2]-3.2) < .32)
    check("there is a handle ring around the neck", len(neck) == 4, before)
    for i,k in enumerate(neck):
        send("LEFTMOUSE", at=to_screen(before[k]), shift=i>0)
        yield
    check("pick just the neck", np.array_equal(np.flatnonzero(tool.host.active.selected), neck))
    yield from lift(before[neck[0]], 35)
    changed = coords(obj)
    check("stretching neck leaves base alone",np.max(changed[:,2]-base[:,2])>.02
          and np.array_equal(changed[:32],base[:32]))
    edited = controls()
    send("Q")
    yield
    check("box retains vessel edit",len(controls())==8 and np.array_equal(coords(obj),changed))
    send("Q")
    yield
    check("fitted vessel returns intact",np.array_equal(controls(),edited) and np.array_equal(coords(obj),changed))
    yield from history(3)
    check("undo vessel changes",np.array_equal(controls(),before) and np.array_equal(coords(obj),base))
    yield from history(3,redo=True)
    check("redo vessel changes",np.array_equal(controls(),edited) and np.array_equal(coords(obj),changed))
    send("RET")
    yield
    check("apply vessel edit", np.array_equal(coords(obj), changed))
    with context():
        bpy.ops.ed.undo()
    yield
    check("one Undo restores vessel", np.array_equal(coords(bpy.data.objects["flared vessel"]),base))


def toe_example():
    """A ready-to-edit two-layer toe with different tessellations."""
    from tests.warp.cage_probe import shell

    def layer(nx, ny, extent, stop, inset):
        x, a = np.meshgrid(np.linspace(0, stop, nx), np.linspace(-extent, extent, ny))
        p = shell(x, a)
        normal = np.cross(shell(x+.01, a) - p, shell(x, a+.01) - p)
        p -= inset * normal / np.linalg.norm(normal, axis=2, keepdims=True)
        return (p.reshape(-1, 3) - [60, 5, 20]) * .04, quads(nx, ny)

    outer, faces = layer(37, 35, np.pi/2, 123.5, 0.)
    lining, lining_faces = layer(31, 29, 1.43, 121.5, 2.5)
    points = np.vstack((outer, lining))
    obj = make("Toe • shell and lining", points,
               faces + [[v+len(outer) for v in reversed(f)] for f in lining_faces],
               np.ones(len(points), bool))
    for name, color in [("Shell", (.16,.4,.54,1)), ("Lining", (.9,.42,.1,1))]:
        mat = bpy.data.materials.new(name)
        mat.diffuse_color = color
        obj.data.materials.append(mat)
    bm = bmesh.from_edit_mesh(obj.data)
    for face in bm.faces:
        face.material_index = int(face.verts[0].index >= len(outer))
        face.smooth = True
    bmesh.update_edit_mesh(obj.data)
    view = area.spaces.active
    view.shading.color_type = "MATERIAL"
    view.region_3d.view_rotation = Vector((.66, 1., -.48)).to_track_quat("-Z", "Y")
    view.region_3d.view_location = Vector((0,0,0))
    view.region_3d.view_distance = 10
    yield
    if path := os.environ.get("FORM_WARP_EXAMPLE"):
        with context():
            check("save ready-to-edit toe", bpy.ops.wm.save_as_mainfile(filepath=path, copy=True) == {"FINISHED"})
        yield
    base = coords(obj)
    with context():
        check("invoke on toe", bpy.ops.mesh.form_warp_with_cage("INVOKE_DEFAULT") == {"RUNNING_MODAL"})
    yield
    send("T", at=to_screen(base[len(outer)//2]))
    yield
    g = tool.host.active.s.guide
    check("picking the toe attaches the complete inner layer",
          g.lining is not None and np.array_equal(g.lining.indices, np.arange(len(outer), len(points))))
    send("LEFTMOUSE", at=to_screen(controls()[5]))
    yield
    yield from lift(controls()[5], 72)
    moved = coords(obj)
    check("lifting the toe affects both layers", abs(moved[:len(outer)]-base[:len(outer)]).max() > .05
          and abs(moved[len(outer):]-base[len(outer):]).max() > .05)
    send("TAB", "PRESS")
    yield
    yield from save_preview(obj, base)
    check("saving during Compare leaves the original visible", np.array_equal(coords(obj), base))
    send("TAB", "RELEASE")
    yield
    check("release after saving restores both cage layers", np.array_equal(coords(obj), moved))
    yield from shot("toe")
    send("ESC")
    yield
    check("cancelling returns both layers of the toe", np.array_equal(coords(obj), base))
    yield from transformed_edits()
    yield from parented_edits()
    changed_connections()
    yield from reopen_edit()
    yield from viewport_interruption()


def norm_rows(a):
    return np.sqrt((a * a).sum(1))


steps = journey()


def tick():
    try:
        next(steps)
        return 0.15
    except StopIteration:
        result = {"passed": True, "checks": checks}
    except BaseException:
        result = {"passed": False, "checks": checks, "error": traceback.format_exc()}
    result["blender"] = bpy.app.version_string
    result["build"] = bpy.app.build_hash.decode()
    result["backend"] = gpu.platform.backend_type_get()
    result["renderer"] = gpu.platform.renderer_get()
    with open(os.environ["FORM_WARP_RESULT"], "w") as f:
        json.dump(result, f, indent=1)
    bpy.ops.wm.quit_blender()
    return None


bpy.app.timers.register(tick, first_interval=0.2, persistent=True)
