"""One installed Form Warp workload per fresh Blender process. See tests/README.md."""

import functools
import gc
import importlib
import json
import os
from pathlib import Path
from time import perf_counter as clock
import traceback
from statistics import median

import bmesh
import bpy
import gpu
import numpy as np
from bpy_extras.view3d_utils import location_3d_to_region_2d
from mathutils import Vector

name = os.environ["WARP_GUIDE"]
size = int(os.environ["WARP_SIZE"])
out = Path(os.environ["FORM_WARP_RESULT"])
window = bpy.context.window
area = next(a for a in window.screen.areas if a.type == "VIEW_3D")
region = next(r for r in area.regions if r.type == "WINDOW")
result = dict(
    passed=False,
    guide=name,
    size=size,
    blender=bpy.app.version_string,
    build=bpy.app.build_hash.decode(),
    archive=Path(os.environ["FORM_WARP_ZIP"]).name,
    backend=gpu.platform.backend_type_get(),
    renderer=gpu.platform.renderer_get(),
    numpy=np.__version__,
    viewport=[region.width, region.height],
    frames=[],
)
timings = {}
stamp = {}


def context():
    return bpy.context.temp_override(window=window, area=area, region=region)


def memory():
    # Linux process resident memory, including Blender and the scene.
    status = Path("/proc/self/status")
    if not status.exists():
        return {}
    values = {
        line.split(":")[0]: int(line.split()[1]) / 1024
        for line in status.read_text().splitlines()
        if line.startswith(("VmRSS:", "VmHWM:"))
    }
    return dict(rss_mib=values["VmRSS"], peak_mib=values["VmHWM"])


def instrument(cls, attr, label):
    # Timings are inclusive. In particular capture includes session setup,
    # and route includes the deformation, mesh write and normal update.
    old = getattr(cls, attr)

    @functools.wraps(old)
    def timed(*args, **kwargs):
        start = clock()
        value = old(*args, **kwargs)
        stop = clock()
        timings[label] = timings.get(label, 0.0) + (stop - start) * 1000
        if label == "route" and stamp and args[-1].type == "MOUSEMOVE":
            stamp.update(event=start, frame=args[0].s.shown)
        if (
            label == "hud"
            and "event" in stamp
            and "draw" not in stamp
            and args[0].visible()
        ):
            stamp["draw"] = stop
            stamp["times"] = timings.copy()
        return value

    setattr(cls, attr, timed)


def send(key, value="PRESS", at=None):
    x, y = (region.width // 2, region.height // 2) if at is None else at
    window.event_simulate(
        type=key, value=value, x=region.x + round(x), y=region.y + round(y)
    )


def fixture():
    # Quads throughout. The same bent tube drives Curve and fitted Cage.
    tube = name in ("Curve", "Cage", "Tube")
    sizes = (
        {
            100000: (500, 200),
            250000: (1000, 250),
            500000: (1250, 400),
            1000000: (2000, 500),
        }
        if tube
        else {
            100000: (400, 250),
            250000: (500, 500),
            500000: (800, 625),
            1000000: (1000, 1000),
        }
    )
    m, n = sizes[size]
    i, j = np.indices((m, n), dtype=np.int32)
    u, v = i.ravel() / (m - 1), j.ravel() / (n if tube else n - 1)
    if tube:
        a, b = (u - 0.5) * 1.8, 2 * np.pi * v
        radius = 3 + 0.36 * np.cos(b)
        xyz = np.column_stack(
            (radius * np.sin(a), 0.32 * np.sin(b), radius * np.cos(a) - 3)
        )
    else:
        xyz = np.column_stack(
            (4 * u - 2, 3 * v - 1.5, 0.48 * ((2 * u - 1) ** 2 - (2 * v - 1) ** 2))
        )
    selected = np.ones(size, bool)
    if name in ("Small", "Partial"):
        selected = np.maximum(abs(u - 0.5), abs(v - 0.5)) < (
            0.11 if name == "Small" else 0.34
        )
    if name == "Tube":
        selected = abs(u - 0.5) < 0.21
    left = i[:-1] * n + j[:-1]
    right = i[:-1] * n + (j[:-1] + 1) % n
    if not tube:
        left, right = left[:, :-1], right[:, :-1]
    faces = np.stack((left, left + n, right + n, right), axis=-1).reshape(-1, 4)
    data = bpy.data.meshes.new(name)
    xyz = xyz.astype("f4")
    data.vertices.add(len(xyz))
    data.vertices.foreach_set("co", xyz.ravel())
    data.loops.add(faces.size)
    data.polygons.add(len(faces))
    data.polygons.foreach_set("loop_start", np.arange(0, faces.size, 4, dtype="i4"))
    data.loops.foreach_set("vertex_index", faces.ravel())
    data.update(calc_edges=True)
    obj = bpy.data.objects.new(name, data)
    bpy.context.collection.objects.link(obj)
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    with context():
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_mode(type="VERT")
        bpy.ops.mesh.select_all(action="SELECT" if selected.all() else "DESELECT")
        if not selected.all():
            bm = bmesh.from_edit_mesh(data)
            for vert, take in zip(bm.verts, selected, strict=True):
                vert.select = bool(take)
            bm.select_flush_mode()
            bmesh.update_edit_mesh(data)
    view = area.spaces.active.region_3d
    view.view_distance = 10.0
    view.view_location = (0, 0, 0)
    view.view_rotation = Vector((0.12, -0.6, 1)).to_track_quat("Z", "Y")
    view.view_perspective = "ORTHO"
    result.update(selected=int(selected.sum()), edges=len(data.edges), quads=len(faces))
    return obj, xyz


def coordinates(obj):
    verts = bmesh.from_edit_mesh(obj.data).verts
    return np.fromiter((c for v in verts for c in v.co), "f4", 3 * size).reshape(-1, 3)


def native_move(obj, base, at):
    """Reference cost of moving the original selection with Blender's G."""
    sample = next(v for v in bmesh.from_edit_mesh(obj.data).verts if v.select)
    elapsed = []
    pending = None

    def drawn():
        nonlocal pending
        if pending is None or bpy.context.region != region:
            return
        start, before = pending
        # Ignore unrelated redraws until the new position is visible.
        if tuple(sample.co) != before:
            elapsed.append(1000 * (clock() - start))
            pending = None

    view = bpy.types.SpaceView3D
    token = view.draw_handler_add(drawn, (), "WINDOW", "POST_PIXEL")
    try:
        send("MOUSEMOVE", "NOTHING", at)
        yield
        send("G", at=at)
        yield
        for i in range(len(result["frames"])):
            before = tuple(sample.co)
            pending = clock(), before
            send("MOUSEMOVE", "NOTHING", at + [12 + i * 3, 12 + i * 4])
            while pending is not None:
                assert clock() - pending[0] < 30, "Native move did not draw"
                yield
    finally:
        view.draw_handler_remove(token, "WINDOW")
    send("ESC")
    yield
    assert np.array_equal(coordinates(obj), base)
    result["native_send_to_draw_ms"] = elapsed
    result["median_ms"]["native_send_to_draw"] = median(elapsed[1:])


def journey():
    send("ESC")
    yield
    archive = os.environ["FORM_WARP_ZIP"]
    repo = next(
        r
        for r in bpy.context.preferences.extensions.repos
        if r.module == "user_default"
    )
    assert bpy.ops.extensions.package_install_files(
        filepath=archive, repo=repo.module, enable_on_install=True
    ) == {"FINISHED"}
    root = f"bl_ext.{repo.module}.form_warp"
    tool = importlib.import_module(root + ".adapters.controller")
    session = importlib.import_module(root + ".core.session")
    graph = importlib.import_module(root + ".core.graph_solve")
    assert Path(tool.__file__).is_relative_to(os.environ["FORM_WARP_RUNNER_STATE"])
    for cls, methods in [
        (
            tool.FormWarp,
            [
                ("route", "route"),
                ("refresh", "refresh"),
                ("draw_hud", "hud"),
                ("draw_guide", "guide_draw"),
            ],
        ),
        (
            tool.EditMesh,
            [("__init__", "capture"), ("_write", "write"), ("_update", "update")],
        ),
        (
            session.Session,
            [("__init__", "session"), ("positions", "deform"), ("prepare", "validate")],
        ),
        (graph.Laplacian, [("__init__", "hierarchy"), ("solve", "solve")]),
    ]:
        for attr, label in methods:
            instrument(cls, attr, label)
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    obj, base = fixture()
    yield
    yield
    gc.collect()
    result["before"] = memory()
    timings.clear()
    with context():
        op = (
            bpy.ops.mesh.form_warp_with_cage
            if name == "Cage"
            else bpy.ops.mesh.form_warp
        )
        start = clock()
        status = op("INVOKE_DEFAULT")
        result["invoke_ms"] = 1000 * (clock() - start)
        result["setup"] = timings.copy()
    assert status == {"RUNNING_MODAL"}, status
    active = tool.host.active
    g = active.s.guide
    result.update(layout=type(g).__name__, controls=len(g.C), opened=memory())
    yield
    if name == "Cage":
        assert isinstance(g, tool.Sections), type(g).__name__
    assert g.name == {"Small": "Sheet", "Partial": "Sheet", "Tube": "Curve"}.get(
        name, name
    )
    assert np.array_equal(coordinates(obj), base)
    if name in ("Partial", "Tube"):
        send("F")
        yield
        send("MOUSEMOVE", "NOTHING", (region.width // 2 + 65, region.height // 2))
        yield
        send("LEFTMOUSE")
        yield
    result["live"] = int(np.count_nonzero(active.s.weights()))
    if name in ("Partial", "Tube"):
        assert result["live"] > result["selected"]
    pt = active.to_world @ Vector(g.C[len(g.C) // 2])
    at = np.array(location_3d_to_region_2d(region, area.spaces.active.region_3d, pt)[:])
    send("LEFTMOUSE", "PRESS", at)
    yield
    for i in range(9):
        timings.clear()
        stamp["send"] = clock()
        send("MOUSEMOVE", "NOTHING", at + [12 + i * 3, 12 + i * 4])
        while "draw" not in stamp:
            assert clock() - stamp["send"] < 30, active.mode
            yield
        assert stamp["frame"] is active.s.shown and active.mode == "G", active.mode
        row = stamp["times"]
        row["event_to_draw"] = 1000 * (stamp["draw"] - stamp["event"])
        row["send_to_draw"] = 1000 * (stamp["draw"] - stamp["send"])
        result["frames"].append(row)
        stamp.clear()
    result["drag"] = memory()
    send("LEFTMOUSE", "RELEASE", at + [36, 44])
    yield
    assert active.mode is None
    moved = coordinates(obj)
    outside = active.s.weights() == 0
    assert np.array_equal(base[outside], moved[outside])
    assert np.isfinite(moved).all() and np.max(np.abs(moved - base)) > 0.001
    send("ESC")
    yield
    assert tool.host.active is None and np.array_equal(base, coordinates(obj))
    # First movement builds caches and begins the gesture.
    frames = result["frames"][1:]
    result["median_ms"] = {
        k: median(frame[k] for frame in frames)
        for k in (
            "event_to_draw",
            "send_to_draw",
            "route",
            "deform",
            "write",
            "update",
            "hud",
            "guide_draw",
        )
    }
    if os.environ.get("WARP_NATIVE") == "1":
        yield from native_move(obj, base, at)
    result["passed"] = True


steps = journey()


def tick():
    try:
        next(steps)
        return 0.04
    except StopIteration:
        pass
    except Exception:
        result["error"] = traceback.format_exc()
    out.write_text(json.dumps(result, indent=2))
    bpy.ops.wm.quit_blender()


bpy.app.timers.register(tick, first_interval=0.2)
