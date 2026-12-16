# SPDX-License-Identifier: GPL-3.0-or-later

"""Viewport presentation for Form Warp."""

import math
import time
from typing import NamedTuple

import blf
import bpy
import gpu
import numpy as np
from gpu_extras.batch import batch_for_shader
from mathutils import Matrix

from . import preferences
from ..core.cage_handles import Cage, Sections
from ..core.curve_handles import Curve
from ..core.mesh_graph import protection_geometry
from ..core.sheet_handles import Sheet
from ..core.span_handles import Spans

DARK = (0.075, 0.085, 0.105)


def draw_depth_cued(shader, batch, rgb, opacity, hidden_strength):
    """Keep a dim trace behind geometry, then draw the visible marks on top."""
    gpu.state.depth_test_set("GREATER")
    shader.uniform_float("color", (*rgb, opacity * hidden_strength))
    batch.draw(shader)
    gpu.state.depth_test_set("LESS_EQUAL")
    shader.uniform_float("color", (*rgb, opacity))
    batch.draw(shader)


def draw_protected(op, positions, palette):
    g = op.s.guide
    if op.pin_mask is not g.protected:
        # Protection edits replace the mask, including undo and redo.
        op.pin_geometry = protection_geometry(
            op.s.E, op.overlay_faces, op.mesh.triangle_faces, g.protected
        )
        op.pin_mask = g.protected
    faces, lines, dots = op.pin_geometry
    ui = bpy.context.preferences.system.ui_scale
    if len(faces) and op.mode != "protection fade":
        fill = gpu.shader.from_builtin("UNIFORM_COLOR")
        fill.uniform_float("color", (*palette.protection, 0.36))
        batch_for_shader(fill, "TRIS", {"pos": positions}, indices=faces).draw(fill)
    if len(lines):
        line = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
        line.uniform_float("viewportSize", (bpy.context.region.width, bpy.context.region.height))
        line.uniform_float("lineWidth", 2.1 * ui)
        batch = batch_for_shader(line, "LINES", {"pos": positions[lines.ravel()]})
        draw_depth_cued(line, batch, palette.protection, 1.0, 0.58)
    if len(dots):
        # Use the same round marks as the controls, without a handle ring.
        transform = np.array(gpu.matrix.get_projection_matrix() @ gpu.matrix.get_model_view_matrix())
        clip = positions[dots] @ transform[:, :3].T + transform[:, 3]
        clip = clip[clip[:, 3] > 0]
        if len(clip):
            centers = clip[:, :3] / clip[:, 3:]
            disc = unit_disc(bpy.context.region).reshape(-1, 3)
            pos = (centers[:, None] + 3 * disc).reshape(-1, 3).astype("f4")
            point = gpu.shader.from_builtin("UNIFORM_COLOR")
            with gpu.matrix.push_pop(), gpu.matrix.push_pop_projection():
                gpu.matrix.load_matrix(Matrix.Identity(4))
                gpu.matrix.load_projection_matrix(Matrix.Identity(4))
                batch = batch_for_shader(point, "TRIS", {"pos": pos})
                draw_depth_cued(point, batch, palette.protection, 1.0, 0.58)


def unit_disc(region):
    unit = (
        2
        * bpy.context.preferences.system.ui_scale
        / np.array([region.width, region.height])
    )
    angles = np.linspace(0.0, 2.0 * math.pi, 21)
    rim = np.column_stack((np.cos(angles), np.sin(angles))) * unit
    disc = np.zeros((20, 3, 3))
    disc[:, 1, :2], disc[:, 2, :2] = rim[:-1], rim[1:]
    return disc


def draw_guide(op):
    blend, depth, write = gpu.state.blend_get(), gpu.state.depth_test_get(), gpu.state.depth_mask_get()
    try:
        gpu.state.blend_set("ALPHA")
        gpu.state.depth_mask_set(False)
        gpu.state.depth_test_set("NONE")
        draw_world(op)
    finally:
        gpu.state.depth_test_set(depth)
        gpu.state.depth_mask_set(write)
        gpu.state.blend_set(blend)


def constraint(op, shader, region):
    """Project the infinite world line through the original transform pivot.

    Use the homogeneous derivative, so neither endpoint needs to be in
    front of the camera. Draw in clip space behind the guide and handles.
    """
    if op.mode not in op.TRANSFORM or op.axis is None:
        return
    axis, plane = op.axis
    prefs = bpy.context.preferences
    ui = prefs.themes[0].user_interface
    size = np.array((region.width, region.height))
    matrix = np.array(bpy.context.region_data.perspective_matrix)
    pivot = matrix[:, :3] @ op.center[:] + matrix[:, 3]
    if pivot[3] <= 0:
        return
    center = pivot[:2] / pivot[3]
    with gpu.matrix.push_pop(), gpu.matrix.push_pop_projection():
        gpu.matrix.load_matrix(Matrix.Identity(4))
        gpu.matrix.load_projection_matrix(Matrix.Identity(4))
        for i, color in enumerate((ui.axis_x, ui.axis_y, ui.axis_z)):
            if (i == axis) == plane:
                continue
            direction = (matrix[:2, i] - center * matrix[3, i]) * size
            length = np.linalg.norm(direction)
            if length < 1e-6 * np.linalg.norm(matrix[:2, :3] * size[:, None]):
                # Looking directly down the constrained axis.
                angles = np.linspace(0, math.tau, 41)
                offset = np.column_stack((np.cos(angles), np.sin(angles))) * 22 * prefs.system.ui_scale
            else:
                unit = direction / length
                middle = center * size
                closest = middle - unit * (unit @ middle)
                offset = closest - middle + np.outer([-1, 1], unit) * np.linalg.norm(size)
            points = center + offset / size
            pos = np.column_stack((points, np.zeros(len(points)))).astype("f4")
            batch = batch_for_shader(shader, "LINE_STRIP", {"pos": pos})
            for width, rgb, alpha in ((3.25, DARK, .38), (1.55, color, .95)):
                shader.uniform_float("lineWidth", width * prefs.system.ui_scale)
                shader.uniform_float("color", (*rgb, alpha))
                batch.draw(shader)


def draw_world(op):
    s = op.s
    m = np.array(op.to_world)
    region = bpy.context.region
    palette = preferences.colors(bpy.context)
    draw_surface(op, m, palette)
    shader = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
    shader.uniform_float("viewportSize", (region.width, region.height))
    constraint(op, shader, region)
    guides(op, m, shader, palette)
    if op.cut_hint is not None and not isinstance(s.guide, Curve):
        shader.uniform_float("lineWidth", 3.)
        shader.uniform_float("color", (*(palette.preview if op.dissolve else palette.selected), .97))
        for line in op.cut_preview:
            pos = line @ m[:3,:3].T + m[:3,3]
            batch_for_shader(shader,"LINE_STRIP",{"pos":pos.astype("f4")}).draw(shader)
    if op.mode in {"border", "loop"}:
        shader.uniform_float("lineWidth", 5.)
        shader.uniform_float("color", (*palette.protection, 1.))
        for path in op.paths:
            pos = s.shown[path] @ m[:3,:3].T + m[:3,3]
            batch_for_shader(shader, "LINE_STRIP", {"pos": pos.astype("f4")}).draw(shader)
    handles(op, m, region, palette)


def draw_controls(op, context, shader):
    ui = context.preferences.system.ui_scale
    for x, y in op.marker_points(context) if op.placing else ():   # small diamonds over the corners
        for radius, color in ((5, (0.05, 0.05, 0.05, 0.9)), (3.5, (0.95, 0.85, 0.5, 1))):
            d = [(x + radius * ui * cx, y + radius * ui * cy) for cx, cy in ((1, 0), (0, 1), (-1, 0), (0, -1))]
            shader.uniform_float("color", color)
            batch_for_shader(shader, "TRIS", {"pos": [d[i] for i in (0, 1, 2, 0, 2, 3)]}).draw(shader)
    if op.mode in {"box", "protect"}:
        (x0, y0), (x1, y1) = op.at, op.last
        corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        shader.uniform_float("color", (1, 1, 1, 0.08))
        batch_for_shader(shader, "TRIS", {"pos": [corners[i] for i in (0, 1, 2, 0, 2, 3)]}).draw(shader)
        shader.uniform_float("color", (1, 1, 1, 0.9))
        batch_for_shader(shader, "LINE_STRIP", {"pos": corners + corners[:1]}).draw(shader)


def adjustment_field(op, reach, weights):
    """Show the fraction following Reach or withheld by the active adjustment."""
    g = op.s.guide
    if op.mode == "reach" and op.has_surroundings:
        return weights * g.protection_mask() if isinstance(g, Cage) else weights
    if op.mode == "hold ends":
        return reach - weights
    if op.mode == "protection fade" and g.protected.any():
        return weights * (1 - g.protection_mask())
    return None


def draw_surface(op, matrix, palette):
    field = op.adjustment_field
    if field is None:
        field = op.hover.field(time.monotonic())
    s = op.s
    protected = isinstance(s.guide, Cage) and s.guide.protected.any()
    if field is None and not protected:
        return
    positions = (s.shown @ matrix[:3, :3].T + matrix[:3, 3]).astype("f4")
    gpu.state.depth_test_set("LESS_EQUAL")
    with gpu.matrix.push_pop_projection():
        projection = gpu.matrix.get_projection_matrix()
        # Pull the color film slightly forward to avoid coplanar flicker.
        if abs(projection[3][2]) > 1e-12:
            projection[2][3] *= 1.0006
        else:
            projection[2][3] -= 0.000015
        gpu.matrix.load_projection_matrix(projection)
        if field is not None:
            draw_influence(op, positions, field, palette)
        if protected:
            draw_protected(op, positions, palette)
    gpu.state.depth_test_set("NONE")


def draw_influence(op, positions, field, palette):
    color = np.empty((len(field), 4), dtype="f4")
    held = op.mode in {"hold ends", "protection fade"}
    color[:, :3] = palette.protection if held else palette.influence
    color[:, 3] = field * 0.62
    shader = gpu.shader.from_builtin("SMOOTH_COLOR")
    if len(op.overlay_faces):
        batch_for_shader(
            shader,
            "TRIS",
            {"pos": positions, "color": color},
            indices=op.overlay_faces,
        ).draw(shader)
    if len(op.wire_edges):
        line = gpu.shader.from_builtin("POLYLINE_SMOOTH_COLOR")
        line.uniform_float(
            "viewportSize", (bpy.context.region.width, bpy.context.region.height)
        )
        line.uniform_float(
            "lineWidth", 6.0 * bpy.context.preferences.system.ui_scale
        )
        batch_for_shader(
            line, "LINES", {"pos": positions, "color": color}, indices=op.wire_edges
        ).draw(line)


def line_ids(g, i):
    if isinstance(g, Cage):
        return g.line_ids[i]
    if isinstance(g, Sheet):
        grid = np.arange(len(g.C)).reshape(g.counts)
        return grid[i] if i < g.counts[0] else grid[:, i - g.counts[0]]
    return np.arange(len(g.C))


def guides(op, matrix, shader, palette):
    g, ui = op.display_guide(), bpy.context.preferences.system.ui_scale
    seen = set()
    groups = {}
    curve = isinstance(g, Curve)
    held = g.held_path() if curve and op.mode == "hold ends" else None
    for i, line in enumerate(g.lines()):
        ids = line_ids(g, i)
        if isinstance(g, Sections) and g.forked:
            edge = tuple(ids)
            if edge in seen:
                continue
            seen.update((edge, edge[::-1]))
        selected = op.selected[ids].all()
        near = op.hover.hit is not None and op.hover.hit in ids
        groups.setdefault((selected, near and not selected), []).append(line)

    # Submit each style together. Explicit segment pairs keep the ends
    # of neighboring wires separate even when a cage has many spans.
    for (selected, near), lines in groups.items():
        color = palette.selected if selected else palette.hover if near else palette.guide
        weight = 2.3 if selected else 1.9 if near or curve else 1.25
        strength = 1.0 if selected else 0.87 if near else 0.78 if curve else 0.46
        if held is not None:
            strength *= .48
        pos = (np.asarray(lines) @ matrix[:3, :3].T + matrix[:3, 3]).astype("f4")
        if len(lines) == 1:
            batch = batch_for_shader(shader, "LINE_STRIP", {"pos": pos[0]})
        else:
            pairs = np.stack((pos[:, :-1], pos[:, 1:]), axis=2)
            batch = batch_for_shader(shader, "LINES", {"pos": pairs.reshape(-1, 3)})
        shader.uniform_float("lineWidth", weight * ui)
        if curve:
            shader.uniform_float("color", (*color, strength))
            batch.draw(shader)
        else:
            draw_depth_cued(shader, batch, color, strength, 0.65 if selected else 0.38)
        gpu.state.depth_test_set("NONE")

    if held is not None:
        pos = (held @ matrix[:3, :3].T + matrix[:3, 3]).astype("f4")
        shader.uniform_float("lineWidth", 2.3 * ui)
        shader.uniform_float("color", (*palette.protection, .96))
        batch_for_shader(shader, "LINE_STRIP", {"pos": pos}).draw(shader)


def handles(op, matrix, region, palette):
    """Depth-tested discs in clip space, keeping a constant size through zoom."""
    g = op.display_guide()
    points = g.C
    if isinstance(g, Curve) and op.cut_hint is not None and op.mode != "loop_slide":
        points = np.concatenate((points, np.asarray(op.cut_preview).reshape(-1, 3)))
    transform = np.array(bpy.context.region_data.perspective_matrix) @ matrix
    clip = points @ transform[:, :3].T + transform[:, 3]
    disc = unit_disc(region)
    verts, colors, ghosts = [], [], []
    for i in np.argsort(-clip[:, 2]):
        if clip[i, 3] <= 0:
            continue
        center = clip[i, :3] / clip[i, 3]
        center[2] -= 0.00002
        hot = i == op.hover.hit
        editing = i >= len(op.selected) or (
            op.mode in {"loop_slide", "point_slide"} and i in op.slide_ids
        )
        selected = editing or op.selected[i]
        local = isinstance(g, Sections) and i >= len(g.active)
        outline = palette.preview if local else DARK
        fill = (
            palette.preview
            if editing and op.mode == "cut" and op.dissolve
            else palette.selected
            if selected
            else palette.guide
        )
        r = 5.5 if selected else 4.5
        rings = [(r + 1.6, outline), (r, fill)]
        if selected:
            rings.append((2.1, mix(fill, contrast(fill), .8)))
        if hot:
            rings = [(r + 4.5, palette.hover), (r + 2.8, outline), (r + 1.0, fill)]
        for j, (radius, rgb) in enumerate(rings):
            verts.append(center + radius * disc)
            colors.append((*rgb, 1.0))
            ghosts.append(
                (*rgb, 1.0) if selected or hot or isinstance(g, Curve) else (*rgb, 0.54)
            )
        if not selected and not hot and not isinstance(g, Curve):
            verts.append(center + (r - 1.35) * disc)
            colors.append((*fill, 0.0))
            ghosts.append((*DARK, 0.85))
    if not verts:
        return
    pos = np.asarray(verts, dtype="f4").reshape(-1, 3)
    shader = gpu.shader.from_builtin("SMOOTH_COLOR")
    with gpu.matrix.push_pop(), gpu.matrix.push_pop_projection():
        gpu.matrix.load_matrix(Matrix.Identity(4))
        gpu.matrix.load_projection_matrix(Matrix.Identity(4))
        for test, rgba in (("GREATER", ghosts), ("LESS_EQUAL", colors)):
            gpu.state.depth_test_set(test)
            attr = np.repeat(np.asarray(rgba, dtype="f4"), 60, axis=0)
            batch_for_shader(shader, "TRIS", {"pos": pos, "color": attr}).draw(shader)
    gpu.state.depth_test_set("NONE")


def bounds(context):
    """Visible width between Blender's toolbar and sidebar."""
    ui = context.preferences.system.ui_scale
    left, right = 12 * ui, context.region.width - 12 * ui
    for r in context.area.regions:
        if r.type in {"TOOLS", "UI"} and r.width > 1:
            if r.x == context.region.x:
                left += r.width
            elif r.x + r.width == context.region.x + context.region.width:
                right -= r.width
    return left, right, min(ui, max(0.5, (right - left) / 340))


class Button(NamedTuple):
    key: str
    label: str
    x: float
    y: float
    w: float
    h: float

    def contains(self, mouse):
        return (
            self.x <= mouse[0] < self.x + self.w
            and self.y <= mouse[1] < self.y + self.h
        )


def commands(op):
    """Stable targets within each guide. Hovering geometry never moves them."""
    g = op.s.guide
    yield "?", "Keys", 74
    if isinstance(g, Cage) and not isinstance(g, Sections):
        yield "+", "Add", 67
        yield "−", "Remove", 90
        yield "Q", "Fitted", 78
        yield "Alt+L", "Relax", 93
        yield "E", "Fade", 73
        return
    yield "+", "Cut" if isinstance(g, Sections) else "Insert", 77
    yield "−", "Dissolve", 93
    yield "GG", "Slide", 79
    if isinstance(g, Sections):
        yield "Shift+F", "Restore" if g.can_restore() else "Refit", 114
        yield "Q", "Box", 66
    else:
        yield "L", "Relax", 77
        if isinstance(g, Curve):
            yield "Ctrl+T", "Twist", 103
        yield "B", "Crown", 85


def strip(op, context):
    """One layout for drawing and hit testing. Wrap whole buttons if needed."""
    left, right, scale = bounds(context)
    x, y = left, 16 * context.preferences.system.ui_scale
    labels = op.bindings()
    if labels:
        blf.size(0, 12 * scale)
    for key, label, width in commands(op):
        if key in labels:
            # Keep the target stable across translated keycap lengths.
            width = max(width, 32 + blf.dimensions(0, labels[key] + label)[0] / scale)
        if key == "+":
            x += 6 * scale
        if x + width * scale > right and x > left:
            x, y = left, y + 35 * scale
        yield Button(key, label, x, y, width * scale, 32 * scale)
        x += width * scale
    # A small four-way grip on the status line keeps click-to-move
    # available without dedicating a hotkey slot to standard transforms.
    yield Button("G", "Move", left, y + 35 * scale, 28 * scale, 25 * scale)


def button(op, context, mouse):
    if not op.placing:
        for item in strip(op, context):
            if item.contains(mouse):
                return item.key
    if op.help_open and op.help_bounds and op.help_bounds.contains(mouse):
        return "panel"
    return None


class Hint(NamedTuple):
    key: str
    label: str
    value: str = ""
    fraction: float | None = None


def title(g):
    if isinstance(g, Sections):
        return "Fitted cage"
    return "Box cage" if isinstance(g, Cage) else g.name


def feedback(op):
    """Keep a hidden key discoverable even after the shortcut readout fades."""
    if op.notice:
        return op.notice
    key = op.mesh.key
    if key is not None and op.obj.use_shape_key_edit_mode:
        keys = op.mesh.data.shape_keys
        if keys.use_relative and key != keys.reference_key and key.value == 0:
            return Hint("", "Shape key at 0% · Turn off Shape Key Edit Mode to see edits")
    return None


def adjustment(op, mode):
    """The strip and the reference panel read the same live values."""
    s, g = op.s, op.s.guide
    key = next(
        k.replace(" ", "+") for k, name in op.adjustments().items() if name == mode
    )
    name = "Thickness" if mode == "section scale" else mode.capitalize()
    if mode == "reach":
        return Hint(key, name, f"{s.reach:.3g}")
    if mode == "relax":
        if op.mode != mode:
            return Hint(key, name, "Drag →")
        return Hint(
            key, name, f"{op.amount:.0%}", op.amount / (2 if isinstance(g, Cage) else 1)
        )
    if mode in {"twist", "section scale", "crown"}:
        chosen = op.which()
        if mode == "crown":
            values = g.crown[g.crown_targets(chosen)]
        else:
            values = (g.twist if mode == "twist" else g.scale)[chosen]
        if not len(values):
            return Hint(key, name, "Interior")
        if np.ptp(values) > 0.001:
            return Hint(key, name, "Mixed")
        v = values[0]
        if mode == "twist":
            return Hint(key, name, f"{np.degrees(v):.1f}°")
        if mode == "section scale":
            return Hint(key, name, f"{v:.2f}×")
        return Hint(key, name, f"{v:+.0%}")
    if mode == "hold ends":
        name, v = "Hold " + g.ENDS, 2 * s.ends
    elif mode == "protection fade":
        v = float(g.fade)
    else:
        v = s.conform
    return Hint(key, name, f"{v:.0%}", v)


def shortcuts(op):
    """Group related actions together, including their live settings."""
    s, g = op.s, op.s.guide
    cage, fitted = isinstance(g, Cage), isinstance(g, Sections)
    session = (
        "Session",
        [Hint("Tab", "Hold to compare"), Hint("Shift+Alt+Z", "Toggle overlays"),
         Hint("Backspace", "Reset edits")],
    )
    select_line = Hint("Alt+click", "Select line")
    if cage:
        guide = [
            Hint("V", s.surface.name if s.surface else "Curve / Sheet"),
            Hint("Q", "Box layout" if fitted else "Fitted layout"),
        ]
        protection = (
            "Protection",
            [
                Hint("P", "Hold for border"),
                Hint("L", "Hold for loop"),
                Hint("Ctrl+drag", "Protect through mesh"),
                Hint("+ Shift", "Erase protection"),
                adjustment(op, "protection fade"),
                Hint("Alt+P", "Clear protection"),
            ],
        )
        deformation = (
            "Deformation",
            [
                adjustment(op, "reach"),
                adjustment(op, "relax"),
                Hint(
                    "T", "Over shell · lining", "On" if g.lining is not None else "Off"
                ),
            ],
        )
        if not fitted:
            spans = [Hint("+", "Add spans"), Hint("−", "Remove spans"), select_line]
            return (
                [(title(g), guide), session],
                [("Spans", spans), deformation],
                [protection],
            )
        guide.append(
            Hint("Shift+F", "Restore previous fit" if g.can_restore() else "Refit cage")
        )
        groups = [
            select_line,
            Hint("Drag edge", "Move together"),
            Hint("B", "Balance in transform"),
        ]
        handles = [
            Hint("Ctrl+click", "Add handle"),
            Hint("G → Wheel", "Shape arch"),
            Hint("X", "Remove handle"),
        ]
        return (
            [(title(g), guide), ("Select & move", groups), session],
            [("Spans", span_commands(g)), ("Surface handles", handles)],
            [protection, deformation],
        )

    guide = [
        Hint("V", "Cage"),
        Hint("W", "Try Curve" if isinstance(g, Sheet) else "Try Sheet"),
        Hint(
            "Shift+F",
            "Restore previous fit" if s.previous_fit is not None else "Refit guide",
        ),
    ]
    spans = span_commands(g)
    spans.append(Hint("Ctrl+±", "Redistribute"))
    middle = [("Spans", spans)]
    if isinstance(g, Curve):
        guide.append(Hint("M", "Motion", "Attached" if g.attached else "Smooth"))
        middle.append(
            ("Handles", [Hint("Ctrl+click", "Add handle"), Hint("X", "Remove handle")])
        )
        shape = [adjustment(op, "twist"), adjustment(op, "section scale")]
    else:
        guide.append(Hint("K", "Place corners", "On" if op.placing else "Off"))
        spans.extend([Hint("Ctrl+Shift+±", "Redistribute across"), select_line])
        shape = []
    shape.extend([adjustment(op, "crown"), adjustment(op, "relax")])
    influence = [adjustment(op, "reach"), adjustment(op, "hold ends")]
    conform = [
        adjustment(op, "conform"),
        Hint("D", "Detail", g.DETAIL[g.detail].capitalize()),
    ]
    return (
        [(title(g), guide), session],
        middle,
        [("Shape", shape), ("Influence", influence), ("Conform", conform)],
    )


def span_commands(g):
    fitted = isinstance(g, Sections)
    return [
        Hint("+", "Cut" if fitted else "Insert"),
        Hint("−", "Dissolve"),
        Hint("Ctrl+R", "Preview cuts"),
        Hint("GG", "Slide loop" if fitted else "Slide selection"),
    ]


def hints(op):
    """While a gesture owns the pointer, show only its readout and options."""
    g, mode = op.s.guide, op.mode
    cancel = Hint("Esc", "Cancel")
    fine = Hint("Shift", "Fine")
    keep = [fine, Hint("Release" if mode == "G" and op.by_drag else "Click", "Keep"), Hint("Esc", "Revert")]
    if op.comparing:
        return [Hint("", "Original mesh"), Hint("Tab", "Release to return")]
    if mode in {"loop_slide", "point_slide", "slide", "cut"}:
        item = (
            "handle"
            if isinstance(g, Curve)
            else "line"
            if isinstance(g, Sheet)
            else "loop"
        )
        if mode in {"point_slide", "loop_slide"}:
            return [
                Hint("", "Slide " + ("point" if mode == "point_slide" else item)),
                *keep,
            ]
        if mode == "slide":
            return [
                Hint("", "Slide new cuts"),
                Hint("Click", "Confirm"),
                Hint("Right click", "Center"),
                cancel,
            ]
        if op.dissolve:
            if isinstance(g, Spans) and not any(g.can_remove(a) for a in range(len(g.stations))):
                minimum = "Keep at least three handles" if isinstance(g, Curve) else "Keep three controls per direction"
                return [Hint("", minimum), Hint("X", "Cut"), cancel]
            if op.cut_hint is None:
                return [Hint("", f"Point at an interior {item} to dissolve"), Hint("X", "Cut"), cancel]
            return [
                Hint("", "Dissolve interior " + item),
                Hint("Click", "Remove"),
                Hint("X", "Cut"),
                cancel,
            ]
        n = len(op.cut_values) if op.cut_hint is not None else None
        if not n:
            target = "Point at the curve" if isinstance(g, Curve) else "Point at a guide line"
            if n == 0:
                target = "No room here · Try another span"
            return [Hint("", target), Hint("X", "Dissolve"), cancel]
        count = f"{n} cut" + ("s" if n > 1 else "")
        place = op.follow_cursor and n == 1
        return [
            Hint("", ("Insert " + item if place else "Loop cut") + " · " + count),
            Hint("Wheel", "Count"),
            Hint("Click", "Place" if place else "Slide"),
            Hint("Enter", "Place" if place else "Center"),
            Hint("X", "Dissolve"),
            cancel,
        ]
    if mode in {"border", "loop"}:
        return [Hint(op.pin_key, "Release to toggle " + mode + " protection"), cancel]
    if mode == "protect":
        return [
            Hint("", "Erase protection" if op.additive else "Protect through mesh"),
            cancel,
        ]
    if mode == "box":
        return [Hint("", "Box select · release to select")]
    if mode == "corner" or (op.placing and mode is None):
        return [Hint("", "Drag a corner along the rim"), Hint("K", "Done")]
    if mode in op.TRANSFORM:
        text = op.TRANSFORM[mode]
        if op.axis:
            axis = "XYZ"[op.axis[0]]
            text += "  " + ("XYZ".replace(axis, "") if op.axis[1] else axis)
        if mode == "R":
            value = f"{math.degrees(op.angle):+.1f}°"
        elif mode == "S":
            value = f"{(op.virtual - op.center_2d).length / op.radius:.3f}×"
        else:
            i = op.which()[0]
            delta = g.C[i] - op.before[0]["C"][i]
            value = f"{np.linalg.norm(delta):.4g}"
        items = [Hint("", text, value)]
        if op.section_fit is not None:
            items.append(Hint("B", "Balance", "On" if op.balance else "Off"))
        if op.moving_surface_handles():
            items.append(Hint("Wheel", "Arch fullness"))
        return items + keep
    if mode in op.adjustments().values():
        if mode == "relax" and isinstance(g, Cage) and op.relax_target is None:
            return [Hint("", "No local bends to relax"), Hint("Esc", "Return")]
        direction = [Hint("", "← Tighter   Fuller →")] if mode == "crown" else []
        if mode == "reach" and not op.has_surroundings:
            direction = [Hint("", "No connected mesh outside selection")]
        if mode == "protection fade" and not g.protected.any():
            direction = [Hint("", "No protected vertices"), Hint("Ctrl+drag", "Protect after confirming")]
        if mode == "conform":
            direction = [Hint("D", "Detail", g.DETAIL[g.detail].capitalize())]
        return [adjustment(op, mode), *direction, *keep]
    return []


_TIPS = {
    "?": "Open Keys and hover a shortcut to see what it does.",
    "G": "Move selected controls. With none selected, move the whole guide.",
    "V": "Switch between the cage and a surface guide while keeping the shape.",
    "Q": "Switch between broad box edits and a closer fit without losing either edit.",
    "W": "Try the other guide if the selection supports it.",
    "M": "Attached keeps points with their handles. Smooth evens out spacing.",
    "K": "Drag the four diamonds along the rim to redirect the grid.",
    "Shift+Alt+Z": "Toggle Blender overlays in this view until you leave Form Warp. Guides stay visible.",
    "Tab": "Hold to see the original mesh. Release to return to your edit.",
    "Backspace": "Return to the starting shape without leaving Form Warp.",
    "Alt+click": "Select a line of controls. Hold Shift to add another line.",
    "Drag edge": "Drag an edge around the cage to move its controls together.",
    "P": "Aim at an open border and release the key to toggle protection.",
    "Ctrl+drag": "Draw a box to pin vertices on both sides of the mesh.",
    "+ Shift": "Hold Shift while drawing the box to remove protection.",
    "Alt+P": "Free all protected vertices so they follow the warp again.",
    "F": "The tint shows how far the warp reaches beyond the selection.",
    "Alt+L": "Soften local creases while keeping the broader shape.",
    "T": "Point at the outer shell to make nearby inner pieces follow it.",
    "G → Wheel": "Scroll while moving a surface handle to widen or tighten the arch.",
    "X": "Remove selected handles and keep the current shape.",
    "+": "Point at a span to split it. Away from the guide, preview the cut first.",
    "−": "Point at an interior control or line to remove it and keep the shape.",
    "Ctrl+R": "Aim at a span, scroll for more cuts, then click to slide them.",
    "Ctrl+±": "Change the count and space the controls evenly along the guide.",
    "Ctrl+Shift+±": "Change the count and space the lines evenly across the grid.",
    "Ctrl+T": "Roll the mesh around the curve at the selected controls.",
    "Alt+S": "Change thickness at the selected controls without moving the curve.",
    "C": "Pull the mesh toward the guide. Use Detail to choose the target shape.",
}


def slide_tip(g):
    if isinstance(g, Curve):
        return "Select interior handles to slide along the curve."
    if isinstance(g, Sheet):
        return "Select a point or Alt+click an interior line to slide it."
    return "Select a complete interior loop to slide it. Junctions stay fixed."


def crown_tip(g):
    if isinstance(g, Curve):
        return "Select a handle between the ends to adjust Crown."
    return "Alt+click an interior line for one direction, or select a point inside the grid."


def explanation(op):
    key, g = op.help_target, op.s.guide
    if not key or time.monotonic() < op.help_due:
        return None
    if key == "?" and op.help_open:
        return "Hover a shortcut for help. Click Keys again to close."
    if key == "GG":
        return slide_tip(g) if not op.selected.any() else "Slide selected controls without changing the mesh."
    if key == "Shift+F":
        restore = (
            g.can_restore()
            if isinstance(g, Sections)
            else op.s.previous_fit is not None
        )
        return (
            "Bring back the previous control positions."
            if restore
            else "Fit the controls to the current shape without moving the mesh."
        )
    if key == "B":
        if isinstance(g, (Sheet, Curve)):
            if not g.crown_targets(op.which()).any():
                return crown_tip(g)
            if isinstance(g, Sheet):
                return "Drag right for a fuller arch. Alt+click a line first to shape one direction."
            return "Drag right for a fuller arch or left for a tighter peak."
        return "Toggle Balance during a transform to compare how smoothly the mesh follows."
    if key == "L":
        if isinstance(g, Cage):
            return "Aim at a quad loop and release the key to toggle protection."
        return "Smooth bends between controls while keeping the controls in place."
    if key == "−" and isinstance(g, Sections):
        return "Dissolve a loop or a surface handle and keep the current shape."
    if key == "+" and isinstance(g, Sections):
        return "Cut across a cage edge. Use Ctrl+click on a face for a single handle."
    if key == "E":
        if isinstance(g, Cage):
            return "The tint shows how far protection fades out from pinned vertices."
        return f"The tint shows how much motion is held back near the {g.ENDS}."
    if key == "D":
        if isinstance(g, Sheet):
            return (
                "Smooth fits the arch through the controls. Fine height keeps smaller bends."
            )
        return "Choose a simpler or more detailed profile when conforming."
    if key == "Ctrl+click":
        return (
            "Place a handle on a face to shape the area between cage controls."
            if isinstance(g, Cage)
            else "Add a handle on the curve without changing the bend."
        )
    if key in {"+", "−"} and isinstance(g, Cage) and not isinstance(g, Sections):
        return "Change the number of spans in all three directions of the box."
    return _TIPS.get(key)


def heading(op):
    if tip := explanation(op):
        return tip
    g = op.s.guide
    count = int(op.selected.sum())
    detail = f"{count} selected" if count else f"All {len(g.C)} controls"
    if isinstance(g, Cage) and g.protected.any():
        detail += f"    {g.protected.sum()} protected"
    if isinstance(g, Curve):
        detail += "    Attached" if g.attached else "    Smooth"
        if g.limited:
            detail += "    Compression limit"
    if isinstance(g, Sheet):
        detail = f"{g.counts[1 - g.long]} × {g.counts[g.long]}    {detail}"
    if isinstance(g, Spans) and op.s.previous_fit is not None:
        detail += "    " + op.bindings().get("Shift+F", "Shift+F") + " Restore"
    if (
        isinstance(g, Sections)
        and op.hover.hit is not None
        and op.hover.hit >= len(g.active)
    ):
        detail += "    Surface handle"
    return f"{title(g)}    {detail}"


# Shared rounded corners for the panels, controls and keycaps.
_ARCS = tuple(
    (i in (0, 3), i < 2, math.cos(t), math.sin(t))
    for i in range(4)
    for t in np.linspace(i * math.pi / 2, (i + 1) * math.pi / 2, 6)
)


def contrast(rgb):
    return DARK if .2126 * rgb[0] + .7152 * rgb[1] + .0722 * rgb[2] > .83 else (1., 1., 1.)


def mix(a, b, amount):
    return tuple(x + amount * (y - x) for x, y in zip(a, b))


def draw_hud(op, context):
    x, right, scale = bounds(context)
    region = context.region
    y = 16 * context.preferences.system.ui_scale
    height = 32 * scale
    shader = gpu.shader.from_builtin("UNIFORM_COLOR")
    opacity = 1.
    ui = context.preferences.themes[0].user_interface
    menu, item_style = ui.wcol_menu_back, ui.wcol_menu_item
    button, number = ui.wcol_tool, ui.wcol_num
    panel = (*menu.inner[:3], max(.85, menu.inner[3]))
    ink = tuple(item_style.text)
    line = (*mix(panel[:3], ink, .28), 1.)
    heading_ink = mix(ink, panel, .19)
    # Blender exposes the selected fill, but no separate hover swatch.
    hover = (*mix(panel[:3], button.inner[:3], .73), 1.)
    accent = mix(button.inner_sel[:3], ink, .58)
    labels = op.bindings()

    def rect(left, bottom, w, h, rgba, style=None):
        r = style.roundness * min(10 * scale, w / 2, h / 2) if style else 0
        if r > 0:
            xy = [
                (
                    left + (w - r if east else r) + r * dx,
                    bottom + (h - r if north else r) + r * dy,
                )
                for east, north, dx, dy in _ARCS
            ]
        else:
            xy = [
                (left, bottom),
                (left + w, bottom),
                (left + w, bottom + h),
                (left, bottom + h),
            ]
        gpu.state.blend_set("ALPHA")
        shader.uniform_float("color", (*rgba[:3], rgba[3] * opacity))
        batch_for_shader(shader, "TRI_FAN", {"pos": xy}).draw(shader)

    def width(text):
        return blf.dimensions(0, text)[0]

    def label(left, base, text, color=ink):
        blf.position(0, round(left), round(base), 0)
        blf.color(0, *color, opacity)
        blf.draw(0, text)

    def wrap(text, available):
        if width(text) <= available:
            return [text]
        lines = []
        for word in text.split():
            if lines and width(lines[-1] + " " + word) <= available:
                lines[-1] += " " + word
            else:
                lines.append(word)
        return lines

    def cap_width(key):
        return max(20 * scale, width(labels.get(key, key)) + 10 * scale) if key else 0

    def cap(left, base, key, active=False):
        w = cap_width(key)
        key = labels.get(key, key)
        rect(left, base - 5 * scale, w, 19 * scale, button.inner_sel if active else button.inner, button)
        label(
            left + (w - width(key)) / 2,
            base,
            key,
            button.text_sel if active else button.text,
        )

    def value_width(row):
        return max(54 * scale, width(row.value) + 14 * scale) if row.value else 0

    def readout(end, base, row):
        w = value_width(row)
        left, bottom = end - w, base - 5 * scale
        rect(left, bottom, w, 19 * scale, number.inner, number)
        color = number.text
        label(left + (w - width(row.value)) / 2, base, row.value, color)
        if row.fraction is not None and row.fraction > 0:
            rect(
                left + 3 * scale,
                bottom,
                (w - 6 * scale) * row.fraction,
                2 * scale,
                (*number.item[:3], 1),
                number,
            )

    def measure(row, primary=False):
        if primary:
            text = cap_width(row.key) + (7 * scale if row.key else 0) + width(row.label)
            blf.size(0, 16 * scale)
            value = max(64 * scale, width(row.value))
            blf.size(0, 12 * scale)
            return text + 14 * scale + value

        return (
            cap_width(row.key)
            + (5 * scale if row.key else 0)
            + width(row.label)
            + (value_width(row) + 8 * scale if row.value else 0)
        )

    def draw_row(left, base, row, end, gap=0, text_color=ink):
        if row.key:
            cap(left, base, row.key)
            left += gap or cap_width(row.key) + 5 * scale
        label(left, base, row.label, text_color)
        if row.value:
            readout(end, base, row)

    def focus(row, bottom):
        """Give the live amount a stable position and a full-width meter."""
        left = x + 10 * scale
        base = bottom + 11 * scale
        if row.key:
            cap(left, base, row.key, True)
            left += cap_width(row.key) + 7 * scale
        label(left, base, row.label)
        left += width(row.label) + 14 * scale
        blf.size(0, 16 * scale)
        end = left + max(64 * scale, width(row.value))
        label(end - width(row.value), base - scale, row.value, accent)
        blf.size(0, 12 * scale)
        if row.fraction is not None:
            length = end - x - 10 * scale
            rect(x + 10 * scale, bottom + 3 * scale, length, 2 * scale, line, number)
            if row.fraction > 0:
                rect(
                    x + 10 * scale,
                    bottom + 3 * scale,
                    length * row.fraction,
                    2 * scale,
                    (*accent, 1),
                    number,
                )

    blend = gpu.state.blend_get()
    try:
        gpu.state.blend_set("ALPHA")
        if not op.comparing:
            draw_controls(op, context, shader)
        blf.size(0, 12 * scale)
        rows = hints(op)
        base = y
        beside = None
        primary = rows[0] if rows and rows[0].value else None
        if rows:
            # Keep the live amount together with its name. Only wrap
            # between complete instructions on narrow viewports.
            while rows:
                run = []
                used = 20 * scale
                while rows:
                    size = measure(rows[0], rows[0] is primary) + (
                        16 * scale if run else 0
                    )
                    if run and x + used + size > right:
                        break
                    used += size
                    run.append(rows.pop(0))
                rect(x, base, used, height, panel, menu)
                at = x + 10 * scale
                for item in run:
                    w = measure(item, item is primary)
                    if item is primary:
                        focus(item, base)
                        if len(run) > 1:
                            rect(
                                at + w + 8 * scale,
                                base + 6 * scale,
                                scale,
                                20 * scale,
                                line,
                            )
                    else:
                        draw_row(at, base + 11 * scale, item, at + w)
                    at += w + 16 * scale
                base += height + 3 * scale
            if op.comparing:
                return
            if op.help_open and base < y + 2 * height:
                head = heading(op)
                rect(x, base, width(head) + 20 * scale, 25 * scale, panel, menu)
                label(x + 10 * scale, base + 8 * scale, head)
                base += 28 * scale
        else:
            *tools, grip = strip(op, context)
            for i, item in enumerate(tools):
                if i == len(tools) - 1 or tools[i + 1].y != item.y:
                    rect(x, item.y, item.x + item.w - x, height, panel, menu)
            for item in tools:
                key, name, left, bottom, w, h = item
                if key == "+":
                    rect(left - 3 * scale, bottom + 6 * scale, scale, 20 * scale, line)
                active = key == "?" and op.help_open
                if active or op.hot_key == key:
                    rect(
                        left + scale,
                        bottom + scale,
                        w - 2 * scale,
                        h - 2 * scale,
                        button.inner_sel if active else hover,
                        button,
                    )
                cap(left + 7 * scale, bottom + 11 * scale, key, not active and op.hot_key == key)
                label(left + 12 * scale + cap_width(key), bottom + 11 * scale, name, button.text_sel if active else ink)
            base = grip.y
            head = heading(op)
            available = right - x - grip.w - 13 * scale
            lines = wrap(head, available)
            caption_width = max(map(width, lines)) + grip.w + 13 * scale
            extra = (len(lines) - 1) * 16 * scale
            rect(x, base, caption_width, grip.h + extra, panel, menu)
            if op.hot_key == "G":
                rect(
                    x + scale,
                    base + scale,
                    grip.w - 2 * scale,
                    grip.h - 2 * scale,
                    hover,
                    button,
                )
            # Four directional arrows, independent of font glyph support.
            center = (x + grip.w / 2, base + grip.h / 2)
            icon = []
            for u, v in ((1, 0), (0, 1), (-1, 0), (0, -1)):
                for a, b in ((0, 0), (7, 0), (7, 0), (4, 3), (7, 0), (4, -3)):
                    icon.append(
                        (
                            center[0] + (a * u - b * v) * scale,
                            center[1] + (a * v + b * u) * scale,
                        )
                    )
            shader.uniform_float(
                "color", (*ink, 1)
            )
            batch_for_shader(shader, "LINES", {"pos": icon}).draw(shader)
            name = title(op.s.guide)
            for i, text in enumerate(lines):
                top = base + extra + (8 - 16 * i) * scale
                left = x + grip.w
                if not i and text.startswith(name + " "):
                    label(left, top, name, ink)
                    left += width(name)
                    text = text[len(name):]
                label(left, top, text)
            beside = x + caption_width + 5 * scale
            base += grip.h + extra + 3 * scale

        # Leave the reference in place when the heading wraps or the
        # adjustment readout replaces the strip.
        if op.help_open:
            grip = list(strip(op, context))[-1]
            caption = 19 if right - x < 580 * scale else 3
            base = max(base, grip.y + grip.h + caption * scale)

        if note := feedback(op):
            # Never move the buttons or hide the active adjustment. Wrap
            # longer guidance above the strip on narrow or split views.
            if op.notice:
                opacity = min(1., max(0., (op.notice_until - time.monotonic()) / .25))
            w = measure(note) + 14 * scale
            left, bottom = x, base
            if beside is not None and beside + w <= right and not op.help_open:
                left, bottom = beside, grip.y
            gap = cap_width(note.key) + 6 * scale if note.key else 0
            lines = wrap(note.label, right - left - gap - 16 * scale)
            h = (25 + 16 * (len(lines) - 1)) * scale
            rect(left, bottom, min(w, right - left), h, panel, menu)
            if note.value:
                draw_row(left + 7 * scale, bottom + 8 * scale, note, left + w - 7 * scale)
            else:
                top = bottom + h - 17 * scale
                if note.key:
                    cap(left + 7 * scale, top, note.key, True)
                for i, text in enumerate(lines):
                    label(left + gap + 7 * scale, top - i * 16 * scale, text, ink if note.key else accent)
            base = max(base, bottom + h + 3 * scale)
            opacity = 1.

        if not op.help_open:
            return
        columns = shortcuts(op)
        base += 3 * scale

        # Align descriptions within each group and values to the right
        # edge. Measure Blender's font, including the user's UI scaling.
        def group_width(group):
            _, items = group
            key = max(cap_width(item.key) for item in items)
            return key + max(measure(item) - cap_width(item.key) for item in items)

        groups = [group for col in columns for group in col]
        sizes = {group[0]: max(200 * scale, group_width(group)) + 36 * scale for group in groups}

        def fit(layout):
            w = sum(max(sizes[name] for name, _ in col) for col in layout)
            h = max(sum(30 + 24 * len(items) for _, items in col) for col in layout) + 19
            space = region.height - base - 38 * scale
            return max(0.1, min(1, (right - x) / w, space / (h * scale))), h

        # Keep the authored grouping on wide screens. On a narrow view
        # try every break between groups, preserving the reading order.
        factor, h = fit(columns)
        if factor < 1:
            layouts = [(groups[:i], groups[i:]) for i in range(1, len(groups))]
            for layout in [*layouts, (groups,)]:
                candidate, candidate_height = fit(layout)
                if candidate > factor:
                    columns, factor, h = layout, candidate, candidate_height
        scale *= factor
        blf.size(0, 12 * scale)
        widths = [
            max(200 * scale, *(group_width(group) for group in col)) + 32 * scale
            for col in columns
        ]
        op.help_rows = []
        op.help_bounds = Button("panel", "", x, base, sum(widths), h * scale)
        rect(x, base, sum(widths), h * scale, panel, menu)
        left = x
        for col, w in zip(columns, widths):
            if left != x:
                rect(left, base + 14 * scale, scale, (h - 28) * scale, line)
            bottom = base + (h - 4) * scale
            for name, items in col:
                bottom -= 21 * scale
                blf.size(0, 11 * scale)
                label(left + 12 * scale, bottom, name.upper(), heading_ink)
                blf.size(0, 12 * scale)
                gap = max(cap_width(item.key) for item in items) + 8 * scale
                for item in items:
                    bottom -= 24 * scale
                    row = Button(
                        item.key,
                        item.label,
                        left + 6 * scale,
                        bottom - 7 * scale,
                        w - 12 * scale,
                        23 * scale,
                    )
                    op.help_rows.append(row)
                    highlight = item == primary or item.key == op.help_target
                    if highlight:
                        rect(
                            row.x,
                            row.y,
                            row.w,
                            row.h,
                            item_style.inner_sel,
                            item_style,
                        )
                    draw_row(
                        left + 12 * scale, bottom, item, left + w - 12 * scale, gap,
                        item_style.text_sel if highlight else ink,
                    )
                bottom -= 9 * scale
            left += w
    finally:
        gpu.state.blend_set(blend)
