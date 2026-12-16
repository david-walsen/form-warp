# SPDX-License-Identifier: GPL-3.0-or-later

"""Blender owns the launch keymaps. Guide commands live only inside a warp."""

from functools import partial
from typing import NamedTuple

import bpy
from bpy.props import (
    BoolProperty,
    CollectionProperty,
    EnumProperty,
    FloatVectorProperty,
    StringProperty,
)


PACKAGE = __package__.rsplit(".", 1)[0]
LAUNCH = {
    "mesh.form_warp": "Form Warp",
    "mesh.form_warp_with_cage": "Form Warp Cage",
}

# The default chord also identifies the command on the strip. Commands
# sharing a chord in mutually exclusive guides can be rebound independently.
SHARED = {
    "V": "Switch guide",
    "Shift+F": "Refit / Restore",
    "Ctrl+R": "Preview cuts",
    "F": "Reach",
    "X": "Remove handle / Toggle cut",
}
SURFACE = {
    "W": "Try Curve / Sheet",
    "C": "Conform",
    "D": "Detail",
    "E": "Hold ends / rim",
    "B": "Crown",
    "L": "Relax",
    "Ctrl+T": "Twist",
    "Alt+S": "Thickness",
    "M": "Curve motion",
    "K": "Place Sheet corners",
}
CAGE = {
    "Q": "Switch layout",
    "B": "Balance",
    "Alt+L": "Relax",
    "P": "Protect border",
    "L": "Protect loop",
    "E": "Protection fade",
    "Alt+P": "Clear protection",
    "T": "Lining",
}
GROUPS = {"Shared": SHARED, "Curve & Sheet": SURFACE, "Cage": CAGE}
RESERVED = {"A", "Alt+A", "G", "R", "S", "H", "Ctrl+Z", "Ctrl+Shift+Z", "Alt+Shift+Z"}


class Colors(NamedTuple):
    guide: tuple = (0.83, 0.88, 0.94)
    selected: tuple = (1.0, 0.65, 0.21)
    hover: tuple = (1.0, 1.0, 1.0)
    influence: tuple = (1.0, 0.74, 0.34)
    protection: tuple = (0.33, 0.77, 1.0)
    preview: tuple = (0.08, 0.81, 1.0)


DEFAULTS = Colors()


def settings(context):
    addon = context.preferences.addons.get(PACKAGE)
    return addon.preferences if addon else None


def colors(context):
    prefs = settings(context)
    if not prefs:
        return DEFAULTS
    return Colors(*(tuple(getattr(prefs, name)) for name in Colors._fields))


def redraw(_self, context):
    for window in context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == "VIEW_3D":
                area.tag_redraw()


def color(key, label):
    return FloatVectorProperty(
        name=label,
        subtype="COLOR_GAMMA",
        size=3,
        min=0.0,
        max=1.0,
        default=getattr(DEFAULTS, key),
        update=redraw,
    )


def register_launchers(releases):
    config = bpy.context.window_manager.keyconfigs.addon
    if config is not None:
        mesh = config.keymaps.new(name="Mesh", space_type="EMPTY")
        for operator in LAUNCH:
            item = mesh.keymap_items.new(operator, "NONE", "PRESS")
            releases.append(partial(mesh.keymap_items.remove, item))


def chord(event):
    return (
        "Ctrl+" * event.ctrl + "Alt+" * event.alt + "Shift+" * event.shift + event.type
    )


def bindings(context, cage):
    prefs = settings(context)
    if not prefs or not prefs.overrides:
        return {}
    group = "Cage" if cage else "Curve & Sheet"
    return {
        item.default: item.shortcut
        for item in prefs.overrides
        if item.group in {"Shared", group}
    }


class FORMWARP_PG_shortcut(bpy.types.PropertyGroup):
    group: StringProperty()
    default: StringProperty()
    shortcut: StringProperty()


class PREFERENCES_OT_form_warp_shortcut(bpy.types.Operator):
    bl_idname = "preferences.form_warp_shortcut"
    bl_label = "Change Form Warp Shortcut"
    bl_options = {"INTERNAL"}

    group: StringProperty(options={"SKIP_SAVE"})
    default: StringProperty(options={"SKIP_SAVE"})
    restore: BoolProperty(options={"SKIP_SAVE"})

    @classmethod
    def description(cls, context, properties):
        if properties.restore:
            return f"Restore {properties.default}"
        return "Press a letter with optional Ctrl, Alt or Shift. Esc cancels"

    def invoke(self, context, event):
        if not settings(context) or self.default not in GROUPS.get(self.group, {}):
            return {"CANCELLED"}
        if self.restore:
            return self.assign(context, self.default)
        if not context.window_manager.modal_handler_add(self):
            return {"CANCELLED"}
        settings(context).listening = self.default
        context.area.tag_redraw()
        return {"RUNNING_MODAL"}

    def cancel(self, context):
        if prefs := settings(context):
            prefs.listening = ""
        if context.area:
            context.area.tag_redraw()

    def modal(self, context, event):
        if event.type != "WINDOW_DEACTIVATE" and (
            event.value != "PRESS"
            or event.type.startswith(("LEFT_", "RIGHT_"))
            or event.type == "OSKEY"
        ):
            return {"RUNNING_MODAL"}
        self.cancel(context)
        if not settings(context) or event.type in {
            "ESC",
            "WINDOW_DEACTIVATE",
            "RIGHTMOUSE",
            "LEFTMOUSE",
        }:
            return {"CANCELLED"}
        key = chord(event)
        if len(event.type) != 1 or not event.type.isalpha() or event.oskey:
            self.report({"WARNING"}, "Use a letter with optional Ctrl, Alt or Shift")
            return {"CANCELLED"}
        if key in RESERVED or (
            self.group == "Cage" and self.default == "B" and event.type in "XYZ"
        ):
            self.report(
                {"WARNING"}, "Form Warp reserves this shortcut for standard controls"
            )
            return {"CANCELLED"}
        return self.assign(context, key)

    def assign(self, context, key):
        prefs = settings(context)
        for cage in (False, True):
            actions = CAGE if cage else SURFACE
            if GROUPS[self.group] not in (SHARED, actions):
                continue
            custom = bindings(context, cage)
            for default, label in (SHARED | actions).items():
                if default != self.default and custom.get(default, default) == key:
                    self.report({"WARNING"}, f"{key} is already used for {label}")
                    return {"CANCELLED"}
        for i, item in enumerate(prefs.overrides):
            if (item.group, item.default) == (self.group, self.default):
                prefs.overrides.remove(i)
                break
        if key != self.default:
            item = prefs.overrides.add()
            item.group, item.default, item.shortcut = self.group, self.default, key
        context.preferences.is_dirty = True
        redraw(self, context)
        return {"FINISHED"}


class PREFERENCES_OT_form_warp_reset(bpy.types.Operator):
    bl_idname = "preferences.form_warp_reset"
    bl_label = "Restore Form Warp Defaults"
    bl_options = {"INTERNAL"}

    def execute(self, context):
        prefs = settings(context)
        if not prefs:
            return {"CANCELLED"}
        if prefs.tab == "COLORS":
            for name in Colors._fields:
                prefs.property_unset(name)
        else:
            prefs.overrides.clear()
        context.preferences.is_dirty = True
        redraw(self, context)
        return {"FINISHED"}


def launchers(layout, context):
    mesh = context.window_manager.keyconfigs.user.keymaps.get("Mesh")
    if not mesh:
        return
    layout.label(text="Start in Mesh Edit Mode · Click a field to assign a shortcut")
    items = [item for item in mesh.keymap_items if item.idname in LAUNCH]
    for item in sorted(items, key=lambda item: LAUNCH[item.idname]):
        row = layout.row(align=True)
        row.context_pointer_set("keymap", mesh)
        row.label(text=LAUNCH[item.idname])
        row.prop(item, "active", text="")
        row.prop(item, "type", text="", full_event=True)
        if item.is_user_modified and not item.is_user_defined:
            row.operator(
                "preferences.keyitem_restore", text="", icon="BACK"
            ).item_id = item.id
        else:
            row.label(text="", icon="BLANK1")
        if item.active and item.type != "NONE":
            for other in mesh.keymap_items:
                if other.id != item.id and other.active and item.compare(other):
                    layout.label(
                        text=f"Also used by {other.name} in Mesh Edit Mode",
                        icon="ERROR",
                    )
                    break


class FORMWARP_Preferences(bpy.types.AddonPreferences):
    bl_idname = PACKAGE

    tab: EnumProperty(
        items=(("KEYS", "Shortcuts", ""), ("COLORS", "Colors", "")),
        options={"SKIP_SAVE"},
    )
    group: EnumProperty(items=tuple((k, k, "") for k in GROUPS), options={"SKIP_SAVE"})
    overrides: CollectionProperty(type=FORMWARP_PG_shortcut)
    listening: StringProperty(options={"SKIP_SAVE"})
    guide: color("guide", "Guides and handles")
    selected: color("selected", "Selection and cuts")
    hover: color("hover", "Hover")
    influence: color("influence", "Influence and reach")
    protection: color("protection", "Protection and hold")
    preview: color("preview", "Dissolve and surface handles")

    def draw(self, context):
        layout = self.layout
        layout.row().prop(self, "tab", expand=True)
        if self.tab == "COLORS":
            col = layout.column()
            col.use_property_split = True
            col.use_property_decorate = False
            for name in Colors._fields:
                col.prop(self, name)
            layout.label(
                text="Buttons and axes follow your Blender theme.", icon="INFO"
            )
            layout.operator(
                "preferences.form_warp_reset", text="Restore Colors", icon="LOOP_BACK"
            )
            return
        launchers(layout, context)
        layout.separator()
        layout.label(text="While Warping")
        layout.row().prop(self, "group", expand=True)
        keys = bindings(context, self.group == "Cage")
        for default, label in GROUPS[self.group].items():
            row = layout.row(align=True)
            row.label(text=label)
            active = self.listening == default
            text = "Press a key…" if active else keys.get(default, default)
            op = row.operator(
                "preferences.form_warp_shortcut", text=text, depress=active
            )
            op.group, op.default = self.group, default
            if default in keys:
                op = row.operator(
                    "preferences.form_warp_shortcut", text="", icon="BACK"
                )
                op.group, op.default, op.restore = self.group, default, True
            else:
                row.label(text="", icon="BLANK1")
        layout.operator(
            "preferences.form_warp_reset",
            text="Restore All Warp Actions",
            icon="LOOP_BACK",
        )
