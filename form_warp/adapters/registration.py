# SPDX-License-Identifier: GPL-3.0-or-later

"""Blender entry points and Mesh menu."""
import bpy

from . import host, preferences
from .controller import FormWarp


class MESH_OT_form_warp(host.WarpOperator, bpy.types.Operator):
    controller = FormWarp
    bl_idname = "mesh.form_warp"
    bl_label = preferences.LAUNCH[bl_idname]
    bl_description = "Select a path or tube for a Curve, or an open patch of faces for a Sheet"


class MESH_OT_form_warp_with_cage(host.WarpOperator, bpy.types.Operator):
    controller = FormWarp
    bl_idname = "mesh.form_warp_with_cage"
    bl_label = preferences.LAUNCH[bl_idname]
    bl_description = "Shape one volume or separate pieces of the active mesh with a fitted or box cage"
    start_cage = True


def menu(self, context):
    self.layout.operator(MESH_OT_form_warp.bl_idname)
    self.layout.operator(MESH_OT_form_warp_with_cage.bl_idname)


CLASSES = (preferences.FORMWARP_PG_shortcut, preferences.FORMWARP_Preferences,
           preferences.PREFERENCES_OT_form_warp_shortcut, preferences.PREFERENCES_OT_form_warp_reset,
           MESH_OT_form_warp, MESH_OT_form_warp_with_cage)
_releases = []


def register():
    if _releases:
        unregister()
    try:
        # Install file guards first so they outlive the last active edit.
        _releases.append(host.unregister)
        host.register()
        for cls in CLASSES:
            bpy.utils.register_class(cls)
            _releases.append(lambda cls=cls: bpy.utils.unregister_class(cls))
        preferences.register_launchers(_releases)
        bpy.types.VIEW3D_MT_edit_mesh.append(menu)
        _releases.append(lambda: bpy.types.VIEW3D_MT_edit_mesh.remove(menu))
    except BaseException as primary:
        try:
            unregister()
        except Exception as error:
            primary.add_note(f"Form Warp registration cleanup failed: {error!r}")
        raise


def unregister():
    # Drain the live edit before Blender frees the operator's RNA. A failed
    # release stays owned and can be retried before the next enable or reload.
    host.cancel_active()
    while _releases:
        _releases[-1]()
        _releases.pop()
