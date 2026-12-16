# SPDX-License-Identifier: GPL-3.0-or-later

"""Shared Blender entry, file boundaries and release of one live Warp."""

from functools import partial
from weakref import ref

import bpy
from bpy.app.handlers import persistent

from .edit_mesh import SourceChanged


active = None


class OverlayToggle:
    """Temporary override in the initiating 3D view, including across saves."""

    def __init__(self, context):
        self.screen = context.screen
        self.space = context.space_data.as_pointer()
        self.original = context.space_data.overlay.show_overlays

    def _set(self, visible):
        # The area can change editor type or disappear before teardown.
        # Find even an inactive space without keeping a stale RNA overlay.
        for area in self.screen.areas:
            for space in area.spaces:
                if space.type == "VIEW_3D" and space.as_pointer() == self.space:
                    space.overlay.show_overlays = visible
                    area.tag_redraw()
                    return

    def restore(self):
        self._set(self.original)

    def apply(self):
        self._set(not self.original)


class WarpOperator:
    """Blender owns the operator. The edit and its cleanup outlive its RNA."""
    bl_options = {"REGISTER", "UNDO"}
    start_cage = False

    @classmethod
    def poll(cls, context):
        if active is not None:
            cls.poll_message_set("Finish the current Form Warp first")
            return False
        return context.mode == "EDIT_MESH" and context.area is not None and context.area.type == "VIEW_3D"

    def invoke(self, context, event):
        global active
        _retry_cleanup()
        try:
            edit = self.controller(context, self.start_cage, self.report)
        except ValueError as error:
            self.report({"WARNING"}, str(error))
            return {"CANCELLED"}
        active = edit
        self._edit = ref(edit)
        try:
            edit.start()
            if not context.window_manager.modal_handler_add(self):
                raise RuntimeError("Could not start the Form Warp modal handler")
        except BaseException as error:
            _abort(error)
            raise
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        edit = self._edit()
        if edit is None or edit is not active:
            return {"CANCELLED"}
        try:
            if edit.mesh.saves:
                return {"RUNNING_MODAL"}
            if context.edit_object != edit.obj or edit.obj.matrix_world != edit.source_matrix:
                raise SourceChanged("The object or transform changed")
            if (context.area is None or context.area.type != "VIEW_3D" or context.region is None
                    or context.region.as_pointer() != edit.hover_region):
                raise SourceChanged("The original viewport is no longer available")
            edit.mesh.check_source()
            result = edit.route(context, event)
            if edit.mode != "reach":
                edit.reach_preview = None
            if result == {"FINISHED"}:
                edit.mesh.apply()
                report = edit.report
                try:
                    _close(keep=True)
                except Exception as error:
                    # The mesh is committed. Preserve the native Undo step.
                    report({"WARNING"}, f"Applied Form Warp. Cleanup will be retried: {error}")
            elif result == {"CANCELLED"}:
                _close()
            return result
        except SourceChanged as error:
            self.report({"WARNING"}, f"{error}. Cancelling Form Warp")
            _close()
            return {"CANCELLED"}
        except BaseException as error:
            _abort(error)
            raise

    def cancel(self, context):
        if active is not None and hasattr(self, "_edit") and self._edit() is active:
            _close()


# A failed release must stay reachable independently of Blender's operator.
# A later invocation or disable retries only the outstanding work.
_pending = []


def _close(keep=False):
    global active
    edit, active = active, None
    if not keep:
        _pending.append(edit.mesh.cancel)
    if edit.overlays is not None:
        _pending.append(edit.overlays.restore)
    if edit.hover_timer is not None:
        _pending.append(partial(edit.wm.event_timer_remove, edit.hover_timer))
    for handle in edit.handles:
        _pending.append(partial(bpy.types.SpaceView3D.draw_handler_remove, handle, "WINDOW"))
    edit.handles.clear()
    edit.history = edit.reach_preview = edit.report = None
    _retry_cleanup()


def _abort(primary):
    if active is None:
        return
    try:
        _close()
    except Exception as error:
        primary.add_note(f"Form Warp also failed to clean up: {error!r}")


def _retry_cleanup():
    failures = []
    for release in tuple(_pending):
        try:
            release()
        except ReferenceError as error:
            # A file load or native Undo can destroy the resource itself.
            _pending.remove(release)
            failures.append(error)
        except Exception as error:
            failures.append(error)
        else:
            _pending.remove(release)
    if failures:
        raise ExceptionGroup("Form Warp cleanup failed", failures)


@persistent
def _before_save(*_):
    _retry_cleanup()
    if active is not None:
        try:
            if active.overlays is not None:
                active.overlays.restore()
            active.mesh.withdraw()
        except SourceChanged:
            _close()
        except Exception as error:
            _abort(error)
            raise


@persistent
def _after_save(*_):
    if active is not None:
        try:
            active.mesh.resume()
            if active.overlays is not None and not active.mesh.saves:
                active.overlays.apply()
        except Exception as error:
            _abort(error)
            raise


@persistent
def cancel_active(*_):
    if active is not None:
        _close()
    _retry_cleanup()


_HANDLERS = (
    ("save_pre", _before_save),
    ("save_post", _after_save),
    ("save_post_fail", _after_save),
    ("undo_pre", cancel_active),
    ("redo_pre", cancel_active),
    ("load_pre", cancel_active),
    ("exit_pre", cancel_active),
)


def register():
    for name, callback in _HANDLERS:
        handlers = getattr(bpy.app.handlers, name, None)
        if handlers is not None:
            handlers.append(callback)


def unregister():
    cancel_active()
    for name, callback in _HANDLERS:
        handlers = getattr(bpy.app.handlers, name, ())
        if callback in handlers:
            handlers.remove(callback)
