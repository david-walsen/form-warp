"""Dispatch only after a real window and VIEW_3D timer become available."""
import os
import json
from pathlib import Path
import runpy
import time
import traceback
import bpy

started = time.monotonic()

def start():
    phase = 'viewport startup'
    try:
        window = bpy.context.window
        if window is None or not any(a.type == 'VIEW_3D' for a in window.screen.areas):
            if time.monotonic() - started > 10:
                raise RuntimeError('No Blender viewport became ready within 10 seconds')
            return .1
        bpy.context.preferences.filepaths.use_auto_save_temporary_files = False
        bpy.context.preferences.system.use_online_access = False
        phase = 'journey dispatch'
        runpy.run_path(os.environ['FORM_WARP_RUNNER_TARGET'], run_name='__main__')
    except BaseException:
        Path(os.environ['FORM_WARP_RESULT']).write_text(json.dumps(
            {'passed': False, 'script': Path(os.environ['FORM_WARP_RUNNER_TARGET']).name,
             'phase': phase, 'failure_kind': 'bootstrap', 'error': traceback.format_exc()}))
        bpy.ops.wm.quit_blender()

bpy.app.timers.register(start, first_interval=.5)
