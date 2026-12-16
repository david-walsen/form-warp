# SPDX-License-Identifier: GPL-3.0-or-later

"""Form Warp extension. Geometry is importable without Blender."""

from . import _reload

if "_initialized" in locals():
    from importlib import reload
    reload(_reload).reload_modules(__name__)
_initialized = True


def register():
    from .adapters import registration
    registration.register()


def unregister():
    from .adapters import registration
    registration.unregister()
