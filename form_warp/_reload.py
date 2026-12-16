# SPDX-License-Identifier: GPL-3.0-or-later

"""Refresh the installed package in dependency order after Blender unregisters it."""

from importlib import reload
import sys


MODULES = (
    "adapters",
    "core.section_turn",
    "core.cage_lining",
    "core",
    "core.mesh_graph",
    "core.cage_sweep",
    "core.splines",
    "core.cage_profile",
    "core.graph_solve",
    "core.curve_fit",
    "core.falloff",
    "core.sheet_fit",
    "core.cage_fork",
    "core.cage_relax",
    "core.cage_surface",
    "core.span_handles",
    "core.cage_fan",
    "core.cage_tree",
    "core.cage_handles",
    "core.curve_handles",
    "core.sheet_handles",
    "core.cage_candidates",
    "core.influence",
    "adapters.preferences",
    "adapters.overlay",
    "core.guide_transfer",
    "core.history",
    "core.guide_refit",
    "core.session",
    "adapters.edit_mesh",
    "adapters.host",
    "adapters.controller",
    "adapters.registration",
)


def reload_modules(package):
    registration = sys.modules.get(package + ".adapters.registration")
    if registration is not None:
        registration.unregister()
    for name in MODULES:
        module = sys.modules.get(package + "." + name)
        if module is not None:
            reload(module)
