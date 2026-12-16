"""Structural checks in check.py fail on the mistakes they are for."""
from pathlib import Path
import tempfile
import textwrap
import unittest

import check


def package(case, files):
    """A throwaway ``form_warp`` package holding ``files``, a map of relative path to source."""
    root = Path(case.enterContext(tempfile.TemporaryDirectory())) / 'form_warp'
    for name, source in {'__init__.py': '', 'core/__init__.py': '', 'adapters/__init__.py': '',
                         **files}.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(source))
    return root


def lines(errors):
    return sorted(int(error.split(':')[1]) for error in errors)


class BlenderBoundary(unittest.TestCase):
    def test_every_route_from_core_to_blender_is_reported(self):
        root = package(self, {'core/leak.py': '''\
            import importlib
            import sys
            from ..adapters import viewport
            from .. import adapters
            from form_warp.adapters.viewport import Controls
            importlib.import_module('bpy')
            __import__('bmesh')
            sys.modules['gpu']
            sys.modules.get('mathutils')
            import bpy
            from bpy_extras import view3d_utils
            '''})
        self.assertEqual(lines(check.check_blender_boundary(root)), list(range(3, 12)))

    def test_relative_routes_resolve_from_the_importing_package(self):
        root = package(self, {
            'core/__init__.py': 'from ..adapters import viewport\n',
            'core/sub/__init__.py': 'from ...adapters import viewport\n',
            'core/sub/leaf.py': "import importlib\nimportlib.import_module('...adapters.viewport', __package__)\n",
            'core/sub/fine.py': "import importlib\nimportlib.import_module('..state', __package__)\n",
            # More dots than packages: Python raises ImportError, so nothing is reached.
            'core/sub/beyond.py': 'from ......adapters import viewport\n'})
        self.assertEqual(sorted(error.split(':')[0] for error in check.check_blender_boundary(root)),
                         ['form_warp/core/__init__.py', 'form_warp/core/sub/__init__.py',
                          'form_warp/core/sub/leaf.py'])

    def test_core_imports_and_registration_delegating_to_adapters_pass(self):
        root = package(self, {
            'core/fine.py': '''\
                import importlib
                import sys
                from .state import Vertex
                from ..core import state
                from . import state as again
                importlib.import_module('json')
                sys.modules.get('form_warp.core.state')
                ''',
            '__init__.py': '''\
                def register():
                    from .adapters.preferences import register
                    register()
                ''',
            'adapters/viewport.py': 'import bpy\n'})
        self.assertEqual(check.check_blender_boundary(root), [])


class ReloadOrder(unittest.TestCase):
    def test_import_time_dependencies_must_reload_first(self):
        root = package(self, {
            'core/view.py': 'from form_warp.core import state\n',
            'core/state.py': 'from . import geometry\n',
            'core/geometry.py': '',
            '_reload.py': "MODULES = ('core', 'adapters', 'core.view', 'core.state', 'core.geometry')",
        })
        errors = check.check_reload_order(root)
        self.assertEqual(len(errors), 2)
        self.assertTrue(any("'core.view' before its provider 'core.state'" in error for error in errors))
        self.assertTrue(any("'core.state' before its provider 'core.geometry'" in error for error in errors))


if __name__ == '__main__':
    unittest.main()
