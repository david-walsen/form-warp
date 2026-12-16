"""Fast local gate: pure tests, lint, the Blender boundary and the reload order.

Run it from any checkout or worktree through the pinned environment:

    tests/gate.sh            # every commit
    tests/gate.sh --types    # also the type ratchet; the pre-push hook runs this

Exits non-zero when any check fails. Needs no Blender.
"""
from __future__ import annotations

import ast
import difflib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from package_check import audit

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / 'form_warp'
# Host-bound modules that ship only inside Blender; only adapters/ may import them.
BLENDER_MODULES = frozenset({
    'bpy', 'bmesh', 'mathutils', 'gpu', 'blf', 'bpy_extras', 'gpu_extras', 'rna_keymap_ui',
    'bl_math', 'idprop', 'addon_utils', 'bl_ui', 'bl_operators', 'bl_keymap_utils', 'bpy_types',
    'bgl', 'aud', 'freestyle', 'imbuf', '_bpy',
})
# The package root reloads itself through Blender; _reload drives the pass.
RELOAD_EXEMPT = frozenset({'', '_reload'})
# Pyright runs on the Blender-free code. The baseline holds each known error
# (rule and message) with how often it occurs; the ratchet fails on any error
# beyond that and never lets a count be raised or an error added here.
TYPED = str((PACKAGE / 'core').relative_to(ROOT))
TYPES_BASELINE = ROOT / 'tests' / 'typecheck-baseline.json'


def run_unit_tests() -> list[str]:
    result = subprocess.run(
        (sys.executable, '-B', '-m', 'unittest', 'discover', '-s', 'tests'),
        cwd=ROOT)
    return [] if result.returncode == 0 else ['unit tests failed']


def check_form_warp() -> list[str]:
    """Run each geometry study with independent deterministic fixtures."""
    failures = []
    for suite in ('span_probe', 'attachment_probe', 'cage_probe', 'cage_candidate_probe', 'symmetry_probe'):
        result = subprocess.run(
            (sys.executable, '-B', '-m', f'tests.warp.{suite}'),
            cwd=ROOT, env={**os.environ, 'OPENBLAS_NUM_THREADS': '1'},
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if result.returncode:
            failures.append(f'{suite} failed\n{result.stdout}')
    return failures


def _tool(name: str) -> str | None:
    sibling = Path(sys.executable).parent / name
    return str(sibling) if sibling.is_file() else shutil.which(name)


def run_lint() -> list[str]:
    ruff = _tool('ruff')
    if ruff is None:
        return ['ruff not found; run this through tests/gate.sh']
    result = subprocess.run((ruff, 'check', '--quiet', '.'), cwd=ROOT)
    return [] if result.returncode == 0 else ['ruff reported findings']


def _parse(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding='utf-8'), filename=str(path))


def _imported_module(path: Path, package: Path, node: ast.ImportFrom) -> str:
    """The absolute dotted module an ``import from`` names, relative ones resolved."""
    if not node.level:
        return node.module or ''
    return _resolved('.' * node.level + (node.module or ''), path, package)


def _resolved(name: str, path: Path, package: Path) -> str:
    """``name`` as an absolute dotted module, a relative one taken from ``path``'s package."""
    level = len(name) - len(name.lstrip('.'))
    if not level:
        return name
    # The package a module in ``path`` belongs to; an __init__.py is its own package.
    parts = [package.name, *path.relative_to(package).parent.parts]
    if level > len(parts):
        return name  # Beyond the top package: Python refuses it, so it reaches nothing.
    parts = parts[:len(parts) - level + 1]
    return '.'.join(parts + ([name[level:]] if name[level:] else []))


def _named_module(node: ast.AST) -> str | None:
    """A module named by string to importlib.import_module, __import__ or sys.modules."""
    if isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant) \
            and isinstance(node.args[0].value, str):
        function = node.func
        name = function.attr if isinstance(function, ast.Attribute) else getattr(function, 'id', '')
        if name in {'import_module', '__import__'}:
            return node.args[0].value
        if name == 'get' and isinstance(function, ast.Attribute) \
                and isinstance(function.value, ast.Attribute) and function.value.attr == 'modules':
            return node.args[0].value
    if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Attribute) \
            and node.value.attr == 'modules' and isinstance(node.slice, ast.Constant) \
            and isinstance(node.slice.value, str):
        return node.slice.value
    return None


def check_blender_boundary(package: Path = PACKAGE) -> list[str]:
    """Only form_warp/adapters/ may import Blender; registration delegates to it.

    Core must not reach Blender through the adapters either, by absolute or
    relative import. Names handed to importlib, ``__import__`` or ``sys.modules``
    count as imports.
    """
    adapters = package / 'adapters'
    adapters_module = f'{package.name}.adapters'
    errors = []
    for path in sorted(package.rglob('*.py')):
        if path.is_relative_to(adapters):
            continue
        in_core = path.is_relative_to(package / 'core')
        for node in ast.walk(_parse(path)):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                module = _imported_module(path, package, node)
                names = [module]
                if module == package.name:
                    names += [f'{module}.{alias.name}' for alias in node.names]
            elif (named := _named_module(node)) is not None:
                # import_module('..adapters.x', __package__) is relative to this module's package.
                names = [_resolved(named, path, package)]
            else:
                continue
            for name in names:
                if name.split('.')[0] in BLENDER_MODULES:
                    errors.append(f'{path.relative_to(package.parent)}:{node.lineno}: imports {name} outside adapters/')
                elif in_core and (name == adapters_module or name.startswith(adapters_module + '.')):
                    errors.append(f'{path.relative_to(package.parent)}:{node.lineno}: core imports {name}, '
                                  'which reaches Blender; adapters depend on core, not the reverse')
    return errors


EVENT_TYPES = ROOT / 'tests' / 'blender_event_types.txt'


def blender_event_types(path: Path = EVENT_TYPES) -> list[str]:
    """Blender's event type names, in Blender's order, from the checked-in list."""
    return [line.strip() for line in path.read_text().splitlines()
            if line.strip() and not line.startswith('#')]


def _event_strings(node: ast.AST):
    """The string literals an event-name expression holds: a dictionary's keys, not its values."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        yield node
    elif isinstance(node, ast.Dict):
        for key in node.keys:
            if key is not None:
                yield from _event_strings(key)
    elif isinstance(node, (ast.Set, ast.List, ast.Tuple)):
        for item in node.elts:
            yield from _event_strings(item)
    elif isinstance(node, ast.BinOp):
        yield from _event_strings(node.left)
        yield from _event_strings(node.right)
    elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in {'set', 'frozenset'}:
        for argument in node.args:
            yield from _event_strings(argument)


def _is_event_type(node: ast.AST) -> bool:
    return (isinstance(node, ast.Attribute) and node.attr == 'type'
            and isinstance(node.value, ast.Name) and node.value.id == 'event'
            or isinstance(node, ast.Name) and node.id == 'kind')


def _event_name_literals(tree: ast.AST):
    """Strings a module uses as event types: navigation, comparisons with
    event.type or its alias kind, lookup tables and keymap items."""
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(isinstance(target, ast.Name) and target.id == 'NAVIGATE'
                   for target in targets):
                yield from _event_strings(node.value)
        elif isinstance(node, ast.Compare):
            operands = [node.left, *node.comparators]
            if any(_is_event_type(operand) for operand in operands):
                for operand in operands:
                    # Membership in a string such as "XYZ" tests individual letters.
                    if isinstance(operand, ast.Constant) and any(
                            isinstance(op, (ast.In, ast.NotIn)) for op in node.ops):
                        continue
                    yield from _event_strings(operand)
        elif isinstance(node, ast.Subscript) and _is_event_type(node.slice):
            yield from _event_strings(node.value)  # {"X": 0, ...}[event.type]
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == 'get'
              and node.args and _is_event_type(node.args[0])):
            yield from _event_strings(node.func.value)  # {...}.get(event.type)
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == 'new'
              and isinstance(node.func.value, ast.Attribute) and node.func.value.attr == 'keymap_items'):
            event = node.args[1:2] + [k.value for k in node.keywords if k.arg == 'type']
            for argument in event:
                yield from _event_strings(argument)


def check_event_type_names() -> list[str]:
    """Check literal event names against a snapshot of Blender's event enum."""
    if not EVENT_TYPES.is_file():
        return [f'{EVENT_TYPES.relative_to(ROOT)} is missing; restore it from the main branch']
    known = set(blender_event_types())

    def unknown(where: str, name: str) -> str:
        guess = difflib.get_close_matches(name, known, n=1)
        return (f'{where}: {name!r} is not a Blender event type ({EVENT_TYPES.relative_to(ROOT)})'
                + (f'; did you mean {guess[0]!r}?' if guess else ''))

    errors = []
    for path in sorted((PACKAGE / 'adapters').rglob('*.py')):
        for node in _event_name_literals(_parse(path)):
            if node.value not in known:
                errors.append(unknown(f'{path.relative_to(ROOT)}:{node.lineno}', node.value))
    return errors


def _package_modules(package: Path = PACKAGE) -> dict[str, Path]:
    """Map dotted names relative to a package ('' for the root) to files."""
    modules = {}
    for path in package.rglob('*.py'):
        parts = path.relative_to(package).with_suffix('').parts
        if parts[-1] == '__init__':
            parts = parts[:-1]
        modules['.'.join(parts)] = path
    return modules


def _reload_order(package: Path = PACKAGE) -> tuple[str, ...]:
    for node in _parse(package / '_reload.py').body:
        if isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == 'MODULES' for target in node.targets):
            return tuple(ast.literal_eval(node.value))
    raise RuntimeError(f'{package.name}/_reload.py has no MODULES assignment')


def _is_type_checking(test: ast.expr) -> bool:
    return (isinstance(test, ast.Name) and test.id == 'TYPE_CHECKING'
            or isinstance(test, ast.Attribute) and test.attr == 'TYPE_CHECKING')


def _import_time_nodes(body: list[ast.stmt]):
    """Yield import statements that run when the module body executes."""
    for node in body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            yield node
        elif isinstance(node, ast.If) and _is_type_checking(node.test):
            yield from _import_time_nodes(node.orelse)
        else:  # Class bodies, try, if, with, loops and match run at import.
            for child in ast.iter_child_nodes(node):
                if isinstance(child, ast.stmt):
                    yield from _import_time_nodes([child])
                elif isinstance(child, (ast.ExceptHandler, ast.match_case)):
                    yield from _import_time_nodes(child.body)


def _dependencies(name: str, path: Path, modules: dict[str, Path], root: str) -> set[str]:
    own_package = name.split('.') if path.name == '__init__.py' else name.split('.')[:-1]
    deps = set()
    for node in _import_time_nodes(_parse(path).body):
        if isinstance(node, ast.Import):
            targets = [alias.name for alias in node.names]
            bases = [t.removeprefix(root).removeprefix('.') for t in targets
                     if t == root or t.startswith(root + '.')]
            deps.update(bases)
            continue
        if node.level:
            base = own_package[:len(own_package) - (node.level - 1)]
            base = '.'.join(base + (node.module.split('.') if node.module else []))
        elif node.module == root or (node.module or '').startswith(root + '.'):
            base = node.module.removeprefix(root).removeprefix('.')
        else:
            continue
        deps.add(base)
        for alias in node.names:
            child = f'{base}.{alias.name}' if base else alias.name
            if child in modules:
                deps.add(child)
    # A module importing from its own enclosing package is a self-import.
    ancestors = {'.'.join(name.split('.')[:i]) for i in range(len(name.split('.')))}
    return {dep for dep in deps if dep in modules and dep not in ancestors and dep != name}


def check_reload_order(package: Path = PACKAGE) -> list[str]:
    modules = _package_modules(package)
    order = _reload_order(package)
    errors = []
    seen = set()
    for name in order:
        if name in seen:
            errors.append(f'_reload.MODULES lists {name!r} twice')
        seen.add(name)
    listed = set(order)
    for name in sorted(set(modules) - listed - RELOAD_EXEMPT):
        errors.append(f'_reload.MODULES is missing {name!r}')
    for name in sorted(listed - set(modules)):
        errors.append(f'_reload.MODULES lists {name!r}, which has no module file')
    position = {name: index for index, name in enumerate(order)}
    for name in order:
        if name not in modules:
            continue
        for dep in sorted(_dependencies(name, modules[name], modules, package.name)):
            if dep in position and position[dep] > position[name]:
                errors.append(f'_reload.MODULES lists consumer {name!r} before its provider {dep!r}')
    return errors


def _type_errors() -> list[dict] | str:
    """Pyright's errors for TYPED, or a message when it could not run."""
    pyright = _tool('pyright')
    if pyright is None:
        return 'pyright not found; run this through tests/gate.sh'
    pinned = next(line.split('==')[1] for line in
                  (ROOT / 'tests' / 'requirements-check.txt').read_text().split() if line.startswith('pyright=='))
    result = subprocess.run(
        (pyright, '--outputjson', '--pythonpath', sys.executable, TYPED), cwd=ROOT,
        capture_output=True, text=True, env=os.environ | {'PYRIGHT_PYTHON_FORCE_VERSION': pinned})
    try:
        diagnostics = json.loads(result.stdout)['generalDiagnostics']
    except (ValueError, KeyError):
        return 'pyright produced no report: ' + (result.stderr.strip() or result.stdout.strip())[-300:]
    return [item for item in diagnostics if item.get('severity') == 'error']


def _error_key(item: dict) -> str:
    """What identifies a type error across edits and file moves: its rule and message, not its place."""
    first = item['message'].splitlines()[0].replace(str(ROOT) + os.sep, '')
    return f"{item.get('rule', 'unclassified')}: {first}"


def _error_counts(errors: list[dict]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for item in errors:
        key = _error_key(item)
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items()))


def type_regressions(baseline: dict[str, int], counts: dict[str, int]) -> dict[str, tuple[int, int]]:
    """Errors that occur more often than the baseline allows: error -> (allowed, now)."""
    return {key: (baseline.get(key, 0), now) for key, now in counts.items() if now > baseline.get(key, 0)}


def lowered_baseline(baseline: dict[str, int], counts: dict[str, int]) -> dict[str, int]:
    """The baseline with every count that fell taken down, and none raised or added."""
    return {key: min(allowed, counts.get(key, 0)) for key, allowed in baseline.items()
            if counts.get(key, 0) > 0}


def check_types() -> list[str]:
    errors = _type_errors()
    if isinstance(errors, str):
        return [errors]
    if not TYPES_BASELINE.is_file():
        return [f'{TYPES_BASELINE.relative_to(ROOT)} is missing; restore it from the main branch']
    regressions = type_regressions(json.loads(TYPES_BASELINE.read_text()), _error_counts(errors))
    report = []
    for key, (allowed, now) in regressions.items():
        report.append(f'{now} of this type error in {TYPED}, baseline allows {allowed}: {key}')
        for item in errors:
            if _error_key(item) == key:
                report.append(f"  {Path(item['file']).relative_to(ROOT)}:{item['range']['start']['line'] + 1}")
    if report:
        report.append('Fix the new errors; the baseline cannot be raised.')
    return report


def lower_types_baseline() -> int:
    errors = _type_errors()
    if isinstance(errors, str):
        print(errors, file=sys.stderr)
        return 1
    counts = _error_counts(errors)
    new = lowered_baseline(json.loads(TYPES_BASELINE.read_text()), counts) if TYPES_BASELINE.is_file() else counts
    TYPES_BASELINE.write_text(json.dumps(new, indent=1) + '\n')
    print(f'{TYPES_BASELINE.relative_to(ROOT)}: {sum(new.values())} errors allowed')
    return 0


CHECKS = (
    ('package identity and naming', audit),
    ('unit tests', run_unit_tests),
    ('Form Warp geometry', check_form_warp),
    ('lint', run_lint),
    ('Blender boundary', check_blender_boundary),
    ('reload order', check_reload_order),
    ('event type names', check_event_type_names),
)


def main() -> int:
    options = set(sys.argv[1:])
    if unknown := options - {'--types', '--lower-types-baseline'}:
        print('unknown option: ' + ' '.join(sorted(unknown)), file=sys.stderr)
        return 2
    if '--lower-types-baseline' in options:
        return lower_types_baseline()
    checks = CHECKS + ((('types', check_types),) if '--types' in options else ())
    failed = []
    for label, check in checks:
        errors = check()
        for error in errors:
            print(f'  {error}', file=sys.stderr)
        print(f'{"FAIL" if errors else "ok"}: {label}', flush=True)
        if errors:
            failed.append(label)
    if failed:
        print('check failed: ' + ', '.join(failed), file=sys.stderr)
        return 1
    print('check passed')
    return 0


if __name__ == '__main__':
    sys.exit(main())
