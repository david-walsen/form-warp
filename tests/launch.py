"""Run one windowed journey with disposable Blender settings and bounded exit."""
import json
import os
import shutil
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

import native_lock

root = Path(__file__).resolve().parents[1]
SOCKET = 'form-warp'
WESTON_ARGS = ('--backend=headless', '--renderer=gl', f'--socket={SOCKET}', '--width=1600',
               '--height=1000', '--no-config', '--idle-time=0')


def private_display():
    """Return (command, extra environment) for a requested private Weston display, else None.

    FORM_WARP_WESTON_ROOT names an extracted Weston package (no install needed);
    Linux uses weston on PATH by default. A requested display that is
    missing is refused rather than falling back to the desktop.
    """
    if os.environ.get('FORM_WARP_WESTON_ROOT'):
        weston_root = Path(os.environ['FORM_WARP_WESTON_ROOT'])
        binary = weston_root / 'usr/bin/weston'
        libweston = sorted((weston_root / 'usr/lib').glob('libweston-*/headless-backend.so'))
        if not os.access(binary, os.X_OK) or not libweston:
            raise SystemExit(f'FORM_WARP_WESTON_ROOT={weston_root} has no usr/bin/weston and '
                             'usr/lib/libweston-*/; point it at an extracted Weston package.')
        modules = libweston[-1].parent
        return ([str(binary), *WESTON_ARGS, '--shell=' + str(weston_root / 'usr/lib/weston/kiosk-shell.so')],
                {'LD_LIBRARY_PATH': f'{weston_root}/usr/lib:{weston_root}/usr/lib/weston',
                 'WESTON_MODULE_MAP': ';'.join(f'{name}={modules / name}'
                                               for name in ('headless-backend.so', 'gl-renderer.so')),
                 'WESTON_DATA_DIR': str(weston_root / 'usr/share/weston')})
    if sys.platform.startswith('linux') or os.environ.get('FORM_WARP_PRIVATE_DISPLAY') == '1':
        binary = shutil.which('weston')
        if binary is None:
            raise SystemExit('Private display needs weston on PATH; install Weston or set '
                             'FORM_WARP_WESTON_ROOT (see tests/README.md).')
        return [binary, *WESTON_ARGS, '--shell=kiosk-shell.so'], {}
    return None


try:
    if sys.argv[1:] == ['--status']:
        holder, _ = native_lock.status()
        print(native_lock.status_text())
        raise SystemExit(native_lock.BUSY if holder is not None else 0)
    if len(sys.argv) != 2 or sys.argv[1].startswith('-'):
        raise SystemExit('usage: tests/run_blender_runner.sh SCRIPT.py | --status')
    target = Path(sys.argv[1]).resolve()
    display = private_display()  # Refuse a missing requested display before queueing for the lease.
    # One native run per machine across worktrees; later runs queue FIFO (see native_lock.py).
    wait = os.environ.get('FORM_WARP_NATIVE_WAIT')
    lease = native_lock.acquire(native_lock.describe(target.name, root), wait=float(wait) if wait else None)
except native_lock.UnsafeLockDir as unsafe:
    raise SystemExit(f'Refusing the native-run lock: {unsafe}') from None
except native_lock.Busy as busy:
    print(f'Native runner busy; FORM_WARP_NATIVE_WAIT={wait} expired.\n{busy}', file=sys.stderr)
    raise SystemExit(native_lock.BUSY) from None


def _shield_cleanup():
    """Let a cleanup under way finish: a further SIGTERM or Ctrl-C would cut it short."""
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def _terminated(signum, _frame):
    # A plain SIGTERM would end this launcher at once and leave its Blender
    # holding the lease; raising runs the cleanup below that stops it first.
    _shield_cleanup()
    raise SystemExit(128 + signum)


signal.signal(signal.SIGTERM, _terminated)
output = Path(os.environ.get('FORM_WARP_RESULT', '/tmp/form-warp-result.json')).resolve()
output.parent.mkdir(parents=True, exist_ok=True)
output.unlink(missing_ok=True)
with tempfile.TemporaryDirectory(prefix='form-warp-') as directory:
    scratch = Path(directory)
    environment = os.environ.copy()
    environment.update(FORM_WARP_RUNNER_STATE=directory, FORM_WARP_RESULT=str(output),
                       FORM_WARP_RUNNER_TARGET=str(target), PYTHONDONTWRITEBYTECODE='1')
    for category in ('RESOURCES', 'CONFIG', 'SCRIPTS', 'EXTENSIONS', 'DATAFILES'):
        environment['BLENDER_USER_' + category] = str(scratch / category.lower())
    # Blender prefers an existing profile over an override pointing at a
    # missing directory when resolving the destination of Save Preferences.
    (scratch / 'config').mkdir()
    environment['TMPDIR'] = str(scratch)
    compositor = None
    try:
        # Private GPU-backed display on Linux; uses Weston binaries, not another harness.
        if display is not None:
            weston_command, weston_extra = display
            runtime = scratch / 'wayland'
            runtime.mkdir(mode=0o700)
            for key in ('DISPLAY', 'WAYLAND_DISPLAY', 'WAYLAND_SOCKET', 'LD_LIBRARY_PATH'):
                environment.pop(key, None)
            environment.update(XDG_RUNTIME_DIR=str(runtime), WAYLAND_DISPLAY=SOCKET,
                               XDG_SESSION_TYPE='wayland')
            log = (output.parent / (output.stem + '-weston.log')).open('w')
            compositor = subprocess.Popen(weston_command, env=environment | weston_extra,
                                          stdout=log, stderr=subprocess.STDOUT)
            deadline = time.monotonic() + 10
            while not (runtime / SOCKET).exists():
                if compositor.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError('Private display failed to start')
                time.sleep(.1)
        command = [os.environ.get('BLENDER', 'blender'), '--no-window-focus',
            '--enable-event-simulate', '--factory-startup', '--python-exit-code', '1',
            '--gpu-backend', os.environ.get('FORM_WARP_GPU_BACKEND', 'opengl'),
            '--python', str(root / 'tests/bootstrap.py')]
        if sys.platform == 'darwin':
            command += ['--', '-ApplePersistenceIgnoreState', 'YES']
        with (output.parent / (output.stem + '-blender.log')).open('w') as log:
            process = subprocess.Popen(command, cwd=root, env=environment, stdout=log,
                                       stderr=subprocess.STDOUT, start_new_session=True,
                                       pass_fds=(lease.fd,))  # An orphaned Blender keeps the lease.
            try:
                # Large measuring fixtures (tests/perf) may raise the bound.
                code = process.wait(timeout=float(os.environ.get('FORM_WARP_NATIVE_TIMEOUT', '600')))
            except BaseException:
                _shield_cleanup()
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                raise
        result = json.loads(output.read_text()) if output.exists() else {}
        if code or result.get('passed') is not True or result.get('error'):
            raise SystemExit(f'Journey failed ({code}): {result}; see {output.parent}')
        print(json.dumps(result, indent=2))
    finally:
        if compositor is not None and compositor.poll() is None:
            compositor.terminate()
            try:
                compositor.wait(timeout=5)
            except subprocess.TimeoutExpired:
                compositor.kill()
                compositor.wait()
