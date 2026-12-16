"""Machine-wide FIFO lease for native Blender runs, shared by every worktree and session.

One process holds the lease while it drives Blender; later runs queue behind it
in arrival order. The kernel drops each flock when its process exits, so a killed
run or waiter never leaves a stale lock behind.

    ./tests/run_blender_runner.sh --status   # exit 0 when idle, 75 when busy
"""
from __future__ import annotations

import contextlib
from dataclasses import dataclass
import datetime
import errno
import fcntl
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import time

BUSY = 75  # EX_TEMPFAIL: the machine is running another native journey.


def lock_dir() -> Path:
    # A fixed path rather than TMPDIR, which sandboxes and launchers rewrite per session.
    return Path(os.environ.get('FORM_WARP_NATIVE_LOCK_DIR') or f'/tmp/form-warp-native-{os.getuid()}')


class Busy(RuntimeError):
    pass


class UnsafeLockDir(RuntimeError):
    pass


# Never follow a link planted in the lock directory; O_NOFOLLOW is POSIX.
NOFOLLOW = os.O_NOFOLLOW | getattr(os, 'O_CLOEXEC', 0)


def _private(directory: Path, create: bool) -> bool:
    """Make or verify a directory only this user can write; False when absent and not created.

    The default path is predictable in shared /tmp, so another local user could
    create it first to block runs or plant links to this user's files.
    """
    if create:
        directory.parent.mkdir(parents=True, exist_ok=True)
        with contextlib.suppress(FileExistsError):
            directory.mkdir(mode=0o700)
    try:
        info = os.lstat(directory)
    except FileNotFoundError:
        return False
    if not stat.S_ISDIR(info.st_mode):
        raise UnsafeLockDir(f'{directory} is not a real directory (a symlink or file); remove it')
    if info.st_uid != os.getuid() or info.st_mode & 0o022:
        raise UnsafeLockDir(f'{directory} must be owned by uid {os.getuid()} and not writable by '
                            f'others (owner {info.st_uid}, mode {info.st_mode & 0o777:o}); remove it')
    return True


@dataclass(frozen=True)
class Lease:
    fd: int


def describe(what: str, root: Path) -> dict:
    try:
        branch = subprocess.run(('git', 'rev-parse', '--abbrev-ref', 'HEAD'), cwd=root,
                                capture_output=True, text=True, timeout=5).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        branch = ''
    return {'pid': os.getpid(), 'started': time.time(), 'what': what, 'worktree': str(root),
            'branch': branch, 'owner': os.environ.get('FORM_WARP_NATIVE_OWNER', '')}


def _read(path: Path) -> dict:
    try:
        return json.loads(path.read_text() or '{}')
    except (OSError, ValueError):
        return {}


def _try_lock(fd: int) -> bool:
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    return True


def _live_tickets(queue: Path) -> list[Path]:
    """Tickets in arrival order, removing any whose waiter has exited."""
    live = []
    for ticket in sorted(queue.glob('*.json')):
        try:
            fd = os.open(ticket, os.O_RDONLY | NOFOLLOW)
        except (FileNotFoundError, OSError):  # Gone, or a planted link: never a live waiter.
            continue
        try:
            if _try_lock(fd):
                ticket.unlink(missing_ok=True)
            else:
                live.append(ticket)
        finally:
            os.close(fd)
    return live


def acquire(info: dict, wait: float | None = None, directory: Path | None = None,
            poll: float = 1.0, report=None) -> Lease:
    """Take the lease, queueing FIFO behind earlier runs; raise Busy after `wait` seconds."""
    directory = directory or lock_dir()
    queue = directory / 'queue'
    _private(directory, create=True)
    _private(queue, create=True)
    lock = directory / 'lock'
    report = report or (lambda line: print(line, file=sys.stderr, flush=True))
    # Lock the ticket before it becomes visible, so nobody mistakes it for a dead waiter.
    staging = directory / f'.{os.getpid()}-{time.time_ns()}'
    ticket_fd = os.open(staging, os.O_RDWR | os.O_CREAT | os.O_EXCL | NOFOLLOW, 0o600)
    fcntl.flock(ticket_fd, fcntl.LOCK_EX)
    os.write(ticket_fd, json.dumps(info).encode())
    ticket = queue / f'{time.time_ns():020d}-{os.getpid()}.json'
    os.rename(staging, ticket)
    deadline = None if wait is None else time.monotonic() + wait
    try:
        lock_fd = os.open(lock, os.O_RDWR | os.O_CREAT | NOFOLLOW, 0o600)
    except BaseException as error:
        os.unlink(ticket)
        os.close(ticket_fd)
        if isinstance(error, OSError) and error.errno == errno.ELOOP:
            raise UnsafeLockDir(f'{lock} is a symlink; remove it') from None
        raise
    last = None
    try:
        while True:
            ahead = _live_tickets(queue)
            ahead = ahead[:ahead.index(ticket)] if ticket in ahead else ahead
            if not ahead and _try_lock(lock_fd):
                os.ftruncate(lock_fd, 0)
                os.pwrite(lock_fd, json.dumps(info).encode(), 0)
                return Lease(lock_fd)
            if deadline is not None and time.monotonic() >= deadline:
                break
            state = (len(ahead), _read(lock).get('pid'))
            if state != last:
                report(f'Native runner busy; queued at position {len(ahead) + 1}.\n'
                       + status_text(directory))
                last = state
            time.sleep(poll)
    except BaseException:
        os.close(lock_fd)
        raise
    finally:
        ticket.unlink(missing_ok=True)
        os.close(ticket_fd)
    os.close(lock_fd)
    raise Busy(status_text(directory))


def release(lease: Lease) -> None:
    os.close(lease.fd)


def _line(info: dict) -> str:
    started = info.get('started')
    when = ''
    if started:
        stamp = datetime.datetime.fromtimestamp(started).isoformat(timespec='seconds')
        when = f' since {stamp} ({int((time.time() - started) // 60)} min)'
    owner = f" owner {info['owner']}," if info.get('owner') else ''
    return (f"pid {info.get('pid')}{when},{owner} running {info.get('what')} "
            f"in {info.get('worktree')} ({info.get('branch') or 'unknown branch'})")


def status(directory: Path | None = None) -> tuple[dict | None, list[dict]]:
    """The active holder (None when idle) and the live queue, in order."""
    directory = directory or lock_dir()
    lock = directory / 'lock'
    holder = None
    if not _private(directory, create=False):
        return None, []
    try:
        fd = os.open(lock, os.O_RDONLY | NOFOLLOW)
    except FileNotFoundError:
        fd = None
    except OSError as error:
        if error.errno == errno.ELOOP:
            raise UnsafeLockDir(f'{lock} is a symlink; remove it') from None
        raise
    if fd is not None:
        try:
            if _try_lock(fd):
                fcntl.flock(fd, fcntl.LOCK_UN)
            else:
                holder = _read(lock)
        finally:
            os.close(fd)
    queue = directory / 'queue'
    waiting = [_read(ticket) for ticket in _live_tickets(queue)] if _private(queue, create=False) else []
    return holder, waiting


def status_text(directory: Path | None = None) -> str:
    holder, waiting = status(directory)
    lines = [f'busy: {_line(holder)}' if holder is not None else 'idle: no native run holds the lease']
    lines += [f'queued {index}: {_line(info)}' for index, info in enumerate(waiting, 1)]
    return '\n'.join(lines)
