"""The machine-wide native-run lease: one holder, FIFO waiters, nothing stale after death."""
import os
import shutil
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

import native_lock

HERE = Path(__file__).resolve().parent
CONTENDER = '''
import sys, time
sys.path.insert(0, sys.argv[1])
import native_lock
from pathlib import Path
lease = native_lock.acquire({'pid': 0, 'what': sys.argv[3]}, directory=Path(sys.argv[2]), poll=.02,
                             report=lambda line: None)
with open(Path(sys.argv[2]) / 'order', 'a') as log:
    log.write(sys.argv[3] + '\\n')
print('held', flush=True)
time.sleep(float(sys.argv[4]))
'''


def until(condition, timeout=10.0):
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() > deadline:
            raise AssertionError('condition not reached')
        time.sleep(.02)


def alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def gone(pid):
    if alive(pid):
        os.kill(pid, 9)


class NativeLease(unittest.TestCase):
    def setUp(self):
        self.directory = Path(tempfile.mkdtemp(prefix='form-warp-lock-test-'))
        self.processes = []

    def tearDown(self):
        for process in self.processes:
            process.kill()
            process.wait()
            process.stdout.close()
        shutil.rmtree(self.directory, ignore_errors=True)

    def contend(self, name, hold=0.0):
        process = subprocess.Popen((sys.executable, '-c', CONTENDER, str(HERE), str(self.directory),
                                    name, str(hold)), stdout=subprocess.PIPE, text=True)
        self.processes.append(process)
        return process

    def queued(self):
        return [info['what'] for info in native_lock.status(self.directory)[1]]

    def test_busy_names_the_holder_and_frees_when_it_dies(self):
        holder = self.contend('holder', hold=60)
        self.assertEqual(holder.stdout.readline().strip(), 'held')
        self.assertEqual(native_lock.status(self.directory)[0]['what'], 'holder')
        with self.assertRaises(native_lock.Busy) as busy:
            native_lock.acquire({'what': 'late'}, wait=0, directory=self.directory)
        self.assertIn('holder', str(busy.exception))
        self.assertEqual(self.queued(), [])  # A refused run leaves no ticket behind.
        holder.kill()
        holder.wait()
        self.assertIsNone(native_lock.status(self.directory)[0])
        native_lock.release(native_lock.acquire({'what': 'next'}, wait=5, directory=self.directory))

    def test_waiters_run_in_arrival_order_past_a_dead_waiter(self):
        lease = native_lock.acquire({'what': 'first'}, wait=0, directory=self.directory)
        dead = self.contend('dead')
        until(lambda: self.queued() == ['dead'])
        later = [self.contend('second')]
        until(lambda: self.queued() == ['dead', 'second'])
        later.append(self.contend('third'))
        until(lambda: self.queued() == ['dead', 'second', 'third'])
        dead.kill()
        dead.wait()
        native_lock.release(lease)
        for process in later:
            self.assertEqual(process.wait(timeout=10), 0)
        self.assertEqual((self.directory / 'order').read_text().split(), ['second', 'third'])
        self.assertEqual(self.queued(), [])

    def test_a_lock_directory_another_user_could_tamper_with_is_refused(self):
        victim = self.directory / 'victim'
        victim.write_text('keep')
        shared = self.directory / 'shared'
        shared.mkdir()
        os.chmod(shared, 0o777)
        linked = self.directory / 'linked'
        linked.symlink_to(shared)
        for directory in (shared, linked):
            with self.assertRaises(native_lock.UnsafeLockDir):
                native_lock.acquire({}, wait=0, directory=directory)
            with self.assertRaises(native_lock.UnsafeLockDir):
                native_lock.status(directory)
        # A link planted as the lock file is never followed or truncated.
        private = self.directory / 'private'
        private.mkdir(mode=0o700)
        (private / 'lock').symlink_to(victim)
        with self.assertRaises(native_lock.UnsafeLockDir):
            native_lock.acquire({'what': 'run'}, wait=0, directory=private)
        # Status refuses it the same way, dangling or not.
        with self.assertRaises(native_lock.UnsafeLockDir):
            native_lock.status(private)
        (private / 'lock').unlink()
        (private / 'lock').symlink_to(self.directory / 'missing')
        with self.assertRaises(native_lock.UnsafeLockDir):
            native_lock.status(private)
        self.assertEqual(victim.read_text(), 'keep')
        self.assertEqual(list((private / 'queue').iterdir()), [])

    def test_a_requested_private_display_that_is_missing_is_refused_before_the_lease(self):
        lock = self.directory / 'lock'
        lock.mkdir(mode=0o700)
        empty = self.directory / 'empty'
        empty.mkdir()
        environment = {key: value for key, value in os.environ.items()
                       if key not in ('FORM_WARP_WESTON_ROOT', 'FORM_WARP_PRIVATE_DISPLAY')}
        environment.update(FORM_WARP_NATIVE_LOCK_DIR=str(lock), FORM_WARP_NATIVE_WAIT='0')
        for extra, reason in (({'FORM_WARP_WESTON_ROOT': str(empty)}, 'extracted Weston package'),
                              ({'FORM_WARP_PRIVATE_DISPLAY': '1', 'PATH': str(empty)}, 'needs weston on PATH')):
            result = subprocess.run((sys.executable, str(HERE / 'launch.py'), 'unused.py'),
                                    env=environment | extra, capture_output=True, text=True, timeout=30)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(reason, result.stderr)
            self.assertEqual(list(lock.iterdir()), [])

    def test_a_terminated_launcher_stops_its_blender_and_frees_the_lease(self):
        """SIGTERM must stop the window, remove its private profile and release the lease."""
        lock = self.directory / 'lock'
        lock.mkdir(mode=0o700)
        blender = self.directory / 'blender'
        blender.write_text('#!/bin/sh\necho $$ "$FORM_WARP_RUNNER_STATE" >> "$FAKE_BLENDER_PIDS"\nexec sleep 60\n')
        blender.chmod(0o755)
        environment = {key: value for key, value in os.environ.items()
                       if key not in ('FORM_WARP_WESTON_ROOT', 'FORM_WARP_PRIVATE_DISPLAY')}
        weston = self.directory / 'weston'
        weston.write_text('#!/bin/sh\ntouch "$XDG_RUNTIME_DIR/$WAYLAND_DISPLAY"\nexec sleep 60\n')
        weston.chmod(0o755)
        pids = self.directory / 'pids'
        environment.update(FORM_WARP_NATIVE_LOCK_DIR=str(lock), BLENDER=str(blender),
                           FAKE_BLENDER_PIDS=str(pids), FORM_WARP_RESULT=str(self.directory / 'r.json'),
                           FORM_WARP_PRIVATE_DISPLAY='1', PATH=f"{self.directory}:{os.environ['PATH']}")
        launcher = subprocess.Popen((sys.executable, str(HERE / 'launch.py'), 'unused.py'),
                                    env=environment, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.addCleanup(lambda: (launcher.kill(), launcher.wait()))
        until(lambda: pids.exists() and pids.read_text().strip())
        pid, profile = pids.read_text().strip().split(' ', 1)
        pid = int(pid)
        self.addCleanup(gone, pid)
        self.assertTrue((Path(profile) / 'config').is_dir())
        launcher.terminate()
        launcher.wait(timeout=20)
        until(lambda: alive(pid) is False)
        self.assertFalse(Path(profile).exists())
        self.assertIsNone(native_lock.status(lock)[0])


if __name__ == '__main__':
    unittest.main()
