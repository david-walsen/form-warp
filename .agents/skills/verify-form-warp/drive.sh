#!/usr/bin/env bash
# Run ONE native journey with a clean environment and keep its evidence.
# Usage, from the repository root:
#   .agents/skills/verify-form-warp/drive.sh '<journey command from a feature file>'
# Prints the evidence directory, waits for the run, and exits with the journey's exit code.
if [[ $# != 1 || "$1" != *run_blender_runner.sh* ]]; then
    echo "usage: $0 '<journey command from a feature file>'" >&2
    exit 2
fi
JOURNEY_COMMAND=$1
# Journey options must come only from the command; the host's display settings are kept.
for key in ${!FORM_WARP_@}; do
    case "$key" in FORM_WARP_WESTON_ROOT|FORM_WARP_PRIVATE_DISPLAY|FORM_WARP_NATIVE_LOCK_DIR) ;; *) unset "$key" ;; esac
done
export BLENDER=${BLENDER:-$(command -v blender || true)}
if [[ "$(uname -s)" == Linux && -z "${FORM_WARP_WESTON_ROOT:-}" && "${FORM_WARP_PRIVATE_DISPLAY:-}" != 1 ]]; then
    if command -v weston >/dev/null; then
        export FORM_WARP_PRIVATE_DISPLAY=1
    else
        echo 'No private display: set FORM_WARP_WESTON_ROOT to an extracted Weston package, or put' >&2
        echo 'weston on PATH, in this machine'"'"'s environment (see tests/README.md).' >&2
        exit 1
    fi
fi
export FORM_WARP_NATIVE_OWNER=FormWarp
export FORM_WARP_GPU_BACKEND=opengl
export FORM_WARP_NATIVE_WAIT=900
export FORM_WARP_NATIVE_TIMEOUT=600
PROOF_DIR=$(mktemp -d /tmp/form-warp-proof-XXXXXX) || exit 1
export PROOF_DIR
export FORM_WARP_RESULT="$PROOF_DIR/result.json"
printf 'Evidence: %s\n' "$PROOF_DIR"
git rev-parse HEAD > "$PROOF_DIR/revision.txt"
git status --short > "$PROOF_DIR/worktree.txt"
git diff HEAD > "$PROOF_DIR/tree.patch"
printf '%s\n' "$JOURNEY_COMMAND" > "$PROOF_DIR/command.txt"
python3 - <<'DOCTOR' > "$PROOF_DIR/doctor.log" 2>&1
import os
import shutil
from pathlib import Path
assert shutil.which(os.environ['BLENDER'] or 'blender'), 'Blender executable unavailable: set BLENDER or put blender on PATH'
if os.environ.get('FORM_WARP_PRIVATE_DISPLAY') == '1' and not os.environ.get('FORM_WARP_WESTON_ROOT'):
    assert shutil.which('weston'), 'FORM_WARP_PRIVATE_DISPLAY=1 needs weston on PATH'
if os.environ.get('FORM_WARP_WESTON_ROOT'):
    p = Path(os.environ['FORM_WARP_WESTON_ROOT'])
    assert os.access(p / 'usr/bin/weston', os.X_OK)
    assert list((p / 'usr/lib').glob('libweston-*/headless-backend.so'))
print('Executable/display preflight OK')
DOCTOR
if [[ $? != 0 ]]; then cat "$PROOF_DIR/doctor.log"; exit 1; fi
./tests/run_blender_runner.sh --status >> "$PROOF_DIR/doctor.log" 2>&1
status_exit=$?
if [[ $status_exit != 0 && $status_exit != 75 ]]; then
    cat "$PROOF_DIR/doctor.log"; exit "$status_exit"
fi
date +%s > "$PROOF_DIR/start-seconds.txt"
bash "$PROOF_DIR/command.txt" > "$PROOF_DIR/launch.log" 2>&1 &
journey_pid=$!
printf '%s\n' "$journey_pid" > "$PROOF_DIR/launcher.pid"
if wait "$journey_pid"; then native_exit=0; else native_exit=$?; fi
printf '%s\n' "$native_exit" > "$PROOF_DIR/exit-code.txt"
date +%s > "$PROOF_DIR/end-seconds.txt"
./tests/run_blender_runner.sh --status > "$PROOF_DIR/cleanup-status.txt" 2>&1
ls "$PROOF_DIR"
printf 'Native exit: %s; evidence: %s\n' "$native_exit" "$PROOF_DIR"
exit "$native_exit"
