#!/bin/sh
# The per-commit gate, runnable from any checkout or worktree: builds the pinned
# environment with uv (cached after the first run) and runs tests/check.py in it.
# Arguments pass through, e.g. `tests/gate.sh --types`.
set -eu
here=$(CDPATH= cd "$(dirname "$0")" && pwd)
exec "$here/run_pure_python.sh" "$here/check.py" "$@"
