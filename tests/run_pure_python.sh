#!/bin/sh
# Run pure tests and benchmarks with the dependencies used by the commit gate.
set -eu
here=$(CDPATH= cd "$(dirname "$0")" && pwd)
if ! command -v uv >/dev/null 2>&1; then
    echo "tests/run_pure_python.sh needs uv (https://docs.astral.sh/uv/); it is not on PATH" >&2
    exit 2
fi
exec uv run --quiet --no-project --python 3.13 \
    --with-requirements "$here/requirements-check.txt" \
    python -B "$@"
