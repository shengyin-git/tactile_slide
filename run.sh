#!/usr/bin/env bash
# Run with actexplore, without needing to activate it first.
set -e
exec "${CONDA_EXE:-conda}" run --no-capture-output -n actexplore \
    python -B "$(dirname -- "${BASH_SOURCE[0]}")/run.py" "$@"
