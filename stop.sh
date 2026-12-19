#!/usr/bin/env bash
# Stop this ReelStudio's server and the ComfyUI it started (waits until they exit).
cd "$(dirname "$0")" || exit 1
PY="$PWD/.venv/bin/python"
if [ ! -x "$PY" ]; then echo "ReelStudio is not installed (no .venv) - nothing to stop"; exit 0; fi
exec "$PY" -m app.launcher stop
