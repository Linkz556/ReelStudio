#!/usr/bin/env bash
# Start ReelStudio (if not already running) and open it in the browser.
#   ./launch.sh                  start + open GUI
#   ./launch.sh --process-inbox  start + queue every video in Inbox/ + open GUI
#   ./launch.sh --doctor         check this machine: what is installed, what is missing, how to fix it
#   add --no-browser to skip opening the browser
# Logs: .reelstudio/server.log   (.reelstudio is a hidden folder - Ctrl+H in Files)
cd "$(dirname "$0")" || exit 1
ROOT="$PWD"
PY="$ROOT/.venv/bin/python"

if [ ! -e "$PY" ] && [ ! -L "$PY" ]; then
  echo "ReelStudio is not installed yet (no $ROOT/.venv)."
  echo "Run the installer first:  cd \"$ROOT\" && ./setup.sh"
  exit 1
fi
if ! "$PY" -c 'import sys' >/dev/null 2>&1; then
  echo "The Python environment in $ROOT/.venv does not run."
  echo "This happens when the ReelStudio folder was moved or copied from another computer."
  echo "Fix:  cd \"$ROOT\" && rm -rf .venv && ./setup.sh"
  exit 1
fi
for a in "$@"; do
  if [ "$a" = "--doctor" ]; then exec "$PY" -m app.doctor; fi
done
exec "$PY" -m app.launcher start "$@"
