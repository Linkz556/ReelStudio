#!/usr/bin/env bash
# Stop the ReelStudio server and the ComfyUI it started (waits until they exit).
cd "$(dirname "$0")"
stop() { # pattern label
  if pkill -f "$1"; then
    for _ in $(seq 40); do pgrep -f "$1" >/dev/null || break; sleep 0.25; done
    pkill -9 -f "$1" 2>/dev/null
    echo "$2 stopped"
  else
    echo "$2 was not running"
  fi
}
stop "uvicorn app.server:app" "ReelStudio"
stop "vendor/ComfyUI/.venv/bin/python main.py" "ComfyUI"
