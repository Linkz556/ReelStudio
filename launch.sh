#!/usr/bin/env bash
# Start ReelStudio (if not already running) and open it in the browser.
#   ./launch.sh                  start + open GUI
#   ./launch.sh --process-inbox  start + queue every video in Inbox/ + open GUI
#   add --no-browser to skip opening the browser
cd "$(dirname "$0")"
ROOT="$PWD"
LOG="$ROOT/.reelstudio/server.log"      # .reelstudio is a hidden folder (Ctrl+H in Files)
mkdir -p .reelstudio

if [ ! -x .venv/bin/uvicorn ]; then
  echo "ReelStudio is not installed yet (no $ROOT/.venv)."
  echo "Run the installer first:  cd \"$ROOT\" && ./setup.sh"
  exit 1
fi
PORT=$(.venv/bin/python -c "import json;print(json.load(open('config/settings.json'))['server']['port'])") \
  || { echo "could not read the port from $ROOT/config/settings.json"; exit 1; }
URL="http://127.0.0.1:$PORT"

if ! curl -sf "$URL/api/ping" >/dev/null 2>&1; then
  setsid -f .venv/bin/uvicorn app.server:app --host 127.0.0.1 --port "$PORT" \
    >> "$LOG" 2>&1 < /dev/null
  for _ in $(seq 120); do curl -sf "$URL/api/ping" >/dev/null 2>&1 && break; sleep 0.5; done
fi
if ! curl -sf "$URL/api/ping" >/dev/null; then
  echo "ReelStudio failed to start. Last lines of $LOG:"
  echo "----"; tail -n 25 "$LOG" 2>/dev/null; echo "----"
  exit 1
fi

for a in "$@"; do
  [ "$a" = "--process-inbox" ] && curl -sf -X POST -H 'Content-Type: application/json' -d '{}' "$URL/api/run" && echo
done
[[ " $* " == *" --no-browser "* ]] || (xdg-open "$URL" >/dev/null 2>&1 &)
echo "ReelStudio running at $URL"
