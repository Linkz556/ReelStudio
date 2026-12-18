#!/usr/bin/env bash
# Start ReelStudio (if not already running) and open it in the browser.
#   ./launch.sh                  start + open GUI
#   ./launch.sh --process-inbox  start + queue every video in Inbox/ + open GUI
#   add --no-browser to skip opening the browser
cd "$(dirname "$0")"
mkdir -p .reelstudio
PORT=$(python3 -c "import json;print(json.load(open('config/settings.json'))['server']['port'])")
URL="http://127.0.0.1:$PORT"

if ! curl -sf "$URL/api/ping" >/dev/null 2>&1; then
  setsid -f .venv/bin/uvicorn app.server:app --host 127.0.0.1 --port "$PORT" \
    >> .reelstudio/server.log 2>&1 < /dev/null
  for _ in $(seq 60); do curl -sf "$URL/api/ping" >/dev/null 2>&1 && break; sleep 0.5; done
fi
curl -sf "$URL/api/ping" >/dev/null || { echo "ReelStudio failed to start - see .reelstudio/server.log"; exit 1; }

for a in "$@"; do
  [ "$a" = "--process-inbox" ] && curl -sf -X POST -H 'Content-Type: application/json' -d '{}' "$URL/api/run" && echo
done
[[ " $* " == *" --no-browser "* ]] || (xdg-open "$URL" >/dev/null 2>&1 &)
echo "ReelStudio running at $URL"
