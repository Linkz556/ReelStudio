---
name: reel
description: Edit new talking-head footage into Instagram Reels with ReelStudio. Use when the user says "run the reel skill", "edit my new footage", "process the inbox", "make reels", or drops videos in ReelStudio/Inbox. Starts the local ReelStudio app, queues every video in the Inbox, opens the live GUI, and reports when each reel is ready for review. Never posts anything.
---

# reel — run ReelStudio on the Inbox

ReelStudio lives at `${REELSTUDIO:-$HOME/ReelStudio}` (set `REELSTUDIO` if you cloned it elsewhere). It does the editing itself
(local models via the llama.cpp server on port 8080, or `claude -p` where chosen per step in the GUI). Your job is
to start it, queue footage, watch, and report — not to edit videos by hand.

## Steps

1. Check there is footage:
   `ls "${REELSTUDIO:-$HOME/ReelStudio}/Inbox"` — if empty, tell the user to drop
   one-topic videos there and stop.
2. Start + queue + open the GUI:
   `"${REELSTUDIO:-$HOME/ReelStudio}/launch.sh" --process-inbox`
   It prints `queued N video(s) from Inbox/: <slugs>` and `ReelStudio running at <URL>`
   (normally http://127.0.0.1:8765 - use the URL it prints), and opens the GUI.
   If it prints an error instead, run `"${REELSTUDIO:-$HOME/ReelStudio}/launch.sh" --doctor`
   and tell the user which lines say FAIL and the fix printed under each.
3. Tell the user the GUI is open and which projects were queued. They can watch every step
   live there and change the model for any step.
4. If asked to follow progress, poll every ~60 s (not faster):
   `curl -s 127.0.0.1:8765/api/projects/<slug> | python3 -c "import json,sys;s=json.load(sys.stdin)['state'];print(s['status'],s.get('current_step'))"`
   A queued video is a *clip*: its status becomes `plotted` when its plots are planned (a long
   recording becomes `split` and its clips are queued by themselves). Each plot with a strong
   ending is then rendered as its own project `<clip>-plotN` - list them with
   `curl -s 127.0.0.1:8765/api/clips/<slug>/plots` (each plot has `status` and `reel`; `held`
   means a weak ending the user can still render in the GUI) and poll the reels the same way.
   Stop when status is `awaiting_review` (tell the user it's ready to review in the GUI)
   or `error` (read `Projects/<slug>/steps/*_<step>/log.txt`, explain the error in plain words,
   and offer a fix; re-run with `curl -X POST -H 'Content-Type: application/json'
   -d '{"step":"<step>"}' 127.0.0.1:8765/api/projects/<slug>/rerun`).

## Rules
- Never approve, reject, or post on the user's behalf — approval happens in the GUI.
- Never delete anything in Projects/ or Finished/.
- Raw footage is moved from Inbox/ into Projects/<slug>/source/ — that's expected.
