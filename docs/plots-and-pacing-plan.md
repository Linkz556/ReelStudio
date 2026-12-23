# Plots and pacing - plan (2026-12-22)

Planned with Opus. Backend: Fable. Front end: Opus.

## Problem (measured on the 24 real reels)
- Every silence over 0.3 s is cut (`cutting.max_pause`); no reel has a longer pause. Most reels cut every
  1.5-2.5 s; one has 14 shots in under 11 s.
- Nothing plans the reel's shape. `cut` keeps sentences, `hooks` MOVES one line to the front (it is then
  missing where it belongs). Hook lines are whole transcript segments: one was 16 s long.
- `cut` may keep far less than asked: 15 of 59 s with a 60 s target.
- Changing the hook barely changes the reel.

## What the user decided
1. Shape: a hook that grabs attention, a middle with room to breathe, an ending that is the full payoff.
   The hook does not have to preview the best part. When it does, it is a 2-5 s teaser and the moment
   plays again in full later.
2. Pauses up to about 0.8 s stay, longer ones are shortened. Cut only for a reason.
3. All "um"/"uh" fillers are removed.
4. 45-90 s, as long as the idea needs.
5. No real payoff: strongest closing thought, marked "weak ending", with a line the user could record.
   A weak-ending plot is NOT rendered automatically; the user gets a button to render it.
   Changed by the user after the first test: when EVERY plot of a clip is weak, the best two are rendered.
   A scheduled reel that is made again keeps its calendar slot and its approved video; the new version
   takes the slot when it is approved, and gives it back when it is unapproved or rejected.
6. One goal per video: follow my journey / learn / try something.
   "Posting every day" CTA: only when said on camera - then it is always put in, after the payoff.
7. Hands-off, but the plan (goal, hook, middle, ending) is visible in the app.
8. Hook options become PLOT options: complete plans that give noticeably different videos.
   Every plot that is not weak is rendered.
9. Recordings with separate topics are split, whatever their length (today only over 4 minutes).
10. Layout: the left column lists raw recordings only. Selecting one shows its clips on the right where the
    hook choices are now. Selecting a clip shows its video with its plot options underneath.

## Model of the data
- RECORDING (`kind: "source"`): what was dropped in Inbox. Has clips. A recording with one topic has one
  clip; it may be the same project as its clip if that is simpler, but the API below looks the same.
- CLIP (`kind: "clip"`): one topic. Holds the shared steps: ingest, transcribe, reframe, plot.
- PLOT REEL (`kind: "reel"`, `plot_of`, `plot_id`): an ordinary project for one plot. It uses the clip's
  outputs (hard links or references, no copies, no second reframe) and runs cut -> assemble -> ... ->
  post_caption. So stop, approve, planner, Kdenlive and download keep working per slug.
- Existing projects (28) must keep opening, playing, being approved and downloaded exactly as they are, with
  nothing rewritten on start-up. Re-running an old reel may upgrade it; say so in the log.

## Rules (pure functions first, Hypothesis tests, invariant ids in docstrings)
### Plot
The `plot` step replaces `hooks` and the content half of `cut`. The model returns up to
`plots.max` (3) plots, best first. Each: title, goal (journey|learn|try), hook {kind: claim|question|problem|
result|preview, the words}, middle [points with segment ids], ending {segment ids}, why.
- PL1 a hook is a span of whole words, possibly part of a segment, 2-5 s, understandable with no context
  (is_good_opener on the span's text), not starting or ending mid-word.
- PL2 kind preview: the span also plays in full in its place later. Other kinds: it plays once.
- PL3 the body keeps the recorded order unless the plan gives a reason; no sentence plays twice except PL2.
- PL4 length aim 45-90 s after trimming. Never pad with off-topic or repeated speech to reach 45: if the
  footage has less, make it shorter and say so. Dropping below 45 s while usable on-topic speech was
  left out is an error to send back to the model once.
- PL5 plots differ: a different goal, or a different hook AND ending, or under 70 % shared body. Near
  duplicates are dropped. One good plot is better than three alike.
- PL6 the ending answers what the hook raises. A separate judge call (hook, middle, ending text only)
  answers payoff strong|weak with a reason and, when weak, a suggested line to record. The existing
  dangling-end rules also make an ending weak.
- PL7 a CTA about the daily/everyday series or following along, when it was said anywhere in the
  RECORDING, is the last thing in every plot, after the payoff, and does not count as the payoff. A
  clip made from a longer recording gets that line too (the one allowed exception to "no shared footage").
  Never invent one.
### Pace
- PC-A a pause <= 0.8 s between kept words is untouched: no cut there. A longer one is shortened to about 0.6 s,
  cut inside the silence. The beat between hook, middle and ending may be a little longer.
- PC-B all fillers are removed; words are never clipped; audio joins do not click (a few ms of fade).
- PC-C report cuts per 10 s, median shot length and pauses for every reel in the audit and log.
- Overlays: tell the overlay planner the plot (goal, hook, points, payoff), and prefer to place overlays over
  jump cuts. No overlay is required in the hook. Do not touch the overlay size/layout rules.
### Split
- SP-A topic finding runs on every new recording. Two or more separate topics that each stand alone -> one clip
  each; otherwise the whole recording is one clip. Raw length limits must allow a 45-90 s result.
### Time mapping
A teaser means one source moment appears twice in the output. Everything that maps between source and output
time (assemble words/sentences, captions, overlays, face lookup, src_to_out/out_to_src) must be right
for both occurrences.
### Between sibling plots
Siblings do not count as "recent videos" in overlay history, and may share web images and vision results.

## API contract (front end builds on exactly this)
`GET /api/state` -> `projects[]` keeps today's fields plus `kind`, `parent`, `plot_of`, `plot_id`.
`GET /api/recordings` ->
```
{"recordings": [{"slug", "title", "source_name", "created", "status", "clip_count", "legacy": bool}]}
```
newest first; `status` is the most urgent of its clips' (running > queued > error > awaiting_review > ...).
A legacy reel with no parent is a recording with one clip; legacy long videos keep their clips.
`GET /api/recordings/{slug}` ->
```
{"slug", "title", "status", "duration", "legacy",
 "clips": [{"index", "title", "topic", "reason", "score", "raw", "pieces": [[s, e]], "slug": str|null,
            "status": str|null, "plot_count": int, "ready_count": int}]}
```
`slug: null` = found but not made (made with the existing `POST /api/projects/{recording}/clips`).
`GET /api/clips/{slug}/plots` ->
```
{"slug", "recording", "status", "legacy", "selected": plot_id|null,
 "plots": [{"id": int, "title", "goal": "journey"|"learn"|"try", "why",
            "hook": {"kind", "text", "seconds"}, "middle": [{"point", "text"}], "ending": {"text"},
            "cta": str|null, "seconds": float,
            "weak": bool, "weak_reason": str|null, "suggested_line": str|null,
            "status": "held"|"queued"|"running"|"awaiting_review"|"approved"|"rejected"|"error"|"stopped",
            "reel": slug|null, "has_video": bool,
            "pace": {"cuts_per_10s", "median_shot", "seconds"}|null}]}
```
`held` = weak and not rendered. For a legacy clip `plots` is [] and `legacy_reel` is its slug.
`POST /api/clips/{slug}/plot {"plot_id"}` -> remembers the selected plot. Never renders.
`POST /api/clips/{slug}/plots/{id}/render` -> queues a held plot; 409 if it is already rendered or queued.
`POST /api/clips/{slug}/replan` -> runs `plot` again; 409 if any plot is approved or busy.
Per-reel calls (approve, unapprove, reject, caption, stop, rerun, open, download, file) take the plot
reel's slug and are unchanged. The old `/hook` endpoint goes away. Events on the websocket: today's `project`/`step`
events carry the slug; the front end refetches the affected clip or recording.
What the page relies on (made explicit by the front end, nothing new to build):
- `steps[]` of `/api/state` is in running order: the shared steps up to and including `plot`, then the
  steps every plot has for itself. The page reads the first group from the clip, the second from the plot's
  `reel`, and sends RE-RUN to that same project.
- A clip or recording whose plots are all held has the status `held`.
- Plot ids start at 0; the page shows plot `id + 1`, the number in the reel's folder name and in the logs.
- `legacy_reel` is a key of the `/plots` answer. `legacy: false` with `plots: []` means "not planned yet": the
  clip's own project then says why (`status`, `current_step`, `note`, the step's `error`).
Any addition the front end needs is made here first, in this document.

## Front end
- Left column: raw recordings only, plus the Inbox as now.
- Right panel: breadcrumb (recording > clip); recording -> clip list; clip -> video of the selected plot with its
  plots below, where "Hook" is now. With one clip, go straight to it.
- Each plot shows goal, hook, middle, ending and length at a glance, and its status. Switching is instant
  because the videos exist. Weak: a clear mark, why, the suggested line, and a RENDER ANYWAY button.
- Pipeline cards show the selected plot reel's steps, with the shared steps from its clip.
- Caption, cut list, approve, reject, download and Kdenlive act on the selected plot.
- Works by keyboard, on a phone over the tailnet, and keeps unsaved caption text as today.

## Not to change
Reframe, 360 handling, transcription, overlay sizes and layouts, the planner, visual style.

## Done when
Tests for every rule; the full suite passes; "introduction-to-an-ai-series" and "building-a-company" are re-made
in a separate REELSTUDIO_HOME and watched; the new page works against that home; README updated.
