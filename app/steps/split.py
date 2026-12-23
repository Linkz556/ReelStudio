"""3. Find Clips: a recording -> one clip per topic (SP-A).

Topic finding runs on EVERY new recording, whatever its length:
  1. ideas: the LLM reads the timed transcript and lists the separate topics that could each
     stand alone as a reel;
  2. one sweep per idea: the LLM lists the segments to KEEP for that one topic - which may
     come from different parts of the recording (intro at the start + explanation in the
     middle) - or an empty list if there is not enough material for a standalone reel.
     Footage an earlier sweep's valid clip took is hidden from later sweeps.
app/split_math.py then enforces the rules (S1-S5): sentence boundaries, min_raw-max_raw seconds
of raw footage (55-150: enough for a 45-90 s reel once the plot is chosen), no segment in two
clips, best first.
TWO OR MORE clips that stand alone -> the recording becomes a *source* project that stops here;
the best `max_clips` (8) with score >= min_score become child projects (clips) automatically,
the rest stay listed in the GUI to make by hand. Otherwise - one topic, one valid clip, or a
recording too short to hold two - the WHOLE recording is one clip and goes on to Reframe and Plot.
A call to action said anywhere in the recording ("I post every day", PL7) is found here and its
footage is given to every clip that is made - the one exception to "no shared footage".
Output: split.json (every clip, its pieces, reason, score, slug; "cta")
"""
from __future__ import annotations

from .. import audit
from ..clips import make_child
from ..core import PROJECTS, Project, read_json, write_json
from ..llm import chat_json
from ..timing import is_good_opener
from ..split_math import enforce_clips, match_existing, normalize_ideas, select_auto
from ..timing import normalize_ids

DEFAULTS = {"max_clips": 8, "min_raw": 55, "max_raw": 150, "min_score": 6, "max_listed": 16}

IDEAS = """You plan short vertical Reels cut from a talking-head recording about local AI
inference / computer science: ONE TOPIC PER REEL. You get the transcript as numbered segments
with their times.
List the SEPARATE topics the speaker covers that could each stand alone as a reel with
{min_raw:.0f}-{max_raw:.0f} seconds of speech, for people who did not see the rest of the recording.
Two parts of one explanation, or one story told from start to end, are ONE topic: when the whole
recording is about one thing, list just that one.
Best ideas first, at most {n}.
JSON schema: {{"ideas": [{{"title": str, "topic": str}}]}}"""

SWEEP = """You cut ONE vertical Reel from a long talking-head recording about local AI inference /
computer science. This sweep is only about this topic idea:
  {title} - {topic}
You get the transcript as numbered segments with their times and lengths. Segments that other
reels already use are not shown.
List the segment ids to KEEP for this reel: every part of the recording about this topic, even
if far apart (e.g. the question at the start and the answer 20 minutes later). Leave out
greetings, setup, tangents, other topics, filler and retakes (keep only the LAST good take).
The kept segments must add up to {min_raw:.0f}-{max_raw:.0f} seconds of speech. The FIRST kept
segment must be marked [ok opener] and make complete sense to someone who just scrolled in -
never a line that continues an earlier thought ("Or what class...", "but the harness...",
"really what you're looking for is..."). They must END on a complete thought that lands the point - never
on a question, an interjection or a half-finished exchange with the other speaker.
If the recording does not have enough on this topic for a standalone reel, return "keep": [].
score 1-10: how good it is as a standalone reel for people who did not see the rest
(clear point, payoff, a strong opening line, no missing context).
hook_id: the kept segment marked [ok opener] with the strongest standalone opening line, or null.
"keep" is a list of plain integer segment ids.
JSON schema: {{"keep": [int], "hook_id": int|null, "reason": str, "score": int}}"""


def _mmss(t: float) -> str:
    return f"{int(t // 60)}:{t % 60:04.1f}"


def _listing(segs: list[dict]) -> str:
    return "\n".join(f"{s['id']}: [{_mmss(s['start'])}-{_mmss(s['end'])}] ({s['end'] - s['start']:.1f}s)"
                     f"{' [ok opener]' if is_good_opener(s['text']) else ''} {s['text']}" for s in segs)


def _one_clip(ctx, out, dur: float, why: str) -> None:
    write_json(out, {"split": False, "duration": dur, "why": why})
    ctx.log(f"one clip ({why}) - nothing to split")
    audit.decision("clips in this recording", "one: the whole recording", why, "SP-A")
    ctx.project.update(kind="clip")


def run(ctx) -> None:
    cfg = {**DEFAULTS, **ctx.settings.get("split", {})}
    proj = ctx.project
    tr = read_json(ctx.out("transcribe") / "transcript.json")
    dur = tr["duration"]
    out = ctx.dir / "split.json"
    if proj.state.get("parent"):
        return _one_clip(ctx, out, dur, "a clip of a longer recording")
    if dur < 2 * cfg["min_raw"]:
        return _one_clip(ctx, out, dur, f"{_mmss(dur)} is too short to hold two clips of {cfg['min_raw']}s")

    segs = tr["segments"]
    ctx.log(f"{_mmss(dur)} long, {len(segs)} segments - finding topic ideas")
    listing = _listing(segs)
    if len(listing) > 180_000:
        ctx.log(f"warning: transcript is very long ({len(listing)} chars) - the model may miss topics")
    think = bool(ctx.settings.get("think", {}).get("split", False))
    rng = dict(min_raw=cfg["min_raw"], max_raw=cfg["max_raw"])

    # ---- sweep 0: topic ideas
    reply = chat_json(ctx.model, IDEAS.format(n=cfg["max_listed"], **rng),
                      f"Recording length {_mmss(dur)}.\nSegments:\n{listing}", log=ctx.log, think=think)
    ideas = normalize_ideas(reply.get("ideas") if isinstance(reply, dict) else reply, cfg["max_listed"])  # ID1-ID3
    ctx.log(f"{len(ideas)} topic idea(s): " + " | ".join(i["title"] for i in ideas))
    audit.decision("topic ideas in this recording", [i["title"] for i in ideas],
                   "the model's list of separate topics (IDEAS prompt)", "ID1-ID3", ideas=ideas)
    if len(ideas) < 2:
        return _one_clip(ctx, out, dur, "the model found one topic in it" if ideas else "the model named no separate topics")
    ctx.progress(0.05)

    # ---- sweeps 1..n: one keep list per idea; footage a valid clip took is hidden from later sweeps
    taken: set[int] = set()
    cands: list[dict] = []
    for k, idea in enumerate(ideas):
        label = f"sweep {k + 1}/{len(ideas)} '{idea['title']}'"
        avail = [s for s in segs if s["id"] not in taken]
        if not avail:
            ctx.log(f"{label}: no footage left - stopping")
            break
        ctx.status(f"{label}")
        try:
            r = chat_json(ctx.model, SWEEP.format(title=idea["title"], topic=idea["topic"], **rng),
                          f"Recording length {_mmss(dur)}.\nSegments:\n{_listing(avail)}",
                          log=ctx.log, think=think)
        except Exception as e:                     # one bad sweep never sinks the others
            ctx.log(f"{label}: failed ({e}) - skipping this idea")
            continue
        if not isinstance(r, dict):                # a bare [3, 4, 9] reply = the keep list
            r = {"keep": r}
        keep = normalize_ids(r.get("keep", []), [s["id"] for s in avail])                  # I1-I4
        hook = r.get("hook_id")
        text = next((g["text"] for g in avail if g["id"] == hook), "")
        if hook is not None and not is_good_opener(text):
            hook = None                            # a hook must make sense with no context
        cand = {"title": idea["title"], "topic": idea["topic"], "reason": str(r.get("reason", "")),
                "score": r.get("score", 0), "hook_id": hook if hook in keep else None, "ids": keep}
        valid = enforce_clips([cand], segs, cfg["min_raw"], cfg["max_raw"], 1)              # S1-S5
        if valid:
            cand["ids"] = valid[0]["ids"]          # trimmed to max_raw: only this footage is taken
            taken |= set(cand["ids"])
            cands.append(cand)
            audit.decision(f"{label}: clip", f"{len(cand['ids'])} segment(s), {valid[0]['raw']:.0f}s raw",
                           cand["reason"] or "the model's keep list for this idea", "SWEEP prompt + S1-S5",
                           ids=cand["ids"], score=cand["score"], hook_id=cand["hook_id"], model_ids=keep)
            ctx.log(f"{label}: kept {len(cand['ids'])} segment(s), {valid[0]['raw']:.0f}s raw, "
                    f"score {valid[0]['score']:.0f}")
        else:
            audit.decision(f"{label}: clip", "none", f"not a standalone reel: needs {cfg['min_raw']}-{cfg['max_raw']}s "
                           "of footage not already used by another clip", "S1-S5", model_ids=keep, reason=cand["reason"])
            ctx.log(f"{label}: not a standalone reel ({len(keep)} segment(s) kept, needs "
                    f"{cfg['min_raw']}-{cfg['max_raw']}s)")
        ctx.progress(0.05 + 0.35 * (k + 1) / len(ideas))

    clips = enforce_clips(cands, segs, cfg["min_raw"], cfg["max_raw"], cfg["max_listed"])   # S1-S5
    ctx.log(f"{len(ideas)} idea(s) swept; {len(clips)} clip(s) can be made from this recording "
            f"(sentence edges, {cfg['min_raw']}-{cfg['max_raw']}s, no shared footage)")
    if len(clips) < 2 and not any(s_ and (PROJECTS / s_ / "project.json").exists()
                                  for s_ in (proj.state.get("children") or {}).values()):
        return _one_clip(ctx, out, dur, f"only {len(clips)} of {len(ideas)} topic ideas stands alone as a clip")

    # PL7: a call to action said anywhere in the recording goes into every clip made from it
    from .plot import recording_cta
    cta = recording_cta(ctx.model, segs, ctx.log)
    ctx.log(f'call to action in this recording: "{cta["text"]}" - every clip gets it' if cta
            else "call to action: none said in this recording")

    # re-run: never make the same reel twice - link to children that already exist (ME1-ME3)
    kids = proj.state.get("children") or {}
    existing = {}
    for slug in kids.values():
        if slug and (PROJECTS / slug / "project.json").exists():
            existing[slug] = Project(slug).state.get("clip_ids") or []
    matched = match_existing(clips, existing)
    proj.update(children={})

    listed = []
    for i, (c, slug) in enumerate(zip(clips, matched)):
        listed.append({"index": i, "title": str(c.get("title", ""))[:80], "topic": c.get("topic", ""),
                       "reason": c.get("reason", ""), "score": c["score"], "hook_id": c.get("hook_id"),
                       "ids": c["ids"], "pieces": c["pieces"], "raw": c["raw"], "slug": slug})
        if slug:
            kids = dict(proj.state.get("children") or {})
            kids[str(i)] = slug
            proj.update(children=kids)
        where = " + ".join(f"{_mmss(s)}-{_mmss(e)}" for s, e in c["pieces"])
        ctx.log(f"#{i + 1} [{c['score']:.0f}] {listed[-1]['title']} - {c['raw']:.0f}s from {where}"
                + (f" (already made: {slug})" if slug else ""))
    auto = select_auto(clips, cfg["max_clips"], cfg["min_score"])                           # AU1-AU3
    write_json(out, {"split": True, "duration": dur, "auto": auto, "cta": cta, "clips": listed})
    proj.update(kind="source")

    todo = [i for i in auto if not listed[i]["slug"]]
    made = []
    for k, i in enumerate(todo):
        ctx.status(f"cutting clip {i + 1}: {listed[i]['title']}")
        try:
            made.append(make_child(proj, ctx.dir, ctx.out("ingest"), tr, listed[i], i,
                                   ctx.settings["fps"], log=ctx.log))
        except Exception as e:
            ctx.log(f"clip {i + 1} could not be cut: {e}")
        ctx.progress(0.4 + 0.6 * (k + 1) / max(len(todo), 1))
    proj.update(new_children=made)
    ctx.log(f"{len(made)} new clip project(s) queued; {len(listed) - len(auto)} more listed to make by hand")
    ctx.artifact(out, "clips found (editable list)")
