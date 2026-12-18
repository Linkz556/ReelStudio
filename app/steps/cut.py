"""4. Clip & Cut.

Pass A (LLM): the model lists the transcript segments to KEEP (on-topic, last good take)
- aiming for the target length; every segment it leaves out is cut.
Pass B (rules): inside what's left, drop filler words and any pause longer than
`max_pause`.
Output: cuts.json - keep[] intervals (source seconds) and removed[] intervals,
each with a human-readable reason. Edit `llm_removed` / `force_keep` in this file
and re-run from this step to override the model.
"""
import re

from ..core import read_json, write_json
from ..llm import chat_json
from ..timing import (content_removals, keep_intervals, keep_to_removals, normalize_ids, normalize_removals,
                      trim_dangling_end, trim_fragment_start, is_good_opener)

SYSTEM = """You are the editor of a ~{target}s Instagram Reel: a talking-head video about
local AI inference / computer science. You get the raw transcript as numbered segments,
each with its length in seconds.
List the segments to KEEP: the core explanation of ONE topic, intact and in order.
Leave out segments that are off-topic, repeat information already said, are false starts
or abandoned sentences, are earlier retakes (keep only the LAST good take), or are dead
weight ("ok let me start", "is this recording"). Every segment you do not list is cut.
Aim for {target}s of kept speech; never go under {min_s}s unless the raw is shorter.
The reel must OPEN on a line that makes complete sense to someone who just scrolled in: the
first kept segment must be marked [ok opener] AND state something on its own - never a line
that continues an earlier thought ("Or what class you want to play", "really what you're
looking for is...", "but the harness I recommend...") or needs an earlier line to make sense.
The reel must END on a complete thought that lands the point: the last kept segment finishes
the explanation or gives the takeaway. Never end on a question, a half-finished sentence, a
reply or interjection ("right?", "exactly", "yeah") whose other half is cut, or a line that
hands over to the other speaker. If the raw ends mid-conversation, stop at the last segment
that completes the point.
If nothing is usable as a reel, return an empty keep list.
"keep" is the list of segment ids to keep, as plain integers.
JSON schema: {{"topic": str, "keep": [int], "notes": str}}"""

WORD_RE = re.compile(r"[^a-z']")


def _norm(w: str) -> str:
    return WORD_RE.sub("", w.lower())


def run(ctx) -> None:
    tr = read_json(ctx.out("transcribe") / "transcript.json")
    segs, dur = tr["segments"], tr["duration"]
    cfg = ctx.settings["cutting"]
    target = ctx.settings["target_seconds"]
    fillers = set(cfg["fillers"])

    # ---- Pass A: content decisions (or reuse hand-edited ones)
    path = ctx.dir / "cuts.json"
    prev = read_json(path) or {}
    if prev.get("locked"):
        ctx.log("cuts.json is locked - reusing your hand-edited content decisions")
        ctx.decide("content: which sentences to keep", "your hand-edited cut list", "cuts.json is locked")
        llm_removed = normalize_removals(prev.get("llm_removed", []), [s["id"] for s in segs])
        topic = prev.get("topic", "")
    else:
        listing = "\n".join(f"{s['id']}: ({s['end'] - s['start']:.1f}s)"
                            f"{' [ok opener]' if is_good_opener(s['text']) else ''} {s['text']}" for s in segs)
        reply = chat_json(ctx.model,
                          SYSTEM.format(target=target, min_s=int(target * 0.6)),
                          f"Raw length {dur:.0f}s. Segments:\n{listing}", log=ctx.log)
        seg_ids = [s["id"] for s in segs]
        if not isinstance(reply, dict):                    # a bare [3, 4, 9] reply = the keep list
            reply = {"keep": reply}
        if "keep" not in reply and "remove" in reply:      # an older-style reply still works
            llm_removed = normalize_removals(reply["remove"], seg_ids)
            llm_kept = [i for i in seg_ids if i not in {r["id"] for r in llm_removed}]
        else:
            llm_kept = normalize_ids(reply.get("keep", []), seg_ids)
            llm_removed = keep_to_removals(llm_kept, seg_ids)                        # KR1-KR3
        topic = reply.get("topic", "")
        model_kept = list(llm_kept)
        ctx.decide("content: which sentences to keep (model)", model_kept,
                   str(reply.get("reason") or reply.get("notes") or "model's keep list (see model call 1)"),
                   "cut SYSTEM prompt", topic=topic, target_seconds=target)
        ended = trim_dangling_end(llm_kept, segs, min_keep=int(target * 0.6))         # TE1-TE4
        if ended != llm_kept:
            dropped = [g["text"] for g in segs if g["id"] in set(llm_kept) - set(ended)]
            ctx.log(f"ending on a complete thought: dropped trailing {dropped}")
        opened = trim_fragment_start(ended, segs, min_keep=int(target * 0.6))           # TS1-TS4
        if opened != ended:
            ctx.log("opening on a complete thought: dropped leading "
                    f"{[g['text'] for g in segs if g['id'] in set(ended) - set(opened)]}")
        if opened != llm_kept:
            llm_kept = opened
            llm_removed = keep_to_removals(llm_kept, seg_ids)
        for g in segs:
            i = g["id"]
            if i not in model_kept:
                choice, why, rule = "cut", "the model left it out", "cut SYSTEM prompt"
            elif i not in ended:
                choice, why, rule = "cut", ("the reel must not end on it (question, interjection or "
                                            "fragment under 1s)"), "TE1-TE4"
            elif i not in opened:
                choice, why, rule = "cut", ("the reel must not open on it (continues an earlier thought or "
                                            "too short to stand alone)"), "TS1-TS4"
            else:
                choice, why, rule = "keep", "the model kept it and no rule removed it", None
            ctx.decide(f"sentence {i} [{g['start']:.1f}-{g['end']:.1f}s]", choice, why, rule,
                       text=g["text"], opener_ok=is_good_opener(g["text"]))
        if not llm_kept:
            raise RuntimeError(f"the model kept no segments - nothing in this video is usable as a "
                               f"reel (topic: {topic or 'none'}; notes: {reply.get('notes', '')})"[:400])
        ctx.log(f"topic: {topic}")
        ctx.log(f"model kept {len(llm_kept)} of {len(segs)} segment(s)")
    ctx.progress(0.5)
    force_keep = set(prev.get("force_keep", []))
    removed_ids = content_removals(llm_removed, force_keep, [s["id"] for s in segs])   # C1-C2

    # ---- Pass B: word-level keep list
    kept_words, cut_words, removed = [], [], []
    for s in segs:
        if s["id"] in removed_ids:
            removed.append({"start": s["start"], "end": s["end"], "kind": "content",
                            "reason": removed_ids[s["id"]], "text": s["text"]})
            cut_words += s["words"]
            continue
        for w in s["words"]:
            if _norm(w["w"]) in fillers:
                removed.append({"start": w["s"], "end": w["e"], "kind": "filler",
                                "reason": f"filler '{w['w']}'", "text": w["w"]})
                cut_words.append(w)
            else:
                kept_words.append(w)

    # speech islands: join words whose gap is <= max_pause, then pad (invariants K1-K3)
    keep = keep_intervals(kept_words, dur, cfg["max_pause"], cfg["pad_before"], cfg["pad_after"],
                          blocked=cut_words)                                          # K1-K4

    # everything not kept and not already explained is a pause
    cursor = 0.0
    for s, e in keep + [[dur, dur]]:
        if s - cursor > 0.05:
            explained = any(r["start"] < s and r["end"] > cursor for r in removed)
            if not explained:
                removed.append({"start": round(cursor, 3), "end": round(s, 3), "kind": "pause",
                                "reason": f"pause {s - cursor:.2f}s", "text": ""})
        cursor = max(cursor, e)
    removed.sort(key=lambda r: r["start"])

    kept_len = sum(e - s for s, e in keep)
    ctx.decide("word-level trim", f"{dur:.1f}s raw -> {kept_len:.1f}s kept",
               f"fillers {sorted(fillers)} cut; silences over {cfg['max_pause']}s cut; "
               f"{cfg['pad_before']}s / {cfg['pad_after']}s padding that never reaches a cut word",
               "K1-K4", fillers_cut=sum(r["kind"] == "filler" for r in removed),
               pauses_cut=sum(r["kind"] == "pause" for r in removed), keep_intervals=len(keep))
    write_json(path, {
        "topic": topic,
        "locked": False,
        "note": "Edit llm_removed / force_keep (segment ids) and set locked:true to override the model.",
        "source_duration": round(dur, 3),
        "kept_duration": round(kept_len, 3),
        "llm_removed": llm_removed,
        "kept_ids": [s["id"] for s in segs if s["id"] not in removed_ids],
        "force_keep": sorted(force_keep),
        "keep": [[round(s, 3), round(e, 3)] for s, e in keep],
        "removed": removed,
    })
    ctx.log(f"{dur:.1f}s raw -> {kept_len:.1f}s kept "
            f"({sum(r['kind'] == 'filler' for r in removed)} fillers, "
            f"{sum(r['kind'] == 'pause' for r in removed)} pauses, "
            f"{sum(r['kind'] == 'content' for r in removed)} content cuts)")
    if kept_len > target * 1.5:
        ctx.log(f"note: still {kept_len:.0f}s - above target; review content cuts")
    ctx.artifact(path, "cut list with reasons")
