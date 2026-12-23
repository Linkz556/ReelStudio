"""6. Pace & Cut: one plot -> the stretches of the recording its reel plays, in play order.

No model: the Plot step decided WHAT is said; this step decides where the cuts fall
(app/pace_math.py, PC-A / PC-B):
  - a pause up to cutting.max_pause (0.8 s) between words that follow each other is left alone:
    no cut there;
  - a longer pause is shortened to cutting.pause_target (0.6 s), cut inside the silence; where
    the reel goes from hook to middle to ending to call to action the beat is cutting.beat (0.8 s);
  - every filler ("um", "uh" - cutting.fillers) is removed; a cut never lands inside a word;
  - a teaser hook is one more stretch in front: its sentence plays again in full in its place.
Output: cuts.json - order (word ranges), pieces (source seconds, play order), frames, and
removed[] with a human-readable reason for the cut list in the app.
To override the plot by hand: put segment ids in `llm_removed` ([{"id", "reason"}]) or
`force_keep` ([ids]), set "locked": true and re-run from this step.
To take single words out (a repeat, a false start): put them in `cut_words` ([{"i", "w"}], i = the
word's number in the recording) and re-run from this step; no lock is needed.
"""
from .. import plots
from ..core import read_json, write_json
from ..pace_math import (filler_indexes, flat_words, hand_cuts, pace_settings, piece_frames, pieces_seconds, play_pieces,
                         stretched)
from ..plot_math import add_to_middle, play_order, segment_ranges
from ..timing import normalize_removals


def run(ctx) -> None:
    tr = read_json(ctx.out("transcribe") / "transcript.json")
    segs, dur = tr["segments"], tr["duration"]
    cfg = ctx.settings["cutting"]
    fps = ctx.settings["fps"]
    pace = pace_settings(cfg)
    plan, plot = plots.plot_of_reel(ctx.project)
    seg_ids = [g["id"] for g in segs]
    by_id = {g["id"]: g for g in segs}
    words = flat_words(segs)
    removed_words = filler_indexes(words, cfg["fillers"])
    ranges = segment_ranges(segs)
    cta_ids = [i for i in plot.get("cta_ids") or [] if i in by_id]

    path = ctx.dir / "cuts.json"
    prev = read_json(path) or {}
    cut_words = hand_cuts(prev.get("cut_words"), words)                                    # HC1, HC2
    by_hand = {c["i"] for c in cut_words} - removed_words
    removed_words = removed_words | by_hand
    if by_hand:
        ctx.log("words you cut by hand: " + " ".join(c["w"] for c in cut_words))
    llm_removed, force_keep = [], []
    if prev.get("locked"):
        llm_removed = normalize_removals(prev.get("llm_removed", []), seg_ids)
        force_keep = [i for i in prev.get("force_keep", []) if i in by_id]
        drop = {r["id"] for r in llm_removed} - set(force_keep)
        middle = [{**p, "ids": [i for i in p["ids"] if i not in drop]} for p in plot["middle"]]
        ending = [i for i in plot["ending"]["ids"] if i not in drop] or plot["ending"]["ids"][-1:]
        plot = {**plot, "middle": [p for p in middle if p["ids"]], "ending": {"ids": ending}}
        plot["body"] = [i for p in plot["middle"] for i in p["ids"]] + ending
        plot = add_to_middle({**plot, "order_reason": plot.get("order_reason") or "hand edit"}, force_keep, seg_ids)
        if plot["hook"].get("kind") == "preview" and plot["hook"]["seg"] not in plot["body"]:
            plot = {**plot, "hook": {**plot["hook"], "kind": "claim"}}
        ctx.log(f"cuts.json is locked - your hand edit is applied to the plot (removed {sorted(drop)}, "
                f"added {force_keep})")
        ctx.decide("content: which sentences play", "the plot with your hand edit", "cuts.json is locked")

    hook = plot["hook"]
    order = play_order(plot, ranges, cta_ids)                                              # PO1-PO3
    pieces = play_pieces(words, order, removed_words, dur, **pace)                         # PA1-PA6
    if not pieces:
        raise RuntimeError("this plot plays nothing - plan the clip again (RE-PLAN)")
    frames = piece_frames(pieces, fps)                                                     # PF1-PF3
    kept_len = pieces_seconds(pieces)

    def text_of(p: dict) -> str:
        return " ".join(words[i]["w"] for _, a, b in p["runs"] for i in range(a, b) if i not in removed_words)

    # ---- what was left out, with reasons (the cut list in the app)
    body = set(plot["body"])
    played = {i for b in order for i in range(b["i0"], b["i1"])}
    removed = []
    for g in segs:
        if g["id"] in body or g["id"] in cta_ids:
            continue
        a, b = ranges[g["id"]]
        part = "the hook line is taken from it" if hook.get("mode") == "front" and hook["seg"] == g["id"] else None
        removed.append({"start": g["start"], "end": g["end"], "kind": "content",
                        "reason": part or "not in this plot", "text": g["text"]})
    for i in sorted(played & removed_words):
        w = words[i]
        removed.append({"start": w["s"], "end": w["e"], "kind": "filler",
                        "reason": f"cut by hand '{w['w']}'" if i in by_hand else f"filler '{w['w']}'", "text": w["w"]})
    seq = [(i, b["role"]) for b in order for i in range(b["i0"], b["i1"]) if i not in removed_words]
    odd = stretched(words, [i for i, _ in seq])                                            # SW1
    if odd:
        w = words[odd[0]]
        ctx.warn(f"the transcript may have missed speech: {len(odd)} word(s) of this reel are impossibly long "
                 f"(\"{w['w']}\" lasts {w['e'] - w['s']:.1f}s at {w['s']:.1f}s of the recording) - listen there; "
                 "what is said may not be in the captions or the plan",
                 words=[{"w": words[i]["w"], "s": words[i]["s"], "e": words[i]["e"]} for i in odd[:8]])
    long_pauses = 0
    for (i, _), (j, _) in zip(seq, seq[1:]):
        gap = words[j]["s"] - words[i]["e"]
        if j == i + 1 and gap > pace["keep_pause"]:
            long_pauses += 1
            removed.append({"start": round(words[i]["e"] + pace["long_pause"] / 2, 3),
                            "end": round(words[j]["s"] - pace["long_pause"] / 2, 3), "kind": "pause",
                            "reason": f"pause {gap:.2f}s shortened", "text": ""})
    removed = [r for r in removed if r["end"] > r["start"]]
    removed.sort(key=lambda r: r["start"])

    for g in segs:
        role = ("call to action" if g["id"] in cta_ids else "ending" if g["id"] in plot["ending"]["ids"]
                else "middle" if g["id"] in body else None)
        ctx.decide(f"sentence {g['id']} [{g['start']:.1f}-{g['end']:.1f}s]", f"plays ({role})" if role else "cut",
                   "the plot has it" if role else "the plot leaves it out", "PL3, PL7", text=g["text"])
    fillers_cut = sum(r["kind"] == "filler" for r in removed)
    ctx.decide("pace", f"{dur:.1f}s raw -> {kept_len:.1f}s in {len(pieces)} piece(s)",
               f"pauses up to {pace['keep_pause']:g}s are left alone; longer ones are shortened to "
               f"{pace['long_pause']:g}s ({pace['beat']:g}s between hook, middle, ending and call to action); "
               f"fillers {sorted(set(cfg['fillers']))} are removed; no cut inside a word",
               "PC-A, PC-B (PA1-PA6)", fillers_cut=fillers_cut, long_pauses_shortened=long_pauses, pieces=len(pieces))
    write_json(path, {
        "topic": plan.get("topic", ""),
        "plot": {"id": plot.get("id"), "title": plot.get("title"), "goal": plot.get("goal"), "hook": hook,
                 "middle": plot["middle"], "ending": plot["ending"], "cta_ids": cta_ids},
        "locked": bool(prev.get("locked")),
        "note": "Edit llm_removed ([{id, reason}]) / force_keep (segment ids) and set locked:true to override the plot.",
        "source_duration": round(dur, 3),
        "kept_duration": round(kept_len, 3),
        "llm_removed": llm_removed,
        "cut_words": cut_words,
        "kept_ids": plot["body"] + cta_ids,
        "force_keep": sorted(force_keep),
        "order": order,
        "pieces": [{"s": p["s"], "e": p["e"], "role": p["runs"][0][0], "runs": p["runs"], "text": text_of(p)} for p in pieces],
        "frames": frames,
        "keep": [[p["s"], p["e"]] for p in pieces],
        "removed": removed,
    })
    ctx.log(f"plot {int(plot.get('id') or 0) + 1} '{plot.get('title', '')}': {dur:.1f}s raw -> {kept_len:.1f}s in "
            f"{len(pieces)} piece(s) ({fillers_cut} filler(s) removed, {long_pauses} long pause(s) shortened, "
            f"{sum(r['kind'] == 'content' for r in removed)} sentence(s) not in the plot)")
    if hook.get("mode") == "front":
        ctx.log(f"hook ({hook['kind']}): \"{hook['text']}\""
                + (" - its sentence plays again in full later" if hook["kind"] == "preview" else ""))
    ctx.artifact(path, "cut list with reasons")
