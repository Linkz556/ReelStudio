"""7. Assemble: the cut list -> the output timeline.

Frames are the unit of truth (no float drift). Output timeline.json:
  fps, duration, plot{...}, hook{...}, clips[{src_in,src_out,out_in,out_out}] (frames, play order),
  words[{w,s,e,seg,part,i}] (output seconds), sentences[{id,s,e,part,text}] (output seconds),
  parts[{part,s,e}] (where hook, middle, ending and call to action are in the reel),
  cuts[seconds] (where the picture jumps), pace{cuts_per_10s, median_shot, longest_pause, ...}
One source moment may be in the reel twice (a teaser and, later, its sentence): clips may
overlap in SOURCE time, never in output time, and every word and sentence is listed once per
time it is heard (pace_math.out_words OW1-OW4, sentences SN1-SN3).
"""
from ..core import read_json, write_json
from ..pace_math import filler_indexes, flat_words, hand_cuts, join_frames, out_words, pace_settings, pace_stats, sentences
from ..timing import build_clips

PART_NAMES = {"hook": "hook", "middle": "middle", "ending": "ending", "cta": "call to action"}


def run(ctx) -> None:
    fps = ctx.settings["fps"]
    tr = read_json(ctx.out("transcribe") / "transcript.json")
    cuts = read_json(ctx.out("cut") / "cuts.json")
    words = flat_words(tr["segments"])
    removed = filler_indexes(words, ctx.settings["cutting"]["fillers"]) | {c["i"] for c in hand_cuts(cuts.get("cut_words"), words)}
    pieces, frames = cuts["pieces"], cuts["frames"]
    plot = cuts.get("plot") or {}
    hook = plot.get("hook") or {}

    shots, shot_of = join_frames(frames)                       # JF1-JF2
    clips = build_clips(shots)                                 # invariants T1-T3
    duration = (clips[-1]["out_out"] if clips else 0) / fps
    ow = out_words(pieces, frames, clips, shot_of, words, removed, fps)                    # OW1-OW4
    sent_list = sentences(ow)                                  # SN1-SN3
    pace = pace_stats(clips, ow, fps, pace_settings(ctx.settings.get("cutting"))["keep_pause"])   # PC-C

    parts = []
    for w in ow:
        if parts and parts[-1]["part"] == w["part"]:
            parts[-1]["e"] = w["e"]
        else:
            parts.append({"part": w["part"], "s": w["s"], "e": w["e"]})
    if hook.get("mode") == "opening" and parts and parts[0]["part"] != "hook":
        # the hook is the start of the first sentence: say where it ends, for the overlay planner
        end = next((w["e"] for w in reversed(ow) if hook.get("i0", 0) <= w["i"] < hook.get("i1", 0)
                    and w["s"] < 15), None)
        if end:
            parts.insert(0, {"part": "hook", "s": parts[0]["s"], "e": end, "inside": parts[0]["part"]})

    out = ctx.dir / "timeline.json"
    write_json(out, {"fps": fps, "duration": round(duration, 3),
                     "plot": {k: plot.get(k) for k in ("id", "title", "goal", "middle", "ending", "cta_ids")},
                     "hook": {**hook, "card_text": plot.get("title") or ""},
                     "clips": clips, "words": ow, "sentences": sent_list, "parts": parts,
                     "cuts": [round(c["out_in"] / fps, 3) for c in clips[1:]], "pace": pace})
    ctx.log(f"timeline: {len(clips)} shot(s), {duration:.1f}s final length")
    for p in parts:
        ctx.log(f"  {p['s']:5.1f}-{p['e']:5.1f}s  {PART_NAMES.get(p['part'], p['part'])}")
    ctx.log(f"pace: {pace['cuts_per_10s']:g} cuts per 10 s, median shot {pace['median_shot']:g}s, "
            f"longest pause {pace['longest_pause']:g}s, {pace['pauses']} pause(s) of 0.3s or more left in")
    ctx.decide("reel order", f"{len(clips)} shots, {duration:.1f}s",
               ("the hook line plays first" + (", and its sentence again in full in its place" if hook.get("kind") == "preview" else "")
                + ", then the body in the plot's order" if hook.get("mode") == "front"
                else "the body in the plot's order; the hook is its first words"), "T1-T3, OW1-OW4",
               opens_with=sent_list[0]["text"] if sent_list else "", ends_with=sent_list[-1]["text"] if sent_list else "")
    ctx.decide("pace of the cut", f"{pace['cuts_per_10s']:g} cuts per 10 s, median shot {pace['median_shot']:g}s",
               "a cut only where a word was removed, the order jumps or a silence was shortened", "PC-C (PS1-PS3)", **pace)
    ctx.artifact(out, "output timeline")
