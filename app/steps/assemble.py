"""6. Assemble: cuts + chosen hook -> the output timeline.

Frames are the unit of truth (no float drift). Output timeline.json:
  fps, duration, hook{...}, clips[{src_in,src_out,out_in,out_out}] (frames),
  words[{w,s,e,seg}] (output seconds), sentences[{id,s,e,text}] (output seconds)
"""
from ..core import read_json, write_json
from ..timing import build_clips, hook_first


def run(ctx) -> None:
    fps = ctx.settings["fps"]
    tr = read_json(ctx.out("transcribe") / "transcript.json")
    cuts = read_json(ctx.out("cut") / "cuts.json")
    hooks = read_json(ctx.out("hooks") / "hooks.json")["options"]
    sel = ctx.project.state.get("selected_hook") or 0
    hook = hooks[min(sel, len(hooks) - 1)]
    ctx.log(f"hook #{hook['id']}: {hook['card_text']!r}"
            + (f" - opens with segment {hook['spoken_id']}" if hook.get("spoken_id") is not None else ""))

    keep = [[round(s * fps), round(e * fps)] for s, e in cuts["keep"]]

    hook_range = None
    if hook.get("spoken_id") is not None:
        seg = next((s for s in tr["segments"] if s["id"] == hook["spoken_id"]), None)
        if seg is not None:
            hook_range = [round(seg["start"] * fps), round(seg["end"] * fps + 0.08 * fps)]
    order = hook_first(keep, hook_range)                      # invariants H1-H3
    if hook_range:
        moved = sum(min(b, hook_range[1]) - max(a, hook_range[0]) for a, b in order
                    if a >= hook_range[0] and b <= hook_range[1])
        ctx.log(f"moved spoken hook ({moved / fps:.1f}s) to the start")
    clips = build_clips(order)                                 # invariants T1-T3
    duration = (clips[-1]["out_out"] if clips else 0) / fps

    # map words to output time
    removed_seg = {r["id"] for r in cuts["llm_removed"]} - set(cuts.get("force_keep", []))
    words = []
    for seg in tr["segments"]:
        if seg["id"] in removed_seg:
            continue
        for w in seg["words"]:
            mid = (w["s"] + w["e"]) / 2 * fps
            c = next((c for c in clips if c["src_in"] <= mid < c["src_out"]), None)
            if not c:
                continue                                   # filler or cut away
            s = (c["out_in"] + max(w["s"] * fps - c["src_in"], 0)) / fps
            e = (c["out_in"] + min(w["e"] * fps, c["src_out"]) - c["src_in"]) / fps
            words.append({"w": w["w"], "s": round(s, 3), "e": round(max(e, s + 0.05), 3),
                          "seg": seg["id"]})
    words.sort(key=lambda w: w["s"])

    sentences: dict[int, dict] = {}
    for w in words:
        st = sentences.setdefault(w["seg"], {"id": w["seg"], "s": w["s"], "e": w["e"], "text": []})
        st["s"], st["e"] = min(st["s"], w["s"]), max(st["e"], w["e"])
        st["text"].append(w["w"])
    sent_list = sorted(({**v, "text": " ".join(v["text"])} for v in sentences.values()),
                       key=lambda x: x["s"])

    out = ctx.dir / "timeline.json"
    write_json(out, {"fps": fps, "duration": round(duration, 3),
                     "hook": hook,
                     "clips": clips, "words": words, "sentences": sent_list})
    ctx.log(f"timeline: {len(clips)} clips, {duration:.1f}s final length")
    ctx.decide("reel order", f"{len(clips)} clips, {duration:.1f}s",
               ("the chosen hook line plays first, then the kept speech in recorded order" if hook_range
                else "kept speech in recorded order (no hook line moved)"), "H1-H3, T1-T3",
               opens_with=sent_list[0]["text"] if sent_list else "", ends_with=sent_list[-1]["text"] if sent_list else "",
               hook_card=hook.get("card_text"))
    ctx.artifact(out, "output timeline")
