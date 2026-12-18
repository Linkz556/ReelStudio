"""5. Hooks: several options for the first ~2 seconds.

Each option = an optional spoken line (a kept segment that gets moved to the very
start) + a short headline (card_text; used for the post caption and the GUI label - nothing
is drawn on screen). The GUI shows all options; picking one re-runs from 'assemble'.
Output: hooks.json
"""
from ..core import read_json, write_json
from ..llm import chat_json
from ..timing import is_good_opener

SYSTEM = """You write scroll-stopping hooks for Instagram Reels about local AI inference and
computer science. The first 2 seconds decide if someone keeps watching.
Each hook option has:
- spoken_id: id of ONE transcript segment (from the list) that is the most curiosity-
  provoking / surprising / bold line, to be MOVED to the very start of the video, or
  null if the natural opening is already strong. Prefer short segments (< 5s).
  The viewer hears this line FIRST, with no context, so it must be a COMPLETE thought that
  makes sense on its own: never a line that starts mid-sentence or continues something said
  earlier ("Or what class you want to play", "but the harness that I...", "really what you're
  looking for is..."), never a line that needs an earlier line to make sense ("That's why it
  crashes"). Only segments marked [ok opener] in the list qualify.
- card_text: a headline for this hook, max 6 words, punchy, no hashtags, no emojis
  (used to write the post caption; it is NOT shown in the video).
- angle: the psychological lever (curiosity gap, bold claim, number, contrarian, pain point).
- why: one sentence.
Give {n} options that use DIFFERENT angles.
JSON schema: {{"options": [{{"spoken_id": int|null, "card_text": str, "angle": str,
"why": str}}]}}"""


def run(ctx) -> None:
    tr = read_json(ctx.out("transcribe") / "transcript.json")
    cuts = read_json(ctx.out("cut") / "cuts.json")
    removed_ids = {r["id"] for r in cuts["llm_removed"]} - set(cuts.get("force_keep", []))
    kept = [s for s in tr["segments"] if s["id"] not in removed_ids]
    listing = "\n".join(f"{s['id']}: ({s['end'] - s['start']:.1f}s)"
                        f"{' [ok opener]' if is_good_opener(s['text']) else ''} {s['text']}" for s in kept)

    reply = chat_json(ctx.model, SYSTEM.format(n=4),
                      f"Topic: {cuts.get('topic', '')}\nKept transcript:\n{listing}",
                      log=ctx.log)
    valid_ids = {s["id"] for s in kept}
    options = []
    for i, o in enumerate(reply.get("options", [])[:5]):
        sid = o.get("spoken_id")
        text = next((s["text"] for s in kept if s["id"] == sid), None)
        if sid is not None and (text is None or not is_good_opener(text)):
            ctx.log(f"hook #{i}: line {sid} is not a complete opening thought ({text!r}) - natural opening kept")
            ctx.decide(f"hook option #{i}: line to open with", "natural opening (line vetoed)",
                       "not a kept line" if text is None else
                       "the line continues an earlier thought or is too short to stand alone",
                       "is_good_opener", proposed_line=o.get("spoken_id"), text=text)
            sid = None
        else:
            ctx.decide(f"hook option #{i}: line to open with", sid if sid is not None else "natural opening",
                       str(o.get("why", "")) or "model's choice", "hooks SYSTEM prompt",
                       text=text, card_text=o.get("card_text"), angle=o.get("angle"))
        options.append({
            "id": i,
            "spoken_id": sid if sid in valid_ids else None,
            "spoken_text": next((s["text"] for s in kept if s["id"] == sid), None),
            "card_text": str(o.get("card_text", "")).strip()[:60] or "WAIT FOR IT",
            "angle": o.get("angle", ""),
            "why": o.get("why", ""),
        })
    if not options:
        raise RuntimeError("model returned no hook options")

    out = ctx.dir / "hooks.json"
    write_json(out, {"options": options})
    sel = ctx.project.state.get("selected_hook")
    if sel is None or sel >= len(options):
        ctx.project.update(selected_hook=0)
        sel = 0
    ctx.decide("hook used", f"option #{sel}", "the first option unless you picked another in the GUI",
               None, spoken_id=options[sel]["spoken_id"], spoken_text=options[sel]["spoken_text"],
               card_text=options[sel]["card_text"])
    for o in options:
        ctx.log(f"#{o['id']} {o['card_text']!r}  spoken={o['spoken_id']}  ({o['angle']})")
    ctx.artifact(out, "hook options")
