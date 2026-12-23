"""12. Post caption: the text under the Reel -> caption.md (editable in the GUI)."""
from .. import audit
from ..core import read_json
from ..llm import chat_json
from ..sources import _plain

SYSTEM = """You write Instagram Reel captions for a creator who posts about local AI
inference and computer science, in their own voice: direct, nerdy, energetic, no fluff,
no corporate tone, max 2 emojis. Structure: a first line that works as a second hook
(it shows before "more"), 2-4 short lines of value/context from the video, a question
or call to action that invites comments, then 5-10 relevant hashtags (mix niche +
broader). Do not invent facts that are not in the transcript.
JSON schema: {"caption": str, "hashtags": [str]}"""


def run(ctx) -> None:
    tl = read_json(ctx.out("assemble") / "timeline.json")
    cuts = read_json(ctx.out("cut") / "cuts.json")
    ovs = read_json(ctx.out("overlay_check") / "overlays.json")["overlays"]
    # a teaser hook is heard again in full later: the script has those words once
    teaser = (tl.get("hook") or {}).get("kind") == "preview"
    script = " ".join(s["text"] for s in tl["sentences"] if not (teaser and s.get("part") == "hook"))
    plot = tl.get("plot") or {}
    goal = {"journey": "the viewer should want to follow the creator's journey",
            "learn": "the viewer learns one thing", "try": "the viewer should want to try this"}.get(plot.get("goal"))
    reply = chat_json(ctx.model, SYSTEM,
                      f"Topic: {cuts.get('topic', '')}\nHook: {(tl.get('hook') or {}).get('card_text', '')}\n"
                      + (f"Goal of the video: {goal}\n" if goal else "") +
                      f"Transcript of the final video:\n{script}", log=ctx.log)
    tags = " ".join("#" + t.lstrip("#").replace(" ", "") for t in reply.get("hashtags", []))
    credits = [f"{_plain(o.get('creator', '')) or 'unknown'} ({_plain(o['license'])}, {o['source']})"
               for o in ovs if o.get("source") in ("openverse", "wikimedia", "pexels") and o.get("license")]
    text = reply.get("caption", "").strip() + "\n\n" + tags
    if credits:
        text += "\n\nImages: " + "; ".join(dict.fromkeys(credits))
    out = ctx.project.dir / "caption.md"
    out.write_text(text.strip() + "\n", encoding="utf-8")
    ctx.log(text[:300])
    audit.decision("post caption", text[:200], "written by the model from the final transcript (see model call)")
    ctx.artifact(out, "post caption")
