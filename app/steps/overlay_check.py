"""9. Overlay Check: a vision model keeps only images that belong.

Stage 1 - titles (text): each window title must state the POINT being made while the window
is on screen, in its own words - never a copy of the spoken phrase (captions show that).
Off-topic, vague or echo titles are rewritten (plus a matching search query and AI prompt).
Stage 2 - images (vision): every candidate is shown to the model with its title and
the spoken words. It must clearly depict the title, fit the speech, be good quality
and not be "AI slop". Failed slots get a retry (web, then AI with a new prompt);
slots that still fail get an explanatory diagram if one adds value (app/overlay_rules.py
rejects placeholders, invented numbers and echoes) - otherwise they are dropped rather than
showing something unrelated. Planned diagrams are drawn directly, like terminals.
Output: assets/NN.png (framed layers), overlays.json (kept + every verdict), check.json
"""
from __future__ import annotations

from ..core import read_json, write_json
from .. import comfy, graphics, history
from pathlib import Path

from .. import audit
from ..llm import chat_json, unload_all, vision_json
from ..overlay_rules import full_worthy, clean_diagram, is_echo, named_things, short_title, uncovered
from ..timing import out_to_src
from .overlays import Pool, gather, write_prompts

TITLE_SYSTEM = """You check overlay windows in a vertical tech Reel (local AI / computer science).
Each window has a TITLE shown in its title bar and SPOKEN = the exact words heard while it is
on screen. Captions already show SPOKEN, so the title must ADD VALUE: state the point being made
at that moment - a takeaway, a definition, an analogy, a warning, a real number - in your own
words, 2-5 words, at most 24 characters. A title that copies 3+ words in a row from SPOKEN is NOT relevant ("AMOUNT OF
PARAMETERS" while someone says "the amount of parameters"). Vague titles ("SECRET TIP", "FOLLOW",
"EXPERTS") or titles about something said at a different moment are NOT relevant either.
A title that names the specific person, company or product being talked about ("SAM ALTMAN",
"LM STUDIO") IS relevant - keep it.
For every window return:
- relevant: does the current title state the point of SPOKEN, specifically and in its own words?
- title: keep it if relevant, else a new 2-5 word UPPERCASE title stating that point
  (e.g. "MODEL = GAME CLASS", "CHECK VRAM FIRST", "BIGGER ISN'T ALWAYS BETTER")
- query: when SPOKEN names a specific person, company, product or model ("Sam Altman", "LM Studio"),
  its exact name; otherwise 1-3 generic words a free photo library would have that show what the
  title MEANS in this AI / computing context
- prompt: a concrete visual description that shows what the title MEANS here (real objects,
  diagrams or scenes; no glowing sci-fi, no robots, no holograms, no text in the image).
  Never a homonym: model "weights" are not gym dumbbells, a game "class" is not a classroom.
JSON schema: {"slots": [{"index": int, "relevant": bool, "title": str, "query": str,
"prompt": str, "why": str}]}"""

LOOK = """You are a strict photo editor. Look at this image carefully. You are NOT told what it is
supposed to show - describe only what is really there, and hunt for defects.
- subject: what it literally shows, 3-8 words
- objects: up to 5 main things visible
- visible_text: the most prominent text you can read, AT MOST 12 words ("" if none) - never
  transcribe whole pages, terminals or lists
- text_heavy: true if text covers a large part of the image (screenshots, documents, terminals)
- garbled_text: true if ANY lettering is misspelled, melted, nonsense or fake-looking
- deformed: true if anything is warped, melted, fused, has extra/missing parts or impossible shapes
- illogical: true if the scene makes no physical sense (objects merging, floating for no reason,
  wrong scale, parts that don't connect) or a viewer could not tell what they are looking at
- ai_look: 0-10, 10 = obvious AI render (plastic sheen, glow, over-smooth, generic sci-fi/neon)
- clarity: 0-10, would a viewer recognise the subject within one second on a phone, shown at a
  quarter of the screen? (cluttered, dark, tiny or confusing = low)
- problems: short list of every flaw you see
JSON: {"subject": str, "objects": [str], "visible_text": str, "text_heavy": bool, "garbled_text": bool, "deformed": bool,
"illogical": bool, "ai_look": int, "clarity": int, "problems": str}"""

MATCH_SYSTEM = """You decide whether pictures fit the windows of a tech Instagram Reel. You cannot see the
pictures: each comes with a careful literal description written by a photo editor who did NOT know
what it was meant to show. Each window has a TITLE (its title bar) and SPOKEN (words heard meanwhile).
Score strictly, 0-10:
- title_match: does the DESCRIBED picture directly show what TITLE names? 10 = anyone reading the title
  instantly sees it; 5 = loosely related or generic tech; 0 = unrelated. A generic circuit board for
  "GPU MEMORY" is at most 5; a graphics card with its memory chips in view is 8+. A clear visual
  metaphor that matches what is being said (a full measuring cup for "CONTEXT LIMIT") can score 7-8.
- speech_match: does it illustrate what SPOKEN says?
Judge MEANING in this AI / computing video, not shared words: a homonym scores 0 on both (gym
dumbbells for model "weights", a classroom for a game "class", a fashion model for an AI "model").
Some pictures were found by searching an exact NAME (SEARCHED="Sam Altman"). The editor cannot
recognise faces or brands, so when the description fits that kind of thing (a man speaking on a stage
for a person; a logo, app window or product shot for a product), it IS that named thing: score
title_match and speech_match 8+ when the window is about it. A specific named picture beats a
generic one.
JSON: {"scores": [{"id": str, "title_match": int, "speech_match": int, "reason": str}]}"""


DIAGRAM_SYSTEM = """Some overlay windows in a vertical tech Reel (local AI / computer science) have no
good picture. Where you can, replace one with an explanatory diagram that shows the POINT being
made - captions already show the words, so never quote SPOKEN. Use ONLY facts and numbers from
SPOKEN; never invent numbers and never write placeholders like "UNKNOWN" or "N/A".
Types (every box at most 5 words):
- "mapping": {"type":"mapping","heading":"<= 6 words","rows":[{"from":"GAME CLASS","to":"AI MODEL"},
   {"from":"CHARACTER STATS","to":"PARAMETERS"}]}  (2-4 rows: an analogy or definition)
- "flow": {"type":"flow","heading":"<= 6 words","steps":["CHECK VRAM","PICK SIZE","RUN IT"]}  (2-4 steps;
   ONLY for a real process or cause->effect chain, never to split a phrase)
- "comparison": {"type":"comparison","heading":"<= 6 words","items":[{"label":"16-BIT","value":16,"text":"16"},
   {"label":"4-BIT","value":4,"text":"4"}]}  (2-3 items, numbers the speaker SAYS drive the bars)
- "list": {"type":"list","heading":"<= 6 words","items":[{"text":"<= 5 words","ok":true}]}  (2-4 points;
   ok:false draws a red X)
- "big_number": {"type":"big_number","value":"26B","unit":"PARAMETERS","note":"<= 5 words"}  (ONLY when
   SPOKEN contains that number)
- "checklist": {"type":"checklist","heading":"<= 6 words","items":["CHECK YOUR VRAM","PICK A 4-BIT QUANT"]}
   (2-5 points the speaker lists as steps, requirements or tips; each gets a red check, animated)
If no diagram would tell the viewer something of value for a window, return "spec": null for it -
the window is dropped, which is better than an empty or repeated phrase.
JSON schema: {"diagrams": [{"index": int, "spec": {...} | null}]}"""


def _diagram_retry(ctx, spec: str, failed: list[dict], report: dict) -> None:
    """Last resort: a poster-style diagram built from the spoken words (no image model)."""
    from .. import graphics, sources
    model = spec if spec.startswith(("llamacpp:", "lmstudio:", "claude:")) else ctx.settings["steps"]["overlay_plan"]
    ctx.status(f"writing explanatory diagrams for {len(failed)} slot(s)")
    listing = "\n".join(f'{s["index"]}: TITLE="{s["title"]}" SPOKEN="{s["spoken"]}"' for s in failed)
    try:
        reply = chat_json(model, DIAGRAM_SYSTEM, listing, log=ctx.log, think=False)
    except Exception as e:
        ctx.log(f"diagram retry failed: {e}")
        return
    specs = {d.get("index"): d.get("spec") for d in reply.get("diagrams", []) if isinstance(d, dict)}
    out_dir = ctx.dir / "assets" / "cand"
    out_dir.mkdir(parents=True, exist_ok=True)
    for s in failed:
        dspec = clean_diagram(specs.get(s["index"]), s["spoken"])                        # CD1-CD6
        if dspec is None:                  # nothing of value to draw: drop the window
            ctx.log(f'#{s["index"]} no diagram of value for "{s["title"]}" - window dropped')
            audit.decision(f'#{s["index"]} fallback diagram', "none - window dropped",
                           "the model returned no diagram that passes the value rules", "CD1-CD6",
                           raw=specs.get(s["index"]), spoken=s["spoken"])
            continue
        if s["layout"] == "full":      # a diagram reads better in a window than full-bleed
            s["layout"] = "top"
            s["rect"] = list(graphics.place("top", tuple(s["face"]) if s.get("face") else None))
        x, y, w, h = s.get("rect") or graphics.LAYOUTS.get(s["layout"], graphics.LAYOUTS["top"])
        img, why = _diagram_body(dspec, (x, y, w, h))
        if img is None:                                                                  # DG4
            ctx.log(f'#{s["index"]} fallback diagram for "{s["title"]}" not used - {why}')
            audit.decision(f'#{s["index"]} fallback diagram', "none - window dropped", why, "DG4",
                           spec=dspec, rect=[x, y, w, h])
            continue
        path = out_dir / f'{s["index"]:02d}_diagram.png'
        img.save(path)
        cand = {"source": "diagram", "kind": "diagram", "license": "generated", "spec": dspec,
                "hash": sources.dhash(img), "path": ctx.project.rel(path),
                "verdict": {"pass": True, "score": 30, "reason": "explanatory diagram of the point"}}
        s["candidates"].append(cand)
        s["pick"] = cand
        report["judgments"].append({"index": s["index"], "title": s["title"], "candidate": cand["path"],
                                    "diagram": dspec, "pass": True})
        ctx.log(f'#{s["index"]} ✓ "{s["title"]}" diagram ({dspec.get("type")})')
        audit.decision(f'#{s["index"]} fallback diagram', dspec.get("type"),
                       "no image passed; this diagram passes the value rules", "CD1-CD6", spec=dspec)


NO_FIT = "diagram does not fit its window"


def _diagram_body(dspec: dict, rect) -> tuple:
    """(window body, None) for a diagram in the window at `rect`, or (None, why) when it cannot
    be shown there. Never raises (DG4): a diagram is dropped, it never fails the step."""
    try:
        _, _, w, h = rect
        body = graphics.diagram(dspec, w - 2 * graphics.BORDER,
                                h - graphics.TITLE_H - graphics.BORDER - graphics.BORDER // 2)
    except Exception as e:
        return None, f"diagram could not be drawn ({type(e).__name__}: {e})"
    return body, (None if body is not None else NO_FIT)


def _diagram_rect(s: dict) -> tuple:
    """The window of a planned diagram (a diagram reads better in a window than full-bleed)."""
    if s["layout"] == "full":
        s["layout"] = "top"
        s["rect"] = list(graphics.place("top", tuple(s["face"]) if s.get("face") else None))
    return tuple(s.get("rect") or graphics.LAYOUTS.get(s["layout"], graphics.LAYOUTS["top"]))


def _mark_unfit_diagrams(diagrams: list[dict]) -> None:
    """slot["no_fit"] = why a planned diagram will not be shown in its window (else None), known
    before the gaps are rescued so a diagram that is about to be dropped covers no time."""
    for s in diagrams:
        dspec = clean_diagram(s.get("spec"), s["spoken"])
        s["no_fit"] = _diagram_body(dspec, _diagram_rect(s))[1] if dspec else None


def _frame_diagrams(ctx, diagrams: list[dict], out_dir: Path, kept: list, dropped: list) -> None:
    """Planned diagrams: real text drawn directly (checked by clean_diagram in the plan).
    Invariant DG4: a diagram with nothing of value, or one that does not fit its window (the
    face-avoiding placement can shrink a window to 40%), is dropped with an audit decision and a
    log line; every other diagram is still shown and this never raises for a diagram."""
    from .. import sources
    for s in diagrams:
        dspec = clean_diagram(s.get("spec"), s["spoken"])
        if dspec is None:
            dropped.append({"index": s["index"], "title": s["title"], "spoken": s["spoken"],
                            "reason": "diagram had nothing of value"})
            audit.decision(f'#{s["index"]} planned diagram "{s["title"]}"', "dropped",
                           "nothing of value after re-checking against the speech", "CD1-CD6")
            continue
        x, y, w, h = _diagram_rect(s)
        body, why = _diagram_body(dspec, (x, y, w, h))
        if body is None:
            dropped.append({"index": s["index"], "title": s["title"], "spoken": s["spoken"], "reason": why})
            audit.decision(f'#{s["index"]} planned diagram "{s["title"]}"', "dropped", why, "DG4",
                           spec=dspec, rect=[x, y, w, h])
            ctx.log(f'#{s["index"]} dropped diagram "{s["title"]}" ({dspec.get("type")}) - {why} '
                    f"(window {w}x{h})")
            continue
        audit.decision(f'#{s["index"]} planned diagram "{s["title"]}"', f"shown ({dspec.get('type')})",
                       "planned by the model and passes the value rules", "CD1-CD6", spec=dspec)
        layer = out_dir / f"{s['index']:02d}.png"
        graphics.overlay_canvas(body, s["layout"], s["title"], (x, y, w, h)).save(layer)
        # the window body as its own picture: the motion step animates `raw` (raw=None -> blank window)
        (out_dir / "cand").mkdir(exist_ok=True)
        raw = out_dir / "cand" / f"{s['index']:02d}_diagram.png"
        body.save(raw)
        kept.append({k: s.get(k) for k in ("index", "start", "end", "layout", "rect", "face", "kind",
                                           "reason", "spoken")}
                    | {"label": s["title"], "raw": ctx.project.rel(raw), "layer": ctx.project.rel(layer), "spec": dspec,
                       "hash": sources.dhash(body), "source": "diagram", "license": "generated",
                       "query": str(dspec)[:80]})
        ctx.artifact(layer, f'{s["index"]:02d} {s["title"]} (diagram)')


def _full_ok(c: dict, root: Path) -> tuple[bool, str]:
    """full_worthy (FW1-FW5) for a checked candidate; `root` = the project folder."""
    from PIL import Image
    try:
        w, h = Image.open(root / c["path"]).size
    except Exception:
        return False, "picture could not be opened"
    kind = c.get("source") if c.get("source") in ("screenshot", "diagram") else c.get("kind", "")
    return full_worthy(w, h, c.get("verdict"), kind)


def _face_boxes(ctx, tl: dict, slots: list[dict]) -> None:
    """slot['face'] = union of the speaker's face boxes (1080x1920 frame) while it is on screen."""
    import cv2
    from ..core import ASSETS
    video = ctx.out("reframe") / "reframed.mp4"
    model = ASSETS / "models" / "yunet.onnx"
    if not video.exists() or not model.exists():
        return
    from .. import faces as face_finder
    from .. import gpu
    from ..media import frames, video_info
    fps = tl.get("fps", 30)

    def src_frame(t: float):
        return out_to_src(tl["clips"], int(t * fps))         # invariant TM1

    # the four moments of every window, as frame numbers of the reframed video
    wanted = [[src_frame(s["start"] + (s["end"] - s["start"]) * k / 3 - (0.02 if k == 3 else 0)) for k in range(4)]
              for s in slots]
    numbers = sorted({n for row in wanted for n in row if n is not None})
    if not numbers:
        return
    info = video_info(video)
    size = (info["width"], info["height"])
    gpu.make_room(gpu.vram_mb(decode=[size], torch=True), ctx.log)
    det = face_finder.detector((540, 960), 0.6, 0.3, 50, ctx.log)

    def look(on_gpu: bool) -> dict:
        """The biggest face in each wanted frame: one pass over the video, decoded by ffmpeg (on
        the graphics card first), only the wanted frames handed over."""
        seen = {}
        for n, frame in zip(numbers, frames(video, size, on_gpu, purpose="read the frames the windows are placed by",
                                            numbers=numbers)):
            _, faces = det.detect(cv2.resize(frame, (540, 960)))
            if faces is not None and len(faces):
                x, y, w, h = (float(v) * 2 for v in max(faces, key=lambda f: f[2] * f[3])[:4])
                seen[n] = (x, y, x + w, y + h)
        return seen

    seen = gpu.first("video", "the reframed video is decoded to find the speaker's face", look, ctx.log)
    face_finder.release()
    for s, row in zip(slots, wanted):
        boxes = [seen[n] for n in row if n in seen]
        if boxes:
            x0, y0 = min(b[0] for b in boxes), min(b[1] for b in boxes)
            x1, y1 = max(b[2] for b in boxes), max(b[3] for b in boxes)
            s["face"] = [int(x0), int(y0), int(x1 - x0), int(y1 - y0)]


def _place(ctx, slots: list[dict]) -> None:
    """Move/shrink windows off the speaker's face and off each other."""
    placed: list[dict] = []
    moved = 0
    for s in sorted(slots, key=lambda x: x["start"]):
        avoid = [p["rect"] for p in placed if p["start"] < s["end"] and s["start"] < p["end"]
                 and p["layout"] != "full"]
        s["rect"] = list(graphics.place(s["layout"], tuple(s["face"]) if s.get("face") else None, avoid))
        if s["layout"] != "full" and tuple(s["rect"]) != graphics.LAYOUTS[s["layout"]]:
            moved += 1
        placed.append(s)
    if moved:
        ctx.log(f"moved/resized {moved} window(s) so they don't cover the speaker's face")


def _spoken(words: list[dict], s: float, e: float) -> str:
    return " ".join(w["w"] for w in words if w["e"] >= s - 0.8 and w["s"] <= e + 0.3)


def _rescue_gaps(ctx, slots, terms, diagrams, dur: float, cfg: dict) -> None:
    """If dropping weak images left a hole longer than max_silence, put back the best image that
    was nearly good enough in that hole: no flaws (garbled, deformed, illogical, too AI-looking)
    and a real match to its title (>= 3 of 10; a homonym scores 0 and never comes back)."""
    limit = cfg.get("max_silence", 10.0)

    def live():
        return ([(s["start"], s["end"]) for s in slots if s.get("pick")] + [(s["start"], s["end"]) for s in terms]
                + [(s["start"], s["end"]) for s in diagrams
                   if clean_diagram(s.get("spec"), s["spoken"]) and not s.get("no_fit")])

    for _ in range(len(slots)):
        holes = uncovered(live(), dur, limit)
        if not holes:
            return
        best = None
        for s in slots:
            if s.get("pick") or not any(s["start"] < b and s["end"] > a for a, b in holes):
                continue
            for c in s["candidates"]:
                v = c.get("verdict") or {}
                if v.get("flaws") or v.get("title_match", 0) < 3 or v.get("speech_match", 0) < 2:
                    continue
                if best is None or v.get("score", 0) > best[1]["verdict"].get("score", 0):
                    best = (s, c)
        if best is None:
            break
        s, c = best
        s["pick"] = c
        audit.decision(f'#{s["index"]} rescued near miss', Path(c.get("path", "")).name or "image",
                       f"no image passed, but without one {s['start']:.1f}s sits in a gap longer than {limit:.0f}s; "
                       f"best flaw-free candidate (title {c['verdict'].get('title_match')}, speech "
                       f"{c['verdict'].get('speech_match')})", "max_silence, UC1-UC4", title=s["title"])
        ctx.log(f'#{s["index"]} kept "{s["title"]}" after all ({c["verdict"].get("score")} pts) - otherwise '
                f"{s['start']:.1f}s would sit in a gap longer than {limit:.0f}s")


def _hold_gaps(ctx, kept: list[dict], dur: float, cfg: dict) -> None:
    """Last resort: hold the overlay before a hole on screen longer (up to 6 s in all) and start the
    one after it earlier (by up to 2 s), so the hole shrinks. Logs any hole still too long."""
    limit = cfg.get("max_silence", 10.0)
    kept.sort(key=lambda r: r["start"])
    for a, b in uncovered([(k["start"], k["end"]) for k in kept], dur, limit):
        before = [k for k in kept if abs(k["end"] - a) < 1e-6]
        after = [k for k in kept if abs(k["start"] - b) < 1e-6]
        need = (b - a) - limit
        if before:
            k = before[0]
            grow = min(need, k["start"] + 6.0 - k["end"], dur - 0.2 - k["end"])
            if grow > 0:
                k["end"] = round(k["end"] + grow, 2)
                need -= grow
        if need > 0 and after:
            k = after[0]
            grow = min(need, 2.0)
            k["start"] = round(k["start"] - grow, 2)
            need -= grow
        audit.decision(f"gap {a:.1f}-{b:.1f}s", "closed" if need <= 1e-6 else f"still {need + limit:.1f}s empty",
                       "held the overlay before it up to 6s and/or started the next one up to 2s early",
                       "max_silence", before=[k.get("label") for k in before], after=[k.get("label") for k in after])
        if need > 1e-6:
            ctx.log(f"WARNING {a:.1f}-{b:.1f}s has nothing on screen for {b - a:.1f}s (limit {limit:.0f}s)")
        else:
            ctx.log(f"held neighbouring overlays longer to close the {a:.1f}-{b:.1f}s gap")


def run(ctx) -> None:
    slots = read_json(ctx.out("overlays") / "candidates.json")["slots"]
    tl = read_json(ctx.out("assemble") / "timeline.json")
    cfg = ctx.settings["overlays"]
    spec = ctx.model or "none"
    min_rel, min_q = cfg.get("min_relevance", 6), cfg.get("min_quality", 5)
    image_engine = ctx.settings["steps"].get("overlays", "none")
    for s in slots:
        s["spoken"] = _spoken(tl["words"], s["start"], s["end"])
        s["title"] = s["label"]
    ctx.status("finding the speaker's face under each window")
    try:
        _face_boxes(ctx, tl, slots)
    except Exception as e:
        ctx.log(f"face check skipped: {e}")
    _place(ctx, slots)          # terminals too, so images and terminals avoid each other
    terms = [s for s in slots if s.get("kind") == "terminal"]
    diagrams = [s for s in slots if s.get("kind") == "diagram"]
    slots = [s for s in slots if s.get("kind") not in ("terminal", "diagram")]

    report = {"titles": [], "judgments": []}
    if spec == "none":
        ctx.log("vision check disabled (model 'none') - using first candidate of each slot")
    else:
        # ---- stage 1: titles vs. speech
        listing = "\n".join(f'{s["index"]}: TITLE="{s["title"]}" SPOKEN="{s["spoken"]}"' for s in slots)
        reply = chat_json(spec, TITLE_SYSTEM, f"Topic: {read_json(ctx.out('cut') / 'cuts.json').get('topic', '')}\n{listing}",
                          log=ctx.log, think=False)
        fixes = {r.get("index"): r for r in reply.get("slots", []) if isinstance(r, dict)}
        for s in slots:
            f = fixes.get(s["index"])
            if not f:
                continue
            new_title = short_title(f.get("title") or s["title"])               # ST1-ST4: whole words
            if is_echo(new_title, s["spoken"]):           # EC1-EC3: never swap in an echo
                new_title = s["title"]
            # a title naming the specific person/product being talked about ("SAM ALTMAN") is
            # exactly what the window should show - never rewrite it into a generic phrase
            named = [n.upper() for n in named_things(s["spoken"])]
            if any(n in s["title"].upper() for n in named) and not any(n in new_title for n in named):
                new_title = s["title"]
            if (not f.get("relevant", True) or is_echo(s["title"], s["spoken"])) and new_title != s["title"]:
                ctx.log(f'#{s["index"]} title "{s["title"]}" -> "{new_title}" ({f.get("why", "")})')
                audit.decision(f'#{s["index"]} window title', new_title,
                               str(f.get("why") or "the old title did not state the point of what is said"),
                               "TITLE_SYSTEM + EC1-EC3", old=s["title"], spoken=s["spoken"])
                report["titles"].append({"index": s["index"], "old": s["title"], "new": new_title,
                                         "why": f.get("why", "")})
                s["title"] = new_title
            names = named_things(s["spoken"])          # NT1-NT4: a named thing beats generic words
            s["retry_query"] = (names[0] if names else None) or f.get("query") or s.get("query") or new_title.lower()
            s["retry_prompt"] = f.get("prompt") or s.get("prompt") or new_title.lower()
        ctx.progress(0.1)

    max_ai_look = cfg.get("max_ai_look", 6)
    match_model = spec if spec.startswith(("llamacpp:", "lmstudio:", "claude:")) else ctx.settings["steps"]["overlay_plan"]

    def judge(batch: list[dict], label: str = "") -> None:
        """Blind look at every unchecked candidate, then one strict title/speech match call.
        Sets slot['pick'] to the best passing candidate (or leaves None)."""
        todo = [(s, c) for s in batch for c in s["candidates"] if not c.get("verdict")]
        if spec == "none":
            for s, c in todo:
                c["verdict"] = {"pass": True, "score": 0, "reason": "unchecked"}
        else:
            for k, (s, c) in enumerate(todo):
                ctx.status(f'{label}looking at image {k + 1}/{len(todo)} for "{s["title"]}" (blind)')
                try:
                    look = vision_json(spec, LOOK, ctx.project.dir / c["path"], log=ctx.log)
                    if isinstance(look, list):       # some replies wrap the object in a list
                        look = next((x for x in look if isinstance(x, dict)), {})
                    c["look"] = look if isinstance(look, dict) else {}
                except Exception as e:
                    ctx.log(f'#{s["index"]} vision look failed: {e}')
                    c["verdict"] = {"pass": False, "score": 0, "reason": f"vision failed: {e}"}
            looked = [(s, c) for s, c in todo if c.get("look")]
            scores = {}
            if looked:
                ctx.status(f"{label}matching {len(looked)} image description(s) to titles + speech")
                lines = []
                for n, (s, c) in enumerate(looked):
                    lk = c["look"]
                    named = c.get("source") in ("openverse", "wikimedia", "pexels") and c.get("query") and \
                        str(c["query"]).lower() in {nm.lower() for nm in named_things(s["spoken"])}
                    lines.append(f'id {n}: TITLE="{s["title"]}" SPOKEN="{s["spoken"]}" '
                                 + (f'SEARCHED="{c["query"]}" ' if named else "")
                                 + f'PICTURE: {lk.get("subject", "")}; '
                                 f'objects: {", ".join(map(str, lk.get("objects", [])[:5]))}'
                                 + (f'; text in picture: "{lk.get("visible_text")}"' if lk.get("visible_text") else ""))
                try:
                    reply = chat_json(match_model, MATCH_SYSTEM, "\n".join(lines), log=ctx.log, think=False)
                    scores = {str(r.get("id")): r for r in reply.get("scores", []) if isinstance(r, dict)}
                except Exception as e:
                    ctx.log(f"match call failed: {e}")
            for n, (s, c) in enumerate(looked):
                lk, m = c["look"], scores.get(str(n), {})
                tm, sm = int(m.get("title_match", 0) or 0), int(m.get("speech_match", 0) or 0)
                clar, ai = int(lk.get("clarity", 0) or 0), int(lk.get("ai_look", 0) or 0)
                flaws = [k for k in ("garbled_text", "deformed", "illogical") if lk.get(k)]
                if c.get("kind") == "ai" and ai > max_ai_look:
                    flaws.append(f"ai_look {ai}")
                v = {**lk, "title_match": tm, "speech_match": sm, "quality": clar,
                     "slop": bool(flaws), "flaws": flaws, "reason": m.get("reason", "")}
                v["pass"] = not flaws and tm >= min_rel and sm >= min_rel - 1 and clar >= min_q
                v["score"] = tm * 2 + sm + clar + (10 - ai) // 2
                c["verdict"] = v
                audit.decision(f'#{s["index"]} image check {Path(c["path"]).name}', "pass" if v["pass"] else "fail",
                               (f'flaws: {", ".join(flaws)}' if flaws else
                                f'title match {tm} (need {min_rel}), speech match {sm} (need {min_rel - 1}), '
                                f'clarity {clar} (need {min_q})') + (f' - {v["reason"]}' if v.get("reason") else ""),
                               "LOOK + MATCH_SYSTEM thresholds", title=s["title"], sees=lk.get("subject"),
                               score=v["score"], ai_look=ai, source=c.get("source"))
                ctx.log(f'#{s["index"]} {"✓" if v["pass"] else "✗"} "{s["title"]}" {c["source"]}: '
                        f'sees "{lk.get("subject", "")}" · title {tm} speech {sm} clarity {clar} ai {ai}'
                        f'{" REJECT " + ",".join(flaws) if flaws else ""} - {v["reason"][:80]}')
                report["judgments"].append({"index": s["index"], "title": s["title"], "candidate": c["path"], **v})
        for s in batch:
            ok = [c for c in s["candidates"] if c.get("verdict", {}).get("pass")]
            if s["layout"] == "full":          # a full-screen slot prefers a picture fit to fill it (FW1-FW5)
                fit = [c for c in ok if _full_ok(c, ctx.project.dir)[0]]
                ok = fit or ok
            s["pick"] = max(ok, key=lambda c: c["verdict"]["score"]) if ok else None

    judge(slots)
    ctx.progress(0.55)

    # ---- retries for slots with nothing acceptable
    pool = Pool(ctx.project.slug, cfg["history_videos"])
    for s in slots:
        for c in s["candidates"]:
            pool.add(c["hash"], c.get("url"))
    failed = [s for s in slots if s.get("pick") is None]
    if failed and spec != "none":
        ctx.log(f"retrying {len(failed)} slot(s) with web images for the checked titles")
        for s in failed:
            ctx.status(f'web retry for "{s["title"]}"')
            s["candidates"] += gather(ctx, {**s, "label": s["title"], "query": s["retry_query"]},
                                      "web", 3, pool, tag="r1")
        judge(failed, "web retry: ")
        ctx.progress(0.7)
        failed = [s for s in slots if s.get("pick") is None]
        if failed and image_engine.startswith("comfyui"):
            retry = [{**s, "label": s["title"], "prompt": s["retry_prompt"]} for s in failed]
            write_prompts(ctx, retry, match_model)
            retry = [r for r in retry if not r.get("skip_ai")]
            if retry:
                ctx.log(f"retrying {len(retry)} slot(s) with new detailed AI prompts")
                unload_all(ctx.log)
                comfy.ensure_running(ctx.log)
                by_index = {s["index"]: s for s in failed}
                for r in retry:
                    ctx.status(f'generating a new image for "{r["title"]}"')
                    by_index[r["index"]]["candidates"] += gather(ctx, r, "ai", 2, pool, tag="r2")
                comfy.free()
                judge(failed, "AI retry: ")
        ctx.progress(0.85)
        failed = [s for s in slots if s.get("pick") is None]
        if failed:
            _diagram_retry(ctx, spec, failed, report)
    ctx.progress(0.9)

    # ---- never more than max_silence s with nothing on screen (UC1-UC4)
    _mark_unfit_diagrams(diagrams)
    _rescue_gaps(ctx, slots, terms, diagrams, tl["duration"], cfg)

    # ---- frame the winners
    out_dir = ctx.dir / "assets"
    out_dir.mkdir(exist_ok=True)
    kept, dropped = [], []
    used = []
    from PIL import Image
    for s in slots:
        c = s.get("pick")
        if c is None or (c.get("kind") != "diagram" and any(history.hamming(c["hash"], h) <= 8 for h in used)):
            dropped.append({"index": s["index"], "title": s["title"], "spoken": s["spoken"],
                            "reason": "no candidate passed the check"})
            ctx.log(f'#{s["index"]} dropped "{s["title"]}" - nothing relevant enough')
            audit.decision(f'#{s["index"]} window "{s["title"]}"', "dropped",
                           "no candidate passed the check" if c is None else "the picked image repeats one already used",
                           None, spoken=s["spoken"])
            continue
        used.append(c["hash"])
        audit.decision(f'#{s["index"]} window "{s["title"]}"', f'shown: {Path(c["path"]).name}',
                       "best-scoring candidate that passed the check" if c.get("verdict", {}).get("pass") else
                       "rescued near miss (see above)", None, score=c.get("verdict", {}).get("score"),
                       source=c.get("source"), url=c.get("url"), start=s["start"], end=s["end"], layout=s["layout"])
        img = Image.open(ctx.project.dir / c["path"]).convert("RGB")
        if s["layout"] == "full":
            fit, why = _full_ok(c, ctx.project.dir)
            audit.decision(f'#{s["index"]} full screen "{s["title"]}"', "kept full screen" if fit else "shown in a window",
                           why, "full_worthy FW1-FW5", size=list(img.size), source=c.get("source"))
            if not fit:                      # still shown - in a window, where it reads well
                ctx.log(f'#{s["index"]} "{s["title"]}" not good enough for full screen ({why}) - shown in a window')
                s["layout"] = "top"
                s["rect"] = list(graphics.place("top", tuple(s["face"]) if s.get("face") else None))
        layer = out_dir / f"{s['index']:02d}.png"
        graphics.overlay_canvas(img, s["layout"], s["title"], tuple(s["rect"]) if s.get("rect") else None).save(layer)
        kept.append({k: s.get(k) for k in ("index", "start", "end", "layout", "rect", "face", "kind", "query", "prompt",
                                           "reason", "spoken")}
                    | {"label": s["title"], "raw": c["path"], "layer": ctx.project.rel(layer), "hash": c["hash"],
                       "check": c.get("verdict", {}),
                       **({"spec": c["spec"]} if c.get("spec") else {}),     # a fallback diagram (e.g. checklist)
                       **{k: c.get(k, "") for k in ("source", "url", "license", "creator", "landing")}})
        ctx.artifact(layer, f'{s["index"]:02d} {s["title"]}')

    # ---- terminal inserts: no image to check; the static layer is the PNG fallback
    from .. import sources
    for s in terms:
        x, y, w, h = s["rect"]
        body = graphics.terminal_body(s.get("lines") or [], w - 2 * graphics.BORDER,
                                      h - graphics.TITLE_H - graphics.BORDER - graphics.BORDER // 2)
        layer = out_dir / f"{s['index']:02d}.png"
        graphics.overlay_canvas(body, s["layout"], s["title"], tuple(s["rect"])).save(layer)
        kept.append({k: s.get(k) for k in ("index", "start", "end", "layout", "rect", "face", "kind", "lines",
                                           "reason", "spoken")}
                    | {"label": s["title"], "raw": None, "layer": ctx.project.rel(layer),
                       "hash": sources.dhash(body), "source": "terminal", "license": "generated",
                       "query": "|".join(l["text"] for l in s.get("lines") or [])[:80]})
        ctx.artifact(layer, f'{s["index"]:02d} {s["title"]} (terminal)')
    # ---- planned diagrams: drawn directly; one that does not fit its window is dropped (DG4)
    _frame_diagrams(ctx, diagrams, out_dir, kept, dropped)
    _hold_gaps(ctx, kept, tl["duration"], cfg)
    kept.sort(key=lambda r: r["start"])

    write_json(ctx.dir / "overlays.json", {"overlays": kept, "dropped": dropped})
    write_json(ctx.dir / "check.json", report)
    history.record(ctx.project.slug, {
        "keys": [(r.get("query") or r.get("prompt") or r.get("url") or "")[:80] for r in kept] + [r["label"] for r in kept],
        "hashes": [r["hash"] for r in kept],
        "urls": [r["url"] for r in kept if r.get("url")],
        "layouts": [r["layout"] for r in kept]})
    ctx.log(f"kept {len(kept)}/{len(slots) + len(terms) + len(diagrams)} overlays "
            f"({len(terms)} terminal, {len(diagrams)} planned diagram), "
            f"{len(report['titles'])} titles rewritten, "
            f"{len(dropped)} dropped")
    ctx.artifact(ctx.dir / "overlays.json", "kept overlays + verdicts")
    ctx.artifact(ctx.dir / "check.json", "every title fix + image verdict")
