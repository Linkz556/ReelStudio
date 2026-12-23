"""7. Overlay plan: what appears when, where, and where it comes from.

Overlays highlight POINTS OF VALUE - a takeaway, a definition, an analogy, a comparison, a
process, a real number - in the model's own words. Captions already show what is said, so an
overlay never repeats the spoken phrase (app/overlay_rules.py checks titles and diagrams).
Kinds: image (web / ai / screenshot), terminal, and diagram (an explanatory graphic with real
text, drawn without any image model).
The LLM proposes; deterministic rules then enforce your constraints:
one overlay starting every 2-5 s, the reel's PACE (focus: one overlay at a time, each at least
2.5 s; fast: up to two at once, each at least 1.5 s - settings overlays.pace, or in "auto" the
model's own answer, focus when it gives none), only occasional full-screen cutaways, no
repeated query/prompt in this video, and nothing that copies the last 3 videos.
Output: overlay_plan.json (editable before 'overlays'), with the pace and the model's reason.
"""
from ..core import read_json, write_json
from ..history import recent
from .. import audit
from ..layout_rules import MAX_DELAY, PACES, PICTURE_FULL_MAX, pace_of
from ..llm import chat_json
from ..overlay_rules import (clean_diagram, cover_cuts, diagram_key, fill_windows, is_echo, named_things,
                             short_title, uncovered)

LAYOUTS = ["top", "top_left", "top_right", "mid_left", "mid_right", "full"]
KINDS = ["web", "ai", "screenshot", "terminal", "diagram"]
MAX_LABEL = 28         # window title characters (cut between words, overlay_rules.short_title)
MAX_TERM_LINES, MAX_TERM_CHARS = 6, 120
FIRST_START = 0.5      # earliest overlay start (s): let the first words land on the face

SYSTEM = """You plan on-screen overlays for a {dur:.0f}s vertical talking-head Reel about local AI
inference / computer science. Captions already show every spoken word, so an overlay must ADD
VALUE: it highlights the point being made - the takeaway, a definition, an analogy, a
comparison, a process, or a real number the speaker gives - so a viewer remembers it.
NEVER put the speaker's own phrase on screen. Paraphrase into the point:
  said "models being different in the amount of parameters ... like choosing your class"
  -> label "MODEL SIZE = YOUR CLASS", a mapping diagram GAME CLASS -> AI MODEL,
     CHARACTER STATS -> PARAMETERS - not "AMOUNT OF PARAMETERS".
Viewers need a constant attention grabber: put something new on screen every {gmin:.0f}-{gmax:.0f}
seconds from start to end - NEVER leave more than {gmax:.0f} seconds with nothing on screen. When
the talk is an example or a story (game classes, swords, magic), show it: a photo of the thing, an
illustration, or a diagram of the analogy. Overlays start on the words they illustrate.
The speaker's face is in the middle; captions are in the lower third.
{pace}
For each overlay give:
- start, end: seconds ({show}; the first overlay can start at 0.5s)
- layout: one of {layouts}. Windows are wide (more than half the screen) so they can be read on a
  phone. "full" = full-screen cutaway: use it at most {maxfull} times,
  only at a big moment, max 2s. A full-screen picture is the biggest attention grab in the reel:
  use it ONLY for one concrete, instantly recognisable thing that is named right then (a person,
  a product, a place, a striking object) - kind "web" with its exact name or kind "ai" with a
  vivid photo prompt. Never full for a diagram, screenshot, terminal, text or an abstract idea.
- kind:
  "diagram" - an explanatory graphic with real text: the best choice for analogies, comparisons,
     processes, definitions and numbers. Use it for the key ideas (about a third of overlays when
     the speaker explains something). Give "spec", one of:
       {{"type":"mapping","heading":"<=6 words","rows":[{{"from":"GAME CLASS","to":"AI MODEL"}},...]}}
          (2-4 rows: an analogy or definition, THIS -> THAT)
       {{"type":"flow","heading":"<=6 words","steps":["CHECK VRAM","PICK SIZE","RUN IT"]}}
          (2-4 steps of a real process or cause -> effect)
       {{"type":"comparison","heading":"<=6 words","items":[{{"label":"8 GB GPU","value":8,"text":"8 GB"}},...]}}
          (2-3 items, numeric value drives the bar; only numbers the speaker says)
       {{"type":"list","heading":"<=6 words","items":[{{"text":"<=5 words","ok":true}},...]}}
          (2-4 points; ok:false draws a red X - e.g. what goes wrong)
       {{"type":"big_number","value":"26B","unit":"PARAMETERS","note":"<=5 words"}}
          (ONLY when the speaker says that number)
       {{"type":"checklist","heading":"<=6 words","items":["CHECK YOUR VRAM","PICK A QUANT"]}}
          (2-5 steps, requirements or tips the speaker lists - each gets an animated red check)
     Every box is at most 5 words and states the point; never a placeholder like "UNKNOWN".
  "web" - a real photo found by search (hardware, logos, people, places).
  "screenshot" - a real public web page: GitHub repo or Hugging Face model page - give url.
  "ai" - a generated illustration for an idea or metaphor.
  "terminal" - an animated terminal that types real shell commands, when the speaker talks
     about running, installing, benchmarking or configuring something; at most {maxterm} per
     video, show 2.5-4s. Give "lines": [{{"kind": "cmd" | "out", "text": str}}], 2-5 lines: real,
     correct commands (llama.cpp / llama-server, nvidia-smi, ollama, huggingface-cli, pip, git...).
     "out" lines may only contain numbers or facts the speaker says; if none, only "cmd" lines.
- SPECIFIC beats generic: when the speaker names a person, company, product, app, model or piece of
  hardware ("Sam Altman", "OpenAI", "LM Studio", "Gemma 4", "RTX 5080"), the overlay shows THAT
  thing: kind "web" with query = the exact name (people, companies, hardware) or "screenshot" with
  its real page (apps, GitHub repos, Hugging Face models). Never "ai" for a real person.
- query (web: the exact name of the thing named; only when nothing specific is named, 1-3 GENERIC
  words a free photo library has, e.g. "graphics card", "server rack"),
  url (screenshot), or prompt (ai: vivid, specific, visual description, no text in the image).
  Images show the MEANING in this AI / computing context, never a homonym: model "weights" are
  not gym dumbbells, a game "class" is not a classroom, a "model" is not a fashion model.
- label: the window title, 2-5 words UPPERCASE, at most 24 characters, that state the POINT in your own words (a
  takeaway, an equation like "MODEL = GAME CLASS", a warning like "CHECK VRAM FIRST"). It must
  not copy 3+ words in a row from what is said. No vague titles ("SECRET TIP", "FOLLOW").
- reason: the point it highlights and the words it belongs to.
Be varied: mix kinds, avoid generic stock imagery, avoid repeating ideas.
{avoid}
JSON schema: {{{pace_schema}"overlays": [{{"start": num, "end": num, "layout": str, "kind": str,
"query": str, "url": str, "prompt": str, "spec": object, "lines": [{{"kind": str, "text": str}}],
"label": str, "reason": str}}]}}"""

PACE_AUTO = """First decide the PACE of this reel and answer it as "pace" with a short "pace_reason":
  "focus" - an explanation, a tutorial, step by step: ONE overlay at a time, each on screen
     2.5-4 s, so the viewer can read it; overlays never overlap.
  "fast" - a story, a list, hype: quick cuts, each overlay 1.5-4 s; sometimes (not always) two
     overlap: then one is a top layout (top, top_left, top_right) and the other a mid layout
     (mid_left, mid_right), one above the other.
When in doubt, "focus"."""
PACE_FIXED = {
    "focus": """The pace of this reel is FOCUS: ONE overlay at a time, each on screen 2.5-4 s, so the viewer can
read it; overlays never overlap.""",
    "fast": """The pace of this reel is FAST: quick cuts, each overlay 1.5-4 s; sometimes (not always) two
overlap: then one is a top layout (top, top_left, top_right) and the other a mid layout
(mid_left, mid_right), one above the other."""}
PAIR = {"top": "mid_right", "top_left": "mid_right", "top_right": "mid_left",
        "mid_left": "top_right", "mid_right": "top_left"}      # two at once: one above the other


GAP_SYSTEM = """You plan on-screen overlays for a vertical talking-head Reel about local AI.
These moments have NOTHING on screen yet and viewers will scroll away. Give exactly one overlay
for EACH window listed, inside its start-end, that grabs attention AND fits what is said there.
Captions already show the words, so never repeat the spoken phrase: the label (2-5 words, max 24 characters,
UPPERCASE) states the point or names the thing in your own words.
Prefer kind "web" (a real photo of the thing talked about: give query = its exact name when the
speaker names a person, company, product or model, e.g. "Sam Altman"; else 1-3 generic words a
free photo library has) or "ai" (an illustration of the idea or example: give prompt, a concrete
visual scene, no text in the image). Use "diagram" (with "spec", same types as before: mapping
2-4 rows, flow 2-4 steps, list 2-4 items, checklist 2-5 steps or tips, comparison, big_number with a SPOKEN number) only when
it explains something. Images show the MEANING in this AI / computing context, never a homonym.
Layout: one of {layouts} except "full".
JSON schema: {{"overlays": [{{"window": int, "start": num, "end": num, "layout": str, "kind": str,
"query": str, "prompt": str, "spec": object, "label": str, "reason": str}}]}}"""


def _term_lines(raw) -> list[dict]:
    """Sanitise LLM terminal lines: known kinds, non-empty, single-line, bounded size."""
    out = []
    for ln in raw if isinstance(raw, list) else []:
        if not isinstance(ln, dict):
            continue
        text = " ".join(str(ln.get("text", "")).split())[:MAX_TERM_CHARS]
        if text:
            out.append({"kind": "out" if ln.get("kind") == "out" else "cmd", "text": text})
    return out[:MAX_TERM_LINES]


def _spoken_at(words: list[dict], s: float, e: float) -> str:
    return " ".join(w["w"] for w in words if w["e"] >= s - 0.8 and w["s"] <= e + 0.3)


def _start(o) -> float:
    try:
        return float(o.get("start", 0))
    except (TypeError, ValueError):
        return 0.0


def _enforce(items: list[dict], dur: float, cfg: dict, log, words: list[dict] | None = None,
             pace: str = "fast") -> list[dict]:
    """The model's overlays -> the plan. Besides the value rules (echo, duplicates, terminals,
    full screens, min_gap) it keeps the reel's pace (layout_rules.PACES):
      PC1  focus: no two overlays overlap in time, each lasts >= 2.5 s - one that starts while
           another is up waits for it (at most MAX_DELAY) or is dropped
      PC2  fast: at most two at once (a top layout with a mid layout), each >= 1.5 s
      PL1  every overlay lies inside [FIRST_START, dur - 0.2] and lasts at most 4 s
    overlay_check keeps the same pace once it knows where the face is (layout_rules.arrange)."""
    rule = PACES[pace if pace in PACES else "focus"]
    min_show, max_live = rule["min_show"], rule["max_live"]
    items = sorted((o for o in items if isinstance(o, dict)), key=_start)
    out, seen, fulls, terms = [], set(), 0, 0
    last_start = -99.0
    for o in items:
        try:
            s, e = float(o["start"]), float(o["end"])
        except (KeyError, TypeError, ValueError):
            continue
        if not (s == s and e == e):
            continue
        s = max(s, FIRST_START)
        if max_live == 1:                                 # PC1: wait for the overlay that is still up
            busy = [x["end"] for x in out if x["end"] > s]
            if busy:
                if max(busy) - s > MAX_DELAY:
                    audit.decision(f"overlay at {s:.1f}s: {o.get('kind')} {o.get('label', '')!r}", "dropped",
                                   f"another overlay is on screen until {max(busy):.1f}s (one at a time)", "PC1")
                    continue
                s = max(busy)
        e = min(max(e, s + min_show), s + 4.0, dur - 0.2)
        if e - s < min_show - 1e-9:
            continue
        kind = o.get("kind") if o.get("kind") in KINDS else "web"
        layout = o.get("layout") if o.get("layout") in LAYOUTS else "top"
        lines = _term_lines(o.get("lines")) if kind == "terminal" else []
        spoken = _spoken_at(words or [], s, e)
        spec = clean_diagram(o.get("spec"), spoken) if kind == "diagram" else None      # CD1-CD6
        if kind == "diagram":
            if spec is None:
                log(f"drop diagram at {s:.1f}s (nothing of value: {str(o.get('spec'))[:80]})")
                audit.decision(f"overlay at {s:.1f}s: diagram {o.get('label', '')!r}", "dropped",
                               "nothing of value: a placeholder, an invented number, an echo of the speech, "
                               "or too few rows/steps/items", "CD1-CD6", spec=o.get("spec"), spoken=spoken)
                continue
            if layout == "full":
                layout = "top"
        label = short_title(o.get("label", ""), MAX_LABEL)                 # ST1-ST4: whole words
        if not label or is_echo(label, spoken):                                          # EC1-EC3
            log(f"drop overlay at {s:.1f}s: title {label!r} just repeats the speech")
            audit.decision(f"overlay at {s:.1f}s: {kind} {label!r}", "dropped",
                           "no title" if not label else "the title copies 3+ words in a row from the speech",
                           "EC1-EC3", spoken=spoken)
            continue
        if kind == "terminal":
            if not lines or terms >= cfg.get("max_terminal", 2):
                log(f"drop terminal overlay at {s:.1f}s ({'no lines' if not lines else 'too many terminals'})")
                audit.decision(f"overlay at {s:.1f}s: terminal {label!r}", "dropped",
                               "no command lines" if not lines else "too many terminals in this reel", "max_terminal")
                continue
            if layout == "full":
                layout = "top"
        if kind == "screenshot" and layout == "full":     # FW1: a page cropped to 9:16 loses its text
            layout = "top"
        query = o.get("query", "")
        if kind in ("ai", "web"):
            # a specific thing is named (Sam Altman, LM Studio, RTX 5080): show THAT thing, found on
            # the web - never a generic stock photo, never an AI-made likeness of a real person
            names = [nm for nm in named_things(spoken) if nm.lower() not in seen]
            hit = next((nm for nm in names if nm.lower() in f"{query} {o.get('prompt', '')}".lower()), None)
            name = hit or (names[0] if names else None)
            if name and (kind == "ai" or name.lower() not in query.lower()):
                audit.decision(f"overlay at {s:.1f}s: {kind} {label!r}", f'web search "{name}"',
                               "the speech names a specific thing - show that thing, not a generic image",
                               "named_things NT1-NT4", was_kind=kind, was_query=query, spoken=spoken)
                log(f'overlay at {s:.1f}s: names "{name}" -> web search for it (was {kind} {query!r})')
                kind, query = "web", name     # may stay full: overlay_check keeps it full only if FW1-FW5 hold
        key = ("|".join(l["text"] for l in lines) if lines else diagram_key(spec) if spec else
               (query or o.get("prompt") or o.get("url") or "")).strip().lower()
        if not key or key in seen:
            log(f"drop duplicate/empty overlay at {s:.1f}s")
            audit.decision(f"overlay at {s:.1f}s: {kind} {label!r}", "dropped",
                           "empty, or the same image/idea is already in this reel", "no repeats", key=key)
            continue
        if layout == "full":
            if fulls >= cfg["max_fullscreen"]:
                layout = "top"
            else:
                fulls += 1
                e = min(e, s + max(PICTURE_FULL_MAX, min_show))
        # max two on screen: count overlaps
        live = [x for x in out if x["start"] < e and x["end"] > s]
        if len(live) >= 2 or (live and (layout == "full" or any(x["layout"] == "full" for x in live))):
            audit.decision(f"overlay at {s:.1f}s: {kind} {label!r}", "dropped",
                           "two overlays already on screen, or it would overlap a full-screen one", "max two on screen")
            continue
        if live:  # two at once: windows are wide, so one sits above the other
            layout = PAIR.get(live[0]["layout"], "top")
        elif s - last_start < cfg["min_gap"] * 0.75 and out:
            audit.decision(f"overlay at {s:.1f}s: {kind} {label!r}", "dropped",
                           f"starts {s - last_start:.1f}s after the previous one (minimum {cfg['min_gap'] * 0.75:.1f}s)",
                           "min_gap")
            continue
        seen.add(key)
        terms += kind == "terminal"
        last_start = s
        out.append({"start": round(s, 2), "end": round(e, 2), "layout": layout, "kind": kind,
                    "query": query, "url": o.get("url", ""), "prompt": o.get("prompt", ""),
                    **({"lines": lines} if lines else {}), **({"spec": spec} if spec else {}),
                    "label": label, "reason": o.get("reason", "")})
    # report gaps longer than max_gap so you can see where attention may drop
    t = FIRST_START
    for o in out:
        if o["start"] - t > cfg["max_gap"] + 0.5:
            log(f"gap {t:.1f}-{o['start']:.1f}s has no overlay")
        t = max(t, o["end"] if o["layout"] != "full" else o["start"])
    return out


def _fill_gaps(ctx, plan: list[dict], dur: float, cfg: dict, words: list[dict], pace: str = "fast",
               start: float = 0.0) -> list[dict]:
    """Ask again, window by window, wherever nothing is planned for longer than max_gap + 1 s
    (UC1-UC4, FW1-FW3). The plan aims tighter than the hard limit (max_silence, default 10 s)
    because the image check may still drop a slot or two. start: where the hook ends - no
    overlay is required in the hook, so the time before it never counts as a gap."""
    target = cfg["max_gap"] + 1.0
    for round_ in range(1, 3):
        holes = uncovered([(o["start"], o["end"]) for o in plan], dur, target, start)
        if not holes:
            break
        wins = [w for h in holes for w in fill_windows(h, target, 3.0)]
        audit.decision(f"gap fill round {round_}", f"ask for {len(wins)} overlay(s)",
                       f"nothing planned for more than {target:.0f}s at "
                       + ", ".join(f"{a:.1f}-{b:.1f}s" for a, b in holes), "UC1-UC4, FW1-FW3",
                       windows=[[round(a, 2), round(b, 2)] for a, b in wins])
        ctx.log(f"gap fill round {round_}: {', '.join(f'{a:.1f}-{b:.1f}s' for a, b in holes)} empty "
                f"-> asking for {len(wins)} more overlay(s)")
        listing = "\n".join(f'window {i}: {a:.1f}-{b:.1f}s SPOKEN="{_spoken_at(words, a, b)}"'
                            for i, (a, b) in enumerate(wins))
        try:
            reply = chat_json(ctx.model, GAP_SYSTEM.format(layouts=[l for l in LAYOUTS if l != "full"]),
                              listing, log=ctx.log)
        except Exception as e:
            ctx.log(f"gap fill failed: {e}")
            break
        extra = []
        for o in reply.get("overlays", []) if isinstance(reply, dict) else []:
            if not isinstance(o, dict):
                continue
            try:                         # keep each answer inside the window it was asked for
                a, b = wins[int(o.get("window"))]
                s0 = min(max(float(o.get("start", a)), a), b - 1.5)
                o = {**o, "start": s0, "end": min(max(float(o.get("end", s0 + 3)), s0 + 1.5), b + 1.0)}
                if pace == "focus":      # keep clear of the neighbours, so PC1 does not push it out again
                    o["end"] = min(max(o["end"], s0 + PACES["focus"]["min_show"]), max(b, s0 + PACES["focus"]["min_show"]))
            except (TypeError, ValueError, IndexError):
                pass
            extra.append(o)
        plan = _enforce(plan + extra, dur, cfg, ctx.log, words, pace)
    holes = uncovered([(o["start"], o["end"]) for o in plan], dur, cfg.get("max_silence", 10.0), start)
    for a, b in holes:
        audit.decision(f"gap {a:.1f}-{b:.1f}s", "left empty",
                       "the model gave nothing usable for it after 2 gap-fill rounds - the overlay check "
                       "may still rescue or hold a neighbour", "max_silence")
        ctx.log(f"WARNING {a:.1f}-{b:.1f}s still has no overlay (> {cfg.get('max_silence', 10.0):.0f}s)")
    return plan


PART_SAY = {"hook": "HOOK", "middle": "MIDDLE", "ending": "ENDING (the payoff)", "cta": "CALL TO ACTION"}
GOAL_SAY = {"journey": "the viewer should want to follow the creator's journey",
            "learn": "the viewer learns one thing", "try": "the viewer should want to try this"}


def plot_brief(tl: dict) -> tuple[str, float, list[float]]:
    """What the overlay planner is told about the reel's plot: (text, where the hook ends, the
    times the picture jumps). A timeline made before plots existed gives ("", 0.0, [])."""
    parts = [p for p in tl.get("parts") or [] if isinstance(p, dict)]
    plot = tl.get("plot") if isinstance(tl.get("plot"), dict) else {}
    hook = tl.get("hook") if isinstance(tl.get("hook"), dict) else {}
    cuts = [float(c) for c in tl.get("cuts") or []]
    if not parts:
        return "", 0.0, cuts
    hook_end = next((float(p["e"]) for p in parts if p["part"] == "hook"), 0.0)
    lines = ["THE PLAN OF THIS REEL" + (f" - goal: {GOAL_SAY[plot['goal']]}" if plot.get("goal") in GOAL_SAY else "") + ":"]
    for p in parts:
        if p.get("inside"):
            lines.append(f"  {p['s']:.1f}-{p['e']:.1f}s HOOK (the first words): \"{hook.get('text', '')}\"")
            continue
        extra = ""
        if p["part"] == "hook":
            extra = f': "{hook.get("text", "")}"' + (" - a teaser: this moment plays again in full later" if hook.get("kind") == "preview" else "")
        elif p["part"] == "middle":
            points = [m.get("point") for m in plot.get("middle") or [] if m.get("point")]
            extra = (": " + "; ".join(points)) if points else ""
        lines.append(f"  {p['s']:.1f}-{p['e']:.1f}s {PART_SAY.get(p['part'], p['part'])}{extra}")
    lines.append("No overlay is needed during the hook: let the speaker's face and words land. Overlays serve the "
                 "points of the middle and make the payoff stick; none during the call to action unless it names something.")
    if cuts:
        lines.append("The picture of the speaker JUMPS (a cut) at: " + ", ".join(f"{c:.1f}s" for c in cuts)
                     + ". An overlay that is on screen across a jump hides it: when one fits the words there, start it "
                       "just before the jump.")
    return "\n".join(lines) + "\n\n", hook_end, cuts


def run(ctx) -> None:
    tl = read_json(ctx.out("assemble") / "timeline.json")
    cfg = ctx.settings["overlays"]
    dur = tl["duration"]
    brief, hook_end, cuts = plot_brief(tl)

    from ..history import group_of
    past = recent(ctx.project.slug, cfg["history_videos"], group_of(ctx.project.state))   # siblings are not "recent"
    avoid = ""
    if past:
        used = [q for v in past for q in v.get("keys", [])][:80]
        layouts = [" ".join(v.get("layouts", [])) for v in past]
        avoid = ("Recent videos already used these images/ideas - do NOT reuse them or close "
                 f"variants: {used}. Their layout sequences were {layouts}; use a different rhythm.")

    script = "\n".join(f"[{s['s']:5.1f}-{s['e']:5.1f}] {s['text']}" for s in tl["sentences"])
    setting = str(cfg.get("pace", "auto") or "auto").strip().lower()
    fixed = setting if setting in PACES else None
    reply = chat_json(ctx.model,
                      SYSTEM.format(dur=dur, gmin=cfg["min_gap"], gmax=cfg["max_gap"],
                                    layouts=LAYOUTS, maxfull=cfg["max_fullscreen"], avoid=avoid,
                                    maxterm=cfg.get("max_terminal", 2),
                                    pace=PACE_FIXED[fixed] if fixed else PACE_AUTO,
                                    show=f"show {PACES[fixed]['min_show']:g}-4s" if fixed else "see PACE",
                                    pace_schema="" if fixed else '"pace": "focus" | "fast", "pace_reason": str, '),
                      f"{brief}Timed script (output seconds):\n{script}", log=ctx.log)
    answer = reply.get("pace") if isinstance(reply, dict) else None
    pace = pace_of(setting, answer)                                                       # PC0
    why = (f"settings overlays.pace = {setting}" if fixed else
           str(reply.get("pace_reason") or "the model's choice") if pace_of("auto", answer) == str(answer or "").strip().lower()
           else f"the model gave no valid pace ({answer!r}) - focus is the default")
    audit.decision("pace of this reel", pace, why, "PC0-PC2", setting=setting, answer=answer)
    ctx.log(f"pace: {pace} ({why})")
    plan = _enforce(reply.get("overlays", []), dur, cfg, ctx.log, tl.get("words", []), pace)
    plan = _fill_gaps(ctx, plan, dur, cfg, tl.get("words", []), pace, start=hook_end)
    if cuts and plan:                                   # prefer overlays over jump cuts (CC1-CC5)
        spans = cover_cuts([(o["start"], o["end"]) for o in plan], cuts, dur, first=FIRST_START)
        moved = 0
        for o, (a, b) in zip(plan, spans):
            if (a, b) != (o["start"], o["end"]):
                audit.decision(f"overlay at {o['start']:.1f}s: {o['kind']} {o['label']!r}", f"{a:.2f}-{b:.2f}s",
                               "moved to be on screen while the picture jumps", "CC1-CC5",
                               was=[o["start"], o["end"]], cuts=[c for c in cuts if a <= c <= b])
                o["start"], o["end"], moved = a, b, moved + 1
        covered = sum(any(o["start"] <= c <= o["end"] for o in plan) for c in cuts)
        ctx.log(f"{covered} of {len(cuts)} jump cut(s) are under an overlay ({moved} overlay(s) moved to cover one)")
    words = tl.get("words", [])
    for o in plan:
        audit.decision(f"overlay at {o['start']:.1f}s: {o['kind']} {o['label']!r}",
                       f"planned ({o['layout']}, {o['start']:.1f}-{o['end']:.1f}s)",
                       str(o.get("reason") or "planned by the model"), "overlay_plan SYSTEM prompt + rules",
                       query=o.get("query"), prompt=o.get("prompt"), url=o.get("url"), spec=o.get("spec"),
                       lines=o.get("lines"), spoken=_spoken_at(words, o["start"], o["end"]))
    out = ctx.dir / "overlay_plan.json"
    write_json(out, {"duration": dur, "pace": pace, "pace_reason": why, "overlays": plan})
    ctx.log(f"{len(plan)} overlays planned "
            f"({sum(o['kind'] == 'ai' for o in plan)} ai, {sum(o['kind'] == 'web' for o in plan)} web, "
            f"{sum(o['kind'] == 'screenshot' for o in plan)} screenshots, "
            f"{sum(o['kind'] == 'terminal' for o in plan)} terminals, "
            f"{sum(o['kind'] == 'diagram' for o in plan)} diagrams, "
            f"{sum(o['layout'] == 'full' for o in plan)} full-screen)")
    ctx.artifact(out, "overlay plan (editable)")
