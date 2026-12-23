"""5. Plot: the planned shape of the reel - hook, middle, ending - as up to `plots.max` (3)
complete plans that give noticeably different videos (docs/plots-and-pacing-plan.md).

The model is asked small questions and every answer is checked (app/plot_math.py, PL1-PL7):
  1. the call to action: rules find lines that say "I post every day" / "follow along" anywhere
     in the RECORDING; the model only confirms one. Never invented. It is the last thing of
     every plot, after the payoff, and is never the payoff.
  2. the plan: the model gets the sentences and a list of HOOK LINES the rules found in the
     recording (whole clauses, 2-5 s, understandable alone) and answers up to 3 plots:
     goal, hook (picked by id, never typed), middle points, ending.
  3. one correction per plot when a rule fails: a hook that cannot open this plot, a plot that
     is too long, a plot under 45 s while speech was left out.
  4. each hook: "does a stranger understand this line?" - one yes/no.
  5. near duplicates are dropped (PL5): one good plot is better than three alike.
  6. the judge: hook, middle and ending text only -> payoff strong | weak, why, and a line the
     speaker could record. The dangling-end rules make an ending weak too.
A weak-ending plot is kept and shown but NOT rendered (the user has a button for it) - unless every
plot is weak: then the best two are (plot_math.to_render).
This step ends the clip's own run: each plot that is not weak becomes a reel project
(app/plots.py) that runs Pace & Cut .. Post Caption.
Output: plots.json - {"topic", "cta", "plots": [...], "dropped": [...]}; editable.
"""
from __future__ import annotations

from .. import audit
from ..core import read_json, write_json
from ..llm import chat_json
from ..pace_math import filler_indexes, flat_words, pace_settings, pieces_seconds, play_pieces
from ..plot_math import (GOALS, KINDS, add_to_middle, clean_verdict, cta_shortlist, distinct, fit_max,
                         hook_candidates, normalize_plot, opening_hook, place_hook, play_order,
                         segment_ranges, to_render, trim_body_start, unused, weak_by_rule)
from ..timing import normalize_ids

DEFAULTS = {"max": 3, "min_seconds": 45, "max_seconds": 90, "hook_min": 2.0, "hook_max": 5.0,
            "preview_gap": 6.0, "max_shared": 0.7, "min_usable": 12.0, "weak_render": 2}

PLAN = """You plan short vertical videos (Reels) cut from ONE talking-head recording. A stranger decides in
two seconds whether to keep watching, and a video that keeps them has a shape: HOOK -> MIDDLE -> ENDING.
You get the recording as numbered SEGMENTS (each with its length in seconds) and a list of HOOK LINES
(H1, H2, ...): short lines taken word for word from the recording.

A plot is one complete plan for one video:
- goal: what the video is for, ONE of "journey" (follow my journey: what I am doing or building),
  "learn" (the viewer learns one thing), "try" (the viewer should try something).
- hook: the first 2-5 seconds. Pick ONE hook line by its id. It must make a stranger stop scrolling AND
  make sense with no context. kind: "claim" (a bold statement), "question", "problem" (a pain the viewer
  has), "result" (the outcome first) or "preview" (a teaser of a strong moment from later in the video:
  that moment then plays again in full where it belongs).
- middle: 1-5 points in the order they were recorded. Each point: what it says in at most 8 words, and
  the ids of the segments that say it. Keep whole thoughts and let them breathe. Leave out greetings,
  false starts, repeats (keep the LAST good take), off-topic talk and sign-offs.
- ending: the ids of the segment(s) that are the PAYOFF: they answer or complete what the hook raises,
  so the video feels finished. Never a question, never a "yeah" or "right". Nothing plays after it.
- why: one sentence - why this video works.
{length}
{cta}Give up to {n} plots, best first. They must be NOTICEABLY DIFFERENT videos: each has its own hook, its own
ENDING and mostly its own middle (another goal alone is not another video). One good plot is better than
three alike: give fewer when the recording only supports fewer.
JSON schema: {{"topic": str (the topic of the recording, at most 6 words), "plots": [{{"title": str (at
most 6 words), "goal": "journey"|"learn"|"try", "hook": {{"id": "H1", "kind": str}},
"middle": [{{"point": str, "ids": [int]}}], "ending": {{"ids": [int]}}, "why": str}}]}}"""

HOOK_CHECK = """A stranger scrolling a feed hears ONLY this line, as the first words of a video, with no
context. Answer ok true when it is a complete thought they understand (a claim, a question, a problem,
a result). Answer ok false when it is cut off, continues something said before, or points at something
unknown ("that", "it", "they" with nothing to refer to).
JSON schema: {"ok": bool, "why": str}"""

HOOK_AGAIN = """You planned a short video and picked a hook line that cannot be used. Pick ANOTHER hook line
for the same video from the list, by its id. It must make a stranger stop scrolling and make sense with
no context.
JSON schema: {"id": "H1", "kind": "claim"|"question"|"problem"|"result"|"preview"}"""

TOO_LONG = """You planned a short video that is too long. From the MIDDLE sentences listed, choose the ones to
REMOVE so the video fits: repeats, side remarks, the least needed points. The video must still make
sense and lead to its ending. Answer the ids to remove.
JSON schema: {"remove": [int]}"""

TOO_SHORT = """You planned a short video that came out shorter than it should be. These sentences of the
recording are not in it. Answer the ids of the ones that BELONG in this video: on its topic, a complete
thought, not a repeat of something already in it, not a greeting, false start or sign-off. Answer an
empty list when none belongs - never pad.
JSON schema: {"add": [int]}"""

JUDGE = """You judge the ENDING of a short video. You get its hook (the first words), its middle and its
ending, as text.
payoff "strong": the ending delivers what the hook raises - the answer, the result, the takeaway - and
the video feels finished.
payoff "weak": the promise of the hook is not delivered, or the video just stops, trails off, or ends on
something that needs more.
When it is weak, give suggested_line: ONE sentence the speaker could record to end this video, in their
own voice (first person, spoken, at most 20 words). When it is strong, suggested_line is "".
JSON schema: {"payoff": "strong"|"weak", "reason": str (one sentence), "suggested_line": str}"""

CTA_CHECK = """Is this line, said in a video, a call to action - the speaker telling viewers that new videos
come every day, or asking them to follow along, join, subscribe or come back?
JSON schema: {"cta": bool}"""


def _listing(segs: list[dict], skip: set[int]) -> str:
    return "\n".join(f"{g['id']}: ({g['end'] - g['start']:.1f}s) {g['text']}" for g in segs if g["id"] not in skip)


def _hooks(cands: list[dict]) -> str:
    return "\n".join(f'{c["id"]} ({c["seconds"]:.1f}s, from segment {c["seg"]}): "{c["text"]}"' for c in cands)


def recording_cta(model: str | None, segs: list[dict], log, think: bool = False) -> dict | None:
    """PL7: the call to action said in this recording, or None. Rules shortlist (plot_math.
    cta_shortlist); the model confirms the first few, strongest first. When the model cannot be
    asked, a line that says "every day" about posting is taken as it is, and nothing else."""
    for c in cta_shortlist(segs)[:3]:
        ok, how = c["tier"] == "daily", "rule: it says it is posted every day"
        if model:
            try:
                r = chat_json(model, CTA_CHECK, f'Line: "{c["text"]}"', log=log, think=think)
                ok, how = bool(isinstance(r, dict) and r.get("cta") is True), "the model's answer"
            except Exception as e:
                log(f"call to action: could not ask the model ({e}) - going by the rule alone")
        audit.decision(f"call to action: \"{c['text'][:80]}\"", "yes" if ok else "no", how, "PL7",
                       ids=c["ids"], tier=c["tier"])
        if ok:
            return c
    return None


def _clip_cta(ctx, tr: dict, segs: list[dict]) -> dict | None:
    """The call to action for this clip: the recording's (a clip of a longer recording was given
    that footage when it was made, transcript.json cta_ids), else looked for in this transcript."""
    ids = [i for i in tr.get("cta_ids") or [] if any(g["id"] == i for g in segs)]
    if ids:
        text = " ".join(str(g["text"]).strip() for g in segs if g["id"] in ids)
        ctx.log(f'call to action (said elsewhere in the recording): "{text}"')
        audit.decision("call to action", text, "said in the recording this clip was cut from; the clip was "
                       "given that footage", "PL7", ids=ids)
        return {"ids": ids, "text": text, "tier": "recording"}
    if ctx.project.state.get("parent"):               # the recording was searched when it was split
        return None
    cta = recording_cta(ctx.model, segs, ctx.log)
    ctx.log(f'call to action: "{cta["text"]}"' if cta else "call to action: none said in this recording")
    return cta


def run(ctx) -> None:
    cfg = {**DEFAULTS, **ctx.settings.get("plots", {})}
    pace = pace_settings(ctx.settings.get("cutting"))
    tr = read_json(ctx.out("transcribe") / "transcript.json")
    segs, dur = tr["segments"], tr["duration"]
    if not segs:
        raise RuntimeError("nothing was said in this recording - there is no reel to plan")
    seg_ids = [g["id"] for g in segs]
    by_id = {g["id"]: g for g in segs}
    words = flat_words(segs)
    removed = filler_indexes(words, ctx.settings["cutting"]["fillers"])
    ranges = segment_ranges(segs)
    target = float(ctx.settings.get("target_seconds") or 60)
    lo, hi = float(cfg["min_seconds"]), float(cfg["max_seconds"])
    target = min(max(target, lo), hi)

    cta = _clip_cta(ctx, tr, segs)
    cta_ids = list(cta["ids"]) if cta else []
    ban = set(cta_ids)
    ctx.progress(0.1)

    def seconds(plot: dict, with_cta: bool = True) -> float:
        order = play_order(plot, ranges, cta_ids if with_cta else [])
        return pieces_seconds(play_pieces(words, order, removed, dur, **pace))

    def length(seg: int) -> float:
        return by_id[seg]["end"] - by_id[seg]["start"]

    speech = sum(length(i) for i in seg_ids if i not in ban)
    cands = hook_candidates(segs, words, removed, dur, cfg["hook_min"], cfg["hook_max"], skip=cta_ids, pace=pace)
    cand_by = {c["id"]: c for c in cands}
    ctx.log(f"{len(segs)} sentences, {speech:.0f}s of speech; {len(cands)} hook line(s) of "
            f"{cfg['hook_min']:g}-{cfg['hook_max']:g}s that stand alone")
    audit.decision("hook lines the model may pick from", len(cands),
                   "whole clauses of one sentence, 2-5 s in the reel, that pass the opener rules", "PL1 (HC1-HC5)",
                   lines=[f'{c["id"]}: {c["text"]}' for c in cands])

    if speech < lo:
        say = (f"The recording has only {speech:.0f} seconds of speech: use everything that is on topic, "
               "and never repeat or pad.")
    else:
        say = (f"The segments of middle + ending should come to roughly {lo:.0f}-{hi:.0f} seconds (about {target:.0f} "
               "is ideal). Estimate it, do not add it up exactly: the app measures the real length and asks "
               "again if it is off. Never pad with off-topic or repeated talk: when the recording has less on "
               "the topic, the plot is shorter.")
    cta_say = (f'The speaker\'s call to action ("{cta["text"]}") is added after the ending of every plot '
               "automatically: it is not in the segments below - do not plan it.\n") if cta else ""
    user = (f"Recording length {dur:.0f}s.\nSEGMENTS:\n{_listing(segs, ban)}\n\n"
            f"HOOK LINES:\n{_hooks(cands) or '(none - the video opens on its first sentence; give hook id null)'}")
    reply = chat_json(ctx.model, PLAN.format(n=cfg["max"], length=say, cta=cta_say), user, log=ctx.log)
    if isinstance(reply, list):
        reply = {"plots": reply}
    if not isinstance(reply, dict):
        reply = {}
    raw = reply.get("plots") if isinstance(reply.get("plots"), list) else []
    topic = " ".join(str(reply.get("topic") or "").split())[:80]
    ctx.progress(0.4)

    checked: dict[str, tuple[bool, str]] = {}

    def hook_ok(c: dict) -> tuple[bool, str]:
        """PL1's model half: one yes/no per line, asked once."""
        if c["id"] not in checked:
            try:
                r = chat_json(ctx.model, HOOK_CHECK, f'Line: "{c["text"]}"', log=ctx.log, think=False)
                checked[c["id"]] = (bool(isinstance(r, dict) and r.get("ok") is True),
                                    str(r.get("why") or "") if isinstance(r, dict) else "")
            except Exception as e:
                checked[c["id"]] = (True, f"not checked ({e})")
        return checked[c["id"]]

    def try_hook(plot: dict, hid) -> tuple[dict | None, str]:
        c = cand_by.get(str(hid or "").upper())
        before = lambda seg: seconds({**plot, "hook": {}, "body": plot["body"][:plot["body"].index(seg)]}, False)
        hook, problem = place_hook(plot, c, ranges, words, removed, before, cfg["preview_gap"])   # PL2a-PL2c
        if hook is None:
            return None, problem
        ok, why = hook_ok(c)
        return (hook, "") if ok else (None, f"a stranger would not understand it alone ({why or 'the model said no'})")

    plans: list[dict] = []
    too_short: list[dict] = []
    for n, r in enumerate(raw[: cfg["max"] + 2]):
        label = f"plot {n + 1}"
        plot = normalize_plot(r, seg_ids, ban)                                               # PL3, PL7a, NP1
        if plot is None:
            ctx.log(f"{label}: no usable body - dropped")
            audit.decision(label, "dropped", "it names no sentences of the recording", "NP1", raw=r)
            continue
        label = f"{label} '{plot['title']}'"
        ctx.status(f"checking {label}")
        asked = plot["hook"]["id"]
        hook, problem = try_hook(plot, asked)
        if hook is None and cands:
            ctx.log(f"{label}: hook {asked} cannot open it ({problem}) - asking for another")
            try:
                a = chat_json(ctx.model, HOOK_AGAIN,
                              f"The video: {plot['title']} ({plot['goal']}). Its first sentence: "
                              f"\"{by_id[plot['body'][0]]['text']}\"\nThe hook line {asked} cannot be used: {problem}.\n"
                              f"HOOK LINES:\n{_hooks([c for c in cands if c['id'] != asked])}", log=ctx.log, think=False)
                if isinstance(a, dict) and str(a.get("kind") or "").lower() in KINDS:
                    plot["hook"]["kind"] = str(a["kind"]).lower()
                second = a.get("id") if isinstance(a, dict) else None
                hook, problem2 = try_hook(plot, second)
                if hook is None:
                    ctx.log(f"{label}: hook {second} cannot open it either ({problem2})")
            except Exception as e:
                ctx.log(f"{label}: no second hook ({e})")
        if hook is None:                                  # any other line the rules found, in recorded order
            for c in cands:
                hook, _ = try_hook(plot, c["id"])
                if hook is not None:
                    ctx.log(f"{label}: opens on hook {c['id']} instead, the first line that fits: \"{hook['text']}\"")
                    break
        if hook is None:                                  # the reel opens on its first sentence
            plot = trim_body_start(plot, segs)                                               # TB1-TB3
            hook = opening_hook(plot, cands, ranges, words, removed, cfg["hook_min"], cfg["hook_max"])
            ctx.log(f"{label}: no hook line fits - it opens on its first sentence: \"{hook['text']}\"")
        audit.decision(f"{label}: hook", f"{hook['kind']} ({hook['mode']}): {hook['text']}",
                       problem and f"the model's pick {asked} was refused: {problem}" or "the model's pick, checked",
                       "PL1, PL2", asked=asked, seconds=hook["seconds"])
        plot["hook"] = hook

        # ---- PL4: length, one correction each way
        secs = seconds(plot)
        note = ""
        if secs > hi:
            mids = [i for p in plot["middle"] for i in p["ids"]]
            ctx.log(f"{label}: {secs:.0f}s is over {hi:.0f}s - asking what to drop")
            try:
                a = chat_json(ctx.model, TOO_LONG,
                              f"The video '{plot['title']}' is {secs:.0f}s long; it must be at most {hi:.0f}s - remove "
                              f"at least {secs - hi:.0f}s.\nIts ending (stays): \"{' '.join(by_id[i]['text'] for i in plot['ending']['ids'])}\"\n"
                              f"MIDDLE sentences:\n" + "\n".join(f"{i}: ({length(i):.1f}s) {by_id[i]['text']}" for i in mids),
                              log=ctx.log, think=False)
                drop = set(normalize_ids(a.get("remove", []) if isinstance(a, dict) else a, mids))
                if drop and len(drop) < len(mids):
                    middle = [{**p, "ids": [i for i in p["ids"] if i not in drop]} for p in plot["middle"]]
                    middle = [p for p in middle if p["ids"]]
                    plot = {**plot, "middle": middle, "body": [i for p in middle for i in p["ids"]] + plot["ending"]["ids"]}
                    if plot["hook"]["mode"] == "opening" and plot["body"][0] != plot["hook"]["seg"]:
                        plot = trim_body_start(plot, segs)
                        plot["hook"] = opening_hook(plot, cands, ranges, words, removed, cfg["hook_min"], cfg["hook_max"])
            except Exception as e:
                ctx.log(f"{label}: could not ask ({e})")
            before = seconds(plot)
            keep_hook = plot["hook"]
            plot = fit_max(plot, seconds, hi)                                                # FM1-FM3
            if keep_hook["mode"] == "front" and keep_hook["kind"] == "preview" and keep_hook["seg"] not in plot["body"]:
                plot["hook"] = {**keep_hook, "kind": "claim"}                                # PL2a: its sentence is gone
            if seconds(plot) < before:
                ctx.log(f"{label}: still over {hi:.0f}s - dropped the last middle sentences ({before:.0f}s -> {seconds(plot):.0f}s)")
            audit.decision(f"{label}: length", f"{secs:.0f}s -> {seconds(plot):.0f}s", f"over the {hi:.0f}s limit", "PL4")
        elif secs < lo:
            spare = unused(plot, segs, ban)
            if spare and sum(length(i) for i in spare) >= 3:
                ctx.log(f"{label}: {secs:.1f}s is under {lo:.0f}s and {sum(length(i) for i in spare):.0f}s of speech "
                        "is not in it - asking whether any belongs")
                try:
                    a = chat_json(ctx.model, TOO_SHORT,
                                  f"The video '{plot['title']}' ({plot['goal']}) is {secs:.0f}s; it should be {lo:.0f}-{hi:.0f}s.\n"
                                  f"IN THE VIDEO:\n" + "\n".join(f"{i}: {by_id[i]['text']}" for i in plot["body"])
                                  + "\nNOT IN IT:\n" + "\n".join(f"{i}: ({length(i):.1f}s) {by_id[i]['text']}" for i in spare),
                                  log=ctx.log, think=False)
                    add = normalize_ids(a.get("add", []) if isinstance(a, dict) else a, spare)
                    grown = fit_max(add_to_middle(plot, add, seg_ids), seconds, hi)          # AM1, FM1
                    if plot["hook"]["mode"] == "opening" and grown["body"][0] != plot["hook"]["seg"]:
                        grown = trim_body_start(grown, segs)  # a new first sentence: the reel opens on it
                        grown["hook"] = opening_hook(grown, cands, ranges, words, removed, cfg["hook_min"], cfg["hook_max"])
                    if grown["hook"]["mode"] == "front" and grown["hook"]["seg"] in grown["body"] \
                            and grown["hook"]["kind"] != "preview":
                        grown = plot                         # PL2a: never add the hook's own sentence behind it
                    audit.decision(f"{label}: length", f"{secs:.0f}s -> {seconds(grown):.0f}s",
                                   f"under {lo:.0f}s while speech was left out: the model was asked once", "PL4",
                                   added=[i for i in grown["body"] if i not in plot["body"]])
                    plot = grown
                except Exception as e:
                    ctx.log(f"{label}: could not ask ({e})")
            secs = seconds(plot)
            if secs < lo:
                note = f"short: {secs:.0f}s - the recording has no more speech that belongs in this video"
                ctx.log(f"{label}: {note}")
        plot["seconds"] = round(seconds(plot), 1)
        plot["note"] = note
        if plot["seconds"] < cfg["min_usable"]:
            ctx.log(f"{label}: {plot['seconds']:.0f}s is no video - dropped")
            audit.decision(label, "dropped", f"under {cfg['min_usable']:g}s after every correction", "PL4",
                           seconds=plot["seconds"], body=plot["body"])
            too_short.append({"title": plot["title"], "reason": f"only {plot['seconds']:.0f}s of it is usable"})
            continue
        plans.append(plot)
        ctx.progress(0.4 + 0.3 * (n + 1) / max(len(raw), 1))

    if not plans:
        raise RuntimeError("the model gave no usable plot - nothing in this recording is usable as a reel "
                           f"(topic: {topic or 'none'})")

    kept, twins = distinct(plans, length, cfg["max"], cfg["max_shared"])                     # PL5 (DI1-DI4)
    dropped = list(too_short)
    for k, j in twins:
        ctx.log(f"plot '{plans[k]['title']}' is nearly the same video as '{plans[j]['title']}' - dropped")
        audit.decision(f"plot '{plans[k]['title']}'", "dropped", f"nearly the same video as '{plans[j]['title']}': "
                       "same goal with the same hook or ending and most of the body", "PL5")
        dropped.append({"title": plans[k]["title"], "reason": f"nearly the same video as '{plans[j]['title']}'"})

    out_plots = []
    for n, plot in enumerate(kept):
        ctx.status(f"judging the ending of '{plot['title']}'")
        middle_text = " ".join(by_id[i]["text"] for p in plot["middle"] for i in p["ids"])
        ending_text = " ".join(by_id[i]["text"] for i in plot["ending"]["ids"])
        rule = weak_by_rule(plot, segs)                                                      # PL6, rule half
        try:
            verdict = clean_verdict(chat_json(ctx.model, JUDGE,
                                              f"HOOK: {plot['hook']['text']}\nMIDDLE: {middle_text or '(none)'}\n"
                                              f"ENDING: {ending_text}", log=ctx.log, think=False))   # CV1
        except Exception as e:
            verdict = {"weak": True, "reason": f"the ending could not be judged ({e})", "suggested_line": None}
        weak = verdict["weak"] or rule is not None
        reason = rule if rule and not verdict["weak"] else verdict["reason"] if not rule else f"{rule}; {verdict['reason']}".strip("; ")
        audit.decision(f"plot '{plot['title']}': payoff", "weak" if weak else "strong", reason,
                       "PL6", by_rule=rule, judge=verdict, hook=plot["hook"]["text"], ending=ending_text)
        out_plots.append({
            "id": n, "title": plot["title"] or topic or f"Plot {n + 1}", "goal": plot["goal"], "why": plot["why"],
            "hook": plot["hook"], "middle": plot["middle"], "ending": plot["ending"],
            "order_reason": plot["order_reason"], "body": plot["body"], "cta_ids": cta_ids,
            "seconds": plot["seconds"], "note": plot["note"],
            "weak": weak, "weak_reason": reason if weak else None,
            "suggested_line": verdict["suggested_line"] if weak else None,
            "strong_reason": None if weak else reason})
        ctx.progress(0.7 + 0.3 * (n + 1) / len(kept))

    out_plots.sort(key=lambda p: p["weak"])              # the plots that are rendered come first, best first
    for n, p in enumerate(out_plots):
        p["id"] = n
    render = to_render(out_plots, cfg.get("weak_render", 2))                                 # TR1, TR2
    for p in out_plots:
        ctx.log(f"── plot {p['id'] + 1}: {p['title']}  [{p['goal']}]  ~{p['seconds']:.0f}s  "
                f"{'strong ending' if not p['weak'] else 'WEAK ENDING - ' + ('rendered, no plot is strong' if p['id'] in render else 'held')}")
        ctx.log(f"   hook ({p['hook']['kind']}, {p['hook']['seconds']:.1f}s"
                f"{', plays again in full later' if p['hook']['kind'] == 'preview' else ''}): {p['hook']['text']}")
        for m in p["middle"]:
            ctx.log(f"   middle - {m['point'] or '...'}: {m['ids']}")
        ctx.log(f"   ending {p['ending']['ids']}: {' '.join(by_id[i]['text'] for i in p['ending']['ids'])[:200]}")
        if cta:
            ctx.log(f"   call to action: {cta['text']}")
        ctx.log(f"   {'weak' if p['weak'] else 'strong'}: {p['weak_reason'] or p['strong_reason']}"
                + (f" - a line to record: \"{p['suggested_line']}\"" if p["suggested_line"] else ""))
        ctx.decide(f"plot {p['id'] + 1}: {p['title']}", "rendered" if p["id"] in render else "held (weak ending)",
                   p["why"] or "the model's plan", "PL1-PL7", goal=p["goal"], hook=p["hook"], middle=p["middle"],
                   ending=p["ending"], seconds=p["seconds"], cta=cta_ids)

    out = ctx.dir / "plots.json"
    write_json(out, {"topic": topic or out_plots[0]["title"], "duration": dur, "cta": cta,
                     "note": "Edit a plot's middle / ending ids, then RE-RUN the plot's reel from Pace & Cut.",
                     "plots": out_plots, "dropped": dropped, "goals": list(GOALS)})
    ctx.log(f"{len(out_plots)} plot(s): {len(render)} to render, "
            f"{len(out_plots) - len(render)} held for a weak ending")
    ctx.artifact(out, "plots (the plan of every reel)")
