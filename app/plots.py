"""Plots of a clip: the stored plan, one reel project per plot, and what the GUI is told
(docs/plots-and-pacing-plan.md: "Model of the data", "API contract").

  RECORDING  what was dropped in Inbox. With several topics it is a kind "source" project whose
             clips are child projects; with one topic the recording IS its clip.
  CLIP       kind "clip": ingest, transcribe, reframe, plot. steps/NN_plot/plots.json is the plan.
  PLOT REEL  kind "reel" with plot_of (its clip) and plot_id: cut .. post_caption for ONE plot.
             It reads the clip's shared steps where they are (pipeline.owner) - no copy.
  LEGACY     a reel made before plots existed: one project with every step. It is shown as a
             recording with one clip and no plots; nothing here ever writes to it.

The views (recordings, recording, clip_plots) only READ: they are what the page asks for when
it is opened, and opening the app must never move or rewrite anything in an existing project.
"""
from __future__ import annotations

import shutil
import time
from typing import Sequence

from . import core
from .core import Project, read_json
from .pipeline import current_slug, find_step_dir, is_legacy_reel, is_plot_reel

# most urgent first: what the user should look at decides what a clip or a recording shows
URGENCY = ("running", "queued", "error", "awaiting_review", "stopped", "held", "approved", "rejected")
PLOT_STATUS = ("held", "queued", "running", "awaiting_review", "approved", "rejected", "error", "stopped")


def most_urgent(statuses: Sequence[str | None], default: str | None = None) -> str | None:
    """The status a group shows: the first of URGENCY that any member has, else `default`.
    Invariants: MU1 the result is one of the given statuses (after "stopping" -> "running") or
    `default`; MU2 nothing more urgent than the result is among them; MU3 the order of the
    members does not matter."""
    seen = {"running" if s == "stopping" else s for s in statuses if s}
    return next((u for u in URGENCY if u in seen), default)


def plot_status(reel_state: dict | None) -> str:
    """A plot's status for the GUI: "held" while it has no reel (a weak ending waits for the
    user), else its reel's status brought into PLOT_STATUS (anything unknown is "error").
    Invariant PS1: the result is one of PLOT_STATUS."""
    if not reel_state:
        return "held"
    s = reel_state.get("status")
    if s == "stopping":
        return "running"
    return s if s in PLOT_STATUS and s != "held" else "error"


# --------------------------------------------------------------------------- the stored plan

def load(clip: Project) -> dict:
    """steps/NN_plot/plots.json of a clip, or {} (not planned yet, or a legacy reel)."""
    d = find_step_dir(clip, "plot")
    data = read_json(d / "plots.json") if d else None
    return data if isinstance(data, dict) and isinstance(data.get("plots"), list) else {}


def plot_of_reel(reel: Project) -> tuple[dict, dict]:
    """(the plan of the reel's clip, the reel's own plot). Raises when either is gone."""
    st = reel.state
    clip = current_slug(str(st.get("plot_of") or ""))
    if not clip:
        raise FileNotFoundError(f"the clip of this plot reel ({st.get('plot_of')}) no longer exists")
    plan = load(Project(clip))
    plot = next((p for p in plan.get("plots", []) if p.get("id") == st.get("plot_id")), None)
    if plot is None:
        raise FileNotFoundError(f"plot {st.get('plot_id')} is not in the plan of {clip} any more - "
                                "the clip was planned again; render the new plot instead")
    return plan, plot


def _states() -> dict[str, dict]:
    return {p.slug: p.state for p in Project.all()}


def _now(name, states: dict[str, dict]) -> str | None:
    """The project called `name` - under that name, or the one it was renamed to."""
    if not isinstance(name, str):
        return None
    if name in states:
        return name
    return next((s for s, x in states.items() if x.get("renamed_from") == name), None)


def reels_of(slug: str, states: dict[str, dict] | None = None) -> dict[int, str]:
    """plot id -> the slug of its reel, for the clip `slug` (also under a name it had before)."""
    states = _states() if states is None else states
    names = {slug, states.get(slug, {}).get("renamed_from")}
    out: dict[int, str] = {}
    for s, st in states.items():
        if is_plot_reel(st) and st.get("plot_of") in names and isinstance(st.get("plot_id"), int):
            out.setdefault(st["plot_id"], s)
    return out


def make_reel(clip: Project, plot: dict) -> str:
    """The reel project of one plot: an ordinary project that runs Pace & Cut .. Post Caption.
    Its footage, transcript, framing and plan stay in the clip (pipeline.owner). Not queued here."""
    cst = clip.state
    n = int(plot["id"]) + 1
    base = f"{clip.slug}-plot{n}"
    slug, k = base, 2
    while (core.PROJECTS / slug).exists():
        slug, k = f"{base}-{k}", k + 1
    reel = Project(slug)
    reel.dir.mkdir(parents=True)
    try:
        reel.update(slug=slug, kind="reel", plot_of=clip.slug, plot_id=int(plot["id"]),
                    title=str(plot.get("title") or cst.get("title") or clip.slug),
                    goal=plot.get("goal"), source_name=f"{cst.get('source_name', clip.slug)} · plot {n}",
                    source_path=cst.get("source_path", ""), status="queued", created=time.time(), steps={},
                    notes=[], **({"projection": cst["projection"]} if cst.get("projection") else {}))
    except BaseException:
        shutil.rmtree(reel.dir, ignore_errors=True)       # no half-made project is left behind
        raise
    return slug


def make_reels(clip: Project, log=print) -> list[str]:
    """One reel per plot that is to be rendered and has none yet (plot_math.to_render TR1, TR2: the
    strong ones, or the best two when all are weak). The other weak-ending plots are held.
    Returns the new slugs, best plot first."""
    from .plot_math import to_render
    plan = load(clip)
    render = to_render(plan.get("plots", []), (core.load_settings().get("plots") or {}).get("weak_render", 2))
    have = reels_of(clip.slug)
    made = []
    for p in plan.get("plots", []):
        if p.get("id") in have:
            continue
        if p.get("id") not in render:
            log(f"plot {p['id'] + 1} '{p.get('title', '')}' has a weak ending - held, not rendered "
                "(RENDER ANYWAY in the app makes it)")
            continue
        slug = make_reel(clip, p)
        made.append(slug)
        log(f"plot {p['id'] + 1} '{p.get('title', '')}' -> {slug}")
    if plan.get("plots") and clip.state.get("selected_plot") not in [p.get("id") for p in plan["plots"]]:
        first = next((p["id"] for p in plan["plots"] if not p.get("weak")), plan["plots"][0]["id"])
        clip.update(selected_plot=first)
    return made


def archive_reels(clip: Project) -> list[str]:
    """Planning a clip again replaces its plots: the reels of the old plots move to
    Projects/_old/ (never deleted). Only called when none is approved or busy."""
    moved = []
    for _, slug in sorted(reels_of(clip.slug).items()):
        dest = core.PROJECTS / "_old" / f"{slug}-{time.strftime('%Y%m%d-%H%M%S')}"
        dest.parent.mkdir(parents=True, exist_ok=True)
        n = 2
        while dest.exists():
            dest, n = dest.with_name(f"{dest.name}.{n}"), n + 1
        shutil.move(str(core.PROJECTS / slug), dest)
        moved.append(slug)
    return moved


# --------------------------------------------------------------------------- views (read only)

def _has_video(slug: str) -> bool:
    try:
        return (core.PROJECTS / slug / "render" / f"{slug}.mp4").is_file()
    except (OSError, ValueError):
        return False


def _pace(slug: str) -> dict | None:
    d = find_step_dir(Project(slug), "assemble")
    tl = read_json(d / "timeline.json") if d else None
    pace = tl.get("pace") if isinstance(tl, dict) else None
    if not isinstance(pace, dict):
        return None
    return {k: pace.get(k) for k in ("cuts_per_10s", "median_shot", "seconds", "longest_pause", "cuts")}


def _own(st: dict) -> str | None:
    """A clip's own status, as far as it matters beside its reels'."""
    s = st.get("status")
    return {"stopping": "running", "plotted": None, "split": None}.get(s, s)


def clip_status(st: dict, reel_states: Sequence[dict]) -> str:
    """What one clip shows: the most urgent of its own status and its plot reels' (most_urgent).
    Planned with nothing rendered (every plot held) -> "held". A legacy reel shows its own."""
    if is_legacy_reel(st):
        return most_urgent([st.get("status")], st.get("status") or "error") or "error"
    got = most_urgent([_own(st)] + [plot_status(r) for r in reel_states])
    if got:
        return got
    return "held" if st.get("status") == "plotted" else str(st.get("status") or "queued")


def _title(st: dict) -> str:
    t = st.get("title")
    return t.strip() if isinstance(t, str) and t.strip() else str(st.get("source_name") or st.get("slug"))


def _split(slug: str) -> dict:
    d = find_step_dir(Project(slug), "split")
    data = read_json(d / "split.json") if d else None
    return data if isinstance(data, dict) else {}


def _duration(slug: str) -> float | None:
    d = find_step_dir(Project(slug), "transcribe")
    tr = read_json(d / "transcript.json") if d else None
    dur = tr.get("duration") if isinstance(tr, dict) else None
    if dur is None:
        dur = _split(slug).get("duration")
    return round(float(dur), 3) if isinstance(dur, (int, float)) and not isinstance(dur, bool) else None


def _clip_numbers(slug: str, states: dict[str, dict]) -> tuple[str, int, int]:
    """(status, plot_count, ready_count) of the clip `slug`."""
    st = states[slug]
    if is_legacy_reel(st):
        return clip_status(st, []), 0, int(_has_video(slug))
    reels = reels_of(slug, states)
    n = len(load(Project(slug)).get("plots", []))
    return (clip_status(st, [states[r] for r in reels.values()]), n,
            sum(1 for r in reels.values() if _has_video(r)))


def _is_recording(st: dict, states: dict[str, dict]) -> bool:
    """Shown in the left column: not a plot reel, and not a clip of a recording that still exists."""
    return not is_plot_reel(st) and _now(st.get("parent"), states) is None


def _clips_of(slug: str, states: dict[str, dict]) -> list[dict]:
    """The clips of the recording `slug` as the API lists them."""
    st = states[slug]
    if st.get("damaged"):
        return []
    out = []
    if st.get("kind") == "source":
        for i, c in enumerate(_split(slug).get("clips") or []):
            if not isinstance(c, dict):
                continue
            child = _now(c.get("slug"), states)
            status, n, ready = _clip_numbers(child, states) if child else (None, 0, 0)
            out.append({"index": i, "title": str(c.get("title") or ""), "topic": str(c.get("topic") or ""),
                        "reason": str(c.get("reason") or ""), "score": c.get("score"), "raw": c.get("raw"),
                        "pieces": c.get("pieces") or [], "slug": child, "status": status,
                        "plot_count": n, "ready_count": ready,
                        "legacy": bool(child and is_legacy_reel(states[child]))})
        return out
    status, n, ready = _clip_numbers(slug, states)
    dur = _duration(slug)
    plan = load(Project(slug))
    return [{"index": 0, "title": _title(st), "topic": str(plan.get("topic") or st.get("title") or ""),
             "reason": "", "score": None, "raw": dur,
             "pieces": [[0.0, dur]] if dur else [], "slug": slug, "status": status,
             "plot_count": n, "ready_count": ready, "legacy": is_legacy_reel(st)}]


def _recording_status(st: dict, clips: list[dict]) -> str:
    if st.get("damaged"):
        return "error"
    own = _own(st) if st.get("kind") == "source" else None
    return most_urgent([own] + [c["status"] for c in clips]) or str(st.get("status") or "queued")


def _legacy(st: dict, clips: list[dict]) -> bool:
    return any(c.get("legacy") for c in clips) if st.get("kind") == "source" else is_legacy_reel(st)


def recordings() -> dict:
    """GET /api/recordings: the left column - raw recordings only, newest first."""
    states = _states()
    out = []
    for slug, st in states.items():
        if not _is_recording(st, states):
            continue
        clips = _clips_of(slug, states)
        out.append({"slug": slug, "title": _title(st), "source_name": str(st.get("source_name") or slug),
                    "created": st.get("created") or 0, "status": _recording_status(st, clips),
                    "clip_count": len(clips), "legacy": _legacy(st, clips)})
    out.sort(key=lambda r: r["created"], reverse=True)
    return {"recordings": out}


def recording(slug: str) -> dict:
    """GET /api/recordings/{slug}: one recording and its clips."""
    states = _states()
    st = states[slug]
    clips = _clips_of(slug, states)
    return {"slug": slug, "title": _title(st), "status": _recording_status(st, clips),
            "duration": _duration(slug), "legacy": _legacy(st, clips), "kind": st.get("kind"), "clips": clips}


def recording_of(slug: str, states: dict[str, dict]) -> str:
    """The recording a clip (or a plot reel) belongs to: its parent when that still exists."""
    st = states.get(slug, {})
    if is_plot_reel(st):
        clip = _now(st.get("plot_of"), states)
        return recording_of(clip, states) if clip else slug
    return _now(st.get("parent"), states) or slug


def _text(ids, by_id: dict) -> str:
    return " ".join(str(by_id[i].get("text", "")).strip() for i in ids if i in by_id)


def spoken(text: str, fillers) -> str:
    """`text` as the reel says it: without the filler words Pace & Cut removes ("Um, so join us."
    -> "So join us."). Invariant SK1: the words left are the words of `text` that are not
    fillers, in order; only the first letter may change case."""
    from .pace_math import norm_word
    fill = {norm_word(f) for f in fillers or []}
    out = " ".join(w for w in str(text or "").split() if norm_word(w) not in fill)
    return out[:1].upper() + out[1:]


def clip_plots(slug: str) -> dict:
    """GET /api/clips/{slug}/plots: the plots of one clip, each with its reel's status.
    legacy true: a reel made before plots existed - no plots, `legacy_reel` is its project.
    legacy false with no plots: not planned yet (the clip's own project says why)."""
    states = _states()
    st = states[slug]
    if is_plot_reel(st):                                  # asked with a reel's name: its clip is meant
        slug = _now(st.get("plot_of"), states) or slug
        st = states[slug]
    rec = recording_of(slug, states)
    if is_legacy_reel(st):
        return {"slug": slug, "recording": rec, "status": clip_status(st, []), "legacy": True,
                "selected": None, "plots": [], "legacy_reel": slug}
    plan = load(Project(slug))
    reels = reels_of(slug, states)
    d = find_step_dir(Project(slug), "transcribe")
    tr = read_json(d / "transcript.json") if d else None
    by_id = {g["id"]: g for g in tr.get("segments", [])} if isinstance(tr, dict) else {}
    cta = plan.get("cta") if isinstance(plan.get("cta"), dict) else None
    fillers = (core.load_settings().get("cutting") or {}).get("fillers") or []
    plots = []
    for p in plan.get("plots", []):
        reel = reels.get(p.get("id"))
        pace = _pace(reel) if reel else None
        hook = p.get("hook") or {}
        plots.append({
            "id": p.get("id"), "title": p.get("title") or "", "goal": p.get("goal"), "why": p.get("why") or "",
            "hook": {"kind": hook.get("kind"), "text": hook.get("text") or "", "seconds": hook.get("seconds"),
                     "mode": hook.get("mode")},
            "middle": [{"point": m.get("point") or "", "text": _text(m.get("ids") or [], by_id)}
                       for m in p.get("middle") or []],
            "ending": {"text": _text((p.get("ending") or {}).get("ids") or [], by_id)},
            "cta": spoken((cta or {}).get("text"), fillers) or None if p.get("cta_ids") else None,
            "seconds": (pace or {}).get("seconds") or p.get("seconds"),
            "weak": bool(p.get("weak")), "weak_reason": p.get("weak_reason") or None,
            "suggested_line": p.get("suggested_line") or None, "note": p.get("note") or None,
            "status": plot_status(states.get(reel) if reel else None), "reel": reel,
            "has_video": bool(reel and _has_video(reel)), "pace": pace})
    ids = [p["id"] for p in plots]
    sel = st.get("selected_plot")
    if sel not in ids:
        sel = next((p["id"] for p in plots if p["reel"]), ids[0] if ids else None)
    return {"slug": slug, "recording": rec, "status": clip_status(st, [states[r] for r in reels.values()]),
            "legacy": False, "selected": sel, "topic": plan.get("topic") or "", "plots": plots,
            "legacy_reel": None}
