"""Pure rules for HOW an overlay is shown: a window, a split, the full screen - or not at all.

No I/O, no model, no pictures: every rule here is property-tested in tests/test_layout_rules.py
(Hypothesis). The steps only do what these functions decide (overlay_plan, overlay_check,
captions, kdenlive).

The problem they solve (docs/overlay-readability-plan.md): on a close-up the face fills the frame,
and windows that keep off the whole face shrink until nobody can read them. So:

  * a window keeps a readable size (graphics RD1-RD3) and may cover hair, forehead, neck or
    shoulders - never the CORE ZONE, eyes to mouth (graphics.core_zone, RD4);
  * when a window would cover too much of the face, the overlay becomes a SPLIT: an opaque panel
    over the top of the frame, the speaker moved down below it, the captions at the seam;
  * a full screen is for content that cannot be read in either;
  * each reel has a PACE: one overlay at a time (focus) or up to two (fast).

Times are seconds on the output timeline; frames are output frames (fps from the settings).
"""
from __future__ import annotations

import math
from typing import Callable, Sequence

from .graphics import (COVER_OK, COVER_RELIEF, FULL_WIN, H, LAYOUTS, SPLIT_H, _overlap, face_cover, place,
                       split_rect, union)

EPS = 1e-6

# --------------------------------------------------------------------------- the speaker's face over time

SAMPLE_STEP = 0.25        # s between the frames the face is looked for in


SCORE_NEAR = 0.1          # a face counts when its score is within this of the best face's score
FACE_REL = 0.4            # ... and it is at least this wide, relative to the speaker's face


def trusted_faces(rows: Sequence[Sequence[float]]) -> list[Sequence[float]]:
    """The faces of one frame that are believed: rows of [x, y, w, h, ..., score] (YuNet), the
    speaker first. The detector also "sees" faces in curly hair, a pillow or a waving hand - with
    a clearly lower score (0.65-0.76 against 0.91 for the real face, 2026-12-22 intro reel); one
    such box made the zone to keep clear 1000 px tall and two overlays were dropped for it.
    Invariants (tests/test_layout_rules.py):
      FC1  a sub-list of rows; empty only when rows is empty
      FC2  every face kept scores >= the best score - SCORE_NEAR and is >= FACE_REL x as wide as
           the first one
      FC3  the first one - the speaker - is the biggest (w x h) of the faces scoring that well
    """
    rows = [r for r in rows if len(r) >= 5]
    if not rows:
        return []
    best = max(r[-1] for r in rows)
    good = [r for r in rows if r[-1] >= best - SCORE_NEAR]
    speaker = max(good, key=lambda r: r[2] * r[3])
    return [speaker] + [r for r in good if r is not speaker and r[2] >= FACE_REL * speaker[2]]


def zone_at(track: Sequence[Sequence], t0: float, t1: float) -> tuple[tuple | None, tuple | None]:
    """(face box, core zone) while an overlay is up from t0 to t1: the unions of what was seen in
    that time. track = [(t, face | None, core | None)], sorted by t.
    Invariants:
      ZA1  every sample with t0 <= t <= t1 lies inside the unions (nothing seen is forgotten)
      ZA2  an interval shorter than the sampling step still takes the nearest sample
      ZA3  (None, None) only when no face was seen around that time"""
    near = [x for x in track if t0 - EPS <= x[0] <= t1 + EPS]
    if not near and track:
        mid = (t0 + t1) / 2
        best = min(track, key=lambda x: abs(x[0] - mid))
        if abs(best[0] - mid) <= SAMPLE_STEP + (t1 - t0) / 2 + EPS:
            near = [best]
    return union([x[1] for x in near]), union([x[2] for x in near])


# --------------------------------------------------------------------------- window or split

SEAM_BAND = 180           # px under the panel that belong to the seam caption: the eyes stay below
SEAM_CAP = 85             # the seam caption's centre line, px under the panel
MOUTH_ROOM = 40           # px the mouth keeps from the bottom of the frame after the move


def split_dy(core, panel_h: int = SPLIT_H, band: int = SEAM_BAND, frame_h: int = H) -> int | None:
    """How far DOWN the speaker moves in a split (no scaling), or None when a split cannot show
    the face: dy = clamp(panel_h + band - core_top, 0, panel_h).
    Invariants:
      SPL4  0 <= dy <= panel_h - so the panel (opaque over y 0 .. panel_h) hides everything the
            move uncovers at the top of the frame
      SPL7  after the move the core zone lies below the panel and the seam caption, and inside the
            frame: core_top + dy >= panel_h + band and core_bottom + dy <= frame_h - MOUTH_ROOM.
            When that cannot be, the result is None (no split)"""
    if core is None:
        return None
    top, bottom = core[1], core[1] + core[3]
    dy = int(min(max(panel_h + band - top, 0), panel_h))
    if top + dy < panel_h + band or bottom + dy > frame_h - MOUTH_ROOM:
        return None
    return dy


def seam_shift(caption_y: int, panel_h: int = SPLIT_H) -> int:
    """How far the captions move (negative = up) while a split is on: to the seam."""
    return panel_h + SEAM_CAP - int(caption_y)


def choose_mode(face, core, window, prev_split: bool, can_split: bool | None = None) -> tuple[str, dict]:
    """("window" | "split" | "none", the numbers behind it) for one overlay.
    `window` = graphics.place()'s answer: a readable rect clear of the core zone, or None.
    Rules:
      SPL1  window if it clears the core zone and covers <= 15 % of the face box; otherwise split
      SPL2  not two splits in a row when a window that clears the core zone and covers <= 30 %
            exists (prev_split = the overlay shown before this one was a split)
      SPL3  no face found -> window (at its planned spot); nothing is split without a face
      SPL8  when a split is called for but cannot be (split_dy is None), the window is used if
            there is one - it still clears the eyes and mouth (RD4) - else "none"
    Invariants: "window" only with a window; "split" only when can_split; "none" only when there
    is neither."""
    if can_split is None:
        can_split = face is not None and split_dy(core) is not None
    if face is None:
        return ("window", {"rule": "SPL3"}) if window else ("none", {"rule": "SPL3"})
    c = round(face_cover(window, face), 4) if window else None
    info = {"cover": c, "limit": COVER_OK, "after_split_limit": COVER_RELIEF, "prev_split": bool(prev_split),
            "can_split": bool(can_split)}
    if window and c <= COVER_OK:
        return "window", {**info, "rule": "SPL1"}
    if window and prev_split and c <= COVER_RELIEF:
        return "window", {**info, "rule": "SPL2"}
    if can_split:
        return "split", {**info, "rule": "SPL1"}
    return ("window", {**info, "rule": "SPL8"}) if window else ("none", {**info, "rule": "SPL8"})


# --------------------------------------------------------------------------- splits and the captions

def caption_runs(groups: Sequence[Sequence[float]], fps: int) -> list[tuple[int, int]]:
    """The frames [k0, k1) each caption page is on screen (motion_math.caption_groups gives the
    seconds; a page is on at frame k when t0 <= k / fps < t1 - the rule motion_math.active_frames
    and the browser use). Pages never shown give (0, 0)."""
    out = []
    for t0, t1 in groups:
        k0, k1 = math.ceil(t0 * fps - 1e-9), math.ceil(t1 * fps - 1e-9)
        out.append((k0, k1) if k1 > k0 else (0, 0))
    return out


def is_border(f: int, runs: Sequence[Sequence[int]]) -> bool:
    """A frame where the picture may change without a caption page being on screen across the
    change: no page has k0 < f < k1."""
    return not any(k0 < f < k1 for k0, k1 in runs)


def _nearest_border(target: int, runs, lo: int, hi: int) -> int | None:
    cands = {target, lo, hi} | {k for r in runs for k in r}
    ok = [c for c in cands if lo <= c <= hi and is_border(c, runs)]
    return min(ok, key=lambda c: (abs(c - target), c)) if ok else None


def snap_split(start: float, end: float, runs: Sequence[Sequence[int]], fps: int, lo: int, hi: int,
               min_frames: int) -> tuple[int, int] | None:
    """Frames [s, e) for a split planned from `start` to `end` seconds: both ends moved to the
    nearest caption page border inside [lo, hi] (frames), or None when no such stretch of at least
    min_frames exists.
    Invariants:
      SPL6  no caption page is on screen across the change: every page's run [k0, k1) lies wholly
            inside [s, e) or wholly outside it
      SN1   lo <= s < e <= hi and e - s >= min_frames
      SN2   idempotent: snapping the result again gives the result"""
    if hi - lo < max(1, min_frames):
        return None
    s = _nearest_border(int(round(start * fps)), runs, lo, hi - max(1, min_frames))
    if s is None:
        return None
    e = _nearest_border(max(int(round(end * fps)), s + max(1, min_frames)), runs, s + max(1, min_frames), hi)
    return (s, e) if e is not None else None


def seam_pages(runs: Sequence[Sequence[int]], splits: Sequence[Sequence[int]]) -> list[bool]:
    """For every caption page: is it shown at the seam (its whole run inside one split)?
    With SPL6 a page that is on screen during a split at all is wholly inside it."""
    return [k1 > k0 and any(s <= k0 and k1 <= e for s, e, *_ in splits) for k0, k1 in runs]


def cut_at(total: int, splits: Sequence[Sequence[int]]) -> list[tuple[int, int, int | None]]:
    """[0, total) cut at the edges of the splits: (start, end, index of the split or None), in
    order. splits = [(s, e, ...)] sorted and disjoint.
    Invariant CU1: the pieces tile [0, total) exactly; a piece has an index iff it lies in that split."""
    out, pos = [], 0
    for i, (s, e, *_) in enumerate(splits):
        s, e = max(0, min(s, total)), max(0, min(e, total))
        if e <= s or s < pos:
            continue
        if s > pos:
            out.append((pos, s, None))
        out.append((s, e, i))
        pos = e
    if pos < total:
        out.append((pos, total, None))
    return out


def v1_entries(clips: Sequence[Sequence[int]], splits: Sequence[Sequence[int]]) -> list[tuple[int, int, int, int]]:
    """The talking-head track with the splits cut in: (timeline start, source in, source out
    INCLUSIVE, dy) per entry. clips = [(out_in, src_in, src_out_exclusive)] laid end to end,
    splits = [(s, e, dy)] in output frames, sorted and disjoint.
    Invariants:
      SPL5  the same source frame plays at every output frame as without the splits: none lost,
            none repeated (so the audio track, which is not cut, stays in sync)
      VE1   an entry has dy != 0 only inside a split, and then that split's dy
      VE2   entries are in order, never empty, and tile the clips exactly"""
    out = []
    for o0, i0, i1 in clips:
        n = i1 - i0
        if n <= 0:
            continue
        pos = o0
        for s, e, dy in splits:
            a, b = max(s, pos), min(e, o0 + n)
            if b <= a:
                continue
            if a > pos:
                out.append((pos, i0 + pos - o0, i0 + a - o0 - 1, 0))
            out.append((a, i0 + a - o0, i0 + b - o0 - 1, int(dy)))
            pos = b
        if pos < o0 + n:
            out.append((pos, i0 + pos - o0, i1 - 1, 0))
    return out


# --------------------------------------------------------------------------- pace

PACES = {"focus": {"max_live": 1, "min_show": 2.5},      # PC1: one at a time, each >= 2.5 s
         "fast":  {"max_live": 2, "min_show": 1.5}}      # PC2: at most two at once, each >= 1.5 s
TEXT_FULL_MIN = 2.5       # s a full-screen diagram (text) stays up
PICTURE_FULL_MAX = 2.0    # s a full-screen picture stays up (longer only when the pace asks for it)
MAX_DELAY = 1.5           # s an overlay may start late to wait for the one before it


def pace_of(setting, answer=None) -> str:
    """The reel's pace: settings overlays.pace when it names one, else (auto) the planning model's
    answer, else "focus". Invariant PC0: the result is "focus" or "fast"; anything missing or
    invalid gives "focus"."""
    for v in (setting, answer):
        v = str(v or "").strip().lower()
        if v in PACES:
            return v
        if v not in ("", "auto"):
            break
    return "focus"


# --------------------------------------------------------------------------- arranging a reel

def arrange(items: Sequence[dict], pace: str, dur: float, fps: int, runs: Sequence[Sequence[int]] = (),
            max_full: int = 2, fits: Callable[[dict, str, tuple], bool] | None = None) -> list[dict]:
    """Decide, in time order, how every overlay that has something to show is shown.

    items: [{"index", "start", "end", "layout", "kind": "picture" | "diagram" | "terminal",
             "track": [(t, face, core)]  (the speaker's face over time, see zone_at),
             picture only:  "full_ok" (the pick passes FW1-FW5), "unreadable" (it depends on small
                            text or fine detail), "alt" (another, readable candidate passed),
                            "diagram" (a clean diagram spec stands by)}]
    fits(item, where, rect): can the item's diagram be drawn whole in a "window" / "split" /
    "full" of that rect (TX1)? Default: yes.
    Returns one decision per item, in the order given: {"index", "mode": "window" | "split" |
    "full" | "none", "content": "pick" | "alt" | "diagram" | "terminal", "rect", "dy", "start",
    "end", "face", "core", "why", "rule", "numbers", "tried"}.

    Order of preference:
      a planned full-screen picture stays full when it is worthy (FW1-FW5) and the budget allows;
      an unreadable picture:   FS1 full-screen picture (FW1-FW5)  ->  FS2 full-screen diagram
                               ->  FS3 another readable candidate (window or split)  ->  FS4 none;
      a diagram:               window or split, when all its text shows there (TX1)
                               ->  FS2 full-screen diagram  ->  FS4 none;
      everything else:         window or split (choose_mode: SPL1-SPL3, SPL8).
    Invariants (tests/test_layout_rules.py), for the decisions that are shown (mode != "none"):
      PC1  focus: never two at once, each on screen >= 2.5 s
      PC2  fast: at most two at once, each >= 1.5 s
      PC3  two at once only as two windows that do not overlap each other (each a readable size
           clear of its core zone - RD1-RD4 - and covering <= 15 % of the face); otherwise the
           later one starts after the earlier ends (at most MAX_DELAY late) or is dropped
      AR1  a split or a full screen is alone on screen from its first frame to its last
      AR2  a window never touches the core zone seen while it is up; a split's dy obeys SPL4, SPL7
      AR3  full screens <= max_full; a full-screen diagram stays >= TEXT_FULL_MIN s
      AR4  start >= the planned start, at most MAX_DELAY later; end <= dur - 0.2
      AR5  SPL6 holds for every split (its ends are frames on caption page borders) and SPL2:
           a split follows a split only when no window covering <= 30 % was to be had
      AR6  total and deterministic: one decision per item, same input -> same output
      AR7  when the face moves too much over the planned time for any window or split, the
           overlay is shown for min_show seconds where a window or split is possible (AR4 holds)
    """
    rule = PACES[pace if pace in PACES else "focus"]
    min_show, max_live = rule["min_show"], rule["max_live"]
    fits = fits or (lambda item, where, rect: True)
    last = dur - 0.2
    placed: list[dict] = []
    fulls = 0
    out: dict[int, dict] = {}

    def over(a: float, b: float) -> list[dict]:
        return [p for p in placed if p["start"] < b - EPS and p["end"] > a + EPS]

    def free_from(it: dict) -> float | None:
        """When the screen is empty for this item: its start, or the end of what is on (AR4)."""
        t = it["start"]
        for _ in range(len(placed) + 1):
            busy = over(t, max(it["end"], t + min_show))
            if not busy:
                return t
            t = max(p["end"] for p in busy)
            if t - it["start"] > MAX_DELAY + EPS:
                return None
        return None

    def span(it: dict, t: float, least: float, most: float | None = None) -> float | None:
        e = max(it["end"], t + least)
        if most is not None:
            e = min(e, t + max(most, least))
        e = min(e, last)
        return e if e - t >= least - EPS else None

    def zone(it: dict, t: float, e: float):
        return zone_at(it.get("track") or (), t, e)

    def try_full(it: dict, content: str) -> dict | str:
        if fulls >= max_full:
            return f"the reel already has {max_full} full screen(s)"
        if content == "diagram" and not fits(it, "full", FULL_WIN):
            return "the diagram does not show whole on the full screen either"
        t = free_from(it)
        if t is None:
            return "something else is on screen and it would start too late"
        e = span(it, t, max(min_show, TEXT_FULL_MIN) if content == "diagram" else min_show,
                 None if content == "diagram" else PICTURE_FULL_MAX)
        if e is None:
            return "too close to the end of the reel"
        if over(t, e):
            return "something else is on screen"
        return {"mode": "full", "rect": [0, 0, 1080, H], "dy": 0, "start": t, "end": e}

    def try_window(it: dict, t: float, e: float, avoid=(), pair: bool = False):
        face, core = zone(it, t, e)
        planned = it.get("layout")
        win = place(planned if planned in LAYOUTS and planned != "full" else "top", face, avoid, core)
        return face, core, win

    def try_auto(it: dict, content: str) -> dict | str:
        is_diagram = content == "diagram"
        busy = over(it["start"], it["end"])
        # ---- PC3: two at once, as two windows side by side in time
        if busy and max_live >= 2 and len(busy) == 1 and busy[0]["mode"] == "window" \
                and not any(len(over(p["start"], p["end"])) > 1 for p in busy):
            # the planned time first, then just long enough to read (the face may move away later)
            ends = [span(it, it["start"], min_show), it["start"] + min_show]
            for e in dict.fromkeys(x for x in ends if x is not None and x <= last + EPS):
                if len(over(it["start"], e)) != 1:
                    continue
                face, core, win = try_window(it, it["start"], e, [busy[0]["rect"]])
                ok = (win is not None and _overlap(win, busy[0]["rect"]) == 0
                      and (face is None or face_cover(win, face) <= COVER_OK)
                      and (not is_diagram or fits(it, "window", win)))
                if ok:
                    return {"mode": "window", "rect": list(win), "dy": 0, "start": it["start"], "end": e,
                            "face": face, "core": core, "rule": "PC3",
                            "numbers": {"cover": round(face_cover(win, face), 4) if face else None,
                                        "beside": busy[0]["index"]}}
        t = free_from(it)
        if t is None:
            return "something else is on screen and it would start too late"
        e = span(it, t, min_show)
        if e is None:
            return "too close to the end of the reel"
        r = attempt(it, is_diagram, t, e)
        if isinstance(r, dict) or zone(it, t, e)[0] is None:
            return r
        # AR7: the face moved too much over the planned time (a cut, a lean) - a shorter stay,
        # where it holds still enough, is better than no overlay
        k = 0
        while k * SAMPLE_STEP <= MAX_DELAY + EPS:
            t2 = max(t, it["start"] + k * SAMPLE_STEP)
            e2 = t2 + min_show
            k += 1
            if t2 - it["start"] > MAX_DELAY + EPS or e2 > last + EPS or over(t2, e2) or (t2, e2) == (t, e):
                continue
            r2 = attempt(it, is_diagram, t2, e2)
            if isinstance(r2, dict):
                r2["notes"] = [f"the face moves too much over {t:.2f}-{e:.2f}s ({r}) - shown {t2:.2f}-{e2:.2f}s"] \
                    + list(r2.get("notes") or [])
                return r2
        return r

    def attempt(it: dict, is_diagram: bool, t: float, e: float) -> dict | str:
        face, core, win = try_window(it, t, e)
        prev_split = bool(placed) and max(placed, key=lambda p: p["start"])["mode"] == "split"
        dy = split_dy(core)
        mode, numbers = choose_mode(face, core, win, prev_split, face is not None and dy is not None)
        notes = []
        if mode == "window" and is_diagram and not fits(it, "window", win):
            notes.append(f"its text does not show whole in a {win[2]}x{win[3]} window")
            mode = "split" if face is not None and dy is not None else "none"
        if mode == "split":
            if is_diagram and not fits(it, "split", split_rect()):
                notes.append("its text does not show whole in the split panel")
                mode = "none"
            else:
                lo = max([int(math.ceil(t * fps - 1e-9))] + [int(math.ceil(p["end"] * fps - 1e-9)) for p in over(t - 1.0, t)])
                snap = snap_split(t, e, runs, fps, lo, int(last * fps), int(math.ceil(min_show * fps - 1e-9)))
                if snap is not None and not over(snap[0] / fps, snap[1] / fps) \
                        and snap[0] / fps - it["start"] <= MAX_DELAY + EPS:
                    ts, te = snap[0] / fps, snap[1] / fps
                    f2, c2 = zone(it, ts, te)
                    dy2 = split_dy(c2)
                    if dy2 is not None:
                        return {"mode": "split", "rect": list(split_rect()), "dy": dy2, "start": ts, "end": te,
                                "face": f2, "core": c2, "rule": numbers.get("rule"), "numbers": numbers,
                                "notes": notes}
                notes.append("no stretch between caption pages is free for a split")
                # SPL8: the window still clears the eyes and mouth
                mode = "window" if win and not (is_diagram and not fits(it, "window", win)) else "none"
                numbers = {**numbers, "rule": "SPL8"}
        if mode == "window":
            return {"mode": "window", "rect": list(win), "dy": 0, "start": t, "end": e, "face": face,
                    "core": core, "rule": numbers.get("rule"), "numbers": numbers, "notes": notes}
        return "; ".join(notes) or ("no readable window clears the eyes and mouth, and a split cannot show the face"
                                    if face is not None else "no place for a window")

    for it in sorted(items, key=lambda x: (x["start"], x["index"])):
        kind = it.get("kind")
        options: list[tuple[str, str, str]] = []          # (where, content, rule)
        if kind == "picture":
            if it.get("layout") == "full" and it.get("full_ok"):
                options.append(("full", "pick", "FW1-FW5"))
            if it.get("unreadable"):
                if it.get("full_ok") and it.get("layout") != "full":
                    options.append(("full", "pick", "FS1"))
                if it.get("diagram"):
                    options.append(("full", "diagram", "FS2"))
                if it.get("alt"):
                    options.append(("auto", "alt", "FS3"))
                if it.get("diagram"):
                    options.append(("auto", "diagram", "FS3"))
            else:
                options.append(("auto", "pick", "SPL1-SPL3"))
        elif kind == "diagram":
            options += [("auto", "diagram", "SPL1-SPL3"), ("full", "diagram", "FS2")]
        else:
            options.append(("auto", "terminal", "SPL1-SPL3"))
        tried, got = [], None
        for where, content, why_rule in options:
            r = try_full(it, content) if where == "full" else try_auto(it, content)
            if isinstance(r, dict):
                got = {**r, "content": content, "option": why_rule}
                break
            tried.append(f"{why_rule} {where} {content}: {r}")
        if got is None:
            zf, zc = zone(it, it["start"], it["end"])
            out[it["index"]] = {"index": it["index"], "mode": "none", "content": None, "rect": None, "dy": 0,
                                "start": it["start"], "end": it["end"], "face": list(zf) if zf else None,
                                "core": list(zc) if zc else None,
                                "why": "; ".join(tried) or (
                                    "the picture depends on small text or fine detail: unreadable in a window, "
                                    "not worth the full screen (FW1-FW5), and no diagram or other readable "
                                    "candidate stands by" if it.get("unreadable") else "nothing to show"),
                                "rule": "FS4",
                                "numbers": {}, "tried": tried}
            continue
        if got["mode"] == "full":
            fulls += 1
            got["face"], got["core"] = zone(it, got["start"], got["end"])
            got.setdefault("numbers", {})
            got["rule"] = got["option"]
        d = {"index": it["index"], "mode": got["mode"], "content": got["content"], "rect": got["rect"],
             "dy": got["dy"], "start": round(got["start"], 4), "end": round(got["end"], 4),
             "face": list(got["face"]) if got.get("face") else None,
             "core": list(got["core"]) if got.get("core") else None,
             "rule": got.get("rule") or got["option"],
             "numbers": {k: v for k, v in (got.get("numbers") or {}).items() if k != "rule"},
             "tried": tried + list(got.get("notes") or []), "option": got["option"]}
        d["why"] = _why(d)
        placed.append(d)
        out[it["index"]] = d
    return [out[it["index"]] for it in items]


def _why(d: dict) -> str:
    n = d["numbers"]
    cover = n.get("cover")
    pct = f"{cover:.0%}" if isinstance(cover, (int, float)) else "none"
    if d["mode"] == "full":
        return {"FS1": "the picture depends on detail no window shows - it is worthy of the full screen",
                "FS2": "its text cannot be read in a window - drawn for the full screen",
                }.get(d["option"], "a full-screen picture that passes FW1-FW5")
    if d["mode"] == "split":
        if any("does not show whole in a" in t and "window" in t for t in d.get("tried") or ()):
            return f"its text cannot be read in a window that clears the eyes and mouth - split, speaker moved down {d['dy']} px"
        return (f"a readable window would cover {pct} of the face (limit {COVER_OK:.0%})" if cover is not None
                else "no readable window clears the eyes and mouth") + f" - split, speaker moved down {d['dy']} px"
    if d["rule"] == "PC3":
        return f"fast pace: second window beside #{n.get('beside')}, covers {pct} of the face"
    if d["rule"] == "SPL3":
        return "no face found - window at its planned spot"
    if d["rule"] == "SPL2":
        return f"the overlay before was a split and this window covers only {pct} of the face (limit {COVER_RELIEF:.0%})"
    if d["rule"] == "SPL8":
        return f"a split was called for (window covers {pct}) but cannot be shown - the window clears eyes and mouth"
    return f"the window clears the eyes and mouth and covers {pct} of the face (limit {COVER_OK:.0%})"
