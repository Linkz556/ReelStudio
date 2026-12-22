"""Pure math for animated overlays and captions (the Motion Graphics step).

No I/O, no browser: every rule here is property-tested in tests/test_motion.py (Hypothesis).
The browser side (assets/motion/motion.js) only *draws* what these functions decide, so all
timing - when a window enters, when a caption group is killed, which character of a terminal
command is typed at time t - is fixed here and checked against its invariants.

Rendering technique ported from HyperFrames (Apache-2.0, see assets/motion/NOTICE): a page holds
one *paused* animation timeline; the renderer seeks it to t_k = k / fps for every frame k and
screenshots it. Nothing depends on wall-clock time, so the same spec always gives the same video.
"""
from __future__ import annotations

import math
from typing import Sequence

W, H = 1080, 1920

# --------------------------------------------------------------------------- frame grid

def frame_count(duration: float, fps: int) -> int:
    """Number of frames of a clip lasting `duration` seconds.
    Invariant FG1: n >= 1 and |n / fps - duration| <= 1 / (2 fps) (for duration >= 1/(2 fps))."""
    return max(1, int(round(duration * fps)))


def frame_times(duration: float, fps: int) -> list[float]:
    """Seek times t_k = k / fps, k = 0..n-1.
    Invariants:
      FG2  t_0 = 0 and t_k strictly increasing with step exactly 1 / fps
      FG3  every t_k < n / fps (no frame past the clip's end)
    """
    return [k / fps for k in range(frame_count(duration, fps))]


def active_frames(n: int, fps: int, intervals: Sequence[Sequence[float]]) -> list[bool]:
    """active[k] = frame k shows something, i.e. t_k = k / fps lies in some [s, e).
    Frames that are not active are written as a blank transparent frame without asking the
    browser (big speed-up for captions, which are off-screen between talking stretches).
    Invariants:
      AF1  len(active) == n
      AF2  active[k] <=> exists [s, e) in intervals with s <= k / fps < e
    """
    out = [False] * n
    for s, e in intervals:
        k0 = max(0, math.ceil(s * fps - 1e-9))
        k1 = min(n, math.ceil(e * fps - 1e-9))
        for k in range(k0, k1):
            out[k] = True
    return out


# --------------------------------------------------------------------------- geometry

def capture_box(rect: Sequence[int], margin: int, w: int = W, h: int = H) -> tuple[int, int, int, int]:
    """Screenshot region for a window: its rect grown by `margin` (room for the drop shadow,
    pop-in overshoot and glitch offsets), clamped to the canvas, with even width/height.
    Invariants:
      CB1  inside the canvas: 0 <= x, 0 <= y, x + cw <= w, y + ch <= h
      CB2  contains (rect grown by margin) ∩ canvas, except at most 1 px lost to even-rounding
           on the far edge when that edge is the canvas border
      CB3  cw, ch are even and >= 2
    """
    x, y, rw, rh = (int(v) for v in rect)
    x0, cw = _grow_axis(x, rw, margin, w)
    y0, ch = _grow_axis(y, rh, margin, h)
    return x0, y0, cw, ch


def _grow_axis(a: int, length: int, margin: int, size: int) -> tuple[int, int]:
    """One axis of capture_box: [a - margin, a + length + margin] ∩ [0, size], made >= 2 and even
    by growing inward from the canvas border (size is even: 1080, 1920)."""
    lo = max(0, min(a - margin, size - 2))
    hi = min(size, max(a + length + margin, lo + 2))
    if (hi - lo) % 2:
        if hi < size:
            hi += 1
        elif lo > 0:
            lo -= 1
        else:
            hi -= 1
    return lo, hi - lo


# --------------------------------------------------------------------------- enter / exit

ENTER_STYLES = ["pop", "slide", "glitch", "wipe"]


def envelope(duration: float, enter: float = 0.35, exit: float = 0.18) -> tuple[float, float]:
    """(enter_d, exit_d) for a clip of length `duration`: how long the window animates in and out.
    Long enough to read as motion, short enough that the picture is mostly still.
    Invariants:
      EN1  enter_d >= 0 and exit_d >= 0
      EN2  enter_d + exit_d <= 0.4 * duration  (the window is fully shown >= 60% of the time)
      EN3  enter_d <= enter and exit_d <= exit (never slower than asked)
    """
    d = max(float(duration), 0.0)
    e_in = min(enter, 0.25 * d)
    e_out = min(exit, 0.15 * d)
    return e_in, e_out


def pick_enters(layouts: Sequence[str], seed: int = 0) -> list[str]:
    """Entrance animation per overlay (in time order).
    Invariants:
      PE1  len(out) == len(layouts) and every value is in ENTER_STYLES + ["zoom", "panel"]
      PE2  full-screen cutaways always 'zoom', split panels always 'panel' (the panel does not
           move: its content is revealed), windows never 'zoom' or 'panel'
      PE3  two consecutive windows never share an entrance (variety)
    """
    out: list[str] = []
    prev = None
    for i, lay in enumerate(layouts):
        if lay in ("full", "split"):
            out.append("zoom" if lay == "full" else "panel")
            continue
        k = (i * 7 + seed) % len(ENTER_STYLES)
        style = ENTER_STYLES[k]
        if style == prev:
            style = ENTER_STYLES[(k + 1) % len(ENTER_STYLES)]
        out.append(style)
        prev = style
    return out


# --------------------------------------------------------------------------- captions

def caption_groups(pages: Sequence[Sequence[dict]],
                   events: Sequence[tuple[float, float, int, int]]) -> list[tuple[float, float]]:
    """On-screen window [t0, t1) for every caption page, from its word events (timing.caption_events).
    A page with no surviving event gets (0, 0) = never shown.
    Invariants (given E1: events sorted and end_i <= start_{i+1}):
      CG1  shown windows are sorted and disjoint: t1_i <= t0_j for i < j  ->  ONE group on screen,
           the previous one is hard-killed when the next appears
      CG2  every event (s, e, p, _) lies inside its page's window: t0_p <= s and e <= t1_p
      CG3  len(out) == len(pages)
    """
    out = [[math.inf, -math.inf] for _ in pages]
    for s, e, p, _ in events:
        out[p][0] = min(out[p][0], s)
        out[p][1] = max(out[p][1], e)
    return [(a, b) if a < b else (0.0, 0.0) for a, b in out]


def fit_font(text_len: int, base: float, max_w: float, char_w: float, min_size: float) -> float:
    """Font size so a line of `text_len` glyphs, each `char_w` em wide, fits `max_w` px.
    Invariants:
      FF1  min_size <= size <= base
      FF2  size * char_w * text_len <= max_w, unless size == min_size
    """
    if text_len <= 0:
        return base
    return max(min_size, min(base, max_w / (char_w * text_len)))


# --------------------------------------------------------------------------- terminal inserts

MONO_ADVANCE = 0.6   # JetBrains Mono: every glyph is 600/1000 em wide


TERM_FONT = (32, 56)   # px: a terminal's text is never smaller than 32 (TX1); up to 56 in a wide body (split panel)


def term_font(body_w: float, pad_px: float) -> int:
    """Font size of a terminal whose body is body_w px wide: about 24 columns' worth, kept
    readable. Invariant TF1: TERM_FONT[0] <= size <= TERM_FONT[1], non-decreasing in body_w."""
    return max(TERM_FONT[0], min(TERM_FONT[1], int((body_w - 2 * pad_px) / (MONO_ADVANCE * 24))))


def term_cols(width_px: float, font_px: float, pad_px: float) -> int:
    """Characters per row in a terminal window.  Invariant TC1: cols >= 8 and
    cols * MONO_ADVANCE * font_px <= width_px - 2 * pad_px whenever that allows >= 8 columns."""
    return max(8, int((width_px - 2 * pad_px) / (MONO_ADVANCE * font_px)))


def wrap_line(text: str, cols: int, indent: int = 0) -> list[str]:
    """Hard-wrap one terminal line at `cols` characters, breaking at spaces when possible.
    Continuation rows start with `indent` spaces (so they sit under the text after '> ').
    Invariants:
      TW1  every row has <= cols characters
      TW2  no visible character is lost, duplicated or reordered:
           "".join(rows).replace(" ", "") == text with all whitespace removed
      TW3  at least one row; the first row has no added indent
    """
    words = text.split()
    if not words:
        return [""]
    indent = max(0, min(indent, cols - 1))
    rows: list[str] = []
    cur, room = "", cols
    for w in words:
        while w:
            sep = 1 if cur else 0
            if len(cur) + sep + len(w) <= room:      # fits on this row
                cur = f"{cur} {w}" if cur else w
                w = ""
            elif cur:                                # flush the row, retry on a new one
                rows.append(cur)
                cur, room = "", cols - indent
            else:                                    # a word longer than a row: split it
                rows.append(w[:room])
                w, room = w[room:], cols - indent
    if cur:
        rows.append(cur)
    return [r if i == 0 else " " * indent + r for i, r in enumerate(rows)]


def type_schedule(lines: Sequence[dict], start: float, end: float, cps: float = 30.0,
                  max_cps: float = 75.0, gap: float = 0.12) -> list[dict]:
    """When each terminal line types / appears, inside [start, end] (clip seconds).
    lines: [{"kind": "cmd" | "out", "text": str}]. Commands are typed character by character,
    output lines appear whole. If everything does not fit at `cps`, typing speeds up to at most
    `max_cps`; lines that still do not fit are dropped from the end.
    Returns [{"kind", "text", "t0", "t1"}] (t1 = when the last character is on screen).
    Invariants:
      TS1  the kept lines are a prefix of `lines`, in order
      TS2  start <= t0_0, t0_i <= t1_i <= t0_{i+1} (sequential, no overlap), t1_last <= end
      TS3  cmd lines type at <= max_cps:  len(text) / (t1 - t0) <= max_cps (+eps)
      TS4  if everything fits at cps, nothing is dropped
    """
    span = max(0.0, end - start)
    if span <= 0 or not lines:
        return []

    def need(rate: float, k: int) -> float:
        tot = 0.0
        for ln in lines[:k]:
            tot += (len(ln["text"]) / rate if ln["kind"] == "cmd" else 0.0) + gap
        return tot

    n = len(lines)
    rate = cps
    if need(cps, n) > span:
        # cheapest speed-up that fits everything; else as fast as allowed and drop lines
        typed = sum(len(ln["text"]) for ln in lines if ln["kind"] == "cmd")
        fixed = gap * n
        rate = typed / (span - fixed) if span > fixed and typed else max_cps
        rate = min(max(rate, cps), max_cps)
        while n > 0 and need(rate, n) > span + 1e-9:
            n -= 1
    out, t = [], start
    for ln in lines[:n]:
        dur = len(ln["text"]) / rate if ln["kind"] == "cmd" else 0.0
        t0 = t + gap
        t1 = min(t0 + dur, end)
        t0 = min(t0, t1)
        out.append({"kind": ln["kind"], "text": ln["text"], "t0": t0, "t1": t1})
        t = t1
    return out


def typed_chars(line: dict, t: float) -> int:
    """Characters of `line` visible at time t (what motion.js draws).
    Invariants:
      TY1  0 <= result <= len(text), and result == 0 for t < t0, == len(text) for t >= t1
      TY2  non-decreasing in t
      TY3  output lines ('out') are all-or-nothing
    """
    n = len(line["text"])
    if t < line["t0"]:
        return 0
    if t >= line["t1"] or line["kind"] != "cmd" or line["t1"] <= line["t0"]:
        return n
    return min(n, int(n * (t - line["t0"]) / (line["t1"] - line["t0"])))


# --------------------------------------------------------------------------- window titles
# The title bar is TITLE_H px tall (the one definition: graphics.py, motion.py and motion.css's
# --title-h use it; TITLE_INNER_H px inside its bottom rule). A title is never cut off: it shrinks
# first, then breaks onto two lines, then shrinks further. JetBrains Mono is monospaced: every
# glyph advances 0.6 em (measured: 0.5998-0.6003), TITLE_CHAR_W adds headroom.
# Readable (TX1): a real title is drawn at >= TITLE_MIN px in every window the layout rules allow
# (>= TITLE_MIN_WIN px wide) - the bar is tall enough for two lines of that size.

TITLE_H = 72
TITLE_CHAR_W = 0.602
TITLE_INNER_H = TITLE_H - 6
TITLE_LINE_H = 1.05
TITLE_ONE_LINE = (38,)      # max size on one line
TITLE_TWO_LINE = 30         # max size on two lines: 2 * 30 * 1.05 <= 66
TITLE_MIN = 28              # px: the smallest size a real title is drawn at (FT6)
TITLE_MIN_WIN = 594         # px: the narrowest window (graphics.RD_W[0])
TITLE_WORD = 26             # the longest word that fits one line of TITLE_MIN px text in that window


def title_space(win_w: float) -> float:
    """Pixels a title may use inside a window of width win_w: borders, padding, the square
    icon and a >= 14 px rule either side are taken off (motion.css needs 148, graphics.window less)."""
    return max(40.0, win_w - 150.0)


def _split2(words: Sequence[str]) -> tuple[str, str]:
    """Two lines from words, the longer line as short as possible (ties: first line longer)."""
    best = None
    for k in range(1, len(words)):
        a, b = " ".join(words[:k]), " ".join(words[k:])
        key = (max(len(a), len(b)), -len(a))
        if best is None or key < best[0]:
            best = (key, a, b)
    assert best is not None
    return best[1], best[2]


def fit_title(text: str, win_w: float) -> tuple[int, list[str]]:
    """(font px, lines) for a window title, upper-cased and whitespace-normalised.
    Invariants:
      FT1  every line fits: len(line) * TITLE_CHAR_W * size <= title_space(win_w)
      FT2  nothing is dropped: " ".join(lines) == the normalised upper-case title
      FT3  1 <= len(lines) <= 2, and the lines fit the bar:
           len(lines) * size * TITLE_LINE_H <= TITLE_INNER_H
      FT4  1 <= size <= 38; the layout (one or two lines) with the bigger font wins, ties -> one
      FT5  monotone: a wider window never gets a smaller font for the same title
      FT6  readable (TX1): size >= TITLE_MIN (28 px) in every window >= TITLE_MIN_WIN px wide, for
           a title of at most 28 characters whose words are at most TITLE_WORD characters long -
           what overlay_rules.short_title returns for anything but a single monster word (that
           word is still shown whole, smaller: FT2 comes first)"""
    t = " ".join(str(text).upper().split())
    if not t:
        return TITLE_ONE_LINE[0], [""]
    room = title_space(win_w)

    def size_for(n: int, cap: int) -> int:
        return max(1, min(cap, int(room / (TITLE_CHAR_W * max(1, n)))))

    one = size_for(len(t), TITLE_ONE_LINE[0])
    words = t.split(" ")
    if len(words) < 2:
        return one, [t]
    a, b = _split2(words)
    two = size_for(max(len(a), len(b)), TITLE_TWO_LINE)
    if two <= one:                    # two lines would not be bigger: keep one line
        return one, [t]
    return two, [a, b]


# --------------------------------------------------------------------------- checklist template

def check_times(n: int, start: float, end: float, draw: float = 0.28,
                max_slot: float = 0.7) -> list[tuple[float, float]]:
    """When each of n red checks is drawn into its box: (t0, t1) per item, top to bottom.
    Checks start once the window has landed (start) and the last is finished by `end`; on a long
    window they keep a brisk cadence (one per <= max_slot s) instead of crawling.
    Invariants:
      CT1  len == n, and start <= t0 <= t1 <= max(start, end) for every check
      CT2  in order and never overlapping: t1_k <= t0_(k+1)
      CT3  each check takes min(draw, slot) > 0 whenever end > start
      CT4  checks are evenly spaced: t0_(k+1) - t0_k is the same for every k"""
    if n <= 0:
        return []
    avail = max(0.0, end - start)
    slot = min(avail / n, max_slot)
    d = min(draw, slot)
    return [(start + k * slot, start + k * slot + d) for k in range(n)]
