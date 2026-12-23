"""Property tests for app/motion_math.py (Motion Graphics step). Every invariant named in a
docstring there (FG, AF, CB, EN, PE, CG, FF, TC, TW, TS, TY) is checked here. No browser, no GPU.

Run:  .venv/bin/python -m pytest -q tests/test_motion.py
"""
from __future__ import annotations


from hypothesis import given, strategies as st

from app.motion_math import (ENTER_STYLES, MONO_ADVANCE, active_frames, capture_box, caption_groups,
                             envelope, fit_font, frame_count, frame_times, pick_enters, term_cols,
                             type_schedule, typed_chars, wrap_line)
from app.timing import caption_events, caption_pages
from tests.test_invariants import EPS, _clean, messy_words

fps_s = st.sampled_from([24, 25, 30, 60])
dur_s = st.floats(0.0, 120.0, allow_nan=False)


# --------------------------------------------------------------------------- frame grid

@given(dur_s, fps_s)
def test_frame_grid_FG1_to_FG3(d, fps):
    n = frame_count(d, fps)
    assert n >= 1                                                                   # FG1
    if d >= 1 / (2 * fps):
        assert abs(n / fps - d) <= 1 / (2 * fps) + EPS
    ts = frame_times(d, fps)
    assert len(ts) == n and ts[0] == 0                                              # FG2
    for a, b in zip(ts, ts[1:]):
        assert abs((b - a) - 1 / fps) < 1e-9
    assert all(t < n / fps for t in ts)                                             # FG3


@given(st.integers(1, 400), fps_s,
       st.lists(st.tuples(st.floats(-2, 20), st.floats(0, 5)).map(lambda p: (p[0], p[0] + p[1])),
                max_size=8))
def test_active_frames_AF1_AF2(n, fps, ivs):
    act = active_frames(n, fps, ivs)
    assert len(act) == n                                                            # AF1
    for k in range(n):
        t = k / fps
        expect = any(s <= t < e for s, e in ivs)
        # boundary frames: t == s exactly may be computed through float rounding either way
        near = any(abs(t - s) < 1e-6 or abs(t - e) < 1e-6 for s, e in ivs)
        assert act[k] == expect or near                                             # AF2


# --------------------------------------------------------------------------- geometry

rects = st.tuples(st.integers(-200, 1200), st.integers(-200, 2000),
                  st.integers(1, 1200), st.integers(1, 2000))


@given(rects, st.integers(0, 120))
def test_capture_box_CB1_to_CB3(rect, margin):
    x, y, w, h = capture_box(rect, margin)
    assert 0 <= x and 0 <= y and x + w <= 1080 and y + h <= 1920                    # CB1
    assert w % 2 == 0 and h % 2 == 0 and w >= 2 and h >= 2                          # CB3
    rx, ry, rw, rh = rect                                                           # CB2
    gx0, gy0 = max(0, rx - margin), max(0, ry - margin)
    gx1, gy1 = min(1080, rx + rw + margin), min(1920, ry + rh + margin)
    if gx1 - gx0 >= 2 and gy1 - gy0 >= 2:
        assert x <= gx0 and y <= gy0
        assert x + w >= gx1 - (1 if gx1 == 1080 else 0)
        assert y + h >= gy1 - (1 if gy1 == 1920 else 0)


# --------------------------------------------------------------------------- enter / exit

@given(st.floats(0, 30, allow_nan=False), st.floats(0, 2), st.floats(0, 2))
def test_envelope_EN1_to_EN3(d, enter, exit_):
    a, b = envelope(d, enter, exit_)
    assert a >= 0 and b >= 0                                                        # EN1
    assert a + b <= 0.4 * d + EPS                                                   # EN2
    assert a <= enter + EPS and b <= exit_ + EPS                                    # EN3


@given(st.lists(st.sampled_from(["top", "top_left", "top_right", "mid_left", "mid_right", "full", "split"]),
                max_size=30), st.integers(0, 1000))
def test_pick_enters_PE1_to_PE3(layouts, seed):
    out = pick_enters(layouts, seed)
    assert len(out) == len(layouts) and all(o in ENTER_STYLES + ["zoom", "panel"] for o in out)  # PE1
    for lay, o in zip(layouts, out):
        assert (o == "zoom") == (lay == "full")                                     # PE2
        assert (o == "panel") == (lay == "split")                                   # PE2: a split panel never flies in
    windows = [o for o in out if o not in ("zoom", "panel")]
    assert all(a != b for a, b in zip(windows, windows[1:]))                        # PE3


@given(st.floats(-100, 2000, allow_nan=False), st.floats(0, 400, allow_nan=False))
def test_term_font_TF1(w, extra):
    from app.motion_math import TERM_FONT, term_font
    a, b = term_font(w, 26), term_font(w + extra, 26)
    assert TERM_FONT[0] <= a <= b <= TERM_FONT[1]                                   # TF1: never under 32 px (TX1)
    assert TERM_FONT[0] >= 32


def test_split_item_is_opaque_from_first_to_last_frame():
    """SP2: a split's panel neither enters nor leaves - no exit fade, the whole panel is captured,
    and its title and body are those of the full-width panel."""
    from app import graphics
    from app.motion import body_box, overlay_item, window_box
    o = {"index": 3, "start": 4.0, "end": 7.0, "layout": "split", "mode": "split", "rect": list(graphics.split_rect()),
         "dy": 200, "kind": "web", "label": "CONTEXT ENGINE"}
    it = overlay_item(o, "panel", "file:///x.png", 30, frames=90)
    assert it["split"] and it["exit_d"] == 0.0 and it["type"] == "window"
    assert it["rect"] == list(graphics.split_rect())
    assert window_box(it) == (0, 0, graphics.W, graphics.SPLIT_H)
    x, y, w, h = body_box(it["rect"])
    assert y >= graphics.SPLIT_TOP + graphics.TITLE_H and y + h <= graphics.SPLIT_H and w == graphics.W - 2 * graphics.BORDER
    term = overlay_item({**o, "kind": "terminal", "lines": [{"kind": "cmd", "text": "nvidia-smi"}]}, "panel", None, 30, 90)
    assert term["type"] == "terminal" and term["split"] and term["font_px"] >= 32
    full = overlay_item({**o, "layout": "full", "spec": {"type": "flow", "steps": ["A", "B"]}}, "zoom", "file:///x.png", 30, 90)
    assert full["type"] == "full" and full["plain"] and not full["split"]


# --------------------------------------------------------------------------- captions

@given(messy_words(), st.integers(1, 4))
def test_caption_groups_CG1_to_CG3(words, max_words):
    pages = caption_pages(words, _clean, max_words, 16, 0.35)
    ev = caption_events(pages)
    groups = caption_groups(pages, ev)
    assert len(groups) == len(pages)                                                # CG3
    shown = [g for g in groups if g[1] > g[0]]
    for (a0, a1), (b0, b1) in zip(shown, shown[1:]):
        assert a1 <= b0 + EPS                                                       # CG1: one at a time
    for s, e, p, _ in ev:
        assert groups[p][0] <= s + EPS and e <= groups[p][1] + EPS                  # CG2


@given(st.integers(0, 60), st.floats(20, 200), st.floats(100, 1000), st.floats(0.3, 1.0),
       st.floats(10, 60))
def test_fit_font_FF1_FF2(n, base, max_w, cw, min_size):
    s = fit_font(n, base, max_w, cw, min(min_size, base))
    assert min(min_size, base) - EPS <= s <= base + EPS                             # FF1
    if n and s > min(min_size, base) + EPS:
        assert s * cw * n <= max_w + 1e-6                                           # FF2


# --------------------------------------------------------------------------- terminal

@given(st.floats(100, 1080), st.floats(10, 80), st.floats(0, 60))
def test_term_cols_TC1(width, font, pad):
    c = term_cols(width, font, pad)
    assert c >= 8
    if (width - 2 * pad) / (MONO_ADVANCE * font) >= 8:
        assert c * MONO_ADVANCE * font <= width - 2 * pad + 1e-6


texts = st.text(alphabet="abcxyz-_./:=0123456789  \t", max_size=200)


@given(texts, st.integers(1, 60), st.integers(0, 6))
def test_wrap_line_TW1_to_TW3(text, cols, indent):
    rows = wrap_line(text, cols, indent)
    assert len(rows) >= 1                                                           # TW3
    assert all(len(r) <= cols for r in rows)                                        # TW1
    assert "".join(rows).replace(" ", "") == "".join(text.split())                  # TW2
    if rows[0]:
        assert not rows[0].startswith(" ")


@st.composite
def term_lines(draw):
    n = draw(st.integers(0, 12))
    return [{"kind": draw(st.sampled_from(["cmd", "out"])),
             "text": draw(st.text(alphabet="abc -./", max_size=80))} for _ in range(n)]


@given(term_lines(), st.floats(0, 3), st.floats(0, 10), st.floats(5, 60))
def test_type_schedule_TS1_to_TS4(lines, start, span, cps):
    end = start + span
    max_cps = max(cps, 75.0)
    sch = type_schedule(lines, start, end, cps=cps, max_cps=max_cps)
    assert [(l["kind"], l["text"]) for l in sch] == \
        [(l["kind"], l["text"]) for l in lines[:len(sch)]]                         # TS1
    t = start
    for l in sch:                                                                   # TS2
        assert t - EPS <= l["t0"] <= l["t1"] + EPS
        t = l["t1"]
    assert t <= end + 1e-6
    for l in sch:                                                                   # TS3
        if l["kind"] == "cmd" and l["text"]:
            assert len(l["text"]) / max(l["t1"] - l["t0"], 1e-12) <= max_cps * (1 + 1e-6)
    need = sum((len(l["text"]) / cps if l["kind"] == "cmd" else 0) + 0.12 for l in lines)
    if span > 0 and need <= span - 1e-6:
        assert len(sch) == len(lines)                                               # TS4


@given(term_lines(), st.floats(0, 10), st.lists(st.floats(-1, 12), min_size=2, max_size=20))
def test_typed_chars_TY1_to_TY3(lines, span, ts):
    for l in type_schedule(lines, 0.0, span):
        vals = [typed_chars(l, t) for t in sorted(ts)]
        n = len(l["text"])
        assert all(0 <= v <= n for v in vals)                                       # TY1
        assert typed_chars(l, l["t0"] - 0.01) == 0 and typed_chars(l, l["t1"]) == n
        assert all(a <= b for a, b in zip(vals, vals[1:]))                          # TY2
        if l["kind"] == "out":
            assert all(v in (0, n) for v in vals)                                   # TY3


# --------------------------------------------------------------------------- pipeline fixtures

def test_overlay_plan_terminal_kind_is_sanitised_and_capped():
    """Terminal overlays from the LLM: lines cleaned, empty ones dropped, at most max_terminal,
    never full-screen (fixture test - judgement steps are not property-tested)."""
    from app.steps.overlay_plan import MAX_TERM_CHARS, MAX_TERM_LINES, _enforce
    cfg = {"max_fullscreen": 2, "min_gap": 2.0, "max_gap": 5.0, "max_terminal": 1}
    raw = [
        {"start": 3, "end": 6, "layout": "full", "kind": "terminal", "label": "bench",
         "lines": [{"kind": "cmd", "text": "llama-bench  -m\tm.gguf"}, {"kind": "weird", "text": "x" * 500},
                   {"text": ""}, "not a dict"] + [{"kind": "out", "text": f"l{i}"} for i in range(10)]},
        {"start": 9, "end": 12, "layout": "top", "kind": "terminal", "label": "second",
         "lines": [{"kind": "cmd", "text": "nvidia-smi"}]},
        {"start": 15, "end": 18, "layout": "top", "kind": "terminal", "label": "empty", "lines": []},
    ]
    out = _enforce(raw, 60.0, cfg, lambda m: None)
    terms = [o for o in out if o["kind"] == "terminal"]
    assert len(terms) == 1                                                          # capped
    t = terms[0]
    assert t["layout"] != "full"
    assert t["lines"][0] == {"kind": "cmd", "text": "llama-bench -m m.gguf"}         # whitespace collapsed
    assert t["lines"][1]["kind"] == "cmd" and len(t["lines"][1]["text"]) == MAX_TERM_CHARS
    assert len(t["lines"]) <= MAX_TERM_LINES


@given(st.lists(st.fixed_dictionaries({"kind": st.sampled_from(["cmd", "out"]),
                                       "text": st.text(alphabet="abc -./=0123456789", max_size=150)}),
                max_size=10),
       st.integers(60, 1080), st.integers(60, 1000))
def test_terminal_body_never_crashes_and_has_requested_size(lines, w, h):
    from app import graphics
    im = graphics.terminal_body(lines, w, h)
    assert im.size == (w, h)
