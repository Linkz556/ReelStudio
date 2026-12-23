"""Diagrams and windows are total: any window size, any clean spec - drawn, or dropped, never a crash.
And readable: a diagram is drawn with every text whole at >= 36 px (48 px on the full screen), or
it is not drawn there at all (TX1) - then it is shown larger (split, full screen) or dropped.

Regression: 2026-12-21 "data scrubbing and sandboxing", step Overlay Check. The face-avoiding
placement shrank the mid_right window to 40% (180 x 168, body 168 x 111); the three-step flow
had a negative box height and PIL raised "y1 must be greater than or equal to y0", failing the step.
Rewritten 2026-12-22 (docs/overlay-readability-plan.md): the old FL3 / DG5 kept a diagram that
"drew before" even with 16 px or cut text; text that small is what nobody could read. Windows no
longer shrink (graphics.place: RD1-RD4), so the sizes below are the ones a diagram really gets.

Invariants: graphics.diagram DG1-DG6, graphics.flow_layout FL1-FL3, graphics.window WN1,
graphics.overlay_canvas OC1, graphics._fit F4, overlay_check._layout / _frame DG4.
No model, no GPU.  Run:  .venv/bin/python -m pytest -q tests/test_diagram_fit.py
"""
from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

from hypothesis import given, settings, strategies as st
from PIL import Image, ImageDraw

import app.steps.overlay_check as oc
from app import graphics
from app.overlay_rules import clean_diagram

REAL_SPEC = {"type": "flow", "steps": ["INPUT", "SCRUBBING", "MODEL"], "heading": "PIPELINE"}
REAL_RECT = (880, 1132, 180, 168)              # the window of the crash: x, y do not matter, w, h do
SMALLEST = (243, 120, 594, 360)                # the smallest window place() can give now (RD1, RD2)
BODIES = {"smallest window": graphics.body_size(SMALLEST), "top": graphics.body_size(graphics.LAYOUTS["top"]),
          "top_left": graphics.body_size(graphics.LAYOUTS["top_left"]),
          "mid_right": graphics.body_size(graphics.LAYOUTS["mid_right"]),
          "split": graphics.body_size(graphics.split_rect())}
FULL_BODY = graphics.body_size(graphics.FULL_WIN)


def body_size(rect):
    return graphics.body_size(rect)


@contextmanager
def rectangles():
    """Every rectangle PIL is asked to draw, with the size of the image it is drawn on."""
    seen, real = [], ImageDraw.ImageDraw.rectangle

    def spy(self, xy, *a, **kw):
        seen.append((tuple(xy), self.im.size))
        return real(self, xy, *a, **kw)

    ImageDraw.ImageDraw.rectangle = spy
    try:
        yield seen
    finally:
        ImageDraw.ImageDraw.rectangle = real


@contextmanager
def texts():
    """Every string PIL is asked to write."""
    seen, real = [], ImageDraw.ImageDraw.text

    def spy(self, xy, text, *a, **kw):
        seen.append(str(text))
        return real(self, xy, text, *a, **kw)

    ImageDraw.ImageDraw.text = spy
    try:
        yield seen
    finally:
        ImageDraw.ImageDraw.text = real


# --------------------------------------------------------------------------- specs

WORDS = ["INPUT", "SCRUBBING", "MODEL", "SANDBOX", "4-BIT", "QUANTIZATION", "VRAM", "TOKENS", "PER",
         "SECOND", "A", "CONTEXT", "WINDOW", "TAILSCALE", "SUPERCALIFRAGILISTICEXPIALIDOCIOUS-TOKENIZER"]


def phrase(n):
    return st.lists(st.sampled_from(WORDS), min_size=1, max_size=n).map(" ".join)


heading = st.one_of(st.none(), phrase(6))
value = st.floats(0.001, 1e9, allow_nan=False, allow_infinity=False)


def _with_heading(kind, **fields):
    return st.fixed_dictionaries({"type": st.just(kind), "heading": heading, **fields}).map(
        lambda d: {k: v for k, v in d.items() if v is not None})


spec_st = st.one_of(
    st.fixed_dictionaries({"type": st.just("big_number"),
                           "value": st.sampled_from(["3", "70%", "1,000,000", "24 GB", "10X FASTER"]),
                           "unit": st.one_of(st.none(), phrase(3)), "note": st.one_of(st.none(), phrase(5))})
    .map(lambda d: {k: v for k, v in d.items() if v is not None}),
    _with_heading("comparison", items=st.lists(
        st.fixed_dictionaries({"label": phrase(3), "value": value},
                              optional={"text": phrase(3)}), min_size=2, max_size=3)),
    _with_heading("flow", steps=st.lists(phrase(5), min_size=2, max_size=4)),
    _with_heading("list", items=st.lists(
        st.fixed_dictionaries({"text": phrase(5), "ok": st.booleans()}), min_size=2, max_size=4)),
    _with_heading("mapping", rows=st.lists(
        st.fixed_dictionaries({"from": phrase(5), "to": phrase(5)}), min_size=2, max_size=4)),
    _with_heading("checklist", items=st.lists(st.fixed_dictionaries({"text": phrase(5)}), min_size=2, max_size=5)),
    st.fixed_dictionaries({"type": st.just("quote"), "heading": phrase(4), "text": phrase(12)}),
)
size_st = st.one_of(st.integers(-20, 260), st.integers(-20, 1100))      # tiny sizes get half the draws


min_text_st = st.sampled_from([16, graphics.MIN_TEXT, graphics.FULL_TEXT])

EVERYDAY = ["CHECK", "MEMORY", "PICK", "A", "SIZE", "RUN", "IT", "LOCAL", "MODEL", "FASTER", "CHEAPER", "PRIVATE",
            "QUANTIZED", "4-BIT", "TOKENS", "CONTEXT", "GPU", "VRAM"]            # at most 9 letters each


def everyday(n):
    return st.lists(st.sampled_from(EVERYDAY), min_size=1, max_size=n).map(" ".join)


def _ev_heading(kind, **fields):
    return st.fixed_dictionaries({"type": st.just(kind), "heading": st.one_of(st.none(), everyday(3)), **fields}).map(
        lambda d: {k: v for k, v in d.items() if v is not None})


everyday_spec_st = st.one_of(
    st.fixed_dictionaries({"type": st.just("big_number"), "value": st.sampled_from(["3", "70%", "24 GB", "10X"]),
                           "unit": st.one_of(st.none(), everyday(3)), "note": st.one_of(st.none(), everyday(3))})
    .map(lambda d: {k: v for k, v in d.items() if v is not None}),
    _ev_heading("comparison", items=st.lists(st.fixed_dictionaries(
        {"label": everyday(3), "value": st.floats(1, 100)}, optional={"text": everyday(3)}), min_size=2, max_size=3)),
    _ev_heading("flow", steps=st.lists(everyday(3), min_size=2, max_size=4)),
    _ev_heading("list", items=st.lists(st.fixed_dictionaries({"text": everyday(3), "ok": st.booleans()}),
                                       min_size=2, max_size=4)),
    _ev_heading("mapping", rows=st.lists(st.fixed_dictionaries({"from": everyday(3), "to": everyday(3)}),
                                         min_size=2, max_size=4)),
    _ev_heading("checklist", items=st.lists(st.fixed_dictionaries({"text": everyday(3)}), min_size=2, max_size=5,
                                            unique_by=lambda i: i["text"])),
)


# --------------------------------------------------------------------------- the real crash

def test_real_failing_call_no_longer_raises():
    """The exact call of the crash: clean_diagram(spec) drawn into the 168 x 111 body."""
    dspec = clean_diagram(REAL_SPEC, "")
    assert dspec == REAL_SPEC
    with rectangles() as seen:
        out = graphics.diagram(dspec, 168, 111)
    assert out is None                         # three boxes of readable text need far more than 111 px
    assert all(x0 <= x1 and y0 <= y1 for (x0, y0, x1, y1), _ in seen)
    # and a window that small is no longer possible: placement never goes under 594 x 360
    for layout in graphics.LAYOUTS:
        if layout != "full":
            assert all(o[2] >= 594 and o[3] >= 360 for o in graphics.place_options(layout, (318, 369, 560, 676)))


def test_real_flow_in_every_place_it_can_be_shown_now():
    """The flow of the failed run: too much for the smallest window at 36 px - so it is shown in a
    bigger one, in the split panel or on the full screen, never with smaller text."""
    shown = {name: (img.info["text_px"] if (img := graphics.diagram(REAL_SPEC, *size)) is not None else None)
             for name, size in BODIES.items()}
    assert shown["smallest window"] is None
    assert all(px >= graphics.MIN_TEXT for name, px in shown.items() if name != "smallest window"), shown
    full = graphics.diagram(REAL_SPEC, *FULL_BODY, graphics.FULL_TEXT)
    assert full is not None and full.info["text_px"] >= graphics.FULL_TEXT
    assert graphics.full_diagram(REAL_SPEC, "PIPELINE").size == (graphics.W, graphics.H)


def test_the_diagrams_the_2026_12_22_reel_dropped_are_shown_now():
    """Intro reel: 'SETUP STEPS' was squeezed into 200 x 188 and three more diagrams were dropped
    as 'does not fit its window' (200 x 188, 180 x 168). In the split panel they all fit at 36 px+."""
    specs = [{"type": "checklist", "heading": "SETUP STEPS", "items": ["INSTALL", "CHECK VRAM", "RUN IT"]},
             {"type": "flow", "steps": ["REPETITIVE TASK", "LOCAL MODEL", "DONE FOR YOU"]},
             {"type": "list", "heading": "WHY RUN IT LOCALLY", "items": [{"text": "your data stays home", "ok": True},
                                                                       {"text": "no monthly bill", "ok": True}]},
             {"type": "mapping", "rows": [{"from": "CLOUD MODEL", "to": "THEIR RULES"},
                                          {"from": "LOCAL MODEL", "to": "YOUR RULES"}]}]
    for spec in specs:
        dspec = clean_diagram(spec, "")
        assert graphics.diagram(dspec, 188, 131) is None                       # the old 200 x 188 window: unreadable
        img = graphics.diagram(dspec, *BODIES["split"])
        assert img is not None and img.info["text_px"] >= graphics.MIN_TEXT, spec


# --------------------------------------------------------------------------- DG1-DG6, FL1-FL3

@settings(max_examples=500, deadline=None)
@given(spec_st, size_st, size_st, min_text_st)
def test_diagram_DG1_to_DG3_and_DG5(spec, w, h, mt):
    with rectangles() as seen, texts() as written:
        img = graphics.diagram(spec, w, h, mt)                                   # DG1: never raises
    for (x0, y0, x1, y1), (cw, ch) in seen:                                      # DG2
        assert 0 <= x0 <= x1 <= cw - 1 and 0 <= y0 <= y1 <= ch - 1, (spec, w, h, (x0, y0, x1, y1))
    assert img is None or img.size == (w, h)                                     # DG3
    if w < 1 or h < 1:
        assert img is None
    if img is not None:                                                          # DG5 (TX1)
        assert img.info["text_px"] is not None and img.info["text_px"] >= mt, (spec, w, h)
        assert not any("…" in t for t in written), written                       # nothing is cut


@settings(max_examples=200, deadline=None)
@given(spec_st.filter(lambda s: s["type"] != "quote"), st.sampled_from(sorted(BODIES)))
def test_diagram_DG5_all_text_is_drawn_in_the_real_window_sizes(spec, name):
    """In the bodies a diagram really gets: when it is drawn, every word of every row / step /
    item is on it (no heading counted: a tightened layout may leave that out)."""
    dspec = clean_diagram(spec, "")
    if dspec is None:
        return
    with texts() as written:
        img = graphics.diagram(dspec, *BODIES[name])
    if img is None:
        return
    drawn = " ".join(written).upper().split()
    need = []
    need += [w for s_ in dspec.get("steps", []) for w in str(s_).upper().split()]
    for it in dspec.get("items", []):
        need += str(it.get("text", "")).upper().split() + str(it.get("label", "")).upper().split()
    for r in dspec.get("rows", []):
        need += r["from"].upper().split() + r["to"].upper().split()
    if dspec["type"] == "big_number":
        need += dspec["value"].upper().split()
    assert all(w in drawn for w in need), (dspec, written)


@settings(max_examples=300, deadline=None)
@given(spec_st, size_st, size_st)
def test_diagram_draws_what_clean_diagram_returns(spec, w, h):
    """The specs above are the shapes the plan produces: clean_diagram keeps or drops them, and
    whatever it keeps is drawn or dropped without an error."""
    dspec = clean_diagram(spec, "")
    if dspec is not None:
        img = graphics.diagram(dspec, w, h)
        assert img is None or img.size == (w, h)


@settings(max_examples=60, deadline=None)
@given(st.one_of(st.none(), st.integers(), st.text(max_size=8), st.lists(st.integers(), max_size=3),
                 st.dictionaries(st.sampled_from(["type", "steps", "items", "rows", "heading", "value"]),
                                 st.one_of(st.none(), st.integers(), st.text(max_size=8),
                                           st.sampled_from(["flow", "list", "mapping", "comparison", "checklist"]),
                                           st.lists(st.one_of(st.integers(), st.text(max_size=6)), max_size=5)))),
       size_st, size_st)
def test_diagram_body_never_raises_even_for_junk(spec, w, h):
    """overlay_check's wrapper: whatever the spec, an image or (None, a reason) - never an error."""
    body, why = oc._diagram_body(spec, (0, 0, w, h))
    assert (body is None) == bool(why)


@settings(max_examples=300, deadline=None)
@given(everyday_spec_st)
def test_diagram_DG6_everyday_diagrams_fit_the_full_screen(spec):
    """FS2: a diagram of everyday size (fields of at most 3 words, words of at most 9 letters)
    always has a place where it can be read - the full screen, at >= 48 px."""
    dspec = clean_diagram(spec, "")
    if dspec is not None:
        img = graphics.diagram(dspec, *FULL_BODY, graphics.FULL_TEXT)
        assert img is not None and img.info["text_px"] >= graphics.FULL_TEXT, dspec
        assert graphics.full_diagram(dspec, "A TITLE") is not None


@settings(max_examples=300, deadline=None)
@given(st.lists(phrase(5), min_size=2, max_size=4), st.integers(1, 1100), st.integers(1, 1100), min_text_st)
def test_flow_layout_FL1_to_FL3(steps, w, h, mt):
    pad = max(24, w // 18)
    lay = graphics.flow_layout(steps, w, h, pad, mt)
    n = len(steps)

    def whole(c):
        return all(graphics._whole(s, graphics.anton, c["tw"], c["lines"], c["th"], mt) for s in steps)

    if lay is None:
        assert graphics.diagram({"type": "flow", "steps": steps}, w, h, mt) is None
        return
    assert lay["gap"] in graphics.FLOW_GAPS
    across, down = (1, n) if lay["vertical"] else (n, 1)
    assert pad + across * lay["bw"] + (across - 1) * lay["gap"] + 8 <= w - 1         # FL1: inside, shadow too
    assert lay["y"] >= 0 and lay["y"] + down * lay["bh"] + (down - 1) * lay["gap"] + 8 <= h - 1
    assert whole(lay)                                                                # FL2: every step whole, >= mt px
    img = graphics.diagram({"type": "flow", "steps": steps}, w, h, mt)
    assert img is not None and img.info["text_px"] >= mt


def test_flow_layout_FL3_first_candidate_that_shows_everything():
    """Gaps tighten before the flow turns: the planned 40 px gap when it fits, then tighter."""
    steps = REAL_SPEC["steps"]
    gaps = {}
    for h in range(420, 200, -6):
        lay = graphics.flow_layout(steps, 300, h, 24)
        gaps[h] = lay and (lay["vertical"], lay["gap"])
    assert gaps[420] == (True, 40) and gaps[204] is None
    seen = [g[1] for g in gaps.values() if g]
    assert seen == sorted(seen, reverse=True) and len(set(seen)) >= 3
    shown = [h for h, g in gaps.items() if g]
    assert shown == list(range(420, min(shown) - 1, -6))                 # once it stops fitting it never comes back


def test_flow_turns_sideways_when_stacking_cannot_fit():
    """A wide, low body: stacked boxes are too low for text at any gap, side by side they fit (FL2)."""
    steps = ["IN", "OUT"]
    w, h = 400, 170                               # planned: stacked (boxes side by side < 190 px wide)
    pad = max(24, w // 18)
    assert (w - 2 * pad - 40) / 2 < 190 and (h - 2 * pad - 16) // 2 - 12 < graphics._line_h(graphics.anton)
    lay = graphics.flow_layout(steps, w, h, pad)
    assert lay is not None and not lay["vertical"]
    assert graphics.diagram({"type": "flow", "steps": steps}, w, h).size == (w, h)


def test_tightened_layouts_never_show_cut_or_small_text():
    """A mapping in ever smaller bodies: full, then without its heading, then not at all - never a
    small diagram of 'INTER…' and 'UNTR…', never text under 36 px."""
    mapping = {"type": "mapping", "heading": "TRUST LEVELS",
               "rows": [{"from": "INTERNET", "to": "UNTRUSTED"}, {"from": "TAILSCALE", "to": "SECURE"}]}
    sizes = {}
    for w, h in ((906, 479), (582, 279), (582, 200), (400, 279), (258, 195)):
        with texts() as written:
            img = graphics.diagram(mapping, w, h)
        sizes[(w, h)] = None if img is None else (img.info["text_px"], "TRUST LEVELS" in written)
    assert sizes[(906, 479)][1] and sizes[(906, 479)][0] >= 36               # as planned, with its heading
    assert sizes[(582, 279)] is not None and sizes[(582, 279)][0] >= 36      # the smallest window still shows it
    assert sizes[(582, 200)] == (36, False)                                  # heading left out, text still 36 px
    assert sizes[(400, 279)] is None and sizes[(258, 195)] is None           # 'UNTRUSTED' does not fit: not drawn
    items = {"type": "list", "heading": "BEFORE YOU START",
             "items": [{"text": "check vram", "ok": True}, {"text": "no swap", "ok": False}]}
    assert graphics.diagram(items, 582, 279).info["text_px"] >= 36
    assert graphics.diagram(items, 213, 153) is None


# --------------------------------------------------------------------------- the other helpers

@settings(max_examples=150, deadline=None)
@given(st.integers(-50, 1300), st.integers(-50, 2100), st.integers(-30, 1200), st.integers(-30, 2000),
       st.sampled_from(["top", "top_left", "mid_right", "full", "nonsense"]),
       st.sampled_from(["", "A", "PRE-MODEL SANITIZATION", "A VERY LONG WINDOW TITLE THAT GOES ON AND ON"]))
def test_overlay_canvas_OC1_and_window_WN1(x, y, w, h, layout, label):
    body = Image.new("RGB", (7, 5), "white")
    out = graphics.overlay_canvas(body, layout, label, (x, y, w, h))
    assert out.size == (graphics.W, graphics.H) and out.mode == "RGBA"              # OC1
    win = graphics.window(body, w, h, label)
    assert win.size == (max(1, w) + graphics.SHADOW, max(1, h) + graphics.SHADOW)    # WN1


def test_overlay_canvas_same_pixels_as_before_inside_the_frame():
    """Pasting on the empty canvas (clips at the edge) equals the old alpha_composite."""
    body = Image.new("RGB", (40, 30), (229, 57, 53))
    rect = graphics.LAYOUTS["mid_right"]
    old = Image.new("RGBA", (graphics.W, graphics.H), (0, 0, 0, 0))
    old.alpha_composite(graphics.window(body, rect[2], rect[3], "A TITLE"), rect[:2])
    assert graphics.overlay_canvas(body, "mid_right", "A TITLE", rect).tobytes() == old.tobytes()


@settings(max_examples=200, deadline=None)
@given(st.one_of(st.just(""), phrase(14)), st.sampled_from(["anton", "mono"]), st.integers(-40, 120),
       st.integers(1, 5), st.integers(-10, 200), st.one_of(st.none(), st.integers(-40, 60)),
       st.sampled_from([16, 36, 48]))
def test_fit_F4_and_text_block_total_for_tiny_boxes(text, font, max_w, max_lines, start, max_h, mt):
    fn = graphics.anton if font == "anton" else graphics._mono
    f, lines = graphics._fit(text, fn, max_w, max_lines, start, mt, max_h=max_h)
    assert f.size >= mt and len(lines) <= max_lines
    assert all(f.getlength(l) <= max(max_w, 0) for l in lines)                       # F1 holds down to nothing
    assert graphics._fit(text, fn, max_w, max_lines, start, max_h=max_h)[0].size >= graphics.MIN_TEXT == 36
    img = Image.new("RGB", (64, 48), "white")
    y = graphics._text_block(ImageDraw.Draw(img), (3, 4), text, fn, max_w, max_lines, start, (0, 0, 0),
                             center=True, max_h=max_h, vcenter=True)
    assert y >= 4 and img.size == (64, 48)


@settings(max_examples=300, deadline=None)
@given(phrase(8), st.sampled_from(["anton", "mono"]), st.integers(60, 700), st.integers(1, 4), st.integers(20, 200),
       st.integers(30, 400), st.sampled_from([16, 36, 48]))
def test_fit_F5_text_that_fits_whole_keeps_every_word(text, font, max_w, max_lines, start, max_h, mt):
    fn = graphics.anton if font == "anton" else graphics._mono
    if graphics._whole(text, fn, max_w, max_lines, max_h, mt):
        f, lines = graphics._fit(text, fn, max_w, max_lines, start, mt, max_h=max_h)
        assert " ".join(lines) == " ".join(text.split()) and f.size >= mt


def test_fit_F5_the_word_an_odd_start_size_lost():
    """Found by the property above: 'INPUT INPUT SCRUBBING SCRUBBING MODEL' in a 248 x 163 box,
    start 53 px - the sizes tried were 53, 51 ... 37, never 36, and the cut path dropped 'MODEL'."""
    f, lines = graphics._fit("INPUT INPUT SCRUBBING SCRUBBING MODEL", graphics.anton, 248, 3, 53, 36, max_h=163)
    assert (f.size, lines) == (36, ["INPUT INPUT", "SCRUBBING", "SCRUBBING MODEL"])


# --------------------------------------------------------------------------- DG4: overlay_check shows it larger or drops it

class Ctx:
    def __init__(self, root):
        self.logs, self.artifacts = [], []
        self.project = SimpleNamespace(dir=root, rel=lambda p: str(p.relative_to(root)))

    def log(self, m):
        self.logs.append(m)

    def artifact(self, path, label):
        self.artifacts.append(label)


TL = {"duration": 60.0, "fps": 30}
CFG = {"max_fullscreen": 2}
MONSTER = {"type": "flow", "steps": ["SUPERCALIFRAGILISTICEXPIALIDOCIOUS-TOKENIZER-PIPELINE", "MODEL"]}
LONG = {"type": "mapping", "rows": [{"from": "QUANTIZATION SHRINKS EVERY SINGLE WEIGHT", "to": "SMALLER FILE ON DISK"},
                                    {"from": "CONTEXT WINDOW HOLDS THE TOKENS", "to": "MORE VRAM IN USE"},
                                    {"from": "SCRUBBING REMOVES PRIVATE DATA", "to": "SAFE TO SEND OUT"},
                                    {"from": "SANDBOX KEEPS TOOLS LOCKED IN", "to": "NOTHING LEAKS OUT"}]}


def _slot(i, spec, layout="mid_right", start=None):
    start = 1.0 + 6 * i if start is None else start
    return {"index": i, "start": start, "end": start + 3, "layout": layout, "kind": "diagram", "reason": "r",
            "spoken": "", "title": f"TITLE {i}", "spec": spec}


def _decisions(monkeypatch):
    seen = []
    monkeypatch.setattr(oc.audit, "decision", lambda what, choice, why, rule=None, **ev: seen.append(
        {"what": what, "choice": choice, "why": why, "rule": rule, **ev}))
    return seen


def _show(ctx, slots, root, track=(), pace="focus"):
    """The layout stage and the framing of overlay_check, for planned diagrams."""
    placed = oc._layout(ctx, slots, pace, TL, list(track), [], CFG, root)
    kept, dropped = [], []
    for s in slots:
        d = placed[s["index"]]
        rec = oc._frame(ctx, s, d, root) if d["mode"] != "none" else d["why"]
        if isinstance(rec, str):
            dropped.append({"index": s["index"], "reason": rec})
        else:
            kept.append(rec)
    return placed, kept, dropped


def test_DG4_a_diagram_too_big_for_its_window_goes_larger_and_the_step_goes_on(tmp_path, monkeypatch):
    """A mapping that fits its window is shown there; one with long rows does not fit a window at
    36 px and is DRAWN for the full screen (FS2); one that fits nowhere is dropped with a decision."""
    seen = _decisions(monkeypatch)
    mapping = {"type": "mapping", "heading": "TRUST LEVELS",
               "rows": [{"from": "INTERNET", "to": "UNTRUSTED"}, {"from": "TAILSCALE", "to": "SECURE"}]}
    slots = [_slot(0, mapping, "top_right"), _slot(1, LONG), _slot(2, MONSTER)]
    assert graphics.diagram(LONG, *BODIES["mid_right"]) is None and graphics.diagram(LONG, *FULL_BODY, 48) is not None
    ctx = Ctx(tmp_path)
    placed, kept, dropped = _show(ctx, slots, tmp_path)
    assert [(k["index"], k["mode"]) for k in kept] == [(0, "window"), (1, "full")]
    assert [d["index"] for d in dropped] == [2]
    assert kept[0]["rect"] == list(graphics.LAYOUTS["top_right"])               # no face: its planned spot (SPL3)
    assert Image.open(tmp_path / kept[0]["raw"]).size == body_size(kept[0]["rect"])
    assert kept[0]["text_px"]["body"] >= 36 and kept[0]["text_px"]["title"] >= 28
    assert Image.open(tmp_path / kept[1]["layer"]).size == (graphics.W, graphics.H)
    assert kept[1]["text_px"]["body"] >= 48 and kept[1]["end"] - kept[1]["start"] >= 2.5   # FS2, AR3
    assert (tmp_path / "00.png").exists() and (tmp_path / "01.png").exists() and not (tmp_path / "02.png").exists()
    drop = [d for d in seen if d["choice"] == "dropped"]
    assert len(drop) == 1 and drop[0]["what"].startswith("#2") and drop[0]["rule"] == "FS4"
    assert "full screen" in drop[0]["why"]
    full = next(d for d in seen if d["what"].startswith("#1 layout"))
    assert full["choice"] == "full screen (diagram)" and full["rule"] == "FS2"
    assert any("its text does not show whole" in t for t in full["tried"])
    assert any('#2 dropped "TITLE 2"' in m for m in ctx.logs)


def test_DG4_on_a_close_up_the_diagram_goes_into_the_split_panel(tmp_path, monkeypatch):
    """The reel of 2026-12-22: the flow did not fit the 200 x 188 window and was dropped. Now the
    smallest window is 594 x 360; the flow does not fit that at 36 px either - it is shown in a split."""
    _decisions(monkeypatch)
    face, core = (243, 200, 594, 900), (300, 520, 480, 480)     # eyes a third of the way down the frame
    track = [(k * 0.25, face, core) for k in range(240)]
    ctx = Ctx(tmp_path)
    placed, kept, dropped = _show(ctx, [_slot(0, REAL_SPEC, "top_left", start=24.0)], tmp_path, track)
    assert not dropped and kept[0]["mode"] == "split" and kept[0]["layout"] == "split"
    assert kept[0]["text_px"]["body"] >= 36
    assert 0 < kept[0]["dy"] <= graphics.SPLIT_H
    layer = Image.open(tmp_path / kept[0]["layer"])
    assert layer.getchannel("A").crop((0, 0, graphics.W, graphics.SPLIT_H)).getextrema() == (255, 255)   # SP1


@settings(max_examples=40, deadline=None)
@given(st.lists(st.tuples(spec_st.filter(lambda s: s["type"] != "quote"), st.sampled_from(sorted(graphics.LAYOUTS))),
                min_size=1, max_size=4), st.sampled_from(["focus", "fast"]), st.booleans())
def test_DG4_every_diagram_is_kept_or_dropped_never_an_error(tmp_path_factory, items, pace, close_up):
    root = tmp_path_factory.mktemp("dg4")
    slots = [_slot(i, spec, layout) for i, (spec, layout) in enumerate(items)]
    slots = [s for s in slots if clean_diagram(s["spec"], "") is not None]
    face = (235, 281, 706, 964)
    track = [(k * 0.25, face, graphics.core_zone(face)) for k in range(240)] if close_up else []
    ctx = Ctx(root)
    placed, kept, dropped = _show(ctx, slots, root, track, pace)                     # never raises
    assert sorted([k["index"] for k in kept] + [d["index"] for d in dropped]) == [s["index"] for s in slots]
    for k in kept:
        assert Image.open(root / k["layer"]).size == (graphics.W, graphics.H)
        assert k["text_px"]["body"] >= (graphics.FULL_TEXT if k["mode"] == "full" else graphics.MIN_TEXT)   # TX1
        assert k["text_px"]["title"] >= 28
        if k["mode"] == "window":
            assert Image.open(root / k["raw"]).size == body_size(k["rect"])
            assert k["rect"][2] >= 594 and k["rect"][3] >= 360                       # RD1, RD2
    for d in dropped:
        assert d["reason"]


def test_DG4_a_drawing_error_drops_the_diagram_too(tmp_path, monkeypatch):
    seen = _decisions(monkeypatch)
    monkeypatch.setattr(oc.graphics, "diagram", lambda *a: 1 / 0)
    assert "ZeroDivisionError" in oc._diagram_body(REAL_SPEC, (600, 800, 640, 440))[1]
    ctx = Ctx(tmp_path)
    placed, kept, dropped = _show(ctx, [_slot(0, REAL_SPEC)], tmp_path)
    assert kept == [] and [d["index"] for d in dropped] == [0]
    assert seen[-1]["choice"] == "dropped"


def test_unfit_diagram_covers_no_time_for_the_gap_rescue(monkeypatch):
    """A diagram that will be dropped must not hide a hole from _rescue_gaps."""
    _decisions(monkeypatch)
    fits, unfit = _slot(0, REAL_SPEC, start=1.0), _slot(1, REAL_SPEC, start=12.0)
    unfit["no_fit"] = oc.NO_FIT                    # what run() notes for a slot the layout stage dropped
    near_miss = {"path": "a.jpg", "verdict": {"flaws": [], "title_match": 5, "speech_match": 4, "score": 20}}
    image = {"index": 5, "start": 11.0, "end": 14.0, "title": "T5", "spoken": "x", "candidates": [near_miss]}
    ctx = Ctx(None)
    oc._rescue_gaps(ctx, [image], [], [fits, unfit], 20.0, {"max_silence": 10.0})
    assert image.get("pick") is near_miss


# --------------------------------------------------------------------------- FS1-FS4: a picture nobody can read small

def _picture_slot(root, i, *, alt=False, spec=None, size=(640, 400)):
    """A web slot whose pick depends on small text (LOOK: needs_detail), as run() hands it to the
    layout stage: `alt` = another candidate that passed and reads fine, `spec` = the diagram of
    the same point that stands by (alt_spec)."""
    def cand(name, needs_detail, score):
        Image.new("RGB", size, (40, 90, 160)).save(root / name)
        return {"path": name, "hash": name, "kind": "web", "source": "wikimedia",
                "verdict": {"pass": True, "needs_detail": needs_detail, "score": score, "flaws": [],
                            "title_match": 8, "speech_match": 8, "clarity": 8, "ai_look": 0}}
    pick = cand(f"pick{i}.png", True, 30)
    s = {"index": i, "start": 2.0 + 6 * i, "end": 5.0 + 6 * i, "layout": "top_left", "kind": "web", "reason": "r",
         "spoken": "", "title": f"BENCHMARK TABLE {i}", "candidates": [pick], "pick": pick}
    if alt:
        s["candidates"].append(cand(f"alt{i}.png", False, 20))
    if spec:
        s["alt_spec"] = spec
    return s


def test_FS_order_for_a_picture_that_depends_on_small_text(tmp_path, monkeypatch):
    seen = _decisions(monkeypatch)
    mapping = {"type": "mapping", "rows": [{"from": "4-BIT", "to": "HALF THE VRAM"}, {"from": "8-BIT", "to": "FULL QUALITY"}]}
    slots = [_picture_slot(tmp_path, 0, alt=True, spec=mapping),      # FS2: the diagram, full screen
             _picture_slot(tmp_path, 1, alt=True, spec=mapping),      # FS2 again (budget: 2)
             _picture_slot(tmp_path, 2, alt=True, spec=mapping),      # budget spent -> FS3: the readable candidate
             _picture_slot(tmp_path, 3, spec=mapping),                # FS3: the diagram in a window
             _picture_slot(tmp_path, 4)]                              # FS4: nothing readable -> dropped
    assert not oc._full_ok(slots[0]["pick"], tmp_path)[0]             # 640 x 400: not worth the full screen (FW)
    ctx = Ctx(tmp_path)
    placed, kept, dropped = _show(ctx, slots, tmp_path)
    got = {k["index"]: (k["mode"], k["source"]) for k in kept}
    assert got == {0: ("full", "diagram"), 1: ("full", "diagram"), 2: ("window", "wikimedia"), 3: ("window", "diagram")}
    assert [d["index"] for d in dropped] == [4]
    by = {k["index"]: k for k in kept}
    assert by[0]["text_px"]["body"] >= graphics.FULL_TEXT and by[0]["end"] - by[0]["start"] >= 2.5
    assert by[2]["raw"] == "alt2.png"                                 # never the picture nobody could read
    assert by[3]["text_px"]["body"] >= graphics.MIN_TEXT
    rules = {d["what"].split()[0]: d["rule"] for d in seen if " layout " in d["what"]}
    assert rules == {"#0": "FS2", "#1": "FS2", "#2": "FS3, SPL3", "#3": "FS3, SPL3", "#4": "FS4"}   # SPL3: no face here
    assert any("already has 2 full screen" in t for d in seen if d["what"].startswith("#2") for t in d["tried"])
    assert "depends on small text or fine detail" in dropped[0]["reason"]


def test_FS1_a_worthy_picture_that_needs_detail_goes_full_screen(tmp_path, monkeypatch):
    _decisions(monkeypatch)
    s = _picture_slot(tmp_path, 0, spec=REAL_SPEC, size=(1080, 1920))
    monkeypatch.setattr(oc, "_full_ok", lambda c, root: (True, ""))
    placed, kept, dropped = _show(Ctx(tmp_path), [s], tmp_path)
    assert not dropped and (kept[0]["mode"], kept[0]["raw"], kept[0]["placed"]["rule"]) == ("full", "pick0.png", "FS1")
    assert kept[0]["end"] - kept[0]["start"] <= 2.5               # a full-screen picture stays short


# --------------------------------------------------------------------------- holding an overlay longer keeps the rules

def test_holding_longer_keeps_SPL6_and_RD4_or_is_undone(monkeypatch):
    """_hold_gaps stretches the overlay before a hole (max_silence). Afterwards: a split's ends
    are on caption page borders again and its dy follows the face; a window that would touch the
    eyes or mouth in its longer time goes back to what it was."""
    _decisions(monkeypatch)
    from app.layout_rules import is_border, split_dy
    fps, dur = 30, 40.0
    runs = [(k, k + 20) for k in range(0, 1200, 20)]                   # a caption page every 2/3 s
    low, high = (300, 520, 480, 480), (300, 250, 480, 480)
    track = [(k * 0.25, (243, 200, 594, 900), low if k * 0.25 < 9.0 else high) for k in range(160)]
    split = {"index": 0, "label": "A", "layout": "split", "rect": list(graphics.split_rect()), "dy": split_dy(low),
             "start": 4.0, "end": 6.0}
    window = {"index": 1, "label": "B", "layout": "top", "rect": [81, 120, 918, 360], "dy": 0, "start": 7.0, "end": 8.5}
    before = {0: (4.0, 6.0), 1: (7.0, 8.5)}
    split["end"], window["end"] = 6.55, 10.0                           # what _hold_gaps did
    ctx = Ctx(None)
    oc._settle_holds(ctx, [split, window], before, track, runs, fps, dur)
    f0, f1 = round(split["start"] * fps), round(split["end"] * fps)
    assert is_border(f0, runs) and is_border(f1, runs) and split["end"] > 6.0      # SPL6, still longer
    assert split["end"] <= window["start"] and split["dy"] == split_dy(low)
    assert (window["start"], window["end"]) == (7.0, 8.5)             # RD4: at 9 s the eyes come up under it
    assert any("not held longer" in m for m in ctx.logs)
