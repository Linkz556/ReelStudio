"""Diagrams and windows are total: any window size, any clean spec - drawn, or dropped, never a crash.

Regression: 2026-12-21 "data scrubbing and sandboxing", step Overlay Check. The face-avoiding
placement shrank the mid_right window to 40% (180 x 168, body 168 x 111); the three-step flow
had a negative box height and PIL raised "y1 must be greater than or equal to y0", failing the step.

Invariants: graphics.diagram DG1-DG5, graphics.flow_layout FL1-FL3, graphics.window WN1,
graphics.overlay_canvas OC1, graphics._fit F4, overlay_check._frame_diagrams DG4.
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
REAL_LAYOUT = "mid_right"                      # planned (600, 800, 450, 420), shrunk to 40%
REAL_RECT = (880, 1132, 180, 168)              # x, y do not matter to the drawing; w, h do


def body_size(rect):
    return (rect[2] - 2 * graphics.BORDER, rect[3] - graphics.TITLE_H - graphics.BORDER - graphics.BORDER // 2)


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


# --------------------------------------------------------------------------- the real crash

def test_real_failing_call_no_longer_raises():
    """The exact call of the crash: clean_diagram(spec) drawn into the 168 x 111 body."""
    dspec = clean_diagram(REAL_SPEC, "")
    assert dspec == REAL_SPEC
    assert body_size(REAL_RECT) == (168, 111)
    # 40% is the only size place() can return for this layout where the old code raised
    planned = graphics.LAYOUTS[REAL_LAYOUT]
    assert (int(planned[2] * 0.4), int(planned[3] * 0.4)) == REAL_RECT[2:]
    with rectangles() as seen:
        out = graphics.diagram(dspec, *body_size(REAL_RECT))
    assert out is None                         # three boxes of 16 px text need more than 111 px
    assert all(x0 <= x1 and y0 <= y1 for (x0, y0, x1, y1), _ in seen)


def test_real_flow_at_every_size_placement_can_give():
    """Full size and small shrinks draw as before; then gaps tighten; below that it is dropped."""
    _, _, bw, bh = graphics.LAYOUTS[REAL_LAYOUT]
    shown = {}
    for scale in (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.45, 0.4):
        w, h = body_size((0, 0, int(bw * scale), int(bh * scale)))
        lay = graphics.flow_layout(REAL_SPEC["steps"], w, h, max(24, w // 18))
        img = graphics.diagram(REAL_SPEC, w, h)
        assert (img is None) == (lay is None)
        shown[scale] = lay and lay["gap"]
    assert shown == {1.0: 40, 0.9: 40, 0.8: 40, 0.7: 32, 0.6: 16, 0.5: None, 0.45: None, 0.4: None}


# --------------------------------------------------------------------------- DG1-DG5, FL1-FL3

@settings(max_examples=500, deadline=None)
@given(spec_st, size_st, size_st)
def test_diagram_DG1_to_DG3(spec, w, h):
    with rectangles() as seen:
        img = graphics.diagram(spec, w, h)                                       # DG1: never raises
    for (x0, y0, x1, y1), (cw, ch) in seen:                                      # DG2
        assert 0 <= x0 <= x1 <= cw - 1 and 0 <= y0 <= y1 <= ch - 1, (spec, w, h, (x0, y0, x1, y1))
    assert img is None or img.size == (w, h)                                     # DG3
    if w < 1 or h < 1:
        assert img is None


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


@settings(max_examples=150, deadline=None)
@given(spec_st.filter(lambda s: s["type"] != "quote"),
       st.sampled_from([k for k in graphics.LAYOUTS if k != "full"]))
def test_diagram_DG5_fits_every_planned_layout(spec, layout):
    dspec = clean_diagram(spec, "")
    if dspec is not None:
        assert graphics.diagram(dspec, *body_size(graphics.LAYOUTS[layout])) is not None


@settings(max_examples=300, deadline=None)
@given(st.lists(phrase(5), min_size=2, max_size=4), st.integers(1, 1100), st.integers(1, 1100))
def test_flow_layout_FL1_to_FL3(steps, w, h):
    pad = max(24, w // 18)
    lay = graphics.flow_layout(steps, w, h, pad)
    n = len(steps)

    def whole(c):
        return all(graphics._whole(s, graphics.anton, c["tw"], c["lines"], c["th"]) for s in steps)

    if lay is None:
        assert graphics.diagram({"type": "flow", "steps": steps}, w, h) is None
        return
    assert lay["gap"] in graphics.FLOW_GAPS
    assert graphics._room(graphics.anton, lay["tw"], lay["th"])                      # FL1: readable
    across, down = (1, n) if lay["vertical"] else (n, 1)
    assert pad + across * lay["bw"] + (across - 1) * lay["gap"] + 8 <= w - 1         # FL1: inside, shadow too
    assert lay["y"] >= 0 and lay["y"] + down * lay["bh"] + (down - 1) * lay["gap"] + 8 <= h - 1
    tall = h > w * 0.9 or (w - 2 * pad - 40 * (n - 1)) / n < 190
    if lay["vertical"] != tall or lay["gap"] != 40:                                  # FL3: not the planned one
        planned = dict(lay, vertical=tall, gap=40)
        if tall:
            bh = (h - 2 * pad - 40 * (n - 1)) // n
            planned.update(bw=w - 2 * pad, bh=bh, tw=w - 2 * pad - 28, th=bh - 16, lines=2)
        else:
            bw = (w - 2 * pad - 40 * (n - 1)) // n
            planned.update(bw=bw, bh=int(h * 0.5), tw=bw - 20, th=int(h * 0.5) - 20, lines=3)
        assert not whole(planned) and whole(lay)                                     # FL2 + FL3
    assert graphics.diagram({"type": "flow", "steps": steps}, w, h) is not None


def test_flow_turns_sideways_when_stacking_cannot_fit():
    """A wide, low body: stacked boxes are too low for text at any gap, side by side they fit (FL2)."""
    steps = ["IN", "OUT"]
    w, h = 230, 110                               # planned: stacked (boxes side by side < 190 px wide)
    pad = max(24, w // 18)
    assert (w - 2 * pad - 40) / 2 < 190 and (h - 2 * pad - 16) // 2 - 12 < graphics._line_h(graphics.anton)
    lay = graphics.flow_layout(steps, w, h, pad)
    assert lay is not None and not lay["vertical"]
    assert graphics.diagram({"type": "flow", "steps": steps}, w, h).size == (w, h)


def test_tightened_layouts_never_show_cut_text():
    """The mapping of the failed run in ever smaller windows: full, then without its heading,
    then not at all - never a small diagram of 'INTER…' and 'UNTR…'."""
    mapping = {"type": "mapping", "heading": "TRUST LEVELS",
               "rows": [{"from": "INTERNET", "to": "UNTRUSTED"}, {"from": "TAILSCALE", "to": "SECURE"}]}
    assert graphics.diagram(mapping, 488, 413) is not None          # top_right as planned
    assert graphics.diagram(mapping, 258, 195) is not None
    assert graphics.diagram(mapping, 213, 153) is None              # 77 px boxes cannot hold UNTRUSTED
    assert graphics.diagram(mapping, 168, 111) is None
    items = {"type": "list", "heading": "BEFORE YOU START",
             "items": [{"text": "check vram", "ok": True}, {"text": "no swap", "ok": False}]}
    assert graphics.diagram(items, 213, 153) is not None
    assert graphics.diagram(items, 168, 111) is None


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
       st.integers(1, 5), st.integers(-10, 200), st.one_of(st.none(), st.integers(-40, 60)))
def test_fit_F4_and_text_block_total_for_tiny_boxes(text, font, max_w, max_lines, start, max_h):
    fn = graphics.anton if font == "anton" else graphics._mono
    f, lines = graphics._fit(text, fn, max_w, max_lines, start, max_h=max_h)
    assert f.size >= graphics.MIN_TEXT and len(lines) <= max_lines
    assert all(f.getlength(l) <= max(max_w, 0) for l in lines)                       # F1 holds down to nothing
    img = Image.new("RGB", (64, 48), "white")
    y = graphics._text_block(ImageDraw.Draw(img), (3, 4), text, fn, max_w, max_lines, start, (0, 0, 0),
                             center=True, max_h=max_h, vcenter=True)
    assert y >= 4 and img.size == (64, 48)


# --------------------------------------------------------------------------- DG4: overlay_check drops it

class Ctx:
    def __init__(self, root):
        self.logs, self.artifacts = [], []
        self.project = SimpleNamespace(dir=root, rel=lambda p: str(p.relative_to(root)))

    def log(self, m):
        self.logs.append(m)

    def artifact(self, path, label):
        self.artifacts.append(label)


def _slot(i, spec, rect, layout="mid_right", start=0.0):
    return {"index": i, "start": start, "end": start + 3, "layout": layout, "rect": list(rect) if rect else None,
            "face": None, "kind": "diagram", "reason": "r", "spoken": "", "title": f"TITLE {i}", "spec": spec}


def _decisions(monkeypatch):
    seen = []
    monkeypatch.setattr(oc.audit, "decision", lambda what, choice, why, rule=None, **ev: seen.append(
        {"what": what, "choice": choice, "why": why, "rule": rule, **ev}))
    return seen


def test_DG4_real_run_drops_the_flow_and_shows_the_rest(tmp_path, monkeypatch):
    """The two planned diagrams of the failed run: the mapping is shown, the flow in the 180 x 168
    window is dropped with a decision and a log line, and the step goes on."""
    seen = _decisions(monkeypatch)
    mapping = {"type": "mapping", "heading": "TRUST LEVELS",
               "rows": [{"from": "INTERNET", "to": "UNTRUSTED"}, {"from": "TAILSCALE", "to": "SECURE"}]}
    diagrams = [_slot(1, mapping, (796, 220, 250, 235), "top_right"), _slot(2, REAL_SPEC, REAL_RECT)]
    ctx, kept, dropped = Ctx(tmp_path), [], []
    oc._frame_diagrams(ctx, diagrams, tmp_path, kept, dropped)
    assert [k["index"] for k in kept] == [1]
    assert (tmp_path / "01.png").exists() and not (tmp_path / "02.png").exists()
    assert Image.open(tmp_path / kept[0]["raw"]).size == body_size((0, 0, 250, 235))
    assert dropped == [{"index": 2, "title": "TITLE 2", "spoken": "", "reason": "diagram does not fit its window"}]
    drop = [d for d in seen if d["choice"] == "dropped"]
    assert len(drop) == 1 and drop[0]["why"] == oc.NO_FIT and drop[0]["rule"] == "DG4"
    assert drop[0]["rect"] == list(REAL_RECT) and drop[0]["spec"] == REAL_SPEC
    assert not any(d["what"].startswith("#2") and str(d["choice"]).startswith("shown") for d in seen)
    assert any("#2 dropped diagram" in m and oc.NO_FIT in m for m in ctx.logs)


@settings(max_examples=60, deadline=None)
@given(st.lists(st.tuples(spec_st, st.integers(-10, 500), st.integers(-10, 500)), min_size=1, max_size=4))
def test_DG4_every_diagram_is_kept_or_dropped_never_an_error(tmp_path_factory, items):
    root = tmp_path_factory.mktemp("dg4")
    diagrams = [_slot(i, spec, (100, 200, w, h)) for i, (spec, w, h) in enumerate(items)]
    ctx, kept, dropped = Ctx(root), [], []
    oc._frame_diagrams(ctx, diagrams, root, kept, dropped)                           # never raises
    assert sorted([k["index"] for k in kept] + [d["index"] for d in dropped]) == list(range(len(items)))
    for k in kept:
        assert Image.open(root / k["layer"]).size == (graphics.W, graphics.H)
        s = diagrams[k["index"]]
        assert Image.open(root / k["raw"]).size == body_size(s["rect"])
    for d in dropped:
        assert d["reason"] in (oc.NO_FIT, "diagram had nothing of value")


def test_DG4_a_drawing_error_drops_the_diagram_too(tmp_path, monkeypatch):
    seen = _decisions(monkeypatch)
    monkeypatch.setattr(oc.graphics, "diagram", lambda *a: 1 / 0)
    ctx, kept, dropped = Ctx(tmp_path), [], []
    oc._frame_diagrams(ctx, [_slot(0, REAL_SPEC, (600, 800, 450, 420))], tmp_path, kept, dropped)
    assert kept == [] and "ZeroDivisionError" in dropped[0]["reason"]
    assert seen[-1]["choice"] == "dropped"


def test_unfit_diagram_covers_no_time_for_the_gap_rescue(monkeypatch):
    """A diagram that will be dropped must not hide a hole from _rescue_gaps."""
    _decisions(monkeypatch)
    fits, unfit = _slot(0, REAL_SPEC, (600, 800, 450, 420)), _slot(1, REAL_SPEC, REAL_RECT, start=12.0)
    full = _slot(2, REAL_SPEC, None, layout="full", start=20.0)
    oc._mark_unfit_diagrams([fits, unfit, full])
    assert fits["no_fit"] is None and unfit["no_fit"] == oc.NO_FIT
    assert full["layout"] == "top" and full["no_fit"] is None     # full-bleed diagrams move into a window
    near_miss = {"path": "a.jpg", "verdict": {"flaws": [], "title_match": 5, "speech_match": 4, "score": 20}}
    image = {"index": 5, "start": 11.0, "end": 14.0, "title": "T5", "spoken": "x", "candidates": [near_miss]}
    ctx = Ctx(None)
    oc._rescue_gaps(ctx, [image], [], [fits, unfit], 20.0, {"max_silence": 10.0})
    assert image.get("pick") is near_miss
