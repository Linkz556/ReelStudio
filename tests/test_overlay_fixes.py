"""Property tests for the 2026-12-17 overlay fixes: window titles are never cut off (FT, ST),
a window is never animated empty (BB, LB, window_picture). No browser, no GPU.
2026-12-22 (docs/overlay-readability-plan.md): titles are also READABLE - at least 28 px, on two
lines in a taller bar when need be (FT6, TX1); FT3 and FT4 were rewritten for the 72 px bar.

Run:  .venv/bin/python -m pytest -q tests/test_overlay_fixes.py
"""
from __future__ import annotations

from hypothesis import given, settings, strategies as st
from PIL import Image

from app.graphics import TITLE_H, mono, overlay_canvas
from app.graphics import window as graphics_window
from app.motion import body_box, looks_blank, window_picture
from app.motion_math import (TITLE_CHAR_W, TITLE_INNER_H, TITLE_LINE_H, TITLE_MIN, TITLE_MIN_WIN, TITLE_WORD,
                             fit_title, title_space)
from app.overlay_rules import short_title

word_s = st.text(st.sampled_from("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-=:'"), min_size=1, max_size=40)
raw_title_s = st.lists(word_s, min_size=0, max_size=12).map(" ".join)
# what reaches fit_title in the pipeline: short_title() output, in windows >= 594 px (graphics.RD_W)
title_s = raw_title_s.map(short_title)
width_s = st.integers(TITLE_MIN_WIN, 1080)


# --------------------------------------------------------------------------- fit_title (FT1-FT5)

@settings(max_examples=400)
@given(title_s, width_s)
def test_fit_title_never_cut(text, w):
    size, lines = fit_title(text, w)
    norm = " ".join(text.upper().split())
    assert " ".join(lines) == norm                                              # FT2
    assert 1 <= len(lines) <= 2                                                 # FT3
    assert 1 <= size <= 38                                                      # FT4
    assert len(lines) * size * TITLE_LINE_H <= TITLE_INNER_H + 1e-9             # FT3
    for line in lines:
        assert len(line) * TITLE_CHAR_W * size <= title_space(w) + 1e-9        # FT1


@settings(max_examples=400)
@given(title_s.filter(lambda t: len(t) <= 28 and all(len(x) <= TITLE_WORD for x in t.split())), width_s)
def test_fit_title_readable_FT6(text, w):
    """TX1: any real title (<= 28 chars, words of at most 26 letters) is drawn at >= 28 px in every
    window the layout rules allow - on two lines when one would be smaller."""
    size, lines = fit_title(text, w)
    assert size >= TITLE_MIN == 28


def test_title_bar_is_one_height_everywhere():
    """The bar's height has ONE definition (motion_math.TITLE_H); graphics, motion and the
    stylesheet of the animated windows all use it, and two lines of the smallest title fit."""
    import re
    from app import graphics, motion, motion_math
    from app.core import ASSETS
    assert graphics.TITLE_H == motion.TITLE_H == motion_math.TITLE_H == 72
    css = (ASSETS / "motion" / "motion.css").read_text(encoding="utf-8")
    assert re.search(r"--title-h:\s*(\d+)px", css).group(1) == str(motion_math.TITLE_H)
    assert 2 * TITLE_MIN * TITLE_LINE_H <= TITLE_INNER_H == motion_math.TITLE_H - graphics.BORDER
    assert 2 * motion_math.TITLE_TWO_LINE * TITLE_LINE_H <= TITLE_INNER_H
    assert int(title_space(TITLE_MIN_WIN) / (TITLE_CHAR_W * TITLE_WORD)) >= TITLE_MIN


def test_still_window_draws_its_title_inside_the_bar():
    """The PNG window: every title pixel lies inside the bar, above the body, whatever the title."""
    for label in ("A", "CONTEXT ENGINE", "AUTOMATION POTENTIAL", "PRE-MODEL SANITIZATION STEP"):
        body = Image.new("RGB", (10, 10), (229, 57, 53))
        win = graphics_window(body, 594, 360, label).convert("RGB")
        bar = win.crop((6, 6, 588, TITLE_H - 3))
        assert bar.getextrema() != ((255, 255), (255, 255), (255, 255))          # something is written in it
        size, lines = fit_title(label, 594)
        assert size >= TITLE_MIN
        # the body starts right under the bar: its first row is the picture, not the title
        assert win.getpixel((297, TITLE_H + 4)) == (229, 57, 53)


@settings(max_examples=300)
@given(title_s, width_s, st.integers(0, 400))
def test_fit_title_monotone(text, w, extra):
    assert fit_title(text, w + extra)[0] >= fit_title(text, w)[0]               # FT5


@settings(max_examples=60, deadline=None)
@given(title_s.filter(lambda t: t.strip()), width_s)
def test_fit_title_real_font_fits(text, w):
    """FT1 against the actual font file, not just the 0.6 em model."""
    size, lines = fit_title(text, w)
    f = mono(size)
    assert all(f.getlength(l) <= title_space(w) + 0.5 for l in lines)


# --------------------------------------------------------------------------- short_title (ST1-ST4)

@settings(max_examples=400)
@given(raw_title_s, st.integers(4, 40))
def test_short_title(text, n):
    out = short_title(text, n)
    words = text.upper().split()
    got = out.split()
    assert got == words[:len(got)]                                              # ST1 whole words
    assert len(out) <= n or len(got) == 1                                       # ST2
    assert short_title(out, n) == out                                           # ST3
    if len(" ".join(words)) <= n:
        assert out == " ".join(words)                                           # ST4


# --------------------------------------------------------------------------- never an empty window

@given(st.tuples(st.integers(0, 255), st.integers(0, 255), st.integers(0, 255)),
       st.integers(8, 300), st.integers(8, 300))
def test_flat_is_blank(rgb, w, h):
    assert looks_blank(Image.new("RGB", (w, h), rgb))                           # LB1


@given(st.integers(0, 100), st.integers(155, 255), st.floats(0.05, 0.95))
def test_two_colours_not_blank(a, b, frac):
    img = Image.new("L", (200, 200), a)
    img.paste(b, (0, 0, 200, max(10, int(200 * frac))))
    assert not looks_blank(img)                                                 # LB2


@given(st.integers(0, 600), st.integers(0, 1400), st.integers(150, 1000), st.integers(120, 700))
def test_body_box_inside(x, y, w, h):
    bx, by, bw, bh = body_box((x, y, w, h))                                     # BB1
    assert bx >= x and by >= y + TITLE_H and bx + bw <= x + w and by + bh <= y + h


def test_window_picture_falls_back_to_layer(tmp_path):
    """raw missing (a planned diagram) -> the body is cut from the still layer, never empty."""
    body = Image.new("RGB", (300, 200), "white")
    body.paste((229, 57, 53), (40, 40, 200, 120))
    rect = (40, 160, 500, 470)
    overlay_canvas(body, "top_left", "A DIAGRAM", rect).save(tmp_path / "l.png")
    o = {"index": 4, "layout": "top_left", "rect": list(rect), "raw": None, "layer": "l.png"}
    pic = window_picture(tmp_path, o, tmp_path / "bodies")
    assert pic is not None and not looks_blank(Image.open(pic))
    # a raw that exists but is flat white is not trusted either
    Image.new("RGB", (64, 64), "white").save(tmp_path / "flat.png")
    pic2 = window_picture(tmp_path, {**o, "raw": "flat.png"}, tmp_path / "bodies")
    assert pic2 is not None and pic2.name == "04.png"


def test_window_picture_none_when_nothing_usable(tmp_path):
    o = {"index": 1, "layout": "top", "rect": [80, 150, 920, 620], "raw": "missing.jpg", "layer": "nope.png"}
    assert window_picture(tmp_path, o, tmp_path / "bodies") is None


# --------------------------------------------------------------------------- checklist template

from app.graphics import anton, checklist_layout, diagram  # noqa: E402
from app.motion import body_box as _bb, overlay_item  # noqa: E402
from app.motion_math import check_times  # noqa: E402
from app.overlay_rules import clean_diagram  # noqa: E402


@settings(max_examples=400)
@given(st.integers(0, 8), st.floats(0, 5), st.floats(-1, 10))
def test_check_times(n, start, end):
    ts = check_times(n, start, end)
    assert len(ts) == n                                                         # CT1
    hi = max(start, end)
    for t0, t1 in ts:
        assert start - 1e-9 <= t0 <= t1 <= hi + 1e-9                            # CT1
        if end > start:
            assert t1 > t0                                                      # CT3
    for (a0, a1), (b0, b1) in zip(ts, ts[1:]):
        assert a1 <= b0 + 1e-9                                                  # CT2
    gaps = [b[0] - a[0] for a, b in zip(ts, ts[1:])]
    assert all(abs(g - gaps[0]) < 1e-9 for g in gaps)                           # CT4


item_s = st.text(st.sampled_from("abcdefghij 0123456789-"), min_size=0, max_size=40)


@settings(max_examples=300)
@given(st.lists(st.one_of(item_s, st.fixed_dictionaries({"text": item_s})), max_size=8))
def test_clean_checklist(items):
    out = clean_diagram({"type": "checklist", "heading": "steps", "items": items})
    if out is not None:
        assert 2 <= len(out["items"]) <= 5                                       # CD4
        assert all(1 <= len(i["text"].split()) <= 5 for i in out["items"])      # CD2
        assert clean_diagram(out) == out                                        # CD6


@settings(max_examples=40, deadline=None)
@given(st.lists(st.lists(st.sampled_from(["CHECK", "YOUR", "VRAM", "QUANTIZATION", "4-BIT", "TOKENS",
                                          "PER", "SECOND", "CONTEXT", "WINDOW"]), min_size=1, max_size=5)
                .map(" ".join), min_size=2, max_size=5),
       st.sampled_from([(40, 160, 640, 480), (30, 800, 640, 440), (81, 150, 918, 560), (0, 120, 1080, 580),
                        (243, 120, 594, 360), (20, 120, 1040, 1120)]))
def test_checklist_text_fits(texts, rect):
    """Every line of a checklist stays inside the window body and never runs into the next row -
    and when the layout says it shows everything (TX1), every line is at least 36 px."""
    _, _, w, h = _bb(rect)
    lay = checklist_layout({"heading": "BEFORE YOU START", "items": [{"text": t} for t in texts]}, w, h)
    if not lay["whole"]:                 # does not fit this body: not drawn (the caller goes larger)
        assert diagram({"type": "checklist", "heading": "BEFORE YOU START",
                        "items": [{"text": t} for t in texts]}, w, h) is None
        return
    assert lay["heading"]["px"] >= 36 and all(r["px"] >= 36 for r in lay["rows"])
    assert " ".join(l for r in lay["rows"] for l in r["lines"]) == " ".join(texts)     # nothing cut
    for r in lay["rows"]:
        f = anton(r["px"])
        assert all(r["tx"] + f.getlength(l) <= w for l in r["lines"])
        assert r["y"] <= r["ty"] and r["ty"] + r["lh"] * len(r["lines"]) <= r["y"] + r["h"] + 1
        assert r["by"] + r["box"] <= r["y"] + r["h"] and r["y"] + r["h"] <= h
    diagram({"type": "checklist", "items": [{"text": t} for t in texts]}, w, h)   # draws without error


def test_checklist_motion_item():
    spec = {"type": "checklist", "items": [{"text": "A"}, {"text": "B"}, {"text": "C"}]}
    o = {"index": 0, "start": 1, "end": 4, "layout": "top_left", "rect": [40, 160, 640, 480],
         "kind": "diagram", "spec": spec, "label": "STEPS"}
    it = overlay_item(o, "pop", None, 30, frames=90)
    assert it["type"] == "checklist" and len(it["checks"]) == 3
    assert it["checks"][-1][1] <= it["duration"] - it["exit_d"]                 # done before the exit


# --------------------------------------------------------------------------- named things (NT1-NT4)

from app.overlay_rules import GENERIC, _STOP, named_things  # noqa: E402

tok_s = st.sampled_from(["Sam", "Altman", "said", "the", "The", "LM", "Studio", "runs", "on", "RTX", "5080",
                         "and", "Gemma", "4", "AI", "GPU", "So", "I", "OpenAI", "is", "great", "models",
                         "Everything", "you", "do", "NVIDIA", "llama.cpp"])
punct_s = st.sampled_from(["", "", "", ".", ",", "?"])
speech_s = st.lists(st.tuples(tok_s, punct_s), max_size=30).map(lambda ts: " ".join(t + p for t, p in ts))


@settings(max_examples=500)
@given(speech_s)
def test_named_things_invariants(text):
    out = named_things(text)
    toks = [w.strip(".,?!;:") for w in text.split()]
    for name in out:
        parts = name.split()
        assert any(toks[i:i + len(parts)] == parts for i in range(len(toks)))     # NT1
        assert any(p.lower() not in _STOP and p.lower() not in GENERIC and not p.isdigit()
                   for p in parts)                                                  # NT2
    assert len({n.lower() for n in out}) == len(out)                                # NT4
    assert named_things(text.lower()) == [] or all(any(c.isdigit() for c in n) for n in named_things(text.lower()))


def test_named_things_examples():
    assert named_things("going back to what Sam Altman said, the metered quotation.") == ["Sam Altman"]
    assert named_things("Everything that you do can be broken down into processes and systems.") == []
    assert named_things("I run LM Studio on an RTX 5080. NVIDIA wins.") == ["LM Studio", "RTX 5080", "NVIDIA"]
    assert named_things("The GPU and the AI matter.") == []
    assert named_things("models are like choosing your class in a game") == []              # NT3


# ---------------------------------------------------------------- full-screen gate FW1-FW5
from app.overlay_rules import FULL_MIN_KEEP, FULL_MIN_W, full_crop_width, full_worthy

GOOD = {"title_match": 9, "speech_match": 8, "quality": 8, "flaws": []}
verdicts = st.fixed_dictionaries({"title_match": st.integers(0, 10), "speech_match": st.integers(0, 10),
                                  "quality": st.integers(0, 10), "text_heavy": st.booleans(),
                                  "flaws": st.lists(st.just("deformed"), max_size=1)})
sizes = st.integers(100, 6000)
kinds = st.sampled_from(["ai", "web", "screenshot", "diagram", "terminal", ""])


@given(sizes, sizes, verdicts, kinds)
def test_FW1_to_FW4(w, h, v, kind):
    ok, why = full_worthy(w, h, v, kind)
    if ok:
        assert kind not in ("screenshot", "diagram", "terminal") and not v["text_heavy"]       # FW1
        cw = full_crop_width(w, h)
        assert cw >= FULL_MIN_W and 1080 / cw <= 1.5 + 1e-9                                       # FW2
        assert cw / w >= FULL_MIN_KEEP                                                            # FW3
        assert v["title_match"] >= 8 and v["speech_match"] >= 6 and v["quality"] >= 7 and not v["flaws"]  # FW4
    assert isinstance(why, str) and why


@given(sizes, sizes, verdicts, kinds, st.floats(1.0, 4.0))
def test_FW5_bigger_never_worse(w, h, v, kind, k):
    if full_worthy(w, h, v, kind)[0]:
        assert full_worthy(int(w * k), int(h * k), v, kind)[0]


def test_FW_examples():
    assert full_worthy(768, 1344, GOOD, "ai")[0]                 # FLUX portrait: sharp, fits
    assert full_worthy(1920, 1914, GOOD, "web")[0]               # square photo keeps 56%
    assert not full_worthy(640, 480, GOOD, "web")[0]             # the 640x480 photo stretched 4x
    assert not full_worthy(1920, 1440, GOOD, "web")[0]           # landscape: crop keeps 42%
    assert not full_worthy(1650, 1950, GOOD, "screenshot")[0]    # a web page
    assert not full_worthy(1200, 1800, {**GOOD, "title_match": 6}, "web")[0]   # only loosely on topic
