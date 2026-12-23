"""Property tests: every invariant written in a docstring in app/timing.py and app/graphics.py
is checked here against hundreds of random inputs (Hypothesis). No GPU, no network, ~seconds.

Run:  .venv/bin/python -m pytest -q
"""
from __future__ import annotations

from hypothesis import assume, given, settings, strategies as st

from app import graphics
from app.timing import (build_clips, caption_events, caption_pages, content_removals, keep_to_removals, normalize_ids, normalize_removals,
                        hook_first, keep_intervals, merge, out_to_src, src_to_out, subtract,
                        trim_dangling_end)

settings.register_profile("default", max_examples=300, deadline=None)
settings.load_profile("default")

EPS = 1e-9
VOCAB = ["the", "model", "gpu", "memory", "tokens", "per", "second", "is", "lying,", "so.",
         "quantization", "context", "window?", "uh", "a", "16gb", "llama.cpp", "really-long-compound-word"]

# --------------------------------------------------------------------------- strategies

floats = st.floats(min_value=0, max_value=200, allow_nan=False, allow_infinity=False)
interval = st.tuples(floats, st.floats(min_value=0.001, max_value=20)).map(lambda t: [t[0], t[0] + t[1]])


@st.composite
def word_seq(draw, max_n=40):
    """Sequential, non-overlapping words (what the cut step sees)."""
    n = draw(st.integers(0, max_n))
    t = draw(st.floats(0, 2))
    out = []
    for _ in range(n):
        t += draw(st.floats(0, 3))
        d = draw(st.floats(0.05, 1.5))
        out.append({"w": draw(st.sampled_from(VOCAB)), "s": t, "e": t + d})
        t += d
    return out


@st.composite
def messy_words(draw, max_n=40):
    """Word timings as WhisperX really produces them: overlapping, touching, sorted by start."""
    n = draw(st.integers(0, max_n))
    out = []
    t = 0.0
    for _ in range(n):
        t += draw(st.floats(-0.3, 1.0))          # may start BEFORE the previous word ended
        t = max(t, 0.0)
        d = draw(st.floats(0.0, 1.2))
        out.append({"w": draw(st.sampled_from(VOCAB)), "s": round(t, 3), "e": round(t + d, 3)})
    return sorted(out, key=lambda w: w["s"])


@st.composite
def frame_ranges(draw, max_n=12):
    """Normal (sorted, disjoint) integer frame ranges."""
    pts = sorted(set(draw(st.lists(st.integers(0, 3000), max_size=2 * max_n))))
    if len(pts) % 2:
        pts = pts[:-1]
    return [[pts[i], pts[i + 1]] for i in range(0, len(pts), 2)]


def is_normal(iv, gap=0.0):
    return all(a[1] + gap < b[0] + EPS for a, b in zip(iv, iv[1:])) and all(s < e for s, e in iv)


def frames_of(ranges):
    return {f for a, b in ranges for f in range(a, b)}


# --------------------------------------------------------------------------- intervals

@given(st.lists(interval, max_size=30), st.floats(0, 2))
def test_merge_M1_to_M4(ivs, gap):
    out = merge(ivs, gap)
    assert is_normal(out, gap)                                                       # M1
    for s, e in ivs:
        assert sum(1 for o in out if o[0] <= s and e <= o[1]) == 1                   # M2
    for o in out:                                                                    # M3: ends are real
        assert any(abs(o[0] - s) < EPS for s, _ in ivs) and any(abs(o[1] - e) < EPS for _, e in ivs)
    assert merge(out, gap) == out                                                    # M4


@given(st.integers(0, 100), st.integers(1, 50), st.integers(0, 150), st.integers(1, 50))
def test_subtract_S1_to_S3(s, la, bs, lb):
    a, b = [s, s + la], [bs, bs + lb]
    pieces = subtract(a, b)
    fa, fb = frames_of([a]), frames_of([b])
    assert frames_of(pieces) <= fa                                                   # S1
    assert not frames_of(pieces) & fb                                                # S2
    assert len(frames_of(pieces)) + len(fa & fb) == len(fa)                          # S3


@given(word_seq(), st.floats(0, 5), st.floats(0.05, 1.0), st.floats(0, 0.3), st.floats(0, 0.3))
def test_keep_intervals_K1_to_K3(words, extra, max_pause, pb, pa):
    dur = (words[-1]["e"] if words else 0) + extra
    assume(dur > 0)
    keep = keep_intervals(words, dur, max_pause, pb, pa)
    assert is_normal(keep)                                                           # K1
    assert all(0 <= s and e <= dur + EPS for s, e in keep)
    for w in words:                                                                  # K2
        s, e = max(0.0, w["s"]), min(dur, w["e"])
        if e > s:
            assert any(k[0] - EPS <= s and e <= k[1] + EPS for k in keep), (w, keep)
    for w1, w2 in zip(words, words[1:]):                                             # K3
        if w2["s"] - w1["e"] > max_pause + pa + pb + 1e-6:
            p = ((w1["e"] + pa) + (w2["s"] - pb)) / 2          # inside the long pause
            assert not any(k[0] < p < k[1] for k in keep), "a long pause was kept"


@given(word_seq(), st.data(), st.floats(0.05, 1.0), st.floats(0, 0.3), st.floats(0, 0.3))
def test_keep_intervals_K1_K2_K4_with_cut_words(words, data, max_pause, pb, pa):
    # cut some words out (content cuts / fillers): they become "blocked"
    assume(words)
    cut = data.draw(st.lists(st.booleans(), min_size=len(words), max_size=len(words)))
    kept = [w for w, c in zip(words, cut) if not c]
    blocked = [w for w, c in zip(words, cut) if c]
    dur = words[-1]["e"] + 1.0
    keep = keep_intervals(kept, dur, max_pause, pb, pa, blocked)
    assert is_normal(keep)                                                           # K1
    for w in kept:                                                                   # K2
        if w["e"] > w["s"]:
            assert any(k[0] - EPS <= w["s"] and w["e"] <= k[1] + EPS for k in keep)
    for b in blocked:                                                                # K4
        if b["e"] - b["s"] < 1e-6 or any(w["s"] < b["e"] and w["e"] > b["s"] for w in kept):
            continue                       # overlaps a kept word: that word's audio wins
        mid = (b["s"] + b["e"]) / 2
        assert not any(k[0] + EPS < mid < k[1] - EPS for k in keep), (b, keep)
        assert not any(k[0] + EPS < b["s"] + 1e-4 and b["e"] - 1e-4 < k[1] - EPS for k in keep)


def test_keep_intervals_never_clips_the_start_of_a_cut_word():
    """Regression (clip 2): pad_after reached 0.086 s into the removed "Exactly." -> "Ex-"."""
    kept = [{"s": 56.7, "e": 57.7}]
    keep = keep_intervals(kept, 60.0, 0.3, 0.05, 0.08, blocked=[{"s": 57.7, "e": 58.2}])
    assert keep[-1][1] <= 57.7 + EPS


@given(st.lists(st.fixed_dictionaries({"id": st.integers(0, 30), "reason": st.text(max_size=5)}), max_size=20),
       st.lists(st.integers(0, 30), max_size=10), st.lists(st.integers(0, 25), max_size=25))
def test_content_removals_C1_C2(llm_removed, force_keep, seg_ids):
    out = content_removals(llm_removed, force_keep, seg_ids)
    assert not set(out) & set(force_keep)                                            # C1
    assert set(out) <= set(seg_ids)                                                  # C2


removal_item = st.one_of(
    st.integers(-5, 40), st.integers(-5, 40).map(str), st.booleans(), st.none(), st.text(max_size=3),
    st.fixed_dictionaries({"id": st.one_of(st.integers(-5, 40), st.integers(0, 40).map(str), st.none()),
                           "reason": st.one_of(st.text(max_size=5), st.none())}))


@given(st.one_of(st.lists(removal_item, max_size=30), st.none(), st.integers(), st.text(max_size=5)),
       st.lists(st.integers(0, 30), max_size=30))
def test_normalize_removals_N1_N4(raw, seg_ids):
    out = normalize_removals(raw, seg_ids)
    got = [r["id"] for r in out]
    assert set(got) <= set(seg_ids)                                                  # N1
    assert len(got) == len(set(got))                                                 # N2
    if isinstance(raw, list):                                                        # N3
        for r in raw:
            if isinstance(r, int) and not isinstance(r, bool) and r in seg_ids:
                assert r in got
    assert normalize_removals(out, seg_ids) == out                                   # N4
    assert all(isinstance(r["reason"], str) and r["reason"] for r in out)
    # the normalized list is always safe for content_removals (C1-C2 still hold)
    content_removals(out, [], seg_ids)


def test_normalize_removals_bare_ints_gemma_reply():
    """Regression: gemma-4 replied "remove": [0, 1, 2, ...] and cut.py crashed."""
    out = normalize_removals([0, 1, 2, 29, 99], range(55))
    assert [r["id"] for r in out] == [0, 1, 2, 29]
    assert normalize_removals([{"id": 3, "reason": "retake"}], range(5)) == [{"id": 3, "reason": "retake"}]


id_item = st.one_of(
    st.integers(-5, 40), st.integers(-5, 40).map(str), st.booleans(), st.none(), st.text(max_size=3),
    st.floats(-5, 40), st.fixed_dictionaries({"id": st.one_of(st.integers(-5, 40), st.none())}),
    st.tuples(st.integers(-5, 40), st.integers(-5, 40)).map(list))


@given(st.one_of(st.lists(id_item, max_size=30), st.none(), st.integers(), st.text(max_size=5)),
       st.lists(st.integers(0, 30), max_size=30))
def test_normalize_ids_I1_to_I4(raw, seg_ids):
    out = normalize_ids(raw, seg_ids)
    assert set(out) <= set(seg_ids)                                                  # I1
    assert len(out) == len(set(out))                                                 # I2 unique
    order = {}
    for n, i in enumerate(seg_ids):
        order.setdefault(i, n)
    assert [order[i] for i in out] == sorted(order[i] for i in out)                  # I2 transcript order
    if isinstance(raw, list):                                                        # I3
        for r in raw:
            if isinstance(r, int) and not isinstance(r, bool) and r in seg_ids:
                assert r in out
    assert normalize_ids(out, seg_ids) == out                                        # I4


def test_normalize_ids_ranges_and_mixed():
    assert normalize_ids([[2, 4], 7, "9", {"id": 1}, 99], range(12)) == [1, 2, 3, 4, 7, 9]
    assert normalize_ids([9, 3, 5], range(12)) == [3, 5, 9]                           # transcript order


@given(st.lists(st.integers(0, 30), max_size=30), st.lists(st.integers(0, 30), max_size=30))
def test_keep_to_removals_KR1_to_KR3(kept, seg_ids):
    out = keep_to_removals(kept, seg_ids)
    removed = [r["id"] for r in out]
    assert not set(removed) & set(kept)                                              # KR1
    assert len(removed) == len(set(removed))                                         # KR2 exactly once
    assert set(removed) | (set(kept) & set(seg_ids)) == set(seg_ids)                 # KR2 covers all
    first = {}
    for n, i in enumerate(seg_ids):
        first.setdefault(i, n)
    assert [first[i] for i in removed] == sorted(first[i] for i in removed)          # KR3
    # the cut step's next stage agrees: nothing kept is cut, everything else is
    assert set(content_removals(out, [], seg_ids)) == set(seg_ids) - set(kept)


# --------------------------------------------------------------------------- timeline

@given(frame_ranges(), st.one_of(st.none(), st.tuples(st.integers(0, 3000), st.integers(1, 400))))
def test_hook_first_H1_to_H3(keep, hook):
    hr = None if hook is None else [hook[0], hook[0] + hook[1]]
    order = hook_first(keep, hr, min_len=1)
    seen = set()
    for a, b in order:                                                               # H1
        fr = frames_of([[a, b]])
        assert not fr & seen
        seen |= fr
        assert any(k[0] <= a and b <= k[1] for k in keep)
    assert seen == frames_of(keep)                                                   # H2 (min_len=1)
    if hr:                                                                           # H3
        expect = [[max(a, hr[0]), min(b, hr[1])] for a, b in keep if min(b, hr[1]) - max(a, hr[0]) >= 1]
        assert order[:len(expect)] == expect


@given(frame_ranges(), st.one_of(st.none(), st.tuples(st.integers(0, 3000), st.integers(1, 400))))
def test_build_clips_T1_to_T3_and_time_map_TM1(keep, hook):
    order = hook_first(keep, None if hook is None else [hook[0], hook[0] + hook[1]])
    clips = build_clips(order)
    pos = 0
    for c in clips:
        assert c["out_in"] == pos                                                    # T1
        assert c["out_out"] - c["out_in"] == c["src_out"] - c["src_in"] > 0          # T2
        pos = c["out_out"]
    assert pos == sum(b - a for a, b in order if b > a)                              # T3
    for f in range(0, pos, max(1, pos // 200)):                                      # TM1
        src = out_to_src(clips, f)
        assert src is not None and src_to_out(clips, src) == f
    assert out_to_src(clips, pos) is None


# --------------------------------------------------------------------------- captions

def _clean(w):
    return w.upper().strip(".,!?;:\"'")


@given(messy_words(), st.integers(1, 4), st.integers(4, 20), st.floats(0.1, 1.0))
def test_caption_pages_P1_to_P4(words, max_words, max_chars, gap):
    pages = caption_pages(words, _clean, max_words, max_chars, gap)
    assert [w for p in pages for w in p] == list(words)                              # P1
    for p in pages:
        assert 1 <= len(p) <= max_words                                              # P2
        text = " ".join(_clean(w["w"]) for w in p)
        assert len(text) <= max_chars or len(p) == 1                                 # P3
        for a, b in zip(p, p[1:]):                                                   # P4
            assert b["s"] - a["e"] <= gap
            assert a["w"][-1:] not in ".?!,:;"


@given(messy_words(), st.integers(1, 4))
def test_caption_events_E1_to_E3(words, max_words):
    pages = caption_pages(words, _clean, max_words, 16, 0.35)
    ev = caption_events(pages)
    for (s1, e1, *_), (s2, *_rest) in zip(ev, ev[1:]):
        assert s1 <= s2 and e1 <= s2 + EPS                                           # E1: one caption at a time
    for s, e, pi, wi in ev:
        assert e - s >= 0.04 - EPS                                                   # E2
        assert s == pages[pi][wi]["s"]                                               # E3



def test_caption_regression_overlapping_whisper_words():
    """The real bug (2026-12-13): two words with overlapping timings stacked two captions."""
    words = [{"w": "AI", "s": 1.00, "e": 1.40}, {"w": "getting", "s": 1.30, "e": 1.70},
             {"w": "it.", "s": 1.69, "e": 2.00}, {"w": "Actually", "s": 2.05, "e": 2.50},
             {"w": "two", "s": 2.10, "e": 2.40}]
    ev = caption_events(caption_pages(words, _clean, 3, 16, 0.35))
    assert all(e1 <= s2 for (_, e1, *_), (s2, *_x) in zip(ev, ev[1:]))


# --------------------------------------------------------------------------- window placement
# Rewritten 2026-12-22 (docs/overlay-readability-plan.md). The old rules kept a window off the
# WHOLE face by shrinking it to as little as 40 % (G2, G3, G5): on a close-up that gave windows of
# 200 x 188 px nobody could read. Now a window keeps a readable size (RD1, RD2) and only the core
# zone - eyes to mouth - is off limits (RD4); when no such window exists place() says so (None)
# and app/layout_rules.py splits the screen instead.

LAYOUTS = [k for k in graphics.LAYOUTS if k != "full"]
face_st = st.tuples(st.integers(0, 1000), st.integers(0, 1800), st.integers(40, 600), st.integers(40, 800))


def _inside_safe(r):
    x, y, w, h = r
    return 20 <= x and x + w <= graphics.W - graphics.SHADOW and graphics.SAFE_TOP <= y and y + h <= graphics.SAFE_BOTTOM


def _readable(r):
    return 594 <= r[2] <= 918 and 360 <= r[3] <= 640


@given(st.sampled_from(LAYOUTS), st.one_of(st.none(), face_st), st.lists(face_st, max_size=2))
def test_place_G1_to_G3(layout, face, avoid):
    r = graphics.place(layout, face, avoid)
    opts = graphics.place_options(layout, face)
    assert all(_readable(o) and _inside_safe(o) for o in opts)                       # RD1-RD3: no option is smaller
    if face is None:
        assert r in opts                                                             # G1
        return
    core = graphics.core_zone(face)
    clear = [o for o in opts if graphics._overlap(o, core) == 0]
    assert (r is None) == (not clear)                                                # G2: None only when nothing clears it
    if r is not None:
        assert r in opts and _readable(r) and _inside_safe(r)                        # G1
        assert graphics._overlap(r, core) == 0                                       # G2 / RD4: never eyes or mouth
        free = [o for o in clear if not any(graphics._overlap(o, a) for a in avoid)] or clear
        assert r in free                                                             # G3: off the other window first
        assert graphics.cover_class(r, face) == min(graphics.cover_class(o, face) for o in free)    # G3
        if any(graphics._overlap(o, face) == 0 for o in free):
            assert graphics._overlap(r, face) == 0                                   # G3: off the whole face when it can be


@given(st.sampled_from(LAYOUTS), face_st, st.tuples(st.integers(0, 1000), st.integers(0, 1800), st.integers(1, 900),
                                                    st.integers(1, 1200)))
def test_place_G2_with_a_core_zone_from_landmarks(layout, face, core):
    """The core zone may come from YuNet's landmarks instead of the box: the same promise."""
    r = graphics.place(layout, face, (), core)
    clear = [o for o in graphics.place_options(layout, face, core) if graphics._overlap(o, core) == 0]
    assert (r is None) == (not clear)
    assert r is None or (graphics._overlap(r, core) == 0 and _readable(r) and _inside_safe(r))


@given(st.one_of(st.none(), face_st))
def test_place_G4_full_unchanged(face):
    assert graphics.place("full", face) == graphics.LAYOUTS["full"]


realistic_face = st.tuples(st.integers(300, 800), st.integers(400, 1000), st.integers(180, 420)).map(
    lambda t: (t[0] - t[2] // 2, t[1] - int(t[2] * 1.25) // 2, t[2], int(t[2] * 1.25)))


@given(realistic_face, st.sampled_from(LAYOUTS))
def test_place_G5_a_reframed_face_always_leaves_room_for_a_readable_window(face, layout):
    """A reframed talking head (face centre x 300-800, y 400-1000, width 180-420 px): there is
    always a window of a readable size that keeps clear of the eyes and mouth - never a smaller one."""
    r = graphics.place(layout, face)
    assert r is not None and _readable(r) and _inside_safe(r)
    assert graphics._overlap(r, graphics.core_zone(face)) == 0


@given(st.sampled_from(LAYOUTS))
def test_place_G6_no_face_keeps_the_planned_spot(layout):
    assert graphics.place(layout) == graphics.LAYOUTS[layout]
    assert graphics.place("nonsense") == graphics.LAYOUTS["top"]


def test_place_on_the_real_close_up_never_goes_small():
    """2026-12-22 intro reel: the old placement gave 250x235, 225x210, 200x188 and 202x189 px for
    these four face boxes. Now: a readable window clear of the core zone, or None (then a split)."""
    for layout, face in (("top_left", (142, 432, 820, 880)), ("mid_left", (102, 400, 783, 916)),
                         ("top_left", (235, 281, 706, 964)), ("mid_right", (268, 350, 709, 912))):
        r = graphics.place(layout, face)
        assert r is None or (_readable(r) and graphics._overlap(r, graphics.core_zone(face)) == 0)
        assert r is None or r[2] * r[3] >= 594 * 360 > 4 * 250 * 235 * 0.9


# --------------------------------------------------------------------------- diagram text

text_st = st.lists(st.sampled_from(VOCAB + ["SUPERCALIFRAGILISTICEXPIALIDOCIOUS-TOKENIZER"]),
                   min_size=1, max_size=14).map(" ".join)


@settings(max_examples=120)
@given(text_st, st.sampled_from(["anton", "mono"]), st.integers(60, 900), st.integers(1, 5),
       st.integers(16, 200), st.integers(30, 600))
def test_fit_F1_to_F3_text_never_overflows(text, font, max_w, max_lines, start, max_h):
    fn = graphics.anton if font == "anton" else (lambda s: graphics.mono(s))
    f, lines = graphics._fit(text, fn, max_w, max_lines, start, max_h=max_h)
    asc, desc = f.getmetrics()
    lh = int((asc + desc) * 0.95)
    assert all(f.getlength(l) <= max_w for l in lines)                               # F1 width
    assert len(lines) <= max_lines                                                   # F3 lines
    if max_h >= lh:
        assert len(lines) * lh <= max_h                                              # F2 height


# --------------------------------------------------------------------------- reel endings

def _segs_from(spec):
    t, out = 0.0, []
    for i, (text, d) in enumerate(spec):
        out.append({"id": i, "start": t, "end": t + d, "text": text})
        t += d + 0.2
    return out


seg_text = st.sampled_from(["So models differ in size.", "Or even crash, right?", "Exactly.", "Yeah.",
                            "Mm-hmm.", "You need enough VRAM first.", "Right?", "It runs fast", "ok"])


@given(st.lists(st.tuples(seg_text, st.floats(0.2, 12)), min_size=1, max_size=12), st.data(), st.floats(0, 60))
def test_trim_dangling_end_TE1_to_TE4(spec, data, min_keep):
    segs = _segs_from(spec)
    kept = sorted(data.draw(st.sets(st.sampled_from([g["id"] for g in segs]), min_size=1)))
    out = trim_dangling_end(kept, segs, min_keep)
    assert out == kept[:len(out)] and out                                            # TE1
    dur = {g["id"]: g["end"] - g["start"] for g in segs}
    if len(out) < len(kept):
        assert sum(dur[i] for i in out) >= min_keep - 1e-9                           # TE2
    last = next(g for g in segs if g["id"] == out[-1])
    if len(out) > 1 and (last["text"].endswith("?") or dur[out[-1]] < 1.0 or last["text"] in ("Exactly.", "Yeah.", "Mm-hmm.", "ok")):
        assert sum(dur[i] for i in out[:-1]) < min_keep                  # TE3
    assert trim_dangling_end(out, segs, min_keep) == out                             # TE4


def test_trim_dangling_end_clip2_regression():
    """Clip 2 ended on Mike's "Or even crash, right?" with the answer cut."""
    segs = _segs_from([("So different models actually have different strengths.", 2.4),
                       ("But before you pick your model, you need to know what hardware you have.", 10.8),
                       ("Or even crash, right?", 1.0)])
    assert trim_dangling_end([0, 1, 2], segs, min_keep=10) == [0, 1]
    assert trim_dangling_end([0, 1, 2], segs, min_keep=14) == [0, 1, 2]       # never too short


# --------------------------------------------------------------------------- reel openings
from app.timing import is_good_opener, trim_fragment_start

open_text = st.sampled_from(["Or, or what class you want to play in the game.", "really what you're looking for is your GPU.",
                             "but the harness I recommend is LM Studio.", "Every AI model has a weakness.",
                             "Your GPU decides which model you can run.", "So that's it.", "Yeah."])


@given(st.lists(st.tuples(open_text, st.floats(0.3, 12)), min_size=1, max_size=12), st.data(), st.floats(0, 60))
def test_trim_fragment_start_TS1_to_TS4(spec, data, min_keep):
    segs = _segs_from(spec)
    kept = sorted(data.draw(st.sets(st.sampled_from([g["id"] for g in segs]), min_size=1)))
    out = trim_fragment_start(kept, segs, min_keep)
    assert out and out == kept[len(kept) - len(out):]                                # TS1
    dur = {g["id"]: g["end"] - g["start"] for g in segs}
    if len(out) < len(kept):
        assert sum(dur[i] for i in out) >= min_keep - 1e-9                           # TS2
    first = next(g for g in segs if g["id"] == out[0])
    if len(out) > 1 and not is_good_opener(first["text"]):
        assert sum(dur[i] for i in out[1:]) < min_keep              # TS3
    assert trim_fragment_start(out, segs, min_keep) == out                           # TS4


def test_openers_from_real_reels():
    """Clip 2, 5 and 6 opened mid-sentence."""
    for bad in ["Or, or what class you want to play in the game.",
                "really what you're looking for is you're looking for your GPU, which is your graphics processing unit.",
                "but the harness that I would recommend for a beginner is LM Studio Bionic."]:
        assert not is_good_opener(bad), bad
    for good in ["Every AI model has a weakness.", "Before you pick a model, check your hardware.",
                 "LM Studio Bionic is the easiest way to start local AI!"]:
        assert is_good_opener(good), good
