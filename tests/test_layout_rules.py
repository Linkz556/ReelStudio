"""Property tests for app/layout_rules.py and the sizes in app/graphics.py: how an overlay is
shown - a readable window, a split, the full screen - and the pace of a reel.

Every invariant named in a docstring there is checked here against random input (Hypothesis):
RD1-RD4 (sizes), CZ (core zone), ZA (face over time), SPL1-SPL8 (window or split, the split's
geometry, the captions, the talking-head track), SN, CU, VE, PC0-PC3 (pace), AR1-AR6 and the FS
order (arrange), SP1 / FD1 (the split panel and the full-screen diagram are opaque where they must
be). No model, no GPU, no browser.

Run:  .venv/bin/python -m pytest -q tests/test_layout_rules.py
"""
from __future__ import annotations

import math

from hypothesis import assume, given, settings, strategies as st

from app import graphics
from app.layout_rules import (FACE_REL, MAX_DELAY, PACES, SCORE_NEAR, SEAM_BAND, TEXT_FULL_MIN, arrange,
                              caption_runs, choose_mode, cut_at, is_border, pace_of, seam_pages, seam_shift,
                              snap_split, split_dy, trusted_faces, v1_entries, zone_at)
from app.timing import build_clips

WINDOWS = [k for k in graphics.LAYOUTS if k != "full"]
FPS = 30
EPS = 1e-6

face_st = st.tuples(st.integers(0, 900), st.integers(0, 1500), st.integers(60, 900), st.integers(80, 1000))


@st.composite
def marks_in(draw, face):
    """Five plausible landmarks inside a face box: two eyes, nose, two mouth corners."""
    x, y, w, h = face
    ey = y + draw(st.floats(0.25, 0.45)) * h
    my = y + draw(st.floats(0.65, 0.85)) * h
    xs = sorted(draw(st.lists(st.floats(0.15, 0.85), min_size=2, max_size=2, unique=True)))
    ex0, ex1 = x + xs[0] * w, x + xs[1] * w
    tilt = draw(st.floats(-0.05, 0.05)) * h
    return [ex0, ey, ex1, ey + tilt, (ex0 + ex1) / 2, (ey + my) / 2, ex0 + 0.1 * w * 0.5, my, ex1 - 0.1 * w * 0.5, my + tilt]


def inside_safe(r) -> bool:
    x, y, w, h = r
    return (graphics.SAFE_LEFT <= x and x + w <= graphics.SAFE_RIGHT
            and graphics.SAFE_TOP <= y and y + h <= graphics.SAFE_BOTTOM)


def readable(r) -> bool:
    return graphics.RD_W[0] <= r[2] <= graphics.RD_W[1] and graphics.RD_H[0] <= r[3] <= graphics.RD_H[1]


# --------------------------------------------------------------------------- RD1-RD3: sizes

def test_RD_every_planned_layout_is_readable_and_safe():
    for name in WINDOWS:
        r = graphics.LAYOUTS[name]
        assert readable(r) and inside_safe(r), name                                  # RD1, RD2, RD3
    assert graphics.RD_W == (594, 918) and graphics.RD_H == (360, 640)               # 55-85 % wide, <= a third high
    assert graphics.RD_W[0] >= 0.55 * graphics.W and graphics.RD_W[1] <= 0.85 * graphics.W
    assert graphics.RD_H[1] <= graphics.H / 3


@given(st.sampled_from(WINDOWS), st.one_of(st.none(), face_st))
def test_RD_no_option_is_ever_smaller(layout, face):
    """There is no shrink ladder: every candidate rect is a readable size inside the safe area."""
    for r in graphics.place_options(layout, face):
        assert readable(r) and inside_safe(r)


# --------------------------------------------------------------------------- CZ1-CZ3: the core zone

@given(st.data())
def test_core_zone_CZ1_to_CZ3(data):
    face = data.draw(face_st)
    x, y, w, h = graphics.core_zone(face)
    assert w >= 1 and h >= 1                                                         # CZ1
    assert face[0] <= x and x + w <= face[0] + face[2] + 1                           # CZ2
    assert face[1] <= y and y + h <= face[1] + face[3] + 1
    marks = data.draw(marks_in(face))
    x, y, w, h = graphics.core_zone(face, marks)
    assert w >= 1 and h >= 1
    for i in range(0, 10, 2):                                                        # CZ3
        assert x <= marks[i] <= x + w and y <= marks[i + 1] <= y + h
    # eyes to mouth, with the brows above and the lower lip below
    assert y < min(marks[1], marks[3]) and y + h > max(marks[7], marks[9])


@given(face_st, st.one_of(st.none(), st.text(max_size=4), st.lists(st.floats(allow_nan=True), max_size=12)))
def test_core_zone_total_for_junk_landmarks(face, junk):
    x, y, w, h = graphics.core_zone(face, junk)
    assert w >= 1 and h >= 1


def test_core_zone_on_the_real_close_up():
    """2026-12-22 intro reel, t = 3 s of the reframed video: YuNet's box and landmarks (glasses,
    head tilted). The zone holds the glasses and the mouth, not the forehead or the chin."""
    face = (306, 640, 652, 868)
    marks = [566, 978, 844, 1030, 706, 1190, 512, 1262, 760, 1310]
    x, y, w, h = graphics.core_zone(face, marks)
    assert y <= 978 - 100 and y > face[1] + 100            # above the glasses, below the hairline
    assert y + h >= 1310 + 60 and y + h < face[1] + face[3]


# --------------------------------------------------------------------------- FC1-FC3: which faces are believed

@given(st.lists(st.tuples(st.floats(0, 900), st.floats(0, 1500), st.floats(20, 900), st.floats(20, 1000),
                          st.floats(0.6, 1.0)).map(list), max_size=6))
def test_trusted_faces_FC1_to_FC3(rows):
    kept = trusted_faces(rows)
    assert all(any(k is r for r in rows) for k in kept) and bool(kept) == bool(rows)         # FC1
    if not rows:
        return
    best = max(r[-1] for r in rows)
    assert all(k[-1] >= best - SCORE_NEAR and k[2] >= FACE_REL * kept[0][2] for k in kept)   # FC2
    good = [r for r in rows if r[-1] >= best - SCORE_NEAR]
    assert kept[0][2] * kept[0][3] == max(r[2] * r[3] for r in good)                          # FC3


def test_trusted_faces_on_the_real_false_detections():
    """2026-12-22 intro reel: at 0.5 s YuNet saw a bigger 'face' in the curly hair (score 0.66),
    at 25.0 s one in a waving hand (0.76) and one in a pillow (0.65). Only the real face counts."""
    real, hair = [358, 649, 622, 826, 0.91], [238, 177, 736, 900, 0.66]
    assert trusted_faces([hair, real]) == [real]
    real, hand, pillow = [332, 281, 531, 803, 0.92], [32, 1077, 408, 689, 0.76], [1, 693, 192, 346, 0.65]
    assert trusted_faces([real, hand, pillow]) == [real]
    clay, mike = [200, 500, 300, 380, 0.93], [620, 520, 280, 360, 0.90]       # two people on a couch: both
    assert trusted_faces([mike, clay]) == [clay, mike]


# --------------------------------------------------------------------------- ZA1-ZA3: the face over time

track_st = st.lists(st.tuples(st.floats(0, 30), face_st), max_size=20).map(
    lambda xs: sorted((round(t, 2), f, graphics.core_zone(f)) for t, f in xs))


@given(track_st, st.floats(0, 30), st.floats(0, 6))
def test_zone_at_ZA1_to_ZA3(track, t0, d):
    t1 = t0 + d
    face, core = zone_at(track, t0, t1)
    for t, f, c in track:
        if t0 <= t <= t1:
            for box, u in ((f, face), (c, core)):                                    # ZA1
                assert u is not None
                assert u[0] <= box[0] and u[1] <= box[1]
                assert box[0] + box[2] <= u[0] + u[2] and box[1] + box[3] <= u[1] + u[3]
    if not track:
        assert (face, core) == (None, None)                                          # ZA3


# --------------------------------------------------------------------------- SPL4, SPL7: the split's move

core_st = st.tuples(st.integers(0, 900), st.integers(-200, 2000), st.integers(1, 900), st.integers(1, 1500))


@given(core_st)
def test_split_dy_SPL4_and_SPL7(core):
    dy = split_dy(core)
    if dy is None:
        # no split: with every allowed move the eyes would sit behind the seam caption or the mouth off the frame
        want = min(max(graphics.SPLIT_H + SEAM_BAND - core[1], 0), graphics.SPLIT_H)
        assert core[1] + want < graphics.SPLIT_H + SEAM_BAND or core[1] + core[3] + want > graphics.H - 40
        return
    assert 0 <= dy <= graphics.SPLIT_H                                               # SPL4: the panel hides the gap
    assert core[1] + dy >= graphics.SPLIT_H + SEAM_BAND                              # SPL7: eyes under the caption
    assert core[1] + core[3] + dy <= graphics.H - 40                                 # SPL7: mouth in the frame
    assert dy == 0 or core[1] + dy == graphics.SPLIT_H + SEAM_BAND                   # no further than needed


def test_split_on_the_real_close_up_and_the_seam_caption():
    core = (423, 854, 528, 551)                    # the intro reel's core zone at t = 3 s
    assert split_dy(core) == 26
    assert split_dy((316, 516, 454, 494)) == 364   # the head higher in the frame: moved further
    y = 1400 + seam_shift(1400)
    assert graphics.SPLIT_H < y - 80 and y + 90 <= graphics.SPLIT_H + SEAM_BAND      # the caption fits its band
    assert split_dy(None) is None


# --------------------------------------------------------------------------- SPL1-SPL3, SPL8: window or split

@given(st.one_of(st.none(), face_st), st.sampled_from(WINDOWS), st.booleans(), st.booleans())
def test_choose_mode_SPL1_to_SPL3_and_SPL8(face, layout, prev_split, can_split):
    core = graphics.core_zone(face) if face else None
    win = graphics.place(layout, face, (), core)
    mode, info = choose_mode(face, core, win, prev_split, can_split if face else None)
    assert mode in ("window", "split", "none")
    if face is None:
        assert mode == "window" and win == graphics.LAYOUTS[layout]                  # SPL3
        return
    cover = graphics.face_cover(win, face) if win else None
    if mode == "window":
        assert win is not None and graphics._overlap(win, core) == 0                 # RD4
        assert (cover <= graphics.COVER_OK or (prev_split and cover <= graphics.COVER_RELIEF)   # SPL1, SPL2
                or not can_split)                                                    # SPL8
    elif mode == "split":
        assert can_split and (win is None or cover > graphics.COVER_OK)              # SPL1
        assert not (prev_split and win is not None and cover <= graphics.COVER_RELIEF)   # SPL2
    else:
        assert win is None and not can_split                                         # SPL8


def test_choose_mode_examples_from_the_real_reels():
    # the 360 reel: a face 184 px wide - the planned window stays off it entirely
    far = (487, 507, 184, 298)
    win = graphics.place("top_left", far)
    assert choose_mode(far, graphics.core_zone(far), win, False)[0] == "window"
    assert graphics.face_cover(win, far) == 0 and readable(win)
    # a close-up, the eyes a third of the way down the frame: the smallest readable window above them
    # still covers 19 % of the face -> split; right after a split that window (<= 30 %) is taken instead
    close, core = CLOSE
    win = graphics.place("top", close, (), core)
    assert win is not None and readable(win) and 0.15 < graphics.face_cover(win, close) <= 0.30
    assert graphics._overlap(win, core) == 0
    assert choose_mode(close, core, win, False)[0] == "split"
    assert choose_mode(close, core, win, True)[0] == "window"
    # the eyes higher still: no readable window fits above them (or below the mouth) -> split, even
    # right after one; and when a split cannot show the face either, nothing is shown
    high = (close, (300, 400, 480, 600))
    assert graphics.place("top", *high[:1], (), high[1]) is None
    assert choose_mode(high[0], high[1], None, True)[0] == "split"
    assert choose_mode(high[0], high[1], None, True, can_split=False)[0] == "none"


CLOSE = ((243, 200, 594, 900), (300, 520, 480, 480))       # (face box, core zone from the landmarks)


# --------------------------------------------------------------------------- G: place() (RD4)
# G1-G6 live in tests/test_invariants.py next to the other graphics invariants.


# --------------------------------------------------------------------------- SPL6, SN1, SN2: splits between caption pages

@st.composite
def runs_st(draw):
    """Caption pages as frame runs: sorted, disjoint, some touching (the next page kills the last)."""
    out, pos = [], draw(st.integers(0, 20))
    for _ in range(draw(st.integers(0, 25))):
        n = draw(st.integers(2, 45))
        out.append((pos, pos + n))
        pos += n + draw(st.sampled_from([0, 0, 1, 3, 12, 40]))
    return out


@given(runs_st(), st.floats(0, 40), st.floats(0.5, 6), st.integers(0, 300), st.integers(0, 1500), st.integers(1, 120))
def test_snap_split_SPL6_SN1_SN2(runs, start, d, lo, span, min_frames):
    hi = lo + span
    got = snap_split(start, start + d, runs, FPS, lo, hi, min_frames)
    if got is None:
        return
    s, e = got
    assert lo <= s < e <= hi and e - s >= min_frames                                 # SN1
    for k0, k1 in runs:                                                              # SPL6
        assert (s <= k0 and k1 <= e) or k1 <= s or k0 >= e, (got, (k0, k1))
    assert snap_split(s / FPS, e / FPS, runs, FPS, lo, hi, min_frames) == (s, e)     # SN2
    assert is_border(s, runs) and is_border(e, runs)


@given(runs_st(), st.lists(st.tuples(st.floats(0, 40), st.floats(1.5, 5)), max_size=4))
def test_seam_pages_every_page_is_inside_a_split_or_outside_all(runs, wants):
    splits, lo = [], 0
    for start, d in sorted(wants):
        got = snap_split(start, start + d, runs, FPS, lo, 2000, 45)
        if got:
            splits.append((*got, 100))
            lo = got[1]
    seam = seam_pages(runs, splits)
    assert len(seam) == len(runs)
    for (k0, k1), at_seam in zip(runs, seam):
        frames = set(range(k0, k1))
        inside = [frames <= set(range(s, e)) for s, e, _ in splits]
        touched = [bool(frames & set(range(s, e))) for s, e, _ in splits]
        assert at_seam == any(inside)
        assert inside == touched                    # SPL6: never partly inside - the caption never jumps mid-page


def test_caption_runs_match_the_frames_the_browser_shows():
    from app.motion_math import active_frames
    groups = [(0.5, 1.21), (1.21, 2.0), (0.0, 0.0), (2.4, 2.405), (3.0, 3.9)]
    runs = caption_runs(groups, FPS)
    for (t0, t1), (k0, k1) in zip(groups, runs):
        act = active_frames(200, FPS, [(t0, t1)])
        assert [k for k, a in enumerate(act) if a] == list(range(k0, k1))


# --------------------------------------------------------------------------- CU1, SPL5, VE1, VE2: the timeline

@st.composite
def splits_in(draw, total):
    out, pos = [], 0
    for _ in range(draw(st.integers(0, 4))):
        s = pos + draw(st.integers(0, max(1, total // 3)))
        e = s + draw(st.integers(1, max(2, total // 3)))
        if e > total:
            break
        out.append((s, e, draw(st.integers(0, 700))))
        pos = e
    return out


@given(st.data())
def test_cut_at_CU1(data):
    total = data.draw(st.integers(1, 3000))
    splits = data.draw(splits_in(total))
    pieces = cut_at(total, splits)
    assert pieces[0][0] == 0 and pieces[-1][1] == total
    assert all(a < b for a, b, _ in pieces)
    assert all(p[1] == q[0] for p, q in zip(pieces, pieces[1:]))
    for a, b, k in pieces:
        if k is None:
            assert not any(s < b and e > a for s, e, _ in splits)
        else:
            assert (a, b) == splits[k][:2]


@given(st.data())
def test_v1_entries_SPL5_VE1_VE2(data):
    segs = data.draw(st.lists(st.tuples(st.integers(0, 5000), st.integers(1, 400)).map(lambda t: (t[0], t[0] + t[1])),
                              min_size=1, max_size=6))
    clips = build_clips(segs)
    total = clips[-1]["out_out"]
    splits = data.draw(splits_in(total))
    entries = v1_entries([(c["out_in"], c["src_in"], c["src_out"]) for c in clips], splits)
    played = {}
    pos = 0
    for start, src_in, src_out, dy in entries:
        assert start == pos and src_out >= src_in                                    # VE2: in order, never empty
        for k in range(src_out - src_in + 1):
            played[start + k] = (src_in + k, dy)
        pos = start + src_out - src_in + 1
    assert pos == total
    for c in clips:                                                                  # SPL5: the same frames
        for f in range(c["out_in"], c["out_out"]):
            want_dy = next((dy for s, e, dy in splits if s <= f < e), 0)
            assert played[f] == (c["src_in"] + f - c["out_in"], want_dy)             # VE1
    assert v1_entries([(c["out_in"], c["src_in"], c["src_out"]) for c in clips], []) == \
        [(c["out_in"], c["src_in"], c["src_out"] - 1, 0) for c in clips]             # no split: as it always was


# --------------------------------------------------------------------------- PC0: the pace

@given(st.one_of(st.none(), st.text(max_size=8), st.sampled_from(["auto", "focus", "fast", "FAST ", "Focus"]),
                 st.integers()),
       st.one_of(st.none(), st.text(max_size=8), st.sampled_from(["focus", "fast", "Fast", "slow"]), st.integers(),
                 st.lists(st.integers())))
def test_pace_of_PC0(setting, answer):
    pace = pace_of(setting, answer)
    assert pace in PACES
    norm = lambda v: str(v or "").strip().lower()                                    # noqa: E731
    if norm(setting) in PACES:
        assert pace == norm(setting)                    # the setting decides
    elif norm(setting) in ("", "auto"):
        assert pace == (norm(answer) if norm(answer) in PACES else "focus")          # missing / invalid -> focus
    else:
        assert pace == "focus"


# --------------------------------------------------------------------------- arrange: PC1-PC3, AR1-AR6, FS

@st.composite
def reel_st(draw, kinds=("picture", "diagram", "terminal"), moving=True):
    dur = draw(st.floats(8, 60))
    n = draw(st.integers(0, 9))
    faces = draw(st.one_of(st.just([]), st.lists(face_st, min_size=1, max_size=3 if moving else 1)))
    track = []
    if faces:
        for k in range(int(dur / 0.25) + 1):
            f = faces[(k // 9) % len(faces)]
            track.append((k * 0.25, f, graphics.core_zone(f)))
    items = []
    for i in range(n):
        s = draw(st.floats(0.5, max(0.6, dur - 1)))
        kind = draw(st.sampled_from(kinds))
        it = {"index": i, "start": round(s, 2), "end": round(s + draw(st.floats(1.0, 4.0)), 2),
              "layout": draw(st.sampled_from(WINDOWS + ["full"])), "kind": kind, "track": track}
        if kind == "picture":
            it.update(full_ok=draw(st.booleans()), unreadable=draw(st.booleans()), alt=draw(st.booleans()),
                      diagram=draw(st.booleans()))
        items.append(it)
    fit = {(i, w): draw(st.booleans()) for i in range(n) for w in ("window", "split", "full")}
    return {"dur": dur, "items": items, "track": track, "runs": draw(runs_st()),
            "pace": draw(st.sampled_from(["focus", "fast"])), "max_full": draw(st.integers(0, 3)),
            "fits": lambda item, where, rect: fit[(item["index"], where)], "fit": fit}


def _run(r):
    return arrange(r["items"], r["pace"], r["dur"], FPS, r["runs"], r["max_full"], r["fits"])


def _live(ds, a, b):
    return [d for d in ds if d["start"] < b - EPS and d["end"] > a + EPS]


@settings(max_examples=250, deadline=None)
@given(reel_st())
def test_arrange_PC1_to_PC3_and_AR1_to_AR6(r):
    out = _run(r)
    assert [d["index"] for d in out] == [it["index"] for it in r["items"]]           # AR6: one each, same order
    assert out == _run(r)                                                            # AR6: deterministic
    shown = [d for d in out if d["mode"] != "none"]
    rule = PACES[r["pace"]]
    by_index = {it["index"]: it for it in r["items"]}
    for d in shown:
        it = by_index[d["index"]]
        assert d["end"] - d["start"] >= rule["min_show"] - 1e-3                      # PC1 / PC2: long enough to read
        assert d["start"] >= it["start"] - 1e-3 and d["start"] - it["start"] <= MAX_DELAY + 1 / FPS + 1e-3   # AR4
        assert d["end"] <= r["dur"] - 0.2 + 1e-3                                     # AR4
        others = [o for o in _live(shown, d["start"], d["end"]) if o is not d]
        assert len(others) <= rule["max_live"] - 1                                   # PC1: one at a time / PC2: two
        if d["mode"] in ("split", "full"):
            assert not others                                                        # AR1: alone on screen
        face, core = zone_at(r["track"], d["start"], d["end"])
        if d["mode"] == "window":
            assert readable(d["rect"]) and inside_safe(d["rect"])                    # RD1-RD3
            assert core is None or graphics._overlap(d["rect"], core) == 0           # AR2 / RD4: never eyes or mouth
            for o in others:                                                         # PC3
                assert o["mode"] == "window" and graphics._overlap(d["rect"], o["rect"]) == 0
            if others and face is not None and d["start"] > min(o["start"] for o in others):
                assert graphics.face_cover(d["rect"], face) <= graphics.COVER_OK     # PC3: the second one too
        if d["mode"] == "split":
            assert face is not None                                                  # SPL3: no face, no split
            assert d["dy"] == split_dy(core) and 0 <= d["dy"] <= graphics.SPLIT_H    # AR2: SPL4, SPL7
            s, e = round(d["start"] * FPS), round(d["end"] * FPS)
            assert abs(s / FPS - d["start"]) < 1e-3 and abs(e / FPS - d["end"]) < 1e-3   # on the frame grid
            for k0, k1 in r["runs"]:                                                 # AR5 / SPL6
                assert (s <= k0 and k1 <= e) or k1 <= s or k0 >= e
        if d["content"] == "diagram":                                                # TX1: only where it fits
            assert r["fit"][(d["index"], d["mode"])]
        if d["mode"] == "full" and d["content"] == "diagram":
            assert d["end"] - d["start"] >= TEXT_FULL_MIN - 1e-3                     # AR3
    assert sum(d["mode"] == "full" for d in shown) <= r["max_full"]                  # AR3
    for d in out:
        if d["mode"] == "none":
            assert d["why"]                                                          # FS4: dropped, with the reason


@settings(max_examples=200, deadline=None)
@given(reel_st(kinds=("picture",)))
def test_arrange_FS_order_for_pictures(r):
    """FS1 full-screen picture -> FS2 full-screen diagram -> FS3 another readable candidate ->
    FS4 none; a readable picture is never replaced."""
    by_index = {it["index"]: it for it in r["items"]}
    for d in _run(r):
        it = by_index[d["index"]]
        if d["mode"] == "none":
            continue
        if not it["unreadable"]:
            assert d["content"] == "pick"                               # shown as it is
            if d["mode"] == "full":
                assert it["layout"] == "full" and it["full_ok"]         # only a planned, worthy full screen
            continue
        if d["mode"] == "full":
            assert (d["content"] == "pick" and it["full_ok"]) or (d["content"] == "diagram" and it["diagram"])
            if d["content"] == "diagram":
                assert r["fit"][(d["index"], "full")]                   # FS2: drawn whole at 48 px
        else:
            assert d["content"] in ("alt", "diagram")                   # FS3: never the unreadable picture itself
            assert it["alt"] if d["content"] == "alt" else it["diagram"]


@settings(max_examples=200, deadline=None)
@given(reel_st(kinds=("terminal",), moving=False))
def test_arrange_SPL1_SPL2_with_a_still_face(r):
    """One face that does not move, content that fits anywhere: the window-or-split rule alone."""
    assume(r["track"])
    face, core = r["track"][0][1], r["track"][0][2]
    by_index = {it["index"]: it for it in r["items"]}
    shown = sorted((d for d in _run(r) if d["mode"] != "none"), key=lambda d: d["start"])
    prev = None
    for d in shown:
        win = graphics.place(by_index[d["index"]]["layout"] if by_index[d["index"]]["layout"] != "full" else "top",
                             face, (), core)
        cover = graphics.face_cover(win, face) if win else None
        if d["mode"] == "split":
            assert win is None or cover > graphics.COVER_OK                              # SPL1
            if prev is not None and prev["mode"] == "split":
                assert win is None or cover > graphics.COVER_RELIEF                      # SPL2 / AR5
        elif d["mode"] == "window" and d["numbers"].get("beside") is None:
            assert graphics.face_cover(d["rect"], face) <= graphics.COVER_RELIEF or split_dy(core) is None \
                or d["rule"] == "SPL8"
        prev = d


def test_arrange_the_close_up_uses_both_window_and_split():
    """A face that fills the frame, the eyes a third of the way down: the smallest readable window
    covers 19 % of it, so the first overlay is a split, the next a window (SPL2), then a split again."""
    face, core = CLOSE
    track = [(k * 0.25, face, core) for k in range(200)]
    items = [{"index": i, "start": 4.0 + 8 * i, "end": 7.0 + 8 * i, "layout": "top", "kind": "terminal",
              "track": track} for i in range(4)]
    out = arrange(items, "focus", 45.0, FPS)
    assert [d["mode"] for d in out] == ["split", "window", "split", "window"]
    for d in out:
        if d["mode"] == "window":
            assert readable(d["rect"]) and graphics._overlap(d["rect"], core) == 0
        else:
            assert d["dy"] == split_dy(core) == 360


def test_arrange_AR7_a_face_that_moves_gets_a_shorter_stay_not_a_drop():
    """The intro reel at 21-25 s: for 3.5 s the head is low enough for a window, then a cut puts
    it high. Over the whole 4 s nothing fits; the overlay is shown for 2.5 s instead of dropped."""
    low, high = ((127, 392, 599, 863), (70, 607, 514, 541)), ((240, 150, 600, 900), (150, 300, 610, 1100))
    track = [(k * 0.25, *(low if k * 0.25 < 24.0 else high)) for k in range(200)]
    item = {"index": 0, "start": 21.0, "end": 25.0, "layout": "mid_right", "kind": "terminal", "track": track}
    assert split_dy(zone_at(track, 21.0, 25.0)[1]) is None
    d = arrange([item], "focus", 45.0, FPS)[0]
    assert d["mode"] == "window" and (d["start"], d["end"]) == (21.0, 23.5)
    assert graphics._overlap(d["rect"], low[1]) == 0 and "moves too much" in d["tried"][0]
    # when it never holds still, the drop says so with the numbers
    wild = [(k * 0.25, *(low if k % 2 else high)) for k in range(200)]
    d = arrange([{**item, "track": wild}], "focus", 45.0, FPS)[0]
    assert d["mode"] == "none" and d["core"] is not None and "cannot show the face" in d["why"]


def test_arrange_focus_makes_a_late_overlay_wait_and_fast_puts_two_at_once():
    far = (487, 507, 184, 298)                    # the 360 reel: a small face, room above and below
    track = [(k * 0.25, far, graphics.core_zone(far)) for k in range(200)]
    items = [{"index": 0, "start": 2.0, "end": 5.0, "layout": "top", "kind": "terminal", "track": track},
             {"index": 1, "start": 4.0, "end": 7.0, "layout": "mid_right", "kind": "terminal", "track": track}]
    a, b = arrange(items, "focus", 30.0, FPS)
    assert a["mode"] == b["mode"] == "window" and b["start"] == a["end"] == 5.0      # PC1: waits
    assert b["end"] - b["start"] >= 2.5
    a, b = arrange(items, "fast", 30.0, FPS)
    assert (b["start"], b["rule"]) == (4.0, "PC3")                                   # PC2/PC3: two at once
    assert graphics._overlap(a["rect"], b["rect"]) == 0
    # a third one in the same moment is one too many: it waits or goes
    c = arrange(items + [{"index": 2, "start": 4.5, "end": 7.5, "layout": "top", "kind": "terminal", "track": track}],
                "fast", 30.0, FPS)[2]
    assert c["mode"] == "none" or c["start"] >= 5.0


def test_arrange_a_diagram_that_fits_nowhere_small_goes_full_screen_then_is_dropped():
    items = [{"index": i, "start": 2.0 + 6 * i, "end": 4.0 + 6 * i, "layout": "top", "kind": "diagram", "track": []}
             for i in range(3)]
    out = arrange(items, "focus", 40.0, FPS, max_full=2, fits=lambda it, where, rect: where == "full")
    assert [d["mode"] for d in out] == ["full", "full", "none"]                      # FS2, then the budget is spent
    assert all(d["end"] - d["start"] >= TEXT_FULL_MIN for d in out[:2])
    assert "already has 2 full screen" in out[2]["why"]


# --------------------------------------------------------------------------- SP1, FD1: opaque where it must be

def test_split_canvas_SP1_opaque_panel_clear_below():
    from PIL import Image
    canvas = graphics.split_canvas(Image.new("RGB", (40, 30), (229, 57, 53)), "A SPLIT PANEL")
    assert canvas.size == (graphics.W, graphics.H)
    alpha = canvas.getchannel("A")
    assert alpha.crop((0, 0, graphics.W, graphics.SPLIT_H)).getextrema() == (255, 255)
    assert alpha.crop((0, graphics.SPLIT_H, graphics.W, graphics.H)).getextrema() == (0, 0)
    # the picture sits below the IG top bar
    x, y, w, h = graphics.split_rect()
    assert y == graphics.SPLIT_TOP >= 120 and y + h == graphics.SPLIT_H and (x, w) == (0, graphics.W)
    assert graphics.overlay_canvas(Image.new("RGB", (40, 30), "white"), "split", "X").size == (graphics.W, graphics.H)


def test_full_diagram_FD1():
    spec = {"type": "flow", "steps": ["CHECK MEMORY", "PICK SIZE", "RUN IT"]}
    img = graphics.full_diagram(spec, "HOW TO START")
    assert img is not None and img.size == (graphics.W, graphics.H) and img.mode == "RGB"
    assert img.info["text_px"] >= graphics.FULL_TEXT                                 # FS2: text >= 48 px
    x, y, w, h = graphics.FULL_WIN
    assert y >= 120 and y + h <= 1240                                                # content inside y 120-1240
    below = img.crop((0, y + h + graphics.SHADOW, graphics.W, graphics.H))
    assert max(hi for _, hi in below.getextrema()) <= 12                             # black under it: captions stay clear
    monster = {"type": "flow", "steps": ["SUPERCALIFRAGILISTICEXPIALIDOCIOUS-TOKENIZER-PIPELINE", "B"]}
    assert graphics.full_diagram(monster, "X") is None
