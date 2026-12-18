"""Property tests for app/split_math.py (Find Clips step): RU, PC, TR, S, AU, PD, FR, RM.
No GPU, no network, no LLM.

Run:  .venv/bin/python -m pytest -q tests/test_split.py
"""
from __future__ import annotations

from hypothesis import given, strategies as st

from app.split_math import (enforce_clips, normalize_ideas, pad_pieces, pieces, raw_length, remap_segments,
                            runs, select_auto, to_frames, trim_to)

EPS = 1e-6


@st.composite
def transcripts(draw, max_n=60):
    """Sequential WhisperX-like segments (gaps >= 0) with 1-6 words each, inside the segment."""
    n = draw(st.integers(1, max_n))
    t = draw(st.floats(0, 5))
    segs = []
    for i in range(n):
        t += draw(st.floats(0, 4))
        d = draw(st.floats(0.3, 15))
        k = draw(st.integers(1, 6))
        words = []
        for j in range(k):
            ws = t + d * j / k
            words.append({"w": f"w{i}_{j}", "s": round(ws, 3), "e": round(ws + d / k * 0.9, 3)})
        segs.append({"id": i, "start": round(t, 3), "end": round(t + d, 3), "text": f"s{i}", "words": words})
        t += d
    return segs


def normal(ps):
    return all(s < e for s, e in ps) and all(a[1] <= b[0] + EPS for a, b in zip(ps, ps[1:]))


@given(st.lists(st.integers(0, 50), max_size=40))
def test_runs_RU1_RU2(pos):
    rs = runs(pos)
    assert all(a <= b for a, b in rs)
    assert all(r1[1] + 1 < r2[0] for r1, r2 in zip(rs, rs[1:]))                     # RU1
    assert {p for a, b in rs for p in range(a, b + 1)} == set(pos)                   # RU2


@given(transcripts(), st.data())
def test_pieces_PC1_to_PC3(segs, data):
    pos = data.draw(st.lists(st.integers(0, len(segs) - 1), max_size=len(segs)))
    ps = pieces(segs, pos)
    assert normal(ps)                                                                # PC1
    for p in set(pos):                                                               # PC2
        assert any(s - EPS <= segs[p]["start"] and segs[p]["end"] <= e + EPS for s, e in ps)
    starts = {segs[p]["start"] for p in pos}
    ends = {segs[p]["end"] for p in pos}
    assert all(s in starts and e in ends for s, e in ps)                             # PC3


@given(transcripts(), st.data(), st.floats(1, 200))
def test_trim_TR1_to_TR3(segs, data, max_raw):
    pos = data.draw(st.lists(st.integers(0, len(segs) - 1), max_size=len(segs)))
    out = trim_to(segs, pos, max_raw)
    assert out == sorted(set(pos))[:len(out)]                                        # TR1
    assert not out or raw_length(pieces(segs, out)) <= max_raw + EPS                 # TR2
    if raw_length(pieces(segs, pos)) <= max_raw:
        assert out == sorted(set(pos))                                               # TR3


@st.composite
def proposals(draw, segs):
    n = draw(st.integers(0, 14))
    ids = st.integers(-3, len(segs) + 3)                    # some ids do not exist
    return [{"ids": draw(st.lists(ids, max_size=len(segs))), "score": draw(st.integers(0, 10)),
             "title": f"c{k}"} for k in range(n)]


@given(transcripts(), st.data(), st.floats(5, 60), st.floats(0, 80), st.integers(1, 16))
def test_enforce_clips_S1_to_S5(segs, data, min_raw, extra, max_listed):
    max_raw = min_raw + extra
    cands = data.draw(proposals(segs))
    clips = enforce_clips(cands, segs, min_raw, max_raw, max_listed)
    ids = {s["id"] for s in segs}
    seen: set[int] = set()
    for c in clips:
        assert normal(c["pieces"])                                                   # S1
        assert c["pieces"] == pieces(segs, c["positions"])
        assert min_raw - EPS <= c["raw"] <= max_raw + EPS                            # S2
        assert not (set(c["ids"]) & seen)                                            # S3
        seen |= set(c["ids"])
        assert set(c["ids"]) <= ids                                                  # S5
    assert all(a["score"] >= b["score"] for a, b in zip(clips, clips[1:]))           # S4
    assert len(clips) <= max_listed


@given(st.lists(st.integers(0, 10), max_size=20).map(lambda xs: [{"score": float(x)} for x in sorted(xs, reverse=True)]),
       st.integers(0, 10), st.integers(0, 10))
def test_select_auto_AU1_to_AU3(clips, max_clips, min_score):
    sel = select_auto(clips, max_clips, min_score)
    assert len(sel) <= max_clips                                                     # AU1
    assert all(clips[i]["score"] >= min_score for i in sel)                          # AU2
    left = [i for i in range(len(clips)) if i not in sel and clips[i]["score"] >= min_score]
    assert not sel or all(clips[i]["score"] <= min(clips[j]["score"] for j in sel) for i in left)  # AU3


@given(transcripts(), st.data(), st.floats(0, 1), st.sampled_from([24, 25, 30, 60]))
def test_pad_frames_remap_PD_FR_RM(segs, data, pad, fps):
    pos = sorted(set(data.draw(st.lists(st.integers(0, len(segs) - 1), min_size=1, max_size=len(segs)))))
    dur = segs[-1]["end"] + 1
    raw = pieces(segs, pos)
    padded = pad_pieces(raw, pad, dur)
    assert normal(padded)                                                            # PD1
    assert all(0 <= s and e <= dur for s, e in padded)                               # PD3
    for s, e in raw:                                                                 # PD2
        assert any(ps - EPS <= s and e <= pe + EPS for ps, pe in padded)
    frames = to_frames(padded, fps)
    assert all(fe > fs for fs, fe in frames)                                         # FR2
    assert all(a[1] <= b[0] for a, b in zip(frames, frames[1:]))                     # FR1

    out, d = remap_segments(segs, pos, frames, fps)
    assert abs(d - sum(fe - fs for fs, fe in frames) / fps) < EPS                    # RM1
    times = [t for sg in out for w in sg["words"] for t in (w["s"], w["e"])]
    assert all(-EPS <= t <= d + EPS for t in times)
    starts = [w["s"] for sg in out for w in sg["words"]]                             # RM2
    assert all(a <= b + 2e-3 for a, b in zip(starts, starts[1:]))
    assert [sg["id"] for sg in out] == list(range(len(out)))                         # RM4
    assert [sg["src_id"] for sg in out] == [segs[p]["id"] for p in pos]
    assert [len(sg["words"]) for sg in out] == [len(segs[p]["words"]) for p in pos]
    if pad >= 0.1:                                                                   # RM3 (no clamping when padded)
        for sg, p in zip(out, pos):
            shift = sg["start"] - segs[p]["start"]
            for w, w0 in zip(sg["words"], segs[p]["words"]):
                assert abs((w["s"] - w0["s"]) - shift) < 2e-3


@given(st.lists(st.lists(st.integers(0, 30), min_size=1, max_size=12, unique=True), max_size=10),
       st.dictionaries(st.sampled_from(["a", "b", "c", "d"]), st.lists(st.integers(0, 30), max_size=15), max_size=4))
def test_match_existing_ME1_to_ME3(clip_ids, existing):
    from app.split_math import match_existing
    clips = [{"ids": ids} for ids in clip_ids]
    out = match_existing(clips, existing)
    assert len(out) == len(clips)                                                    # ME1
    got = [s for s in out if s]
    assert len(got) == len(set(got))                                                 # ME2
    for c, s in zip(clips, out):                                                     # ME3
        if s:
            assert len(set(c["ids"]) & set(existing[s])) / len(c["ids"]) >= 0.5


idea_item = st.one_of(st.text(max_size=12), st.none(), st.integers(),
                      st.fixed_dictionaries({"title": st.one_of(st.text(max_size=90), st.none()),
                                             "topic": st.one_of(st.text(max_size=12), st.none())}))


@given(st.one_of(st.lists(idea_item, max_size=25), st.none(), st.text(max_size=5)), st.integers(0, 16))
def test_normalize_ideas_ID1_to_ID3(raw, n):
    out = normalize_ideas(raw, n)
    assert len(out) <= n                                                             # ID1
    assert all(isinstance(i["title"], str) and i["title"] and len(i["title"]) <= 80
               and isinstance(i["topic"], str) for i in out)                         # ID2
    keys = [i["title"].strip().casefold() for i in out]
    assert len(keys) == len(set(keys))                                               # ID3
