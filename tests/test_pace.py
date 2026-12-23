"""Property tests for app/pace_math.py (PC-A, PC-B, PC-C and the time mapping with a teaser):
every invariant written in a docstring there, against random inputs (Hypothesis)."""
from __future__ import annotations

from hypothesis import given, settings, strategies as st

from app.pace_math import (filler_indexes, flat_words, join_frames, out_words, pace_settings, pace_stats,
                           piece_frames, pieces_seconds, play_pieces, sentences)
from app.timing import build_clips, out_to_src, src_to_out, src_to_outs

settings.register_profile("default", max_examples=300, deadline=None)
settings.load_profile("default")

EPS = 1e-6
FILLERS = ["um", "uh"]
VOCAB = ["the", "model", "gpu,", "memory.", "tokens", "is", "lying,", "so.", "um", "Uh,", "window?", "a"]
ROLES = ["hook", "middle", "ending", "cta"]


@st.composite
def transcript(draw, max_segs=8):
    """Segments of sequential words: gaps from 0 (touching) to 3 s, as a recording has them."""
    segs, t = [], draw(st.floats(0, 2))
    for i in range(draw(st.integers(1, max_segs))):
        words = []
        for _ in range(draw(st.integers(1, 9))):
            t += draw(st.sampled_from([0.0, 0.02, 0.1, 0.3, 0.5, 0.79, 0.81, 1.2, 3.0]))
            d = draw(st.floats(0.05, 0.9))
            words.append({"w": draw(st.sampled_from(VOCAB)), "s": round(t, 3), "e": round(t + d, 3)})
            t += d
        segs.append({"id": i * 2 + 1, "start": words[0]["s"], "end": words[-1]["e"],
                     "text": " ".join(w["w"] for w in words), "words": words})
    return segs, round(t + draw(st.floats(0, 2)), 3)


@st.composite
def plan(draw):
    """A transcript and a play order over it: blocks of whole segments in any order, with an
    optional teaser block (part of a segment) in front - so a moment may play twice."""
    segs, dur = draw(transcript())
    words = flat_words(segs)
    ranges, i = [], 0
    for g in segs:
        ranges.append((i, i + len(g["words"])))
        i += len(g["words"])
    picked = draw(st.lists(st.integers(0, len(segs) - 1), min_size=1, max_size=len(segs), unique=True))
    if draw(st.booleans()):
        picked = sorted(picked)
    order = [{"role": draw(st.sampled_from(ROLES[1:])), "i0": ranges[k][0], "i1": ranges[k][1]} for k in picked]
    if draw(st.booleans()):
        a, b = ranges[draw(st.integers(0, len(segs) - 1))]
        x = draw(st.integers(a, b - 1))
        y = draw(st.integers(x + 1, b))
        order.insert(0, {"role": "hook", "i0": x, "i1": y})
    return segs, dur, words, order, filler_indexes(words, FILLERS)


def kept(order, removed):
    return [(i, b["role"]) for b in order for i in range(b["i0"], b["i1"]) if i not in removed]


def occurrences(pieces, removed):
    return [(i, role, k) for k, p in enumerate(pieces) for role, a, b in p["runs"] for i in range(a, b) if i not in removed]


@given(plan(), st.sampled_from([0.3, 0.8, 1.0]), st.sampled_from([0.2, 0.6]), st.sampled_from([0.6, 0.8, 1.0]))
def test_play_pieces_PA1_to_PA6(pl, keep_pause, long_pause, beat):
    segs, dur, words, order, removed = pl
    long_pause = min(long_pause, keep_pause)
    beat = max(beat, long_pause)
    pieces = play_pieces(words, order, removed, dur, keep_pause, long_pause, beat)
    K = kept(order, removed)
    occ = occurrences(pieces, removed)
    # PA1: the occurrences, in play order, none lost, none added; each inside its piece
    assert [(i, r) for i, r, _ in occ] == K
    for i, _, k in occ:
        assert pieces[k]["s"] <= words[i]["s"] + EPS and words[i]["e"] <= pieces[k]["e"] + EPS
    assert [k for _, _, k in occ] == sorted(k for _, _, k in occ)
    for n in range(len(occ) - 1):
        (i, ri, ki), (j, rj, kj) = occ[n], occ[n + 1]
        gap = words[j]["s"] - words[i]["e"]
        if j == i + 1:
            if gap <= keep_pause:
                assert ki == kj                                                     # PA2: no cut for no reason
            else:
                assert kj == ki + 1                                                 # PA3: shortened, inside the silence
                target = beat if ri != rj else long_pause
                left = (pieces[ki]["e"] - words[i]["e"]) + (words[j]["s"] - pieces[kj]["s"])
                assert abs(left - min(target, gap)) < 1e-3
                assert pieces[ki]["e"] <= pieces[kj]["s"] + 1e-3
    for k, p in enumerate(pieces):
        assert 0 <= p["s"] < p["e"] and p["e"] <= max(dur, max(words[i]["e"] for i, _, kk in occ if kk == k)) + EPS  # PA5
        mine = [i for i, _, kk in occ if kk == k]
        first, last = mine[0], mine[-1]
        assert words[first]["s"] - p["s"] <= beat / 2 + 1e-3 and p["e"] - words[last]["e"] <= beat / 2 + 1e-3   # PA6
        # PA4: the padding stops where the neighbouring word of the recording is
        if first > 0 and words[first - 1]["e"] <= words[first]["s"]:
            assert p["s"] >= words[first - 1]["e"] - 1e-3
        if last + 1 < len(words) and words[last + 1]["s"] >= words[last]["e"]:
            assert p["e"] <= words[last + 1]["s"] + 1e-3
        # ... and `guard` before it when that word is not the one this reel plays next / played last
        nxt = [i for i, _, kk in occ if kk == k + 1][:1]
        prv = [i for i, _, kk in occ if kk == k - 1][-1:]
        if last + 1 < len(words) and nxt != [last + 1]:
            assert p["e"] <= max(words[last]["e"], words[last + 1]["s"] - 0.04) + 1e-3
        if first > 0 and prv != [first - 1]:
            assert p["s"] >= min(words[first]["s"], words[first - 1]["e"] + 0.04) - 1e-3
        # inside a piece: only words that follow each other, no filler between
        for a, b in zip(mine, mine[1:]):
            assert b == a + 1


@given(plan())
def test_fillers_are_never_heard_PC_B(pl):
    segs, dur, words, order, removed = pl
    pieces = play_pieces(words, order, removed, dur)
    occ = occurrences(pieces, removed)
    assert not any(i in removed for i, _, _ in occ)
    for k, p in enumerate(pieces):
        mine = {i for i, _, kk in occ if kk == k}
        for f in removed:
            w = words[f]
            if w["e"] - w["s"] <= 0:
                continue
            # a filler lies outside every piece - unless that piece plays words on both sides of
            # it in ANOTHER occurrence's source range (it cannot: pieces hold only neighbours)
            inside = w["s"] < p["e"] - 1e-3 and w["e"] > p["s"] + 1e-3
            assert not inside or not mine


def test_a_word_that_starts_on_a_cut_is_not_shown_a_frame_early_OW3():
    """The cut is at output frame 13 of 24 fps = 0.541666 s; found by Hypothesis (rounded down before)."""
    words = [{"w": "the", "s": 17.989, "e": 18.222, "seg": 1}, {"w": "um", "s": 19.422, "e": 19.48, "seg": 1},
             {"w": "the", "s": 19.5, "e": 20.0, "seg": 1}]
    for fps in (24, 30, 60):
        pieces = play_pieces(words, [{"role": "middle", "i0": 0, "i1": 3}], {1}, 20.5)
        frames = piece_frames(pieces, fps)
        shots, shot_of = join_frames(frames)
        clips = build_clips(shots)
        for k, w in enumerate(out_words(pieces, frames, clips, shot_of, words, {1}, fps)):
            assert frames[k][0] <= out_to_src(clips, int(w["s"] * fps + 1e-6)) < frames[k][1]


@given(plan(), st.sampled_from([24, 30, 60]))
def test_frames_clips_and_words_PF_JF_OW_TM(pl, fps):
    segs, dur, words, order, removed = pl
    pieces = play_pieces(words, order, removed, dur)
    frames = piece_frames(pieces, fps)
    assert len(frames) == len(pieces)                                               # PF1
    for k, ((fs, fe), p) in enumerate(zip(frames, pieces)):
        assert fe - fs >= 1
        assert fe / fps >= p["e"] - EPS                                             # PF2
        moved = k > 0 and p["s"] >= pieces[k - 1]["e"] - 1e-9 and fs == frames[k - 1][1]
        assert fs / fps <= p["s"] + EPS or moved
        if k > 0 and p["s"] >= pieces[k - 1]["e"] - 1e-9:
            assert fs >= frames[k - 1][1]                                           # PF3
    shots, shot_of = join_frames(frames)
    flat = [f for a, b in frames for f in range(a, b)]
    assert [f for a, b in shots for f in range(a, b)] == flat                       # JF1
    assert all(shots[k][1] != shots[k + 1][0] for k in range(len(shots) - 1))       # JF2
    clips = build_clips(shots)
    total = clips[-1]["out_out"] if clips else 0
    assert total == len(flat)
    # TM1 / TM2: every output frame shows one source frame, and src_to_outs finds every showing
    for f in range(0, total, max(1, total // 50)):
        src = out_to_src(clips, f)
        assert src == flat[f]
        outs = src_to_outs(clips, src)
        assert f in outs and outs == [k for k, x in enumerate(flat) if x == src]
        assert src_to_out(clips, src) == outs[0]
    ow = out_words(pieces, frames, clips, shot_of, words, removed, fps)
    K = kept(order, removed)
    assert [(w["i"], w["part"]) for w in ow] == K                                   # OW1
    assert all(a["s"] <= b["s"] for a, b in zip(ow, ow[1:]))                        # OW2
    for w in ow:
        assert 0 <= w["s"] <= w["e"] <= total / fps + 1e-3                           # OW3
    occ = occurrences(pieces, removed)
    for w, (_, _, k) in zip(ow, occ):
        src = out_to_src(clips, min(int(w["s"] * fps + 1e-6), total - 1))
        assert frames[k][0] <= src < frames[k][1]                                   # a frame of its own piece
        if frames[k][0] / fps <= pieces[k]["s"] + EPS:                              # PF3 did not move the piece
            assert abs(src / fps - words[w["i"]]["s"]) <= 2 / fps + 2e-3            # ... and the word's own frame
    sents = sentences(ow)
    assert " ".join(s["text"] for s in sents) == " ".join(w["w"] for w in ow)       # SN1
    assert all(a["s"] <= b["s"] for a, b in zip(sents, sents[1:]))                  # SN2
    stats = pace_stats(clips, ow, fps)
    assert stats["cuts"] == max(len(clips) - 1, 0)                                  # PS1
    assert all(v >= 0 for v in stats.values()) and stats["median_shot"] <= stats["seconds"] + 0.01   # PS2, PS3


def _seg(i, t, texts, gap=0.1, d=0.3):
    words = []
    for w in texts:
        words.append({"w": w, "s": round(t, 3), "e": round(t + d, 3)})
        t += d + gap
    return {"id": i, "start": words[0]["s"], "end": words[-1]["e"], "text": " ".join(texts), "words": words}, t


def test_a_teaser_plays_twice_and_is_mapped_twice():
    """The plan's "Time mapping": the hook is a part of sentence 1, played first, then the whole
    recording plays - sentence 1 again in full. Words, sentences and frames exist twice."""
    a, t = _seg(0, 1.0, ["Welcome", "to", "the", "show."])
    b, t = _seg(1, t + 2.0, ["Local", "models", "are", "scary,", "um", "but", "they", "are", "yours."])
    segs = [a, b]
    words = flat_words(segs)
    removed = filler_indexes(words, FILLERS)
    assert [words[i]["w"] for i in removed] == ["um"]
    order = [{"role": "hook", "i0": 4, "i1": 8}, {"role": "middle", "i0": 0, "i1": 4}, {"role": "ending", "i0": 4, "i1": 13}]
    pieces = play_pieces(words, order, removed, t + 1)
    frames = piece_frames(pieces, 30)
    shots, shot_of = join_frames(frames)
    clips = build_clips(shots)
    ow = out_words(pieces, frames, clips, shot_of, words, removed, 30)
    said = [w["w"] for w in ow]
    assert said == ["Local", "models", "are", "scary,", "Welcome", "to", "the", "show.",
                    "Local", "models", "are", "scary,", "but", "they", "are", "yours."]
    assert "um" not in said
    twice = [w for w in ow if w["i"] == 4]
    assert [w["part"] for w in twice] == ["hook", "ending"] and twice[0]["s"] < twice[1]["s"]
    src = round(words[4]["s"] * 30) + 2
    outs = src_to_outs(clips, src)
    assert len(outs) == 2 and all(out_to_src(clips, f) == src for f in outs)
    sents = sentences(ow)
    assert [(s["id"], s["part"]) for s in sents] == [(1, "hook"), (0, "middle"), (1, "ending")]
    # the 2 s silence between the sentences is a role change: shortened to the beat (0.8 s)
    gap = next(y["s"] - x["e"] for x, y in zip(ow, ow[1:]) if x["w"] == "show." and y["w"] == "Local")
    assert abs(gap - 0.8) < 0.07
    # the cut around "um" leaves at most long_pause and never plays it
    gap = next(y["s"] - x["e"] for x, y in zip(ow, ow[1:]) if x["w"] == "scary," and y["w"] == "but")
    assert gap <= 0.6 + 0.07


def test_pauses_up_to_keep_pause_are_untouched_and_longer_ones_shortened():
    words = [{"w": "one", "s": 0.5, "e": 0.8, "seg": 0}, {"w": "two", "s": 1.55, "e": 1.9, "seg": 0},     # 0.75 s
             {"w": "three", "s": 3.4, "e": 3.8, "seg": 0}]                                              # 1.5 s
    pieces = play_pieces(words, [{"role": "middle", "i0": 0, "i1": 3}], set(), 5.0)
    assert len(pieces) == 2
    assert pieces[0]["s"] <= 0.5 and abs(pieces[0]["e"] - 2.2) < 1e-6 and abs(pieces[1]["s"] - 3.1) < 1e-6
    assert abs(pieces_seconds(pieces) - (2.2 - pieces[0]["s"] + pieces[1]["e"] - 3.1)) < 1e-6


@given(st.dictionaries(st.sampled_from(["max_pause", "pause_target", "beat", "x"]),
                       st.one_of(st.floats(-1, 3, allow_nan=False), st.none(), st.text(max_size=3), st.booleans())))
def test_pace_settings_PT1(cutting):
    p = pace_settings(cutting)
    assert 0 < p["long_pause"] <= p["keep_pause"] and p["long_pause"] <= p["beat"]
    assert pace_settings(None) == {"keep_pause": 0.8, "long_pause": 0.6, "beat": 0.8}


def test_stretched_words_SW1_the_real_case():
    from app.pace_math import stretched
    words = [{"w": "I'm", "s": 29.369, "e": 30.67}, {"w": "not", "s": 30.77, "e": 31.851},
             {"w": "gonna", "s": 32.312, "e": 33.553}, {"w": "lie,", "s": 35.455, "e": 35.655},
             {"w": "Inferencing.", "s": 40.0, "e": 41.0}, {"w": "scary,", "s": 42.0, "e": 42.44}]
    assert stretched(words, range(6)) == [0, 1, 2]           # a sentence the aligner lost lies under these
    assert stretched(words, [3, 4, 5]) == [] and stretched(words, []) == []
