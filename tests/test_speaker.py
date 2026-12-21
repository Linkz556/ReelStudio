"""Property tests for app/speaker.py (Reframe: follow whoever is talking): LT, SP, CP, SM.
No GPU, no video.

Run:  .venv/bin/python -m pytest -q tests/test_speaker.py
"""
from __future__ import annotations

from hypothesis import assume, given, strategies as st

from app.speaker import (camera_path, choose_speaker, crop_at, link_tracks, normalize_activity, pauses_from_words,
                         speaker_by_segment, speech_mask)

DT = 1 / 6                                            # reframe samples ~6x per second

coord = st.floats(0, 1, allow_nan=False)
face = st.fixed_dictionaries({"x": coord, "y": coord, "w": st.floats(0.01, 0.3)})
frames_st = st.lists(st.lists(face, max_size=4), max_size=40)


# --------------------------------------------------------------------------- link_tracks

@given(frames_st, st.floats(0.01, 0.3))
def test_link_tracks_LT1_to_LT3(frames, max_jump):
    ids = link_tracks(frames, max_jump)
    assert [len(r) for r in ids] == [len(f) for f in frames]                       # LT1
    assert all(len(r) == len(set(r)) for r in ids)                                  # LT2
    order = []
    for r in ids:
        for i in r:
            if i not in order:
                order.append(i)
    assert order == sorted(order) == list(range(len(order)))                        # LT3


@given(st.lists(st.tuples(coord, coord), min_size=1, max_size=3, unique=True), st.integers(2, 30))
def test_link_tracks_LT4_people_who_stay_put_keep_their_id(people, n):
    # people well apart (> 2 * max_jump) who don't move keep the same id in every sample
    assume(all(((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5 > 0.2
               for i, a in enumerate(people) for b in people[i + 1:]))
    frames = [[{"x": x, "y": y, "w": 0.05} for x, y in people] for _ in range(n)]
    ids = link_tracks(frames, 0.08)
    assert all(r == ids[0] for r in ids)                                            # LT4


# --------------------------------------------------------------------------- choose_speaker

@st.composite
def conversations(draw):
    n = draw(st.integers(1, 80))
    people = draw(st.integers(1, 3))
    times = [round(k * DT, 4) for k in range(n)]
    activity, fallback = [], []
    for _ in range(n):
        seen = draw(st.lists(st.integers(0, people - 1), max_size=people, unique=True))
        activity.append({p: draw(st.floats(0, 5)) for p in seen})
        fallback.append(draw(st.sampled_from(seen)) if seen else None)
    speech = draw(st.lists(st.booleans(), min_size=n, max_size=n))
    return times, activity, speech, fallback


pauses_st = st.lists(st.tuples(st.floats(0, 14), st.floats(0.05, 1.5)), max_size=12).map(
    lambda xs: sorted((a, a + d) for a, d in xs))


@given(conversations(), st.floats(0.3, 3.0), pauses_st)
def test_choose_speaker_SP1_to_SP3(conv, min_hold, pauses):
    times, activity, speech, fallback = conv
    out = choose_speaker(times, activity, speech, fallback, min_hold=min_hold, pauses=pauses)
    assert len(out) == len(times)                                                    # SP1
    seen = {p for a in activity for p in a} | {f for f in fallback if f is not None}
    assert all(p is None or p in seen for p in out)                                  # SP2
    for k, p in enumerate(out):                      # start / switch only onto someone in frame
        if p is not None and (k == 0 or out[k - 1] != p):
            assert p in activity[k]
    switch_times = [times[k] for k in range(1, len(out))
                    if out[k] is not None and out[k - 1] is not None and out[k] != out[k - 1]]
    assert all(b - a >= min_hold - 1e-9 for a, b in zip(switch_times, switch_times[1:]))  # SP3


@given(st.lists(st.one_of(st.none(), st.floats(0, 5)), min_size=1, max_size=60),
       st.lists(st.booleans(), min_size=60, max_size=60))
def test_choose_speaker_SP4_single_person(acts, speech):
    times = [k * DT for k in range(len(acts))]
    activity = [{} if a is None else {7: a} for a in acts]
    fallback = [None if a is None else 7 for a in acts]
    out = choose_speaker(times, activity, speech[:len(acts)], fallback)
    first = next((k for k, a in enumerate(acts) if a is not None), None)
    if first is None:
        assert out == [None] * len(acts)
    else:
        assert out[:first] == [None] * first and all(p == 7 for p in out[first:])   # SP4


@given(st.integers(2, 60), st.floats(0.1, 2.0), st.floats(1.31, 5.0))
def test_choose_speaker_SP5_dominant_talker_is_followed(n, listener, factor):
    times = [k * DT for k in range(n)]
    # person 1 (the talker) out-talks person 0 by `factor` everywhere; fallback says person 0
    activity = [{0: listener, 1: listener * factor + 0.06} for _ in range(n)]
    out = choose_speaker(times, activity, [True] * n, [0] * n)
    assert all(p == 1 for p in out)                                                  # SP5


def test_choose_speaker_follows_a_real_handover_and_ignores_a_blip():
    n = 60                                                    # 10 s at 6 samples/s
    times = [k * DT for k in range(n)]
    act = []
    for k in range(n):
        t = times[k]
        talker = 0 if t < 5 else 1                           # 0 talks, then 1 takes over at 5 s
        a = {0: 0.2, 1: 0.2}
        a[talker] = 2.5
        if 2.0 <= t < 2.4:                                    # 0.4 s "mm-hmm" from person 1
            a[1] = 3.0
        act.append(a)
    out = choose_speaker(times, act, [True] * n, [0] * n)
    assert out[0] == 0
    assert all(p == 0 for p, t in zip(out, times) if t < 4)   # the blip did not move the camera
    assert out[-1] == 1                                        # the real handover did
    assert sum(1 for a, b in zip(out, out[1:]) if a != b) == 1


# --------------------------------------------------------------------------- camera_path

@st.composite
def tracked(draw):
    frames = draw(st.lists(st.lists(face, max_size=3), min_size=1, max_size=40))
    ids = link_tracks(frames)
    pool = sorted({p for r in ids for p in r})
    spk = [draw(st.one_of(st.none(), st.sampled_from(pool))) if pool else None for _ in frames]
    samples = [{"t": k * DT, "faces": f} for k, f in enumerate(frames)]
    return samples, ids, spk


@given(tracked(), st.floats(0, 0.2), st.floats(0.01, 1.0))
def test_camera_path_CP1_to_CP4(data, deadzone, smooth):
    samples, ids, spk = data
    out = camera_path(samples, ids, spk, deadzone, smooth)
    assert len(out) == len(samples)                                                  # CP1
    assert all(0 <= p["x"] <= 1 and 0 <= p["y"] <= 1 for p in out)
    prev_on = None                       # speaker the camera was last on
    for k, (s, row, sp) in enumerate(zip(samples, ids, spk)):
        f = next((f for f, i in zip(s["faces"], row) if i == sp), None) if sp is not None else None
        if f is None:
            if k:                                                                    # CP4
                assert (out[k]["x"], out[k]["y"]) == (out[k - 1]["x"], out[k - 1]["y"])
            continue
        if sp != prev_on:                                                            # CP3
            assert (out[k]["x"], out[k]["y"]) == (round(f["x"], 4), round(f["y"], 4))
        else:                                                                        # CP2
            px, py = out[k - 1]["x"], out[k - 1]["y"]
            assert abs(out[k]["x"] - px) <= abs(f["x"] - px) * smooth + 2e-4
            assert abs(out[k]["y"] - py) <= abs(f["y"] - py) * smooth + 2e-4
        prev_on = sp


def test_camera_never_drifts_to_the_listener():
    # two people the same size; the talker (right) is chosen throughout; the listener's face
    # must never pull the camera, even in samples where the talker is not detected
    left, right = {"x": 0.40, "y": 0.5, "w": 0.058}, {"x": 0.63, "y": 0.5, "w": 0.055}
    frames = [[left, right] if k % 5 else [left] for k in range(30)]
    ids = link_tracks(frames)
    talker = ids[1][1]
    out = camera_path([{"t": k * DT, "faces": f} for k, f in enumerate(frames)], ids, [talker] * 30)
    assert all(abs(p["x"] - 0.63) < 1e-9 for p in out[1:])


# --------------------------------------------------------------------------- speech_mask

@given(st.lists(st.floats(0, 60), max_size=50).map(sorted),
       st.lists(st.tuples(st.floats(0, 60), st.floats(0, 3)), max_size=30), st.floats(0, 0.5))
def test_speech_mask_SM1_to_SM3(times, spans, pad):
    words = [{"s": s, "e": s + d} for s, d in spans]
    out = speech_mask(times, words, pad)
    assert len(out) == len(times)                                                    # SM1
    for t, m in zip(times, out):
        inside = any(w["s"] - pad <= t <= w["e"] + pad for w in words)
        assert m == (inside or not words)                                            # SM2, SM3


@given(st.floats(3.0, 6.0), st.floats(0.15, 0.6))
def test_choose_speaker_SP6_cut_lands_at_the_handover_pause(handover, gap):
    n = 72                                                    # 12 s
    times = [k * DT for k in range(n)]
    act = []
    for t in times:
        a = {0: 0.2, 1: 0.2}
        a[0 if t < handover else 1] = 2.5
        act.append(a)
    pause = (handover - gap, handover)                         # silence right before person 1 starts
    out = choose_speaker(times, act, [True] * n, [0] * n, pauses=[pause])
    first_1 = next(t for t, p in zip(times, out) if p == 1)
    assert abs(first_1 - (handover - 0.1)) <= DT + 1e-9        # SP6: at the pause, not 2 s late
    assert sum(1 for a, b in zip(out, out[1:]) if a != b) == 1


@given(st.lists(st.tuples(st.floats(0, 60), st.floats(0.01, 2)), max_size=40), st.floats(0.05, 1.0))
def test_pauses_from_words_PA1_to_PA3(spans, min_gap):
    words = [{"s": s, "e": s + d} for s, d in spans]
    ps = pauses_from_words(words, min_gap)
    assert all(a < b for a, b in ps) and all(p[1] <= q[0] for p, q in zip(ps, ps[1:]))   # PA1
    assert all(b - a >= min_gap - 1e-9 for a, b in ps)                                     # PA2
    assert not any(w["s"] < b - 1e-9 and w["e"] > a + 1e-9 for a, b in ps for w in words)  # PA3


# --------------------------------------------------------------------------- per-sentence speaker

@given(st.lists(st.dictionaries(st.integers(0, 3), st.floats(0, 50), max_size=4), max_size=60))
def test_normalize_activity_NA1_to_NA3(activity):
    z = normalize_activity(activity)
    assert [set(a) for a in z] == [set(a) for a in activity]                         # NA1
    for p in {p for a in activity for p in a}:
        vs = [a[p] for a in z if p in a]
        raw = [a[p] for a in activity if p in a]
        if len(vs) >= 2:
            assert abs(sum(vs) / len(vs)) < 1e-6                                     # NA2
        for (r1, v1), (r2, v2) in zip(zip(raw, vs), zip(raw[1:], vs[1:])):
            if r1 < r2:
                assert v1 <= v2 + 1e-9                                               # NA3


@st.composite
def sentence_clips(draw):
    n = draw(st.integers(1, 90))
    times = [round(k * DT, 4) for k in range(n)]
    people = draw(st.integers(1, 3))
    activity = []
    for _ in range(n):
        seen = draw(st.lists(st.integers(0, people - 1), max_size=people, unique=True))
        activity.append({p: draw(st.floats(0, 10)) for p in seen})
    cuts = sorted(draw(st.lists(st.floats(0, n * DT), max_size=10)))
    segs, t = [], 0.0
    for c in cuts:
        if c - t > 0.05:
            segs.append({"start": t, "end": c - 0.02})
        t = c
    fallback = [min(a) if a else None for a in activity]
    return times, activity, segs, fallback


@given(sentence_clips(), st.floats(0.3, 2.0))
def test_speaker_by_segment_SS1_SS2_SS3_SS5(clip, min_len):
    times, activity, segs, fallback = clip
    lead = 0.1
    out = speaker_by_segment(times, activity, segs, fallback, min_len=min_len, lead=lead)
    assert len(out) == len(times)                                                    # SS1
    join_gap = 0.5
    # each long sentence's turn may start early at the short sentences chained right before it
    turns = []
    for i, g in enumerate(segs):
        if g["end"] - g["start"] < min_len:
            continue
        start, j = g["start"], i - 1
        while j >= 0 and segs[j]["end"] - segs[j]["start"] < min_len and start - segs[j]["end"] <= join_gap:
            start, j = segs[j]["start"], j - 1
        turns.append((start - lead, g["end"]))
    for k in range(1, len(out)):
        if out[k - 1] is not None and out[k] != out[k - 1]:
            t = times[k]
            assert any(a <= t <= b for a, b in turns), f"change at {t} outside a turn"   # SS2, SS3, SS7
            assert out[k] in activity[k]                                             # SS5


@given(st.lists(st.one_of(st.none(), st.floats(0, 5)), min_size=1, max_size=60))
def test_speaker_by_segment_SS4_single_person(acts):
    times = [k * DT for k in range(len(acts))]
    activity = [{} if a is None else {4: a} for a in acts]
    segs = [{"start": 0.0, "end": times[-1]}]
    out = speaker_by_segment(times, activity, segs, [None if a is None else 4 for a in acts])
    first = next((k for k, a in enumerate(acts) if a is not None), None)
    if first is None:
        assert out == [None] * len(acts)
    else:
        assert out[:first] == [None] * first and all(p == 4 for p in out[first:])   # SS4


def test_speaker_by_segment_follows_turns_and_ignores_interjections():
    # left (0) talks 0-6 s, right (1) says "mm-hmm" at 3 s (0.5 s), right talks 6.2-12 s;
    # right's face always moves more (beard) - normalisation must still find the turns
    times = [k * DT for k in range(72)]
    segs = [{"start": 0.0, "end": 2.9}, {"start": 3.0, "end": 3.5}, {"start": 3.6, "end": 6.0},
            {"start": 6.2, "end": 12.0}]
    act = []
    for t in times:
        left_talks = t < 6.1 and not (3.0 <= t <= 3.5)
        act.append({0: 1.0 if left_talks else 0.2, 1: 2.0 if (t >= 6.2 or 3.0 <= t <= 3.5) else 1.4})
    out = speaker_by_segment(times, act, segs, [1] * 72)
    assert all(p == 0 for p, t in zip(out, times) if t < 6.0)       # the "mm-hmm" did not cut
    assert all(p == 1 for p, t in zip(out, times) if t >= 6.2)
    first_right = next(t for p, t in zip(out, times) if p == 1)
    assert 6.0 <= first_right <= 6.2                                 # cut at the turn, not later


def test_speaker_by_segment_SS6_no_flash_cut_at_the_start():
    # person 1 talks 0.2-5 s, person 0 talks 5.2-10 s; fallback (largest face) says person 0
    times = [k * DT for k in range(60)]
    act = [{0: 0.2, 1: 2.0} if t < 5.1 else {0: 2.0, 1: 0.2} for t in times]
    segs = [{"start": 0.2, "end": 4.9}, {"start": 5.2, "end": 9.8}]
    out = speaker_by_segment(times, act, segs, [0] * 60)
    assert all(p == 1 for p, t in zip(out, times) if t < 5.0)                      # SS6: no flash of 0
    assert out[-1] == 0


def test_speaker_by_segment_SS7_short_opener_starts_the_turn():
    """Regression (clip 2, 42.1 s): "Exactly." (0.5 s) then "So different models..." - cut at "Exactly"."""
    times = [k * DT for k in range(84)]                       # 14 s
    segs = [{"start": 0.2, "end": 6.9}, {"start": 7.1, "end": 7.6}, {"start": 7.7, "end": 13.5}]
    act = [{0: 0.2, 1: 2.0} if t < 7.0 else {0: 2.0, 1: 0.2} for t in times]
    out = speaker_by_segment(times, act, segs, [1] * 84)
    first_0 = next(t for p, t in zip(out, times) if p == 0)
    assert 7.0 - 1e-9 <= first_0 <= 7.1 + DT                  # at "Exactly", not 0.6 s later


xs_st = st.lists(st.tuples(st.floats(0, 1), st.floats(0, 1), st.one_of(st.none(), st.integers(0, 2))),
                 min_size=1, max_size=20)


@given(xs_st, st.floats(-1, 5))
def test_crop_at_HC1_to_HC3(rows, t):
    ts = [k * DT for k in range(len(rows))]
    xs, ys, sp = [r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows]
    x, y = crop_at(ts, xs, ys, sp, t)
    if t < ts[0]:
        assert (x, y) == (xs[0], ys[0])                                               # HC3
        return
    if t >= ts[-1]:
        assert (x, y) == (xs[-1], ys[-1])
        return
    i = max(k for k in range(len(ts)) if ts[k] <= t)
    j = i + 1
    if sp[i] != sp[j]:
        assert (x, y) == (xs[i], ys[i])                                               # HC1: a cut
    else:
        f = (t - ts[i]) / (ts[j] - ts[i])
        assert abs(x - (xs[i] + (xs[j] - xs[i]) * f)) < 1e-9                         # HC2
        assert abs(y - (ys[i] + (ys[j] - ys[i]) * f)) < 1e-9


def test_crop_at_cuts_between_two_people_without_a_whip_pan():
    ts, xs, ys, sp = [0.0, DT, 2 * DT], [0.63, 0.63, 0.40], [0.5] * 3, [1, 1, 0]
    seen = {round(crop_at(ts, xs, ys, sp, k / 30)[0], 4) for k in range(0, 11)}     # 30 fps frames
    assert seen <= {0.63, 0.40}                                                       # nothing in between


# --------------------------------------------------------------------------- voices -> faces (2026-12-17)
# A listener who nods or turns their head moved the camera; now the voice decides (TV, MV, SS8).

from itertools import permutations as _perms

from hypothesis import settings

from app.speaker import match_voices, speaker_by_segment as _sbs, tidy_voices, voice_face_scores

_lab_s = st.lists(st.one_of(st.none(), st.integers(0, 5)), max_size=30)


@settings(max_examples=300)
@given(_lab_s, st.integers(1, 4))
def test_tidy_voices(labels, k):
    out = tidy_voices(labels, k)
    assert len(out) == len(labels)                                                  # TV1
    firsts = []
    for v in out:
        if v is not None and v not in firsts:
            firsts.append(v)
    assert firsts == list(range(len(firsts)))                                       # TV2
    for v in firsts:
        assert out.count(v) >= k                                                    # TV3
    for i in range(len(labels)):
        for j in range(len(labels)):
            if out[i] is not None and out[j] is not None:
                assert (out[i] == out[j]) == (labels[i] == labels[j])               # TV4


_score_s = st.dictionaries(st.integers(0, 3), st.floats(-3, 3, allow_nan=False), max_size=4)


@settings(max_examples=300)
@given(st.lists(st.tuples(st.one_of(st.none(), st.integers(0, 2)), _score_s), max_size=25),
       st.sampled_from([0.0, 0.5]))
def test_match_voices(rows, share):
    voice = [r[0] for r in rows]
    scores = [r[1] for r in rows]
    m = match_voices(voice, scores, share)
    sc = voice_face_scores(voice, scores, share)
    assert len(set(m.values())) == len(m)                                           # MV1
    for v, p in m.items():
        assert (v, p) in sc and sc[(v, p)] > 0                                      # MV2, MV5
    total = sum(sc[(v, p)] for v, p in m.items())
    vs = sorted({v for v, _ in sc})
    ps = sorted({p for _, p in sc})
    for perm in _perms(ps + [None] * len(vs), len(vs)):                             # MV3
        if len({p for p in perm if p is not None}) < sum(p is not None for p in perm):
            continue
        pairs = [(v, p) for v, p in zip(vs, perm) if p is not None]
        if all(sc.get(pr, 0) > 0 for pr in pairs):
            assert sum(sc[pr] for pr in pairs) <= total + 1e-9


@settings(max_examples=200)
@given(st.lists(st.tuples(st.integers(0, 1), st.floats(-3, 3, allow_nan=False),
                          st.floats(-3, 3, allow_nan=False), st.floats(-5, 5, allow_nan=False)),
                min_size=1, max_size=20))
def test_voice_face_scores(rows):
    voice = [r[0] for r in rows]
    a = voice_face_scores(voice, [{0: r[1], 1: r[2]} for r in rows])
    for v in set(voice):
        if len(set(voice)) == 1:
            assert abs(a[(v, 0)] + a[(v, 1)]) < 1e-9                                # VS2
    shifted = voice_face_scores(voice, [{0: r[1] + r[3], 1: r[2] + r[3]} for r in rows])
    assert a.keys() == shifted.keys() and all(abs(a[k] - shifted[k]) < 1e-6 for k in a)   # VS3


@given(st.integers(1, 3), st.integers(10, 40))
def test_dominant_voice_still_matched(n_other, n_main):
    """MV4: the main talker talks 80%+ of the clip - their own average - and is still found."""
    voice = [0] * n_main + [1] * n_other
    scores = [{0: -0.09, 1: -0.11}] * n_main + [{0: -0.17, 1: 0.94}] * n_other
    assert match_voices(voice, scores) == {0: 0, 1: 1}


@given(st.integers(2, 8), st.integers(2, 8))
def test_match_voices_clear_case(n0, n1):
    """MV4: each voice's own face is the only one whose mouth moves while it talks."""
    voice = [0] * n0 + [1] * n1
    scores = [{0: 1.0, 1: -1.0}] * n0 + [{0: -1.0, 1: 1.0}] * n1
    assert match_voices(voice, scores) == {0: 0, 1: 1}


def test_head_shaking_listener_cannot_steal_the_camera():
    """SS8: person 1's head moves (high 'mouth' activity) while person 0 talks; the voice wins."""
    times = [i / 6 for i in range(6 * 20)]
    activity = [{0: 0.2, 1: 1.5} for _ in times]          # the listener moves MORE all along
    segments = [{"start": 0.0, "end": 9.5}, {"start": 10.0, "end": 19.5}]
    fallback = [1] * len(times)
    out = _sbs(times, activity, segments, fallback, assigned=[0, 0])
    assert all(p == 0 for t, p in zip(times, out) if t >= 0.0)
    out2 = _sbs(times, activity, segments, fallback, assigned=[None, None])   # no voice: no cut
    assert len(set(out2)) == 1


from app.speaker import normalize_by_silence  # noqa: E402

_act_s = st.lists(st.tuples(st.dictionaries(st.integers(0, 2), st.floats(0, 5, allow_nan=False), max_size=3),
                            st.booleans()), max_size=40)


@settings(max_examples=300)
@given(_act_s, st.floats(-3, 3, allow_nan=False))
def test_normalize_by_silence(rows, c):
    act = [r[0] for r in rows]
    sp = [r[1] for r in rows]
    z = normalize_by_silence(act, sp)
    assert [set(a) for a in z] == [set(a) for a in act]                             # NS1
    for p in {p for a in act for p in a}:
        quiet = [zz[p] for zz, a, s in zip(z, act, sp) if not s and p in a]
        if len(quiet) >= 5:
            assert abs(sum(quiet) / len(quiet)) < 1e-6                               # NS2
            vals = [(a[p], zz[p]) for a, zz in zip(act, z) if p in a]
            for (a1, z1), (a2, z2) in zip(vals, vals[1:]):
                if a1 < a2 - 1e-9:
                    assert z1 <= z2 + 1e-9                                          # NS3
            shifted = [{q: v + (c if q == p else 0) for q, v in a.items()} for a in act]
            z2 = normalize_by_silence(shifted, sp)
            assert all(abs(z2[k][p] - z[k][p]) < 1e-6 for k in range(len(act)) if p in act[k])   # NS4


def test_silence_baseline_finds_the_only_talker():
    """One voice talks the whole clip; the listener's face moves a lot all the time (nodding).
    Against their silent motion the talker rises when there is speech, the listener does not."""
    times = [i / 6 for i in range(6 * 30)]
    speech = [(int(t) % 5) != 4 for t in times]              # 1 s silence every 5 s
    act = [{0: (1.0 if s else 0.3), 1: 2.0} for s in speech]   # 0 talks, 1 nods constantly
    segs = [{"start": a, "end": a + 3.9} for a in range(0, 30, 5)]
    from app.speaker import sentence_scores
    sc = sentence_scores(times, act, segs, speech)
    assert match_voices([0] * len(segs), sc) == {0: 0}


# --------------------------------------------------------------------------- more than two people (2026-12-20)
# match_voices tried every assignment (5+ faces: millions); it now solves the same problem with
# the Hungarian method. MV-H: the old search, kept here word for word, is the oracle.

import pytest  # noqa: E402

def _match_voices_by_trying_everything(voice, seg_scores, min_share=0.5):
    sc = voice_face_scores(voice, seg_scores, min_share)
    voices = sorted({v for v, _ in sc})
    people = sorted({p for _, p in sc})
    if not voices:
        return {}
    best_total, best = 0.0, {}
    for perm in set(_perms(people + [None] * len(voices), len(voices))):
        total, pairs = 0.0, {}
        for v, p in zip(voices, perm):
            if p is None:
                continue
            x = sc.get((v, p))
            if x is None or x <= 0:
                break
            total += x
            pairs[v] = p
        else:
            if total > best_total + 1e-12 or (abs(total - best_total) <= 1e-12 and best and
                                              sorted(pairs.items()) < sorted(best.items())):
                best_total, best = total, pairs
    return best


# quarter steps: equal totals (ties) are common, so the tie-break is tested as well
_tie_scores = st.dictionaries(st.integers(0, 4), st.integers(-8, 8).map(lambda k: k / 4), max_size=5)
_any_scores = st.dictionaries(st.integers(0, 4), st.floats(-3, 3, allow_nan=False), max_size=5)


@settings(max_examples=500, deadline=None)
@given(st.lists(st.tuples(st.one_of(st.none(), st.integers(0, 3)), st.one_of(_tie_scores, _any_scores)), max_size=20),
       st.sampled_from([0.0, 0.5]))
def test_MV_H_the_hungarian_match_is_the_brute_force_match(rows, share):
    voice, scores = [r[0] for r in rows], [r[1] for r in rows]
    assert match_voices(voice, scores, share) == _match_voices_by_trying_everything(voice, scores, share)


def test_MV6_equal_totals_give_the_first_assignment():
    voice = [0, 0, 1, 1]
    same = [{0: 1.0, 1: 1.0, 2: -2.0}] * 4                 # both voices fit persons 0 and 1 equally well
    assert match_voices(voice, same) == _match_voices_by_trying_everything(voice, same)


def test_ten_people_round_a_table_are_matched_at_once():
    """Four voices among ten faces: trying everything would be 14 * 13 * 12 * 11 assignments per
    call and far worse with more voices; each voice still gets the face that moves with it."""
    import time as _time
    people, owners = range(10), {0: 7, 1: 2, 2: 9, 3: 4}
    voice = [v for v in owners for _ in range(5)]
    scores = [{p: (1.0 if p == owners[v] else -0.1) for p in people} for v in voice]
    t0 = _time.perf_counter()
    assert match_voices(voice, scores) == owners
    assert _time.perf_counter() - t0 < 1.0
    voice12 = [v for v in range(8) for _ in range(3)]       # 8 voices, 12 faces: brute force is ~10^10 assignments
    scores12 = [{p: (1.0 if p == v + 2 else 0.0) for p in range(12)} for v in voice12]
    assert match_voices(voice12, scores12) == {v: v + 2 for v in range(8)}


# 360 footage: x is the yaw as a fraction of the full turn and wraps (LT5, CP5, HC4)

@given(frames_st, st.floats(0.01, 0.3))
def test_link_tracks_LT1_to_LT3_on_a_circle(frames, max_jump):
    ids = link_tracks(frames, max_jump, wrap=True)
    assert [len(r) for r in ids] == [len(f) for f in frames]                        # LT1
    seen = []
    for row in ids:
        assert len(set(row)) == len(row)                                            # LT2
        for i in row:
            if i not in seen:
                seen.append(i)
    assert seen == list(range(len(seen)))                                           # LT3


@given(st.integers(1, 5), st.integers(2, 25), st.floats(0, 1, exclude_max=True), st.randoms(use_true_random=False))
def test_link_tracks_LT5_a_face_crossing_the_seam_keeps_its_id(k, n, start, rnd):
    """k people evenly round the camera, each jittering by less than the jump - wherever the seam is."""
    frames = [[{"x": (start + p / k + rnd.uniform(-0.01, 0.01)) % 1.0, "y": 0.5 + rnd.uniform(-0.01, 0.01), "w": 0.03}
               for p in range(k)] for _ in range(n)]
    ids = link_tracks(frames, 0.03, wrap=True)
    assert all(row == list(range(k)) for row in ids)                                # LT5 (LT4 on a circle)
    if k == 1 and min(f[0]["x"] for f in frames) < 0.02 and max(f[0]["x"] for f in frames) > 0.98:
        assert len({i for row in link_tracks(frames, 0.03) for i in row}) > 1       # a line would split them


def _short(a: float, b: float) -> float:
    return (b - a + 0.5) % 1.0 - 0.5


@settings(max_examples=200)
@given(st.lists(st.tuples(st.floats(0, 1, exclude_max=True), st.floats(0.2, 0.8), st.booleans(), st.integers(0, 1)),
                min_size=1, max_size=40), st.floats(0, 0.05), st.floats(0.05, 1.0))
def test_camera_path_CP5_takes_the_short_way_round(rows, deadzone, smooth):
    """Two tracks; per sample the speaker's face position, whether it is visible, and who speaks."""
    samples = [{"t": k / 6, "faces": [{"x": x, "y": y, "w": 0.05}] if vis else []} for k, (x, y, vis, _) in enumerate(rows)]
    ids = [[spk] if vis else [] for (_, _, vis, spk) in rows]
    speaker = [r[3] for r in rows]
    out = camera_path(samples, ids, speaker, deadzone, smooth, wrap=True)
    assert len(out) == len(samples) and all(0 <= p["x"] < 1 and 0 <= p["y"] <= 1 for p in out)   # CP1
    prev = None
    for k, (p, (x, y, vis, spk)) in enumerate(zip(out, rows)):
        if prev is not None and not vis:
            assert p["x"] == prev["x"] and p["y"] == prev["y"]                      # CP4
        elif prev is not None and prev["speaker"] == spk and p["speaker"] == spk:
            step, gap = _short(prev["x"], p["x"]), _short(prev["x"], x)
            assert abs(step) <= abs(gap) * smooth + 1.01e-4                         # CP2 / SP6: along the short way
            assert abs(step) <= 0.5 * smooth + 1.01e-4                              # never more than half a turn
            if abs(step) > 1.01e-4:
                assert step * gap > 0                                               # and towards the face
        elif vis and p["speaker"] == spk:
            assert abs(_short(p["x"], x)) <= 0.5e-4 + 1e-12 and abs(p["y"] - y) <= 0.5e-4 + 1e-12   # CP3: a cut
        prev = p


def test_camera_path_CP5_example_across_the_seam():
    frames = [[{"x": 0.98, "y": 0.5, "w": 0.05}]] + [[{"x": 0.03, "y": 0.5, "w": 0.05}]] * 40
    samples = [{"t": k / 6, "faces": f} for k, f in enumerate(frames)]
    xs = [p["x"] for p in camera_path(samples, link_tracks(frames, wrap=True), [0] * 41, wrap=True)]
    assert all(x >= 0.98 or x <= 0.03 for x in xs)                      # through 0, not through 0.5
    assert xs[1] > 0.98 and abs(_short(xs[-1], 0.03)) <= 0.04 + 1e-4    # and it settles within the dead-zone of the face
    flat = [p["x"] for p in camera_path(samples, [[0]] * 41, [0] * 41)]
    assert any(0.1 < x < 0.9 for x in flat)                 # what a line does: pans back across the whole picture


@given(st.lists(st.tuples(st.floats(0.01, 1), st.floats(0, 1, exclude_max=True), st.floats(0, 1), st.integers(0, 1)),
                min_size=1, max_size=12), st.floats(-1, 14))
def test_crop_at_HC4_on_a_circle(rows, t):
    ts, acc = [], 0.0
    for dt, *_ in rows:
        acc += dt
        ts.append(acc)
    xs, ys, sp = [r[1] for r in rows], [r[2] for r in rows], [r[3] for r in rows]
    x, y = crop_at(ts, xs, ys, sp, t, wrap=True)
    assert 0 <= x < 1 or x == pytest.approx(1.0)
    if t < ts[0] or t >= ts[-1]:
        assert (x, y) == ((xs[0], ys[0]) if t < ts[0] else (xs[-1], ys[-1]))        # HC3
        return
    i = max(k for k in range(len(ts)) if ts[k] <= t)
    if sp[i] != sp[i + 1]:
        assert (x, y) == (xs[i], ys[i])                                             # HC1
    else:
        f = (t - ts[i]) / (ts[i + 1] - ts[i])
        gap = _short(xs[i], xs[i + 1])
        assert abs(_short(xs[i], x) - gap * f) < 1e-9                               # HC4: on the short arc
        assert y == pytest.approx(ys[i] + (ys[i + 1] - ys[i]) * f)
    assert crop_at(ts, xs, ys, sp, t) == crop_at(ts, xs, ys, sp, t, wrap=False)     # the default is the flat rule


def test_crop_at_HC4_example():
    assert crop_at([0, 1], [0.98, 0.02], [0.5, 0.5], [0, 0], 0.5, wrap=True)[0] == pytest.approx(0.0, abs=1e-9) \
        or crop_at([0, 1], [0.98, 0.02], [0.5, 0.5], [0, 0], 0.5, wrap=True)[0] == pytest.approx(1.0, abs=1e-9)
    assert crop_at([0, 1], [0.98, 0.02], [0.5, 0.5], [0, 0], 0.5)[0] == pytest.approx(0.5)


@given(st.integers(2, 5), st.integers(5, 60), st.floats(-3, 3), st.integers(0, 2 ** 31))
def test_link_tracks_LT5_a_handheld_camera_turning_keeps_every_identity(k, n, turn, seed):
    """No stabilisation: when the hand turns the camera, EVERY face drifts round the circle together
    (here up to 3 degrees a sample = 18 degrees a second), on top of each person's own small moves."""
    import random
    rnd = random.Random(seed)
    frames, at = [], rnd.uniform(0, 360)
    for _ in range(n):
        at += turn + rnd.uniform(-0.5, 0.5)
        frames.append([{"x": ((at + 360 * p / k + rnd.uniform(-1.5, 1.5)) % 360) / 360, "y": 0.45 + rnd.uniform(-0.005, 0.005),
                        "w": 0.03} for p in range(k)])
    assert link_tracks(frames, 12 / 360, wrap=True) == [list(range(k))] * n
