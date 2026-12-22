"""Who talks on 360 footage is asked of the RECORDING; a clip is handed its part (app/links360.py,
the 360 half of app/steps/reframe.py). The invariants, on made-up recordings:

  - nothing is measured, linked or smoothed across the jump from one piece to the next
  - what a clip gets is a restriction of what the recording has: its samples, its answers
  - a clip that IS the recording gets the recording's answers
  - adding a piece to a clip (a piece of pure silence too) changes nothing for the other pieces
"""
from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from app import links360, reel360
from app.speaker import SILENT

RATE = Fraction(30000, 1001)


@st.composite
def pieces_st(draw, most: int = 5, longest: int = 400):
    """Sorted pieces that do not touch, as Find Clips makes them."""
    out, at = [], draw(st.integers(0, 300))
    for _ in range(draw(st.integers(1, most))):
        n = draw(st.integers(1, longest))
        out.append([at, at + n])
        at += n + draw(st.integers(1, 500))
    return out


# --------------------------------------------------------------------------- SF: which frames are looked at

@given(pieces_st(), st.integers(1, 9))
def test_sample_frames_SF1_to_SF3(pieces, every):
    where = links360.sample_frames(pieces, every)
    total = reel360.clip_frames(pieces)
    assert len(where) == len(reel360.samples(total, every))                              # SF1
    assert [f for f, _ in where] == [reel360.to_master(pieces, j * every) for j in range(len(where))]   # SF2
    assert all(pieces[k][0] <= f < pieces[k][1] for f, k in where)                       # SF3
    assert [k for _, k in where] == sorted(k for _, k in where)
    phases = reel360.sample_phases(pieces, every)                                        # what ffmpeg is told (SM1)
    assert all((f - pieces[k][0] + phases[k]) % every == 0 for f, k in where)


# --------------------------------------------------------------------------- CL: the samples of a clip

@given(st.integers(1, 3000), st.integers(1, 9), pieces_st(), st.booleans())
def test_clip_samples_CL1_to_CL4(n, every, pieces, with_starts):
    frames = list(range(0, n, every))                                                    # the recording's samples
    starts = [a / 30 for a, _ in reel360.out_plan(pieces, RATE, 30)] if with_starts else None
    got = links360.clip_samples(frames, pieces, RATE, starts)
    inside = [(j, k) for k, (fs, fe) in enumerate(pieces) for j, f in enumerate(frames) if fs <= f < fe]
    assert [(j, k) for j, k, _ in got] == inside                                         # CL1: those and only those
    ts = [t for _, _, t in got]
    assert all(a < b for a, b in zip(ts, ts[1:]))                                        # CL2
    before, first = 0, set()
    for k, (fs, fe) in enumerate(pieces):
        mine = [(j, t) for j, kk, t in got if kk == k]
        if mine:
            first.add(mine[0][0])
            at_start = float(before / RATE)
            assert mine[0][1] == (min(at_start, starts[k]) if starts else at_start)      # CL3: at the piece's first frame
            if starts:
                assert mine[0][1] <= starts[k]         # ... never later than the reel shows that frame (no flash of the old view)
            for j, t in mine[1:]:
                assert t == float((before + frames[j] - fs) / RATE)
        before += fe - fs
    without = [p for p in pieces if any(p[0] <= f < p[1] for f in frames)]               # CL4
    assert len(links360.clip_samples(frames, without, RATE)) == len(got)


@given(pieces_st(), st.integers(1, 9))
def test_clip_samples_of_the_recording_itself_are_all_of_its_samples(pieces, every):
    """A project that is its own recording: looked at piece by piece (sample_frames), handed
    back whole and in order."""
    where = links360.sample_frames(pieces, every)
    got = links360.clip_samples([f for f, _ in where], pieces, RATE)
    assert [(j, k) for j, k, _ in got] == [(j, k) for j, (_, k) in enumerate(where)]


@given(st.integers(200, 3000), pieces_st(), st.data())
def test_clip_samples_adding_a_piece_changes_nothing_inside_the_others(n, pieces, data):
    assume(len(pieces) > 1)
    frames = list(range(0, n, 5))
    drop = data.draw(st.integers(0, len(pieces) - 1))
    fewer = pieces[:drop] + pieces[drop + 1:]
    a = {k: [(j, round(t - min(tt for _, kk, tt in links360.clip_samples(frames, pieces, RATE) if kk == k), 9))
             for j, kk, t in links360.clip_samples(frames, pieces, RATE) if kk == k] for k in range(len(pieces))}
    b = links360.clip_samples(frames, fewer, RATE)
    for k2, piece in enumerate(fewer):
        k = pieces.index(piece)
        mine = [(j, t) for j, kk, t in b if kk == k2]
        t0 = min((t for _, t in mine), default=0.0)
        assert [(j, round(t - t0, 9)) for j, t in mine] == a[k]      # the same samples, the same spacing: only shifted


# --------------------------------------------------------------------------- ST: what is heard in a sample

_words = st.lists(st.tuples(st.floats(0, 1), st.floats(0.01, 0.4)), max_size=5)


@st.composite
def transcript_st(draw, most: int = 8):
    """Sentences one after the other, each with words inside it, and a voice (or None) each."""
    out, voices, at = [], [], 0.0
    for _ in range(draw(st.integers(0, most))):
        at += draw(st.floats(0.0, 3.0))
        length = draw(st.floats(0.2, 5.0))
        words = [{"s": at + a * length * 0.5, "e": min(at + a * length * 0.5 + d, at + length)} for a, d in draw(_words)]
        out.append({"start": at, "end": at + length, "words": words})
        voices.append(draw(st.one_of(st.none(), st.integers(0, 2))))
        at += length + 0.01
    return out, voices


@given(transcript_st(), st.integers(0, 200))
def test_sample_states_ST1_ST2(tv, n):
    sentences, voices = tv
    times = [k / 6 for k in range(n)]
    states = links360.sample_states(times, sentences, voices)
    assert len(states) == n
    for t, (state, sentence) in zip(times, states):
        holding = [i for i, g in enumerate(sentences) if g["start"] <= t <= g["end"]]
        if holding:
            assert (state, sentence) == (voices[holding[-1]], holding[-1])               # ST1
        else:
            near = any(w["s"] - links360.PAD <= t <= w["e"] + links360.PAD for g in sentences for w in g["words"])
            assert sentence is None and state == (None if near else SILENT)              # ST2


@given(transcript_st(), st.integers(1, 200))
def test_sample_states_ST3_a_sentence_far_away_changes_nothing_here(tv, n):
    sentences, voices = tv
    times = [k / 6 for k in range(n)]
    before = links360.sample_states(times, sentences, voices)
    far = times[-1] + 10.0
    more = sentences + [{"start": far, "end": far + 3, "words": [{"s": far, "e": far + 3}]}]
    assert links360.sample_states(times, more, voices + [1]) == before


# --------------------------------------------------------------------------- a made-up recording

def recording(seed: int, minutes: float = 3.0, talkers=(0, 1), bystander: bool = True):
    """Three tracks standing still: person 0 and 1 take turns talking (their mouths move while
    they do), person 2 says nothing and is never measured (always in profile) when `bystander`.
    Returns (samples, sentences, voices): samples every 5th frame with "frame", "piece", "t"."""
    rng = np.random.default_rng(seed)
    n = int(minutes * 60 * 6)
    sentences, voices, t = [], [], 1.0
    while t < n / 6 - 6:
        length = float(rng.uniform(2.0, 5.0))
        sentences.append({"id": len(sentences), "start": round(t, 3), "end": round(t + length, 3),
                          "words": [{"s": round(t, 3), "e": round(t + length, 3)}]})
        voices.append(int(talkers[len(sentences) % len(talkers)]))
        t += length + float(rng.uniform(0.3, 2.0))
    samples = []
    for k in range(n):
        at = k / 6
        said = next((v for g, v in zip(sentences, voices) if g["start"] <= at <= g["end"]), None)
        faces = [{"p": p, "yaw": 60.0 + 100 * p, "pitch": 5.0, "ang_w": 12.0, "x": (60.0 + 100 * p) / 360, "y": 0.47, "w": 12 / 360,
                  "m": round(float(rng.gamma(2.0, 0.25 if said != p else 0.7)), 4), "b": round(float(rng.gamma(2.0, 1.0)), 4)}
                 for p in (0, 1)]
        if bystander:
            faces.append({"p": 2, "yaw": 300.0, "pitch": 5.0, "ang_w": 9.0, "x": 300 / 360, "y": 0.47, "w": 9 / 360, "m": None, "b": None})
        samples.append({"frame": 5 * k, "piece": 0, "turned": 0.0, "t": round(float(5 * k / RATE), 3), "faces": faces})
    for g in sentences:                                   # the transcript is on the camera's clock too
        for key in ("start", "end"):
            g[key] = round(g[key] * 30 / float(RATE), 3)
        g["words"] = [{"s": g["start"], "e": g["end"]}]
    return samples, sentences, voices


@given(st.integers(0, 50))
@settings(max_examples=10, deadline=None)
def test_links_LK1_LK2_everybody_measured_each_voice_gets_its_face(seed):
    samples, sentences, voices = recording(seed, bystander=False)
    answer = links360.links(samples, sentences, voices)
    assert len(answer["sentences"]) == len(sentences)                                    # LK1
    assert all(a["person"] == v and a["wide"] == [] for a, v in zip(answer["sentences"], voices))
    assert all(answer["by"][key] == "mouth" for key in answer["scores"])                 # a mouth that can be seen decides


@given(st.integers(0, 50))
@settings(max_examples=10, deadline=None)
def test_links_LK2_somebody_nothing_is_known_about_makes_every_sentence_wide(seed):
    """The bystander is in the picture and was never measured: he could be the one talking, so
    nobody is singled out - and the wide shot holds the people who MAY be talking: the voice's
    most likely face and the bystander, never the one who answers to the other voice."""
    samples, sentences, voices = recording(seed, bystander=True)
    answer = links360.links(samples, sentences, voices)
    for a, v in zip(answer["sentences"], voices):
        assert a["person"] is None and a["voice"] == v
        assert set(a["wide"]) == {v, 2} and a["wide"][0] == v


@given(st.integers(0, 50), st.data())
@settings(max_examples=10, deadline=None)
def test_links_LK3_a_clip_gets_the_recordings_answers_whatever_else_is_in_it(seed, data):
    from app.steps import reframe
    samples, sentences, voices = recording(seed, bystander=False)
    answer = links360.links(samples, sentences, voices)
    n = samples[-1]["frame"]
    pieces = data.draw(pieces_st(4, 300).filter(lambda ps: ps[-1][1] <= n))
    inside = [i for i, g in enumerate(sentences) if any(fs / RATE <= g["start"] and g["end"] <= fe / RATE for fs, fe in pieces)]
    mine, shown = reframe.clip_of(samples, answer, inside, pieces, RATE)
    assert [a["person"] for a in shown] == [answer["sentences"][i]["person"] for i in inside]    # a restriction
    frames = {s["frame"] for s in mine}
    assert frames == {s["frame"] for s in samples if any(fs <= s["frame"] < fe for fs, fe in pieces)}
    # one more piece - of pure silence - changes no answer and no sample of the other pieces
    gaps = [(a["end"], b["start"]) for a, b in zip(sentences, sentences[1:]) if b["start"] - a["end"] > 0.5]
    quiet = [[int(a * RATE) + 3, int(b * RATE) - 3] for a, b in gaps]
    quiet = [q for q in quiet if q[1] > q[0] and all(q[1] <= fs or fe <= q[0] for fs, fe in pieces)]
    if quiet:
        more = sorted(pieces + [quiet[0]])
        mine2, shown2 = reframe.clip_of(samples, answer, inside, more, RATE)
        assert shown2 == shown
        keep = [s for s in mine2 if s["piece"] != more.index(quiet[0])]
        assert [(s["frame"], s["faces"]) for s in keep] == [(s["frame"], s["faces"]) for s in mine]


def test_links_LK4_one_person_at_a_time_needs_no_voices():
    samples = [{"t": k / 6, "faces": [{"p": 3 if k < 30 else 4, "m": None, "b": None}]} for k in range(60)]
    sentences = [{"start": 1.0, "end": 3.0, "words": []}, {"start": 6.0, "end": 9.0, "words": []}, {"start": 20.0, "end": 21.0, "words": []}]
    answer = links360.links(samples, sentences, None)
    assert [a["person"] for a in answer["sentences"]] == [3, 4, None]
    assert all(a["wide"] == [] for a in answer["sentences"])


def test_links_too_little_to_go_by_is_wide_not_a_guess():
    """Forty seconds of one voice: no score at all (too few sentences, nothing to contrast with)."""
    samples, sentences, voices = recording(1, minutes=0.3, bystander=False)
    answer = links360.links(samples, sentences, voices)
    assert answer["scores"] == {} and all(a["person"] is None and a["wide"] for a in answer["sentences"])


# --------------------------------------------------------------------------- kept files

@given(st.integers(0, 20))
@settings(max_examples=5, deadline=None)
def test_kept_files_give_back_what_was_kept(tmp_path_factory, seed):
    samples, sentences, voices = recording(seed, minutes=0.5)
    path = tmp_path_factory.mktemp("kept") / "faces.json"
    assert links360.read_kept(path, "abc") is None
    links360.keep(path, "abc", links360.pack_samples(samples))
    back = links360.unpack_samples(links360.read_kept(path, "abc"))
    assert links360.pack_samples(back) == links360.pack_samples(samples)                # PK1
    assert links360.unpack_samples(links360.pack_samples(back)) == back
    assert links360.read_kept(path, "other things") is None                             # made from something else: made anew
    answer = links360.links(samples, sentences, voices)
    again = links360.unpack_answer(__import__("json").loads(__import__("json").dumps(links360.pack_answer(answer))))
    assert again["sentences"] == answer["sentences"] and again["by"] == answer["by"]
    assert again["scores"] == pytest.approx(answer["scores"], abs=1e-4)


# --------------------------------------------------------------------------- the camera of a clip: every piece afresh

def _clip(seed: int, pieces):
    from app.steps import reframe
    samples, sentences, voices = recording(seed, bystander=False)
    answer = links360.links(samples, sentences, voices)
    inside = [i for i, g in enumerate(sentences) if any(fs / RATE <= g["start"] and g["end"] <= fe / RATE for fs, fe in pieces)]
    mine, shown = reframe.clip_of(samples, answer, inside, pieces, RATE)
    segments, before = [], 0
    for i in inside:                                      # the clip's own transcript: times on the clip's timeline
        g = sentences[i]
        k = next(k for k, (fs, fe) in enumerate(pieces) if fs / RATE <= g["start"] and g["end"] <= fe / RATE)
        off = float((sum(fe - fs for fs, fe in pieces[:k]) - pieces[k][0]) / RATE)
        segments.append({"start": g["start"] + off, "end": g["end"] + off, "text": "", "words": []})
    return reframe, mine, segments, shown


@given(st.integers(0, 30), pieces_st(4, 500))
@settings(max_examples=25, deadline=None)
def test_follow_360_every_piece_is_framed_by_itself(seed, pieces):
    assume(pieces[-1][1] <= 5000)
    reframe, mine, segments, shown = _clip(seed, pieces)
    assume(mine)
    log: list[str] = []
    track = reframe.follow_360(mine, segments, shown, log.append)
    assert [p["t"] for p in track] == [s["t"] for s in mine] and [p["piece"] for p in track] == [s["piece"] for s in mine]
    for p, s in zip(track, mine):
        if p["speaker"] is not None:                      # whoever is shown is in THIS piece of the recording
            assert any(f["p"] == p["speaker"] for q in mine if q["piece"] == s["piece"] for f in q["faces"])
    # each piece alone gives the very same track: nothing reaches across a jump
    for k in sorted({s["piece"] for s in mine}):
        part = [s for s in mine if s["piece"] == k]
        until = min((s["t"] for s in mine if s["piece"] > k), default=float("inf"))
        its = [i for i, g in enumerate(segments) if part[0]["t"] <= (g["start"] + g["end"]) / 2 < until]
        alone = reframe.follow_360([{**s, "piece": 0} for s in part], [segments[i] for i in its], [shown[i] for i in its],
                                   lambda m: None)
        assert [{**p, "piece": k} for p in alone] == [p for p in track if p["piece"] == k]


def test_follow_360_shows_the_linked_face_and_goes_wide_when_nobody_is_sure():
    from app.steps import reframe
    face = lambda p, yaw: {"p": p, "yaw": yaw, "pitch": 0.0, "ang_w": 12.0, "x": yaw / 360, "y": 0.5, "w": 12 / 360, "m": None, "b": None}
    mine = [{"t": round(k / 6, 3), "piece": 0, "frame": 5 * k, "faces": [face(7, 30.0), face(9, 60.0)]} for k in range(72)]
    segments = [{"start": 1.0, "end": 4.0, "text": "a", "words": []}, {"start": 5.0, "end": 8.0, "text": "b", "words": []},
                {"start": 9.0, "end": 11.5, "text": "c", "words": []}]
    shown = [{"voice": 0, "person": 9, "wide": [], "why": "sure"},
             {"voice": 1, "person": None, "wide": [7, 9], "why": "not sure"},
             {"voice": 0, "person": 9, "wide": [], "why": "sure"}]
    log: list[str] = []
    track = reframe.follow_360(mine, segments, shown, log.append, vfov=80.0, wide_vfov=110.0)
    at = lambda t: next(p for p in track if p["t"] >= t)
    assert at(2.0)["speaker"] == 9 and at(2.0)["x"] == pytest.approx(60 / 360, abs=1e-3) and at(2.0)["vfov"] == 80.0
    wide = at(6.0)
    assert wide["speaker"] is None and wide["wide"] == [7, 9] and 80.0 <= wide["vfov"] <= 110.0
    assert at(10.0)["speaker"] == 9
    assert track[0]["speaker"] == 9                       # opens on whoever says the first sentence (SS6)
    assert any("1 wide shot" in m for m in log)
    # nobody of the first sentence in sight at the start of the piece: wide on whoever is, not a close-up of a listener
    late = [{**s, "faces": [f for f in s["faces"] if f["p"] != 9 or s["t"] > 0.6]} for s in mine]
    opening = reframe.follow_360(late, segments, shown, lambda m: None)[0]
    assert opening["speaker"] is None and opening["wide"] == [7, 9]
