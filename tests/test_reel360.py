"""360 clips without a stitched video: the pure rules of app/reel360.py against random input.
Pieces of the camera's files (PT1-PT4, SM1), the filter graphs that read them, and the timed
commands that steer the 9:16 view (CS1-CS4: a cut stays a cut)."""
from __future__ import annotations

import re
from fractions import Fraction

import pytest
from hypothesis import assume, given, settings, strategies as st

from app import reel360 as r3
from app import sphere

RATES = st.sampled_from([Fraction(30000, 1001), Fraction(30), Fraction(24000, 1001), Fraction(25), Fraction(60000, 1001),
                         Fraction(15000, 1001)])


@st.composite
def piece_lists(draw, max_pieces: int = 6):
    """Sorted pieces that do not overlap (they may touch), each at least one frame."""
    out, at = [], draw(st.integers(0, 50_000))
    for _ in range(draw(st.integers(1, max_pieces))):
        fs = at + draw(st.integers(0, 5000))
        fe = fs + draw(st.integers(1, 4000))
        out.append([fs, fe])
        at = fe
    return out


# --------------------------------------------------------------------------- pieces

@given(piece_lists())
def test_PT1_PT2_clip_frames_and_master_frames_are_one_to_one(pieces):
    assert r3.normal(pieces) == pieces
    total = r3.clip_frames(pieces)
    inside = [n for fs, fe in pieces for n in range(fs, fe)]
    assert total == len(inside)
    shown = [r3.to_master(pieces, m) for m in range(total)]
    assert shown == inside                                           # PT1: increasing, in a piece, every frame once
    assert all(a < b for a, b in zip(shown, shown[1:]))
    assert [r3.to_clip(pieces, n) for n in shown] == list(range(total))          # PT2
    outside = {pieces[0][0] - 1, pieces[-1][1]} | {fe for (_, fe), (fs, _) in zip(pieces, pieces[1:]) if fe < fs}
    assert all(r3.to_clip(pieces, n) is None for n in outside)
    with pytest.raises(IndexError):
        r3.to_master(pieces, total)


@given(piece_lists(), RATES, st.fractions(0, 1), st.fractions(0, 1))
def test_PT3_clip_time_and_master_time_round_trip_and_keep_the_order(pieces, rate, a, b):
    length = Fraction(r3.clip_frames(pieces)) / rate
    ta, tb = sorted((a * length * Fraction(999, 1000), b * length * Fraction(999, 1000)))
    ma, mb = r3.master_time(pieces, rate, ta), r3.master_time(pieces, rate, tb)
    assert r3.clip_time(pieces, rate, ma) == ta and r3.clip_time(pieces, rate, mb) == tb      # exact (fractions)
    assert (ma < mb) == (ta < tb) and (ma == mb) == (ta == tb)                                  # strictly increasing
    m = int(ta * rate)                                              # on whole frames it is to_master
    assert r3.master_time(pieces, rate, Fraction(m) / rate) == Fraction(r3.to_master(pieces, m)) / rate
    assert r3.clip_time(pieces, rate, Fraction(pieces[-1][1]) / rate) is None                  # after the last piece


@settings(deadline=None)
@given(piece_lists(), RATES)
def test_PT4_a_seek_holds_exactly_the_frames_of_its_piece(pieces, rate):
    for (fs, fe), (start, length) in zip(pieces, r3.seeks(pieces, rate)):
        assert start >= 0 and length > 0
        near = [n for n in range(max(0, fs - 3), fs + 3)] + [n for n in range(max(fs + 3, fe - 3), fe + 3)]
        want = [n for n in near if fs <= n < fe]
        assert [n for n in near if start <= n / rate < start + length] == want
        # ... with room to spare: a third of a frame either way moves nothing (ffmpeg's own rounding,
        # a printed number). A piece from frame 0 starts at 0 - there is nothing before it to keep out.
        for slack in (-1 / (3 * rate), 1 / (3 * rate)):
            lo, hi = (start + float(slack) if fs else 0.0), start + length + float(slack)
            assert [n for n in near if lo <= n / rate < hi] == want


@given(st.one_of(st.none(), st.integers(), st.lists(st.one_of(st.integers(-5, 50), st.lists(st.one_of(st.integers(-5, 50), st.floats(), st.booleans()), max_size=3)), max_size=4)))
def test_normal_takes_only_sorted_whole_frame_pieces(raw):
    try:
        out = r3.normal(raw)
    except ValueError:
        return
    assert out and all(0 <= fs < fe for fs, fe in out) and all(a[1] <= b[0] for a, b in zip(out, out[1:]))
    assert out == [list(p) for p in raw]


@given(st.integers(-5, 5000), st.integers(-3, 40))
def test_SM1_samples(total, every):
    got = r3.samples(total, every)
    assert all(0 <= m < total for m in got) and (not got or got[0] == 0)
    assert all(b - a == max(1, every) for a, b in zip(got, got[1:]))
    assert len(got) == (0 if total <= 0 else -(-total // max(1, every)))


def test_frame_rate_and_count_read_what_ffprobe_says():
    real = [{"codec_type": "audio"}, {"codec_type": "video", "r_frame_rate": "30000/1001", "nb_frames": "22228"}]
    assert r3.frame_rate(real) == Fraction(30000, 1001) and r3.frame_count(real, Fraction(30000, 1001), 741.67) == 22228
    odd = [{"codec_type": "video", "r_frame_rate": "0/0", "avg_frame_rate": "25/1", "nb_frames": "N/A"}]
    assert r3.frame_rate(odd) == 25 and r3.frame_count(odd, Fraction(25), 2.0) == 50
    assert r3.frame_rate([{"codec_type": "video", "r_frame_rate": "junk"}]) is None and r3.frame_rate(None) is None


# --------------------------------------------------------------------------- the graphs

@given(piece_lists(), st.integers(1, 12))
def test_SM1_each_piece_read_alone_gives_the_clips_samples(pieces, every):
    """A piece is read by its own ffmpeg run, which counts its frames from 0."""
    phases = r3.sample_phases(pieces, every)
    picked, before = [], 0
    for (fs, fe), ph in zip(pieces, phases):
        assert 0 <= ph < every
        picked += [before + n for n in range(fe - fs) if (n + ph) % every == 0]
        before += fe - fs
    assert picked == r3.samples(r3.clip_frames(pieces), every)


@given(piece_lists(), RATES, st.sampled_from([24, 25, 30, 60]))
def test_OP1_the_pieces_share_the_reels_frames_without_gap_or_drift(pieces, rate, fps):
    plan = r3.out_plan(pieces, rate, fps)
    assert len(plan) == len(pieces) and plan[0][0] == 0 and all(n >= 0 for _, n in plan)
    assert all(a + n == b for (a, n), (b, _) in zip(plan, plan[1:]))                   # one after the other, no gap
    total = r3.clip_frames(pieces)
    assert plan[-1][0] + plan[-1][1] == round(total * Fraction(fps) / rate)            # the reel's length
    before = 0
    for (fs, fe), (a, n) in zip(pieces, plan):
        assert abs(Fraction(a, fps) - Fraction(before) / rate) <= Fraction(1, 2 * fps)  # the picture stays with its sound
        assert abs(n - (fe - fs) * Fraction(fps) / rate) <= 1
        before += fe - fs


# --------------------------------------------------------------------------- the graphs

@given(st.sampled_from(["sbs", "two_streams", "two_files"]), st.booleans(), st.integers(0, 4), st.integers(1, 900))
def test_the_graphs_read_every_lens_of_the_piece_once(layout, swap, phase, frames):
    lenses = 1 if layout == "sbs" else 2
    first = {"yaw": "1", "pitch": "2", "roll": "0", "h_fov": "50", "v_fov": "80"}
    render = r3.render_graph(layout, swap, 30, frames, 195, first, 1080, 1920, "view-01.cmd")
    for graph in (r3.analysis_graph(layout, swap, 5, phase, 1440), render):
        pads = re.findall(r"\[(\d+):v:(\d)\]", graph)
        assert len(pads) == len(set(pads)) == lenses                   # each lens read exactly once
        assert {int(i) for i, _ in pads} == set(range(2 if layout == "two_files" else 1))      # ... every input used
        assert graph.endswith("[v]") and graph.count("hstack") == (1 if lenses == 2 or swap else 0)
        assert ("[l1][l0]hstack" in graph) == (swap and lenses == 2)   # the other lens in front
    assert f"select='not(mod(n+{phase}\\,5))'" in r3.analysis_graph(layout, swap, 5, phase, 1440)
    assert render.count("v360=") == 1 and "sendcmd=f=view-01.cmd,v360" in render and "reset_rot=1" in render
    assert f"trim=end_frame={frames}," in render and render.index("fps=30") < render.index("trim=") < render.index("v360=")
    assert "sendcmd" not in r3.render_graph(layout, swap, 30, frames, 195, first, 1080, 1920, None)


def test_inputs_are_the_piece_of_every_lens_file_with_its_seek():
    args = r3.lens_inputs(["a.insv", "b.insv"], 12.5, 3.25)
    assert args == ["-ss", "12.500000", "-t", "3.250000", "-i", "a.insv", "-ss", "12.500000", "-t", "3.250000", "-i", "b.insv"]
    assert r3.decode_args("x.mp4") == ["-i", "x.mp4"]
    assert r3.encode_args()[:2] == ["-c:v", "libx264"]                # one place each: a GPU can be switched in there


def test_sound_graph():
    assert r3.sound_graph(1, "anull") == "[0:a:0]asetpts=PTS-STARTPTS,anull[a]"
    g = r3.sound_graph(3, "anull")
    assert g.count("asetpts") == 3 and "concat=n=3:v=0:a=1,anull[a]" in g


# --------------------------------------------------------------------------- steering the view

yaws = st.floats(0, 360, exclude_max=True)
view = st.tuples(yaws, st.floats(-40, 40), st.floats(40, 120))


@st.composite
def paths(draw):
    """A camera path as the renderer meets it: it stands, drifts a little, pans, and cuts."""
    out = [draw(view)]
    for _ in range(draw(st.integers(0, 60))):
        yaw, pitch, fov = out[-1]
        kind = draw(st.sampled_from(["stay", "stay", "creep", "pan", "cut"]))
        if kind == "creep":
            yaw, pitch = yaw + draw(st.floats(-0.03, 0.03)), pitch + draw(st.floats(-0.03, 0.03))
        elif kind == "pan":
            yaw, pitch, fov = yaw + draw(st.floats(-3, 3)), pitch + draw(st.floats(-1, 1)), fov + draw(st.floats(-1, 1))
        elif kind == "cut":
            yaw, pitch, fov = draw(view)
        out.append((sphere.wrap360(yaw), max(-60.0, min(60.0, pitch)), max(30.0, min(130.0, fov))))
    return out


def in_force(changes, frames):
    out, k = [], 0
    for j in range(frames):
        while k + 1 < len(changes) and changes[k + 1][0] <= j:
            k += 1
        out.append(changes[k][1])
    return out


@given(paths(), st.floats(0.001, 0.5))
def test_CS1_CS2_the_view_in_force_follows_the_path_and_cuts_on_the_frame(views, still):
    changes = r3.held(views, still)
    assert changes[0] == (0, views[0]) and [j for j, _ in changes] == sorted({j for j, _ in changes})
    now = in_force(changes, len(views))
    set_at = dict(changes)
    for j, (want, got) in enumerate(zip(views, now)):
        assert r3._moved(got, want) <= still                                           # CS1
        if j in set_at:
            assert got == want
        if j and r3._moved(views[j - 1], want) > 2 * still:                            # CS2: a jump = a new view AT j
            assert j in set_at
    for j, v in changes[1:]:                                         # nothing is set without need
        assert r3._moved(now[j - 1], v) > still


@given(paths(), st.tuples(st.floats(-180, 180), st.floats(-60, 60), st.floats(-180, 180)), st.booleans())
def test_CS3_replaying_the_commands_gives_the_numbers_of_the_view_in_force(views, turned, turn_it):
    turn = sphere.turn_matrix(*turned) if turn_it else sphere.NO_TURN
    changes = r3.held(views)
    first, cmds = r3.commands(changes, turn, 1080, 1920)
    told = r3.replay(first, cmds, len(views))
    for got, v in zip(told, in_force(changes, len(views))):
        assert got == r3.view_numbers(v, turn, 1080, 1920)
    assert all(diff for _, diff in cmds)                             # no empty command
    assert all({k for k, _ in diff} <= {"yaw", "pitch", "roll", "h_fov", "v_fov"} for _, diff in cmds)
    if not turn_it:                                                  # a sphere that is not turned never rolls
        assert first["roll"] == "0" and all(k != "roll" for _, diff in cmds for k, _ in diff)


@given(paths(), st.sampled_from([24, 25, 30, 60]))
def test_CS4_every_command_is_timed_between_its_frame_and_the_one_before(views, fps):
    first, cmds = r3.commands(r3.held(views), sphere.NO_TURN, 1080, 1920)
    script = r3.sendcmd(cmds, fps)
    lines = script.splitlines()
    assert len(lines) == len(cmds)
    times = []
    for (j, diff), line in zip(cmds, lines):
        t, rest = line.split(" ", 1)
        assert j >= 1 and (j - 1) / fps < float(t) < j / fps and rest.endswith(";")
        assert rest[:-1].split(", ") == [f"v360 {k} {v}" for k, v in diff]
        times.append(float(t))
    assert times == sorted(set(times))


@given(paths(), st.lists(st.integers(0, 12), min_size=1, max_size=8))
def test_CS5_the_pieces_views_played_in_order_are_the_reels(views, counts):
    """The reel is rendered piece by piece: each piece gets the view in force at its first frame
    and the changes inside it. One after the other they tell v360 exactly what the whole did."""
    changes = r3.held(views)
    total = len(views)
    plan, at = [], 0
    for n in counts:                                                 # any split of the frames into pieces
        n = min(n, total - at)
        plan.append((at, n))
        at += n
    plan.append((at, total - at))
    whole = r3.replay(*r3.commands(changes, sphere.NO_TURN, 1080, 1920), total)
    told = []
    for start, count in plan:
        if count:
            local = r3.piece_changes(changes, start, count)
            assert local[0][0] == 0 and all(0 < j < count for j, _ in local[1:])
            told += r3.replay(*r3.commands(local, sphere.NO_TURN, 1080, 1920), count)
    assert told == whole


def test_view_path_cuts_between_shots_and_interpolates_inside_one():
    """Two shots: person 0 at yaw 20, drifting to 26; then a cut to a wide shot at yaw 200."""
    ts, xs, ys = [0.0, 1.0, 2.0, 3.0], [20 / 360, 26 / 360, 200 / 360, 200 / 360], [0.45, 0.45, 0.5, 0.5]
    shots, vf = [0, 0, ("wide", (1, 2)), ("wide", (1, 2))], [80.0, 80.0, 100.0, 100.0]
    views = r3.view_path(ts, xs, ys, shots, vf, 90, 30, 0.36)
    assert len(views) == 90 and abs(views[0][0] - 20) < 1e-6 and abs(views[15][0] - 23) < 0.2 and views[0][2] == 80
    cut = next(j for j, v in enumerate(views) if v[2] == 100)
    assert abs(views[cut][0] - 200) < 1e-6 and abs(views[cut - 1][0] - 200) > 150     # a cut, not a pan across the room
    changes = dict(r3.held(views))
    assert cut in changes and changes[cut] == views[cut]
    first, cmds = r3.commands(r3.held(views), sphere.NO_TURN, 1080, 1920)
    at_cut = dict(next(diff for j, diff in cmds if j == cut))
    assert at_cut["yaw"] == "-160" and at_cut["v_fov"] == "100" and "h_fov" in at_cut
