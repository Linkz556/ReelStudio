"""360 footage: the sphere math of app/sphere.py against random input (SP1-SP4, VM1, AP1),
then the speaker tracker on the sphere (SP5, SP6: app/speaker.py with wrap=True)."""
from __future__ import annotations

import math

import numpy as np
import pytest
from hypothesis import assume, given, settings, strategies as st

from app.sphere import (View, aim_pitch, angle_between, angles_to_eq, angles_to_view, angles_to_xy, angular_width, arc,
                        eq_to_angles, from_vec, merge_detections, to_vec, view_maps, view_to_angles, wrap360,
                        xy_to_angles)

yaws = st.floats(0, 360, exclude_max=True, allow_nan=False)
any_angle = st.floats(-1e4, 1e4, allow_nan=False)
pitches = st.floats(-85, 85, allow_nan=False)
sizes = st.sampled_from([(640, 320), (1920, 960), (5760, 2880), (7680, 3840)])
views = st.builds(lambda yaw, pitch, wh, fov: View.of(yaw, pitch, wh[0], wh[1], hfov=fov), yaws, st.floats(-60, 60),
                  st.sampled_from([(640, 640), (1080, 1920), (320, 200)]), st.floats(20, 110))


def circ(a: float, b: float, period: float) -> float:
    d = abs(a - b) % period
    return min(d, period - d)


# --------------------------------------------------------------------------- angles

@given(any_angle, any_angle)
def test_wrap360_and_arc(a, b):
    assert 0 <= wrap360(a) < 360 and circ(wrap360(a), a, 360) < 1e-6
    d = arc(a, b)
    assert -180 <= d < 180 and circ(a + d, b, 360) < 1e-6          # the short way round gets you there


def test_arc_examples():
    assert arc(350, 10) == 20 and arc(10, 350) == -20 and arc(0, 180) == -180 and arc(90, 90) == 0


@given(yaws, pitches)
def test_vectors_and_fractions_round_trip(yaw, pitch):
    x, y, z = to_vec(yaw, pitch)
    assert abs(x * x + y * y + z * z - 1) < 1e-12
    back = from_vec(3 * x, 3 * y, 3 * z)
    assert circ(back[0], yaw, 360) < 1e-9 and abs(back[1] - pitch) < 1e-9
    fx, fy = angles_to_xy(yaw, pitch)
    assert 0 <= fx < 1 and 0 <= fy <= 1
    back = xy_to_angles(fx, fy)
    assert circ(back[0], yaw, 360) < 1e-9 and abs(back[1] - pitch) < 1e-9


@given(sizes, st.floats(0, 1, exclude_max=True), st.floats(0.02, 0.98))
def test_SP1_equirect_pixel_round_trip(size, fu, fv):
    W, H = size
    u, v = fu * W, fv * H
    yaw, pitch = eq_to_angles(u, v, W, H)
    assert 0 <= yaw < 360 and -90 <= pitch <= 90
    u2, v2 = angles_to_eq(yaw, pitch, W, H)
    assert 0 <= u2 < W and circ(u2, u, W) < 1e-6 and abs(v2 - v) < 1e-6                     # SP1


def test_SP1_the_centre_column_is_yaw_0_and_right_is_positive():
    assert eq_to_angles(960, 480, 1920, 960) == (0.0, 0.0)
    assert eq_to_angles(1440, 240, 1920, 960) == (90.0, 45.0)        # right of centre, above the horizon
    assert eq_to_angles(0, 480, 1920, 960)[0] == 180.0 and angles_to_eq(180, 0, 1920, 960)[0] == 0.0


# --------------------------------------------------------------------------- views

@given(views)
def test_SP2_the_centre_of_a_view_is_where_it_looks(view):
    yaw, pitch = view_to_angles(view, view.w / 2, view.h / 2)
    assert circ(yaw, view.yaw, 360) < 1e-9 and abs(pitch - view.pitch) < 1e-9               # SP2
    assert angle_between(view_to_angles(view, 0, view.h / 2), view_to_angles(view, view.w, view.h / 2)) \
        == pytest.approx(view.hfov, abs=1e-9)
    up = view_to_angles(view, view.w / 2, view.h / 2 - 5)
    assert up[1] > pitch                                             # j grows downwards
    right = view_to_angles(view, view.w / 2 + 5, view.h / 2)
    assert 0 < arc(yaw, right[0]) < 90                               # i grows to the right = yaw grows


@given(views, st.floats(0, 1), st.floats(0, 1))
def test_SP3_view_pixel_round_trip(view, fi, fj):
    i, j = fi * view.w, fj * view.h
    back = angles_to_view(view, *view_to_angles(view, i, j))
    assert back is not None and abs(back[0] - i) < 1e-6 and abs(back[1] - j) < 1e-6         # SP3


@given(views, yaws, pitches)
def test_a_direction_behind_a_view_is_not_in_it(view, yaw, pitch):
    px = angles_to_view(view, yaw, pitch)
    off = angle_between((yaw, pitch), (view.yaw, view.pitch))
    if off > 89.5:
        assert px is None
    elif px is not None:                                             # and what is in it comes back as itself
        back = view_to_angles(view, *px)
        assert angle_between(back, (yaw, pitch)) < 1e-6


def test_view_needs_one_field_of_view():
    v = View.of(370, 0, 1080, 1920, vfov=80)
    assert v.yaw == 10 and v.vfov == pytest.approx(80) and v.hfov == pytest.approx(50.53, abs=0.01)
    for bad in (dict(), dict(hfov=90, vfov=90), dict(hfov=0), dict(vfov=180)):
        with pytest.raises(ValueError):
            View.of(0, 0, 100, 100, **bad)


@given(views, st.floats(0.1, 0.9), st.floats(0.1, 0.9), st.floats(2, 60))
def test_angular_width_is_what_the_view_spans(view, fi, fj, w):
    a = angular_width(view, fi * view.w, fj * view.h, w)
    assert 0 < a < 180
    if fi == 0.5 and fj == 0.5:
        assert a == pytest.approx(2 * math.degrees(math.atan(w / 2 / view.f)), abs=1e-9)


# the views reframe.py cuts: the six it looks for faces on (640x800, 90 degrees wide, at the horizon,
# from the 1920-wide analysis copy) and the reel's own (1080x1920 from the full-size picture: 80
# degrees tall as a rule, up to insta360.wide_vfov for a wide shot - 110, at most 150)
cut_views = st.one_of(
    st.builds(lambda yaw, pitch: (View.of(yaw, pitch, 640, 800, hfov=90.0), 1920), yaws, st.floats(-10, 10)),
    st.builds(lambda yaw, face, vfov, W: (View.of(yaw, aim_pitch(face, vfov), 1080, 1920, vfov=vfov), W),
              yaws, st.floats(-45, 45), st.sampled_from([50.0, 80.0, 95.0, 110.0, 130.0, 150.0]), st.sampled_from([5760, 7680])))


@settings(max_examples=40, deadline=None)
@given(cut_views, st.sampled_from([2, 4]))
def test_VM1_the_fast_table_agrees_with_the_exact_formula(cut, step):
    view, W = cut
    w, h, H = view.w, view.h, W // 2
    mx, my = view_maps(view, W, H, step)
    ex, ey = view_maps(view, W, H, 1)                                 # every pixel by the formula
    assert mx.shape == my.shape == (h, w) and mx.dtype == np.float32
    assert float(mx.min()) >= -0.5 and float(mx.max()) < W - 0.5 and float(my.min()) >= 0 and float(my.max()) <= H - 1
    dx = np.abs(mx - ex)
    dx = np.minimum(dx, W - dx) * np.cos(np.radians(90 - (ey + 0.5) / H * 180))     # sideways, as an angle
    # VM1: within a twentieth of a pixel up to the default wide shot (measured: 0.03 at 110 degrees);
    # the widest picture the settings allow (150 degrees, all stretch) stays within a fifth (0.13)
    bound = 0.05 if view.vfov <= 110.5 else 0.2
    assert float(dx.max()) < bound and float(np.abs(my - ey).max()) < bound
    for i, j in ((0, 0), (w - 1, h - 1), (w // 2, h // 3)):          # and the formula is view_to_angles
        u, v = angles_to_eq(*view_to_angles(view, i + 0.5, j + 0.5), W, H)
        assert circ(float(ex[j, i]) + 0.5, u, W) < 0.02 and abs(float(ey[j, i]) + 0.5 - v) < 0.02


def test_VM1_a_view_over_the_pole_is_computed_exactly():
    view = View.of(0, 80, 64, 64, hfov=100)
    mx, _ = view_maps(view, 1920, 960, 8)
    ex, _ = view_maps(view, 1920, 960, 1)
    assert np.array_equal(mx, ex) and float(mx.max()) - float(mx.min()) > 1900       # it sees every yaw


@given(pitches, st.floats(30, 120), st.floats(0.2, 0.8))
def test_AP1_aim_pitch_puts_the_face_at_the_headroom_line(face, vfov, headroom):
    aim = aim_pitch(face, vfov, headroom)
    limit = max(0.0, 89.0 - vfov / 2)
    assert -limit <= aim <= limit
    if abs(aim) < limit - 1e-9:                                       # not held back: the face is on the line
        view = View.of(0, aim, 1080, 1920, vfov=vfov)
        px = angles_to_view(view, 0, face)
        assert px is not None and px[1] == pytest.approx(headroom * 1920, abs=1e-6)        # AP1
    assert aim_pitch(face, vfov, 0.5) == pytest.approx(max(-limit, min(limit, face)))


# --------------------------------------------------------------------------- SP4 faces seen twice

dets = st.lists(st.fixed_dictionaries({"yaw": st.one_of(yaws, st.sampled_from([0.0, 1.0, 359.5, 180.0])),
                                       "pitch": st.one_of(st.floats(-60, 60), st.sampled_from([0.0, 1.0])),
                                       "ang_w": st.floats(1, 40), "off": st.floats(0, 60)}), max_size=10)


@given(dets)
def test_SP4_merge_detections(faces):
    out = merge_detections(faces)
    assert len(out) <= len(faces) and all(any(o is f for f in faces) for o in out)          # nothing invented
    assert merge_detections(out) == out                                                     # idempotent
    assert [o["yaw"] for o in out] == sorted(o["yaw"] for o in out)

    def same(a, b):
        return angle_between((a["yaw"], a["pitch"]), (b["yaw"], b["pitch"])) < 0.5 * min(a["ang_w"], b["ang_w"])
    for a in out:                                                     # the kept ones are different people
        assert not any(same(a, b) for b in out if b is not a)
    for f in faces:                                                   # a dropped face was within reach of a kept one,
        if not any(f is o for o in out):                              # and that one sat nearer its view's centre
            assert any(same(f, o) and o["off"] <= f["off"] for o in out)


def test_SP4_a_face_on_the_seam_seen_in_two_views_is_one_person():
    a = {"yaw": 359.6, "pitch": 5.0, "ang_w": 12.0, "off": 29.0}
    b = {"yaw": 0.3, "pitch": 5.2, "ang_w": 11.0, "off": 31.0}
    c = {"yaw": 40.0, "pitch": 5.0, "ang_w": 12.0, "off": 20.0}       # the person beside them
    assert merge_detections([b, c, a]) == [c, a]


# --------------------------------------------------------------------------- the tracker on the sphere (SP5, SP6)

from app.speaker import camera_path, crop_at, link_tracks, match_voices, sentence_scores, speaker_by_segment  # noqa: E402

MAX_JUMP = 12 / 360          # as reframe.py links faces on 360 footage


def _scene(k, n, talk, rnd, turn=0.0):
    """k people evenly round the camera (first one at yaw 20), n samples at 6/s; talk[i] = who
    says sentence i (one every 2 s, with silence between). Faces jitter a little; the talker's
    mouth moves while they talk."""
    base = [20 + 360 * p / k for p in range(k)]
    samples, activity, speech = [], [], []
    for s in range(n):
        who = talk[s // 12] if 3 <= s % 12 <= 9 else None
        faces = []
        for p in range(k):
            x, y = angles_to_xy(base[p] + rnd.uniform(-2, 2) + turn, 5 + rnd.uniform(-1, 1))
            faces.append({"x": x, "y": y, "w": 0.03})
        samples.append({"t": s / 6, "faces": faces})
        activity.append({p: (1.0 if p == who else 0.1) + rnd.uniform(0, 0.05) for p in range(k)})
        speech.append(who is not None)
    segments = [{"start": 2.0 * i + 0.45, "end": 2.0 * i + 1.55} for i in range(len(talk))]
    return samples, activity, segments, speech


def _track(samples, activity, segments, speech, voices):
    ids = link_tracks([s["faces"] for s in samples], MAX_JUMP, wrap=True)
    times = [s["t"] for s in samples]
    act = [{pid: a[k] for k, pid in enumerate(row)} for a, row in zip(activity, ids)]
    link = match_voices(voices, sentence_scores(times, act, segments, speech))
    assigned = [link.get(v) for v in voices]
    speaker = speaker_by_segment(times, act, segments, [row[0] if row else None for row in ids], assigned=assigned)
    return ids, speaker, camera_path(samples, ids, speaker, 0.018, 0.15, wrap=True)


@settings(max_examples=60, deadline=None)
@given(st.integers(2, 6), st.lists(st.integers(0, 5), min_size=3, max_size=6), st.integers(0, 2 ** 31),
       st.floats(0, 360, exclude_max=True))
def test_SP5_turning_the_whole_room_changes_nothing_but_the_yaw(k, talk, seed, turn):
    import random
    talk = [t % k for t in talk]
    n = 12 * len(talk)
    voices = list(talk)                                             # the voice of sentence i is its talker
    a = _track(*_scene(k, n, talk, random.Random(seed)), voices)
    b = _track(*_scene(k, n, talk, random.Random(seed), turn=turn), voices)
    assert a[0] == b[0] == [list(range(k))] * n                     # the same people ...
    assert a[1] == b[1]                                             # ... the same speaker ...
    for p, q in zip(a[2], b[2]):                                    # ... and the camera path, turned
        assert abs(arc(p["x"] * 360 + turn, q["x"] * 360)) < 0.1 and abs(p["y"] - q["y"]) < 2e-4
        assert p["speaker"] == q["speaker"]
    # and the camera is on whoever talks: N people, anywhere round the sphere
    for s, p in enumerate(a[2]):
        if 3 <= s % 12 <= 9:
            who = talk[s // 12]
            assert p["speaker"] == who
            assert abs(arc(p["x"] * 360, 20 + 360 * who / k)) < 4 + 0.018 * 360 + 0.1


@settings(max_examples=100)
@given(st.lists(st.tuples(st.floats(0, 360, exclude_max=True), st.floats(-40, 40)), min_size=2, max_size=40),
       st.floats(0, 0.05), st.floats(0.05, 1.0))
def test_SP6_the_camera_goes_the_short_way_round(path, deadzone, smooth):
    """One speaker whose face may be anywhere from one sample to the next."""
    samples = [{"t": k / 6, "faces": [dict(zip("xy", angles_to_xy(yaw, pitch)), w=0.03)]} for k, (yaw, pitch) in enumerate(path)]
    out = camera_path(samples, [[0]] * len(path), [0] * len(path), deadzone, smooth, wrap=True)
    assert abs(arc(out[0]["x"] * 360, path[0][0])) < 0.02
    for prev, cur, (yaw, _) in zip(out, out[1:], path[1:]):
        step, gap = arc(prev["x"] * 360, cur["x"] * 360), arc(prev["x"] * 360, yaw)
        assert abs(step) <= abs(gap) * smooth + 0.04 and abs(step) <= 180 * smooth + 0.04   # SP6
        assert abs(step) < 0.04 or step * gap > 0                   # towards the face, the short way
    for k in range(len(out) - 1):                                   # and between samples the render does the same
        mid = crop_at([p["t"] for p in out], [p["x"] for p in out], [p["y"] for p in out], [0] * len(out),
                      (out[k]["t"] + out[k + 1]["t"]) / 2, wrap=True)[0] * 360
        full = arc(out[k]["x"] * 360, out[k + 1]["x"] * 360)
        assert abs(arc(out[k]["x"] * 360, mid) - full / 2) < 1e-6


def test_voice_similarities_are_listed_per_pair_of_speakers():
    from app.voices import voice_similarities
    E = np.array([[1.0, 0, 0], [1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0], [0.6, 0.8, 0]])
    text = voice_similarities(E, [0, 0, 1, 2, None])
    assert text == "voice 0 / voice 1: 0.00, voice 0 / voice 2: 0.00, voice 1 / voice 2: 0.00"
    assert voice_similarities(E, [0, 0, 1, None, 1]).startswith("voice 0 / voice 1: 0.3")
    assert voice_similarities(E, [None] * 5) == "only one voice"


# ------------------------------------------------------------------ FB1, MC1-MC2: the mouth of a face

@given(st.one_of(st.floats(-1e6, 1e6), st.just(float("nan"))))
def test_face_boxes_FB1_inside_the_picture_whatever_the_detector_says(mouth_at):
    from app.steps import reframe as r
    mouth, upper = r.face_boxes(mouth_at)
    for top, bottom, left, right in (mouth, upper):
        assert 0 <= top <= r.FACE and 0 <= bottom <= r.FACE and 0 <= left < right <= r.FACE
    assert upper[1] <= max((mouth[0] + mouth[1]) / 2, 10)


@given(st.floats(0.62, 0.80))
def test_face_boxes_the_mouth_window_sits_a_little_below_the_mouth_corners(mouth_at):
    from app.steps import reframe as r
    mouth, upper = r.face_boxes(mouth_at)
    box = r.FACE_BOX * r.FACE_TALL
    centre = ((mouth[0] + mouth[1]) / 2 - (r.FACE / 2 - box / 2)) / box       # as a share of the face box
    assert abs(centre - (mouth_at + r.JAW)) <= 1.5 / box
    assert mouth[1] - mouth[0] >= 8 and upper[1] - upper[0] >= 8 and upper[1] <= mouth[0] + 8
    assert r.face_boxes(mouth_at + 0.05)[0][0] >= mouth[0]                      # a lower mouth never moves it up


@given(st.integers(0, 2 ** 31), st.floats(0.62, 0.80), st.integers(-2, 2), st.integers(-2, 2))
def test_mouth_change_MC1_MC2(seed, mouth_at, dy, dx):
    from app.steps import reframe as r
    rng = np.random.default_rng(seed)
    a = rng.normal(0, 20, (r.FACE, r.FACE)).astype(np.float32)
    b = rng.normal(0, 20, (r.FACE, r.FACE)).astype(np.float32)
    assert r.mouth_change(a, a, mouth_at) == 0.0                                 # MC1
    (top, bottom, left, right), _ = r.face_boxes(mouth_at)
    plain = float(np.abs(a[top:bottom, left:right] - b[top:bottom, left:right]).mean())
    assert 0.0 <= r.mouth_change(a, b, mouth_at) <= plain + 1e-6                 # MC1, MC2
    moved = np.roll(a, (dy, dx), axis=(0, 1))                                    # a head that moved a little ...
    assert r.mouth_change(a, moved, mouth_at) == pytest.approx(0.0, abs=1e-6)    # ... is not a mouth that moved


def test_mouth_change_a_moving_mouth_in_a_still_face_counts_and_a_blurred_pair_counts_little():
    from app.steps import reframe as r
    rng = np.random.default_rng(3)
    face = rng.normal(0, 20, (r.FACE, r.FACE)).astype(np.float32)
    (top, bottom, left, right), _ = r.face_boxes(0.72)
    talks = face.copy()
    talks[top:bottom, left:right] = rng.normal(0, 20, (bottom - top, right - left))
    still_face = r.mouth_change(face, talks, 0.72)
    noisy = talks + rng.normal(0, 12, face.shape).astype(np.float32)            # the same mouth, the whole picture noisy
    assert still_face > 5 * r.mouth_change(face, face + rng.normal(0, 12, face.shape).astype(np.float32), 0.72)
    assert r.mouth_change(face, noisy, 0.72) < still_face
    assert r.mouth_change(face, talks, -50.0) is None                           # no mouth window: nothing to say


# ------------------------------------------------------------------ TB: how far the camera turned

from app.sphere import circular_mean, in_view, shot_view, turn_between, wide_shots, wide_view  # noqa: E402


@given(st.integers(0, 2 ** 31), st.sampled_from([90, 360, 720]), st.integers(-40, 40))
def test_turn_between_TB1_a_ring_turned_by_whole_columns(seed, n, k):
    ring = np.random.RandomState(seed).uniform(0, 255, n)
    per = 360.0 / n
    assume(abs(k) * per <= 44 and abs(k) < n // 2)
    assert turn_between(ring, np.roll(ring, k)) == pytest.approx(k * per, abs=per * 0.05)      # TB1
    assert turn_between(ring, np.roll(ring, k) + 40.0) == pytest.approx(k * per, abs=per * 0.05)   # brighter: the same turn


@given(st.integers(0, 2 ** 31), st.sampled_from([4, 90, 720]), st.floats(1, 90), st.integers(0, 719))
def test_turn_between_TB2_TB3(seed, n, max_turn, k):
    ring = np.random.RandomState(seed).uniform(0, 255, n)
    assert turn_between(ring, ring) == 0.0 and turn_between(np.full(n, 7.0), np.full(n, 7.0)) == 0.0    # TB2
    assert turn_between(np.full(n, 7.0), ring) == 0.0 and turn_between(ring[:-1], ring) == 0.0
    assert -max_turn <= turn_between(ring, np.roll(ring, k), max_turn) <= max_turn                # TB3


def test_turn_between_a_fraction_of_a_column():
    """A smooth room turned by 0.3 degrees, sampled every half degree: found to a tenth of a degree."""
    yaw = np.arange(720) * 0.5
    room = lambda d: 100 + 50 * np.sin(np.radians(yaw - d) * 3) + 30 * np.cos(np.radians(yaw - d) * 11) + 10 * np.sin(np.radians(yaw - d) * 40)
    assert turn_between(room(0.0), room(0.3)) == pytest.approx(0.3, abs=0.1)
    assert turn_between(room(0.0), room(-17.2)) == pytest.approx(-17.2, abs=0.1)


# ------------------------------------------------------------------ WV: the wide shot

@given(st.lists(yaws, min_size=1, max_size=5), any_angle)
def test_circular_mean_turns_with_the_people(points, turn):
    m = circular_mean(points)
    assert 0 <= m < 360
    x = sum(math.cos(math.radians(a)) for a in points)
    y = sum(math.sin(math.radians(a)) for a in points)
    assume(math.hypot(x, y) > 1e-3)                                # opposite directions have no middle
    assert abs(arc(circular_mean([a + turn for a in points]), m + turn)) < 1e-6
    if len(points) == 2 and abs(arc(points[0], points[1])) < 179:
        assert abs(arc(points[0], m) - arc(points[0], points[1]) / 2) < 1e-6        # two people: half way, the short way


def test_circular_mean_examples():
    assert circular_mean([350, 10]) == pytest.approx(0.0, abs=1e-9) or circular_mean([350, 10]) == pytest.approx(360.0)
    assert circular_mean([90]) == pytest.approx(90) and circular_mean([0, 180]) == 0.0


person = st.tuples(yaws, st.floats(-20, 35), st.floats(5, 25))


@settings(max_examples=60, deadline=None)
@given(person, st.floats(0, 120), st.floats(-20, 35), st.floats(5, 25), st.floats(60, 90), st.floats(90, 130))
def test_wide_view_WV3_both_candidates_are_in_the_picture_whenever_the_cap_can_hold_them(a, apart, pitch_b, width_b, vfov, cap):
    b = (wrap360(a[0] + apart), pitch_b, width_b)
    yaw, pitch, v, n = wide_view([a, b], vfov, cap)
    at_cap = shot_view(circular_mean([a[0], b[0]]), (a[1] + b[1]) / 2, cap, 1080, 1920)
    fits = in_view(at_cap, *a) and in_view(at_cap, *b)
    view = shot_view(yaw, pitch, v, 1080, 1920)
    if fits:
        assert n == 2 and in_view(view, *a) and in_view(view, *b)                   # WV3
    assert vfov <= v <= cap and n in (1, 2)                                         # WV5
    if n == 2:
        assert in_view(view, *a) and in_view(view, *b)                              # WV5
        if v > vfov:                                                                # WV6: one step less does not hold them
            less = shot_view(yaw, pitch, max(v - 1.0, vfov), 1080, 1920)
            assert not (in_view(less, *a) and in_view(less, *b))
    else:
        assert not fits and v == cap and abs(arc(yaw, a[0])) < 1e-9 and pitch == a[1]   # the best candidate, at the cap


@settings(max_examples=40, deadline=None)
@given(st.lists(person, min_size=1, max_size=4), st.floats(60, 90), st.floats(40, 130))
def test_wide_view_WV5_any_number_of_candidates(people, vfov, cap):
    yaw, pitch, v, n = wide_view(people, vfov, cap)
    assert 1 <= n <= len(people) and min(vfov, cap) <= v <= cap and 0 <= yaw < 360
    if n >= 2:
        view = shot_view(yaw, pitch, v, 1080, 1920)
        assert all(in_view(view, *p) for p in people[:n])
    assert wide_view(people, vfov, cap) == (yaw, pitch, v, n)                       # the same answer every time


def test_wide_view_examples():
    """Two people 40 degrees apart share a picture a little wider than the normal one; 90 degrees
    apart they cannot share a 9:16 picture at 110 degrees (it is 78 degrees wide): the likelier one, wide."""
    yaw, pitch, v, n = wide_view([(200, 10, 10), (240, 12, 10)], 80, 110)
    assert n == 2 and yaw == pytest.approx(220) and 80 <= v < 110
    assert wide_view([(200, 10, 10), (290, 12, 10)], 80, 110) == (200, 10, 110, 1)
    assert wide_view([(350, 10, 10), (20, 10, 10)], 80, 110)[0] == pytest.approx(5)          # across the seam
    assert wide_view([(33, 4, 9)], 80, 110) == (33, 4, 110, 1)
    with pytest.raises(ValueError):
        wide_view([], 80, 110)


_place = st.dictionaries(st.integers(0, 3), person, max_size=4)


@settings(max_examples=60, deadline=None)
@given(st.lists(st.tuples(st.sampled_from([None, 0, 1, -1, -2]), _place), max_size=30), st.floats(60, 90), st.floats(90, 130),
       st.floats(0.05, 1))
def test_wide_shots_WV7(rows, vfov, cap, smooth):
    shots, places = [r[0] for r in rows], [r[1] for r in rows]
    groups = {-1: [0, 1], -2: [2, 3, 0]}
    out = wide_shots(shots, places, groups, vfov, cap, deadzone=0.0, smooth=smooth)
    assert len(out) == len(shots)
    k = 0
    while k < len(shots):
        e = k
        while e < len(shots) and shots[e] == shots[k]:
            e += 1
        run = out[k:e]
        visible = shots[k] in groups and any(p in places[j] for j in range(k, e) for p in groups[shots[k]])
        assert all((w is not None) == visible for w in run)                         # only wide runs with somebody in sight
        if visible:
            assert len({w["vfov"] for w in run}) == 1 and len({tuple(w["people"]) for w in run}) == 1
            assert vfov <= run[0]["vfov"] <= cap and set(run[0]["people"]) <= set(groups[shots[k]])
            for a, b in zip(run, run[1:]):                                          # the centre moves calmly
                assert abs(arc(a["yaw"], b["yaw"])) <= 180 * smooth + 1e-6
        k = e


def test_wide_shots_follow_the_people_when_the_camera_turns():
    """Two people 40 degrees apart; the hand turns the camera 30 degrees during the shot: the wide
    picture turns with them (calmly) and still holds both at the end."""
    n = 60
    places = [{0: (100 + 0.5 * j, 10, 10), 1: (140 + 0.5 * j, 12, 10)} for j in range(n)]
    out = wide_shots([-1] * n, places, {-1: [0, 1]}, 80, 110)
    assert all(w["people"] == [0, 1] for w in out) and out[0]["yaw"] == pytest.approx(120, abs=1e-6)
    last = shot_view(out[-1]["yaw"], out[-1]["pitch"], out[-1]["vfov"], 1080, 1920)
    assert in_view(last, *places[-1][0], pad=0.5) and in_view(last, *places[-1][1], pad=0.5)
    assert wide_shots([0, None, 5], [{}, {}, {}], {-1: [0]}, 80, 110) == [None, None, None]
    assert wide_shots([-1, -1], [{}, {7: (1, 1, 9)}], {-1: [0]}, 80, 110) == [None, None]     # its people never in sight


# ------------------------------------------------------------------ the body patch, the room, the shot key

@given(st.floats(-60, 80), st.floats(2, 40), st.floats(2, 60))
def test_body_box_BB1(pitch, face_w, face_h):
    from app.steps import reframe as r
    box = r.body_box(pitch, face_w, face_h)
    if box is None:
        assert min(pitch + r.BODY_ABOVE * face_h, 89.0) - r.GRIP_PITCH < 1.0 + 1e-9  # nothing of it above the grip
        return
    centre, wide, tall = box
    assert centre - tall / 2 >= r.GRIP_PITCH - 1e-9 and centre + tall / 2 <= 89.0 + 1e-9
    assert 1.0 <= wide <= min(r.BODY_WIDE * face_w, 119.0) + 1e-9 and 1.0 <= tall <= min(r.BODY_TALL * face_h, 119.0) + 1e-9


@settings(max_examples=40, deadline=None)
@given(st.integers(0, 2 ** 31), st.integers(-2, 2), st.integers(-2, 2))
def test_patch_change_PC1_to_PC3(seed, dy, dx):
    from app.steps import reframe as r
    rnd = np.random.RandomState(seed)
    big = rnd.uniform(-20, 20, (40, 40)).astype(np.float32)
    a, b = big[4:36, 4:36], rnd.uniform(-20, 20, (32, 32)).astype(np.float32)
    assert r.patch_change(a, a) == 0.0                                              # PC1
    assert 0.0 <= r.patch_change(a, b) <= float(np.abs(a - b).mean()) + 1e-6        # PC1, PC2
    assert r.patch_change(a, b) == pytest.approx(r.patch_change(b, a))              # PC3
    moved = big[4 + dy:36 + dy, 4 + dx:36 + dx]                    # the same picture, off by up to 2 pixels
    assert r.patch_change(a, moved) == pytest.approx(0.0, abs=1e-6)                 # ... is no change at all
    assert r.patch_change(a, moved, reach=0) == pytest.approx(float(np.abs(a - moved).mean()))


@given(st.lists(st.tuples(st.floats(-400, 400), st.lists(st.tuples(st.floats(0, 1, exclude_max=True), st.floats(0, 1)), max_size=3)),
                max_size=10))
def test_room_frames_take_the_cameras_turning_out(rows):
    from app.steps import reframe as r
    samples = [{"turned": turned, "faces": [{"x": x, "y": y, "w": 0.03} for x, y in faces]} for turned, faces in rows]
    room = r.room_frames(samples)
    assert [len(f) for f in room] == [len(s["faces"]) for s in samples]
    for s, row in zip(samples, room):
        for f, g in zip(s["faces"], row):
            assert 0 <= g["x"] < 1 + 1e-12 and g["y"] == f["y"] / 2
            assert abs(arc(g["x"] * 360 + s["turned"], f["x"] * 360)) < 1e-6        # room place + turning = picture place
    assert r.room_frames([{"faces": [{"x": 0.4, "y": 0.5, "w": 0.1}]}]) == [[{"x": 0.4, "y": 0.25, "w": 0.1}]]


def test_shot_key_tells_shots_apart():
    from app.steps.reframe import shot_key
    assert shot_key({"speaker": 2}) == 2 and shot_key({"speaker": None}) is None and shot_key({}) is None
    assert shot_key({"speaker": None, "wide": [0, 1]}) == shot_key({"speaker": 5, "wide": [0, 1]}) != shot_key({"speaker": None, "wide": [0]})
    assert shot_key({"speaker": None, "wide": []}) != shot_key({"speaker": None})
