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


@settings(max_examples=40, deadline=None)
@given(yaws, st.floats(-45, 45), st.sampled_from([(640, 640, 90.0, 1920), (1080, 1920, 50.5, 7680), (540, 960, 50.5, 5760)]),   # the views reframe.py cuts
       st.sampled_from([2, 4]))
def test_VM1_the_fast_table_agrees_with_the_exact_formula(yaw, pitch, shape, step):
    w, h, fov, W = shape
    view, H = View.of(yaw, pitch, w, h, hfov=fov), W // 2
    mx, my = view_maps(view, W, H, step)
    ex, ey = view_maps(view, W, H, 1)                                 # every pixel by the formula
    assert mx.shape == my.shape == (h, w) and mx.dtype == np.float32
    assert float(mx.min()) >= -0.5 and float(mx.max()) < W - 0.5 and float(my.min()) >= 0 and float(my.max()) <= H - 1
    dx = np.abs(mx - ex)
    dx = np.minimum(dx, W - dx) * np.cos(np.radians(90 - (ey + 0.5) / H * 180))     # sideways, as an angle
    assert float(dx.max()) < 0.05 and float(np.abs(my - ey).max()) < 0.05                           # VM1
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
