"""The camera's two fisheye pictures read directly (app/sphere.py FE1-FE3, FM1, FV1), and - with
real ffmpeg - that the lens model IS the one of ffmpeg's v360 filter: a view cut straight out of
the fisheye pictures shows what the old way (v360 to a stitched 360 picture, then a view out of
that) showed, and the timed commands of app/reel360.py move v360's view on exactly the frame
they are meant for."""
from __future__ import annotations

import math
import subprocess

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from app import reel360 as r3
from app.sphere import (NO_TURN, View, angle_between, angles_to_eq, angles_to_fisheye, arc, eq_to_angles, fisheye_maps,
                        fisheye_to_angles, turn_matrix, v360_view, view_to_angles)
from tests.conftest import needs_ffmpeg

yaws = st.floats(0, 360, exclude_max=True)
pitches = st.floats(-89, 89)
fovs = st.floats(181, 220)
pictures = st.sampled_from([(5760, 2880), (2880, 1440), (1024, 512), (7680, 3840)])
turns = st.one_of(st.just(NO_TURN), st.builds(turn_matrix, st.floats(-180, 180), st.floats(-90, 90), st.floats(-180, 180)))
views = st.builds(lambda yaw, pitch, wh, fov: View.of(yaw, pitch, wh[0], wh[1], vfov=fov), yaws, st.floats(-60, 60),
                  st.sampled_from([(1080, 1920), (640, 800), (128, 128)]), st.floats(20, 120))


@given(yaws, pitches, pictures, fovs, turns)
def test_FE1_FE2_a_direction_has_one_place_in_the_lens_that_faces_it(yaw, pitch, size, fov, turn):
    w, h = size
    u, v = angles_to_fisheye(yaw, pitch, w, h, fov, turn)
    back = fisheye_to_angles(u, v, w, h, fov, turn)
    assert angle_between((yaw, pitch), back) < 1e-6                                     # FE1
    ew = w / 2
    right = u >= ew
    cx = ew / 2 + (ew if right else 0)
    r = math.hypot((u - cx) / (ew - 1), (v - h / 2) / (h - 1))
    assert r <= 90 / fov + 1e-9                                                         # FE2: inside its own circle
    assert (0 <= u < ew) or (ew <= u < w)
    # the right circle is the lens that looks forward on the (turned) sphere
    fx, fy = fisheye_to_angles(ew + ew / 2, h / 2, w, h, fov, turn)
    off = angle_between((yaw, pitch), (fx, fy))
    if abs(off - 90) > 1e-6:
        assert right == (off < 90)


def test_FE_examples_the_real_camera():
    """5760x2880, 195 degrees: straight ahead is the middle of the right circle, straight behind
    the middle of the left one; 45 degrees to the right is 45/195 of a circle from that middle."""
    assert angles_to_fisheye(0, 0, 5760, 2880, 195) == pytest.approx((2880 + 1440, 1440))
    assert angles_to_fisheye(180, 0, 5760, 2880, 195) == pytest.approx((1440, 1440))
    u, v = angles_to_fisheye(45, 0, 5760, 2880, 195)
    assert u - 4320 == pytest.approx(45 / 195 * 2879) and v == pytest.approx(1440)
    u, v = angles_to_fisheye(0, 30, 5760, 2880, 195)                                    # up in the room = up in the picture
    assert 1440 - v == pytest.approx(30 / 195 * 2879) and u == pytest.approx(4320)
    u, _ = angles_to_fisheye(135, 0, 5760, 2880, 195)                                   # behind, to the right: the left
    assert 1440 - u == pytest.approx(45 / 195 * 2879)                                   # circle, mirrored


@given(views, st.floats(0, 1), st.floats(0, 1), pictures, fovs, turns, st.sampled_from([(1920, 960), (5760, 2880), (7680, 3840)]))
def test_FE3_the_direct_way_lands_where_the_way_through_a_stitched_picture_did(view, fi, fj, size, fov, turn, eq):
    """Old: view pixel -> its place in the stitched 360 picture -> that place's direction -> the
    fisheye picture (what v360 did when it stitched). New: view pixel -> the fisheye picture.
    The same fisheye pixel, to a thousandth of a pixel - whatever the stitched picture's size."""
    w, h = size
    yaw, pitch = view_to_angles(view, fi * view.w, fj * view.h)
    direct = angles_to_fisheye(yaw, pitch, w, h, fov, turn)
    through = angles_to_fisheye(*eq_to_angles(*angles_to_eq(yaw, pitch, *eq), *eq), w, h, fov, turn)
    lens_edge = abs(angle_between((yaw, pitch), fisheye_to_angles(w * 0.75, h / 2, w, h, fov, turn)) - 90) < 1e-6
    if not lens_edge:                                   # exactly on the seam either lens may answer
        assert math.hypot(direct[0] - through[0], direct[1] - through[1]) < 1e-3


@settings(max_examples=25, deadline=None)
@given(st.builds(lambda yaw, pitch, fov: View.of(yaw, pitch, 54, 96, vfov=fov), yaws, st.floats(-60, 60), st.floats(30, 120)),
       st.sampled_from([(1024, 512), (2880, 1440)]), fovs, turns)
def test_FM1_the_lookup_table_is_the_formula_at_every_pixel(view, size, fov, turn):
    w, h = size
    mx, my = fisheye_maps(view, w, h, fov, turn)
    assert mx.shape == my.shape == (view.h, view.w) and mx.dtype == my.dtype == np.float32
    for i, j in ((0, 0), (view.w - 1, 0), (0, view.h - 1), (view.w // 2, view.h // 2), (17, 61), (view.w - 1, view.h - 1)):
        yaw, pitch = view_to_angles(view, i + 0.5, j + 0.5)
        u, v = angles_to_fisheye(yaw, pitch, w, h, fov, turn)
        on_seam = abs(abs(angle_between((yaw, pitch), fisheye_to_angles(w * 0.75, h / 2, w, h, fov, turn)) - 90)) < 1e-3
        if not on_seam:
            assert abs(mx[j, i] - (u - 0.5)) < 2e-3 and abs(my[j, i] - (v - 0.5)) < 2e-3   # indices: half a pixel less


@given(yaws, st.floats(-80, 80), turns)
def test_FV1_v360_is_told_the_turn_followed_by_the_view(yaw, pitch, turn):
    y, p, r = v360_view(yaw, pitch, turn)
    assert -180 <= y < 180 and -90 <= p <= 90 and -180 <= r < 180
    got, want = turn_matrix(y, p, r), np.array(turn) @ np.array(turn_matrix(yaw, pitch, 0.0))
    assert np.abs(np.array(got) - want).max() < 1e-9
    if turn == NO_TURN:
        assert abs(arc(y, yaw)) < 1e-9 and abs(p - pitch) < 1e-9 and abs(r) < 1e-9


# --------------------------------------------------------------------------- against ffmpeg itself

S = 256                       # each test circle is 256 pixels: the side-by-side picture is 512x256
FOV = 195.0


def coordinates_picture() -> bytes:
    """A fisheye picture whose pixels SAY where they are: brightness = column, first colour plane
    = row (16 bit, 64 per pixel). Whatever a filter cuts out of it can be read back as places."""
    yy, xx = np.mgrid[0:S, 0:2 * S]
    img = np.zeros((3, S, 2 * S), np.uint16)
    img[0], img[1], img[2] = xx * 64, yy * 64, 32768
    return img.astype("<u2").tobytes()


def through_ffmpeg(vf: str, w: int, h: int, frames: int = 1, extra: list | None = None, cwd=None) -> np.ndarray:
    """Run the coordinates picture through a filter chain: (frames, 2, h, w) source x, y per output pixel."""
    raw = coordinates_picture() * frames
    out = subprocess.run(["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "yuv444p16le", "-s", f"{2 * S}x{S}",
                          "-r", "30", "-i", "-", *(extra or []), "-vf", vf, "-f", "rawvideo", "-pix_fmt", "yuv444p16le", "-"],
                         input=raw, capture_output=True, cwd=cwd)
    assert out.returncode == 0, out.stderr.decode()
    return np.frombuffer(out.stdout, "<u2").reshape(frames, 3, h, w)[:, :2].astype(np.float64) / 64


def view_filters(graph: str) -> str:
    """The part of reel360.render_graph that makes the view, for the coordinates picture: linear
    instead of cubic (a place read back must be a blend of neighbours, nothing sharpened) and
    without the change to 8-bit video levels."""
    return graph.split(";[df]")[1].replace(":interp=cubic", ":interp=linear").replace(",scale=out_range=tv,format=yuv420p[v]", "")


def away_from_seam(view: View, turn) -> np.ndarray:
    """Pixels of the view that are not within a few degrees of where the lenses change (there
    ffmpeg blends the coordinates of two circles: no place can be read back)."""
    front = fisheye_to_angles(2 * S * 0.75, S / 2, 2 * S, S, FOV, turn)
    ok = np.zeros((view.h, view.w), bool)
    for j in range(view.h):
        for i in range(view.w):
            ok[j, i] = abs(angle_between(view_to_angles(view, i + 0.5, j + 0.5), front) - 90) > 4
    return ok


@needs_ffmpeg
@pytest.mark.e2e
@pytest.mark.parametrize("yaw, pitch, vfov, turned", [(0, 0, 80, None), (200, 12, 80, None), (95, -20, 110, None),
                                                      (310, 35, 60, (30, 0, 0)), (40, 5, 80, (-100, 20, 50))])
def test_ffmpeg_v360_cuts_the_view_exactly_where_the_lens_model_says(yaw, pitch, vfov, turned):
    """The render of a reel: v360 input=dfisheye output=flat, told what reel360.view_numbers says.
    Every pixel comes from the fisheye place sphere.fisheye_maps names (within a tenth of a pixel)."""
    turn = turn_matrix(*turned) if turned else NO_TURN
    view = View.of(yaw, pitch, 54, 96, vfov=vfov)
    first = r3.view_numbers((yaw, pitch, vfov), turn, view.w, view.h)
    graph = r3.render_graph("sbs", False, 30, 1, FOV, first, view.w, view.h, None)
    vf = view_filters(graph)
    got = through_ffmpeg(vf, view.w, view.h)[0]
    mx, my = fisheye_maps(view, 2 * S, S, FOV, turn)
    ok = away_from_seam(view, turn)
    err = np.hypot(got[0] - mx, got[1] - my)[ok]
    assert ok.mean() > 0.5 and float(np.percentile(err, 99)) < 0.1 and float(err.max()) < 0.5


@needs_ffmpeg
@pytest.mark.e2e
@pytest.mark.parametrize("turned", [(0, 0, 0), (25, -10, 40)])
def test_the_direct_view_is_the_old_stitch_then_view(turned):
    """The old way, done by ffmpeg and OpenCV as the old code did it: v360 stitches the fisheye
    picture into a 360 picture, sphere.view_maps cuts the view out of that. Against the new way:
    the same view cut straight out of the fisheye picture. Same source place for every pixel,
    within the old way's own interpolation error (two resamplings on a 4 px/degree picture)."""
    import cv2

    from app.insta360 import stitch_filter
    from app.sphere import view_maps
    W, H = 1440, 720
    vf = stitch_filter("sbs", FOV, *turned, False, (W, H)).replace("[0:v:0]", "").replace(",format=yuv420p[v]", "")
    eq = through_ffmpeg(vf, W, H)[0].astype(np.float32)
    turn = turn_matrix(*turned)
    for yaw, pitch in ((20, 5), (200, 10), (120, -15)):
        view = View.of(yaw, pitch, 54, 96, vfov=80)
        old = np.stack([cv2.remap(eq[k], *view_maps(view, W, H), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP) for k in (0, 1)])
        mx, my = fisheye_maps(view, 2 * S, S, FOV, turn)
        ok = away_from_seam(view, turn)
        err = np.hypot(old[0] - mx, old[1] - my)[ok]
        assert ok.mean() > 0.4 and float(np.percentile(err, 99)) < 0.25, (yaw, pitch, float(np.percentile(err, 99)))


@needs_ffmpeg
@pytest.mark.e2e
def test_timed_commands_move_the_view_on_exactly_their_frame(tmp_path):
    """A camera path with a creep, a pan and two cuts, sent to v360 as reel360 writes it (sendcmd
    script, reset_rot): every output frame shows the view that held() put in force for it - the
    frame before a cut still the old view, the frame of the cut already the new one."""
    views = ([(20.0, 5.0, 80.0)] * 3 + [(20.0 + 0.5 * k, 5.0, 80.0) for k in range(1, 4)]       # stands, then pans
             + [(200.0, 10.0, 80.0)] * 2 + [(200.02, 10.0, 80.0)]                                # cut; a creep under `still`
             + [(120.0, -15.0, 105.0)] * 3)                                                      # cut to a wide shot
    changes = r3.held(views)
    first, cmds = r3.commands(changes, NO_TURN, 54, 96)
    assert [j for j, _ in changes] == [0, 3, 4, 5, 6, 9]
    (tmp_path / "view.cmd").write_text(r3.sendcmd(cmds, 30))
    graph = r3.render_graph("sbs", False, 30, len(views), FOV, first, 54, 96, "view.cmd")
    vf = view_filters(graph)
    got = through_ffmpeg(vf, 54, 96, frames=len(views), cwd=tmp_path)
    now = dict(changes)
    in_force = [now[max(j for j in now if j <= k)] for k in range(len(views))]
    for k, v in enumerate(in_force):
        view = View.of(v[0], v[1], 54, 96, vfov=v[2])
        mx, my = fisheye_maps(view, 2 * S, S, FOV)
        ok = away_from_seam(view, NO_TURN)
        err = np.hypot(got[k][0] - mx, got[k][1] - my)[ok]
        assert float(np.percentile(err, 99)) < 0.1, f"frame {k} does not show the view in force {v}"
    assert np.abs(got[5] - got[6]).max() > 50 and np.abs(got[8] - got[9]).max() > 50               # the cuts are cuts
