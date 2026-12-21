"""Insta360 X-series intake: the pure rules of app/insta360.py against random input.

IN1-IN5 (names, groups, layouts), E1 (the Inbox list), I1-I3 (stitch filter, equirect size,
audio offset). No files, no ffmpeg."""
from __future__ import annotations


import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from app.insta360 import (LAYOUTS, InstaName, audio_filter, best_offset, classify_layout, equirect_size,
                          fisheye_size, format_name, group_files, inbox_entries, is_insta360, parse_name,
                          proxy_plan, stitch_filter, stitch_settings)
from app.insta360 import analyse_on

VIDEO_EXT = (".mp4", ".mov", ".mkv", ".m4v", ".webm", ".avi", ".insv", ".lrv")
digits = lambda n: st.text("0123456789", min_size=n, max_size=n)
insta = st.builds(InstaName, st.sampled_from(["VID", "LRV"]), digits(8), digits(6), st.integers(0, 1),
                  st.integers(0, 1), st.integers(0, 99999), st.sampled_from([".insv", ".lrv"]),
                  st.one_of(st.just(0), st.integers(1, 9999)))
# a handful of recordings, so that names often belong together
few = st.builds(InstaName, st.sampled_from(["VID", "LRV"]), st.sampled_from(["20261220", "20261221"]),
                st.sampled_from(["120000", "143000"]), st.integers(0, 1), st.integers(0, 1), st.integers(1, 2),
                st.sampled_from([".insv", ".lrv"]), st.sampled_from([0, 0, 2]))
other = st.one_of(st.text(max_size=30), st.sampled_from([
    "clip.mp4", "VID_20261220_143000_00_001.mp4", "VID_2026122_143000_00_001.insv", "IMG_0001.insv",
    "VID_20261220_143000_20_001.insv", "VID_20261220_143000_00_001.insv.part", "party.lrv",
    "xVID_20261220_143000_00_001.insv", "VID_20261220_143000_00_001 (0).insv", "VID_20261220_143000_00_01.insv"]))


# --------------------------------------------------------------------------- IN1 names

@given(insta)
def test_IN1_a_name_survives_the_round_trip(n):
    assert parse_name(format_name(n)) == n


@given(st.one_of(other, st.integers(), st.none(), st.binary(max_size=8), st.lists(st.text(max_size=3), max_size=2)))
def test_IN1_anything_else_is_none_and_never_raises(x):
    p = parse_name(x)
    assert p is None or (isinstance(x, str) and format_name(p).lower() == _canon(x))


def _canon(name: str) -> str:
    """The name with its sequence number as the camera pads it (3 digits), lower case."""
    import re
    return re.sub(r"_0*(\d{3,})(?=( \(\d+\))?\.\w+$)", r"_\1", name.lower())


@pytest.mark.parametrize("name, parts", [
    ("VID_20261220_143000_00_001.insv", InstaName("VID", "20261220", "143000", 0, 0, 1, ".insv")),
    ("VID_20261220_143000_10_001.insv", InstaName("VID", "20261220", "143000", 1, 0, 1, ".insv")),
    ("LRV_20261220_143000_01_001.lrv", InstaName("LRV", "20261220", "143000", 0, 1, 1, ".lrv")),
    ("LRV_20261220_143000_11_012.insv", InstaName("LRV", "20261220", "143000", 1, 1, 12, ".insv")),
    ("LRV_20261214_211526_11_079.lrv", InstaName("LRV", "20261214", "211526", 1, 1, 79, ".lrv")),      # a real one
    ("vid_20261220_143000_00_001.INSV", InstaName("VID", "20261220", "143000", 0, 0, 1, ".insv")),
    ("VID_20261220_143000_00_001 (2).insv", InstaName("VID", "20261220", "143000", 0, 0, 1, ".insv", 2))])
def test_IN1_examples(name, parts):
    assert parse_name(name) == parts


@pytest.mark.parametrize("name", ["clip.mp4", "VID_20261220_143000_00_001.mp4", "VID_20261220_143000_00_001",
                                  "VID_20261220_143000_20_001.insv", " VID_20261220_143000_00_001.insv",
                                  "VID_20261220_143000_00_001.insv\n", "VID_２０２６1220_143000_00_001.insv", ""])
def test_IN1_near_misses_are_not_insta360_names(name):
    assert parse_name(name) is None


def test_is_insta360_goes_by_the_extension():
    assert is_insta360("party.insv") and is_insta360("X.LRV") and not is_insta360("a.mp4") and not is_insta360(None)


# --------------------------------------------------------------------------- IN2-IN4 groups

@given(st.lists(st.one_of(few.map(format_name), other), max_size=12), st.randoms(use_true_random=False))
def test_IN2_to_IN4_grouping(names, rnd):
    groups = group_files(names)
    members = [f for g in groups for f in g.files]
    assert sorted(members) == sorted({n for n in names if parse_name(n)})                   # IN2
    for g in groups:
        assert g.files and g.name == g.files[0]
        assert all(parse_name(m).kind == "VID" for m in g.masters)                         # IN3
        assert all(parse_name(x).kind == "LRV" for x in ([g.proxy] if g.proxy else []) + list(g.extras))
        assert g.proxy is not None or not g.extras
        assert len({(parse_name(f).date, parse_name(f).time, parse_name(f).seq, parse_name(f).copy)
                    for f in g.files}) == 1                                                 # one recording
        assert [parse_name(m).lens for m in g.masters] == sorted(parse_name(m).lens for m in g.masters)
    assert len({g.key for g in groups}) == len(groups)
    shuffled = list(names)
    rnd.shuffle(shuffled)
    assert group_files(shuffled) == groups                                                  # IN4
    assert group_files(names + names) == groups


def test_groups_of_the_three_cameras():
    x4 = ["VID_20261220_143000_00_001.insv", "LRV_20261220_143000_01_001.lrv"]
    x3 = ["VID_20261220_150000_10_002.insv", "VID_20261220_150000_00_002.insv", "LRV_20261220_150000_01_002.lrv"]
    lone = ["LRV_20261220_160000_01_003.lrv"]
    half = ["VID_20261220_170000_10_004.insv"]
    a, b, c, d = group_files(x4 + x3 + lone + half + ["holiday.mp4"])
    assert (a.masters, a.proxy, a.badge, a.waiting_for) == ((x4[0],), x4[1], "Insta360 · VID+LRV", None)
    assert (b.masters, b.proxy, b.badge) == ((x3[1], x3[0]), x3[2], "Insta360 · 2 lenses+LRV") and b.lenses == (0, 1)
    assert (c.masters, c.proxy, c.name, c.badge) == ((), lone[0], lone[0], "Insta360 · LRV only (low quality)")
    assert d.waiting_for and "_00_" in d.waiting_for            # the front-lens file alone is half a recording
    copy = group_files(x4 + ["VID_20261220_143000_00_001 (2).insv"])
    assert [g.masters for g in copy] == [(x4[0],), ("VID_20261220_143000_00_001 (2).insv",)]   # a copy is its own recording


# --------------------------------------------------------------------------- E1 the Inbox list

@given(st.lists(st.one_of(few.map(format_name), other, st.sampled_from(["a.mp4", "b.MOV", "party.insv", "x.lrv"])),
                max_size=12))
def test_E1_inbox_entries(names):
    entries = inbox_entries(names, VIDEO_EXT)
    files = [f for e in entries for f in e.files]
    videos = {n for n in names if n.lower().endswith(VIDEO_EXT)}
    assert len(files) == len(set(files)) and set(files) == videos           # each video in exactly one entry
    assert [e.name for e in entries] == sorted(e.name for e in entries)
    for e in entries:
        assert e.name == e.files[0]
        if not e.insta360:
            assert e.files == (e.name,) and e.group is None and not is_insta360(e.name)
        else:
            assert all(is_insta360(f) for f in e.files) and e.badge.startswith("Insta360")
            assert e.group["masters"] == list(e.masters) and e.group["proxy"] == e.proxy
            assert e.name == (e.masters[0] if e.masters else e.proxy)
    grouped = {f: g for g in group_files(names) for f in g.files}
    for e in entries:                                                        # a recording is never split
        if e.name in grouped:
            assert e.files == grouped[e.name].files


# --------------------------------------------------------------------------- IN5 layouts

def v(w, h, **kw):
    return {"codec_type": "video", "width": w, "height": h, **kw}


AUDIO = {"codec_type": "audio", "channels": 4}


@pytest.mark.parametrize("files, layout, size", [
    ([[v(5760, 2880), AUDIO]], "sbs", (5760, 2880)),
    ([[v(7680, 3840)]], "sbs", (7680, 3840)),
    ([[v(1024, 512), AUDIO]], "sbs", (1024, 512)),
    ([[v(3840, 3840), v(3840, 3840), AUDIO]], "two_streams", (7680, 3840)),
    ([[v(3840, 3840), v(3840, 3840), v(160, 120, disposition={"attached_pic": 1})]], "two_streams", (7680, 3840)),
    ([[v(2880, 2880), AUDIO], [v(2880, 2880), AUDIO]], "two_files", (5760, 2880)),
    ([[v(3040, 3008)], [v(3040, 3008)]], "two_files", (6080, 3008))])
def test_IN5_known_layouts(files, layout, size):
    assert classify_layout(files) == layout and layout in LAYOUTS
    assert fisheye_size(layout, files) == size


@pytest.mark.parametrize("files, says", [
    ([[v(1920, 1080)], [v(1920, 1080)]], "1920x1080"), ([[v(2880, 2880)]], "ONE lens"), ([[AUDIO]], "no video stream"),
    ([[v(2880, 2880)], [v(1920, 1920)]], "1920x1920"), ([], "no files"),
    ([[v(3840, 3840), v(3840, 3840), v(3840, 3840)]], "3840x3840"),
    ([[v(5760, 2880)], [v(5760, 2880)]], "file 2: 5760x2880")])
def test_IN5_unknown_layouts_say_what_they_saw(files, says):
    with pytest.raises(ValueError, match=says):
        classify_layout(files)


@pytest.mark.parametrize("size", [(640, 360), (1920, 1080), (1080, 1920), (3840, 2160), (2880, 2160), (2560, 1080)])
def test_IN5_a_single_lens_recording_is_flat_not_360(size):
    assert classify_layout([[v(*size), AUDIO]]) == "flat" and "flat" not in LAYOUTS
    with pytest.raises(ValueError, match="no two lenses"):
        stitch_filter("flat")


junk = st.recursive(st.one_of(st.none(), st.booleans(), st.integers(-5, 20000), st.floats(allow_nan=True), st.text(max_size=5)),
                    lambda inner: st.one_of(st.lists(inner, max_size=3), st.dictionaries(st.text(max_size=5), inner, max_size=3)),
                    max_leaves=8)
stream = st.one_of(junk, st.fixed_dictionaries(
    {"codec_type": st.sampled_from(["video", "audio", "data", 7]),
     "width": st.one_of(junk, st.sampled_from([0, 512, 1024, 2880, 3840, 5760, 7680])),
     "height": st.one_of(junk, st.sampled_from([0, 512, 2880, 3840]))}))


@given(st.one_of(junk, st.lists(st.one_of(junk, st.lists(stream, max_size=3)), max_size=3)))
def test_IN5_classify_layout_is_total(files):
    try:
        assert classify_layout(files) in LAYOUTS + ("flat",)
    except ValueError as e:
        assert "not a dual-fisheye layout" in str(e) and ("file 1" in str(e) or "no files" in str(e))


# --------------------------------------------------------------------------- I1 stitch filter

angle = st.floats(-360, 360, allow_nan=False)


@given(st.sampled_from(LAYOUTS), st.floats(120, 240), angle, angle, angle, st.booleans(),
       st.one_of(st.none(), st.tuples(st.integers(4, 7680), st.integers(2, 3840))), st.one_of(st.none(), st.integers(1, 120)))
def test_I1_stitch_filter(layout, fov, yaw, pitch, roll, swap, size, fps):
    f = stitch_filter(layout, fov, yaw, pitch, roll, swap, size, fps)
    assert f.endswith("[v]") and f.count("[v]") == 1 and f.count("v360=") == 1              # I1
    assert "input=dfisheye:output=equirect" in f and "e+" not in f and "e-" not in f      # no 1e-05 for ffmpeg to choke on
    assert ("[1:v:0]" in f) == (layout == "two_files") and ("[0:v:1]" in f) == (layout == "two_streams")
    assert ("hstack" in f) == (layout != "sbs" or swap)
    assert f != stitch_filter(layout, fov, yaw, pitch, roll, not swap, size, fps)           # the lens order matters
    if size:
        assert f":w={size[0]}:h={size[1]}" in f


def test_I1_examples_and_unknown_layout():
    assert stitch_filter("sbs", 193) == ("[0:v:0]v360=input=dfisheye:output=equirect:ih_fov=193:iv_fov=193"
                                    ":yaw=0:pitch=0:roll=0,format=yuv420p[v]")
    assert stitch_filter("two_files", swap=True, fps=30, size=(5760, 2880)).startswith("[1:v:0][0:v:0]hstack[df];[df]v360=")
    with pytest.raises(ValueError, match="no two lenses"):
        stitch_filter("unknown")


# --------------------------------------------------------------------------- I2 equirect size

@given(st.integers(-10, 20000), st.integers(-10, 10000), st.integers(-10, 20000))
def test_I2_equirect_size(w, h, cap):
    W, H = equirect_size(w, h, cap)
    assert W == 2 * H and W % 2 == 0 and H % 2 == 0 and W >= 4                              # I2
    assert W <= max(cap, 4)
    if w >= 4 and h >= 2:
        assert W <= w and H <= h                                                            # never upscaled


def test_I2_examples():
    assert equirect_size(5760, 2880) == (5760, 2880) and equirect_size(7680, 3840) == (7680, 3840)
    assert equirect_size(11520, 5760) == (7680, 3840) and equirect_size(7680, 3840, 3840) == (3840, 1920)
    assert equirect_size(1024, 512) == (1024, 512) and equirect_size(642, 320) == (640, 320)


# --------------------------------------------------------------------------- I3 audio offset

@settings(max_examples=60, deadline=None)
@given(st.integers(0, 2 ** 31), st.integers(-4000, 4000), st.integers(8000, 20000), st.floats(0.0, 0.2))
def test_I3_best_offset_finds_a_known_shift(seed, shift, n, noise):
    rng = np.random.default_rng(seed)
    base = rng.standard_normal(n + 8000)
    a = base[4000:4000 + n]
    b = base[4000 - shift:4000 - shift + n] + noise * rng.standard_normal(n)       # b[k + shift] == a[k]
    assert abs(best_offset(a, b, 4000) - shift) <= 1                                 # I3
    assert best_offset(a, a, 4000) == 0


@given(st.lists(st.floats(-1, 1, allow_nan=False), max_size=50), st.lists(st.floats(-1, 1, allow_nan=False), max_size=50),
       st.integers(-3, 200))
def test_I3_best_offset_is_total(a, b, max_lag):
    d = best_offset(a, b, max_lag)
    assert isinstance(d, int) and abs(d) <= max(0, max_lag)
    assert best_offset(a, a, max_lag) == 0 and best_offset([], b, max_lag) == 0 and best_offset([0.0] * 9, b, max_lag) == 0


@given(st.floats(0, 4000), st.floats(0, 4000), st.one_of(st.none(), st.floats(-100, 100)))
def test_proxy_plan(master, proxy, offset):
    what, shift = proxy_plan(master, proxy, offset)
    assert what in ("proxy", "master")
    if abs(master - proxy) <= 0.5:
        assert (what, shift) == ("proxy", 0.0)            # same length: same timeline
    elif offset is None:
        assert (what, shift) == ("master", 0.0)           # different and not explained: do not trust the proxy
    elif what == "proxy":
        assert shift == offset and abs(shift) <= abs(master - proxy) + 0.5
    else:
        assert shift == 0.0


def test_audio_filter():
    assert audio_filter(4)[0] == "pan=stereo|c0=c0|c1=c0" and "W" in audio_filter(4)[1]
    for ch in (1, 2, 6):
        assert audio_filter(ch)[0] == "aformat=channel_layouts=stereo"


# --------------------------------------------------------------------------- ST1 settings

@given(st.one_of(junk, st.fixed_dictionaries({"insta360": st.one_of(junk, st.dictionaries(
    st.sampled_from(["fisheye_fov", "swap_lenses", "yaw", "pitch", "roll", "view_vfov", "max_width", "analysis", "other"]),
    st.one_of(junk, st.sampled_from(["auto", "proxy", "master", "Proxy"]), st.floats(-500, 20000), st.booleans()), max_size=8))})))
def test_ST1_any_settings_give_usable_values(settings_):
    from app.insta360 import DEFAULTS
    s = stitch_settings(settings_)
    assert s.keys() == DEFAULTS.keys() and all(type(s[k]) is type(DEFAULTS[k]) for k in s)
    assert 150 <= s["fisheye_fov"] <= 240 and 30 <= s["view_vfov"] <= 120 and 640 <= s["max_width"] <= 16384
    assert all(-360 <= s[k] <= 360 for k in ("yaw", "pitch", "roll")) and s["analysis"] in ("auto", "proxy", "master")
    stitch_filter("sbs", s["fisheye_fov"], s["yaw"], s["pitch"], s["roll"], s["swap_lenses"])       # and they stitch
    given = settings_.get("insta360") if isinstance(settings_, dict) and isinstance(settings_.get("insta360"), dict) else {}
    for k, v in given.items():                                      # a usable value is used as it is
        if k in ("yaw", "roll") and isinstance(v, float) and -360 <= v <= 360:
            assert s[k] == v


def test_ST1_defaults_and_examples():
    assert stitch_settings({}) == stitch_settings(None) == {"fisheye_fov": 195.0, "swap_lenses": False, "yaw": 0.0,
                                                           "pitch": 0.0, "roll": 0.0, "view_vfov": 80.0, "max_width": 7680,
                                                           "analysis": "auto", "wide_vfov": 110.0}
    s = stitch_settings({"insta360": {"fisheye_fov": 200, "swap_lenses": True, "yaw": "90", "max_width": 3840.0, "view_vfov": 500}})
    assert (s["fisheye_fov"], s["swap_lenses"], s["yaw"], s["max_width"], s["view_vfov"]) == (200.0, True, 0.0, 3840, 80.0)


def test_the_real_shoot_groups_by_date_time_and_number_not_by_lens_digits():
    """The names of a real card (2026-12-14): masters _00_ / _10_, their proxy _11_."""
    card = ["VID_20261214_211526_00_079.insv", "VID_20261214_211526_10_079.insv", "LRV_20261214_211526_11_079.lrv",
            "LRV_20261214_204613_11_078.lrv", "LRV_20261216_181309_11_083.lrv", "Movie on 12-11-26 at 8.49 PM.mov",
            "__VID_20261214_204613_00_078.insv_Error.txt"]
    a, b, c = group_files(card)
    assert (a.masters, a.proxy) == ((), "LRV_20261214_204613_11_078.lrv")
    assert b.masters == (card[0], card[1]) and b.proxy == card[2] and b.badge == "Insta360 · 2 lenses+LRV"
    assert c.name == "LRV_20261216_181309_11_083.lrv" and c.badge == "Insta360 · LRV only (low quality)"
    assert [e.name for e in inbox_entries(card, VIDEO_EXT)] == [a.name, c.name, "Movie on 12-11-26 at 8.49 PM.mov", b.name]


@given(st.sampled_from(["auto", "proxy", "master"]), st.one_of(st.none(), st.integers(4, 8000)), st.sampled_from([1280, 1920]))
def test_analyse_on(choice, proxy_width, want):
    use = analyse_on(choice, proxy_width, want)
    assert use in ("proxy", "master")
    if proxy_width is None or choice == "master":
        assert use == "master"                                       # no proxy, or told not to
    elif choice == "proxy":
        assert use == "proxy"
    else:
        assert (use == "proxy") == (proxy_width >= want)             # auto: only a proxy that is big enough
    assert analyse_on("auto", 1024, 1920) == "master" and analyse_on("auto", 1920, 1920) == "proxy"   # the real 1024-wide .lrv


def test_the_shipped_settings_are_the_defaults_in_the_code():
    import json
    from pathlib import Path
    from app.insta360 import DEFAULTS
    shipped = json.loads((Path(__file__).resolve().parent.parent / "config" / "settings.json").read_text())
    assert stitch_settings(shipped) == DEFAULTS
    assert {k: v for k, v in shipped["insta360"].items() if k != "note"} == {k: (int(v) if isinstance(v, float) else v)
                                                                             for k, v in DEFAULTS.items()}
