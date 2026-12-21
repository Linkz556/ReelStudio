"""Insta360 footage through Ingest and Reframe, on synthetic recordings (tests/insta360_fixtures.py):
a talking head painted into a 360 room at a known yaw, stored the three ways a camera may store
its two lenses, under the camera's file names. Real ffmpeg and OpenCV, no GPU.

There is no real .insv on this machine: what these tests cannot settle (the true layout, lens
order, fisheye angle and sound channels of an X3 / X4 / X5) is listed in docs/insta360-plan.md."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from tests import insta360_fixtures as fx
from tests.conftest import isolate, needs_ffmpeg

CLIP = fx.sample_clip()
pytestmark = [pytest.mark.e2e, needs_ffmpeg,
              pytest.mark.skipif(CLIP is None, reason=f"samples/{fx.CLIP} is not on this machine")]
SECONDS = 6.0


@pytest.fixture(scope="module")
def rooms(tmp_path_factory):
    """The 360 videos the recordings are made from ("the truth"), by talker yaw; made once."""
    made: dict = {}
    folder = tmp_path_factory.mktemp("rooms")

    def room(yaw: float, listener: float | None = None, pauses: tuple = ()) -> Path:
        key = (yaw, listener, pauses)
        if key not in made:
            made[key] = fx.make_equirect(folder / f"room-{len(made)}.mp4", CLIP, yaw, SECONDS, listener_yaw=listener,
                                         pauses=pauses)
        return made[key]
    return room


@pytest.fixture
def ws(tmp_path, monkeypatch):
    return isolate(monkeypatch, tmp_path / "reel studio")          # a path with a space, on purpose


def use_proxy(ws) -> None:
    """Look for faces on the camera's proxy whatever its size (the synthetic one is 640 wide; "auto"
    would pass it over, as it does the real 1024-wide one)."""
    ws.local.write_text(json.dumps({"insta360": {"analysis": "proxy"}}))


def queue(ws) -> list:
    """What RUN ALL does: one project per Inbox entry."""
    from app.core import VIDEO_EXT, Project
    from app.insta360 import inbox_entries
    entries = inbox_entries([p.name for p in ws.inbox.iterdir()], VIDEO_EXT)
    return [Project.create(ws.inbox / e.name, e.group) for e in entries if not e.waiting_for]


def ingest(project) -> dict:
    from app import pipeline
    from app.steps import ingest as step
    step.run(pipeline.Ctx(project, 1, "ingest"))
    return json.loads((project.dir / "steps" / "01_ingest" / "probe.json").read_text())


def frame(video: Path, t: float, size=(960, 480)) -> np.ndarray:
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(t), "-i", str(video), "-frames:v", "1", "-vf",
                          f"scale={size[0]}:{size[1]}", "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(size[1], size[0]).astype(np.float32)


def streams(video: Path) -> list[dict]:
    out = subprocess.run(["ffprobe", "-v", "error", "-print_format", "json", "-show_streams", str(video)],
                         capture_output=True, text=True, check=True).stdout
    return json.loads(out)["streams"]


# ------------------------------------------------------------------ ingest: the three layouts

@pytest.mark.parametrize("layout, yaw", [("sbs", 200.0), ("two_streams", 355.0), ("two_files", 182.0)])
def test_ingest_stitches_every_layout_into_the_same_360_picture(ws, rooms, layout, yaw):
    truth = rooms(yaw)
    use_proxy(ws)
    n = fx.make_recording(ws.inbox, truth, layout)
    (ws.inbox / "notes.txt").write_text("not footage")
    projects = queue(ws)
    assert len(projects) == 1                                       # VID [+VID] + LRV: one recording, one project
    p = projects[0]
    assert p.state["source_name"] == n["masters"][0] and p.state["insta360"]["proxy"] == n["proxy"]
    probe = ingest(p)

    kept = sorted(f.name for f in (p.dir / "source").iterdir())
    assert kept == sorted(n["masters"] + [n["proxy"]])              # every file moved, under the camera's names
    assert sorted(f.name for f in ws.inbox.iterdir()) == ["notes.txt"]
    assert probe["projection"] == "equirect" and probe["layout"] == layout
    assert (probe["normalized"]["width"], probe["normalized"]["height"]) == (1920, 960)      # 2:1, the lenses' full size
    assert probe["normalized"]["fps"] == 30 and probe["normalized"]["has_audio"]
    assert abs(probe["normalized"]["duration"] - SECONDS) < 0.3
    assert probe["audio_channels_in"] == 2 and probe["proxy_offset"] == 0 and n["proxy"] in probe["analysis_from"]
    st = p.state
    assert st["projection"] == "equirect" and st["insta360"]["layout"] == layout
    assert Path(st["source_path"]) == p.dir / "source" / n["masters"][0]

    step = p.dir / "steps" / "01_ingest"
    v = next(s for s in streams(step / "analysis.mp4") if s["codec_type"] == "video")
    assert (v["width"], v["height"]) == (1920, 960) and not any(s["codec_type"] == "audio" for s in streams(step / "analysis.mp4"))
    assert (step / "equirect.jpg").stat().st_size > 10_000
    # the stitched picture is the room that was recorded: same things in the same places
    for video, tol in ((step / "normalized.mp4", 6.0), (step / "analysis.mp4", 9.0)):
        diff = np.abs(frame(video, 3.0) - frame(truth, 3.0))
        assert float(diff.mean()) < tol, f"{video.name}: mean difference {diff.mean():.1f}"
    labels = [a["label"] for a in st["steps"]["ingest"]["artifacts"]]
    assert any("360° picture" in l for l in labels) and any("faces" in l for l in labels)

    ingest(p)                                                        # running it again moves nothing and still works
    assert sorted(f.name for f in (p.dir / "source").iterdir()) == kept


def test_swap_lenses_and_yaw_settings_turn_the_picture(ws, rooms):
    truth = rooms(200.0)
    fx.make_recording(ws.inbox, truth, "sbs", proxy=False)
    ws.local.write_text(json.dumps({"insta360": {"swap_lenses": True}}))
    p = queue(ws)[0]
    probe = ingest(p)
    out = p.dir / "steps" / "01_ingest" / "normalized.mp4"
    assert probe["stitch"]["swap_lenses"] is True and probe["analysis_from"] == "the master"
    swapped, real = frame(out, 3.0), frame(truth, 3.0)
    assert float(np.abs(swapped - real).mean()) > 6.0               # the other lens in front: not the same picture ...
    assert float(np.abs(np.roll(swapped, 480, axis=1) - real).mean()) < 6.0     # ... but the room turned half way round
    assert not (p.dir / "steps" / "01_ingest" / "analysis.mp4").exists()        # 1920 wide: faces are found on it directly


def test_four_channel_sound_becomes_stereo_from_the_first_channel(ws, rooms):
    fx.make_recording(ws.inbox, rooms(200.0), "sbs", proxy=False, audio_channels=4)
    p = queue(ws)[0]
    probe = ingest(p)
    assert probe["audio_channels_in"] == 4
    out = p.dir / "steps" / "01_ingest" / "normalized.mp4"
    a = next(s for s in streams(out) if s["codec_type"] == "audio")
    assert a["channels"] == 2 and int(a["sample_rate"]) == 48000
    pcm = np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-i", str(out), "-f", "f32le", "-ac", "2", "-"],
                                       capture_output=True, check=True).stdout, np.float32).reshape(-1, 2)
    assert float(np.abs(pcm[:, 0]).mean()) > 1e-3 and float(np.abs(pcm[:, 0] - pcm[:, 1]).mean()) < 1e-3   # W on both sides
    log = (p.dir / "steps" / "01_ingest" / "log.txt").read_text()
    assert "4 channels (ambisonic)" in log


def test_a_proxy_that_starts_late_is_lined_up_by_its_sound(ws, rooms):
    truth = rooms(200.0)
    use_proxy(ws)
    fx.make_recording(ws.inbox, truth, "sbs", proxy_trim=1.0)       # the proxy lacks the first second
    p = queue(ws)[0]
    probe = ingest(p)
    assert probe["proxy_offset"] == pytest.approx(-1.0, abs=0.05)    # I3, on real sound
    step = p.dir / "steps" / "01_ingest"
    v = next(s for s in streams(step / "analysis.mp4") if s["codec_type"] == "video")
    assert abs(float(v["duration"]) - SECONDS) < 0.3
    assert float(np.abs(frame(step / "analysis.mp4", 4.0) - frame(truth, 4.0)).mean()) < 9.0     # same moment, same picture


def test_a_proxy_that_cannot_be_used_never_fails_the_step(ws, rooms):
    n = fx.make_recording(ws.inbox, rooms(200.0), "sbs")
    (ws.inbox / n["proxy"]).write_bytes(b"not a video at all")
    p = queue(ws)[0]
    probe = ingest(p)
    assert probe["analysis_from"] == "the master" and probe["projection"] == "equirect"
    assert "could not be read" in (p.dir / "steps" / "01_ingest" / "log.txt").read_text()


def test_a_small_proxy_is_passed_over_and_the_master_gives_the_small_copy(ws, rooms):
    """The default ("auto"): a 640-wide proxy is too small to read a mouth on. With a master wider
    than 1920 the small copy comes out of the stitch itself."""
    truth = rooms(200.0)
    n = fx.make_recording(ws.inbox, truth, "sbs")
    p = queue(ws)[0]
    probe = ingest(p)
    step = p.dir / "steps" / "01_ingest"
    assert probe["analysis_from"] == "the master" and not (step / "analysis.mp4").exists()    # 1920 wide: used directly
    assert "only 640 wide" in (step / "log.txt").read_text() and (p.dir / "source" / n["proxy"]).is_file()

    big = fx.make_recording(ws.inbox, truth, "sbs", seq=2, size=2560)
    q = queue(ws)[0]
    probe = ingest(q)
    step = q.dir / "steps" / "01_ingest"
    assert (probe["normalized"]["width"], probe["normalized"]["height"]) == (2560, 1280) and big["proxy"]
    v = next(s for s in streams(step / "analysis.mp4") if s["codec_type"] == "video")
    assert (v["width"], v["height"]) == (1920, 960) and abs(float(v["duration"]) - SECONDS) < 0.3
    assert float(np.abs(frame(step / "analysis.mp4", 3.0) - frame(truth, 3.0)).mean()) < 6.0


def test_a_lone_lrv_is_accepted_with_a_warning(ws, rooms):
    n = fx.make_recording(ws.inbox, rooms(200.0), "sbs")
    (ws.inbox / n["masters"][0]).unlink()
    p = queue(ws)[0]
    assert p.state["source_name"] == n["proxy"] and p.state["insta360"]["masters"] == []
    probe = ingest(p)
    assert (probe["normalized"]["width"], probe["normalized"]["height"]) == (640, 320) and probe["layout"] == "sbs"
    assert "low-resolution proxy" in (p.dir / "steps" / "01_ingest" / "log.txt").read_text()


def test_a_single_lens_recording_goes_down_the_ordinary_path(ws):
    """The camera's one-lens mode: Insta360 names, an ordinary 16:9 picture (real ones: 640x360 .lrv)."""
    from tests.conftest import make_video
    make_video(ws.inbox / "tmp.mp4", seconds=2, size="640x360", fps=15)
    (ws.inbox / "tmp.mp4").rename(ws.inbox / "LRV_20261216_181309_11_083.lrv")
    p = queue(ws)[0]
    probe = ingest(p)
    assert "projection" not in probe and "projection" not in p.state and p.state["insta360"]["layout"] == "flat"
    assert (probe["normalized"]["width"], probe["normalized"]["height"], probe["normalized"]["fps"]) == (640, 360, 30)
    assert (p.dir / "source" / "LRV_20261216_181309_11_083.lrv").is_file() and list(ws.inbox.iterdir()) == []
    log = (p.dir / "steps" / "01_ingest" / "log.txt").read_text()
    assert "single-lens recording" in log and "low-resolution proxy" in log
    assert not (p.dir / "steps" / "01_ingest" / "analysis.mp4").exists()


def test_one_lens_of_an_x3_recording_is_explained_not_stitched(ws, rooms):
    n = fx.make_recording(ws.inbox, rooms(200.0), "two_files", proxy=False)
    (ws.inbox / n["masters"][1]).unlink()                           # only the _00_ file arrived
    p = queue(ws)[0]
    with pytest.raises(RuntimeError, match="ONE lens.*other lens file"):
        ingest(p)
    (ws.inbox / n["masters"][0]).unlink(missing_ok=True)
    fx.make_recording(ws.inbox, rooms(200.0), "two_files", proxy=False, seq=2)
    (ws.inbox / fx.names("two_files", 2)["masters"][0]).unlink()    # only the _10_ file: not even offered
    assert queue(ws) == []


# ------------------------------------------------------------------ reframe: follow the talker round the sphere

def reframe(project, voices=None, monkeypatch=None, transcript=None) -> dict:
    """Ingest, a canned transcript (no WhisperX here), then the real Reframe step."""
    from app import pipeline
    from app.core import write_json
    from app.steps import reframe as step
    from tests.fakes import fake_transcript
    ingest(project)
    names = pipeline.STEP_NAMES
    write_json(project.step_dir(names.index("transcribe") + 1, "transcribe") / "transcript.json", transcript or fake_transcript(SECONDS))
    if monkeypatch is not None:
        import app.voices
        monkeypatch.setattr(app.voices, "sentence_voices", lambda src, segments, log: voices(segments) if voices else None)
    from app import audit
    ctx = pipeline.Ctx(project, names.index("reframe") + 1, "reframe")
    audit.begin(ctx.dir, "reframe", None, False, {})                # the audit trail, as the pipeline keeps it
    try:
        step.run(ctx)
    finally:
        audit.end("done", 0.0)
    return json.loads((project.dir / "steps" / f"{names.index('reframe') + 1:02d}_reframe" / "crop_track.json").read_text())


def yaw_errors(track: dict, yaw: float) -> list[float]:
    from app.sphere import arc
    return [abs(arc(p["yaw"], yaw)) for p in track["track"] if p["speaker"] is not None]


def face_in(video: Path, t: float):
    """(x, y, width) of the largest face in a frame of the reel, as fractions - or None."""
    import cv2

    from app.core import ASSETS
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, img = cap.read()
    cap.release()
    assert ok
    h, w = img.shape[:2]
    small = cv2.resize(img, (360, 640))
    det = cv2.FaceDetectorYN.create(str(ASSETS / "models" / "yunet.onnx"), "", (360, 640), 0.6, 0.3, 50)
    _, faces = det.detect(small)
    if faces is None:
        return None
    f = max(faces, key=lambda f: f[2])
    return (f[0] + f[2] / 2) / 360, (f[1] + f[3] / 2) / 640, f[2] / 360


@pytest.mark.parametrize("layout, yaw", [("sbs", 200.0), ("two_streams", 355.0), ("two_files", 182.0)])
def test_reframe_follows_the_talker_wherever_they_sit(ws, rooms, layout, yaw, record_property):
    """The talker at yaw 200 (behind the camera), at 355 (across the tracker's seam: x wraps there)
    and at 182 (across the edge of the 360 picture itself) - one per layout."""
    if layout == "sbs":
        use_proxy(ws)                                               # one of the three on the 640-wide proxy
    fx.make_recording(ws.inbox, rooms(yaw), layout)
    p = queue(ws)[0]
    track = reframe(p)
    assert track["projection"] == "equirect" and track["vfov"] == 80 and (track["width"], track["height"]) == (1920, 960)
    errors = yaw_errors(track, yaw)
    assert len(errors) >= 0.9 * len(track["track"]) > 25            # the face was found ...
    record_property("max_yaw_error_deg", round(max(errors), 2))
    print(f"\n{layout}: talker at yaw {yaw:g}, camera yaw error max {max(errors):.2f} deg, mean {np.mean(errors):.2f} deg")
    assert max(errors) <= 15                                        # ... and the camera stays on it
    assert {p_["speaker"] for p_ in track["track"]} <= {None, 0}
    assert all(0 <= p_["x"] < 1 and abs(p_["x"] * 360 - p_["yaw"]) < 0.05 for p_ in track["track"])

    out = p.dir / "steps" / "04_reframe" / "reframed.mp4"
    v = next(s for s in streams(out) if s["codec_type"] == "video")
    assert (v["width"], v["height"]) == (1080, 1920) and abs(float(v["duration"]) - SECONDS) < 0.3
    assert any(s["codec_type"] == "audio" for s in streams(out))
    for t in (1.0, 3.0, 5.0):                                       # the reel shows the talker, upright, at the headroom line
        face = face_in(out, t)
        assert face is not None, f"no face in the reel at {t}s"
        assert abs(face[0] - 0.5) < 0.12 and abs(face[1] - 0.36) < 0.10 and face[2] > 0.15, face


def test_a_still_listener_elsewhere_in_the_room_does_not_get_the_camera(ws, rooms, monkeypatch):
    """Two people, 150 degrees apart; only one of them talks: three sentences with a second of
    silence between (the talker holds still then - a mouth is measured against its own silence).
    One voice, linked to the face that moves with it."""
    yaw, listener = 200.0, 350.0
    said = [(0.2, 1.4), (2.4, 3.6), (4.6, 5.8)]
    fx.make_recording(ws.inbox, rooms(yaw, listener, ((1.4, 2.4), (3.6, 4.6))), "sbs")
    transcript = {"language": "en", "duration": SECONDS, "segments": [
        {"id": i, "start": a, "end": b, "text": "one two three four",
         "words": [{"w": w, "s": round(a + k * 0.3, 2), "e": round(a + k * 0.3 + 0.28, 2)} for k, w in enumerate("one two three four".split())]}
        for i, (a, b) in enumerate(said)]}
    p = queue(ws)[0]
    track = reframe(p, voices=lambda segments: [0] * len(segments), monkeypatch=monkeypatch, transcript=transcript)
    errors = yaw_errors(track, yaw)
    print(f"\nwith a listener at yaw {listener:g}: camera yaw error max {max(errors):.2f} deg")
    assert len(errors) > 25 and max(errors) <= 15
    log = (p.dir / "steps" / "04_reframe" / "log.txt").read_text()
    assert "2 person track(s) round the sphere" in log and "voice 0 = person" in log and "at most 2 at once" in log


def test_a_locked_track_is_honoured_on_360_footage(ws, rooms):
    fx.make_recording(ws.inbox, rooms(200.0), "sbs", proxy=False)
    p = queue(ws)[0]
    track = reframe(p)
    path = p.dir / "steps" / "04_reframe" / "crop_track.json"
    track["locked"] = True
    track["track"] = [{"t": 0.0, "x": 350 / 360, "y": 0.47, "speaker": 0}]      # look at the empty wall instead
    path.write_text(json.dumps(track))
    from app import pipeline
    from app.steps import reframe as step
    step.run(pipeline.Ctx(p, 4, "reframe"))
    assert json.loads(path.read_text())["track"] == track["track"]
    assert face_in(p.dir / "steps" / "04_reframe" / "reframed.mp4", 3.0) is None


# ------------------------------------------------------------------ clips of a long 360 recording

def test_a_clip_cut_from_a_360_recording_is_360_footage_too(ws, rooms):
    """Clip & Cut makes child projects from the stitched video: they inherit projection "equirect",
    so their own Reframe cuts a view out of the sphere instead of cropping the 2:1 picture."""
    from app import clips, pipeline
    from app.core import Project
    from tests.fakes import fake_transcript
    yaw = 200.0
    fx.make_recording(ws.inbox, rooms(yaw), "sbs", proxy=False)
    parent = queue(ws)[0]
    ingest(parent)
    tr = fake_transcript(SECONDS)
    split_dir = parent.step_dir(3, "split")
    clip = {"title": "Second half", "pieces": [[tr["segments"][1]["start"], tr["segments"][3]["end"]]], "ids": [1, 2, 3]}
    slug = clips.make_child(parent, split_dir, parent.dir / "steps" / "01_ingest", tr, clip, 0, 30, log=lambda m: None)
    child = Project(slug)
    assert child.state["projection"] == "equirect" and "insta360" not in child.state
    probe = ingest(child)
    assert probe["projection"] == "equirect" and (probe["normalized"]["width"], probe["normalized"]["height"]) == (1920, 960)
    from app.core import write_json
    from app.steps import reframe as step
    write_json(child.step_dir(2, "transcribe") / "transcript.json",
               json.loads((child.dir / "source" / "transcript.json").read_text()))
    step.run(pipeline.Ctx(child, 4, "reframe"))
    track = json.loads((child.dir / "steps" / "04_reframe" / "crop_track.json").read_text())
    assert track["projection"] == "equirect" and max(yaw_errors(track, yaw)) <= 15
    face = face_in(child.dir / "steps" / "04_reframe" / "reframed.mp4", 1.5)
    assert face is not None and abs(face[0] - 0.5) < 0.12


def test_a_clip_of_an_ordinary_video_stays_ordinary(ws):
    from app import clips
    from app.core import Project
    from tests.conftest import make_video
    from tests.fakes import fake_transcript
    p = Project.create(make_video(ws.inbox / "flat.mp4", seconds=4, size="640x360"))
    ingest(p)
    tr = fake_transcript(4.0)
    slug = clips.make_child(p, p.step_dir(3, "split"), p.dir / "steps" / "01_ingest", tr,
                            {"title": "x", "pieces": [[0.3, 2.0]], "ids": [0, 1]}, 0, 30, log=lambda m: None)
    assert "projection" not in Project(slug).state and "projection" not in ingest(Project(slug))


# ------------------------------------------------------------------ not sure who talks: a wide shot

def faces_in(video: Path, t: float) -> list:
    """Every face in a frame of the reel: (x, y, width) as fractions, left to right."""
    import cv2

    from app.core import ASSETS
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, img = cap.read()
    cap.release()
    assert ok
    det = cv2.FaceDetectorYN.create(str(ASSETS / "models" / "yunet.onnx"), "", (540, 960), 0.6, 0.3, 50)
    _, faces = det.detect(cv2.resize(img, (540, 960)))
    return sorted(((f[0] + f[2] / 2) / 540, (f[1] + f[3] / 2) / 960, f[2] / 540) for f in (faces if faces is not None else []))


def quiet_scene(ws, rooms, monkeypatch, yaw: float, other: float, margin: float | None = None):
    """Two people; a voice is heard, but neither of them moves at all (both frozen): there is no way
    to tell whose voice it is. margin: ask for a lead no evidence can have (the scene is then about
    the wide picture alone, whatever the video compression does to two still faces)."""
    if margin is not None:
        from app.steps import reframe as step
        monkeypatch.setattr(step, "LINK_MARGIN", margin)
    said = [(0.2, 1.8), (2.4, 3.8), (4.4, 5.8)]
    fx.make_recording(ws.inbox, rooms(yaw, other, ((0.0, SECONDS),)), "sbs", proxy=False)
    transcript = {"language": "en", "duration": SECONDS, "segments": [
        {"id": i, "start": a, "end": b, "text": "one two three four",
         "words": [{"w": w, "s": round(a + k * 0.3, 2), "e": round(a + k * 0.3 + 0.28, 2)} for k, w in enumerate("one two three four".split())]}
        for i, (a, b) in enumerate(said)]}
    p = queue(ws)[0]
    track = reframe(p, voices=lambda segments: [0] * len(segments), monkeypatch=monkeypatch, transcript=transcript)
    return p, track


def test_a_voice_without_a_clear_face_gets_a_wide_shot_of_both_people(ws, rooms, monkeypatch):
    """28 degrees apart: one picture, wider than usual, holds both - nobody is singled out."""
    from app.sphere import arc, in_view, shot_view
    yaw, other = 200.0, 228.0
    p, track = quiet_scene(ws, rooms, monkeypatch, yaw, other)
    step = p.dir / "steps" / "04_reframe"
    log = (step / "log.txt").read_text()
    assert "voice 0 = nobody for sure" in log and "wide shot(s) where the talker could not be named" in log
    wide = [q for q in track["track"] if q.get("wide") is not None]
    assert len(wide) >= 0.9 * len(track["track"]) and track["wide_vfov"] == 110
    assert all(q["speaker"] is None and sorted(q["wide"]) == [0, 1] for q in wide)   # both people, nobody singled out
    assert len({q["vfov"] for q in wide}) == 1 and 80 <= wide[0]["vfov"] <= 110
    for q in wide:
        assert abs(arc(q["yaw"], 214.0)) < 4                                         # half way between them
        view = shot_view(q["yaw"], q["pitch"], q["vfov"], 1080, 1920)
        assert in_view(view, yaw, 5.0, 8.0) and in_view(view, other, 5.0, 8.0)        # WV3: both in the picture
    for t in (1.0, 3.0, 5.0):
        seen = faces_in(step / "reframed.mp4", t)
        assert len(seen) == 2 and seen[0][0] < 0.5 < seen[1][0], seen                # the reel really shows both faces
    from app import audit
    wides = [e for e in audit.load(step / "audit.jsonl") if e.get("kind") == "decision" and str(e.get("what", "")).startswith("wide shot")]
    assert len(wides) == 3 and all("no clear face" in e["why"] and e["evidence"]["people"] for e in wides)


def test_people_too_far_apart_for_one_picture_get_the_widest_picture_of_the_likelier_one(ws, rooms, monkeypatch):
    """150 degrees apart: no 9:16 picture holds both. The likelier person is shown at the widest
    field of view the settings allow (insta360.wide_vfov, here 95) - still not a close shot."""
    ws.local.write_text(json.dumps({"insta360": {"wide_vfov": 95}}))
    p, track = quiet_scene(ws, rooms, monkeypatch, 200.0, 350.0, margin=99.0)
    wide = [q for q in track["track"] if q.get("wide") is not None]
    assert len(wide) >= 0.9 * len(track["track"]) and track["wide_vfov"] == 95
    assert all(len(q["wide"]) == 1 and q["vfov"] == 95 and q["speaker"] is None for q in wide)
    assert len({tuple(q["wide"]) for q in wide}) == 1                               # one steady shot, no jumping between them
    seen = faces_in(p.dir / "steps" / "04_reframe" / "reframed.mp4", 3.0)
    assert len(seen) == 1 and seen[0][2] < 0.30                                     # smaller than in a close shot


def test_a_hand_edited_wide_track_is_rendered_with_its_field_of_view(ws, rooms):
    """crop_track.json stays editable: vfov per sample, and a cut wherever speaker or wide changes."""
    fx.make_recording(ws.inbox, rooms(200.0, 228.0), "sbs", proxy=False)
    p = queue(ws)[0]
    track = reframe(p)
    path = p.dir / "steps" / "04_reframe" / "crop_track.json"
    track["locked"] = True
    track["track"] = [{"t": 0.0, "x": 200 / 360, "y": 0.47, "speaker": 0, "vfov": 60},
                      {"t": 3.0, "x": 214 / 360, "y": 0.47, "speaker": None, "wide": [0, 1], "vfov": 105}]
    path.write_text(json.dumps(track))
    from app import pipeline
    from app.steps import reframe as step
    step.run(pipeline.Ctx(p, 4, "reframe"))
    out = p.dir / "steps" / "04_reframe" / "reframed.mp4"
    close, both = faces_in(out, 1.5), faces_in(out, 4.5)
    assert len(close) == 1 and len(both) == 2 and close[0][2] > 1.5 * max(f[2] for f in both)
    assert len(faces_in(out, 2.9)) == 1                                             # a cut at 3.0 s, not a zoom
