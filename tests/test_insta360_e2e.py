"""Insta360 footage through Ingest and Reframe, on synthetic recordings (tests/insta360_fixtures.py):
a talking head painted into a 360 room at a known yaw, stored the three ways a camera may store
its two lenses, under the camera's file names. Real ffmpeg and OpenCV, no GPU.

Nothing is stitched as a whole: Ingest writes the sound, one still and probe.json; a clip is the
camera's files again (hard links) plus its pieces; Reframe reads the pieces' frames directly.
What synthetic files cannot settle is checked on a real card in tests/test_insta360_real.py."""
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

    def room(yaw: float, listener: float | None = None, pauses: tuple = (), seconds: float = SECONDS) -> Path:
        key = (yaw, listener, pauses, seconds)
        if key not in made:
            made[key] = fx.make_equirect(folder / f"room-{len(made)}.mp4", CLIP, yaw, seconds, listener_yaw=listener,
                                         pauses=pauses)
        return made[key]
    return room


@pytest.fixture
def ws(tmp_path, monkeypatch):
    return isolate(monkeypatch, tmp_path / "reel studio")          # a path with a space, on purpose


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


def frame(video: Path, t: float | None, size=(960, 480)) -> np.ndarray:
    """One frame of a video (t seconds in) or a picture (t None), grey, at `size`."""
    raw = subprocess.run(["ffmpeg", "-v", "error", *(["-ss", str(t)] if t is not None else []), "-i", str(video), "-frames:v", "1", "-vf",
                          f"scale={size[0]}:{size[1]}", "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(size[1], size[0]).astype(np.float32)


def streams(video: Path) -> list[dict]:
    out = subprocess.run(["ffprobe", "-v", "error", "-print_format", "json", "-show_streams", str(video)],
                         capture_output=True, text=True, check=True).stdout
    return json.loads(out)["streams"]


# ------------------------------------------------------------------ ingest: the three layouts

@pytest.mark.parametrize("layout, yaw", [("sbs", 200.0), ("two_streams", 355.0), ("two_files", 182.0)])
def test_ingest_moves_the_recording_and_stitches_nothing_but_one_still(ws, rooms, layout, yaw):
    truth = rooms(yaw)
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
    assert probe["projection"] == "dfisheye" and probe["layout"] == layout and probe["lenses"] == n["masters"]
    assert probe["fisheye"] == [1920, 960] and probe["rate"] == [30, 1] and "normalized" not in probe
    assert probe["pieces"] == [[0, probe["frames"]]] and abs(probe["frames"] - SECONDS * 30) <= 6     # the whole recording
    assert abs(probe["duration"] - SECONDS) < 0.3 and probe["audio_channels_in"] == 2
    st = p.state
    assert st["projection"] == "dfisheye" and st["insta360"]["layout"] == layout
    assert Path(st["source_path"]) == p.dir / "source" / n["masters"][0]

    step = p.dir / "steps" / "01_ingest"
    made = sorted(f.name for f in step.iterdir())
    assert not [f for f in made if f.endswith(".mp4")]              # no stitched video, no small copy: nothing to wait for
    a = [s for s in streams(step / "sound.m4a")]
    assert [s["codec_type"] for s in a] == ["audio"] and a[0]["channels"] == 2 and abs(float(a[0]["duration"]) - SECONDS) < 0.3
    assert (step / "equirect.jpg").stat().st_size > 10_000
    # the one stitched picture is the room that was recorded: same things in the same places
    diff = np.abs(frame(step / "equirect.jpg", None) - frame(truth, probe["duration"] / 2))
    assert float(diff.mean()) < 6.0, f"mean difference {diff.mean():.1f}"
    labels = [a["label"] for a in st["steps"]["ingest"]["artifacts"]]
    assert any("360° picture" in l for l in labels) and any("sound" in l for l in labels)

    ingest(p)                                                        # running it again moves nothing and still works
    assert sorted(f.name for f in (p.dir / "source").iterdir()) == kept


def test_swap_lenses_and_yaw_settings_turn_the_picture(ws, rooms):
    truth = rooms(200.0)
    fx.make_recording(ws.inbox, truth, "sbs", proxy=False)
    ws.local.write_text(json.dumps({"insta360": {"swap_lenses": True}}))
    p = queue(ws)[0]
    probe = ingest(p)
    assert probe["stitch"]["swap_lenses"] is True
    swapped, real = frame(p.dir / "steps" / "01_ingest" / "equirect.jpg", None), frame(truth, probe["duration"] / 2)
    assert float(np.abs(swapped - real).mean()) > 6.0               # the other lens in front: not the same picture ...
    assert float(np.abs(np.roll(swapped, 480, axis=1) - real).mean()) < 6.0     # ... but the room turned half way round


def test_four_channel_sound_becomes_stereo_from_the_first_channel(ws, rooms):
    fx.make_recording(ws.inbox, rooms(200.0), "sbs", proxy=False, audio_channels=4)
    p = queue(ws)[0]
    probe = ingest(p)
    assert probe["audio_channels_in"] == 4
    out = p.dir / "steps" / "01_ingest" / "sound.m4a"
    a = next(s for s in streams(out) if s["codec_type"] == "audio")
    assert a["channels"] == 2 and int(a["sample_rate"]) == 48000
    pcm = np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-i", str(out), "-f", "f32le", "-ac", "2", "-"],
                                       capture_output=True, check=True).stdout, np.float32).reshape(-1, 2)
    assert float(np.abs(pcm[:, 0]).mean()) > 1e-3 and float(np.abs(pcm[:, 0] - pcm[:, 1]).mean()) < 1e-3   # W on both sides
    log = (p.dir / "steps" / "01_ingest" / "log.txt").read_text()
    assert "4 channels (ambisonic)" in log


def test_the_proxy_is_kept_but_never_needed(ws, rooms):
    """With its master there, the .lrv is only moved along: faces are looked for on the master's
    own frames. A proxy that is not even a video fails nothing."""
    n = fx.make_recording(ws.inbox, rooms(200.0), "sbs")
    (ws.inbox / n["proxy"]).write_bytes(b"not a video at all")
    p = queue(ws)[0]
    probe = ingest(p)
    assert probe["projection"] == "dfisheye" and probe["lenses"] == n["masters"]
    assert (p.dir / "source" / n["proxy"]).read_bytes() == b"not a video at all"


def test_a_lone_lrv_is_accepted_with_a_warning(ws, rooms):
    n = fx.make_recording(ws.inbox, rooms(200.0), "sbs")
    (ws.inbox / n["masters"][0]).unlink()
    p = queue(ws)[0]
    assert p.state["source_name"] == n["proxy"] and p.state["insta360"]["masters"] == []
    probe = ingest(p)
    assert probe["fisheye"] == [640, 320] and probe["layout"] == "sbs" and probe["lenses"] == [n["proxy"]]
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
    fx.make_recording(ws.inbox, rooms(yaw), layout)
    p = queue(ws)[0]
    track = reframe(p)
    assert track["projection"] == "equirect" and track["vfov"] == 80 and (track["width"], track["height"]) == (1920, 960)
    assert not list((p.dir / "steps").rglob("normalized.mp4"))      # the view came straight from the camera's files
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
    """Two people, 150 degrees apart; only one of them talks: seven sentences with a good second
    of silence between (the talker holds still then - a mouth is measured against its own
    silence). Twenty seconds are enough to know whose voice it is (app/links360.py: 3 s of the
    voice and 3 s without it, over 3 sentences, for every track of the talker): wherever the
    voice gets a face it is the face that moves with it, and the still listener is never shown."""
    from app.sphere import arc
    yaw, listener, seconds = 200.0, 350.0, 20.0
    said = [(0.2 + 2.8 * k, 1.8 + 2.8 * k) for k in range(7)]
    pauses = tuple((b, b + 1.2) for _, b in said)
    fx.make_recording(ws.inbox, rooms(yaw, listener, pauses, seconds), "sbs")
    transcript = {"language": "en", "duration": seconds, "segments": [
        {"id": i, "start": a, "end": b, "text": "one two three four",
         "words": [{"w": w, "s": round(a + k * 0.4, 2), "e": round(a + k * 0.4 + 0.38, 2)} for k, w in enumerate("one two three four".split())]}
        for i, (a, b) in enumerate(said)]}
    p = queue(ws)[0]
    track = reframe(p, voices=lambda segments: [0] * len(segments), monkeypatch=monkeypatch, transcript=transcript)
    log = (p.dir / "steps" / "04_reframe" / "log.txt").read_text()
    print("\n" + "\n".join(line for line in log.splitlines() if "voice" in line or "track(s)" in line or "wide" in line))
    assert "by mouth" in log and "at most 2 at once" in log and "round the sphere in 1 piece(s)" in log
    close = [q for q in track["track"] if q["speaker"] is not None]
    assert len(close) >= 0.5 * len(track["track"]) > 50                              # most of it: a close-up ...
    assert max(abs(arc(q["yaw"], yaw)) for q in close) <= 15                         # ... of the talker, every time
    for q in track["track"]:                                                         # a wide shot is never built round
        assert q.get("wide") is None or abs(arc(q["yaw"], listener)) > 40            # the listener either
    assert all(q["piece"] == 0 for q in track["track"])
    kept = p.dir / "steps" / "04_reframe"                           # not a clip: the project is its own recording
    assert (kept / "faces.json").is_file() and (kept / "links.json").is_file()
    answer = json.loads((kept / "links.json").read_text())["data"]
    assert all(how == "mouth" for _, _, _, how in answer["scores"])
    assert sum(a["person"] is not None for a in answer["sentences"]) >= 4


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

def test_a_clip_of_a_360_recording_is_its_files_and_its_pieces_not_a_video(ws, rooms):
    """Find Clips on 360 footage cuts and encodes nothing: the child gets the recording's files as
    hard links (the same bytes on disk) and the pieces it is made of, on the camera's frame grid.
    Its Ingest cuts the clip's sound; its Reframe reads only the pieces."""
    from app import clips, pipeline
    from app.core import Project, write_json
    from app.steps import reframe as step
    from tests.fakes import fake_transcript
    yaw = 200.0
    n = fx.make_recording(ws.inbox, rooms(yaw), "two_files", proxy=False)
    parent = queue(ws)[0]
    ingest(parent)
    tr = fake_transcript(SECONDS)
    segs = tr["segments"]
    split_dir = parent.step_dir(3, "split")
    clip = {"title": "First and last", "pieces": [[segs[0]["start"], segs[0]["end"]], [segs[2]["start"], segs[3]["end"]]],
            "ids": [0, 2, 3]}
    slug = clips.make_child(parent, split_dir, parent.dir / "steps" / "01_ingest", tr, clip, 0, 30, log=lambda m: None)
    child = Project(slug)
    group = child.state["insta360"]
    assert child.state["projection"] == "dfisheye" and group["masters"] == n["masters"] and group["from"] == parent.slug
    files = sorted(f.name for f in (child.dir / "source").iterdir())
    assert files == sorted(n["masters"] + ["transcript.json"])      # no clip video
    for m in n["masters"]:                                          # the same file, not a copy
        assert (child.dir / "source" / m).stat().st_ino == (parent.dir / "source" / m).stat().st_ino
    pieces = group["pieces"]
    want = [[segs[0]["start"] - clips.PAD, segs[0]["end"] + clips.PAD], [segs[2]["start"] - clips.PAD, segs[3]["end"] + clips.PAD]]
    assert len(pieces) == 2 and all(abs(fs - max(a, 0) * 30) <= 1 and abs(fe - b * 30) <= 1 for (fs, fe), (a, b) in zip(pieces, want))
    total = sum(fe - fs for fs, fe in pieces)
    new = json.loads((child.dir / "source" / "transcript.json").read_text())
    assert new["duration"] == pytest.approx(total / 30) and [g["src_id"] for g in new["segments"]] == [0, 2, 3]

    probe = ingest(child)
    assert probe["projection"] == "dfisheye" and probe["pieces"] == pieces and probe["duration"] == pytest.approx(total / 30, abs=1e-3)
    sound = next(s for s in streams(child.dir / "steps" / "01_ingest" / "sound.m4a"))
    assert abs(float(sound["duration"]) - total / 30) < 0.15         # the clip's sound, not the recording's
    write_json(child.step_dir(2, "transcribe") / "transcript.json", new)
    step.run(pipeline.Ctx(child, 4, "reframe"))
    track = json.loads((child.dir / "steps" / "04_reframe" / "crop_track.json").read_text())
    assert track["projection"] == "equirect" and max(yaw_errors(track, yaw)) <= 15
    assert abs(track["track"][-1]["t"] - total / 30) < 0.4           # samples on the CLIP's timeline
    out = child.dir / "steps" / "04_reframe" / "reframed.mp4"
    v = next(s for s in streams(out) if s["codec_type"] == "video")
    assert (v["width"], v["height"]) == (1080, 1920) and abs(float(v["duration"]) - total / 30) < 0.15
    face = face_in(out, 1.5)
    assert face is not None and abs(face[0] - 0.5) < 0.12

    import shutil
    shutil.rmtree(parent.dir)                                        # the recording's project may go: the clip has its own links
    step.run(pipeline.Ctx(child, 4, "reframe"))
    assert out.stat().st_size > 10_000


def test_the_pieces_of_a_360_clip_are_cut_on_the_frame(ws, rooms):
    """The clip plays exactly its pieces: every frame of the reel shows the frame of the recording
    that reel360.to_master names (a room that turns a little every frame tells the frames apart)."""
    from fractions import Fraction

    from app import insta360_io, reel360
    n = fx.make_recording(ws.inbox, rooms(200.0), "two_files", proxy=False)
    p = queue(ws)[0]
    probe = ingest(p)
    files = [p.dir / "source" / m for m in n["masters"]]
    pieces, rate = [[7, 19], [64, 71], [120, 133]], Fraction(30)
    got = list(insta360_io.analysis_frames(files, "two_files", pieces, rate, False, 1, 96))
    assert len(got) == reel360.clip_frames(pieces)
    whole = list(insta360_io.analysis_frames(files, "two_files", [[0, probe["frames"]]], rate, False, 1, 96))
    assert len(whole) == probe["frames"]
    for m, pic in enumerate(got):
        errs = [float(np.abs(pic.astype(np.float32) - w.astype(np.float32)).mean()) for w in whole]
        assert int(np.argmin(errs)) == reel360.to_master(pieces, m), f"clip frame {m}"
    every = list(insta360_io.analysis_frames(files, "two_files", pieces, rate, False, 5, 96))
    assert len(every) == len(reel360.samples(len(got), 5)) and all(np.array_equal(a, got[5 * k]) for k, a in enumerate(every))


def test_a_disk_that_cannot_link_makes_the_clip_read_the_recordings_own_files(ws, rooms, monkeypatch):
    """The fallback: no hard links (another drive, an odd filesystem) -> the clip remembers where the
    recording's files are instead. Nothing is copied, nothing half-linked is left behind."""
    import os

    from app import clips, pipeline
    from app.core import Project, write_json
    from app.steps import reframe as step
    from tests.fakes import fake_transcript
    n = fx.make_recording(ws.inbox, rooms(200.0), "two_files", proxy=False)
    parent = queue(ws)[0]
    ingest(parent)
    real_link, calls = os.link, []

    def second_link_fails(src, dst, **kw):
        calls.append(dst)
        if len(calls) == 2:
            raise OSError(18, "Invalid cross-device link")
        return real_link(src, dst, **kw)
    monkeypatch.setattr(os, "link", second_link_fails)
    tr = fake_transcript(SECONDS)
    said: list[str] = []
    slug = clips.make_child(parent, parent.step_dir(3, "split"), parent.dir / "steps" / "01_ingest", tr,
                            {"title": "x", "pieces": [[1.0, 3.0]], "ids": [1]}, 0, 30, log=said.append)
    child = Project(slug)
    assert sorted(f.name for f in (child.dir / "source").iterdir()) == ["transcript.json"]     # the first link was taken back
    assert child.state["insta360"]["dir"] == str(parent.dir / "source") and any("cannot link" in m for m in said)
    assert Path(child.state["source_path"]) == parent.dir / "source" / n["masters"][0]
    probe = ingest(child)
    assert probe["pieces"] == child.state["insta360"]["pieces"] and sorted(f.name for f in (parent.dir / "source").iterdir()) == sorted(n["masters"])
    write_json(child.step_dir(2, "transcribe") / "transcript.json", json.loads((child.dir / "source" / "transcript.json").read_text()))
    step.run(pipeline.Ctx(child, 4, "reframe"))
    assert (child.dir / "steps" / "04_reframe" / "reframed.mp4").stat().st_size > 10_000


def test_transcribe_is_given_the_sound_file_of_360_footage(tmp_path):
    from app.media import sound_file
    assert sound_file(tmp_path) == tmp_path / "sound.m4a"
    (tmp_path / "normalized.mp4").write_bytes(b"x")
    assert sound_file(tmp_path) == tmp_path / "normalized.mp4"       # ordinary footage: as it always was


def test_a_clip_made_by_the_stitching_days_says_what_to_do(ws):
    from app.core import Project
    from tests.conftest import make_video
    p = Project.create(make_video(ws.inbox / "old-clip.mp4", seconds=2, size="640x320"))
    p.update(projection="equirect")
    with pytest.raises(RuntimeError, match="older ReelStudio"):
        ingest(p)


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


def quiet_scene(ws, rooms, monkeypatch, yaw: float, other: float):
    """Two people; a voice is heard, but neither of them moves at all (both frozen): there is no way
    to tell whose voice it is. (Six seconds without a moment of silence are too little to score
    anybody anyway - app/links360.py - whatever the video compression does to two still faces.)"""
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
    assert "voice 0: 0 sentence(s) get a face, 3 are shown wide" in log and "wide shot(s) where the talker could not be named" in log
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
    assert len(wides) == 3 and all("no sure face" in e["why"] and e["evidence"]["people"] for e in wides)


def test_people_too_far_apart_for_one_picture_get_the_widest_picture_of_the_likelier_one(ws, rooms, monkeypatch):
    """150 degrees apart: no 9:16 picture holds both. The likelier person is shown at the widest
    field of view the settings allow (insta360.wide_vfov, here 95) - still not a close shot."""
    ws.local.write_text(json.dumps({"insta360": {"wide_vfov": 95}}))
    p, track = quiet_scene(ws, rooms, monkeypatch, 200.0, 350.0)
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
