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

    def room(yaw: float, listener: float | None = None) -> Path:
        key = (yaw, listener)
        if key not in made:
            made[key] = fx.make_equirect(folder / f"room-{yaw:g}-{listener}.mp4", CLIP, yaw, SECONDS, listener_yaw=listener)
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
    assert "could not be used" in (p.dir / "steps" / "01_ingest" / "log.txt").read_text()


def test_a_lone_lrv_is_accepted_with_a_warning(ws, rooms):
    n = fx.make_recording(ws.inbox, rooms(200.0), "sbs")
    (ws.inbox / n["masters"][0]).unlink()
    p = queue(ws)[0]
    assert p.state["source_name"] == n["proxy"] and p.state["insta360"]["masters"] == []
    probe = ingest(p)
    assert (probe["normalized"]["width"], probe["normalized"]["height"]) == (640, 320) and probe["layout"] == "sbs"
    assert "low-resolution proxy" in (p.dir / "steps" / "01_ingest" / "log.txt").read_text()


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
