"""The whole pipeline on a machine with no GPU: real ffmpeg, OpenCV, headless Chromium and
melt; only WhisperX and the LLM are replaced by canned answers (tests/fakes.py).

Run just these:  pytest -m e2e      Skip them:  pytest -m "not e2e"
They need ffmpeg (always), plus melt and a Chromium that Playwright can launch for the
parts that use them - each part is skipped with the reason when its tool is missing."""
from __future__ import annotations

import json
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from tests import fakes
from tests.conftest import isolate, make_video, needs_ffmpeg

pytestmark = [pytest.mark.e2e, needs_ffmpeg]
DURATION = 10.0


def _chromium_ok() -> bool:
    try:
        from playwright.sync_api import sync_playwright
        with sync_playwright() as pw:
            pw.chromium.launch().close()
        return True
    except Exception:
        return False


def _melt_ok() -> bool:
    from app import tools
    melt = tools.find("melt")
    return bool(melt) and not tools.melt_missing_plugins(melt)


HAVE_MELT = _melt_ok()
HAVE_CHROMIUM = _chromium_ok()


def _install_fakes(mp, ws):
    from app import core, llm
    import app.steps.transcribe as transcribe
    mp.setattr(transcribe, "run", fakes.fake_transcribe_step(DURATION))
    mp.setattr(llm, "chat", fakes.fake_chat)
    s = core.load_settings()
    s["steps"]["overlays"] = "none"            # no FLUX
    s["steps"]["overlay_check"] = "none"       # no vision model
    s["overlays"]["sources"] = []              # no network
    s["plots"]["min_usable"] = 1.0             # the test footage is 10 s long; a real plot under 12 s is dropped
    core.save_settings(s)


def _steps(slug):
    from app.core import Project
    return {k: (v.get("status"), v.get("error")) for k, v in Project(slug).state["steps"].items()}


@pytest.fixture(scope="module")
def reel(tmp_path_factory):
    """One full run, shared by the tests below (about a minute)."""
    if not (HAVE_MELT and HAVE_CHROMIUM):
        pytest.skip("the full run needs a melt with frei0r + avfilter and a launchable Chromium "
                    "(./launch.sh --doctor says which is missing)")
    from app import pipeline
    from app.core import Project
    mp = pytest.MonkeyPatch()
    ws = isolate(mp, tmp_path_factory.mktemp("reel studio"))       # a path with a space, on purpose
    _install_fakes(mp, ws)
    make_video(ws.inbox / "My Take 1.mp4", seconds=DURATION, size="1280x720")
    p = Project.create(ws.inbox / "My Take 1.mp4")
    first = p.slug
    ws.ran = fakes.run_like_the_queue(mp, p)                       # the clip, then the reel of its one plot
    clip = next(d.name for d in ws.projects.iterdir() if d.is_dir() and "-plot" not in d.name)
    slug = f"{clip}-plot1"
    ws.slug, ws.first_slug, ws.project, ws.mp = slug, first, Project(slug), mp
    ws.clip_slug, ws.clip = clip, Project(clip)
    yield ws
    mp.undo()


def test_pipeline_reaches_review_with_every_step_done(reel):
    from app.pipeline import REEL_STEPS, SHARED
    assert reel.ran == [reel.slug]
    assert reel.clip.state["status"] == "plotted" and reel.clip.state["kind"] == "clip", _steps(reel.clip_slug)
    clip_steps = {k: v[0] for k, v in _steps(reel.clip_slug).items()}
    assert clip_steps == {**{n: "done" for n in SHARED}, **{n: "skipped" for n in REEL_STEPS}}
    st = reel.project.state
    assert st["status"] == "awaiting_review", _steps(reel.slug)
    assert (st["kind"], st["plot_of"], st["plot_id"]) == ("reel", reel.clip_slug, 0)
    assert {k: v[0] for k, v in _steps(reel.slug).items() if k in REEL_STEPS} == {n: "done" for n in REEL_STEPS}
    assert not any(v[0] == "done" for k, v in _steps(reel.slug).items() if k in SHARED)   # shared steps ran once, in the clip
    assert st["current_step"] is None


def test_every_step_wrote_its_documented_outputs(reel):
    d = reel.clip.dir
    for rel in ("steps/01_ingest/normalized.mp4", "steps/01_ingest/probe.json",
                "steps/02_transcribe/transcript.json", "steps/03_split/split.json", "steps/04_reframe/crop_track.json",
                "steps/04_reframe/reframed.mp4", "steps/05_plot/plots.json"):
        assert (d / rel).is_file() and (d / rel).stat().st_size > 0, rel
    d = reel.project.dir
    assert sorted(p.name for p in (d / "steps").iterdir())[0] == "06_cut"        # no copy of the shared steps
    assert sorted(p.name for p in (reel.clip.dir / "steps").iterdir()) == [
        "01_ingest", "02_transcribe", "03_split", "04_reframe", "05_plot"]
    for rel in ("steps/06_cut/cuts.json",
                "steps/07_assemble/timeline.json", "steps/08_overlay_plan/overlay_plan.json",
                "steps/10_overlay_check/overlays.json", "steps/11_captions/captions.ass",
                "steps/12_motion/motion.json", f"{reel.slug}.kdenlive", f"render/{reel.slug}.mp4",
                "caption.md", "AUDIT.md"):
        assert (d / rel).is_file() and (d / rel).stat().st_size > 0, rel
    for name, s in reel.project.state["steps"].items():
        for a in s.get("artifacts") or []:
            assert (d / a["path"]).exists(), f"{name}: artifact {a['path']} is recorded but missing"


def test_project_was_renamed_by_topic_and_paths_followed(reel):
    st = reel.clip.state
    assert reel.clip_slug != reel.first_slug and "_" in reel.clip_slug and "getting-started" in reel.clip_slug
    assert st["renamed_from"] == reel.first_slug and st["slug"] == reel.clip_slug
    assert Path(st["source_path"]).is_file() and Path(reel.project.state["source_path"]).is_file()
    assert not (reel.projects / reel.first_slug).exists()
    assert list(reel.inbox.iterdir()) == []                       # the raw footage moved into the project


def test_normalized_video_is_constant_30fps_with_audio(reel):
    probe = json.loads((reel.clip.dir / "steps/01_ingest/probe.json").read_text())
    assert probe["normalized"]["fps"] == 30.0 and probe["normalized"]["has_audio"]


def test_reframe_output_is_vertical_1080x1920(reel):
    from app.media import video_info
    info = video_info(reel.clip.dir / "steps/04_reframe/reframed.mp4")
    assert (info["width"], info["height"]) == (1080, 1920)


def test_kdenlive_project_is_wellformed_and_points_at_existing_files(reel):
    root = ET.parse(reel.project.dir / f"{reel.slug}.kdenlive").getroot()
    assert root.tag == "mlt"
    resources = [p.text for p in root.iter("property") if p.get("name") == "resource" and p.text]
    files = [r for r in resources if r.startswith("/") or (len(r) > 2 and r[1] == ":")]
    assert files, "the project references no media at all"
    for r in files:
        assert Path(r.split("?")[0]).exists(), f"kdenlive references a missing file: {r}"


def test_motion_clips_were_rendered_for_the_overlays(reel):
    m = json.loads((reel.project.dir / "steps/12_motion/motion.json").read_text())
    assert m["enabled"] and m["overlays"] and m["captions"]
    for clip in [*m["overlays"].values(), m["captions"]]:
        assert (reel.project.dir / clip["path"]).stat().st_size > 1000 and clip["frames"] > 1


def _frame_brightness(video: Path, t: float) -> float:
    """Mean luma (0-255) of the frame at time t."""
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(t), "-i", str(video), "-frames:v", "1",
                          "-vf", "scale=64:64,format=gray", "-f", "rawvideo", "-"],
                         capture_output=True, check=True).stdout
    return sum(raw) / max(len(raw), 1)


def test_rendered_reel_shows_the_footage_not_a_black_screen(reel):
    """Without frei0r-plugins melt exits 0 and writes black video: this is the check that sees it."""
    from app.media import video_info
    out = reel.project.dir / "render" / f"{reel.slug}.mp4"
    info = video_info(out)
    assert (info["width"], info["height"]) == (1080, 1920) and info["has_audio"]
    timeline = json.loads((reel.project.dir / "steps/07_assemble/timeline.json").read_text())
    assert abs(info["duration"] - timeline["duration"]) < 0.5
    for t in (4.4, info["duration"] - 0.5):                # moments with no overlay on screen
        assert _frame_brightness(out, t) > 40, f"frame at {t}s is (nearly) black"


def test_post_caption_keeps_unicode(reel):
    assert "réel 🚀" in (reel.project.dir / "caption.md").read_text(encoding="utf-8")


def test_approve_through_the_api_copies_the_reel_to_finished(reel, monkeypatch):
    from fastapi.testclient import TestClient

    from app import llm, server
    monkeypatch.setattr(llm, "ensure_server", lambda *a, **k: None)
    with TestClient(server.app, base_url="http://127.0.0.1:8765") as c:
        assert c.post(f"/api/projects/{reel.slug}/approve", json={}).status_code == 200
        assert c.get(f"/api/projects/{reel.slug}/audit").status_code == 200
    assert (reel.finished / reel.slug / f"{reel.slug}.mp4").stat().st_size > 10_000
    assert (reel.finished / reel.slug / "caption.md").exists()


# ------------------------------------------------------------------ re-runs on the finished reel

def test_rerun_without_a_browser_still_makes_the_reel_with_still_overlays(reel, monkeypatch):
    """Chromium missing or unable to start must not stop the pipeline at Motion Graphics."""
    from app import motion, pipeline
    from app.core import Project

    def no_browser(self):
        raise RuntimeError("Executable doesn't exist at /nowhere/chrome")
    monkeypatch.setattr(motion.Stage, "__enter__", no_browser)
    pipeline.run_project(Project(reel.slug), "motion")
    assert Project(reel.slug).state["status"] == "awaiting_review", _steps(reel.slug)
    m = json.loads((reel.project.dir / "steps/12_motion/motion.json").read_text())
    assert m["enabled"] is False and "Chromium" in m["reason"]
    log = (reel.project.dir / "steps/12_motion/log.txt").read_text()
    assert "playwright install" in log
    out = reel.project.dir / "render" / f"{reel.slug}.mp4"
    assert out.stat().st_size > 10_000 and _frame_brightness(out, 4.4) > 40


def test_motion_switched_off_in_settings_uses_ass_subtitles(reel):
    from app import core, pipeline
    from app.core import Project
    s = core.load_settings()
    s["motion"]["enabled"] = False
    core.save_settings(s)
    try:
        pipeline.run_project(Project(reel.slug), "motion")
    finally:
        s["motion"]["enabled"] = True
        core.save_settings(s)
    assert Project(reel.slug).state["status"] == "awaiting_review", _steps(reel.slug)
    assert "avfilter.subtitles" in (reel.project.dir / f"{reel.slug}.kdenlive").read_text()
    assert (reel.project.dir / f"{reel.slug}.kdenlive.ass").stat().st_size > 0


def test_render_without_melt_says_what_to_install(reel, monkeypatch):
    from app import pipeline, tools
    from app.core import Project
    real = tools.find
    monkeypatch.setattr(tools, "find", lambda name: None if name == "melt" else real(name))
    pipeline.run_project(Project(reel.slug), "render")
    st = Project(reel.slug).state
    assert st["status"] == "error" and st["current_step"] == "render"
    err = st["steps"]["render"]["error"]
    assert "melt is not installed" in err and "install" in err and "Errno" not in err


def test_render_refuses_a_melt_without_frei0r_instead_of_writing_black_video(reel, monkeypatch):
    import app.steps.render as render
    from app import pipeline
    from app.core import Project
    out = reel.project.dir / "render" / f"{reel.slug}.mp4"
    out.unlink(missing_ok=True)
    monkeypatch.setattr(render, "melt_missing_plugins", lambda melt: ["frei0r.cairoblend (frei0r-plugins)"])
    pipeline.run_project(Project(reel.slug), "render")
    st = Project(reel.slug).state
    assert st["status"] == "error" and "frei0r" in st["steps"]["render"]["error"]
    assert not out.exists()


def test_render_whose_gpu_encode_fails_is_done_by_the_cpu_and_says_so(reel, monkeypatch):
    """The failure is forced: the 'graphics card' run of melt is given an encoder that does not
    exist (melt would quietly go on with an encoder of its own choosing). The reel must still be
    made, by the CPU with the usual settings, and the step must carry the warning - in the log,
    in the audit trail and in the state the page draws. (No real card is touched: CUDA is told
    there is none.)"""
    from app import gpu, pipeline
    from app.core import Project
    out = reel.project.dir / "render" / f"{reel.slug}.mp4"
    out.unlink(missing_ok=True)
    monkeypatch.setenv("REELSTUDIO_GPU", "on")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(gpu, "make_room", lambda need, log=None: False)
    real, asked = gpu.melt_args, []

    def melt_args(crf, preset, size, on_gpu, gop=None):
        asked.append(on_gpu)
        return real(crf, preset, size, False, gop) + (["vcodec=no_such_encoder"] if on_gpu else [])
    monkeypatch.setattr(gpu, "melt_args", melt_args)
    pipeline.run_project(Project(reel.slug), "render")
    st = Project(reel.slug).state
    assert st["status"] == "awaiting_review", _steps(reel.slug)
    assert asked == [True, False]                                        # the card first, then the CPU
    assert out.stat().st_size > 10_000
    warnings = st["steps"]["render"]["warnings"]
    assert len(warnings) == 1 and "the reel is encoded on the CPU because" in warnings[0], warnings
    step_dir = next(d for d in (reel.project.dir / "steps").iterdir() if d.name.endswith("_render"))
    assert "WARNING: the reel is encoded on the CPU" in (step_dir / "log.txt").read_text()
    trail = (step_dir / "audit.jsonl").read_text()
    assert "gpu-first" in trail and "the reel is encoded on the CPU" in trail
    monkeypatch.setenv("REELSTUDIO_GPU", "off")                          # a later run without the trouble: no warning left
    pipeline.run_project(Project(reel.slug), "render")
    assert not Project(reel.slug).state["steps"]["render"].get("warnings")


def test_rerun_from_a_late_step_leaves_earlier_steps_untouched(reel):
    from app import pipeline
    from app.core import Project
    before = {n: Project(reel.slug).state["steps"][n].get("ended") for n in ("cut", "assemble")}
    clip_before = Project(reel.clip_slug).state
    cuts = (reel.project.dir / "steps/06_cut/cuts.json").read_bytes()
    pipeline.run_project(Project(reel.slug), "captions")
    st = Project(reel.slug).state
    assert st["status"] == "awaiting_review", _steps(reel.slug)
    assert {n: st["steps"][n].get("ended") for n in before} == before
    assert (reel.project.dir / "steps/06_cut/cuts.json").read_bytes() == cuts
    assert Project(reel.clip_slug).state == clip_before                 # the clip is not touched by its reel's re-run


# ------------------------------------------------------------------ failures at the front door

@pytest.fixture
def run_one(workspace, monkeypatch):
    _install_fakes(monkeypatch, workspace)

    def go(path):
        from app import pipeline
        from app.core import Project
        p = Project.create(path)
        pipeline.run_project(p, "ingest")
        return Project(p.slug).state
    return go


def test_corrupt_video_error_names_the_file_and_the_reason(workspace, run_one):
    bad = workspace.inbox / "broken.mp4"
    bad.write_bytes(b"this is not a video" * 50)
    st = run_one(bad)
    err = st["steps"]["ingest"]["error"]
    assert st["status"] == "error" and "broken.mp4" in err and "ffprobe" in err
    assert "returned non-zero exit status" not in err


def test_footage_without_audio_is_refused_with_a_reason(workspace, run_one):
    st = run_one(make_video(workspace.inbox / "silent.mp4", seconds=1, audio=False))
    assert st["status"] == "error" and "no audio" in st["steps"]["ingest"]["error"]


@pytest.mark.parametrize("tool", ["ffprobe", "ffmpeg"])
def test_missing_ffmpeg_says_what_to_install(workspace, run_one, monkeypatch, tool):
    from app import media, tools
    src = make_video(workspace.inbox / "ok.mp4", seconds=1)
    real = tools.find
    monkeypatch.setattr(tools, "find", lambda name: None if name == tool else real(name))
    st = run_one(src)
    err = st["steps"]["ingest"]["error"]
    assert st["status"] == "error" and f"{tool} is not installed" in err and "install" in err
    assert media.need is tools.need


def test_footage_that_vanished_from_the_inbox_is_reported(workspace, run_one):
    st = run_one(workspace.inbox / "gone.mp4")
    assert st["status"] == "error" and "not found" in st["steps"]["ingest"]["error"]


def test_a_failed_step_stops_the_run_and_later_steps_stay_pending(workspace, run_one):
    st = run_one(workspace.inbox / "gone.mp4")
    assert st["current_step"] == "ingest"
    assert all(st["steps"][n]["status"] == "pending" for n in ("transcribe", "cut", "render"))
