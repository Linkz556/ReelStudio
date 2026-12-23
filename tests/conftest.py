"""Shared fixtures: an isolated workspace so tests never touch the real Inbox/Projects/Finished
or config/settings.json, and a FastAPI client that runs the real server against it."""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parent.parent

# Before any `app` import: keep even un-fixtured code away from the real Inbox/Projects/settings.
if "REELSTUDIO_HOME" not in os.environ:
    import tempfile
    os.environ["REELSTUDIO_HOME"] = tempfile.mkdtemp(prefix="reelstudio-tests-")


# The suite runs on the CPU and never asks the real model server whether somebody is being
# answered: other jobs on this machine use the graphics card, and a unit test must neither wait
# for them nor take memory from them. Tests of the GPU paths switch them on themselves
# (monkeypatch.setenv) against stand-ins; the ones that need the real card are opt-in
# (REELSTUDIO_TEST_GPU=1, see tests/test_gpu_real.py).
os.environ.setdefault("REELSTUDIO_GPU", "off")
os.environ.setdefault("REELSTUDIO_YIELD", "off")


def isolate(monkeypatch, root: Path) -> SimpleNamespace:
    """Point every module's workspace paths at `root` (the code binds them at import time)."""
    from app import clips, comfy, core, history, server

    ws = SimpleNamespace(root=root, inbox=root / "Inbox", projects=root / "Projects",
                         finished=root / "Finished", state=root / ".reelstudio",
                         config=root / "defaults" / "settings.json",
                         local=root / "config" / "settings.local.json")
    for d in (ws.inbox, ws.projects, ws.finished, ws.state, ws.config.parent, ws.local.parent):
        d.mkdir(parents=True)
    shutil.copy2(REPO / "config" / "settings.json", ws.config)     # a copy tests may break

    for mod, names in ((core, {"DATA": ws.root, "INBOX": ws.inbox, "PROJECTS": ws.projects,
                               "FINISHED": ws.finished, "CONFIG": ws.config,
                               "LOCAL_CONFIG": ws.local, "STATE_DIR": ws.state}),
                       (server, {"INBOX": ws.inbox, "FINISHED": ws.finished,
                                 "SCHEDULE": ws.finished / "schedule.json"}),
                       (clips, {"PROJECTS": ws.projects}),
                       (history, {"STATE_DIR": ws.state, "PATH": ws.state / "history.json"}),
                       (comfy, {"STATE_DIR": ws.state})):
        for name, value in names.items():
            assert hasattr(mod, name), f"{mod.__name__}.{name} is gone - update this fixture"
            monkeypatch.setattr(mod, name, value)
    ws.settings = core.load_settings
    return ws


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    return isolate(monkeypatch, tmp_path)


@pytest.fixture
def no_jobs(monkeypatch):
    """Replace the background job queue with a recorder, so API tests never run the pipeline."""
    from app import pipeline, server

    class Recorder:
        current = None

        def __init__(self):
            self.submitted: list[tuple[str, str]] = []
            self.busy_slugs: set[str] = set()

        def submit(self, slug, start="ingest"):
            from app.core import Project
            Project(slug).update(status="queued")
            self.submitted.append((slug, start))
            return True

        def pending(self):
            return [s for s, _ in self.submitted]

        def busy(self, slug):
            return slug in self.busy_slugs

        def stop(self, slug):
            if slug not in self.pending():
                return None
            self.submitted = [j for j in self.submitted if j[0] != slug]
            pipeline.mark_stopped(slug)
            return "queued"

        def wait_until_idle(self, slug, timeout):
            return True

    rec = Recorder()
    monkeypatch.setattr(pipeline, "JOBS", rec)
    monkeypatch.setattr(pipeline, "jobs", lambda: rec)
    monkeypatch.setattr(server, "jobs", lambda: rec)
    return rec


@pytest.fixture
def client(workspace, no_jobs, monkeypatch):
    """The real FastAPI app on the isolated workspace, with no LLM server and no desktop."""
    from fastapi.testclient import TestClient

    from app import llm, server

    monkeypatch.setattr(llm, "ensure_server", lambda *a, **k: None)
    opened: list[list[str]] = []
    monkeypatch.setattr(server.subprocess, "Popen",
                        lambda cmd, **k: opened.append(list(cmd)) or SimpleNamespace(pid=0))
    with TestClient(server.app, base_url="http://127.0.0.1:8765") as c:
        c.opened = opened
        yield c


def make_video(path: Path, seconds: float = 2.0, size: str = "320x240", audio: bool = True,
               fps: int = 30) -> Path:
    """A tiny real video (test pattern + tone) made with ffmpeg."""
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i",
           f"testsrc=size={size}:rate={fps}:duration={seconds}"]
    if audio:
        cmd += ["-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}"]
    cmd += ["-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p"]
    if audio:
        cmd += ["-c:a", "aac", "-shortest"]
    subprocess.run(cmd + [str(path)], check=True)
    return path


needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
                                  reason="ffmpeg/ffprobe not installed")
