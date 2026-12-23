"""Starting and stopping the real server as a background process (invariants S1-S3), on a
private data folder and a free port. Runs on Linux, macOS and Windows."""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

from app import procs

REPO = Path(__file__).resolve().parent.parent


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Install:
    """A data folder of its own + the launcher run as a subprocess, like launch.sh does."""

    def __init__(self, home: Path, port: int | None = None):
        self.home, self.port = home, port or free_port()
        (home / "config").mkdir(parents=True, exist_ok=True)
        self.configure({"server": {"host": "127.0.0.1", "port": self.port},
                        "llamacpp": {"base_url": "http://127.0.0.1:9"}})
        self.url = f"http://127.0.0.1:{self.port}"

    def configure(self, data: dict) -> None:
        (self.home / "config" / "settings.local.json").write_text(json.dumps(data))

    def run(self, *args, timeout=90):
        env = {**os.environ, "REELSTUDIO_HOME": str(self.home), "PYTHONUTF8": "1"}
        t0 = time.time()
        p = subprocess.run([sys.executable, "-m", "app.launcher", *args], cwd=REPO, env=env,
                           capture_output=True, text=True, timeout=timeout)
        p.seconds = time.time() - t0
        return p

    def ping(self):
        import urllib.request
        try:
            with urllib.request.urlopen(self.url + "/api/ping", timeout=2) as r:
                return json.loads(r.read())
        except OSError:
            return None


@pytest.fixture
def install(tmp_path):
    inst = Install(tmp_path / "data with space")
    yield inst
    inst.run("stop")


def test_start_status_stop(install):
    r = install.run("start", "--no-browser")
    assert r.returncode == 0, r.stderr
    assert f"ReelStudio running at {install.url}" in r.stdout
    p = install.ping()
    assert p["ok"] and Path(p["data"]) == install.home.resolve() and procs.alive(p["pid"])
    assert install.run("status").returncode == 0
    assert (install.home / ".reelstudio" / "server.log").exists()
    assert (install.home / "Inbox").is_dir()

    r = install.run("stop")
    assert r.returncode == 0 and "ReelStudio stopped" in r.stdout
    assert install.ping() is None and not procs.alive(p["pid"])
    assert install.run("status").returncode == 3
    assert "was not running" in install.run("stop").stdout          # stopping twice is fine


def test_S3_starting_twice_keeps_one_server(install):
    assert install.run("start", "--no-browser").returncode == 0
    first = install.ping()["pid"]
    r = install.run("start", "--no-browser")
    assert r.returncode == 0 and install.ping()["pid"] == first and r.seconds < 15


def test_S1_port_taken_by_another_program_fails_fast_with_the_reason(install):
    with socket.socket() as s:
        s.bind(("127.0.0.1", install.port))
        s.listen(1)
        r = install.run("start", "--no-browser")
    assert r.returncode == 1 and r.seconds < 15
    assert f"Port {install.port} is already in use by another program" in r.stderr
    assert "settings.local.json" in r.stderr


def test_S2_another_checkouts_server_is_not_reported_as_running(install, tmp_path):
    assert install.run("start", "--no-browser").returncode == 0
    other = Install(tmp_path / "other", port=install.port)           # same port, other data folder
    r = other.run("start", "--no-browser")
    assert r.returncode == 1 and "another ReelStudio" in r.stderr
    assert other.run("status").returncode == 3
    other.run("stop")                                                 # must not stop the first one
    assert install.ping() is not None


def test_S1_server_that_dies_while_starting_shows_its_log(install, monkeypatch):
    install.configure({"server": {"host": "256.256.256.256", "port": install.port}})   # cannot bind
    r = install.run("start", "--no-browser")
    assert r.returncode == 1 and r.seconds < 30
    assert "stopped while starting" in r.stderr and "server.log" in r.stderr


def test_broken_settings_are_explained_not_a_traceback(install):
    (install.home / "config" / "settings.local.json").write_text("{ nope")
    r = install.run("start", "--no-browser")
    assert r.returncode == 1 and "settings.local.json" in r.stderr and "Traceback" not in r.stderr


def test_process_inbox_queues_the_videos(install):
    (install.home / "Inbox").mkdir()
    (install.home / "Inbox" / "a.mp4").write_bytes(b"not really a video")
    r = install.run("start", "--no-browser", "--process-inbox")
    assert r.returncode == 0 and "queued 1 video(s)" in r.stdout


def test_process_inbox_queues_an_insta360_recording_once(install):
    (install.home / "Inbox").mkdir()
    for name in ("a.mp4", "VID_20261220_143000_00_001.insv", "LRV_20261220_143000_01_001.lrv"):
        (install.home / "Inbox" / name).write_bytes(b"not really a video")
    r = install.run("start", "--no-browser", "--process-inbox")
    assert r.returncode == 0 and "queued 2 video(s)" in r.stdout        # the .insv and its .lrv are one video


def test_terminate_stops_a_stubborn_process():
    code = "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)" \
        if os.name != "nt" else "import time; time.sleep(60)"
    p = subprocess.Popen([sys.executable, "-c", code])
    time.sleep(0.5)
    assert procs.alive(p.pid)
    assert procs.terminate(p.pid, timeout=1.0)
    p.wait(5)
    assert not procs.alive(p.pid) and not procs.alive(0) and procs.read_pid(Path("/nonexistent/pid")) is None
