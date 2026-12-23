"""The STOP button: app/cancel.py (C1-C5), JobQueue.stop (ST1-ST6) and POST /api/projects/<slug>/stop.

The queue here is the real JobQueue running the real run_project; only the steps are stand-ins
(two of them, so a run takes milliseconds), and the programs they start are real processes."""
from __future__ import annotations

import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from hypothesis import given, settings, strategies as st

from app import cancel, core, llm, pipeline, procs
from app.core import Project
from tests.conftest import isolate, needs_ffmpeg

posix = pytest.mark.skipif(os.name == "nt", reason="signals")
linux = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc")
FAST = 0.4                                       # grace used where a test waits for SIGKILL


def wait_for(cond, timeout=10.0, what="condition"):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if cond():
            return
        time.sleep(0.02)
    raise AssertionError(f"timed out waiting for {what}")


def gone(pid: int) -> bool:
    return not procs.alive(pid)


# ------------------------------------------------------------------ cancel.py: the flag

def test_C1_check_raises_only_on_the_stopped_jobs_own_thread():
    token = cancel.CancelToken()
    cancel.check()                               # no job on this thread: never raises
    with cancel.bind(token):
        cancel.check()
        assert cancel.current() is token and not cancel.stopped()
        token.cancel()
        assert cancel.stopped()
        with pytest.raises(cancel.Stopped):
            cancel.check()
        seen = []
        t = threading.Thread(target=lambda: seen.append((cancel.current(), cancel.stopped())))
        t.start()
        t.join()
        assert seen == [(None, False)]           # a helper thread (the LLM heartbeat) is not the job
    assert cancel.current() is None
    cancel.check()


def test_Stopped_passes_through_except_Exception():
    """Steps wrap optional work in `except Exception`; a stop must not be swallowed there."""
    assert not issubclass(cancel.Stopped, Exception)
    with pytest.raises(cancel.Stopped):
        try:
            raise cancel.Stopped()
        except Exception:                        # noqa: BLE001
            pytest.fail("swallowed")
    assert str(cancel.Stopped()) == "stopped by you"


def test_C2_cancel_is_idempotent_from_many_threads():
    token, calls = cancel.CancelToken(), []
    token.on_stop(lambda: calls.append(1))
    threads = [threading.Thread(target=token.cancel) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert token.cancelled and calls == [1]
    late = []
    token.on_stop(lambda: late.append(1))        # registered after the stop: called at once
    assert late == [1]


# ------------------------------------------------------------------ cancel.py: the programs

@pytest.fixture
def tracking(monkeypatch):
    monkeypatch.setattr(subprocess, "Popen", cancel._RealPopen)
    cancel.install()
    assert subprocess.Popen is cancel.TrackedPopen


DEAF = [sys.executable, "-c", "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
                              "print('ready', flush=True); time.sleep(120)"]


@posix
def test_C3_ST4_tracked_programs_end_on_cancel_even_one_that_ignores_SIGTERM(tracking):
    token = cancel.CancelToken()
    with cancel.bind(token):
        polite = subprocess.Popen(["sleep", "120"])
        deaf = subprocess.Popen(DEAF, stdout=subprocess.PIPE, text=True)
        assert deaf.stdout.readline().strip() == "ready"        # its handler is installed
    assert sorted(token.pids()) == sorted([polite.pid, deaf.pid])
    t0 = time.time()
    token.cancel(grace=FAST)
    assert token.exited(FAST + 2), "a tracked program outlived the stop"
    assert time.time() - t0 < FAST + 2
    assert polite.returncode == -signal.SIGTERM and deaf.returncode == -signal.SIGKILL
    assert gone(polite.pid) and gone(deaf.pid)


@posix
def test_C4_after_a_stop_the_job_cannot_start_another_program(tracking, tmp_path):
    token = cancel.CancelToken()
    token.cancel()
    with cancel.bind(token), pytest.raises(cancel.Stopped):
        subprocess.run(["touch", str(tmp_path / "made")])
    assert not (tmp_path / "made").exists() and token.pids() == []


@posix
def test_C5_other_threads_and_untracked_programs_are_left_alone(tracking):
    token = cancel.CancelToken()
    other = subprocess.Popen(["sleep", "120"])                  # this thread carries no job
    with cancel.bind(token), cancel.untracked():
        service = subprocess.Popen(["sleep", "120"])            # e.g. ComfyUI: outlives the job
    try:
        assert token.pids() == []
        token.cancel(grace=FAST)
        time.sleep(FAST + 0.3)
        assert other.poll() is None and service.poll() is None
    finally:
        other.kill()
        service.kill()
        other.wait()
        service.wait()


@linux
def test_ST4_the_processes_a_tracked_program_started_end_with_it(tracking):
    token = cancel.CancelToken()
    with cancel.bind(token):
        shell = subprocess.Popen(["sh", "-c", "sleep 120 & sleep 120 & wait"])
    wait_for(lambda: len(cancel._descendants(shell.pid)) == 2, what="the shell's two children")
    kids = cancel._descendants(shell.pid)
    token.cancel(grace=FAST)
    assert token.exited(FAST + 2)
    wait_for(lambda: all(gone(k) for k in kids), FAST + 2, "the grandchildren to exit")


# ------------------------------------------------------------------ partial outputs

NAMES = st.sampled_from(["normalized.mp4", "probe.json", "log.txt", "audit.jsonl", "model_io.jsonl",
                         "history/20260101-000000/log.txt", "history/old/normalized.mp4",
                         "frames/0001.png", "frames/log.txt", "analysis.mp4"])


@given(st.dictionaries(NAMES, st.booleans(), max_size=10))
@settings(max_examples=60, deadline=None)
def test_ST6_discard_partial_removes_only_this_runs_outputs_inside_the_step_folder(files):
    """files: name -> written during the stopped run? Removed: exactly the new files that are not
    records and not history. Everything outside the step folder is out of reach."""
    with tempfile.TemporaryDirectory() as tmp:
        root, since = Path(tmp), 1_000_000.0
        step, raw = root / "steps" / "01_ingest", root / "source" / "take.mp4"
        step.mkdir(parents=True)
        raw.parent.mkdir()
        raw.write_bytes(b"raw footage")
        os.utime(raw, (since + 50, since + 50))                 # even when it is brand new
        for name, new in files.items():
            (step / name).parent.mkdir(parents=True, exist_ok=True)
            (step / name).write_text(name)
            os.utime(step / name, (since + (5 if new else -5),) * 2)
        removed = pipeline.discard_partial(step, since)
        kept = {p.relative_to(step).as_posix() for p in step.rglob("*") if p.is_file()}
        expect = {n for n, new in files.items()
                  if new and not n.startswith("history/") and n not in pipeline.RECORDS}
        assert set(removed) == expect and kept == set(files) - expect
        assert raw.read_bytes() == b"raw footage"


# ------------------------------------------------------------------ the queue, with stand-in steps

class Studio:
    """The real JobQueue + run_project over two stand-in steps. script[slug] = the first step."""

    def __init__(self, monkeypatch, ws):
        from app.steps import ingest, transcribe
        self.ws, self.script, self.pids, self.order = ws, {}, {}, []
        self.entered = threading.Event()
        monkeypatch.setattr(pipeline, "STEPS", [("ingest", "Ingest", None), ("transcribe", "Transcribe", None)])
        monkeypatch.setattr(pipeline, "STEP_NAMES", ["ingest", "transcribe"])
        monkeypatch.setattr(ingest, "run", self._first)
        monkeypatch.setattr(transcribe, "run", self.quick)
        monkeypatch.setattr(subprocess, "Popen", cancel._RealPopen)
        self.q = pipeline.JobQueue()
        monkeypatch.setattr(pipeline, "JOBS", self.q)
        monkeypatch.setattr(pipeline, "jobs", lambda: self.q)

    def _first(self, ctx):
        self.order.append(ctx.project.slug)
        self.entered.set()
        self.script.get(ctx.project.slug, self.quick)(ctx)

    # -- what a step can be like
    @staticmethod
    def quick(ctx):
        (ctx.dir / "out.json").write_text("{}")
        ctx.artifact(ctx.dir / "out.json")

    def program(self, ctx):
        """Blocks in a real program and, like the real steps, fails when it exits badly."""
        (ctx.dir / "half.mp4").write_bytes(b"half a video")
        ctx.artifact(ctx.dir / "half.mp4")
        p = subprocess.Popen(["sleep", "120"])
        self.pids[ctx.project.slug] = p.pid
        if p.wait() != 0:
            raise RuntimeError("ffmpeg failed:\nsignal 15")

    @staticmethod
    def polite(ctx):
        for i in range(3000):
            ctx.progress(i / 3000)
            time.sleep(0.01)

    @staticmethod
    def deaf(ctx):
        """In-process work that never calls back (one model call): cannot be interrupted."""
        time.sleep(1.0)
        (ctx.dir / "out.json").write_text("{}")

    # -- helpers
    def project(self, name: str) -> str:
        raw = self.ws.inbox / f"{name}.mp4"
        raw.write_bytes(b"raw " + name.encode())
        return Project.create(raw).slug

    def status(self, slug):
        return Project(slug).state["status"]

    def step(self, slug, name="ingest"):
        return Project(slug).state["steps"].get(name, {})

    def running(self, slug):
        wait_for(lambda: self.q.current == slug and self.status(slug) == "running"
                 and self.step(slug).get("status") == "running", what=f"{slug} to run")

    def idle(self):
        # in this order: the worker takes a job off the list and becomes busy in one step
        wait_for(lambda: not self.q.pending() and self.q.current is None, what="the queue to empty")


@pytest.fixture
def studio(workspace, monkeypatch):
    s = Studio(monkeypatch, workspace)
    yield s
    for slug in [s.q.current, *s.q.pending()]:
        if slug:
            s.q.stop(slug)


def tree(folder: Path, skip=("project.json",)) -> dict:
    return {p.relative_to(folder).as_posix(): (p.stat().st_size, p.stat().st_mtime_ns)
            for p in folder.rglob("*") if p.is_file() and p.name not in skip}


def test_ST2_a_stopped_waiting_project_leaves_the_queue_and_its_files_alone(studio):
    first, second, third = studio.project("first"), studio.project("second"), studio.project("third")
    studio.script[first] = studio.polite
    for s in (first, second, third):
        studio.q.submit(s)
    studio.running(first)
    before = tree(studio.ws.projects / second), tree(studio.ws.inbox)
    assert studio.q.stop(second) == "queued"
    assert studio.q.pending() == [third] and not studio.q.busy(second)
    st_ = Project(second).state
    assert st_["status"] == "stopped" and st_["note"] == "stopped by you" and st_["stopped_step"] == "ingest"
    assert (tree(studio.ws.projects / second), tree(studio.ws.inbox)) == before
    assert studio.q.stop(first) == "running"
    studio.idle()
    assert studio.order == [first, third]                       # ST3: the stopped one never ran
    assert studio.status(third) == "awaiting_review" and studio.status(second) == "stopped"
    assert (studio.ws.inbox / "second.mp4").read_bytes() == b"raw second"            # ST6


@posix
def test_ST1_ST3_ST4_ST6_stopping_the_running_job_ends_its_program_and_starts_the_next(studio):
    a, b, c = studio.project("a"), studio.project("b"), studio.project("c")
    studio.script[a] = studio.program
    for s in (a, b, c):
        studio.q.submit(s)
    studio.running(a)
    wait_for(lambda: a in studio.pids, what="the program to start")
    raw = studio.ws.projects / a / "source"
    raw.mkdir()
    (raw / "a.mp4").write_bytes(b"the raw footage, moved in by ingest")
    t0 = time.time()
    assert studio.q.stop(a) == "running"
    assert studio.status(a) in ("stopping", "stopped")          # ST1: never "running" after stop returns
    assert studio.q.wait_until_idle(a, cancel.GRACE + 2)
    assert time.time() - t0 < cancel.GRACE + 2 and gone(studio.pids[a])              # ST4
    state = Project(a).state
    assert state["status"] == "stopped" and state["note"] == "stopped by you" and state["stopped_step"] == "ingest"
    step = state["steps"]["ingest"]
    assert step["status"] == "stopped" and step["error"] is None and step["artifacts"] == []     # not "ffmpeg failed"
    assert state["steps"]["transcribe"]["status"] == "pending"
    assert not (studio.ws.projects / a / "steps" / "01_ingest" / "half.mp4").exists()             # no half output
    log = (studio.ws.projects / a / "steps" / "01_ingest" / "log.txt").read_text()
    assert "stopped by you" in log and "ERROR" not in log
    assert (raw / "a.mp4").read_bytes() == b"the raw footage, moved in by ingest"                 # ST6
    studio.idle()
    assert studio.order == [a, b, c]                                                              # ST3 / Q3
    assert studio.status(b) == studio.status(c) == "awaiting_review"


def test_a_step_that_reports_progress_stops_at_its_next_report(studio):
    a = studio.project("a")
    studio.script[a] = studio.polite
    studio.q.submit(a)
    studio.running(a)
    t0 = time.time()
    assert studio.q.stop(a) == "running"
    assert studio.q.wait_until_idle(a, 3) and time.time() - t0 < 3
    assert studio.status(a) == "stopped" and studio.step(a)["status"] == "stopped"


def test_ST1_work_that_cannot_be_interrupted_shows_stopping_then_stopped(studio):
    a = studio.project("a")
    studio.script[a] = studio.deaf
    studio.q.submit(a)
    studio.running(a)
    assert studio.q.stop(a) == "running"
    assert studio.status(a) == "stopping" and studio.q.busy(a)   # something still runs: it says so
    assert studio.q.stop(a) == "stopping"                        # ST5: asked twice
    assert studio.q.wait_until_idle(a, 5)
    state = Project(a).state
    # the call ran to its end, so that step is done; the run stopped before the next one
    assert state["status"] == "stopped" and state["stopped_step"] == "transcribe"
    assert state["steps"]["ingest"]["status"] == "done" and state["steps"]["transcribe"]["status"] == "pending"


def test_ST5_stopping_what_is_not_running_or_waiting_changes_nothing(studio):
    a = studio.project("a")
    studio.q.submit(a)
    studio.idle()
    before = Project(a).state
    assert studio.q.stop(a) is None and studio.q.stop("no-such-project") is None
    assert Project(a).state == before and before["status"] == "awaiting_review"


@posix
def test_a_stopped_project_runs_again_from_the_stopped_step_from_scratch(studio):
    a = studio.project("a")
    studio.script[a] = studio.program
    studio.q.submit(a)
    studio.running(a)
    wait_for(lambda: a in studio.pids, what="the program to start")
    studio.q.stop(a)
    assert studio.q.wait_until_idle(a, cancel.GRACE + 2)
    seen = []
    studio.script[a] = lambda ctx: (seen.append(sorted(p.name for p in ctx.dir.iterdir())), studio.quick(ctx))
    assert studio.q.submit(a, Project(a).state["stopped_step"])
    studio.idle()
    assert "half.mp4" not in seen[0]                             # the re-run did not find the half output
    state = Project(a).state
    assert state["status"] == "awaiting_review" and state["steps"]["ingest"]["status"] == "done"
    history = list((studio.ws.projects / a / "steps" / "01_ingest" / "history").glob("*/log.txt"))
    assert len(history) == 1 and "stopped by you" in history[0].read_text()          # AU2: the record is kept


def test_a_stop_in_the_instant_a_job_starts_never_runs_a_step(studio, monkeypatch):
    a = studio.project("a")
    real, gate = pipeline.run_project, threading.Event()

    def held(project, start="ingest", keep=()):
        gate.wait(5)
        return real(project, start, keep)
    monkeypatch.setattr(pipeline, "run_project", held)
    studio.q.submit(a)
    wait_for(lambda: studio.q.current == a, what="the worker to take it")
    assert studio.q.stop(a) == "running"
    gate.set()
    assert studio.q.wait_until_idle(a, 5)
    assert studio.order == [] and studio.status(a) == "stopped" and Project(a).state["steps"] == {}


@needs_ffmpeg
def test_a_stopped_ffmpeg_is_a_stop_not_an_ffmpeg_failure(studio):
    from app.media import run_ffmpeg
    a = studio.project("a")
    studio.script[a] = lambda ctx: run_ffmpeg(
        ["-re", "-f", "lavfi", "-i", "testsrc=size=320x240:rate=30:duration=600", str(ctx.dir / "normalized.mp4")],
        duration=600, progress=lambda f: None, log=ctx.log)
    studio.q.submit(a)
    studio.running(a)
    out = studio.ws.projects / a / "steps" / "01_ingest" / "normalized.mp4"
    wait_for(out.exists, what="ffmpeg to start writing")
    assert studio.q.stop(a) == "running"
    assert studio.q.wait_until_idle(a, cancel.GRACE + 2)
    step = studio.step(a)
    assert studio.status(a) == "stopped" and step["status"] == "stopped" and step["error"] is None
    assert not out.exists()
    assert "ffmpeg failed" not in (out.parent / "log.txt").read_text()


OPS = st.lists(st.one_of(st.tuples(st.just("submit"), st.sampled_from(["hold", "a", "b", "c"]),
                                   st.sampled_from(pipeline.STEP_NAMES)),
                         st.tuples(st.just("stop"), st.sampled_from(["hold", "a", "b", "c"]), st.none())),
               max_size=14)


@given(OPS)
@settings(max_examples=40, deadline=None)
def test_ST2_ST3_ST5_any_mix_of_submit_and_stop_matches_the_model(ops):
    """While one job ("hold") runs, any sequence of submit/stop leaves the waiting list equal to
    a plain model of it (Q1, Q2 with stop = remove), stop() says what the project was, and what
    runs afterwards is exactly the model's list, in order - nothing stopped runs (ST2, ST3)."""
    names = pipeline.STEP_NAMES
    with tempfile.TemporaryDirectory() as tmp, pytest.MonkeyPatch.context() as mp:
        isolate(mp, Path(tmp))
        ran, gate = [], threading.Event()

        def run(project, start="ingest", keep=()):
            if project.slug == "hold" and not ran:
                gate.wait(20)
            ran.append((project.slug, start))
            project.update(status="awaiting_review")
        mp.setattr(pipeline, "run_project", run)
        q = pipeline.JobQueue()
        for slug in ("hold", "a", "b", "c"):
            (Path(tmp) / "Projects" / slug).mkdir()
            Project(slug).update(slug=slug, status="awaiting_review")
        q.submit("hold")
        wait_for(lambda: q.current == "hold", what="the first job")
        waiting: list[tuple[str, str]] = []
        told, stopped = False, set()
        for op, slug, start in ops:
            if op == "submit":
                assert q.submit(slug, start)
                for i, (s, st_) in enumerate(waiting):
                    if s == slug:
                        if names.index(start) < names.index(st_):
                            waiting[i] = (slug, start)
                        break
                else:
                    waiting.append((slug, start))
                stopped.discard(slug)
            else:
                was = q.stop(slug)
                in_list = any(s == slug for s, _ in waiting)
                waiting = [j for j in waiting if j[0] != slug]
                if slug == "hold":
                    assert was == ("stopping" if told else "running")
                    told = True
                else:
                    assert was == ("queued" if in_list else None)                      # ST5
                    if in_list:
                        stopped.add(slug)
                        assert Project(slug).state["status"] == "stopped"
            assert q.pending() == [s for s, _ in waiting]                              # Q1, ST2
            if told:
                assert Project("hold").state["status"] == "stopping"                   # ST1
        gate.set()
        wait_for(lambda: len(ran) == 1 + len(waiting) and not q.pending() and q.current is None, what="the queue to drain")
        assert ran == [("hold", "ingest")] + waiting                                   # Q2, Q3, ST3
        for slug in ("hold", "a", "b", "c"):
            status = Project(slug).state["status"]
            assert status == ("stopped" if slug in stopped else "awaiting_review"), slug


# ------------------------------------------------------------------ model calls

def test_a_stop_ends_a_model_call_that_waits_for_its_next_token(workspace):
    """The connection is shut from the stopping thread: the read returns and the call is Stopped."""
    release = threading.Event()

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"            # chunked, as llama.cpp streams

        def log_message(self, *a):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length", 0) or 0))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            data = b'data: {"choices": [{"delta": {"content": "thinking about it"}}]}\n\n'
            self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
            self.wfile.flush()
            release.wait(20)                                     # ... and then nothing more

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    core.save_settings({**core.load_settings(), "llamacpp": {"base_url": f"http://127.0.0.1:{srv.server_address[1]}"}})
    token, got, result = cancel.CancelToken(), threading.Event(), []

    def job():
        llm.set_sink(lambda kind, payload: got.set() if kind == "output" else None)
        with cancel.bind(token):
            try:
                result.append(llm._stream_local({"model": "m", "messages": []}, "m"))
            except BaseException as e:           # noqa: BLE001 - the test looks at what it was
                result.append(e)
    t = threading.Thread(target=job, daemon=True)
    try:
        t.start()
        assert got.wait(10), "the first token never arrived"
        t0 = time.time()
        token.cancel()
        t.join(5)
        assert not t.is_alive() and time.time() - t0 < 3
        assert isinstance(result[0], cancel.Stopped), result
    finally:
        release.set()
        srv.shutdown()
        srv.server_close()


# ------------------------------------------------------------------ the API

@pytest.fixture
def live(studio, monkeypatch):
    """The real server on the real queue (stand-in steps), as the browser talks to it."""
    from fastapi.testclient import TestClient
    from app import server
    monkeypatch.setattr(server, "jobs", lambda: studio.q)
    monkeypatch.setattr(llm, "ensure_server", lambda *a, **k: None)
    monkeypatch.setattr(server, "STOP_WAIT", cancel.GRACE + 2)
    with TestClient(server.app, base_url="http://127.0.0.1:8765") as c:
        c.studio = studio
        yield c


@posix
def test_api_stop_running_then_rerun_from_the_gui(live):
    s = live.studio
    (s.ws.inbox / "take.mp4").write_bytes(b"raw take")
    (s.ws.inbox / "next.mp4").write_bytes(b"raw next")
    first = live.post("/api/run", json={"files": ["take.mp4"]}).json()["started"][0]
    s.script[first] = s.program
    s.running(first)
    wait_for(lambda: first in s.pids, what="the program to start")
    second = live.post("/api/run", json={"files": ["next.mp4"]}).json()["started"][0]
    assert live.get("/api/state").json()["queue"] == [second]

    r = live.post(f"/api/projects/{first}/stop")
    assert r.status_code == 200 and r.json() == {"ok": True, "was": "running", "status": "stopped"}
    assert gone(s.pids[first])                                                         # ST4
    state = live.get(f"/api/projects/{first}").json()["state"]
    assert state["status"] == "stopped" and state["steps"]["ingest"]["status"] == "stopped"
    assert state["note"] == "stopped by you"
    r = live.post(f"/api/projects/{first}/stop")                                       # ST5
    assert r.status_code == 409 and "not running or queued" in r.json()["detail"]
    s.idle()
    assert s.status(second) == "awaiting_review"                                       # ST3

    s.script[first] = s.quick                    # RESUME: the existing re-run, from the stopped step
    assert live.post(f"/api/projects/{first}/rerun", json={"step": state["stopped_step"]}).status_code == 200
    s.idle()
    assert s.status(first) == "awaiting_review"


def test_api_stop_queued_and_everything_that_cannot_be_stopped(live):
    s = live.studio
    a, b = s.project("a"), s.project("b")
    s.script[a] = s.polite
    s.q.submit(a)
    s.running(a)
    s.q.submit(b)
    r = live.post(f"/api/projects/{b}/stop")
    assert r.status_code == 200 and r.json() == {"ok": True, "was": "queued", "status": "stopped"}
    assert live.get("/api/state").json()["queue"] == []
    assert (s.ws.inbox / "b.mp4").read_bytes() == b"raw b"                             # ST2, ST6
    assert live.post(f"/api/projects/{b}/stop").status_code == 409
    assert live.post("/api/projects/nope/stop").status_code == 404
    assert live.post(f"/api/projects/{a}/stop").json()["status"] == "stopped"
    s.script[a] = s.quick                        # before it is queued: the worker may start it at once
    for slug in (a, b):                          # a stopped project is not "busy": it can be run again
        assert live.post(f"/api/projects/{slug}/rerun", json={"step": "ingest"}).status_code == 200
    s.idle()


def test_api_stop_while_the_step_cannot_be_interrupted_answers_stopping_then_409(live, monkeypatch):
    from app import server
    s = live.studio
    a = s.project("a")
    s.script[a] = s.deaf
    s.q.submit(a)
    s.running(a)
    monkeypatch.setattr(server, "STOP_WAIT", 0.05)
    r = live.post(f"/api/projects/{a}/stop")
    assert r.status_code == 200 and r.json() == {"ok": True, "was": "running", "status": "stopping"}
    r = live.post(f"/api/projects/{a}/stop")
    assert r.status_code == 409 and "already stopping" in r.json()["detail"]
    assert live.post(f"/api/projects/{a}/rerun", json={"step": "ingest"}).status_code == 409     # still busy
    assert s.q.wait_until_idle(a, 5) and s.status(a) == "stopped"


def test_api_ST1_a_project_that_only_says_running_is_set_right(client, workspace):
    """Nothing runs for it (e.g. project.json was copied from elsewhere): STOP makes it say so."""
    from tests.test_server_api import _project
    p = _project(workspace, status="running", steps={"cut": {"status": "running", "started": 5.0}})
    r = client.post(f"/api/projects/{p.slug}/stop")
    assert r.status_code == 200 and r.json()["status"] == "stopped"
    assert p.state["steps"]["cut"]["status"] == "stopped" and p.state["stopped_step"] == "cut"
    assert client.post(f"/api/projects/{p.slug}/stop").status_code == 409


def test_a_project_left_stopping_by_a_server_restart_is_stopped_not_an_error(workspace, request):
    from tests.test_server_api import _project
    p = _project(workspace, status="stopping", current_step="reframe",
                 steps={"reframe": {"status": "running", "started": 5.0}})
    request.getfixturevalue("client")
    assert p.state["status"] == "stopped" and p.state["steps"]["reframe"]["status"] == "stopped"
    assert p.state["stopped_step"] == "reframe"
