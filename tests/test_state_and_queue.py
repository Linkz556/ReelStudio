"""Project state files under concurrency, and the job queue's invariants (Q1-Q4)."""
from __future__ import annotations

import json
import threading
import time

from hypothesis import given, settings, strategies as st

from app import core, history, pipeline
from app.core import Project, read_json, slugify, write_json
from app.pipeline import STEP_NAMES


def _hammer(n_threads, fn):
    errors: list[BaseException] = []

    def work(i):
        try:
            fn(i)
        except BaseException as e:      # noqa: BLE001 - the test reports every failure
            errors.append(e)
    threads = [threading.Thread(target=work, args=(i,)) for i in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return errors


# ------------------------------------------------------------------ atomic state

def test_concurrent_project_updates_never_raise_and_lose_nothing(workspace):
    """Every caller builds its own Project(slug); the lock must still be shared between them."""
    (workspace.projects / "p").mkdir()
    Project("p").update(slug="p")
    errors = _hammer(12, lambda i: [Project("p").update(**{f"f{i}_{k}": k}) for k in range(40)])
    assert errors == []
    state = Project("p").state
    assert all(state[f"f{i}_{k}"] == k for i in range(12) for k in range(40))
    assert list(workspace.projects.glob("p/*.tmp")) == []


def test_step_updates_and_project_updates_interleave_safely(workspace):
    (workspace.projects / "p").mkdir()
    Project("p").update(slug="p", steps={})

    def work(i):
        for k in range(40):
            if i % 2:
                Project("p").step_update(f"s{i}", progress=k)
            else:
                Project("p").update(**{f"f{i}": k})
    assert _hammer(8, work) == []
    state = Project("p").state
    assert all(state["steps"][f"s{i}"]["progress"] == 39 for i in (1, 3, 5, 7))
    assert all(state[f"f{i}"] == 39 for i in (0, 2, 4, 6))


def test_readers_never_see_a_half_written_file(tmp_path):
    path = tmp_path / "x.json"
    write_json(path, {"n": 0, "pad": "x" * 20000})
    stop = threading.Event()
    bad: list = []

    def read():
        while not stop.is_set():
            data = read_json(path, "MISSING")
            if not isinstance(data, dict) or len(data["pad"]) != 20000:
                bad.append(data)
            time.sleep(0.001)           # the GUI polls; it does not hold the file open non-stop
    readers = [threading.Thread(target=read, daemon=True) for _ in range(4)]
    for r in readers:
        r.start()
    try:
        errors = _hammer(4, lambda i: [write_json(path, {"n": k, "pad": "x" * 20000}) for k in range(60)])
    finally:                            # a failure here must not leave readers spinning forever
        stop.set()
        for r in readers:
            r.join()
    assert errors == []
    assert bad == [] and list(tmp_path.glob("*.tmp")) == []


def test_write_json_keeps_unicode_readable(tmp_path):
    write_json(tmp_path / "u.json", {"t": "réel — 日本 🚀"})
    assert "réel — 日本 🚀" in (tmp_path / "u.json").read_text(encoding="utf-8")
    assert read_json(tmp_path / "u.json")["t"] == "réel — 日本 🚀"


def test_read_json_default_on_missing_corrupt_or_binary(tmp_path):
    (tmp_path / "bad.json").write_text("{ nope")
    (tmp_path / "bin.json").write_bytes(b"\xff\xfe\x00")
    for name in ("absent.json", "bad.json", "bin.json"):
        assert read_json(tmp_path / name, {"d": 1}) == {"d": 1}


def test_concurrent_settings_changes_keep_every_change(workspace):
    def work(i):
        with core.file_lock(core.LOCAL_CONFIG):
            s = core.load_settings()
            s.setdefault("keys", {})[f"k{i}"] = str(i)
            core.save_settings(s)
    assert _hammer(10, work) == []
    assert all(core.load_settings()["keys"][f"k{i}"] == str(i) for i in range(10))


def test_concurrent_history_records_keep_every_video(workspace):
    assert _hammer(10, lambda i: history.record(f"v{i}", {"hash": "0"})) == []
    assert {v["slug"] for v in history.recent("none", 50)} == {f"v{i}" for i in range(10)}


# ------------------------------------------------------------------ projects

def test_create_gives_every_project_its_own_folder(workspace):
    src = workspace.inbox / "Same Name.mp4"
    slugs = [Project.create(src).slug for _ in range(5)]
    assert len(set(slugs)) == 5 and all((workspace.projects / s / "project.json").exists() for s in slugs)


def test_all_skips_folders_without_state_and_sorts_newest_first(workspace):
    (workspace.projects / "stray").mkdir()
    (workspace.projects / "stray.txt").write_text("x")
    for slug, created in (("old", 1.0), ("new", 2.0)):
        (workspace.projects / slug).mkdir()
        (workspace.projects / slug / "project.json").write_text(json.dumps({"slug": slug, "created": created}))
    assert [p.slug for p in Project.all()] == ["new", "old"]


@given(st.text(max_size=120))
@settings(max_examples=200)
def test_slugify_is_always_a_safe_folder_name(name):
    s = slugify(name)
    assert 1 <= len(s) <= 48
    assert all(c.isascii() and (c.isalnum() or c == "-") for c in s) and s == s.lower()
    assert not s.startswith("-") and not s.endswith("-")


# ------------------------------------------------------------------ job queue

class _Queue:
    """A real JobQueue whose run_project is a recorder the test can hold open."""

    def __init__(self, monkeypatch, ws):
        self.ws, self.ran, self.gate = ws, [], threading.Event()
        self.gate.set()
        self.active = self.max_active = 0
        monkeypatch.setattr(pipeline, "run_project", self._run)
        self.q = pipeline.JobQueue()

    def _run(self, project, start="ingest", keep=()):
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        self.gate.wait(10)
        self.ran.append((project.slug, start))
        self.active -= 1
        if project.slug == "boom":
            raise RuntimeError("step blew up")

    def project(self, slug, **state):
        (self.ws.projects / slug).mkdir(exist_ok=True)
        Project(slug).update(slug=slug, **state)
        return slug

    def wait(self, n, timeout=10):
        t0 = time.time()
        while len(self.ran) < n and time.time() - t0 < timeout:
            time.sleep(0.01)
        t0 = time.time()
        while self.q.current is not None and time.time() - t0 < timeout:
            time.sleep(0.01)
        assert len(self.ran) >= n, self.ran


def test_Q3_jobs_run_one_at_a_time_in_order(workspace, monkeypatch):
    q = _Queue(monkeypatch, workspace)
    for s in ("a", "b", "c", "d"):
        q.q.submit(q.project(s))
    q.wait(4)
    assert [s for s, _ in q.ran] == ["a", "b", "c", "d"] and q.max_active == 1


def test_Q1_Q2_a_waiting_project_is_queued_once_from_its_earliest_step(workspace, monkeypatch):
    q = _Queue(monkeypatch, workspace)
    q.gate.clear()
    q.q.submit(q.project("first"))            # occupies the worker
    time.sleep(0.1)
    q.project("p")
    q.q.submit("p", "render")
    q.q.submit("p", "captions")
    q.q.submit("p", "render")
    q.q.submit("p", "cut")
    q.q.submit("p", "kdenlive")
    assert q.q.pending() == ["p"] and q.q.busy("p") and q.q.busy("first") and not q.q.busy("x")
    q.gate.set()
    q.wait(2)
    assert q.ran == [("first", "ingest"), ("p", "cut")]


@given(st.lists(st.tuples(st.sampled_from(["a", "b", "c"]), st.sampled_from(STEP_NAMES)), max_size=25))
@settings(max_examples=60, deadline=None)
def test_Q1_Q2_hold_for_any_submission_order(subs):
    """Pure check of the waiting-list rule against a reference model."""
    waiting: list[tuple[str, str]] = []
    for slug, start in subs:                              # the rule in JobQueue.submit
        for i, (s, st_) in enumerate(waiting):
            if s == slug:
                if STEP_NAMES.index(start) < STEP_NAMES.index(st_):
                    waiting[i] = (slug, start)
                break
        else:
            waiting.append((slug, start))
    slugs = [s for s, _ in waiting]
    assert len(slugs) == len(set(slugs))                                              # Q1
    for slug, start in waiting:                                                       # Q2
        assert STEP_NAMES.index(start) == min(STEP_NAMES.index(b) for a, b in subs if a == slug)
    assert slugs == list(dict.fromkeys(s for s, _ in subs))        # first-come order kept


def test_queue_survives_a_job_that_raises(workspace, monkeypatch):
    q = _Queue(monkeypatch, workspace)
    q.q.submit(q.project("boom"))
    q.q.submit(q.project("after"))
    q.wait(2)
    assert [s for s, _ in q.ran] == ["boom", "after"]


def test_Q4_unknown_projects_are_refused_and_never_created(workspace, monkeypatch):
    q = _Queue(monkeypatch, workspace)
    assert q.q.submit("ghost") is False
    time.sleep(0.1)
    assert q.ran == [] and not (workspace.projects / "ghost").exists()


def test_Q4_a_job_queued_under_the_old_name_follows_the_rename(workspace, monkeypatch):
    q = _Queue(monkeypatch, workspace)
    q.gate.clear()
    q.q.submit(q.project("first"))
    time.sleep(0.1)
    q.q.submit(q.project("2026-01-01-raw-name"), "overlays")
    (workspace.projects / "2026-01-01-raw-name").rename(workspace.projects / "2026-01-01_topic")
    Project("2026-01-01_topic").update(slug="2026-01-01_topic", renamed_from="2026-01-01-raw-name")
    q.gate.set()
    q.wait(2)
    assert q.ran[1] == ("2026-01-01_topic", "overlays")
    assert not (workspace.projects / "2026-01-01-raw-name").exists()


def test_Q4_a_project_deleted_while_waiting_is_dropped(workspace, monkeypatch):
    import shutil
    q = _Queue(monkeypatch, workspace)
    q.gate.clear()
    q.q.submit(q.project("first"))
    time.sleep(0.1)
    q.q.submit(q.project("doomed"))
    shutil.rmtree(workspace.projects / "doomed")
    q.q.submit(q.project("last"))
    q.gate.set()
    q.wait(2)
    assert [s for s, _ in q.ran] == ["first", "last"] and not (workspace.projects / "doomed").exists()


# ------------------------------------------------------------------ step folders

def test_old_step_folders_are_renumbered_and_artifacts_follow(workspace):
    (workspace.projects / "p" / "steps" / "03_reframe").mkdir(parents=True)
    (workspace.projects / "p" / "steps" / "03_reframe" / "crop_track.json").write_text("{}")
    (workspace.projects / "p" / "steps" / "09_gone").mkdir()
    p = Project("p")
    p.update(slug="p", steps={"reframe": {"artifacts": [{"path": "steps/03_reframe/crop_track.json"}]}})
    pipeline._remove_stale_dirs(p)
    want = f"steps/{STEP_NAMES.index('reframe') + 1:02d}_reframe"
    assert (p.dir / want / "crop_track.json").exists() and (p.dir / "steps" / "_old" / "09_gone").exists()
    assert p.state["steps"]["reframe"]["artifacts"][0]["path"] == f"{want}/crop_track.json"
