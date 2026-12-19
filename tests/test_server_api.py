"""HTTP API of the server, run for real against an isolated workspace (no GPU, no LLM, no
desktop). These are the calls the browser makes; each must answer cleanly on a machine where
llama.cpp, ComfyUI, nvidia-smi, Kdenlive and a desktop session are all absent."""
from __future__ import annotations

import json

import pytest

from app.core import Project
from app.pipeline import STEP_NAMES


def _project(ws, slug="2026-01-01-demo", **state):
    d = ws.projects / slug
    d.mkdir(parents=True)
    base = {"slug": slug, "source_name": "demo.mp4", "source_path": str(ws.inbox / "demo.mp4"),
            "status": "awaiting_review", "created": 1_700_000_000.0, "steps": {},
            "selected_hook": None, "notes": []}
    (d / "project.json").write_text(json.dumps({**base, **state}))
    return Project(slug)


def _rendered(ws, slug="2026-01-01-demo", **state):
    p = _project(ws, slug, **state)
    (p.dir / "render").mkdir()
    (p.dir / "render" / f"{slug}.mp4").write_bytes(b"\0" * 2048)
    return p


# ------------------------------------------------------------------ basics

def test_ping(client):
    p = client.get("/api/ping").json()
    assert p["ok"] is True and p["app"] == "reelstudio" and p["pid"] > 0 and p["root"]


def test_index_and_static_assets_are_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "REELSTUDIO" in r.text
    for f in ("app.js", "style.css", "icon.svg"):
        assert client.get(f"/{f}").status_code == 200, f


def test_state_on_an_empty_workspace(client):
    s = client.get("/api/state").json()
    assert [x["name"] for x in s["steps"]] == STEP_NAMES
    assert s["inbox"] == [] and s["projects"] == [] and s["queue"] == [] and s["current"] is None
    assert s["settings"]["server"]["port"] == 8765


def test_state_lists_only_videos_in_the_inbox(client, workspace):
    for name in ("b.MOV", "a.mp4", "notes.txt", ".hidden"):
        (workspace.inbox / name).write_bytes(b"x")
    assert client.get("/api/state").json()["inbox"] == ["a.mp4", "b.MOV"]


def test_state_survives_a_corrupt_project_file(client, workspace):
    _project(workspace, "good")
    bad = workspace.projects / "bad"
    bad.mkdir()
    (bad / "project.json").write_text("{ not json")
    r = client.get("/api/state")
    assert r.status_code == 200
    assert "good" in [p.get("slug") for p in r.json()["projects"]]


def test_state_survives_a_missing_inbox_folder(client, workspace):
    workspace.inbox.rmdir()
    r = client.get("/api/state")
    assert r.status_code == 200 and r.json()["inbox"] == []


def test_gpu_without_nvidia_smi_is_empty_not_an_error(client, monkeypatch):
    from app import server

    def boom(*a, **k):
        raise FileNotFoundError("nvidia-smi")
    monkeypatch.setattr(server.subprocess, "run", boom)
    r = client.get("/api/gpu")
    assert r.status_code == 200 and r.json() == {}


def test_models_without_any_llm_server(client, monkeypatch):
    import requests

    from app import llm

    def refuse(*a, **k):
        raise requests.ConnectionError("connection refused")
    monkeypatch.setattr(llm.requests, "get", refuse)
    r = client.get("/api/models")
    assert r.status_code == 200
    m = r.json()
    assert set(m) >= {"llm", "transcribe", "image"}
    assert m["local_online"] is False and not any(x.startswith("llamacpp:") for x in m["llm"])
    monkeypatch.setattr(llm.shutil, "which", lambda name: "/usr/bin/claude")
    assert any(x.startswith("claude:") for x in client.get("/api/models").json()["llm"])   # selectable offline
    monkeypatch.setattr(llm.shutil, "which", lambda name: None)
    assert client.get("/api/models").json()["llm"] == []


# ------------------------------------------------------------------ settings

def test_set_step_model_and_think_persist(client, workspace):
    assert client.post("/api/settings/step", json={"step": "cut", "model": "claude:sonnet"}).status_code == 200
    assert client.post("/api/settings/think", json={"step": "cut", "think": False}).status_code == 200
    s = workspace.settings()
    assert s["steps"]["cut"] == "claude:sonnet" and s["think"]["cut"] is False


def test_set_step_model_rejects_an_unknown_step(client, workspace):
    r = client.post("/api/settings/step", json={"step": "nope", "model": "x"})
    assert r.status_code == 400
    assert "nope" not in workspace.settings()["steps"]


def test_settings_patch_only_changes_allowed_keys(client, workspace):
    r = client.post("/api/settings", json={"target_seconds": 45, "keys": {"pexels": "abc"},
                                           "server": {"port": 1}})
    assert r.status_code == 200
    s = workspace.settings()
    assert s["target_seconds"] == 45 and s["keys"]["pexels"] == "abc" and s["server"]["port"] == 8765


def test_settings_file_missing_a_section_does_not_crash_the_api(client, workspace):
    s = json.loads(workspace.config.read_text())
    del s["think"], s["keys"]
    workspace.config.write_text(json.dumps(s))
    assert client.get("/api/state").status_code == 200
    assert client.post("/api/settings/think", json={"step": "cut", "think": True}).status_code == 200
    assert client.post("/api/settings", json={"keys": {"pexels": "k"}}).status_code == 200
    assert workspace.settings()["keys"]["pexels"] == "k"


@pytest.mark.parametrize("patch", [
    {"target_seconds": "abc"}, {"target_seconds": -5}, {"target_seconds": True},
    {"target_seconds": 100000}, {"keys": "notadict"}, {"keys": {"pexels": 5}},
])
def test_settings_patch_rejects_bad_values(client, workspace, patch):
    before = workspace.settings()
    r = client.post("/api/settings", json=patch)
    assert r.status_code == 400, r.text
    assert workspace.settings() == before


def test_gui_changes_never_touch_the_tracked_defaults(client, workspace):
    """The GUI used to rewrite config/settings.json, so `git pull` conflicted on every machine."""
    before = workspace.config.read_bytes()
    client.post("/api/settings/step", json={"step": "cut", "model": "claude:opus"})
    client.post("/api/settings/think", json={"step": "hooks", "think": True})
    client.post("/api/settings", json={"target_seconds": 30, "keys": {"pexels": "secret"}})
    assert workspace.config.read_bytes() == before
    local = json.loads(workspace.local.read_text())
    assert local == {"steps": {"cut": "claude:opus"}, "think": {"hooks": True},
                     "target_seconds": 30, "keys": {"pexels": "secret"}}


@pytest.mark.parametrize("which", ["config", "local"])
def test_broken_settings_file_says_which_file_and_how_to_fix(client, workspace, which):
    path = getattr(workspace, which)
    path.write_text('{"server": {"port": 8765,}')
    r = client.get("/api/state")
    assert r.status_code == 500
    d = r.json()
    assert d["kind"] == "settings" and str(path) in d["detail"] and "line 1" in d["detail"]
    path.unlink()
    if which == "local":
        assert client.get("/api/state").status_code == 200


# ------------------------------------------------------------------ run

def test_run_all_creates_and_queues_one_project_per_inbox_video(client, workspace, no_jobs):
    (workspace.inbox / "My Clip 1.mp4").write_bytes(b"x")
    (workspace.inbox / "second.mov").write_bytes(b"x")
    started = client.post("/api/run", json={}).json()["started"]
    assert len(started) == 2 and [s for s, _ in no_jobs.submitted] == started
    for slug in started:
        st = Project(slug).state
        assert st["status"] == "queued" and st["slug"] == slug


def test_run_ignores_missing_files_and_path_traversal(client, workspace, no_jobs):
    (workspace.root / "secret.mp4").write_bytes(b"x")
    r = client.post("/api/run", json={"files": ["nope.mp4", "../secret.mp4"]})
    assert r.status_code == 200 and r.json()["started"] == [] and no_jobs.submitted == []


def test_running_the_same_file_twice_gets_distinct_projects(client, workspace):
    (workspace.inbox / "a.mp4").write_bytes(b"x")
    a = client.post("/api/run", json={"files": ["a.mp4"]}).json()["started"]
    b = client.post("/api/run", json={"files": ["a.mp4"]}).json()["started"]
    assert len(a) == len(b) == 1 and a != b


# ------------------------------------------------------------------ projects

@pytest.mark.parametrize("method,path,body", [
    ("get", "/api/projects/ghost", None),
    ("get", "/api/projects/ghost/file?path=x", None),
    ("get", "/api/projects/ghost/io/cut", None),
    ("get", "/api/projects/ghost/audit", None),
    ("get", "/api/projects/ghost/audit/cut", None),
    ("post", "/api/projects/ghost/rerun", {"step": "cut"}),
    ("post", "/api/projects/ghost/hook", {"hook_id": 1}),
    ("post", "/api/projects/ghost/clips", {"indices": [0]}),
    ("post", "/api/projects/ghost/caption", {"text": "x"}),
    ("post", "/api/projects/ghost/approve", {}),
    ("post", "/api/projects/ghost/reject", {"note": "x"}),
    ("post", "/api/projects/ghost/open", {"what": "project_folder"}),
])
def test_unknown_project_is_404_everywhere(client, method, path, body):
    r = client.get(path) if method == "get" else client.post(path, json=body)
    assert r.status_code == 404, r.text


def test_project_detail_of_a_fresh_project_has_empty_logs(client, workspace):
    _project(workspace)
    d = client.get("/api/projects/2026-01-01-demo").json()
    assert d["state"]["slug"] == "2026-01-01-demo" and d["caption"] == ""
    assert set(d["logs"]) == set(STEP_NAMES) and not any(d["logs"].values())


def test_project_file_serves_inside_and_refuses_outside(client, workspace):
    p = _project(workspace)
    (p.dir / "caption.md").write_text("hello")
    (workspace.root / "secret.txt").write_text("nope")
    sibling = workspace.projects / "2026-01-01-demo-other"      # shares the slug as a prefix
    sibling.mkdir()
    (sibling / "private.txt").write_text("nope")
    assert client.get("/api/projects/2026-01-01-demo/file", params={"path": "caption.md"}).text == "hello"
    for path in ("../../secret.txt", "../2026-01-01-demo-other/private.txt", "missing.txt", "/etc/hostname"):
        r = client.get("/api/projects/2026-01-01-demo/file", params={"path": path})
        assert r.status_code == 404, path


def test_model_io_and_audit_of_a_step_that_never_ran(client, workspace):
    _project(workspace)
    assert client.get("/api/projects/2026-01-01-demo/io/cut").json()["calls"] == []
    assert client.get("/api/projects/2026-01-01-demo/audit/cut").status_code == 404
    assert client.get("/api/projects/2026-01-01-demo/audit").status_code == 200


def test_rerun_validates_the_step_and_queues(client, workspace, no_jobs):
    _project(workspace)
    assert client.post("/api/projects/2026-01-01-demo/rerun", json={"step": "nope"}).status_code == 400
    assert client.post("/api/projects/2026-01-01-demo/rerun", json={"step": "captions"}).status_code == 200
    assert no_jobs.submitted == [("2026-01-01-demo", "captions")]
    assert Project("2026-01-01-demo").state["status"] == "queued"


def _with_hooks(ws, slug="2026-01-01-demo"):
    d = ws.projects / slug / "steps" / f"{STEP_NAMES.index('hooks') + 1:02d}_hooks"
    d.mkdir(parents=True)
    (d / "hooks.json").write_text(json.dumps({"options": [{"id": 1}, {"id": 3}]}))


def test_choose_hook_rejects_an_id_the_project_does_not_have(client, workspace, no_jobs):
    _project(workspace)
    assert client.post("/api/projects/2026-01-01-demo/hook", json={"hook_id": 99}).status_code == 400
    _with_hooks(workspace)
    assert client.post("/api/projects/2026-01-01-demo/hook", json={"hook_id": 99}).status_code == 400
    assert Project("2026-01-01-demo").state["selected_hook"] is None and no_jobs.submitted == []


def test_rerun_and_hook_are_refused_while_the_project_runs(client, workspace, no_jobs):
    _project(workspace, status="running")
    _with_hooks(workspace)
    no_jobs.busy_slugs.add("2026-01-01-demo")
    assert client.post("/api/projects/2026-01-01-demo/rerun", json={"step": "cut"}).status_code == 409
    assert client.post("/api/projects/2026-01-01-demo/hook", json={"hook_id": 1}).status_code == 409
    assert no_jobs.submitted == [] and Project("2026-01-01-demo").state["status"] == "running"


def test_run_refuses_files_that_are_not_videos(client, workspace, no_jobs):
    (workspace.inbox / "notes.txt").write_text("x")
    (workspace.inbox / "folder.mp4").mkdir()
    r = client.post("/api/run", json={"files": ["notes.txt", "folder.mp4"]})
    assert r.json()["started"] == [] and (workspace.inbox / "notes.txt").exists()


def test_choose_hook_saves_it_and_reassembles(client, workspace, no_jobs):
    _project(workspace)
    _with_hooks(workspace)
    assert client.post("/api/projects/2026-01-01-demo/hook", json={"hook_id": 3}).status_code == 200
    assert Project("2026-01-01-demo").state["selected_hook"] == 3
    assert no_jobs.submitted == [("2026-01-01-demo", "assemble")]


def test_clips_only_for_long_source_videos(client, workspace):
    _project(workspace)
    assert client.post("/api/projects/2026-01-01-demo/clips", json={"indices": [0]}).status_code == 400


def test_caption_round_trip_keeps_unicode(client, workspace):
    _project(workspace)
    text = "Local AI — 26B params 🚀\n#ai #réel"
    assert client.post("/api/projects/2026-01-01-demo/caption", json={"text": text}).status_code == 200
    assert client.get("/api/projects/2026-01-01-demo").json()["caption"] == text


# ------------------------------------------------------------------ approve / reject

def test_approve_before_render_is_refused(client, workspace):
    _project(workspace)
    r = client.post("/api/projects/2026-01-01-demo/approve", json={})
    assert r.status_code == 400
    assert Project("2026-01-01-demo").state["status"] == "awaiting_review"
    assert not (workspace.finished / "2026-01-01-demo").exists()


def test_approve_copies_video_and_caption_to_finished(client, workspace):
    p = _rendered(workspace)
    (p.dir / "caption.md").write_text("cap")
    r = client.post("/api/projects/2026-01-01-demo/approve", json={})
    assert r.status_code == 200
    dest = workspace.finished / "2026-01-01-demo"
    assert (dest / "2026-01-01-demo.mp4").stat().st_size == 2048
    assert (dest / "caption.md").read_text() == "cap"
    st = p.state
    assert st["status"] == "approved" and st["finished_path"] == str(dest)
    assert (p.dir / "render" / "2026-01-01-demo.mp4").exists()      # the project keeps its copy


def test_approve_twice_is_idempotent(client, workspace):
    _rendered(workspace)
    for _ in range(2):
        assert client.post("/api/projects/2026-01-01-demo/approve", json={}).status_code == 200
    assert len(list((workspace.finished / "2026-01-01-demo").iterdir())) == 1


def test_reject_records_the_note(client, workspace):
    _project(workspace)
    assert client.post("/api/projects/2026-01-01-demo/reject", json={"note": "bad cut"}).status_code == 200
    assert client.post("/api/projects/2026-01-01-demo/reject", json={"note": ""}).status_code == 200
    st = Project("2026-01-01-demo").state
    assert st["status"] == "rejected" and st["notes"] == ["bad cut"]


# ------------------------------------------------------------------ desktop integration

def test_open_rejects_unknown_targets(client, workspace):
    _project(workspace)
    assert client.post("/api/projects/2026-01-01-demo/open", json={"what": "rm -rf"}).status_code == 400
    assert client.opened == []


def test_open_without_a_desktop_reports_instead_of_crashing(client, workspace, monkeypatch):
    """No xdg-open / Kdenlive (server, WSL, container): a clear answer, never a 500."""
    from app import server
    _project(workspace)

    def missing(cmd, **k):
        raise FileNotFoundError(cmd[0])
    monkeypatch.setattr(server.subprocess, "Popen", missing)
    for path, body in (("/api/projects/2026-01-01-demo/open", {"what": "project_folder"}),
                       ("/api/projects/2026-01-01-demo/open", {"what": "kdenlive"}),
                       ("/api/open_inbox", {})):
        r = client.post(path, json=body)
        assert r.status_code == 200, r.text
        assert r.json()["ok"] is False and r.json()["path"]


# ------------------------------------------------------------------ startup + websocket

def test_startup_marks_interrupted_projects_as_stopped(workspace, no_jobs, monkeypatch):
    from fastapi.testclient import TestClient

    from app import llm, server
    monkeypatch.setattr(llm, "ensure_server", lambda *a, **k: None)
    _project(workspace, "was-running", status="running", current_step="cut",
             steps={"ingest": {"status": "done"}, "cut": {"status": "running", "started": 1.0}})
    _project(workspace, "was-queued", status="queued")
    _project(workspace, "was-done", status="approved")
    with TestClient(server.app):
        pass
    run = Project("was-running").state
    assert run["status"] == "error" and run["current_step"] is None
    assert run["steps"]["cut"]["status"] == "error" and run["steps"]["ingest"]["status"] == "done"
    assert Project("was-queued").state["status"] == "error"
    assert Project("was-done").state["status"] == "approved"


def test_websocket_receives_project_updates(client, workspace):
    p = _project(workspace)
    with client.websocket_connect("/ws") as ws:
        p.update(status="approved")
        for _ in range(20):
            ev = ws.receive_json()
            if ev["type"] == "project":
                break
        assert ev["slug"] == p.slug and ev["state"]["status"] == "approved" and "ts" in ev
