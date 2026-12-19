"""The back end keeps its promises when its inputs are wrong, its tools misbehave, or it is
interrupted. Written to docs/testing/backend-test-agent.md; every test here failed first.

    R1  no request - whatever its path, parameters or body - gets a 5xx, and none changes a
        file it should not
    R2  a damaged project.json is never overwritten, never hides the other projects, and never
        stops the server from starting
    R3  a job that fails for ANY reason ends as "error" with the reason - never stuck "running"
    R4  an interrupted move of raw footage is finished on the next run, not mistaken for done
    R5  output of ffprobe and of the image APIs is untrusted: odd shapes give a clear error or
        are skipped, never a KeyError / TypeError / ZeroDivisionError
    R6  one clip is made once, and a clip that fails leaves no half-made project behind"""
from __future__ import annotations

import itertools
import json
import threading
import time
from pathlib import Path

import pytest
from hypothesis import given, settings, strategies as st

from app import core, media, pipeline, sources
from app.core import Project

ME = "http://127.0.0.1:8765"


@pytest.fixture
def api(workspace, no_jobs, monkeypatch):
    from fastapi.testclient import TestClient

    from app import llm, server
    monkeypatch.setattr(llm, "ensure_server", lambda *a, **k: None)
    monkeypatch.setattr(server.subprocess, "Popen", lambda *a, **k: None)
    with TestClient(server.app, base_url=ME, raise_server_exceptions=False) as c:
        yield c


def _wait(cond, seconds=10.0):
    end = time.time() + seconds
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.02)
    return False


# ------------------------------------------------------------------ R1: no 5xx, whatever is sent

BODIES = [None, {}, [], "x", 5, {"step": None}, {"step": 5}, {"step": "nope"}, {"step": "cut"},
          {"step": "cut", "model": "x" * 100_000}, {"step": "cut", "think": "yes"}, {"hook_id": "a"},
          {"hook_id": 2 ** 70}, {"hook_id": -1}, {"hook_id": True}, {"indices": "all"},
          {"indices": [2 ** 70, -1, None]}, {"indices": [0]}, {"indices": list(range(5000))},
          {"text": None}, {"text": 5}, {"text": "x" * 3_000_000}, {"note": {"a": 1}}, {"note": "\x00"},
          {"what": "../../etc"}, {"what": "kdenlive"}, {"files": "a.mp4"}, {"files": [None]},
          {"files": ["../../etc/passwd", "/etc/passwd", "-rf.mp4"]}, {"target_seconds": 1e308},
          {"keys": {"a": {"b": 1}}}, {"server": {"port": "x"}}, {"a": {"b": {"c": {"d": 1}}}}]
RAW = [b"", b"{", b"\xff\xfe", b"null", b"[" * 5000, b'{"step":"cut","step":"split"}']
PATHS = ["", ".", "..", "../project.json", "/etc/passwd", "project.json", "steps", "a\x00b", "x" * 5000,
         "..\\..\\x", "%2e%2e/x"]


def test_no_route_answers_5xx_whatever_it_is_sent(api, workspace):                # R1
    from app import server
    good = Project.create(core.INBOX / "a.mp4")
    long = Project.create(core.INBOX / "long.mp4")
    long.update(kind="source")
    for name, text in (("bad", "{ not json"), ("empty", "{}"), ("list", "[1, 2]"),
                       ("weird", json.dumps({"slug": 5, "steps": "x", "status": None, "created": "soon",
                                             "notes": "n", "children": [1], "kind": "source"}))):
        Project.create(core.INBOX / f"{name}.mp4").state_path.write_text(text)
    slugs = [p.name for p in core.PROJECTS.iterdir()] + ["ghost", "%2e%2e", "a" * 5000, ".hidden", "CON"]
    routes = [(m, r.path) for r in server.app.routes if hasattr(r, "methods")
              for m in r.methods if m in ("GET", "POST")]
    assert len(routes) >= 20                                         # the inventory: every route is exercised
    failures = []
    for method, path in routes:
        for slug, step in itertools.product(slugs if "{slug}" in path else [""],
                                            ["cut", "nope", "%2e%2e", "a" * 3000] if "{step}" in path else [""]):
            url = path.replace("{slug}", slug).replace("{step}", step)
            if method == "GET":
                trials = [{"params": {"path": q}} for q in PATHS] if path.endswith("/file") else [{}]
            else:
                trials = [{"json": b} for b in BODIES] + [{"content": r, "headers": {"Content-Type": "application/json"}} for r in RAW]
            for kw in trials:
                r = api.request(method, url, **kw)
                if r.status_code >= 500:
                    failures.append((method, path, slug[:20], str(kw)[:60], r.text[:80]))
    assert failures == [], failures[:10]
    assert (core.PROJECTS / slugs[slugs.index(good.slug)] / "project.json").exists()
    assert not (core.DATA / "project.json").exists()                 # nothing was written outside a project


def test_an_unexpected_error_is_logged_and_answered_without_internals(api, monkeypatch, capsys):
    from app import server
    monkeypatch.setattr(server, "_inbox_videos", lambda: 1 / 0)
    r = api.get("/api/state")
    assert r.status_code == 500 and r.headers["content-type"].startswith("application/json")
    assert "ZeroDivisionError" in r.json()["detail"] and "Traceback" not in r.text and "/app/" not in r.text
    assert api.get("/api/ping").status_code == 200                   # the server is still up


def test_caption_has_a_size_limit_and_settings_answer_hides_keys(api, workspace):
    p = Project.create(core.INBOX / "a.mp4")
    assert api.post(f"/api/projects/{p.slug}/caption", json={"text": "x" * 50_001}).status_code == 400
    assert api.post(f"/api/projects/{p.slug}/caption", json={"text": "x" * 50_000}).status_code == 200
    r = api.post("/api/settings", json={"keys": {"pexels": "secret-key-123"}})
    assert r.status_code == 200 and "secret-key-123" not in r.text


# ------------------------------------------------------------------ R2: a damaged project.json

DAMAGED = ["{ not json", "", "[1, 2]", "null", '"text"', "5", '{"slug": "x",,}', "\x00\x00"]


@pytest.mark.parametrize("text", DAMAGED)
def test_a_damaged_project_file_is_never_overwritten(workspace, text):            # R2
    p = Project.create(core.INBOX / "a.mp4")
    p.state_path.write_text(text)
    for change in (lambda: p.update(status="rejected"), lambda: p.step_update("cut", status="done")):
        with pytest.raises(core.StateError) as e:
            change()
        assert p.slug in str(e.value) and "project.json" in str(e.value)
    assert p.state_path.read_text() == text
    shown = p.state                                                  # what the GUI lists
    assert shown["slug"] == p.slug and shown["status"] == "error" and shown["damaged"] is True


@pytest.mark.parametrize("text", DAMAGED + [json.dumps({"slug": 5, "steps": "x", "status": None, "created": "soon",
                                                        "notes": "n", "children": [1]})])
def test_one_bad_project_never_hides_the_others_or_stops_the_server(workspace, no_jobs, monkeypatch, text):   # R2
    from fastapi.testclient import TestClient

    from app import llm, server
    monkeypatch.setattr(llm, "ensure_server", lambda *a, **k: None)
    good = Project.create(core.INBOX / "good.mp4")
    good.update(status="running", steps={"cut": {"status": "running", "started": 1}})
    bad = Project.create(core.INBOX / "bad.mp4")
    bad.state_path.write_text(text)
    with TestClient(server.app, base_url=ME) as c:                   # start-up must survive it
        projects = {p["slug"]: p for p in c.get("/api/state").json()["projects"]}
        assert set(projects) == {good.slug, bad.slug}
        assert projects[good.slug]["status"] == "error"              # the interrupted run was still tidied up
        assert isinstance(projects[bad.slug]["steps"], dict) and isinstance(projects[bad.slug]["status"], str)
        assert c.get(f"/api/projects/{bad.slug}").status_code == 200
        r = c.post(f"/api/projects/{bad.slug}/reject", json={"note": "x"})
        assert r.status_code in (200, 409)
        if r.status_code == 409:
            assert "project.json" in r.json()["detail"]


def test_start_up_survives_a_project_it_cannot_write_to(workspace, no_jobs, monkeypatch, capsys):   # R2
    from fastapi.testclient import TestClient

    from app import llm, server
    monkeypatch.setattr(llm, "ensure_server", lambda *a, **k: None)
    locked, fine = Project.create(core.INBOX / "locked.mp4"), Project.create(core.INBOX / "fine.mp4")
    for p in (locked, fine):
        p.update(status="running")
    real = core.write_json

    def write(path, data):
        if locked.slug in str(path):
            raise PermissionError(13, "read-only", str(path))
        real(path, data)
    monkeypatch.setattr(core, "write_json", write)
    with TestClient(server.app, base_url=ME) as c:
        assert c.get("/api/ping").status_code == 200
    assert fine.state["status"] == "error" and locked.state["status"] == "running"
    assert locked.slug in capsys.readouterr().out                    # and the log says which one


def test_wrong_typed_fields_are_read_as_their_defaults_not_passed_on(workspace):
    p = Project.create(core.INBOX / "a.mp4")
    p.state_path.write_text(json.dumps({"slug": 5, "steps": "x", "status": None, "created": "soon",
                                        "notes": "n", "children": [1], "title": "kept"}))
    s = p.state
    assert s["slug"] == p.slug and s["steps"] == {} and isinstance(s["status"], str) and s["created"] == 0
    assert s["notes"] == [] and s["children"] == {} and s["title"] == "kept"
    assert [q.slug for q in Project.all()] == [p.slug]               # sorting by "created" survives it


# ------------------------------------------------------------------ R3: a failed job is never stuck "running"

def _queue(monkeypatch):
    q = pipeline.JobQueue()
    monkeypatch.setattr(pipeline, "JOBS", q)
    return q


def test_job_with_broken_settings_ends_as_error_with_the_reason(workspace, monkeypatch):   # R3
    (core.INBOX / "a.mp4").write_bytes(b"x")
    p = Project.create(core.INBOX / "a.mp4")
    core.LOCAL_CONFIG.parent.mkdir(parents=True, exist_ok=True)
    core.LOCAL_CONFIG.write_text("{ oops")
    q = _queue(monkeypatch)
    q.submit(p.slug)
    assert _wait(lambda: p.state.get("status") == "error"), p.state
    assert "settings.local.json" in p.state["note"] and not q.busy(p.slug)


def test_job_whose_step_folder_cannot_be_made_ends_as_error(workspace, monkeypatch):      # R3
    (core.INBOX / "a.mp4").write_bytes(b"x")
    p = Project.create(core.INBOX / "a.mp4")
    (p.dir / "steps").write_text("a file where a folder must be")
    q = _queue(monkeypatch)
    q.submit(p.slug)
    assert _wait(lambda: p.state.get("status") == "error"), p.state
    assert p.state["note"] and p.state["steps"]["ingest"]["status"] == "error"
    (core.INBOX / "b.mp4").write_bytes(b"junk")                      # and the queue still works
    p2 = Project.create(core.INBOX / "b.mp4")
    q.submit(p2.slug)
    assert _wait(lambda: p2.state.get("status") == "error")


def test_any_exception_inside_the_runner_marks_the_project(workspace, monkeypatch):       # R3
    p = Project.create(core.INBOX / "a.mp4")
    monkeypatch.setattr(pipeline, "run_project", lambda *a, **k: (_ for _ in ()).throw(MemoryError("out of memory")))
    q = _queue(monkeypatch)
    q.submit(p.slug)
    assert _wait(lambda: p.state.get("status") == "error")
    assert "out of memory" in p.state["note"]


# ------------------------------------------------------------------ R4: interrupted move of raw footage

def _ingest(p, monkeypatch):
    import app.steps.ingest as ingest
    monkeypatch.setattr(ingest, "video_info", lambda path: {"width": 1, "height": 1, "fps": 30, "duration": 1.0,
                                                            "rotation": 0, "has_audio": True})
    monkeypatch.setattr(ingest, "run_ffmpeg", lambda *a, **k: None)
    ingest.run(pipeline.Ctx(p, 1, "ingest"))


def test_move_interrupted_half_way_is_finished_on_the_next_run(workspace, monkeypatch):   # R4
    import shutil
    src = core.INBOX / "take.mp4"
    src.write_bytes(b"the whole video " * 1000)
    p = Project.create(src)
    real = shutil.move

    def dies(a, b):
        Path(b).write_bytes(Path(a).read_bytes()[:100])              # half a copy, then the power goes
        raise OSError("interrupted")
    monkeypatch.setattr(shutil, "move", dies)
    with pytest.raises(OSError):
        _ingest(p, monkeypatch)
    assert src.exists() and not (p.dir / "source" / "take.mp4").exists()         # nothing passes for complete
    monkeypatch.setattr(shutil, "move", real)
    _ingest(p, monkeypatch)
    kept = p.dir / "source" / "take.mp4"
    assert kept.read_bytes() == b"the whole video " * 1000 and not src.exists()
    assert list((p.dir / "source").glob("*.part")) == []
    _ingest(p, monkeypatch)                                          # and re-running ingest later is harmless
    assert kept.read_bytes() == b"the whole video " * 1000


def test_rerun_does_not_swallow_a_new_inbox_file_with_the_same_name(workspace, monkeypatch):
    src = core.INBOX / "take.mp4"
    src.write_bytes(b"first")
    p = Project.create(src)
    _ingest(p, monkeypatch)
    src.write_bytes(b"a different video, for another project")
    _ingest(p, monkeypatch)
    assert (p.dir / "source" / "take.mp4").read_bytes() == b"first" and src.exists()


# ------------------------------------------------------------------ R5: tool and API output is untrusted

_json = st.recursive(st.none() | st.booleans() | st.integers(-5, 5000) | st.floats(allow_nan=True) | st.text(max_size=8)
                     | st.sampled_from(["video", "audio", "N/A", "0/0", "30/1", "30000/1001", "x/y", "90", "-90.0"]),
                     lambda c: st.lists(c, max_size=3) | st.dictionaries(st.sampled_from(
                         ["streams", "format", "codec_type", "width", "height", "avg_frame_rate", "duration",
                          "tags", "rotate", "side_data_list", "rotation", "codec_name"]), c, max_size=6), max_leaves=25)


@given(_json)
@settings(max_examples=400, deadline=None)
def test_video_info_gives_a_result_or_a_clear_error_for_any_ffprobe_output(data):         # R5
    real = media.ffprobe
    media.ffprobe = lambda path: data
    try:
        info = media.video_info(Path("clip.mp4"))
    except RuntimeError as e:
        assert "clip.mp4" in str(e)
        return
    finally:
        media.ffprobe = real
    assert info["width"] > 0 and info["height"] > 0 and info["fps"] > 0 and info["duration"] >= 0
    assert isinstance(info["has_audio"], bool) and info["aspect"] > 0


def test_video_info_reads_real_world_oddities(monkeypatch):
    v = {"codec_type": "video", "width": 1080, "height": 1920, "codec_name": "h264"}
    cases = [({**v, "avg_frame_rate": "0/0"}, {"duration": "N/A"}, 30.0, 0.0),
             ({**v, "avg_frame_rate": "N/A", "duration": "12.5"}, {}, 30.0, 12.5),
             ({**v, "avg_frame_rate": "30000/1001"}, {"duration": "3.0"}, 29.97, 3.0),
             ({**v, "avg_frame_rate": "1/100000", "r_frame_rate": "25/1"}, {"duration": "-4"}, 25.0, 0.0),
             ({**v, "avg_frame_rate": "-30/1"}, {}, 30.0, 0.0),
             ({**v, "avg_frame_rate": "1000000/1"}, {}, 30.0, 0.0)]
    for stream, fmt, fps, dur in cases:
        monkeypatch.setattr(media, "ffprobe", lambda p, s=stream, f=fmt: {"streams": [{"codec_type": "audio"}, s], "format": f})
        info = media.video_info(Path("a.mp4"))
        assert (info["fps"], info["duration"], info["has_audio"]) == (fps, dur, True)
    cover = {"codec_type": "video", "width": 0, "height": 0}
    monkeypatch.setattr(media, "ffprobe", lambda p: {"streams": [cover, {**v, "tags": {"rotate": "90"}}], "format": {}})
    info = media.video_info(Path("a.mp4"))
    assert (info["width"], info["height"], info["rotation"]) == (1920, 1080, 90)            # skips the unusable stream


class _Answer:
    def __init__(self, data, headers=None, body=b""):
        self._data, self.status_code, self.headers, self._body = data, 200, headers or {}, body

    def json(self):
        return self._data

    def raise_for_status(self):
        pass

    def iter_content(self, n):
        for i in range(0, len(self._body), n):
            yield self._body[i:i + n]

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


SHAPES = [[], None, "x", 5, {}, {"results": None}, {"results": [{}]}, {"results": ["x", None, 5]},
          {"results": [{"url": None}]}, {"query": []}, {"query": {"pages": []}}, {"query": {"pages": {"1": None}}},
          {"query": {"pages": {"1": {"imageinfo": "x"}}}}, {"query": {"pages": {"1": {"imageinfo": [{"extmetadata": {"Artist": "x"}}]}}}},
          {"photos": None}, {"photos": [{}]}, {"photos": [{"src": None}]}, {"photos": [{"src": {}}]},
          {"photos": [{"src": {"large2x": 5}}]}]


@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: json.dumps(s)[:40])
def test_image_apis_answering_nonsense_give_no_images_not_a_crash(monkeypatch, shape):    # R5
    monkeypatch.setattr(sources.requests, "get", lambda *a, **k: _Answer(shape))
    for search in (sources.openverse, sources.wikimedia, lambda q: sources.pexels(q, "key")):
        found = search("a cat")
        assert isinstance(found, list) and all(isinstance(f["url"], str) and f["url"] for f in found)


def test_one_good_result_among_bad_ones_is_kept(monkeypatch):
    monkeypatch.setattr(sources.requests, "get", lambda *a, **k: _Answer(
        {"results": [None, {"url": 5}, {"url": "https://x.example/cat.jpg", "license": "by"}],
         "photos": [{}, {"src": {"large2x": "https://p.example/cat.jpg"}}]}))
    assert [f["url"] for f in sources.openverse("cat")] == ["https://x.example/cat.jpg"]
    assert [f["url"] for f in sources.pexels("cat", "key")] == ["https://p.example/cat.jpg"]


def _png() -> bytes:
    import io

    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", (640, 480), "red").save(buf, "PNG")
    return buf.getvalue()


def test_download_refuses_other_schemes_and_oversized_bodies(monkeypatch):               # R5
    asked = []

    def get(url, **k):
        asked.append(url)
        return _Answer(None, body=_png() + b"\0" * sources.MAX_BYTES)   # a real image, then padding
    monkeypatch.setattr(sources.requests, "get", get)
    for url in ("file:///etc/passwd", "ftp://x/y.jpg", "javascript:alert(1)", "", None, 5, "//no-scheme/x.jpg"):
        assert sources.download(url) is None
    assert asked == []                                               # never even requested
    assert sources.download("https://x.example/huge.jpg") is None     # stopped at the limit
    monkeypatch.setattr(sources.requests, "get", lambda url, **k: _Answer(
        None, headers={"Content-Length": str(10 ** 12)}, body=b""))
    assert sources.download("https://x.example/claims-huge.jpg") is None


def test_download_still_returns_a_normal_image(monkeypatch):
    monkeypatch.setattr(sources.requests, "get", lambda url, **k: _Answer(None, body=_png()))
    img = sources.download("https://x.example/ok.png")
    assert img is not None and img.size == (640, 480) and img.mode == "RGB"


# ------------------------------------------------------------------ R6: clips

def _source_project(n_clips=2):
    p = Project.create(core.INBOX / "long.mp4")
    p.update(kind="source", status="split")
    for i, name in ((1, "ingest"), (2, "transcribe"), (3, "split")):
        p.step_dir(i, name)
    core.write_json(p.dir / "steps" / "02_transcribe" / "transcript.json",
                    {"duration": 100.0, "segments": [{"id": i, "start": i * 10.0, "end": i * 10.0 + 9, "text": "t"} for i in range(10)]})
    core.write_json(p.dir / "steps" / "03_split" / "split.json",
                    {"duration": 100.0, "auto": [], "clips": [{"index": i, "title": f"Topic {i}", "ids": [i], "pieces": [[i * 10.0, i * 10.0 + 9]],
                                                              "score": 5, "raw": 9, "reason": "r"} for i in range(n_clips)]})
    return p


def test_the_same_clip_requested_twice_at_once_is_made_once(api, workspace, monkeypatch):   # R6
    from app import clips
    p = _source_project()
    release, calls = threading.Event(), []

    def slow_ffmpeg(args, **k):
        calls.append(args[-1])
        release.wait(5)
        Path(args[-1]).write_bytes(b"clip")
    monkeypatch.setattr(clips, "run_ffmpeg", slow_ffmpeg)
    a = api.post(f"/api/projects/{p.slug}/clips", json={"indices": [0]}).json()
    b = api.post(f"/api/projects/{p.slug}/clips", json={"indices": [0, 0]}).json()
    release.set()
    assert a == {"queued": [0]} and b == {"queued": []}
    assert _wait(lambda: p.state.get("children", {}).get("0"))
    time.sleep(0.2)
    assert len(calls) == 1
    assert len([d for d in core.PROJECTS.iterdir() if "clip01" in d.name]) == 1


def test_a_clip_that_fails_leaves_no_half_made_project(api, workspace, monkeypatch):       # R6
    from app import clips
    p = _source_project()
    monkeypatch.setattr(clips, "run_ffmpeg", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("ffmpeg failed")))
    assert api.post(f"/api/projects/{p.slug}/clips", json={"indices": [0]}).json() == {"queued": [0]}
    time.sleep(0.5)
    assert [d.name for d in core.PROJECTS.iterdir()] == [p.slug]      # no orphan folder
    monkeypatch.setattr(clips, "run_ffmpeg", lambda args, **k: Path(args[-1]).write_bytes(b"clip"))
    assert api.post(f"/api/projects/{p.slug}/clips", json={"indices": [0]}).json() == {"queued": [0]}   # can be retried
    assert _wait(lambda: p.state.get("children", {}).get("0"))


@pytest.mark.parametrize("split", ["{ nope", "[]", '{"clips": "x"}', '{"clips": [null, 5]}',
                                   '{"clips": [{"pieces": "x", "ids": 5}]}', '{"clips": [{"pieces": [[1]], "ids": []}]}'])
def test_a_hand_edited_split_file_that_is_wrong_is_refused_politely(api, workspace, split):
    p = _source_project()
    (p.dir / "steps" / "03_split" / "split.json").write_text(split)
    r = api.post(f"/api/projects/{p.slug}/clips", json={"indices": [0]})
    assert r.status_code in (200, 409)
    time.sleep(0.3)
    assert [d.name for d in core.PROJECTS.iterdir()] == [p.slug]


def test_clips_before_find_clips_has_run_says_so(api, workspace):
    p = Project.create(core.INBOX / "long.mp4")
    p.update(kind="source")
    r = api.post(f"/api/projects/{p.slug}/clips", json={"indices": [0]})
    assert r.status_code == 409 and "Find Clips" in r.json()["detail"]
