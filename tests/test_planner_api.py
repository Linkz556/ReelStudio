"""The planner routes on a throwaway Projects/ + Finished/: approve -> on the calendar -> move,
then the same over HTTP when things are wrong (server.py P1-P3):

    P1  a schedule file that is not valid is never rewritten and nothing is posted from it
    P2  an edit made while an upload runs is kept, and so is the upload's result
    P3  unusable settings, project fields and request bodies never give a 5xx"""
import json
import shutil
import subprocess
from datetime import date, timedelta

import pytest
from fastapi import HTTPException

import app.core as core
import app.server as server


@pytest.fixture
def client(tmp_path, monkeypatch):
    projects, finished = tmp_path / "Projects", tmp_path / "Finished"
    projects.mkdir(); finished.mkdir()
    monkeypatch.setattr(core, "PROJECTS", projects)
    monkeypatch.setattr(server, "FINISHED", finished)
    monkeypatch.setattr(server, "SCHEDULE", finished / "schedule.json")
    for i, slug in enumerate(["reel-a", "reel-b"]):
        d = projects / slug
        (d / "render").mkdir(parents=True)
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=red:s=108x192:d=2",
                        str(d / "render" / f"{slug}.mp4")], check=True)
        (d / "project.json").write_text(json.dumps({"slug": slug, "title": slug.upper(), "created": i,
                                                    "status": "awaiting_review"}))
    return server


def test_approve_schedule_move(client):
    assert client.planner()["entries"] == []
    for slug in ("reel-a", "reel-b"):
        client.approve(slug)
    cal = client.planner()
    days = [e["day"] for e in cal["entries"]]
    assert [e["slug"] for e in cal["entries"]] == ["reel-a", "reel-b"]
    assert days[0] >= date.today().isoformat() and days[1] > days[0]          # one a day, in order
    assert cal["entries"][0]["title"] == "REEL-A"
    target = (date.today() + timedelta(days=30)).isoformat()
    moved = client.planner_move(slug="reel-a", day=target)
    assert {e["slug"]: e["day"] for e in moved["entries"]}["reel-a"] == target
    past = (date.today() - timedelta(days=1)).isoformat()
    with pytest.raises(HTTPException) as e:
        client.planner_move(slug="reel-b", day=past)
    assert e.value.status_code == 400
    assert str(client.finished_file("reel-a", "thumb").path).endswith("thumb.jpg")
    assert str(client.finished_file("reel-a", "video").path).endswith("reel-a.mp4")
    for bad in (("../x", "video"), ("reel-a", "caption")):
        with pytest.raises(HTTPException):
            client.finished_file(*bad)
    client.reject("reel-b", note="")
    assert [e["slug"] for e in client.planner()["entries"]] == ["reel-a"]     # SY2


def test_platforms_and_posting_when_due(client, monkeypatch):
    from app import publish
    client.approve("reel-a")
    cal = client.planner_entry(slug="reel-a", platforms=["x", "instagram"], time="9:05")
    e = cal["entries"][0]
    assert e["platforms"] == ["instagram", "x"] and e["time"] == "09:05"
    with pytest.raises(HTTPException):
        client.planner_entry(slug="reel-a", platforms=["myspace"], time=None)
    assert cal["first"] == "2026-12-01"
    assert cal["last"] == (date.today() + timedelta(days=90)).isoformat()
    too_far = (date.today() + timedelta(days=91)).isoformat()
    with pytest.raises(HTTPException):
        client.planner_move(slug="reel-a", day=too_far)

    # its moment has come: put it in the past directly in the schedule file
    data = json.loads(client.SCHEDULE.read_text())
    data["entries"][0]["day"] = (date.today() - timedelta(days=1)).isoformat()
    client.SCHEDULE.write_text(json.dumps(data))
    assert client._dispatch() is True                       # nothing connected: waits, sends nothing
    e = json.loads(client.SCHEDULE.read_text())["entries"][0]
    assert e["status"] == "due" and {r["status"] for r in e["results"].values()} == {"waiting"}
    assert client._dispatch() is False                      # no churn while waiting

    sent = []
    monkeypatch.setattr(publish, "post", lambda p, v, c: sent.append(p) or {"id": p + "-1"})
    assert client._dispatch() is True
    e = json.loads(client.SCHEDULE.read_text())["entries"][0]
    assert e["status"] == "posted" and sorted(sent) == ["instagram", "x"]
    client._dispatch()
    assert sorted(sent) == ["instagram", "x"]               # posted once, never again


def test_unapprove_takes_it_off_the_calendar(client):
    client.approve("reel-a"); client.approve("reel-b")
    assert len(client.planner()["entries"]) == 2
    client.unapprove("reel-a")
    assert [e["slug"] for e in client.planner()["entries"]] == ["reel-b"]
    assert not (client.FINISHED / "reel-a").exists()
    assert (core.PROJECTS / "reel-a" / "render" / "reel-a.mp4").exists()     # the edit itself is kept
    assert core.Project("reel-a").state["status"] == "awaiting_review"
    with pytest.raises(HTTPException):
        client.unapprove("reel-a")                                            # not approved any more
    client.approve("reel-a")                                                  # and can be approved again
    assert {e["slug"] for e in client.planner()["entries"]} == {"reel-a", "reel-b"}
    data = json.loads(client.SCHEDULE.read_text())
    for e in data["entries"]:
        if e["slug"] == "reel-b":
            e["results"] = {"x": {"status": "posted"}}
    client.SCHEDULE.write_text(json.dumps(data))
    with pytest.raises(HTTPException) as e:
        client.unapprove("reel-b")                                            # already out there
    assert e.value.status_code == 409


def test_a_scheduled_reel_made_again_keeps_its_day_and_the_new_version_takes_it(client):
    from app import pipeline, plots
    client.approve("reel-a"); client.approve("reel-b")
    day = (date.today() + timedelta(days=9)).isoformat()
    client.planner_move(slug="reel-a", day=day)
    before = client.planner()["entries"]
    clip = core.Project("reel-a")
    clip.update(kind="reel")
    seen = lambda: client.planner()["entries"]                                # every look at the calendar syncs it
    for status in ("queued", "running", "error", "stopped"):
        clip.update(status=status)
        assert seen() == before, status
    pipeline.upgrade_legacy(clip)                                             # planned again: now a clip
    clip.update(status="plotted")
    assert seen() == before
    new = [plots.make_reel(clip, {"id": n, "title": f"Plot {n + 1}"}) for n in (0, 1)]
    for slug in new:
        (core.PROJECTS / slug / "render").mkdir()
        shutil.copy2(clip.dir / "render" / "reel-a.mp4", core.PROJECTS / slug / "render" / f"{slug}.mp4")
        core.Project(slug).update(status="awaiting_review")
    assert seen() == before                                                   # nothing changes before you approve
    client.approve(new[1])
    days = {e["slug"]: e["day"] for e in seen()}
    assert days == {new[1]: day, "reel-b": before[1]["day"]}                  # HO1: same day, new video
    assert (client.FINISHED / "reel-a" / "reel-a.mp4").exists()               # the old video is not deleted
    assert client.finished_file(new[1], "video").path
    for undo in (client.unapprove, lambda s: client.reject(s, note="")):      # changed your mind: the old video is back
        undo(new[1])
        assert seen() == before
        client.approve(new[1])
        assert {e["slug"]: e["day"] for e in seen()} == days
    client.unapprove(new[1])
    client.approve(new[0])                                                    # and the other plot can take the slot
    assert {e["slug"]: e["day"] for e in seen()} == {new[0]: day, "reel-b": before[1]["day"]}


# ------------------------------------------------------------------ over HTTP, on the real app

ME = "http://127.0.0.1:8765"


@pytest.fixture
def http(workspace, no_jobs, monkeypatch):
    from fastapi.testclient import TestClient

    from app import llm
    from tests.conftest import make_video
    monkeypatch.setattr(llm, "ensure_server", lambda *a, **k: None)
    for i, slug in enumerate(["reel-a", "reel-b"]):
        d = workspace.projects / slug
        (d / "render").mkdir(parents=True)
        make_video(d / "render" / f"{slug}.mp4", seconds=1, size="108x192", audio=False)   # shorter than 1.5 s
        (d / "caption.md").write_text("caption é", encoding="utf-8")
        (d / "project.json").write_text(json.dumps({"slug": slug, "title": slug.upper(), "created": i,
                                                    "status": "awaiting_review"}))
    with TestClient(server.app, base_url=ME, raise_server_exceptions=False) as c:
        c.ws = workspace
        yield c


def _posts(monkeypatch) -> list:
    from app import publish
    sent = []
    monkeypatch.setattr(publish, "post", lambda p, v, c: sent.append(p) or {"id": p})
    return sent


def test_the_calendar_over_http(http):
    assert http.post("/api/projects/reel-a/approve").status_code == 200
    cal = http.get("/api/planner").json()
    assert [e["slug"] for e in cal["entries"]] == ["reel-a"] and cal["entries"][0]["caption"] == "caption é"
    assert cal["accounts"] == {"instagram": False, "youtube": False, "x": False}
    thumb = http.get("/api/finished/reel-a/thumb")                  # a 1 s reel still gets a thumbnail
    assert thumb.status_code == 200 and thumb.headers["content-type"] == "image/jpeg" and thumb.content[:2] == b"\xff\xd8"
    assert http.get("/api/finished/reel-a/video").status_code == 200
    day = (date.today() + timedelta(days=5)).isoformat()
    moved = http.post("/api/planner/move", json={"slug": "reel-a", "day": day})
    assert moved.status_code == 200 and moved.json()["entries"][0]["day"] == day
    assert http.post("/api/projects/reel-a/unapprove").status_code == 200
    assert http.get("/api/planner").json()["entries"] == []
    assert http.get("/api/finished/reel-a/video").status_code == 404
    assert "no-cache" in http.get("/").headers["cache-control"]      # the page is never served stale
    assert "no-cache" in http.get("/planner.js").headers["cache-control"]


@pytest.mark.parametrize("path, body, status", [
    ("move", {"slug": "reel-a", "day": "soon"}, 400),
    ("move", {"slug": "reel-a", "day": "2026-13-45"}, 400),
    ("move", {"slug": "reel-a", "day": (date.today() - timedelta(days=1)).isoformat()}, 400),
    ("move", {"slug": "reel-a", "day": (date.today() + timedelta(days=91)).isoformat()}, 400),
    ("move", {"slug": "ghost", "day": date.today().isoformat()}, 404),
    ("move", {"slug": "../reel-a", "day": date.today().isoformat()}, 404),
    ("move", {"slug": 5, "day": None}, 422),
    ("move", {"slug": "reel-a"}, 422),
    ("move", [], 422),
    ("entry", {"slug": "reel-a", "platforms": ["myspace"]}, 400),
    ("entry", {"slug": "reel-a", "platforms": "all"}, 422),
    ("entry", {"slug": "reel-a", "time": "25:00"}, 400),
    ("entry", {"slug": "reel-a", "time": "x" * 100_000}, 400),
    ("entry", {"slug": "reel-a", "time": "1:2:3"}, 400),
    ("entry", {"slug": "ghost", "time": "9:00"}, 404),
    ("entry", {}, 422),
])
def test_a_bad_request_is_refused_with_the_reason_and_changes_nothing(http, path, body, status):   # P3
    http.post("/api/projects/reel-a/approve")
    before = server.SCHEDULE.read_bytes()
    r = http.post(f"/api/planner/{path}", json=body)
    assert r.status_code == status, r.text
    assert len(r.text) < 2000 and r.json()["detail"]                 # says why, without echoing a huge value back
    assert server.SCHEDULE.read_bytes() == before


@pytest.mark.parametrize("slug", ["..", "%2e%2e", ".hidden", "ghost", "a" * 5000, "reel-a%00", "schedule.json"])
def test_finished_files_are_only_ever_a_reels_video_or_thumbnail(http, slug):
    http.post("/api/projects/reel-a/approve")
    for what in ("video", "thumb", "caption.md"):
        assert http.get(f"/api/finished/{slug}/{what}").status_code in (400, 404)
    assert http.get("/api/finished/reel-a/caption.md").status_code == 404


def test_no_ffmpeg_means_no_thumbnail_not_an_error(http, monkeypatch):
    http.post("/api/projects/reel-a/approve")

    def gone(*a, **k):
        raise FileNotFoundError("ffmpeg")
    monkeypatch.setattr(server.subprocess, "run", gone)
    assert http.get("/api/finished/reel-a/thumb").status_code == 404
    assert http.get("/api/planner").status_code == 200


DAMAGED = ["{ not json", "", "[1, 2]", "null", '{"entries": "x"}', '{"entries": [5]}',
           '{"entries": [{"slug": "../x", "day": "2026-12-24", "time": "18:00"}]}',
           '{"entries": [{"slug": "reel-a", "day": "soon", "time": "18:00"}]}',
           '{"entries": [{"slug": "reel-a", "day": "2026-12-01", "time": "18:00", "results": {"x": "posted"}}]}']


@pytest.mark.parametrize("text", DAMAGED)
def test_a_damaged_schedule_is_never_overwritten_and_nothing_is_posted(http, monkeypatch, text):   # P1
    http.post("/api/projects/reel-a/approve")
    sent = _posts(monkeypatch)
    server.SCHEDULE.write_text(text)
    for r in (http.get("/api/planner"),
              http.post("/api/planner/move", json={"slug": "reel-a", "day": date.today().isoformat()}),
              http.post("/api/planner/entry", json={"slug": "reel-a", "time": "9:00"}),
              http.post("/api/projects/reel-a/unapprove")):
        assert r.status_code == 409 and r.json()["kind"] == "schedule" and "schedule.json" in r.json()["detail"]
    assert http.post("/api/projects/reel-b/approve").status_code == 200       # approving still works
    assert core.Project("reel-a").state["status"] == "approved"              # and the refused unapprove undid nothing
    assert (server.FINISHED / "reel-a" / "reel-a.mp4").exists()
    with pytest.raises(server.ScheduleError):
        server._dispatch()
    assert sent == [] and server.SCHEDULE.read_text() == text
    server.SCHEDULE.unlink()                                                  # the fix the message offers
    assert {e["slug"] for e in http.get("/api/planner").json()["entries"]} == {"reel-a", "reel-b"}


def test_unusable_settings_and_project_fields_still_give_a_calendar(http):                        # P3
    http.ws.local.write_text(json.dumps({"planner": {"per_day": "many", "post_time": "teatime", "platforms": "all"}}))
    for slug in ("reel-a", "reel-b"):
        http.post(f"/api/projects/{slug}/approve")
    st = json.loads((http.ws.projects / "reel-a" / "project.json").read_text())
    st.update(title=["not", "text"], approved_at="yesterday", duration="long", updated=None)
    (http.ws.projects / "reel-a" / "project.json").write_text(json.dumps(st))
    (server.FINISHED / "reel-b" / "caption.md").write_bytes(b"\xff\xfe not utf-8")
    r = http.get("/api/planner")
    assert r.status_code == 200, r.text
    cal = r.json()
    assert cal["settings"] == {"per_day": 1, "post_time": "18:00", "platforms": ["instagram", "youtube", "x"]}
    assert {e["slug"]: e["title"] for e in cal["entries"]} == {"reel-a": "reel-a", "reel-b": "REEL-B"}
    assert all(isinstance(e["caption"], str) and e["duration"] is None for e in cal["entries"])


def test_an_edit_made_during_an_upload_is_kept_with_the_uploads_result(http, monkeypatch):        # P2
    from app import publish
    http.post("/api/projects/reel-a/approve")
    data = json.loads(server.SCHEDULE.read_text())
    data["entries"][0]["day"] = (date.today() - timedelta(days=1)).isoformat()
    server.SCHEDULE.write_text(json.dumps(data))
    later, sent = (date.today() + timedelta(days=9)).isoformat(), []

    def slow_post(platform, video, caption):
        if not sent:                                    # the user moves the reel while the first upload runs
            assert http.post("/api/planner/move", json={"slug": "reel-a", "day": later}).status_code == 200
        sent.append(platform)
        return {"id": platform}
    monkeypatch.setattr(publish, "post", slow_post)
    assert server._dispatch() is True
    e = json.loads(server.SCHEDULE.read_text())["entries"][0]
    assert e["day"] == later and e["auto"] is False                             # the edit survived
    assert sorted(sent) == ["instagram", "x", "youtube"]
    assert {k: r["status"] for k, r in e["results"].items()} == dict.fromkeys(sent, "posted") and e["status"] == "posted"
    server._dispatch()
    assert len(sent) == 3                                                       # and nothing goes out twice


def test_a_failed_upload_is_recorded_and_not_retried_at_once(http, monkeypatch):
    from app import publish
    http.post("/api/projects/reel-a/approve")
    data = json.loads(server.SCHEDULE.read_text())
    data["entries"][0].update(day=(date.today() - timedelta(days=1)).isoformat(), platforms=["x"])
    server.SCHEDULE.write_text(json.dumps(data))
    tries = []

    def broken(platform, video, caption):
        tries.append(platform)
        raise RuntimeError("upload refused " + "x" * 1000)
    monkeypatch.setattr(publish, "post", broken)
    assert server._dispatch() is True
    e = json.loads(server.SCHEDULE.read_text())["entries"][0]
    assert e["status"] == "due" and e["results"]["x"]["status"] == "error" and len(e["results"]["x"]["detail"]) <= 300
    server._dispatch()
    assert tries == ["x"]                                                       # waits 10 minutes before the next try
    assert http.get("/api/planner").status_code == 200
