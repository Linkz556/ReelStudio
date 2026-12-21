"""Videos in from another device, reels out to it.

First the name rules of app/transfer.py against random text (U1-U3, D1), then the routes on
the real server (server.py T1-T4): a video reaches Inbox/ only when it is complete, never
replaces a file, is never held in memory, and nothing a client sends gives a 5xx or a file
outside Inbox/."""
from __future__ import annotations

import json

import pytest
from hypothesis import given, strategies as st

from app import core, server, transfer
from app.transfer import MAX_NAME_BYTES, download_name, free_name, safe_name
from tests.conftest import make_video, needs_ffmpeg

ME = "http://127.0.0.1:8765"
BAD = set('<>:"|?*/\\')
names = st.one_of(
    st.text(max_size=40),
    st.builds(lambda stem, ext: stem + ext, st.text(max_size=300),
              st.sampled_from([".mp4", ".MOV", ".mkv", ".Mp4 ", ".webm", ".txt", ".mp4.exe", "", "."])),
    st.sampled_from(["../../etc/passwd.mp4", "C:\\Users\\me\\clip.MOV", ".hidden.mp4", "..mp4", "a/b/c.mkv", "x\x00y.mp4",
                     "con.mp4", " spaced  out .mp4", "ünï côdé 🎬.mov", "a" * 400 + ".mp4", "🎬" * 200 + ".mp4"]))


def plain(name: str) -> bool:
    return (bool(name) and not set(name) & BAD and name.isprintable() and name[0] not in ". "
            and len(name.encode()) <= MAX_NAME_BYTES)


# ------------------------------------------------------------------ the name rules

def test_the_video_extensions_are_the_ones_the_inbox_lists():
    assert set(transfer.VIDEO_EXT) == set(core.VIDEO_EXT)


@given(names)
def test_U1_U2_any_text_becomes_a_plain_video_name_or_is_refused(name):
    try:
        out = safe_name(name)
    except ValueError:
        return
    assert plain(out)                                                              # U1
    assert any(out.endswith(e) for e in transfer.VIDEO_EXT) and out.rpartition(".")[0]
    assert safe_name(out) == out                                                   # U2


@pytest.mark.parametrize("given_name, stored", [
    ("clip.mp4", "clip.mp4"), ("IMG_1234.MOV", "IMG_1234.mov"), ("../../etc/passwd.mp4", "passwd.mp4"),
    ("C:\\Users\\me\\My Clip.MOV", "My Clip.mov"), (".hidden.mp4", "hidden.mp4"), ("..mp4", "video.mp4"), (".mp4", "video.mp4"),
    ("a<b>:c.mkv", "a b c.mkv"), ("  two   spaces .webm", "two spaces.webm"), ("x\x00y.mp4", "x y.mp4")])
def test_U1_examples(given_name, stored):
    assert safe_name(given_name) == stored


@pytest.mark.parametrize("bad", ["", "notes.txt", "clip", "clip.mp4.exe", "mp4", None, 5, ["a.mp4"], "a.m p4"])
def test_U1_what_is_not_a_video_name_is_refused(bad):
    with pytest.raises(ValueError):
        safe_name(bad)


@given(names, st.lists(names, max_size=6), st.integers(0, 4))
def test_U3_a_free_name_is_free_and_keeps_the_extension(name, others, copies):
    try:
        name = safe_name(name)
    except ValueError:
        return
    taken = set(others)
    assert free_name(name, taken - {name}) == name or name.lower() in {t.lower() for t in taken - {name}}
    for _ in range(copies):                                # the same name again and again
        new = free_name(name, taken)
        assert new.lower() not in {t.lower() for t in taken}                       # U3
        assert new.rpartition(".")[2] == name.rpartition(".")[2] and plain(new)
        taken.add(new)


def test_U3_examples():
    assert free_name("a.mp4", []) == "a.mp4"
    assert free_name("a.mp4", ["A.MP4"]) == "a (2).mp4"                           # disks that ignore case
    assert free_name("a.mp4", ["a.mp4", "a (2).mp4"]) == "a (3).mp4"


@given(st.one_of(st.none(), st.integers(), st.text(max_size=400), st.lists(st.text())), st.text(max_size=60))
def test_D1_a_download_always_has_a_plain_mp4_name(title, slug):
    out = download_name(title, slug)
    assert plain(out) and out.endswith(".mp4") and len(out) > 4                    # D1


def test_D1_examples():
    assert download_name("AI as a utility", "2026-12-15_ai") == "AI as a utility.mp4"
    assert download_name('What is "AI"? <b>/etc', "s") == "What is AI b etc.mp4"
    assert download_name(None, "2026-12-15_ai") == "2026-12-15_ai.mp4"
    assert download_name("  ", "...") == "reel.mp4"


# ------------------------------------------------------------------ the routes

@pytest.fixture
def http(workspace, no_jobs, monkeypatch):
    from fastapi.testclient import TestClient

    from app import llm
    monkeypatch.setattr(llm, "ensure_server", lambda *a, **k: None)
    with TestClient(server.app, base_url=ME, raise_server_exceptions=False) as c:
        c.ws = workspace
        yield c


def inbox(ws) -> list[str]:
    return sorted(p.name for p in ws.inbox.iterdir())


def send(http, name, body=b"video bytes", **kw):
    return http.post("/api/inbox/upload", params={"name": name}, content=body, **kw)


def test_an_uploaded_video_lands_in_the_inbox_and_is_offered_to_run(http):
    body = bytes(range(256)) * 4096                                             # 1 MB, every byte value
    r = send(http, "IMG_0001.MOV", body)
    assert r.status_code == 200 and r.json() == {"ok": True, "name": "IMG_0001.mov", "size": len(body)}
    assert (http.ws.inbox / "IMG_0001.mov").read_bytes() == body                # byte for byte
    state = http.get("/api/state").json()
    assert state["inbox"] == ["IMG_0001.mov"]
    assert state["upload"]["max_bytes"] == 20 * 1024 ** 3 and ".mov" in state["upload"]["ext"]
    assert http.post("/api/run", json={}).json()["started"]                     # and it can be run like any other


def test_T2_an_upload_never_replaces_a_file(http):
    (http.ws.inbox / "clip.mp4").write_bytes(b"the one already there")
    assert send(http, "clip.mp4", b"second").json()["name"] == "clip (2).mp4"
    assert send(http, "CLIP.MP4", b"third").json()["name"] == "CLIP (3).mp4"
    assert (http.ws.inbox / "clip.mp4").read_bytes() == b"the one already there"
    assert inbox(http.ws) == ["CLIP (3).mp4", "clip (2).mp4", "clip.mp4"]


@pytest.mark.parametrize("name, stored", [("../../outside.mp4", "outside.mp4"), ("/etc/cron.d/x.mp4", "x.mp4"),
                                          ("..\\..\\win.mov", "win.mov"), (".upload-abc.part.mp4", "upload-abc.part.mp4")])
def test_T4_a_name_with_a_path_is_stored_as_a_plain_file_in_the_inbox(http, name, stored):
    assert send(http, name).json()["name"] == stored
    assert inbox(http.ws) == [stored]
    assert not (http.ws.root / "outside.mp4").exists() and sorted(p.name for p in http.ws.root.iterdir() if p.is_file()) == []


@pytest.mark.parametrize("name", ["", "notes.txt", "clip", "run.sh", "clip.mp4.exe", "mp4", "a\x00.txt", "x" * 5000])
def test_T4_what_is_not_a_video_is_refused_and_nothing_is_written(http, name):
    r = send(http, name)
    assert r.status_code == 400 and "video" in r.json()["detail"]
    assert inbox(http.ws) == []


def test_T4_no_name_an_empty_body_and_json_are_refused_politely(http):
    assert http.post("/api/inbox/upload", content=b"x").status_code == 400      # no name
    r = send(http, "clip.mp4", b"")
    assert r.status_code == 400 and "empty" in r.json()["detail"]
    assert http.post("/api/inbox/upload", json={"name": "clip.mp4"}).status_code == 400
    assert inbox(http.ws) == []


def test_T1_a_video_over_the_limit_is_refused_and_leaves_nothing(http):
    http.ws.local.write_text(json.dumps({"transfer": {"max_upload_gb": 1000 / 1024 ** 3}}))    # 1000 bytes
    r = send(http, "big.mp4", b"x" * 1001)
    assert r.status_code == 413 and "too big" in r.json()["detail"]

    def trickle():                                         # no Content-Length: the size is only known as it arrives
        for _ in range(30):
            yield b"x" * 100
    r = http.post("/api/inbox/upload", params={"name": "stream.mp4"}, content=trickle())
    assert r.status_code == 413
    assert send(http, "fits.mp4", b"x" * 1000).status_code == 200
    assert inbox(http.ws) == ["fits.mp4"]                                       # no .part left behind


@pytest.mark.parametrize("setting", ["lots", -1, 0, True, None, 10 ** 9, [20]])
def test_an_unusable_limit_in_the_settings_means_the_default(http, setting):
    http.ws.local.write_text(json.dumps({"transfer": {"max_upload_gb": setting}}))
    assert http.get("/api/state").json()["upload"]["max_bytes"] == 20 * 1024 ** 3
    assert send(http, "clip.mp4").status_code == 200


def test_T1_a_disk_without_room_refuses_the_upload_with_the_reason(http, monkeypatch):
    from collections import namedtuple
    usage = namedtuple("usage", "total used free")
    monkeypatch.setattr(server.shutil, "disk_usage", lambda p: usage(10 ** 12, 10 ** 12, 10 ** 6))
    r = send(http, "clip.mp4")
    assert r.status_code == 413 and "disk space" in r.json()["detail"] and inbox(http.ws) == []


def test_T1_an_upload_that_is_cut_off_leaves_nothing_behind(http, monkeypatch):
    from starlette.requests import ClientDisconnect, Request

    async def cut(self):
        yield b"the first part"
        raise ClientDisconnect()
    monkeypatch.setattr(Request, "stream", cut)
    r = send(http, "clip.mp4", b"the first part and the rest")
    assert r.status_code == 400 and "cancelled" in r.json()["detail"]
    assert inbox(http.ws) == []


def test_T1_a_disk_error_while_saving_is_a_reason_not_a_crash(http, monkeypatch):
    real = open

    def full(path, mode="r", *a, **k):
        if str(path).endswith(".part"):
            raise OSError(28, "No space left on device")
        return real(path, mode, *a, **k)
    monkeypatch.setattr("builtins.open", full)
    r = send(http, "clip.mp4")
    assert r.status_code == 409 and "No space left" in r.json()["detail"] and inbox(http.ws) == []


def test_T1_a_half_arrived_video_is_never_listed_and_is_cleared_at_start(workspace, no_jobs, monkeypatch):
    from fastapi.testclient import TestClient

    from app import llm
    monkeypatch.setattr(llm, "ensure_server", lambda *a, **k: None)
    (workspace.inbox / ".upload-0123.part").write_bytes(b"half a video")        # the server stopped mid-upload
    (workspace.inbox / "whole.mp4").write_bytes(b"x")
    assert server._inbox_videos() == ["whole.mp4"]
    with TestClient(server.app, base_url=ME) as c:
        assert c.get("/api/state").json()["inbox"] == ["whole.mp4"]
    assert inbox(workspace) == ["whole.mp4"]


def test_another_site_cannot_upload(http):
    r = send(http, "clip.mp4", headers={"Origin": "https://evil.example"})
    assert r.status_code == 403 and inbox(http.ws) == []


@needs_ffmpeg
def test_a_reel_downloads_as_a_file_named_after_its_title(http):
    slug = "2026-01-02_demo"
    d = http.ws.projects / slug
    (d / "render").mkdir(parents=True)
    (d / "project.json").write_text(json.dumps({"slug": slug, "title": 'Demo: "AI" as a utility/é', "created": 1,
                                                "status": "awaiting_review"}))
    assert http.get(f"/api/projects/{slug}/download").status_code == 404        # nothing rendered yet
    make_video(d / "render" / f"{slug}.mp4", seconds=1, size="108x192", audio=False)
    r = http.get(f"/api/projects/{slug}/download")
    assert r.status_code == 200 and r.headers["content-type"] == "video/mp4"
    cd = r.headers["content-disposition"]
    assert cd.startswith("attachment") and "Demo%20AI%20as%20a%20utility%20%C3%A9.mp4" in cd
    assert r.content == (d / "render" / f"{slug}.mp4").read_bytes()
    part = http.get(f"/api/projects/{slug}/download", headers={"Range": "bytes=0-99"})     # a phone resumes downloads
    assert part.status_code == 206 and len(part.content) == 100
    assert http.post(f"/api/projects/{slug}/approve").status_code == 200
    plain_video = http.get(f"/api/finished/{slug}/video")
    assert "attachment" not in plain_video.headers.get("content-disposition", "")           # the player still plays it
    kept = http.get(f"/api/finished/{slug}/video", params={"download": "true"})
    assert kept.status_code == 200 and kept.headers["content-disposition"].startswith("attachment")
    assert "attachment" not in http.get(f"/api/finished/{slug}/thumb", params={"download": "true"}).headers.get("content-disposition", "")


@pytest.mark.parametrize("slug", ["ghost", "..", "%2e%2e", "a" * 5000, ".hidden"])
def test_a_download_of_something_that_is_not_a_reel_is_not_found(http, slug):
    assert http.get(f"/api/projects/{slug}/download").status_code == 404
    assert http.get(f"/api/finished/{slug}/video", params={"download": "true"}).status_code == 404
    assert http.get("/api/finished/x/video", params={"download": "maybe"}).status_code == 422


# ------------------------------------------------------------------ Insta360 files keep the camera's names (U4)

from hypothesis import assume

from app.insta360 import InstaName, format_name, group_files, parse_name
from app.transfer import NameTaken, upload_name

_digits = lambda n: st.text("0123456789", min_size=n, max_size=n)
insta_names = st.builds(InstaName, st.sampled_from(["VID", "LRV"]), _digits(8), _digits(6), st.integers(0, 1),
                        st.integers(0, 1), st.integers(0, 99999), st.sampled_from([".insv", ".lrv"]),
                        st.sampled_from([0, 0, 2, 17])).map(format_name)


@given(insta_names, st.lists(st.one_of(names, insta_names), max_size=5))
def test_U4_an_insta360_name_is_stored_as_it_is_or_not_at_all(name, others):
    assert safe_name(name) == name and safe_name(name.upper()).lower() == name.lower()   # the camera's name survives
    assert parse_name(safe_name(name.upper())) == parse_name(name)
    taken = set(others)
    try:
        assert upload_name(name, taken) == name and name.lower() not in {t.lower() for t in taken}
    except NameTaken as e:
        assert name.lower() in {t.lower() for t in taken} and name in str(e)


@given(names, st.lists(names, max_size=5))
def test_U3_other_videos_still_get_a_free_name(name, others):
    try:
        name = safe_name(name)
    except ValueError:
        return
    assume(not name.endswith((".insv", ".lrv")))
    assert upload_name(name, others) == free_name(name, others)


VID, LRV = "VID_20261220_143000_00_001.insv", "LRV_20261220_143000_01_001.lrv"
X3 = ["VID_20261220_150000_00_002.insv", "VID_20261220_150000_10_002.insv", "LRV_20261220_150000_01_002.lrv"]


def test_insta360_uploads_keep_their_names_and_pair_up_in_the_inbox(http):
    assert send(http, VID, b"master").json()["name"] == VID
    assert send(http, LRV.upper(), b"proxy").json()["name"] == LRV.upper()[:-4] + ".lrv"   # only the extension is lowered
    state = http.get("/api/state").json()
    assert state["inbox"] == [VID] and state["upload"]["ext"].count(".insv") == 1 and ".lrv" in state["upload"]["ext"]
    assert state["inbox_info"][VID]["badge"] == "Insta360 · VID+LRV" and len(state["inbox_info"][VID]["files"]) == 2
    r = send(http, VID, b"again")                                               # T2/U4: refused, never renamed
    assert r.status_code == 409 and "paired" in r.json()["detail"]
    assert (http.ws.inbox / VID).read_bytes() == b"master" and len(inbox(http.ws)) == 2    # and no .part left behind


def test_one_insta360_recording_is_one_project(http, no_jobs):
    for name in [VID, LRV, *X3, "LRV_20261220_160000_01_003.lrv", "VID_20261220_170000_10_004.insv", "plain.mp4",
                 "renamed.insv"]:
        (http.ws.inbox / name).write_bytes(b"x")
    state = http.get("/api/state").json()
    assert state["inbox"] == ["LRV_20261220_160000_01_003.lrv", VID, X3[0], "plain.mp4", "renamed.insv"]
    assert state["inbox_info"][X3[0]]["badge"] == "Insta360 · 2 lenses+LRV"
    assert state["inbox_info"]["LRV_20261220_160000_01_003.lrv"]["badge"] == "Insta360 · LRV only (low quality)"
    assert "plain.mp4" not in state["inbox_info"]
    assert [w["name"] for w in state["inbox_waiting"]] == ["VID_20261220_170000_10_004.insv"]   # half an X3 recording

    # any file of a recording names the recording; naming two of its files starts it once
    started = http.post("/api/run", json={"files": [LRV, VID, X3[1], "VID_20261220_170000_10_004.insv"]}).json()["started"]
    assert len(started) == 2
    a, b = (core.Project(s).state for s in started)
    assert a["source_name"] == VID and a["insta360"] == {"masters": [VID], "proxy": LRV, "extras": [], "layout": None}
    assert b["source_name"] == X3[0] and b["insta360"]["masters"] == X3[:2] and b["insta360"]["proxy"] == X3[2]
    assert http.get("/api/state").json()["inbox"] == ["LRV_20261220_160000_01_003.lrv", "plain.mp4", "renamed.insv"]

    rest = http.post("/api/run", json={}).json()["started"]                     # RUN ALL: the rest, never the half one
    assert len(rest) == 3 and len(no_jobs.submitted) == 5
    by_name = {core.Project(s).state["source_name"]: core.Project(s).state for s in rest}
    assert by_name["LRV_20261220_160000_01_003.lrv"]["insta360"]["masters"] == []
    assert by_name["renamed.insv"]["insta360"]["masters"] == ["renamed.insv"] and "insta360" not in by_name["plain.mp4"]
    state = http.get("/api/state").json()
    assert state["inbox"] == [] and len(state["inbox_waiting"]) == 1
    assert len(inbox(http.ws)) == 9                                             # nothing is moved before its ingest step
