"""The server only answers its own page (OWASP ASVS 5.0 V3.4 / V3.5, WSTG client-side 7-9).

ReelStudio listens on this machine without a login, so any web page open in the same browser
could otherwise press its buttons (cross-site request), read its live stream (cross-site
WebSocket) or reach it under another name (DNS rebinding).

    G1  a request whose Host is not this machine is refused
    G2  a state-changing request, or a WebSocket, that says it comes from another origin is refused
    G3  requests with no Origin (curl, the /reel skill, scripts) keep working
    G4  every response carries the browser hardening headers"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from app.core import Project

ME = "http://127.0.0.1:8765"


@pytest.fixture
def api(workspace, no_jobs, monkeypatch):
    from app import llm, server
    monkeypatch.setattr(llm, "ensure_server", lambda *a, **k: None)
    with TestClient(server.app, base_url=ME) as c:
        yield c


@pytest.mark.parametrize("host", ["127.0.0.1:8765", "localhost:8765", "[::1]:8765", "192.168.1.20:8765", "127.0.0.1"])
def test_requests_to_this_machine_are_answered(api, host):                       # G1
    assert api.get("/api/ping", headers={"Host": host}).status_code == 200


@pytest.mark.parametrize("host", ["evil.example", "evil.example:8765", "127.0.0.1.evil.example", "localhost.evil.example:8765", ""])
def test_requests_under_another_name_are_refused(api, host):                     # G1 (DNS rebinding)
    r = api.get("/api/state", headers={"Host": host})
    assert r.status_code == 403 and "settings" not in r.text


def test_extra_host_names_can_be_allowed_in_settings(api, workspace):
    from app.core import save_settings, load_settings
    s = load_settings()
    s["server"]["allowed_hosts"] = ["studio.lan"]
    save_settings(s)
    assert api.get("/api/ping", headers={"Host": "studio.lan:8765"}).status_code == 200
    assert api.get("/api/ping", headers={"Host": "other.lan:8765"}).status_code == 403


@pytest.mark.parametrize("path", ["/api/run", "/api/open_inbox", "/api/projects/x/approve", "/api/settings"])
@pytest.mark.parametrize("headers", [{"Origin": "http://evil.example"}, {"Origin": "null"},
                                     {"Origin": "http://localhost:8765"},          # other origin, same machine
                                     {"Origin": "http://127.0.0.1:9999"}, {"Sec-Fetch-Site": "cross-site"}])
def test_buttons_cannot_be_pressed_from_another_site(api, path, headers):        # G2
    r = api.post(path, json={}, headers=headers)
    assert r.status_code == 403, r.text


def test_the_page_itself_and_scripts_can_press_buttons(api):                     # G2, G3
    assert api.post("/api/run", json={}, headers={"Origin": ME, "Sec-Fetch-Site": "same-origin"}).status_code == 200
    assert api.post("/api/run", json={}).status_code == 200                      # curl / the reel skill
    assert api.get("/api/state", headers={"Origin": "http://evil.example"}).status_code == 200   # reads carry no CORS grant
    assert "access-control-allow-origin" not in api.get("/api/state", headers={"Origin": "http://evil.example"}).headers


def test_live_stream_is_refused_to_another_site(api):                            # G2
    for origin in ("http://evil.example", "http://localhost:8765", "null"):
        with pytest.raises(WebSocketDisconnect):
            with api.websocket_connect("ws://127.0.0.1:8765/ws", headers={"Origin": origin}):
                pass
    with pytest.raises(WebSocketDisconnect):
        with api.websocket_connect("ws://127.0.0.1:8765/ws", headers={"Host": "evil.example"}):
            pass
    with api.websocket_connect("ws://127.0.0.1:8765/ws", headers={"Origin": ME}):
        pass
    with api.websocket_connect("ws://127.0.0.1:8765/ws"):
        pass


@pytest.mark.parametrize("path", ["/", "/app.js", "/api/state", "/api/projects/none", "/no-such-page"])
def test_every_response_carries_the_hardening_headers(api, path):                # G4
    h = api.get(path).headers
    csp = h["content-security-policy"]
    for part in ("default-src 'self'", "script-src 'self'", "object-src 'none'", "base-uri 'none'", "frame-ancestors 'none'"):
        assert part in csp
    assert "unsafe-inline" not in csp.split("script-src")[1].split(";")[0]
    assert h["x-content-type-options"] == "nosniff" and h["referrer-policy"] == "no-referrer"


def test_a_project_file_cannot_run_as_a_page(api):
    """An artifact a model wrote (HTML/SVG) opened in a tab must not get the app's powers."""
    p = Project.create(__import__("pathlib").Path("x.mp4"))
    (p.dir / "note.html").write_text("<script>fetch('/api/run',{method:'POST'})</script>")
    r = api.get(f"/api/projects/{p.slug}/file", params={"path": "note.html"})
    assert r.status_code == 200 and "sandbox" in r.headers["content-security-policy"]


# ------------------------------------------------------------------ one video, one project

def test_a_video_already_queued_is_not_offered_or_started_again(api, workspace):
    from app.core import INBOX
    (INBOX / "take.mp4").write_bytes(b"x")
    first = api.post("/api/run", json={"files": ["take.mp4"]}).json()["started"]
    assert len(first) == 1
    assert api.get("/api/state").json()["inbox"] == []               # still on disk, but it is taken
    assert api.post("/api/run", json={"files": ["take.mp4"]}).json()["started"] == []
    assert api.post("/api/run", json={}).json()["started"] == []
    assert len(api.get("/api/state").json()["projects"]) == 1


def test_a_reel_that_is_being_remade_cannot_be_approved_or_rejected(api, no_jobs):
    p = Project.create(__import__("pathlib").Path("x.mp4"))
    (p.dir / "render").mkdir()
    (p.dir / "render" / f"{p.slug}.mp4").write_bytes(b"old render")
    no_jobs.busy_slugs.add(p.slug)
    assert api.post(f"/api/projects/{p.slug}/approve").status_code == 409
    assert api.post(f"/api/projects/{p.slug}/reject", json={"note": "x"}).status_code == 409
    no_jobs.busy_slugs.clear()
    assert api.post(f"/api/projects/{p.slug}/approve").status_code == 200


def test_api_keys_are_never_sent_to_the_browser(api):
    assert api.post("/api/settings", json={"keys": {"pexels": "secret-key-123"}}).status_code == 200
    from app.core import load_settings
    assert load_settings()["keys"]["pexels"] == "secret-key-123"          # saved ...
    assert "secret-key-123" not in api.get("/api/state").text             # ... but never read back
