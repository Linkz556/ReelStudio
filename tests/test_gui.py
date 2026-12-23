"""The GUI in a real (headless) browser against the real server: what a person clicks.
The server runs as its own process on a private data folder and a free port; no GPU, no LLM.

Run just these:  pytest -m browser"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests.conftest import make_video, needs_ffmpeg
from tests.test_launcher import Install

pytestmark = [pytest.mark.browser, needs_ffmpeg]
SLUG = "2026-01-01_ready-reel"


def _chromium():
    try:
        from playwright.sync_api import sync_playwright
        pw = sync_playwright().start()
        try:
            return pw, pw.chromium.launch()
        except Exception:
            pw.stop()
            raise
    except Exception as e:                                   # not installed / cannot start
        pytest.skip(f"headless Chromium is not available: {e}")


# the steps, in their folders steps/NN_name, of a reel made before plots existed
OLD_STEPS = ["ingest", "transcribe", "split", "reframe", "cut", "hooks", "assemble", "overlay_plan", "overlays", "overlay_check",
             "captions", "motion", "kdenlive", "render", "post_caption"]


def _seed(home: Path) -> None:
    """One reel from before plots existed, waiting for review (rendered, with hooks and cuts), as it
    lies on the user's disk today, and one video in the Inbox."""
    p = home / "Projects" / SLUG
    (p / "render").mkdir(parents=True)
    make_video(p / "render" / f"{SLUG}.mp4", seconds=1)
    (p / "caption.md").write_text("First caption", encoding="utf-8")
    steps = {}
    for i, name in enumerate(OLD_STEPS):
        (p / "steps" / f"{i + 1:02d}_{name}").mkdir(parents=True)
        steps[name] = {"status": "done", "progress": 1, "started": 100.0 + i, "ended": 101.0 + i, "artifacts": []}
    cut, hooks = p / "steps" / "05_cut", p / "steps" / "06_hooks"
    (cut / "cuts.json").write_text(json.dumps({
        "source_duration": 20.0, "kept_duration": 12.0, "topic": "Ready reel",
        "removed": [{"start": 2.0, "end": 4.0, "kind": "content", "reason": "off topic", "text": "by the way"}]}))
    (hooks / "hooks.json").write_text(json.dumps({"options": [
        {"id": 1, "card_text": "HOOK ONE", "angle": "bold", "why": "short", "spoken_text": ""},
        {"id": 2, "card_text": "HOOK TWO", "angle": "question", "why": "curious", "spoken_text": ""}]}))
    steps["cut"]["artifacts"] = [{"path": "steps/05_cut/cuts.json", "label": "cuts.json"}]
    steps["hooks"]["artifacts"] = [{"path": "steps/06_hooks/hooks.json", "label": "hooks.json"}]
    steps["cut"]["log_seen"] = True
    (cut / "log.txt").write_text("[10:00:00] ── Clip & Cut ──\n[10:00:01] kept 12.0s\n")
    (p / "project.json").write_text(json.dumps({
        "slug": SLUG, "title": "Demo: Ready reel", "source_name": "take.mp4", "source_path": "x",
        "status": "awaiting_review", "created": 1_767_225_600.0, "steps": steps, "selected_hook": 1, "notes": []}))
    (home / "Inbox").mkdir(exist_ok=True)
    (home / "Inbox" / "broken take.mp4").write_bytes(b"not a video" * 100)


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    inst = Install(tmp_path_factory.mktemp("gui") / "data")
    _seed(inst.home)
    r = inst.run("start", "--no-browser")
    assert r.returncode == 0, r.stderr
    pw, browser = _chromium()
    inst.browser = browser
    yield inst
    browser.close()
    pw.stop()
    inst.run("stop")


@pytest.fixture
def page(app):
    ctx = app.browser.new_context(viewport={"width": 1500, "height": 950})
    ctx.route("**/*", lambda route: route.continue_() if "127.0.0.1" in route.request.url else route.abort())
    page = ctx.new_page()
    page.problems = []
    page.on("pageerror", lambda e: page.problems.append(f"pageerror: {e}"))
    page.on("console", lambda m: page.problems.append(f"console: {m.text}")
            if m.type == "error" and "127.0.0.1" in (m.location or {}).get("url", "127.0.0.1")
            and "ERR_FAILED" not in m.text else None)
    page.goto(app.url)
    page.wait_for_selector("#pipeline .step")
    yield page
    ctx.close()


def _state(app):
    import urllib.request
    with urllib.request.urlopen(app.url + "/api/state", timeout=5) as r:
        return json.loads(r.read())


def _project(app, slug=SLUG):
    return json.loads((app.home / "Projects" / slug / "project.json").read_text())


def test_page_loads_with_all_step_cards_and_no_script_errors(page):
    from app.pipeline import STEPS
    assert page.locator("#pipeline .step").count() == len(STEPS)
    assert page.locator("#pipeline .step .name").first.inner_text() == "INGEST"
    assert "READY REEL" in page.locator("#projHead h1").inner_text().upper()
    assert page.locator("#recordings li").count() >= 1 and page.locator("#inbox li").count() == 1
    page.wait_for_timeout(500)
    assert page.problems == []


def test_setup_banner_lists_what_is_missing_with_the_fix_and_can_be_closed(page):
    banner = page.locator("#doctor")
    banner.wait_for()
    text = banner.inner_text()
    assert "SETUP" in text and "llama.cpp server is not answering" in text and "fix:" in text
    banner.locator(".close").click()
    assert page.locator("#doctor").count() == 0


def test_review_of_an_older_reel_shows_its_video_caption_and_cuts(page):
    """Made before plots: no plots, no empty section for them, and everything it had except the hook choice."""
    page.wait_for_selector("#reviewBody video")
    assert page.locator("#reviewBody video").get_attribute("src").startswith(f"/api/projects/{SLUG}/file")
    assert page.locator("#caption").input_value() == "First caption"
    assert page.locator(".plot, #rvPlots h2, .hook").count() == 0 and "made before plots existed" in page.locator("#rvPlots").inner_text()
    page.wait_for_selector(".cutbar")
    assert "20s → 12s" in page.locator("#reviewBody").inner_text().lower()
    assert "steps/05_cut/cuts.json" in page.locator("#reviewBody").inner_text()
    assert page.locator("#approve").is_enabled()


def test_video_file_is_really_served_to_the_player(page, app):
    page.wait_for_selector("#reviewBody video")
    ok = page.evaluate("""async () => { const v = document.querySelector('#reviewBody video');
        const r = await fetch(v.src); return r.ok && (await r.blob()).size > 1000; }""")
    assert ok


def test_saving_the_caption_writes_it_to_the_project(page, app):
    page.wait_for_selector("#caption")
    page.fill("#caption", "New caption — réel 🚀")
    page.click("#saveCap")
    page.wait_for_selector(".toast")
    assert (app.home / "Projects" / SLUG / "caption.md").read_text(encoding="utf-8") == "New caption — réel 🚀"


def test_changing_a_step_model_and_think_is_saved_to_the_local_settings(page, app):
    card = page.locator('[data-step="plot"]')
    card.locator(".fold").click()
    card.locator("select.model").select_option("llamacpp:gemma-4")       # the configured one, offline
    think = card.locator(".think input")
    before = think.is_checked()
    think.click()
    page.locator(".toast", has_text="thinking").wait_for()               # this save, not an earlier toast
    local = json.loads((app.home / "config" / "settings.local.json").read_text())
    assert local["think"]["plot"] is (not before)
    defaults = json.loads((Path(__file__).resolve().parent.parent / "config" / "settings.json").read_text())
    assert defaults["think"]["plot"] is before                            # the tracked file is untouched
    assert "(offline)" in card.locator("select.model").inner_text()


def test_step_log_is_shown_when_the_card_is_opened(page):
    card = page.locator('[data-step="cut"]')
    if "folded" in (card.get_attribute("class") or ""):
        card.locator(".fold").click()
    card.locator(".toggle").click()
    card.locator(".log", has_text="kept 12.0s").wait_for()


def test_live_view_opens_and_closes(page):
    page.locator('[data-step="overlay_plan"] .step-title').click()
    page.wait_for_selector("#live[open]")
    assert "OVERLAY PLAN" in page.locator("#liveTitle").inner_text()
    page.keyboard.press("Escape")
    page.wait_for_selector("#live:not([open])", state="attached")


def test_reject_saves_the_note(page, app):
    page.wait_for_selector("#reject")
    page.once("dialog", lambda d: d.accept("audio is clipped"))
    page.click("#reject")
    page.wait_for_function(f"""() => [...document.querySelectorAll('#recordings [data-slug]')]
        .some(li => li.dataset.slug === '{SLUG}' && li.querySelector('.chip').textContent === 'REJECTED')""")
    st = _project(app)
    assert st["status"] == "rejected" and st["notes"] == ["audio is clipped"]


def test_approve_copies_the_reel_and_shows_where_it_went(page, app):
    """No desktop opener in this environment: the GUI must show the folder instead of failing silently."""
    page.wait_for_selector("#approve")
    page.click("#approve")
    page.wait_for_function(f"""() => [...document.querySelectorAll('#recordings [data-slug]')]
        .some(li => li.dataset.slug === '{SLUG}' && li.querySelector('.chip').textContent === 'APPROVED')""")
    assert (app.home / "Finished" / SLUG / f"{SLUG}.mp4").stat().st_size > 1000
    assert (app.home / "Finished" / SLUG / "caption.md").exists()
    assert _project(app)["status"] == "approved"
    page.wait_for_timeout(300)
    assert page.problems == []


def test_running_a_broken_video_shows_the_reason_live_without_a_reload(page, app):
    page.locator("#inbox [data-run]").click()
    page.wait_for_function("""() => [...document.querySelectorAll('#recordings li .chip')]
        .some(c => c.textContent === 'ERROR')""", timeout=30000)
    card = page.locator('.step[data-step="ingest"]')
    page.wait_for_function("""() => document.querySelector('.step[data-step="ingest"]').classList.contains('error')""")
    assert "cannot read broken take.mp4" in card.locator(".activity").inner_text()
    assert page.locator("#inbox li.empty").count() == 1            # the file left the Inbox
    slug = [p["slug"] for p in _state(app)["projects"] if p["slug"] != SLUG][0]
    assert _project(app, slug)["steps"]["ingest"]["status"] == "error"


def test_the_hook_choice_that_re_rendered_a_reel_is_gone(page, app):
    """Plots took its place (docs/plots-and-pacing-plan.md, "API contract")."""
    r = page.evaluate(f"""async () => (await fetch('/api/projects/{SLUG}/hook', {{method: 'POST',
        headers: {{'Content-Type': 'application/json'}}, body: JSON.stringify({{hook_id: 1}})}})).status""")
    assert r in (404, 405) and _project(app)["status"] == "approved"


def test_broken_settings_file_is_explained_in_the_page(app):
    local = app.home / "config" / "settings.local.json"
    good = local.read_text()
    local.write_text("{ oops")
    try:
        ctx = app.browser.new_context()
        ctx.route("**/*", lambda route: route.continue_() if "127.0.0.1" in route.request.url else route.abort())
        page = ctx.new_page()
        page.goto(app.url)
        page.wait_for_selector("#doctor")
        text = page.locator("#doctor").inner_text()
        assert "settings.local.json" in text and "not valid JSON" in text
        ctx.close()
    finally:
        local.write_text(good)
