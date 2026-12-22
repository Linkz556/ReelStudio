"""Two things a person saw go wrong in the Studio page, checked in a real (headless) browser
against the real server:

  GS1  an Insta360 recording in the Inbox shows its badge ("Insta360 · 2 lenses+LRV"): it is
       visible and not cut off, however long the camera's file name is, also on a phone.
  GS2  after RUN (one video) or RUN ALL the page selects the new project, and the caption box
       shows THAT project's caption (empty: it has none yet) - never the caption of the project
       that was selected before. (It once kept the old caption: a "project" event for the new
       project wrote its state into the old project's detail, and SAVE would have stored the old
       caption in the new project.)

Run just these:  pytest -m browser"""
from __future__ import annotations

import json
import time

import pytest

from tests.conftest import make_video, needs_ffmpeg
from tests.test_gui import OLD_STEPS, _chromium
from tests.test_launcher import Install

pytestmark = [pytest.mark.browser, needs_ffmpeg]
OLD = "2026-12-19_old-reel"
OLD_CAPTION = "Talk to AI agents on display\n\nAn older reel's caption."
INSTA = ["VID_20261214_211526_00_079.insv", "VID_20261214_211526_10_079.insv", "LRV_20261214_211526_11_079.lrv"]


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    inst = Install(tmp_path_factory.mktemp("gui-select") / "data")
    inbox, proj = inst.home / "Inbox", inst.home / "Projects" / OLD
    inbox.mkdir()
    proj.mkdir(parents=True)
    (proj / "project.json").write_text(json.dumps({
        "slug": OLD, "source_name": "old.mp4", "status": "awaiting_review", "created": time.time() - 86400,
        "steps": {n: {"status": "done"} for n in OLD_STEPS}, "selected_hook": None, "notes": []}), encoding="utf-8")
    (proj / "caption.md").write_text(OLD_CAPTION, encoding="utf-8")
    for name in INSTA:                       # stand-ins under the camera's names: only the Inbox list matters here
        make_video(inbox / "stand-in.mp4", seconds=1).rename(inbox / name)
    make_video(inbox / "first take.mp4", seconds=1)
    make_video(inbox / "second take.mp4", seconds=1)
    r = inst.run("start", "--no-browser")
    assert r.returncode == 0, r.stderr
    pw, browser = _chromium()
    try:
        inst.browser = browser
        yield inst
    finally:
        browser.close()
        pw.stop()
        inst.run("stop")


def _page(inst, width):
    ctx = inst.browser.new_context(viewport={"width": width, "height": 950})
    ctx.route("**/*", lambda route: route.continue_() if route.request.url.startswith(inst.url) else route.abort())
    page = ctx.new_page()
    page.problems = []
    page.on("pageerror", lambda e: page.problems.append(f"pageerror: {e}"))
    page.goto(inst.url)
    page.wait_for_selector("#pipeline .step")
    return page


def _caption(page) -> str:
    return page.eval_on_selector("#caption", "e => e.value")


def _select_old(page):
    page.click(f"button.proj[data-slug='{OLD}']")
    page.wait_for_function("v => document.querySelector('#caption') && document.querySelector('#caption').value === v",
                           arg=OLD_CAPTION)


@pytest.mark.parametrize("width", [1500, 390])
def test_GS1_insta360_badge_is_visible_and_whole(app, width):
    page = _page(app, width)
    badge = page.locator("#inbox .tag360").first
    badge.wait_for()
    assert badge.inner_text().strip() == "Insta360 · 2 lenses+LRV"
    assert badge.is_visible()
    whole = badge.evaluate("""e => { const b = e.getBoundingClientRect(), box = e.closest('li').getBoundingClientRect();
        return e.scrollWidth <= e.clientWidth + 1 && b.width > 0 && b.right <= box.right + 1 && b.left >= box.left - 1; }""")
    assert whole, "the badge is cut off"
    assert not page.problems, page.problems


def test_GS2_run_one_video_shows_the_new_projects_caption(app):
    page = _page(app, 1500)
    _select_old(page)
    page.click("#inbox button[data-run='first take.mp4']")
    page.wait_for_function(f"() => {{ const s = document.querySelector('button.proj.sel'); return s && s.dataset.slug !== '{OLD}'; }}")
    page.wait_for_selector("#reviewBody [data-for]:not([data-for='" + OLD + "'])")
    page.wait_for_timeout(2500)               # the run's own project/step events arrive meanwhile
    assert "first-take" in page.eval_on_selector("button.proj.sel", "e => e.dataset.slug")
    assert _caption(page) == ""
    assert not page.problems, page.problems


def test_GS2_run_all_shows_the_new_projects_caption(app):
    page = _page(app, 1500)
    _select_old(page)
    page.click("#runAll")
    page.wait_for_function(f"() => {{ const s = document.querySelector('button.proj.sel'); return s && s.dataset.slug !== '{OLD}'; }}")
    page.wait_for_selector("#reviewBody [data-for]:not([data-for='" + OLD + "'])")
    page.wait_for_timeout(2500)
    assert _caption(page) == ""
    page.click(f"button.proj[data-slug='{OLD}']")          # and the old project still has its own caption
    page.wait_for_function("v => document.querySelector('#caption')?.value === v", arg=OLD_CAPTION)
    assert not page.problems, page.problems
