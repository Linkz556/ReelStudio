"""The POST PLANNER tab in a real headless browser against the real server, held to the same
rules as the rest of the GUI (tests/test_gui_interactions.py): every failure is shown and
undone, hostile text is shown literally, everything works by keyboard, and the page is
readable, reflows at 320 px and talks to no other host. Nothing is ever posted: no account
is connected (app/publish.py), so a reel that is due only shows WAITING.

Run just these:  pytest -m browser tests/test_gui_planner.py"""
from __future__ import annotations

import json
import re
import shutil
from datetime import date, timedelta

import pytest

from tests.conftest import needs_ffmpeg
from tests.test_gui import _chromium, _seed
from tests.test_gui_interactions import CONTRAST, XSS, fail_with, open_page, seed_project, stored, toasts  # noqa: F401
from tests.test_launcher import Install

pytestmark = [pytest.mark.browser, needs_ffmpeg]
A, B = "2026-03-01_planner-one", "2026-03-02_planner-two"
day = lambda n: (date.today() + timedelta(days=n)).isoformat()      # noqa: E731


def approve(app, slug: str, **over) -> None:
    """A reel as APPROVE leaves it: status approved + its copy in Finished/."""
    d = seed_project(app.home, slug, status="approved", approved_at=float(slug[8:10]), **over)
    fin = app.home / "Finished" / slug
    fin.mkdir(parents=True)
    shutil.copy2(d / "render" / f"{slug}.mp4", fin / f"{slug}.mp4")
    (fin / "caption.md").write_text(f"Caption of {slug}", encoding="utf-8")


def schedule(app) -> dict:
    data = json.loads((app.home / "Finished" / "schedule.json").read_text())
    return {e["slug"]: e for e in data["entries"]}


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    inst = Install(tmp_path_factory.mktemp("planner") / "data")
    _seed(inst.home)
    (inst.home / "Inbox" / "broken take.mp4").unlink()
    approve(inst, A)
    approve(inst, B)
    r = inst.run("start", "--no-browser")
    assert r.returncode == 0, r.stderr
    pw, browser = _chromium()
    inst.browser = browser
    try:
        yield inst
    finally:
        browser.close()
        pw.stop()
        inst.run("stop")


@pytest.fixture
def planner(open_page):
    """planner(**open_page options) -> page showing the POST PLANNER tab with its reels drawn."""
    def make(wait: str | None = A, **kw):
        page = open_page(select=None, **kw)
        page.get_by_role("link", name="POST PLANNER").click()
        if wait:
            page.locator(f'.pr[data-slug="{wait}"]').wait_for()
        return page
    return make


def tile(page, slug: str):
    return page.locator(f'.pr[data-slug="{slug}"]')


def open_reel(page, slug: str):
    tile(page, slug).click()
    dialog = page.get_by_role("dialog")
    dialog.wait_for()
    return dialog


# ------------------------------------------------------------------ the tab

def test_the_tab_shows_the_approved_reels_one_a_day_and_studio_comes_back(planner, app):
    page = planner()
    assert page.locator("#studio").is_hidden() and page.locator("#planner").is_visible()
    assert page.get_by_role("link", name="POST PLANNER").get_attribute("aria-current") == "page"
    assert page.get_by_role("link", name="STUDIO").get_attribute("aria-current") is None
    assert page.title() == "ReelStudio · Post planner"
    assert page.get_by_role("heading", level=1).all_inner_texts() == ["POST PLANNER."]
    days = [tile(page, s).locator("xpath=..").get_attribute("data-day") for s in (A, B)]
    assert days[0] >= date.today().isoformat() and days[1] > days[0]            # approval order, one a day
    assert page.locator(".pc.today").count() == 1
    assert "not connected yet: Instagram Reels, YouTube Shorts, X" in page.locator("#planAccounts").inner_text()
    assert "2 reels queued" in page.locator("#planCount").inner_text()
    page.wait_for_function("() => [...document.querySelectorAll('.pr img')].every(i => i.complete && i.naturalWidth > 0)")
    page.get_by_role("link", name="STUDIO").click()
    page.locator("#planner").wait_for(state="hidden")
    assert page.locator("#studio").is_visible()
    assert page.title() == "ReelStudio" and page.get_by_role("heading", level=1).count() == 1


def test_the_address_opens_the_tab_directly_and_survives_a_reload(open_page, app):
    page = open_page(select=None)
    page.goto(app.url + "/#planner")
    tile(page, A).wait_for()
    page.reload()
    tile(page, A).wait_for()
    assert page.locator("#studio").is_hidden()


# ------------------------------------------------------------------ keyboard only

def test_a_reel_opens_by_keyboard_in_a_dialog_that_keeps_focus_and_gives_it_back(planner):
    page = planner()
    tile(page, A).focus()
    page.keyboard.press("Enter")
    dialog = page.get_by_role("dialog", name=re.compile("planner one", re.I))
    dialog.wait_for()
    assert page.evaluate("document.activeElement.closest('#planPlayer') !== null")
    for _ in range(12):
        page.keyboard.press("Tab")
        assert page.evaluate("document.activeElement.closest('#planner, .topbar') === null")   # the page behind is out of reach
    assert "Caption of " + A in dialog.inner_text()
    assert page.locator("#ppVideo").get_attribute("src").endswith(f"/api/finished/{A}/video")
    page.keyboard.press("Escape")
    dialog.wait_for(state="hidden")
    assert page.evaluate("document.activeElement.dataset.slug") == A                           # back on the reel
    page.wait_for_function("() => !document.querySelector('#ppVideo').hasAttribute('src')")    # and it stopped playing
    page.keyboard.press(" ")                                                                   # Space presses it too
    dialog.wait_for()
    dialog.get_by_role("button", name="close").click()
    dialog.wait_for(state="hidden")
    tile(page, A).click()
    page.mouse.click(5, 5)                                                                     # the backdrop
    dialog.wait_for(state="hidden")


def test_day_time_and_platforms_are_set_by_keyboard_and_saved(planner, app):
    approve(app, "2026-03-03_keyboard-move")
    slug = "2026-03-03_keyboard-move"
    page = planner(wait=slug)
    dialog = open_reel(page, slug)
    dialog.get_by_label("Day").fill(day(20))
    page.wait_for_function("() => document.querySelector('#toasts').textContent.includes('moved to')")
    assert schedule(app)[slug]["day"] == day(20) and schedule(app)[slug]["auto"] is False
    assert tile(page, slug).locator("xpath=..").get_attribute("data-day") == day(20)
    box = dialog.get_by_role("checkbox", name="X", exact=True)
    box.focus()
    page.keyboard.press(" ")
    page.wait_for_function("() => document.querySelector('#toasts').textContent.includes('saved')")
    assert schedule(app)[slug]["platforms"] == ["instagram", "youtube"]
    assert page.evaluate("document.activeElement.value") == "x"                 # focus stayed on the box
    dialog.get_by_label("Time").fill("09:05")
    page.wait_for_function("() => document.querySelector(`.pr[data-slug='2026-03-03_keyboard-move']`).textContent.includes('09:05')")
    assert schedule(app)[slug]["time"] == "09:05"
    assert "at 09:05" in page.locator("#ppStatus").inner_text()
    assert "IG YT" in tile(page, slug).get_attribute("aria-label") and " X" not in tile(page, slug).get_attribute("aria-label")[-4:]


def test_a_day_outside_the_window_is_not_sent_and_the_field_goes_back(planner, app):
    page = planner()
    was = schedule(app)[A]["day"]
    dialog = open_reel(page, A)
    field = dialog.get_by_label("Day")
    for bad in (day(-3), day(200), "0002-01-01"):
        field.fill(bad)
        dialog.get_by_label("Time").focus()                                     # leave the field
        assert field.input_value() == was
    assert not any(p.endswith("/move") for p in page.posts) and schedule(app)[A]["day"] == was
    assert field.get_attribute("min") == day(0) and field.get_attribute("max") == day(90)


def test_dragging_a_reel_onto_a_day_moves_it_and_a_past_day_refuses_it(planner, app):
    approve(app, "2026-03-04_drag-me")
    slug = "2026-03-04_drag-me"
    page = planner(wait=slug)
    tile(page, slug).drag_to(page.locator(f'.pc[data-day="{day(12)}"]'))
    page.wait_for_function("() => document.querySelector('#toasts').textContent.includes('moved to')")
    assert schedule(app)[slug]["day"] == day(12)
    if date.today().day > 1:                                                    # a past day is on screen
        tile(page, slug).drag_to(page.locator(f'.pc[data-day="{day(-1)}"]'))
        page.wait_for_timeout(300)
        assert schedule(app)[slug]["day"] == day(12) and sum(p.endswith("/move") for p in page.posts) == 1


# ------------------------------------------------------------------ failure is always visible, and undone

def test_a_move_the_server_refuses_says_why_and_puts_the_reel_back(planner, app):
    page = planner()
    was = schedule(app)[A]["day"]
    dialog = open_reel(page, A)
    fail_with(page, "**/api/planner/move", status=400, detail="that day is taken by a meteor")
    dialog.get_by_label("Day").fill(day(30))
    page.locator(".toast.error").wait_for()
    assert "meteor" in toasts(page) and "moved to" not in toasts(page)
    assert dialog.get_by_label("Day").input_value() == was
    assert tile(page, A).locator("xpath=..").get_attribute("data-day") == was
    assert not any("pageerror" in p for p in page.problems)                     # handled, not an unhandled rejection


def test_platforms_and_time_go_back_when_saving_fails(planner, app):
    page = planner()
    before = schedule(app)[A]
    dialog = open_reel(page, A)
    fail_with(page, "**/api/planner/entry")
    box = dialog.get_by_role("checkbox", name="Instagram Reels")
    box.click()
    page.locator(".toast.error").wait_for()
    assert "disk full" in toasts(page) and box.is_checked() and box.is_enabled()
    dialog.get_by_label("Time").fill("03:33")
    page.wait_for_function("() => document.querySelectorAll('.toast.error').length === 2")
    dialog.get_by_role("checkbox", name="Instagram Reels").focus()
    assert dialog.get_by_label("Time").input_value() == before["time"]
    assert schedule(app)[A] == before


def test_a_calendar_that_cannot_load_says_why_on_the_page(open_page, app):
    page = open_page(select=None)
    fail_with(page, "**/api/planner", status=409, detail="Finished/schedule.json is damaged - nothing was overwritten")
    page.get_by_role("link", name="POST PLANNER").click()
    alert = page.locator("#planProblem")
    alert.wait_for()
    assert alert.get_attribute("role") == "alert" and "schedule.json is damaged" in alert.inner_text()
    assert not any("pageerror" in p for p in page.problems)
    page.unroute("**/api/planner")                                              # fixed: the next refresh clears it
    page.evaluate("dispatchEvent(new Event('reelstudio:planner'))")
    tile(page, A).wait_for()
    assert alert.is_hidden()


@pytest.mark.parametrize("answer", ["null", "[]", '{"entries": "x"}', '{"first": "soon", "last": 5, "entries": []}', "<html>"])
def test_an_answer_that_is_not_a_calendar_is_refused_not_drawn(open_page, app, answer):
    page = open_page(select=None)
    page.route("**/api/planner", lambda route: route.fulfill(status=200, content_type="application/json", body=answer))
    page.get_by_role("link", name="POST PLANNER").click()
    page.locator("#planProblem").wait_for()
    assert "cannot read" in page.locator("#planProblem").inner_text()
    assert page.problems == []


def test_hostile_text_in_the_calendar_is_shown_literally_and_runs_no_script(open_page, app):
    evil = 'x" onmouseover="window.__xss=2" y="'
    answer = {"today": day(0), "first": day(0)[:8] + "01", "last": day(90), "settings": {},
              "accounts": {"instagram": False, "x": XSS, "__proto__": 1}, "names": {"instagram": XSS, "x": {"a": 1}},
              "entries": [
                  {"slug": evil, "day": day(1), "time": XSS, "status": evil, "platforms": [XSS, "constructor", "x"],
                   "title": f"Evil: {XSS}", "caption": f"</p>{XSS}", "results": {"instagram": {"status": evil, "detail": XSS},
                                                                                "x": XSS}},
                  {"slug": "second", "day": day(2), "time": "18:00", "status": "due", "platforms": "all", "title": None,
                   "results": [XSS], "caption": {"a": 1}},
                  None, 5, {"slug": 5, "day": day(1)}, {"slug": "no-day", "day": XSS}, {"slug": "far", "day": "9999-12-31"}]}
    page = open_page(select=None)
    page.expect_problems = True                                                 # these reels have no thumbnail or video
    page.route("**/api/planner", lambda route: route.fulfill(status=200, content_type="application/json",
                                                             body=json.dumps(answer)))
    page.get_by_role("link", name="POST PLANNER").click()
    page.locator(".pr").first.wait_for()
    assert page.locator(".pr").count() == 2 and page.locator(".pm").count() <= 60     # a wild date is not 96 000 months
    page.locator(".pr").first.hover()
    page.locator(".pr").first.click()
    dialog = page.get_by_role("dialog")
    dialog.wait_for()
    assert "<img src=x" in dialog.get_by_role("heading").text_content()         # shown as text
    assert "<img src=x" in page.locator("#ppCap").inner_text() and "<img src=x" in page.locator("#ppPlat").inner_text()
    page.keyboard.press("Escape")
    page.locator(".pr").nth(1).click()
    assert dialog.get_by_role("heading").inner_text().lower() == "second"
    page.wait_for_timeout(300)
    assert page.evaluate("window.__xss") is None
    assert page.locator("#planner img[src='x'], #planPlayer img").count() == 0
    assert not any("pageerror" in p for p in page.problems)


# ------------------------------------------------------------------ approvals, unapproval, live updates

def test_a_reel_approved_elsewhere_appears_and_a_bad_event_is_ignored(planner, app):
    page = planner(mock_ws=True)
    approve(app, "2026-03-05_pushed-in")
    for junk in ("not json", {"type": "planner", "entries": XSS}, {"type": None}, []):
        page.ws_send(junk)
    tile(page, "2026-03-05_pushed-in").wait_for()                               # {"type": "planner"} refreshed it
    assert page.problems == []


def test_unapprove_asks_first_then_takes_the_reel_off_the_calendar(planner, app):
    slug = "2026-03-06_take-me-off"
    approve(app, slug)
    page = planner(wait=slug)
    dialog = open_reel(page, slug)
    page.once("dialog", lambda d: d.dismiss())                                  # Cancel means cancel
    dialog.get_by_role("button", name=re.compile("UNAPPROVE")).click()
    page.wait_for_timeout(200)
    assert stored(app, slug)["status"] == "approved" and not any(p.endswith("/unapprove") for p in page.posts)
    page.once("dialog", lambda d: d.accept())
    dialog.get_by_role("button", name=re.compile("UNAPPROVE")).click()
    tile(page, slug).wait_for(state="detached")
    dialog.wait_for(state="hidden")
    assert stored(app, slug)["status"] == "awaiting_review" and slug not in schedule(app)
    assert not (app.home / "Finished" / slug).exists()
    assert (app.home / "Projects" / slug / "render" / f"{slug}.mp4").exists()   # the edit itself is kept


def test_studio_offers_unapprove_for_an_approved_reel_and_approve_puts_it_on_the_calendar(open_page, app):
    slug = "2026-03-07_studio-round-trip"
    seed_project(app.home, slug)
    page = open_page(slug)
    page.get_by_role("button", name=re.compile("^APPROVE")).click()
    page.get_by_role("button", name=re.compile("UNAPPROVE")).wait_for()
    assert "post planner" in toasts(page) and slug in schedule(app)
    fail_with(page, "**/unapprove", status=409, detail="already posted (x) - it can't be unapproved")
    page.once("dialog", lambda d: d.accept())
    page.get_by_role("button", name=re.compile("UNAPPROVE")).click()
    page.locator(".toast.error").wait_for()
    assert "already posted" in toasts(page) and stored(app, slug)["status"] == "approved"
    page.unroute("**/unapprove")
    page.once("dialog", lambda d: d.accept())
    page.get_by_role("button", name=re.compile("UNAPPROVE")).click()
    page.get_by_role("button", name=re.compile("^APPROVE")).wait_for()
    assert stored(app, slug)["status"] == "awaiting_review" and slug not in schedule(app)


def test_a_reel_whose_time_has_come_waits_for_an_account_and_a_posted_one_is_locked(planner, app):
    """Nothing is connected, so the scheduler sends nothing; the page says the reel is waiting."""
    path = app.home / "Finished" / "schedule.json"
    data = json.loads(path.read_text())
    before = path.read_text()
    try:
        for e in data["entries"]:
            if e["slug"] == B:
                e.update(day=day(0), time="00:00", status="due",
                         results={p: {"status": "waiting", "detail": f"connect {p} to post automatically"} for p in e["platforms"]})
        data["entries"].append({"slug": "2025-12-31_long-gone", "day": day(1), "time": "18:00", "status": "posted",
                                "platforms": ["x"], "auto": True, "results": {"x": {"status": "posted", "id": "1"}}})
        path.write_text(json.dumps(data))
        page = planner(wait="2025-12-31_long-gone")
        page.expect_problems = True                                                 # the posted reel's files are gone
        assert tile(page, B).inner_text().strip() == "WAITING" and "waiting" in tile(page, B).get_attribute("aria-label")
        dialog = open_reel(page, B)
        assert "connect" in page.locator("#ppStatus").inner_text()
        page.keyboard.press("Escape")
        posted = tile(page, "2025-12-31_long-gone")
        assert posted.get_attribute("draggable") == "false" and posted.inner_text().strip() == "POSTED"
        posted.click()
        dialog.wait_for()
        assert dialog.get_by_label("Day").is_disabled() and dialog.get_by_label("Time").is_disabled()
        assert all(not b.is_enabled() for b in dialog.get_by_role("checkbox").all())
        assert dialog.get_by_role("button", name=re.compile("UNAPPROVE")).count() == 0
    finally:
        path.write_text(before)


# ------------------------------------------------------------------ accessibility, small screens, lock-down

def test_every_planner_control_has_a_name_and_headings_do_not_skip(planner):
    page = planner()
    for snapshot in (page.locator("body").aria_snapshot(), open_reel(page, A).aria_snapshot()):
        unnamed = [line.strip() for line in snapshot.splitlines()
                   if re.fullmatch(r"\s*- (button|textbox|combobox|checkbox|radio|link|dialog|img)(\s\[.*\])?:?", line)]
        assert unnamed == [], snapshot
    levels = page.evaluate("[...document.querySelectorAll('h1,h2,h3,h4')].filter(h => h.getClientRects().length).map(h => +h.tagName[1])")
    assert levels[0] == 1 and all(b - a <= 1 for a, b in zip(levels, levels[1:])), levels
    assert page.get_by_role("group", name="Post to").count() == 1


@pytest.mark.parametrize("scheme", ["light", "dark"])
def test_planner_text_contrast_meets_wcag_aa(planner, scheme):
    page = planner(scheme=scheme)
    page.locator("#doctor").wait_for()
    assert page.evaluate(CONTRAST) == []
    open_reel(page, A)
    assert page.evaluate(CONTRAST) == []


def test_planner_reflows_at_320px_and_targets_are_at_least_24px(planner):
    page = planner(width=320, height=700)
    page.locator("#doctor").wait_for()
    sizes = "({scroll: document.documentElement.scrollWidth, view: innerWidth})"
    size = page.evaluate(sizes)
    assert size["scroll"] <= size["view"], size
    small = """() => [...document.querySelectorAll('button, select, input, a[href], [role=button]')]
        .filter(e => e.getClientRects().length && !e.closest('label'))
        .map(e => [e.id || e.className || e.tagName, e.getBoundingClientRect()])
        .filter(([, r]) => r.width < 24 || r.height < 24).map(([n, r]) => `${n} ${r.width}x${r.height}`)"""
    assert page.evaluate(small) == []
    dialog = open_reel(page, A)
    assert page.evaluate(small) == []
    box = dialog.bounding_box()
    assert box["x"] >= 0 and box["x"] + box["width"] <= 320                     # the dialog fits the screen
    dialog.get_by_role("button", name=re.compile("UNAPPROVE")).scroll_into_view_if_needed()
    assert dialog.get_by_role("button", name=re.compile("UNAPPROVE")).is_visible()
    size = page.evaluate(sizes)
    assert size["scroll"] <= size["view"], size


def test_studio_with_the_tab_bar_still_reflows_at_320px(open_page):
    page = open_page(width=320, height=700)
    page.locator("#doctor").wait_for()
    size = page.evaluate("({scroll: document.documentElement.scrollWidth, view: innerWidth})")
    assert size["scroll"] <= size["view"], size
    for name in ("STUDIO", "POST PLANNER"):
        assert page.get_by_role("link", name=name).is_visible()


def test_planner_needs_no_other_host_and_violates_no_content_policy(planner):
    page = planner()
    open_reel(page, A)
    page.wait_for_timeout(300)
    assert page.external == [] and page.problems == []               # no CDN, no CSP violation, no error
