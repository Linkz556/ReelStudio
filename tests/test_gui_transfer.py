"""UPLOAD VIDEO and DOWNLOAD in a real headless browser against the real server: a video picked
on "this device" arrives in Inbox/ whole, failures say why, and a finished reel is saved as a
file named after its title - from the review panel and from the post planner.

Run just these:  pytest -m browser tests/test_gui_transfer.py"""
from __future__ import annotations

import json
import re
import shutil

import pytest

from tests.conftest import needs_ffmpeg
from tests.test_gui import SLUG, _chromium, _seed
from tests.test_gui_interactions import XSS, fail_with, open_page, seed_project, toasts  # noqa: F401
from tests.test_launcher import Install

pytestmark = [pytest.mark.browser, needs_ffmpeg]
APPROVED = "2026-04-01_keep-me"


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    inst = Install(tmp_path_factory.mktemp("transfer") / "data")
    inst.configure({"server": {"host": "127.0.0.1", "port": inst.port}, "llamacpp": {"base_url": "http://127.0.0.1:9"},
                    "transfer": {"max_upload_gb": 3_000_000 / 1024 ** 3}})       # 3 MB, so "too big" is cheap to test
    _seed(inst.home)
    (inst.home / "Inbox" / "broken take.mp4").unlink()
    d = seed_project(inst.home, APPROVED, status="approved", approved_at=1.0)
    fin = inst.home / "Finished" / APPROVED
    fin.mkdir(parents=True)
    shutil.copy2(d / "render" / f"{APPROVED}.mp4", fin / f"{APPROVED}.mp4")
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


@pytest.fixture(autouse=True)
def empty_inbox(app):
    yield
    for f in (app.home / "Inbox").iterdir():
        f.unlink()


def pick(page, *files):
    """What choosing files in the phone's or computer's file picker does."""
    with page.expect_file_chooser() as fc:
        page.get_by_role("button", name=re.compile("UPLOAD VIDEO")).click()
    fc.value.set_files(list(files))


def video(name: str, size: int = 200_000) -> dict:
    return {"name": name, "mimeType": "video/quicktime", "buffer": bytes(range(256)) * (size // 256)}


def inbox(app) -> list[str]:
    return sorted(p.name for p in (app.home / "Inbox").iterdir())


def test_videos_picked_on_this_device_arrive_whole_and_can_be_run(open_page, app):
    page = open_page()
    pick(page, video("IMG_0001.MOV"), video("second take.mp4", 400_000))
    page.locator('#inbox [data-run="second take.mp4"]').wait_for()
    assert inbox(app) == ["IMG_0001.mov", "second take.mp4"]                    # nothing half-arrived left behind
    assert (app.home / "Inbox" / "second take.mp4").read_bytes() == video("x", 400_000)["buffer"]
    assert "uploaded: IMG_0001.mov" in toasts(page) and "uploaded: second take.mp4" in toasts(page)
    assert page.locator("#uploads .upload").count() == 0                        # the progress list is empty again
    pick(page, video("IMG_0001.MOV"))                                           # the same name again: kept as a copy
    page.locator('#inbox [data-run="IMG_0001 (2).mov"]').wait_for()
    assert page.get_by_role("button", name="Run IMG_0001 (2).mov").is_enabled()


def test_a_file_that_cannot_be_sent_says_why_before_anything_is_sent(open_page, app):
    page = open_page()
    pick(page, {"name": "notes.txt", "mimeType": "text/plain", "buffer": b"hello"},
         video("huge.mp4", 3_200_000), {"name": "empty.mp4", "mimeType": "video/mp4", "buffer": b""},
         video("fine.mp4"))
    page.locator('#inbox [data-run="fine.mp4"]').wait_for()
    said = toasts(page)
    assert "notes.txt: not a video" in said and "huge.mp4: too big" in said and "empty.mp4: the file is empty" in said
    assert inbox(app) == ["fine.mp4"]
    assert sum("/api/inbox/upload" in p for p in page.posts) == 1               # only the good one was sent


def test_a_refused_or_interrupted_upload_says_why_and_the_next_one_still_goes(open_page, app):
    page = open_page()
    fail_with(page, "**/api/inbox/upload?name=first.mp4", status=413, detail="not enough free disk space")
    page.route("**/api/inbox/upload?name=second.mp4", lambda route: route.abort())
    pick(page, video("first.mp4"), video("second.mp4"), video("third.mp4"))
    page.locator('#inbox [data-run="third.mp4"]').wait_for()
    said = toasts(page)
    assert "first.mp4: not enough free disk space" in said and "second.mp4: the upload was interrupted" in said
    assert inbox(app) == ["third.mp4"] and page.locator("#uploads .upload").count() == 0
    assert not any("pageerror" in p for p in page.problems)


def test_an_upload_shows_progress_and_can_be_cancelled(open_page, app):
    page = open_page()
    held = []
    page.route("**/api/inbox/upload?name=slow.mp4", lambda route: held.append(route))       # never answered
    pick(page, video("slow.mp4"), video("waiting.mp4"), video("after.mp4"))
    rows = page.locator("#uploads .upload")
    page.wait_for_function("() => document.querySelectorAll('#uploads .upload').length === 3")
    assert rows.nth(1).locator(".pct").inner_text() == "waiting"
    assert page.get_by_role("progressbar", name="upload of slow.mp4").count() == 1
    page.get_by_role("button", name="cancel upload of waiting.mp4").click()                 # one that has not started
    page.wait_for_function("() => document.querySelectorAll('#uploads .upload').length === 2")
    page.get_by_role("button", name="cancel upload of slow.mp4").focus()                    # the one under way, by keyboard
    page.keyboard.press("Enter")
    page.locator('#inbox [data-run="after.mp4"]').wait_for()
    assert "cancelled: slow.mp4" in toasts(page) and "cancelled: waiting.mp4" in toasts(page)
    assert inbox(app) == ["after.mp4"] and page.locator(".toast.error").count() == 0        # cancelling is not an error
    page.expect_problems = True                                                             # the aborted request is logged


def test_a_hostile_file_name_is_shown_literally(open_page, app):
    page = open_page()
    held = []
    page.route("**/api/inbox/upload**", lambda route: held.append(route))
    pick(page, video(f"{XSS}.mp4"))
    page.locator("#uploads .upload").wait_for()
    assert "<img src=x" in page.locator("#uploads .name").inner_text()
    assert page.evaluate("window.__xss") is None and page.locator("#uploads img").count() == 0
    page.get_by_role("button", name=re.compile("cancel upload")).click()
    page.expect_problems = True


def test_a_video_sent_from_another_device_appears_here(open_page, app):
    page = open_page(mock_ws=True)
    (app.home / "Inbox" / "from the phone.mov").write_bytes(b"x")
    page.ws_send({"type": "inbox"})
    page.locator('#inbox [data-run="from the phone.mov"]').wait_for(timeout=3000)           # sooner than the 5 s poll


def test_the_reel_under_review_downloads_as_a_file_named_after_its_title(open_page, app):
    page = open_page()
    link = page.get_by_role("link", name=re.compile("DOWNLOAD"))
    with page.expect_download() as dl:
        link.click()
    assert dl.value.suggested_filename == "Demo Ready reel.mp4"
    saved = dl.value.path().read_bytes()
    assert saved == (app.home / "Projects" / SLUG / "render" / f"{SLUG}.mp4").read_bytes()
    assert page.locator("#reviewBody video").count() == 1                       # the page stayed where it was
    link.focus()
    with page.expect_download():
        page.keyboard.press("Enter")                                            # and by keyboard


def test_a_reel_that_is_not_rendered_offers_no_download(open_page, app):
    d = seed_project(app.home, "2026-04-02_not-yet")
    state = json.loads((d / "project.json").read_text())
    state["steps"]["render"] = {"status": "pending"}
    (d / "project.json").write_text(json.dumps(state))
    page = open_page("2026-04-02_not-yet")
    assert page.get_by_role("link", name=re.compile("DOWNLOAD")).count() == 0


def test_a_reel_on_the_calendar_downloads_from_its_dialog(open_page, app):
    page = open_page(select=None)
    page.get_by_role("link", name="POST PLANNER").click()
    page.locator(f'.pr[data-slug="{APPROVED}"]').click()
    dialog = page.get_by_role("dialog")
    dialog.wait_for()
    with page.expect_download() as dl:
        dialog.get_by_role("link", name=re.compile("DOWNLOAD")).click()
    assert dl.value.suggested_filename == "Demo keep me.mp4"
    assert dl.value.path().read_bytes() == (app.home / "Finished" / APPROVED / f"{APPROVED}.mp4").read_bytes()
    assert dialog.is_visible()


def test_upload_and_download_fit_a_phone_and_meet_the_page_rules(open_page, app):
    page = open_page(width=320, height=700)
    held = []
    page.route("**/api/inbox/upload**", lambda route: held.append(route))
    pick(page, video("a very long file name that would push the row off a narrow phone screen.mp4"))
    page.locator("#uploads .upload").wait_for()
    size = page.evaluate("({scroll: document.documentElement.scrollWidth, view: innerWidth})")
    assert size["scroll"] <= size["view"], size
    small = page.evaluate("""() => [...document.querySelectorAll('button, select, input, a[href]')]
        .filter(e => e.getClientRects().length && !e.closest('label'))
        .map(e => [e.id || e.className || e.tagName, e.getBoundingClientRect()])
        .filter(([, r]) => r.width < 24 || r.height < 24).map(([n, r]) => `${n} ${r.width}x${r.height}`)""")
    assert small == []
    snapshot = page.locator("body").aria_snapshot()
    unnamed = [line.strip() for line in snapshot.splitlines()
               if re.fullmatch(r"\s*- (button|textbox|combobox|checkbox|radio|link|dialog|img|progressbar)(\s\[.*\])?:?", line)]
    assert unnamed == [], snapshot
    page.get_by_role("button", name=re.compile("cancel upload")).click()
    page.expect_problems = True
