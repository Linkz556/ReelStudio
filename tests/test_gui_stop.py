"""The STOP button in a real (headless) browser against the real server, with a real job: an
hour of footage whose Ingest step keeps ffmpeg busy for minutes, and a second video waiting
behind it. Nothing is faked - the test clicks what a person clicks, and then looks at the
project files and at the process list.

Run just these:  pytest -m browser"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

from tests.conftest import make_video, needs_ffmpeg
from tests.test_gui import _chromium
from tests.test_launcher import Install

pytestmark = [pytest.mark.browser, needs_ffmpeg]
LONG, SHORT = "long take.mp4", "short take.mp4"


def long_video(path: Path) -> Path:
    """An hour at one frame a second: made in a few seconds, but Ingest turns it into 108 000
    frames - far longer than this test runs."""
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=1280x720:rate=1:duration=3600",
                    "-f", "lavfi", "-i", "anullsrc=r=8000:cl=mono", "-c:v", "libx264", "-preset", "ultrafast",
                    "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "8k", "-shortest", str(path)], check=True)
    return path


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    inst = Install(tmp_path_factory.mktemp("gui-stop") / "data")
    (inst.home / "Inbox").mkdir()
    long_video(inst.home / "Inbox" / LONG)
    make_video(inst.home / "Inbox" / SHORT, seconds=1)
    r = inst.run("start", "--no-browser")
    assert r.returncode == 0, r.stderr
    pw, browser = _chromium()
    try:
        ctx = browser.new_context(viewport={"width": 1500, "height": 950})
        ctx.route("**/*", lambda route: route.continue_() if route.request.url.startswith(inst.url) else route.abort())
        inst.page = page = ctx.new_page()
        page.problems, page.stops = [], []
        page.on("pageerror", lambda e: page.problems.append(f"pageerror: {e}"))
        page.on("console", lambda m: page.problems.append(f"console: {m.text}") if m.type == "error" else None)
        page.on("request", lambda q: page.stops.append(q.url[len(inst.url):])
                if q.method == "POST" and q.url.endswith("/stop") else None)
        page.goto(inst.url)
        page.wait_for_selector("#pipeline .step")
        yield inst
    finally:
        browser.close()
        pw.stop()
        inst.run("stop")


def row(page, title: str):
    return page.locator("#recordings li").filter(has_text=title)


def chip(page, title: str, text: str, timeout: float = 20_000):
    row(page, title).locator(f".chip:text-is('{text}')").wait_for(timeout=timeout)


def stored(app, title: str) -> dict:
    folder = next(d for d in (app.home / "Projects").iterdir() if title.replace(" ", "-") in d.name)
    return json.loads((folder / "project.json").read_text())


def ffmpegs(app) -> list[str]:
    """Command lines of running ffmpeg processes that work on this test's data folder."""
    out = []
    for d in Path("/proc").iterdir():
        if d.name.isdigit():
            try:
                cmd = (d / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
            except OSError:
                continue
            if "ffmpeg" in cmd.split(" ")[0] and str(app.home) in cmd:
                out.append(cmd)
    return out


def test_stop_a_queued_and_a_running_project_from_the_projects_list(app):
    page = app.page
    page.get_by_role("button", name=f"Run {LONG}").click()
    chip(page, "long take", "RUNNING")
    page.get_by_role("button", name=f"Run {SHORT}").click()
    chip(page, "short take", "QUEUED")
    page.wait_for_function("s => document.querySelector('#projHead')?.dataset.slug?.includes(s)", arg="short-take")

    # ---- the status and, right beside it, STOP - on both rows and nowhere else
    for title in ("long take", "short take"):
        stop, tag = row(page, title).locator("button.stop"), row(page, title).locator(".chip")
        assert stop.inner_text() == "STOP" and stop.is_enabled()
        s, c = stop.bounding_box(), tag.bounding_box()
        assert 0 <= s["x"] - (c["x"] + c["width"]) < 24, "STOP is not right beside the status"
        assert abs((s["y"] + s["height"] / 2) - (c["y"] + c["height"] / 2)) < 6, "not on the status' line"
        assert s["x"] + s["width"] <= page.locator("#recordings").bounding_box()["x"] + page.locator("#recordings").bounding_box()["width"]
    assert page.locator("#recordings button.stop").count() == 2
    if sys.platform.startswith("linux"):
        assert len(ffmpegs(app)) == 1                            # Ingest of the long take is at work

    # ---- a waiting project stops on ONE click, and the click does not select its row
    page.get_by_role("button", name="long take").first.click()
    page.wait_for_function("s => document.querySelector('#projHead')?.dataset.slug?.includes(s)", arg="long-take")
    row(page, "short take").locator("button.stop").click()
    chip(page, "short take", "STOPPED")
    assert row(page, "short take").locator("button.stop").count() == 0
    assert "long-take" in page.locator("#projHead").get_attribute("data-slug")       # still the selected one
    assert len(page.stops) == 1 and "short-take" in page.stops[0]
    st = stored(app, "short take")
    assert st["status"] == "stopped" and st["note"] == "stopped by you" and st["steps"] == {}
    assert (app.home / "Inbox" / SHORT).is_file()                # ST2: its footage was never touched
    chip(page, "long take", "RUNNING")                           # the running one is not affected

    # ---- a running project asks first: STOP -> STOP? ... and forgets the question after 3 s
    stop = row(page, "long take").locator("button.stop")
    stop.click()
    page.wait_for_function("() => [...document.querySelectorAll('#recordings button.stop')].some(b => b.textContent === 'STOP?')")
    assert "Really stop" in stop.get_attribute("aria-label")
    assert len(page.stops) == 1                                  # nothing was sent yet
    page.wait_for_function("() => [...document.querySelectorAll('#recordings button.stop')].every(b => b.textContent === 'STOP')",
                           timeout=6000)
    assert len(page.stops) == 1 and stored(app, "long take")["status"] == "running"

    # ---- ... and the second click stops it: STOPPING… until the server says STOPPED
    stop.click()
    page.wait_for_function("() => [...document.querySelectorAll('#recordings button.stop')].some(b => b.textContent === 'STOP?')")
    page.evaluate("""() => { window.__labels = [];
        new MutationObserver(() => { const b = document.querySelector('#recordings button.stop');
          if (b) window.__labels.push(b.textContent + (b.disabled ? ' (disabled)' : '')); })
          .observe(document.querySelector('#recordings'), { childList: true, subtree: true }); }""")
    stop.click()
    chip(page, "long take", "STOPPED")
    assert "STOPPING… (disabled)" in page.evaluate("window.__labels")
    assert page.locator("#recordings button.stop").count() == 0
    assert len(page.stops) == 2 and "long-take" in page.stops[1]

    st = stored(app, "long take")
    assert st["status"] == "stopped" and st["stopped_step"] == "ingest" and st["note"] == "stopped by you"
    assert st["steps"]["ingest"]["status"] == "stopped" and not st["steps"]["ingest"].get("error")
    folder = next(d for d in (app.home / "Projects").iterdir() if "long-take" in d.name)
    assert (folder / "source" / LONG).stat().st_size > 1_000_000                     # ST6: the raw footage is there
    assert not (folder / "steps" / "01_ingest" / "normalized.mp4").exists()          # the half-made output is not
    if sys.platform.startswith("linux"):
        assert ffmpegs(app) == []                                                    # ST4: ffmpeg is gone

    # ---- the selected project's own page says what happened, without the word "error"
    head = page.locator("#projHead")
    assert "stopped by you at INGEST" in head.inner_text()
    card = page.locator("#pipeline .step[data-step=ingest]")
    assert "stopped" in card.get_attribute("class") and "error" not in card.get_attribute("class")
    assert "ffmpeg failed" not in page.locator("#pipeline").inner_text()
    assert page.problems == []


def test_resume_a_stopped_project_and_stop_it_again_from_its_header(app):
    page = app.page
    head = page.locator("#projHead")
    head.get_by_role("button", name="RESUME").click()
    chip(page, "long take", "RUNNING")
    stop = head.locator("button.stop")
    stop.wait_for()
    assert stop.inner_text() == "STOP" and row(page, "long take").locator("button.stop").count() == 1
    before = len(page.stops)
    stop.click()                                                 # running: asks first, here too
    page.wait_for_function("() => document.querySelector('#projHead button.stop')?.textContent === 'STOP?'")
    assert row(page, "long take").locator("button.stop").inner_text() == "STOP?"     # one question, shown in both places
    assert len(page.stops) == before
    head.locator("button.stop").click()
    chip(page, "long take", "STOPPED")
    page.wait_for_function("() => !document.querySelector('#projHead button.stop')")
    assert len(page.stops) == before + 1
    time.sleep(0.3)
    if sys.platform.startswith("linux"):
        assert ffmpegs(app) == []
    assert stored(app, "long take")["status"] == "stopped" and page.problems == []
