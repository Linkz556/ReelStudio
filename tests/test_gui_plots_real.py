"""Plots in a real browser against the REAL server and real project folders: what the page shows
and does with a planned clip, down to the files on disk. The clip and its reels are written here the
way the pipeline leaves them (steps/05_plot/plots.json, one project per rendered plot); every state
of the page itself is in test_gui_plots.py.

Run just these:  pytest -m browser tests/test_gui_plots_real.py"""
from __future__ import annotations

import json
import re

import pytest

from tests.conftest import make_video, needs_ffmpeg
from tests.fakes import fake_transcript
from tests.test_gui import _chromium, _seed
from tests.test_launcher import Install

pytestmark = [pytest.mark.browser, needs_ffmpeg]
REC, CLIP, OTHER = "2026-12-22-long-take", "2026-12-22_local-models", "2026-12-22_second-topic"
CREATED = 1_797_967_298.0


def done(names) -> dict:
    return {n: {"status": "done", "progress": 1, "started": 100.0, "ended": 110.0, "artifacts": []} for n in names}


def write(folder, state, **files):
    folder.mkdir(parents=True)
    (folder / "project.json").write_text(json.dumps({"slug": folder.name, "source_name": "long take.mp4", "created": CREATED,
                                                     "updated": CREATED, "notes": [], **state}))
    for name, text in files.items():
        (folder / name.replace("__", ".")).write_text(text)


def plot(id, title, goal, hook, end_id, weak=False) -> dict:
    return {"id": id, "title": title, "goal": goal, "why": "clear", "hook": {"kind": "claim", "text": hook, "seconds": 2.5, "mode": "front", "seg": 0},
            "middle": [{"point": "check the memory", "ids": [1]}], "ending": {"ids": [end_id]}, "body": [0, 1, 2, 3], "seconds": 50.0, "cta_ids": [],
            "weak": weak, "weak_reason": "it stops half way" if weak else None, "suggested_line": "And now it runs." if weak else None}


def seed(home):
    from app.pipeline import STEP_NAMES
    at, projects = {n: f"{i + 1:02d}_{n}" for i, n in enumerate(STEP_NAMES)}, home / "Projects"
    shared, own = STEP_NAMES[:STEP_NAMES.index("cut")], STEP_NAMES[STEP_NAMES.index("cut"):]
    write(projects / REC, {"title": None, "status": "split", "kind": "source", "steps": done(["ingest", "transcribe", "split"])})
    split = projects / REC / "steps" / at["split"]
    split.mkdir(parents=True)
    split.joinpath("split.json").write_text(json.dumps({"split": True, "duration": 600.0, "auto": [0, 1], "clips": [
        {"index": i, "title": t, "topic": "", "reason": "stands alone", "score": 8, "raw": 60.0, "ids": [0], "pieces": [[10.0 + i, 70.0 + i]], "slug": s}
        for i, (t, s) in enumerate([("Local models", CLIP), ("Second topic", OTHER), ("Third, not made", None)])]}))
    for i, slug in enumerate((CLIP, OTHER)):
        write(projects / slug, {"title": slug[11:].replace("-", " "), "kind": "clip", "parent": REC, "clip_index": i, "status": "plotted", "steps": done(shared)})
        for step, name, data in (("transcribe", "transcript.json", fake_transcript(50.0)),
                                 ("plot", "plots.json", {"topic": "local models", "cta": None, "plots": [
                                     plot(0, "Easier than you think", "learn", "Running models locally is easy.", 3),
                                     plot(1, "What I did first", "journey", "First I checked my card.", 2),
                                     plot(2, "Do it today", "try", "Do this today.", 1, weak=True)]})):
            d = projects / slug / "steps" / at[step]
            d.mkdir(parents=True)
            (d / name).write_text(json.dumps(data))
        for n in (1, 2):
            reel = projects / f"{slug}-plot{n}"
            write(reel, {"title": f"Plot number {n}", "kind": "reel", "plot_of": slug, "plot_id": n - 1, "status": "awaiting_review", "steps": done(own)},
                  caption__md=f"caption {n}")
            (reel / "render").mkdir()
            make_video(reel / "render" / f"{reel.name}.mp4", seconds=n)


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    inst = Install(tmp_path_factory.mktemp("gui-real") / "data")
    _seed(inst.home)
    seed(inst.home)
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


@pytest.fixture
def page(app):
    ctx = app.browser.new_context(viewport={"width": 1500, "height": 950})
    ctx.route("**/*", lambda route: route.continue_() if route.request.url.startswith(app.url) else route.abort())
    page = ctx.new_page()
    page.problems = []
    page.on("pageerror", lambda e: page.problems.append(str(e)))
    page.goto(app.url)
    page.click(f"#recordings [data-slug='{REC}']")
    page.locator(".clip.made").first.wait_for()
    yield page
    problems = page.problems
    ctx.close()
    assert problems == []


def state(app, slug) -> dict:
    return json.loads((app.home / "Projects" / slug / "project.json").read_text())


def open_clip(page, slug):
    page.click(f"#reviewBody [data-act=goto][data-slug='{slug}']")
    page.locator("#rvPlayer video").wait_for()


def pick(page, n):
    page.get_by_role("radio", name=re.compile(rf"PLOT {n}\b")).check()
    page.wait_for_function("n => document.querySelector('.plot.sel .no')?.textContent === `PLOT ${n}`", arg=n)


def test_the_recording_its_clips_and_a_clips_plots(page, app):
    assert page.locator("#recordings li").count() == 2                               # the long take and the older reel: no clip, no plot reel
    assert page.locator(".clip.made").count() == 2 and page.locator(".clip input[type=checkbox]").count() == 1
    assert "2 of 3 plots ready" in page.locator(".clip.made").first.inner_text()
    open_clip(page, CLIP)
    cards = page.locator(".plot")
    assert cards.count() == 3 and "First I checked my card." in cards.nth(1).inner_text()
    assert "THAT IS ALL YOU NEED TO GET STARTED TODAY" in cards.nth(0).inner_text().upper()           # the ending, from the transcript
    assert "NOT RENDERED" in cards.nth(2).inner_text() and "it stops half way" in cards.nth(2).inner_text()


def test_the_plot_on_the_page_is_the_one_that_is_approved_on_disk(page, app):
    open_clip(page, CLIP)
    pick(page, 2)
    page.locator("#caption").fill("words for plot two")
    page.wait_for_function("() => document.querySelector('#rvPlayer video').duration > 1.5")           # really the second video
    page.get_by_role("button", name="APPROVE PLOT 2").click()
    page.locator(".toast", has_text="plot 2 approved").wait_for()
    page.get_by_role("button", name="UNAPPROVE PLOT 2").wait_for()
    assert [d.name for d in (app.home / "Finished").iterdir() if d.is_dir()] == [f"{CLIP}-plot2"]
    assert (app.home / "Finished" / f"{CLIP}-plot2" / "caption.md").read_text() == "words for plot two"
    assert state(app, f"{CLIP}-plot2")["status"] == "approved" and state(app, f"{CLIP}-plot1")["status"] == "awaiting_review"
    assert (app.home / "Projects" / f"{CLIP}-plot1" / "caption.md").read_text() == "caption 1"
    assert state(app, CLIP)["selected_plot"] == 1
    page.reload()                                                                    # the choice is remembered
    page.click(f"#recordings [data-slug='{REC}']")
    open_clip(page, CLIP)
    assert "SHOWING PLOT 2" in page.locator("#rvShown").inner_text()
    assert page.get_by_role("button", name="PLAN NEW PLOTS").is_disabled()


def test_render_anyway_makes_the_held_plots_reel_and_the_page_follows_it(page, app):
    """The reel is really queued. Its footage is not there, so it fails: the page must say so, with a way on."""
    open_clip(page, OTHER)
    pick(page, 3)
    assert not (app.home / "Projects" / f"{OTHER}-plot3").exists()                   # looking at it made nothing
    page.locator("#rvPlayer").get_by_role("button", name="RENDER ANYWAY").click()
    page.locator(".toast", has_text="plot 3 queued").wait_for()
    page.locator("#rvPlayer", has_text="it failed at").wait_for(timeout=60_000)
    assert state(app, f"{OTHER}-plot3")["plot_id"] == 2 and state(app, f"{OTHER}-plot3")["status"] == "error"
    assert page.locator("#rvPlayer").get_by_role("button", name="TRY AGAIN").is_visible()
    pick(page, 1)                                                                    # the others are as they were
    page.locator("#rvPlayer video").wait_for()
    assert page.get_by_role("button", name="APPROVE PLOT 1").is_enabled()
