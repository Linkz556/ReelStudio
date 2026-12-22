"""A step that had to do the graphics card's work on the CPU says so ON ITS CARD in the Studio
page (app/gpu.py: never silent) - checked in a real (headless) browser against the real server.

  GW1  every warning of a step is shown on that step's card, in full, as text (never as HTML),
       and stays there after the step is done; a step without warnings shows none.

Run just these:  pytest -m browser"""
from __future__ import annotations

import json
import time

import pytest

from tests.test_gui import _chromium
from tests.test_launcher import Install

pytestmark = [pytest.mark.browser]
SLUG = "2026-12-21_gpu-warned"
ENCODE = ("the reel is encoded on the CPU because the graphics card could not do it: "
          "OpenEncodeSessionEx failed: out of memory (10): (no details)")
FACES = "faces are looked for on the CPU because the graphics card gave up: <b>CUDA</b> out of memory"
DECODE = "video decoded on the CPU because the graphics card could not open a decoder: No decoder surfaces left"


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    inst = Install(tmp_path_factory.mktemp("gui-warn") / "data")
    proj = inst.home / "Projects" / SLUG
    proj.mkdir(parents=True)
    done = {"status": "done", "progress": 1.0, "started": time.time() - 60, "ended": time.time() - 30}
    (proj / "project.json").write_text(json.dumps({
        "slug": SLUG, "source_name": "take.mp4", "status": "awaiting_review", "created": time.time() - 3600,
        "selected_hook": None, "notes": [],
        "steps": {"ingest": {**done, "warnings": []}, "transcribe": dict(done),
                  "reframe": {**done, "warnings": [FACES, DECODE]}, "render": {**done, "warnings": [ENCODE]}}}), encoding="utf-8")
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


def _warnings(page, step: str) -> list[str]:
    return page.eval_on_selector_all(f"#pipeline .step[data-step='{step}'] .warnings p", "ps => ps.map(p => p.textContent)")


@pytest.mark.parametrize("width", [1500, 390])
def test_GW1_a_steps_warnings_are_on_its_card(app, width):
    ctx = app.browser.new_context(viewport={"width": width, "height": 950})
    ctx.route("**/*", lambda route: route.continue_() if route.request.url.startswith(app.url) else route.abort())
    page = ctx.new_page()
    problems = []
    page.on("pageerror", lambda e: problems.append(f"pageerror: {e}"))
    page.goto(app.url)
    page.wait_for_selector("#pipeline .step")
    page.click(f"button.proj[data-slug='{SLUG}']")
    page.wait_for_selector("#pipeline .step[data-step='render'] .warnings p")
    assert _warnings(page, "render") == [f"WARNING: {ENCODE}"]
    assert _warnings(page, "reframe") == [f"WARNING: {FACES}", f"WARNING: {DECODE}"]      # all of them, as text
    assert page.locator("#pipeline .step[data-step='reframe'] .warnings b").count() == 0  # never as HTML
    assert _warnings(page, "ingest") == [] and _warnings(page, "transcribe") == [] and _warnings(page, "cut") == []
    line = page.locator("#pipeline .step[data-step='render'] .warnings p")
    assert line.is_visible() and line.get_attribute("title") == ENCODE
    box, card = line.bounding_box(), page.locator("#pipeline .step[data-step='render']").bounding_box()
    assert box["x"] >= card["x"] - 1 and box["x"] + box["width"] <= card["x"] + card["width"] + 1, "the warning sticks out of its card"
    assert line.evaluate("e => e.scrollWidth <= e.clientWidth + 1"), "the warning is cut off"
    assert not problems, problems
