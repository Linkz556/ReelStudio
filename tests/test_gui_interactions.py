"""Every interaction in the GUI, in a real headless browser against the real server: the normal
case, failures, cancellations, double clicks, late responses, server pushes, hostile data,
keyboard use and accessibility. Written to docs/testing/frontend-test-agent.md.

Each test gets its own browser context and (where it changes data) its own project; the server
is shared. Every test fails on an unexpected script error, console error, or request to a host
other than the app's own.

Run just these:  pytest -m browser"""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import pytest

from tests.conftest import needs_ffmpeg
from tests.test_gui import SLUG, _chromium, _seed
from tests.test_launcher import Install

pytestmark = [pytest.mark.browser, needs_ffmpeg]
XSS = '<img src=x onerror="window.__xss=1">'


# ------------------------------------------------------------------ data + fixtures

def seed_project(home: Path, slug: str, **over) -> Path:
    """A copy of the ready reel under another name; `over` replaces fields of project.json."""
    src, dst = home / "Projects" / SLUG, home / "Projects" / slug
    shutil.copytree(src, dst)
    (dst / "render" / f"{SLUG}.mp4").rename(dst / "render" / f"{slug}.mp4")
    state = json.loads((dst / "project.json").read_text())
    state.update(slug=slug, title=f"Demo: {slug[11:].replace('-', ' ')}", **over)
    (dst / "project.json").write_text(json.dumps(state))
    return dst


def stored(app, slug: str) -> dict:
    return json.loads((app.home / "Projects" / slug / "project.json").read_text())


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    inst = Install(tmp_path_factory.mktemp("gui2") / "data")
    _seed(inst.home)
    (inst.home / "Inbox" / "broken take.mp4").unlink()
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
def open_page(app):
    """open_page(select=slug, mock_ws=False, width=1500, scheme='light', init=js) -> page.
    page.ws_send(event) pushes a server event when mock_ws is on."""
    contexts = []

    def make(select: str | None = SLUG, mock_ws: bool = False, width: int = 1500, height: int = 950,
             scheme: str = "light", init: str | None = None):
        ctx = app.browser.new_context(viewport={"width": width, "height": height}, color_scheme=scheme)
        contexts.append(ctx)
        page = ctx.new_page()
        page.problems, page.external, page.posts, sockets = [], [], [], []

        def gate(route):
            if route.request.url.startswith(app.url):
                return route.continue_()
            page.external.append(route.request.url)
            route.abort()
        ctx.route("**/*", gate)
        page.on("pageerror", lambda e: page.problems.append(f"pageerror: {e}"))
        page.on("console", lambda m: page.problems.append(f"console: {m.text}") if m.type == "error" else None)
        page.on("request", lambda q: page.posts.append(q.url[len(app.url):]) if q.method == "POST" else None)
        if mock_ws:
            page.route_web_socket("**/ws", lambda ws: sockets.append(ws))
            page.ws_send = lambda ev: sockets[-1].send(ev if isinstance(ev, str) else json.dumps(ev))
        if init:
            page.add_init_script(init)
        page.goto(app.url)
        page.wait_for_selector("#pipeline .step")
        if select:
            page.get_by_role("button", name=re.compile(select[11:].replace("-", " "), re.I)).first.click()
            page.wait_for_function("s => document.querySelector('#projHead')?.dataset.slug === s", arg=select)
            page.wait_for_selector("#reviewBody [data-for='%s']" % select)
        return page

    yield make
    problems = [(p.problems, p.external) for c in contexts for p in c.pages
                if (p.problems or p.external) and not getattr(p, "expect_problems", False)]
    for c in contexts:
        c.close()
    assert problems == []


def toasts(page) -> str:
    return " | ".join(page.locator(".toast").all_inner_texts())


def fail_with(page, pattern: str, status: int = 500, detail: str = "disk full"):
    page.route(pattern, lambda route: route.fulfill(status=status, content_type="application/json",
                                                    body=json.dumps({"detail": detail})))
    page.expect_problems = True          # the browser logs the failed request itself; we assert on the UI


# ------------------------------------------------------------------ failure is always visible

def test_save_caption_when_the_server_fails_says_why(open_page):
    page = open_page()
    fail_with(page, "**/caption")
    page.get_by_role("button", name="SAVE", exact=True).click()
    page.locator(".toast.error").wait_for()
    assert "disk full" in toasts(page) and "caption saved" not in toasts(page)
    assert not any("pageerror" in p for p in page.problems)          # handled, not an unhandled rejection
    assert page.get_by_role("button", name="SAVE", exact=True).is_enabled()      # usable again


def test_approve_when_the_caption_cannot_be_saved_does_not_approve(open_page, app):
    seed_project(app.home, "2026-02-01_approve-fails")
    page = open_page("2026-02-01_approve-fails")
    fail_with(page, "**/caption")
    page.get_by_role("button", name=re.compile("APPROVE")).click()
    page.locator(".toast.error").wait_for()
    assert "disk full" in toasts(page) and "approved" not in toasts(page)
    assert not any(p.endswith("/approve") for p in page.posts)
    assert stored(app, "2026-02-01_approve-fails")["status"] == "awaiting_review"


def test_think_checkbox_goes_back_when_saving_it_fails(open_page):
    page = open_page()
    fail_with(page, "**/api/settings/think", detail="settings are read-only")
    card = page.locator('.step[data-step="plot"]')
    card.get_by_role("button", name=re.compile("details")).click()
    box = card.get_by_role("checkbox", name=re.compile("THINK"))
    before = box.is_checked()
    box.click()
    page.locator(".toast.error").wait_for()
    assert "read-only" in toasts(page)
    assert box.is_checked() == before                                 # never shows a value that was not saved


def test_model_choice_goes_back_when_saving_it_fails(open_page):
    page = open_page()
    card = page.locator('.step[data-step="plot"]')
    card.get_by_role("button", name=re.compile("details")).click()
    sel = card.get_by_role("combobox")
    before = sel.input_value()
    page.evaluate("""() => { const s = document.querySelector('.step[data-step="plot"] select');
        s.insertAdjacentHTML('beforeend', '<option value="llamacpp:other">other</option>'); }""")
    fail_with(page, "**/api/settings/step", status=400, detail="unknown model")
    sel.select_option("llamacpp:other")
    page.locator(".toast.error").wait_for()
    assert "unknown model" in toasts(page) and sel.input_value() == before


def test_rerun_refused_by_the_server_shows_the_reason(open_page):
    page = open_page()
    fail_with(page, "**/rerun", status=409, detail="this project is already running or queued")
    card = page.locator('.step[data-step="captions"]')
    card.get_by_role("button", name=re.compile("details")).click()
    card.get_by_role("button", name="RE-RUN FROM HERE").click()
    page.locator(".toast.error").wait_for()
    assert "already running" in toasts(page) and "re-running" not in toasts(page)


def test_open_folder_without_a_desktop_shows_the_path(open_page):
    page = open_page()
    page.route("**/open", lambda route: route.fulfill(content_type="application/json",
               body=json.dumps({"ok": False, "path": "/data/Projects/x", "error": "no xdg-open"})))
    page.get_by_role("button", name="OPEN FOLDER").last.click()
    page.locator(".toast").wait_for()
    assert "/data/Projects/x" in toasts(page)


# ------------------------------------------------------------------ cancel means cancel

def test_reject_cancelled_in_the_prompt_does_nothing(open_page, app):
    seed_project(app.home, "2026-02-02_reject-cancel")
    page = open_page("2026-02-02_reject-cancel")
    page.once("dialog", lambda d: d.dismiss())
    page.get_by_role("button", name="REJECT", exact=True).click()
    page.wait_for_timeout(400)
    assert not any(p.endswith("/reject") for p in page.posts)
    assert stored(app, "2026-02-02_reject-cancel")["status"] == "awaiting_review"


def test_reject_with_a_note_saves_it(open_page, app):
    seed_project(app.home, "2026-02-03_reject-note")
    page = open_page("2026-02-03_reject-note")
    page.once("dialog", lambda d: d.accept("too quiet"))
    page.get_by_role("button", name="REJECT", exact=True).click()
    page.locator(".toast", has_text="rejected").wait_for()
    st = stored(app, "2026-02-03_reject-note")
    assert st["status"] == "rejected" and st["notes"] == ["too quiet"]


# ------------------------------------------------------------------ it happens once, to the right item

def test_run_all_double_clicked_queues_each_video_once(open_page, app):
    for name in ("one.mp4", "two.mp4"):
        (app.home / "Inbox" / name).write_bytes(b"not a video" * 50)
    page = open_page()
    before = {p.name for p in (app.home / "Projects").iterdir()}
    page.get_by_role("button", name=re.compile("RUN ALL")).dblclick()
    page.wait_for_function("() => document.querySelectorAll('#inbox li.empty').length === 1", timeout=30000)
    page.wait_for_timeout(500)
    made = sorted(p.name for p in (app.home / "Projects").iterdir() if p.name not in before)
    assert [m[11:] for m in made] == ["one", "two"]                   # no "one-2", "two-2"
    assert page.posts.count("/api/run") == 1                          # the second click sent nothing


def test_late_review_for_the_previous_project_never_replaces_the_current_one(open_page, app):
    seed_project(app.home, "2026-02-04_slow-one")
    seed_project(app.home, "2026-02-05_fast-one")
    slow = """const f = window.fetch; window.fetch = (u, o) =>
        String(u).includes('slow-one/file') ? new Promise(r => setTimeout(() => r(f(u, o)), 900)) : f(u, o);"""
    page = open_page(select=None, init=slow)
    page.get_by_role("button", name=re.compile("slow one", re.I)).click()
    page.get_by_role("button", name=re.compile("fast one", re.I)).click()
    page.wait_for_selector("#reviewBody [data-for='2026-02-05_fast-one']")
    page.wait_for_timeout(1500)                                       # the slow answer has arrived by now
    assert "fast-one" in page.locator("#reviewBody video").get_attribute("src")
    page.once("dialog", lambda d: d.accept("note"))
    page.get_by_role("button", name="REJECT", exact=True).click()
    page.locator(".toast", has_text="rejected").wait_for()
    assert stored(app, "2026-02-05_fast-one")["status"] == "rejected"
    assert stored(app, "2026-02-04_slow-one")["status"] == "awaiting_review"


def test_unsaved_caption_survives_a_status_update_from_the_server(open_page, app):
    page = open_page(mock_ws=True)
    page.get_by_label("Caption", exact=True).fill("words I have not saved yet")
    state = stored(app, SLUG)
    page.ws_send({"type": "project", "slug": SLUG, "state": {**state, "status": "running", "current_step": "assemble"}})
    page.wait_for_function("() => document.querySelector('#projHead').textContent.includes('running')")
    page.ws_send({"type": "project", "slug": SLUG, "state": {**state, "status": "rejected"}})
    page.wait_for_function("() => document.querySelector('#projHead').textContent.includes('rejected')")
    assert page.get_by_label("Caption", exact=True).input_value() == "words I have not saved yet"


def test_keyboard_focus_in_the_lists_survives_the_background_refresh(open_page):
    page = open_page()
    button = page.get_by_role("button", name=re.compile("ready reel", re.I)).first
    button.focus()
    with page.expect_response("**/api/state"):                        # the 5-second refresh
        pass
    page.wait_for_timeout(200)
    assert page.evaluate("document.activeElement.closest('#recordings') !== null")


# ------------------------------------------------------------------ what the server pushes

def test_every_server_event_updates_the_page_and_bad_ones_are_ignored(open_page, app):
    page = open_page(mock_ws=True)
    page.ws_send("this is not json")
    page.ws_send({"type": "no-such-event"})
    page.ws_send({"type": "toast", "text": "hello from the server"})
    page.locator(".toast", has_text="hello from the server").wait_for()
    page.ws_send({"type": "gpu", "used": 22000, "total": 24000})
    page.wait_for_function("() => document.querySelector('#gpu .meter.hot') !== null")
    assert "undefined" not in page.locator("#gpu").inner_text()
    page.ws_send({"type": "step", "slug": SLUG, "step": "cut",
                  "data": {"status": "error", "error": "model ran out of memory", "started": 1, "ended": 2}})
    card = page.locator('.step[data-step="cut"]')
    page.wait_for_function("() => document.querySelector('.step[data-step=\"cut\"]').classList.contains('error')")
    assert "model ran out of memory" in card.locator(".activity").inner_text()
    page.ws_send({"type": "io", "slug": SLUG, "step": "cut", "kind": "status", "text": "asking the model"})
    page.ws_send({"type": "review_ready", "slug": SLUG})
    page.locator(".toast", has_text="ready for review").wait_for()


def test_a_log_line_only_touches_its_own_log_and_a_burst_stays_fast(open_page):
    page = open_page(mock_ws=True)
    page.wait_for_selector(".cutbar")                                 # the last part of the review has arrived
    page.evaluate("""() => { window.__muts = [];
        new MutationObserver(ms => ms.forEach(m => window.__muts.push(m.target.nodeType === 3 ? 'log'
            : (m.target.className || m.target.id || m.target.tagName))))
          .observe(document.querySelector('.layout'), {childList: true, subtree: true, attributes: true, characterData: true}); }""")
    page.ws_send({"type": "log", "slug": SLUG, "step": "cut", "line": "[10:00:02] one more line"})
    page.wait_for_function("() => document.querySelector('.step[data-step=\"cut\"] .log').textContent.includes('one more line')")
    touched = set(page.evaluate("window.__muts"))
    assert touched <= {"log", "log collapsed"}, touched               # no other card, list or panel was rebuilt
    for i in range(400):
        page.ws_send({"type": "log", "slug": SLUG, "step": "cut", "line": f"line {i}"})
    page.wait_for_function("() => document.querySelector('.step[data-step=\"cut\"] .log').textContent.includes('line 399')",
                           timeout=5000)


def test_a_renamed_project_stays_selected(open_page, app):
    seed_project(app.home, "2026-02-06_before-rename")
    page = open_page("2026-02-06_before-rename", mock_ws=True)
    old, new = app.home / "Projects" / "2026-02-06_before-rename", app.home / "Projects" / "2026-02-06_after-rename"
    old.rename(new)
    (new / "render" / "2026-02-06_before-rename.mp4").rename(new / "render" / "2026-02-06_after-rename.mp4")
    state = json.loads((new / "project.json").read_text())
    (new / "project.json").write_text(json.dumps({**state, "slug": new.name, "title": "Demo: after rename"}))
    page.ws_send({"type": "renamed", "old": old.name, "new": new.name, "title": "after rename"})
    page.wait_for_selector(f"#reviewBody [data-for='{new.name}']")
    assert "AFTER RENAME" in page.locator("#projHead h1").inner_text().upper()


# ------------------------------------------------------------------ data at the edges

def test_hostile_text_is_shown_literally_and_runs_no_script(open_page, app):
    d = seed_project(app.home, "2026-02-07_hostile", source_name=XSS)
    state = json.loads((d / "project.json").read_text())
    state["title"] = f"Evil: {XSS}"
    state["steps"]["cut"].update(error=XSS, artifacts=[{"path": "steps/05_cut/cuts.json", "label": XSS},
                                                       {"path": 'steps/05_cut/x".png', "label": XSS}])
    (d / "project.json").write_text(json.dumps(state))
    (d / "caption.md").write_text(f"</textarea>{XSS}")
    (d / "steps/05_cut/log.txt").write_text(XSS + "\n")
    (d / "steps/05_cut/cuts.json").write_text(json.dumps({"source_duration": 20.0, "kept_duration": 12.0, "removed": [
        {"start": 2.0, "end": 4.0, "kind": 'content" onmouseover="window.__xss=2" x="', "reason": XSS, "text": XSS}]}))
    try:
        (app.home / "Inbox" / "<img src=x onerror=window.__xss=4>.mp4").write_bytes(b"x")
    except OSError:
        pass                                                          # Windows does not allow < > in file names
    try:
        page = open_page(select=None, mock_ws=True)
        page.expect_problems = True                                   # the hostile image path 404s
        page.locator('#recordings [data-slug="2026-02-07_hostile"]').click()
        page.wait_for_selector("#reviewBody [data-for='2026-02-07_hostile']")
        page.locator(".cutbar span").first.hover(force=True)
        page.ws_send({"type": "toast", "text": XSS})
        page.ws_send({"type": "renamed", "old": "x", "new": "y", "title": XSS})
        page.ws_send({"type": "io", "slug": "2026-02-07_hostile", "step": "cut", "kind": "status", "text": XSS})
        page.locator('.step[data-step="cut"]').get_by_role("button", name=re.compile("details")).click()
        page.locator('.step[data-step="cut"]').get_by_role("button", name=re.compile("LIVE")).click()
        page.wait_for_timeout(600)
        assert page.evaluate("window.__xss") is None
        assert page.locator("#reviewBody img[src='x'], #recordings img, #inbox img, #projHead img").count() == 0
        assert "<img src=x" in page.locator("#projHead").inner_text()             # shown as text
        assert page.get_by_label("Caption", exact=True).input_value().startswith("</textarea>")
        assert not any("pageerror" in p for p in page.problems)
    finally:
        for f in (app.home / "Inbox").iterdir():
            f.unlink()


def test_review_of_a_project_that_has_not_been_cut_yet_is_usable(open_page, app):
    d = seed_project(app.home, "2026-02-08_fresh", status="error")
    state = json.loads((d / "project.json").read_text())
    state["steps"] = {"ingest": {"status": "error", "error": "cannot read take.mp4", "started": 1, "ended": 2}}
    (d / "project.json").write_text(json.dumps(state))
    shutil.rmtree(d / "render")
    page = open_page("2026-02-08_fresh")
    page.expect_problems = True                                       # cuts.json is 404 by design
    assert "no plots yet — it failed at INGEST: cannot read take.mp4" in page.locator("#reviewBody").inner_text()
    assert page.get_by_role("button", name=re.compile("APPROVE")).count() == 0            # there is nothing to approve
    assert page.get_by_role("button", name="REJECT", exact=True).is_enabled()
    assert not any("pageerror" in p for p in page.problems)


@pytest.mark.parametrize("cuts", ['{"source_duration": 20}', '{"removed": "nope"}', "[1, 2]", "{ not json",
                                  '{"source_duration": "x", "kept_duration": null, "removed": [{"start": "a"}]}'])
def test_a_hand_edited_cuts_file_that_is_wrong_does_not_break_the_review(open_page, app, cuts):
    d = seed_project(app.home, "2026-02-09_bad-cuts")
    try:
        (d / "steps/05_cut/cuts.json").write_text(cuts)
        page = open_page("2026-02-09_bad-cuts")
        assert page.get_by_role("button", name=re.compile("APPROVE")).is_enabled()
        assert page.get_by_label("Caption", exact=True).input_value() == "First caption"
        page.locator("#rvCuts", has_text="cuts.json could not be read").wait_for()        # says what it could not show
    finally:
        shutil.rmtree(d)


@pytest.mark.parametrize("stored_value", ["{ broken", "5", '{"a": 1}', "null", '["cut", "no-such-step"]'])
def test_corrupt_fold_preferences_are_ignored(open_page, stored_value):
    page = open_page(init=f"localStorage.setItem('reelstudio.open', {json.dumps(stored_value)})")
    from app.pipeline import STEPS
    assert page.locator("#pipeline .step").count() == len(STEPS)
    page.get_by_role("button", name=re.compile("EXPAND ALL|COLLAPSE ALL")).click()
    page.get_by_role("button", name=re.compile("EXPAND ALL|COLLAPSE ALL")).click()


def test_fold_state_is_remembered_after_a_reload(open_page):
    page = open_page()
    card = page.locator('.step[data-step="captions"]')
    card.get_by_role("button", name=re.compile("details")).click()
    assert card.get_by_role("button", name=re.compile("details")).get_attribute("aria-expanded") == "true"
    page.reload()
    page.wait_for_selector("#pipeline .step")
    assert "folded" not in page.locator('.step[data-step="captions"]').get_attribute("class")


# ------------------------------------------------------------------ keyboard and accessibility (WCAG 2.2 AA)

def test_a_project_can_be_chosen_with_the_keyboard_alone(open_page, app):
    seed_project(app.home, "2026-02-10_keyboard-pick")
    page = open_page()
    page.get_by_role("button", name=re.compile("keyboard pick", re.I)).focus()
    page.keyboard.press("Enter")
    page.wait_for_selector("#reviewBody [data-for='2026-02-10_keyboard-pick']")
    assert page.get_by_role("button", name=re.compile("keyboard pick", re.I)).get_attribute("aria-current") == "true"


def test_live_dialog_takes_focus_keeps_it_and_gives_it_back(open_page):
    page = open_page()
    opener = page.locator('.step[data-step="cut"]').get_by_role("button", name=re.compile(r"\bCUT\b"))
    opener.focus()
    page.keyboard.press("Enter")
    dialog = page.get_by_role("dialog", name=re.compile("LIVE"))
    dialog.wait_for()
    assert page.evaluate("document.activeElement.closest('#live') !== null")
    for _ in range(6):
        page.keyboard.press("Tab")
        assert page.evaluate("document.activeElement.closest('.layout, .topbar') === null")   # the page behind is out of reach
    page.keyboard.press("Escape")
    dialog.wait_for(state="hidden")
    assert page.evaluate("document.activeElement.classList.contains('step-title')")   # back on the opener


def test_live_dialog_closes_by_button_and_by_clicking_outside(open_page):
    page = open_page()
    live = page.locator('.step[data-step="cut"]').get_by_role("button", name=re.compile(r"\bCUT\b"))
    live.click()
    page.get_by_role("dialog").get_by_role("button", name="close").click()
    page.get_by_role("dialog").wait_for(state="hidden")
    live.click()
    page.mouse.click(5, 5)
    page.get_by_role("dialog").wait_for(state="hidden")


def test_every_control_has_a_name_and_the_page_has_one_main_heading(open_page):
    page = open_page()
    for card in ("cut", "render"):
        page.locator(f'.step[data-step="{card}"]').get_by_role("button", name=re.compile("details")).click()
    snapshot = page.locator("body").aria_snapshot()
    unnamed = [line.strip() for line in snapshot.splitlines()
               if re.fullmatch(r"\s*- (button|textbox|combobox|checkbox|radio|link|dialog|img)(\s\[.*\])?:?", line)]
    assert unnamed == [], snapshot
    assert page.get_by_role("heading", level=1).count() == 1
    levels = page.evaluate("[...document.querySelectorAll('h1,h2,h3,h4')].map(h => +h.tagName[1])")
    assert all(b - a <= 1 for a, b in zip(levels, levels[1:])), levels          # no skipped heading level
    assert page.get_by_label("Caption", exact=True).count() == 1
    assert page.locator("[role=status]").count() >= 1                           # toasts are announced


CONTRAST = """() => {
  const lum = ([r, g, b]) => { const f = c => { c /= 255; return c <= .03928 ? c / 12.92 : ((c + .055) / 1.055) ** 2.4; };
    return .2126 * f(r) + .7152 * f(g) + .0722 * f(b); };
  const rgb = s => (s.match(/[\\d.]+/g) || []).map(Number);
  const bg = el => { for (let e = el; e; e = e.parentElement) { const cs = getComputedStyle(e), c = rgb(cs.backgroundColor);
      if (e !== document.body && cs.backgroundImage !== 'none') return null;        // patterned: not measurable
      if (c.length === 3 || c[3] > 0) return c; } return [255, 255, 255]; };
  const bad = [];
  for (const el of document.querySelectorAll('body *')) {
    if (![...el.childNodes].some(n => n.nodeType === 3 && n.textContent.trim())) continue;
    const cs = getComputedStyle(el), r = el.getBoundingClientRect();
    if (!r.width || cs.visibility === 'hidden' || el.disabled || el.closest('[disabled]')) continue;
    const b = bg(el); if (!b) continue;
    const [l1, l2] = [lum(rgb(cs.color)), lum(b)].sort((x, y) => y - x), ratio = (l1 + .05) / (l2 + .05);
    const px = parseFloat(cs.fontSize), large = px >= 24 || (px >= 18.66 && +cs.fontWeight >= 700);
    if (ratio < (large ? 3 : 4.5)) bad.push(`${el.tagName}.${el.className} "${el.textContent.trim().slice(0, 20)}" ${ratio.toFixed(2)}`);
  }
  return bad;
}"""


@pytest.mark.parametrize("scheme", ["light", "dark"])
def test_text_contrast_meets_wcag_aa(open_page, scheme):
    page = open_page(scheme=scheme, mock_ws=True)
    page.locator('.step[data-step="cut"]').get_by_role("button", name=re.compile("details")).click()
    page.ws_send({"type": "step", "slug": SLUG, "step": "motion",
                  "data": {"status": "running", "progress": .3, "started": 1, "activity": "working"}})
    page.ws_send({"type": "toast", "text": "a message"})
    page.locator(".toast").wait_for()
    page.locator("#doctor").wait_for()                                # the setup banner is part of the page
    assert page.evaluate(CONTRAST) == []


def test_page_reflows_at_320px_without_sideways_scrolling(open_page):
    page = open_page(width=320, height=700)
    page.locator("#doctor").wait_for()
    for card in ("cut", "render"):
        page.locator(f'.step[data-step="{card}"]').get_by_role("button", name=re.compile("details")).click()
    size = page.evaluate("({scroll: document.documentElement.scrollWidth, view: innerWidth})")
    assert size["scroll"] <= size["view"], size


def test_pointer_targets_are_at_least_24px(open_page):
    page = open_page()
    page.locator('.step[data-step="cut"]').get_by_role("button", name=re.compile("details")).click()
    page.locator('.step[data-step="cut"]').get_by_role("button", name=re.compile("LIVE")).click()
    page.locator("#doctor").wait_for()
    small = page.evaluate("""() => [...document.querySelectorAll('button, select, input, a[href]')]
        .filter(e => e.getClientRects().length && !e.closest('label'))
        .map(e => [e.className || e.tagName, e.getBoundingClientRect()])
        .filter(([, r]) => r.width < 24 || r.height < 24).map(([n, r]) => `${n} ${r.width}x${r.height}`)""")
    assert small == []


# ------------------------------------------------------------------ the page is self-contained and locked down

def test_page_needs_no_other_host_and_violates_no_content_policy(open_page):
    page = open_page()
    page.locator('.step[data-step="cut"]').get_by_role("button", name=re.compile(r"\bCUT\b")).click()
    page.wait_for_timeout(300)
    assert page.external == [] and page.problems == []               # no CDN, no CSP violation, no error


def test_another_site_cannot_read_the_live_stream_or_press_buttons(app):
    port = app.url.rsplit(":", 1)[1]
    ctx = app.browser.new_context()
    page = ctx.new_page()
    page.goto(f"http://localhost:{port}/icon.svg")        # same server, but a different origin than 127.0.0.1
    ws = page.evaluate("""u => new Promise(r => { const w = new WebSocket(u);
        w.onopen = () => r('open'); w.onerror = () => r('refused'); setTimeout(() => r('timeout'), 4000); })""",
                       f"ws://127.0.0.1:{port}/ws")
    before = stored(app, SLUG)["status"]
    page.evaluate("""u => fetch(u, {method: 'POST', mode: 'no-cors'}).catch(() => 0)""",
                  f"{app.url}/api/projects/{SLUG}/approve")
    page.wait_for_timeout(300)
    ctx.close()
    assert ws == "refused"
    assert stored(app, SLUG)["status"] == before == "awaiting_review"


# ------------------------------------------------------------------ why a project stopped

def test_a_project_that_stopped_says_why(open_page, app):
    seed_project(app.home, "2026-03-01_stopped", status="error", note="settings.local.json is not valid JSON <b>x</b>")
    page = open_page("2026-03-01_stopped")
    why = page.locator("#projHead .why")
    assert "settings.local.json is not valid JSON <b>x</b>" in why.inner_text()      # shown, and as text
    assert why.locator("b").count() == 0
    ready = open_page(SLUG)
    assert ready.locator("#projHead .why").count() == 0                              # only when it stopped


def test_a_damaged_project_is_listed_explained_and_left_alone(open_page, app):
    folder = seed_project(app.home, "2026-03-02_damaged")
    (folder / "project.json").write_text("{ half a file")
    page = open_page("2026-03-02_damaged")
    page.expect_problems = True                                      # the 409 below is the point
    assert "project.json is damaged" in page.locator("#projHead .why").inner_text()
    assert "is damaged" in page.locator("#reviewBody").inner_text()                  # where its clips would be, too
    assert page.locator("#approve, #reject").count() == 0
    page.locator("#reviewBody").get_by_role("button", name="TRY AGAIN").click()
    page.locator(".toast.error", has_text="damaged").wait_for()
    assert (folder / "project.json").read_text() == "{ half a file"
