"""Recordings > clips > plots in a real (headless) browser, against a stand-in for the API that
answers exactly as docs/plots-and-pacing-plan.md ("API contract") says. No server and no pipeline:
every state a clip can be in is a few lines of data here, including those that are hard to
make on purpose (a plot that fails, one that is re-rendered while it plays).

  GP1  the left column lists recordings only; a recording shows its clips, a clip its plots, and
       there is a way back. One clip: straight to it.
  GP2  approve, reject, caption, download, Kdenlive and re-run act on the plot on the page, and say its number.
  GP3  a live update never changes which plot is shown, never restarts its video, never loses typed text.
  GP4  a weak plot says why, shows the line to record, and is rendered only when asked.
  GP5  every state (loading, error, stopped, queued, all weak, older reel) says what it is and what helps.
  GP6  usable by keyboard, on a phone, and with hostile text.

Run just these:  pytest -m browser tests/test_gui_plots.py"""
from __future__ import annotations

import json
import re
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

import pytest

from tests.conftest import make_video, needs_ffmpeg
from tests.test_gui import _chromium
from tests.test_gui_interactions import CONTRAST, XSS

pytestmark = [pytest.mark.browser, needs_ffmpeg]
STATIC = Path(__file__).resolve().parent.parent / "app" / "static"
FONTS = STATIC.parent.parent / "assets" / "fonts"
BASE = "http://127.0.0.1:1"                                  # nothing listens there: every answer is the stand-in's
SHARED = [("ingest", "Ingest", None), ("transcribe", "Transcribe", "transcribe"), ("split", "Find Clips", "llm"),
          ("reframe", "Reframe 9:16", None), ("plot", "Plot", "llm")]
OWN = [("cut", "Clip & Cut", None), ("assemble", "Assemble", None), ("overlay_plan", "Overlay Plan", "llm"),
       ("render", "Render", None), ("post_caption", "Post Caption", "llm")]
BUSY = ("running", "queued", "stopping")
URGENT = ["running", "stopping", "queued", "error", "awaiting_review", "stopped", "held", "approved", "rejected"]


# ------------------------------------------------------------------ the stand-in

def steps(names, upto: str | None = None, status: str = "done") -> dict:
    """Every step in `names` done; with `upto`, that step has `status` and the ones after it have not run."""
    out = {}
    for i, (name, *_rest) in enumerate(names):
        out[name] = {"status": "done", "progress": 1, "started": 100.0 + i * 10, "ended": 108.0 + i * 10, "artifacts": []}
        if name == upto:
            out[name]["status"] = status
            break
    return out


def plan(n: int, title: str, goal: str, hook: str, ending: str, seconds: float, kind="question", **over) -> dict:
    return {"id": n - 1, "title": title, "goal": goal, "why": "It opens on a doubt people have and settles it.",
            "hook": {"kind": kind, "text": hook, "seconds": 3.2},
            "middle": [{"point": "what it costs", "text": "A card with 16 GB is enough."},
                       {"point": "how it runs", "text": "One program loads the model and answers you."}],
            "ending": {"text": ending}, "cta": None, "seconds": seconds, "weak": False, "weak_reason": None,
            "suggested_line": None, "status": "awaiting_review", "reel": None, "has_video": False, "pace": None, **over}


class FakeApi:
    def __init__(self, video: bytes):
        self.video, self.projects, self.plans, self.found = video, {}, {}, {}
        self.captions, self.selected, self.posts, self.fail, self.logs, self.hold = {}, {}, [], {}, {}, []
        self.tick = 1000.0

    # ---- data
    def project(self, slug, title, status="awaiting_review", names=None, **over):
        self.tick += 1
        self.projects[slug] = {"slug": slug, "title": title, "status": status, "source_name": f"{slug[11:]}.mp4",
                               "created": 1_797_000_000.0 + len(self.projects) * 60, "updated": self.tick, "notes": [],
                               "current_step": None, "steps": steps(names or SHARED + OWN), **over}
        return self.projects[slug]

    def clip(self, slug, title, plans, **over):
        """A clip and one reel project per plot that is not held."""
        self.project(slug, title, over.pop("status", "awaiting_review"), SHARED, kind=over.pop("kind", "clip"), **over)
        self.plans[slug] = plans
        for p in plans:
            if p["status"] != "held":
                self.reel(slug, p)

    def reel(self, clip, p):
        slug = f"{clip}-plot{p['id'] + 1}"
        st = p["status"]
        done = {"running": ("assemble", "running"), "queued": ("", ""), "error": ("render", "error"), "stopped": ("overlay_plan", "stopped")}
        at = done.get(st)
        s = steps(OWN, *at) if at and at[0] else {} if at else steps(OWN)
        p.update(reel=slug, has_video=not at)
        self.project(slug, p["title"], st, None, kind="reel", plot_of=clip, plot_id=p["id"], steps=s,
                     **({"current_step": "assemble"} if st == "running" else {"stopped_step": "overlay_plan"} if st == "stopped" else {}))
        self.projects[slug].update(steps=s)
        if st == "error":
            s["render"]["error"] = "the graphics card ran out of memory"
        self.captions[slug] = f"Caption of {p['title']}"

    def set(self, slug, **over):
        self.tick += 1
        self.projects[slug].update(updated=self.tick, **over)
        p = self.projects[slug]
        for q in self.plans.get(p.get("plot_of"), []):
            if q["id"] == p.get("plot_id"):
                q.update(status=p["status"], has_video=p["steps"].get("render", {}).get("status") == "done")
        return p

    # ---- the answers
    @staticmethod
    def worst(states):
        return min(states, key=lambda s: URGENT.index(s) if s in URGENT else 99, default="queued")

    def clips_of(self, rec):
        kids = [s for s, p in self.projects.items() if p.get("parent") == rec]
        if self.projects[rec].get("kind") == "source":
            return kids
        return [rec]

    def clip_status(self, slug):
        own = self.projects[slug]["status"]
        return self.worst([p["status"] for p in self.plans.get(slug, [])] + ([own] if own in (*BUSY, "error", "stopped") else [])) \
            if self.plans.get(slug) else own

    def recordings(self):
        out = []
        for slug, p in self.projects.items():
            if p.get("plot_of") or p.get("parent"):
                continue
            kids = self.clips_of(slug)
            out.append({"slug": slug, "title": p["title"], "source_name": p["source_name"], "created": p["created"],
                        "status": self.worst([self.clip_status(k) for k in kids]) if kids else p["status"],
                        "clip_count": len(kids), "legacy": slug not in self.plans and p.get("kind") != "source"})
        return {"recordings": out[::-1]}

    def recording(self, slug):
        clips = []
        for k in self.clips_of(slug):
            if self.projects[k].get("no_clip"):
                continue
            ps = self.plans.get(k, [])
            clips.append({"index": len(clips), "title": self.projects[k]["title"], "topic": "", "reason": "stands alone", "score": 8.0, "raw": 71.0,
                          "pieces": [[28.1, 57.3], [152.8, 194.6]], "slug": k, "status": self.clip_status(k), "plot_count": len(ps),
                          "ready_count": sum(p["status"] == "awaiting_review" for p in ps)})
        clips += [{**c, "index": len(clips) + i} for i, c in enumerate(self.found.get(slug, []))]
        return {"slug": slug, "title": self.projects[slug]["title"], "status": "x", "duration": 741.6, "legacy": False, "clips": clips}

    def clip_plots(self, slug):
        ps = self.plans.get(slug, [])
        old = not ps and self.projects[slug].get("legacy", False)
        return {"slug": slug, "recording": self.projects[slug].get("parent") or slug, "status": self.clip_status(slug), "legacy": old,
                "selected": self.selected.get(slug), "plots": ps, **({"legacy_reel": slug} if old else {})}

    def answer(self, method, path, query, body):
        parts = [unquote(x) for x in path.strip("/").split("/")][1:]
        if method == "POST":
            self.posts.append((path, body))
        for pattern, (code, detail) in self.fail.items():
            if re.search(pattern, f"{method} {path}"):
                return code, {"detail": detail}
        match (method, parts):
            case ("GET", ["state"]):
                return 200, {"steps": [{"name": n, "title": t, "kind": k} for n, t, k in SHARED + OWN], "settings": {}, "inbox": [], "inbox_info": {},
                             "inbox_waiting": [], "upload": {}, "projects": list(self.projects.values())[::-1], "current": None, "queue": []}
            case ("GET", ["recordings"]):
                return 200, self.recordings()
            case ("GET", ["recordings", slug]) if slug in self.projects:
                return 200, self.recording(slug)
            case ("GET", ["clips", slug, "plots"]) if slug in self.projects:
                return 200, self.clip_plots(slug)
            case ("GET", ["projects", slug]) if slug in self.projects:
                return 200, {"state": self.projects[slug], "logs": self.logs.get(slug, {}), "caption": self.captions.get(slug, "")}
            case ("GET", ["projects", slug, "file"]) if query.get("path", [""])[0].endswith(".mp4"):
                return 200, self.video
            case ("GET", ["projects", slug, "io", _step]):
                return 200, {"calls": [], "activity": None}
            case ("POST", ["clips", slug, "plot"]):
                self.selected[slug] = body["plot_id"]
            case ("POST", ["clips", slug, "plots", id, "render"]):
                p = next(p for p in self.plans[slug] if p["id"] == int(id))
                if p["status"] != "held":
                    return 409, {"detail": "this plot is already rendered or queued"}
                p["status"] = "queued"
                self.reel(slug, p)
            case ("POST", ["projects", slug, "caption"]):
                self.captions[slug] = body["text"]
            case ("POST", ["projects", slug, "approve"]):
                self.set(slug, status="approved")
            case ("POST", ["projects", slug, "reject"]):
                self.set(slug, status="rejected")
            case ("POST", ["projects", slug, "stop"]):
                was = self.projects[slug]["status"]
                self.set(slug, status="stopped", stopped_step=self.projects[slug].get("current_step"), current_step=None)
                return 200, {"ok": True, "was": was, "status": "stopped"}
            case ("POST", _):
                pass
            case ("GET", ["models"]):
                return 200, {"llm": [], "transcribe": [], "image": []}
            case ("GET", ["doctor"]):
                return 200, {"checks": []}
            case ("GET", ["gpu"]):
                return 200, {"used": 9000, "total": 16000, "util": 40}
            case _:
                return 404, {"detail": "no such project"}
        return 200, {"ok": True}

    def handle(self, route):
        req = route.request
        url = urlsplit(req.url)
        if not req.url.startswith(BASE):
            return route.abort()
        if url.path.startswith("/api/"):
            if any(re.search(h, url.path) for h in self.hold):
                return None                                       # never answered: "loading"
            code, data = self.answer(req.method, url.path, parse_qs(url.query), req.post_data_json if req.post_data else None)
            if isinstance(data, bytes):
                return route.fulfill(status=200, content_type="video/mp4", body=data, headers={"accept-ranges": "none"})
            return route.fulfill(status=code, content_type="application/json", body=json.dumps(data))
        f = FONTS / url.path[7:] if url.path.startswith("/fonts/") else STATIC / (url.path.strip("/") or "index.html")
        return route.fulfill(path=f) if f.is_file() else route.fulfill(status=404, body="")


# ------------------------------------------------------------------ the workspace: one of everything

REC, ONE, OLD = "2026-12-21_vid-local-ai", "2026-12-22_introduction-to-an-ai-series", "2026-12-15_systems-and-processes"
READY, WORKING, WEAK, FAILED = "2026-12-21_privacy-first", "2026-12-21_shared-drive", "2026-12-21_tailscale", "2026-12-21_sandboxing"
CTA = "I post every single day about this, so follow along."


def three_plots():
    return [
        plan(1, "Your data never leaves the house", "learn", "Do you know where your prompts go when you press enter?",
             "So nothing you type ever leaves this machine, and that is the whole point.", 58.0, cta=CTA,
             pace={"cuts_per_10s": 1.8, "median_shot": 4.6, "seconds": 57.6}),
        plan(2, "How I stopped renting my AI", "journey", "I cancelled every AI subscription I had.",
             "Three months in, I have not gone back once.", 74.0, kind="claim", cta=CTA,
             middle=[{"point": "what I was paying", "text": "Four subscriptions, every month."}, {"point": "the first week", "text": "It was slower, and I nearly gave up."},
                     {"point": "what changed", "text": "Then I found the right model size."}]),
        plan(3, "Try it on your own card tonight", "try", "You can have this running in ten minutes.",
             "And then there is also the other thing with the drives.", 46.0, kind="result", cta=CTA, status="held", weak=True,
             note="short: only 31 s of on-topic speech", weak_reason="The hook promises a running model in ten minutes; the ending changes the subject and never shows it running.",
             suggested_line="And that's it: ten minutes, and it's answering on my own machine.")]


@pytest.fixture(scope="module")
def video(tmp_path_factory) -> bytes:
    return make_video(tmp_path_factory.mktemp("v") / "v.mp4", seconds=12, size="180x320").read_bytes()


@pytest.fixture
def api(video) -> FakeApi:
    a = FakeApi(video)
    a.project(OLD, "Systems and processes", legacy=True, kind=None)
    a.project("2026-12-16_studio-tour", None, "running", SHARED, current_step="transcribe", no_clip=True,
              steps=steps(SHARED, "transcribe", "running"))
    a.project(REC, "Local AI, start to finish", "split", SHARED, kind="source")
    a.clip(READY, "The privacy-first AI stack", three_plots(), parent=REC)
    a.clip(WORKING, "Using a shared drive for model context", [
        plan(1, "One folder, every model", "learn", "Why does every model forget what you told it?", "One folder, and they all remember.", 61),
        plan(2, "I gave my AI a shared drive", "journey", "I got tired of repeating myself.", "Now I say it once.", 52, status="running"),
        plan(3, "Give your model a memory", "try", "Your model can remember. Here is how.", "Point it at the folder and ask.", 66, status="queued")], parent=REC)
    weak = [plan(i, t, g, h, e, s, status="held", weak=True, weak_reason=w, suggested_line=l) for i, t, g, h, e, s, w, l in [
        (1, "Reach your PC from anywhere", "learn", "Can you reach your own computer from the bus?", "So yeah, that is Tailscale.", 49,
         "It names the tool but never says what you can now do.", "So now I can use my own AI from anywhere, and nobody else can."),
        (2, "Two commands and you are in", "try", "Two commands. That is all this takes.", "There is more to say about that.", 45,
         "It stops before the second command.", "Run it on both machines, and they can see each other.")]]
    a.clip(WEAK, "Remote access with Tailscale", weak, parent=REC)
    a.project(FAILED, "Sandboxing before model processing", "error", SHARED, kind="clip", parent=REC,
              steps=steps(SHARED, "plot", "error"), note="the model server is not answering")
    a.projects[FAILED]["steps"]["plot"]["error"] = "the model server is not answering at http://127.0.0.1:8080"
    a.found[REC] = [{"title": "Naming your network drives", "topic": "", "reason": "Clear, but short on substance.", "score": 5.0, "raw": 48.0,
                     "pieces": [[301.0, 349.0]], "slug": None, "status": None, "plot_count": 0, "ready_count": 0}]
    a.clip(ONE, "Introduction to an AI series", three_plots()[:2])
    return a


@pytest.fixture(scope="module")
def browser():
    pw, b = _chromium()
    yield b
    b.close()
    pw.stop()


@pytest.fixture
def open_page(browser, api):
    """open_page(rec, clip) -> the page with that recording (and clip) chosen by clicking, as a person would."""
    contexts = []

    def make(rec: str | None = REC, clip: str | None = None, width=1500, height=950, scheme="light"):
        ctx = browser.new_context(viewport={"width": width, "height": height}, color_scheme=scheme, has_touch=width < 700)
        contexts.append(ctx)
        ctx.route("**/*", api.handle)
        page = ctx.new_page()
        page.problems, sockets = [], []
        page.on("pageerror", lambda e: page.problems.append(str(e)))
        page.route_web_socket("**/ws", lambda ws: sockets.append(ws))
        page.ws_send = lambda ev: sockets[-1].send(json.dumps(ev))
        page.goto(BASE + "/")
        page.wait_for_selector("#pipeline .step")
        if rec:
            page.click(f"#recordings [data-slug='{rec}']")
            page.wait_for_function("s => document.querySelector('#recordings .sel')?.dataset.slug === s", arg=rec)
        if clip:
            page.click(f"#reviewBody [data-act=goto][data-slug='{clip}']")
            page.wait_for_selector("#rvPlayer > *")
            page.wait_for_function("() => !document.querySelector('#rvPlayer').textContent.includes('loading')")
        return page

    yield make
    problems = [p.problems for c in contexts for p in c.pages if p.problems]
    for c in contexts:
        c.close()
    assert problems == []


def push(api, page, slug, **over):
    """The project changes on the server, and the page is told over the live stream."""
    st = api.set(slug, **over)
    page.ws_send({"type": "project", "slug": slug, "state": st})


def pick(page, n: int):
    page.get_by_role("radio", name=re.compile(rf"PLOT {n}\b")).check()
    page.wait_for_function("n => document.querySelector('.plot.sel .no')?.textContent === `PLOT ${n}`", arg=n)


def caption(page):
    return page.locator("#caption")


# ------------------------------------------------------------------ GP1: recordings > clips > plots

def test_GP1_the_left_column_lists_recordings_only(open_page, api):
    page = open_page(None)
    listed = page.eval_on_selector_all("#recordings [data-slug]", "bs => bs.map(b => b.dataset.slug)")
    assert listed == [ONE, REC, "2026-12-16_studio-tour", OLD]                       # no clip, no plot reel
    row = page.locator(f"#recordings li:has([data-slug='{REC}'])")
    assert "4 CLIPS" in row.inner_text() and row.locator(".chip").inner_text() == "RUNNING"      # the most urgent of its clips
    assert page.locator(f"#recordings [data-slug='{ONE}']").inner_text().count("CLIPS") == 0


def test_GP1_a_recording_shows_its_clips_and_which_are_ready(open_page, api):
    page = open_page(REC)
    made = page.locator("#reviewBody .clip.made")
    made.first.wait_for()
    assert made.count() == 4
    text = [made.nth(i).inner_text().replace("\n", " ").upper() for i in range(4)]
    assert "AWAITING REVIEW" in text[0] and "2 OF 3 PLOTS READY" in text[0]
    assert "RUNNING" in text[1] and "1 OF 3 PLOTS READY" in text[1]
    assert "NOT RENDERED" in text[2] and "WEAK ENDINGS" in text[2] and "ERROR" in text[3]
    assert page.locator(".counts").inner_text() == "1 ready to review · 1 still working · 1 failed · 1 with weak endings, not rendered"
    assert page.locator("#reviewBody video, #caption, #approve").count() == 0          # nothing to approve on this level
    page.get_by_role("button", name="MAKE SELECTED").click()                            # the clips that were found, not made
    page.locator(".toast", has_text="tick at least one clip").wait_for()
    page.get_by_role("checkbox", name="make clip: Naming your network drives").check()
    page.get_by_role("button", name="MAKE SELECTED").click()
    page.locator(".toast", has_text="making 1 clip").wait_for()
    assert (f"/api/projects/{REC}/clips", {"indices": [4]}) in api.posts


def test_GP1_into_a_clip_and_back_again(open_page, api):
    page = open_page(REC, READY)
    assert page.locator("#projHead h1").inner_text().upper().startswith("THE PRIVACY-FIRST AI STACK")
    assert "CLIP 1 OF 4" in page.locator("#crumbs").inner_text()
    page.get_by_role("button", name="ALL CLIPS").click()
    page.locator("#reviewBody .clip.made").first.wait_for()
    assert page.locator("#projHead h1").inner_text().upper().startswith("LOCAL AI, START TO FINISH")
    page.locator(f"#reviewBody [data-open='{WORKING}'] .tags").click(position={"x": 2, "y": 2})      # anywhere on the card
    page.locator(".plot").first.wait_for()
    page.click(f"#recordings [data-slug='{REC}']")                                        # the open recording: also the way back
    page.locator("#reviewBody .clip.made").first.wait_for()


def test_GP1_a_recording_with_one_clip_opens_on_its_plots(open_page, api):
    page = open_page(ONE)
    page.locator(".plot").first.wait_for()
    assert page.locator(".plot").count() == 2 and page.locator("#rvPlayer video").count() == 1
    assert page.locator("#crumbs").is_hidden() and page.locator(".cliplist").count() == 0      # no list of one


def test_GP1_topics_found_while_the_page_is_open_become_the_clip_list(open_page, api):
    page = open_page("2026-12-16_studio-tour")
    page.locator("#reviewBody", has_text="working on TRANSCRIBE").wait_for()
    for i in (1, 2):
        api.clip(f"2026-12-16_topic-{i}", f"Topic {i}", three_plots()[:1], parent="2026-12-16_studio-tour")
    push(api, page, "2026-12-16_studio-tour", status="split", kind="source", current_step=None)
    page.wait_for_function("() => document.querySelectorAll('.clip.made').length === 2")


# ------------------------------------------------------------------ GP2: everything acts on the plot on the page

def test_GP2_switching_shows_the_other_plots_own_video_caption_and_steps(open_page, api):
    api.logs[f"{READY}-plot2"] = {"cut": "cut log of plot two\n"}
    page = open_page(REC, READY)
    assert "SHOWING PLOT 1" in page.locator("#rvShown").inner_text()
    pick(page, 2)
    slug = f"{READY}-plot2"
    assert "SHOWING PLOT 2" in page.locator("#rvShown").inner_text() and "How I stopped" in page.locator("#rvShown").inner_text()
    assert slug in page.locator("#rvPlayer video").get_attribute("src")
    assert caption(page).input_value() == "Caption of How I stopped renting my AI"
    assert "PLOT 2 ONLY" in page.locator("#partPlot").inner_text() and "SHARED BY ALL 3 PLOTS" in page.locator("#partShared").inner_text()
    assert "cut log of plot two" in page.locator(".step[data-step=cut] .log").text_content()
    page.wait_for_function("() => true")
    assert (f"/api/clips/{READY}/plot", {"plot_id": 1}) in api.posts                 # remembered ...
    assert not any("render" in p or "rerun" in p for p, _ in api.posts)               # ... and nothing is made again


def test_GP2_every_button_names_the_plot_and_acts_on_it(open_page, api):
    page = open_page(REC, READY)
    pick(page, 2)
    slug = f"{READY}-plot2"
    assert page.locator("#download").get_attribute("href") == f"/api/projects/{slug}/download"
    page.get_by_role("button", name="OPEN PLOT 2 IN KDENLIVE").click()
    page.locator("#openFolder").click()
    caption(page).fill("two")
    page.get_by_role("button", name="SAVE", exact=True).click()
    page.locator(".toast", has_text="plot 2 caption saved").wait_for()
    page.once("dialog", lambda d: (api.posts.append(("asked", d.message)), d.accept("too fast"))[1])
    page.get_by_role("button", name="REJECT PLOT 2").click()
    page.locator(".toast", has_text="plot 2 rejected").wait_for()
    page.get_by_role("button", name="APPROVE PLOT 2").click()
    page.locator(".toast", has_text="plot 2 approved").wait_for()
    assert any(p == "asked" and "plot 2" in m for p, m in api.posts)
    acted = [p for p, _ in api.posts if p.startswith("/api/projects/")]
    assert len(acted) == 7 and all(p.startswith(f"/api/projects/{slug}/") for p in acted), acted
    assert api.projects[slug]["status"] == "approved" and api.projects[f"{READY}-plot1"]["status"] == "awaiting_review"
    assert api.captions[f"{READY}-plot1"] == "Caption of Your data never leaves the house"


def test_GP2_a_second_approval_in_one_clip_asks_first(open_page, api):
    api.set(f"{READY}-plot1", status="approved")
    page = open_page(REC, READY)
    pick(page, 2)
    asked = []
    page.once("dialog", lambda d: (asked.append(d.message), d.dismiss()))
    page.get_by_role("button", name="APPROVE PLOT 2").click()
    page.wait_for_timeout(200)
    assert "Plot 1 of this clip is already approved" in asked[0]
    assert api.projects[f"{READY}-plot2"]["status"] == "awaiting_review"
    assert page.get_by_role("button", name="PLAN NEW PLOTS").is_disabled()              # it would replace an approved reel


def test_GP2_a_step_is_re_run_where_it_belongs(open_page, api):
    page = open_page(REC, READY)
    pick(page, 2)
    page.get_by_role("button", name=re.compile("EXPAND ALL|COLLAPSE ALL")).click()
    for step in ("plot", "assemble"):
        page.locator(f".step[data-step={step}]").get_by_role("button", name="RE-RUN FROM HERE").click()
        page.locator(".toast", has_text=f"re-running from {step.title()}").wait_for()
    assert (f"/api/projects/{READY}/rerun", {"step": "plot"}) in api.posts                # shared: the clip
    assert (f"/api/projects/{READY}-plot2/rerun", {"step": "assemble"}) in api.posts      # its own: the plot's reel
    pick(page, 3)                                                                         # not rendered: it has no steps to run again
    assert page.locator(".step[data-step=assemble] .rerun").is_disabled()


def test_GP2_a_slow_answer_never_puts_two_plots_on_the_page(open_page, api):
    page = open_page(REC, READY)
    page.wait_for_timeout(200)
    api.hold.append(f"projects/{READY}-plot2$")                                          # its details never come (they are cached)
    pick(page, 2)
    pick(page, 1)
    pick(page, 2)
    for part, what in (("#rvPlayer video", "src"), ("#approve", "data-slug"), ("#reject", "data-slug"), ("#download", "href"), ("#caption", "data-slug")):
        assert f"{READY}-plot2" in page.locator(part).get_attribute(what), part


def test_GP2_the_number_is_the_reels_own_whatever_the_order(open_page, api):
    api.plans[READY].reverse()
    page = open_page(REC, READY)
    pick(page, 2)
    assert f"{READY}-plot2" in page.locator("#rvPlayer video").get_attribute("src")
    assert page.locator("#approve").get_attribute("data-slug") == f"{READY}-plot2"


# ------------------------------------------------------------------ GP3: live updates leave the user's work alone

def test_GP3_a_playing_video_is_not_restarted_by_other_events(open_page, api):
    page = open_page(REC, WORKING)
    page.evaluate("""async () => { const v = document.querySelector('#rvPlayer video'); v.muted = true; window.__v = v; window.__starts = 0;
        v.addEventListener('loadstart', () => window.__starts++); await v.play(); }""")
    page.wait_for_function("() => window.__v.currentTime > 0.3")
    push(api, page, f"{WORKING}-plot2", status="awaiting_review", current_step=None, steps=steps(OWN))      # a sibling is finished
    push(api, page, f"{WORKING}-plot3", status="running", current_step="cut")
    page.ws_send({"type": "review_ready", "slug": f"{WORKING}-plot2"})
    page.wait_for_function("() => document.querySelectorAll('.plot')[1].textContent.includes('AWAITING REVIEW')")
    push(api, page, f"{WORKING}-plot1", notes=["seen"])                                  # even its own project
    push(api, page, f"{WORKING}-plot1", status="rejected")
    page.wait_for_function("() => document.querySelectorAll('.plot')[0].textContent.includes('REJECTED')")
    page.wait_for_timeout(5500)                                                          # and the background refresh
    assert page.evaluate("() => [document.querySelector('#rvPlayer video') === window.__v, window.__v.paused, window.__starts, window.__v.currentTime > 4]") \
        == [True, False, 0, True]


def test_GP3_a_plot_that_becomes_ready_does_not_take_over_the_page(open_page, api):
    page = open_page(REC, WORKING)
    pick(page, 2)
    push(api, page, f"{WORKING}-plot3", status="awaiting_review", current_step=None, steps=steps(OWN))
    api.selected[WORKING] = 2                                                            # chosen on another device
    page.wait_for_function("() => document.querySelectorAll('.plot')[2].textContent.includes('AWAITING REVIEW')")
    assert "SHOWING PLOT 2" in page.locator("#rvShown").inner_text()
    push(api, page, f"{WORKING}-plot2", status="awaiting_review", current_step=None, steps=steps(OWN))
    page.locator("#rvPlayer video").wait_for()                                           # its own video appears by itself
    assert f"{WORKING}-plot2" in page.locator("#rvPlayer video").get_attribute("src")


def test_GP3_the_clip_opens_on_the_plot_chosen_last_time(open_page, api):
    api.selected[READY] = 1
    page = open_page(REC, READY)
    assert "SHOWING PLOT 2" in page.locator("#rvShown").inner_text()


def test_GP3_typed_caption_text_survives_updates_and_switching(open_page, api):
    page = open_page(REC, READY)
    caption(page).fill("mine, for plot one")
    assert page.locator("#captionDraft").is_visible()
    push(api, page, f"{READY}-plot1", status="rejected")
    page.wait_for_function("() => document.querySelector('.plot').textContent.includes('REJECTED')")
    assert caption(page).input_value() == "mine, for plot one"
    pick(page, 2)
    assert caption(page).input_value() == "Caption of How I stopped renting my AI" and page.locator("#captionDraft").is_hidden()
    caption(page).fill("mine, for plot two")
    pick(page, 3)                                                                        # no video, no caption box
    assert caption(page).is_hidden()
    page.get_by_role("button", name="ALL CLIPS").click()                                 # away from the clip and back
    page.click(f"#reviewBody [data-act=goto][data-slug='{READY}']")
    page.locator(".plot").first.wait_for()
    assert page.locator(".plot", has_text="CAPTION NOT SAVED").count() == 2
    pick(page, 1)
    assert caption(page).input_value() == "mine, for plot one"
    page.get_by_role("button", name="APPROVE PLOT 1").click()
    page.locator(".toast", has_text="plot 1 approved").wait_for()
    assert api.captions[f"{READY}-plot1"] == "mine, for plot one"                        # approving saves what is on the page
    assert api.captions[f"{READY}-plot2"] == "Caption of How I stopped renting my AI"    # and nothing else
    pick(page, 2)
    assert caption(page).input_value() == "mine, for plot two"


def test_GP3_a_caption_that_could_not_be_saved_stays_a_draft(open_page, api):
    page = open_page(REC, READY)
    api.fail["POST .*/caption"] = (500, "disk full")
    caption(page).fill("keep me")
    page.get_by_role("button", name="APPROVE PLOT 1").click()
    page.locator(".toast.error", has_text="disk full").wait_for()
    assert page.locator("#captionDraft").is_visible() and api.projects[f"{READY}-plot1"]["status"] == "awaiting_review"
    pick(page, 2)
    pick(page, 1)
    assert caption(page).input_value() == "keep me"


def test_GP3_a_draft_does_not_move_to_a_new_plot_under_the_same_name(open_page, api):
    page = open_page(REC, READY)
    caption(page).fill("about the old plot")
    slug = f"{READY}-plot1"
    api.captions[slug] = "caption of the new plot"
    push(api, page, slug, created=api.projects[slug]["created"] + 500)                   # planned again: the folder name is used again
    page.wait_for_function("() => document.querySelector('#caption').value === 'caption of the new plot'")


def test_GP3_typing_and_focus_survive_a_live_update(open_page, api):
    page = open_page(REC, READY)
    caption(page).focus()
    page.keyboard.type("abc")
    push(api, page, f"{READY}-plot2", status="rejected")
    page.wait_for_function("() => document.querySelectorAll('.plot')[1].textContent.includes('REJECTED')")
    page.keyboard.type("def")
    assert "abcdef" in caption(page).input_value()
    page.locator(".plot summary").first.click()                                          # an unfolded plan stays unfolded
    push(api, page, f"{READY}-plot2", status="awaiting_review")
    page.wait_for_function("() => !document.querySelectorAll('.plot')[1].textContent.includes('REJECTED')")
    assert page.locator(".plot details").first.get_attribute("open") is not None
    assert page.evaluate("document.activeElement.tagName") == "SUMMARY"


# ------------------------------------------------------------------ GP4: weak endings

def test_GP4_a_weak_plot_says_why_and_is_rendered_only_when_asked(open_page, api):
    page = open_page(REC, READY)
    card = page.locator(".plot[data-plot='2']")
    text = card.inner_text()
    assert "WEAK ENDING" in text and "NOT RENDERED" in text and "changes the subject" in text and "short: only 31 s" in text and "ten minutes, and it's answering" in text
    pick(page, 3)
    assert "has no video" in page.locator("#rvPlayer").inner_text() and page.locator("#rvPlayer video").count() == 0
    assert page.locator("#approve, #reject, #download, #openKd").count() == 0            # nothing there to approve
    assert not any("/render" in p for p, _ in api.posts)                                 # looking at it renders nothing
    card.get_by_role("button", name="Render plot 3 anyway").click()
    page.locator(".toast", has_text="plot 3 queued").wait_for()
    page.wait_for_function("() => document.querySelector('#rvPlayer').textContent.includes('waiting in the queue')")
    assert [p for p, _ in api.posts if p.endswith("/render")] == [f"/api/clips/{READY}/plots/2/render"]
    assert card.get_by_role("button", name="Render plot 3 anyway").count() == 0
    push(api, page, f"{READY}-plot3", status="awaiting_review", steps=steps(OWN))
    page.locator("#rvPlayer video").wait_for()
    assert "WEAK ENDING" in card.inner_text() and page.get_by_role("button", name="APPROVE PLOT 3").is_enabled()      # still marked


def test_GP4_render_refused_says_why(open_page, api):
    page = open_page(REC, READY)
    api.fail["plots/2/render"] = (409, "this plot is already queued")
    page.get_by_role("button", name="Render plot 3 anyway").click()
    page.locator(".toast.error", has_text="already queued").wait_for()


def test_GP4_when_every_plot_is_weak_the_page_says_so(open_page, api):
    page = open_page(REC, WEAK)
    said = page.locator(".allweak").inner_text()
    assert "NO VIDEO YET" in said and "Every plot has a weak ending" in said
    assert page.get_by_role("button", name=re.compile("Render plot . anyway")).count() == 2
    assert page.locator("#rvPlayer video").count() == 0 and caption(page).is_hidden()


# ------------------------------------------------------------------ GP5: every state says what it is

def test_GP5_plots_that_wait_run_fail_or_were_stopped(open_page, api):
    page = open_page(REC, WORKING)
    player = page.locator("#rvPlayer")
    pick(page, 2)
    assert "working on ASSEMBLE" in player.inner_text() and page.get_by_role("button", name="APPROVE PLOT 2").is_disabled()
    pick(page, 3)
    assert "waiting in the queue" in player.inner_text()
    bad = steps(OWN, "render", "error")
    bad["render"]["error"] = "the graphics card ran out of memory"
    push(api, page, f"{WORKING}-plot3", status="error", steps=bad)
    page.wait_for_function("() => document.querySelector('#rvPlayer').textContent.includes('failed at RENDER: the graphics card')")
    player.get_by_role("button", name="TRY AGAIN").click()
    page.locator(".toast", has_text="queued again").wait_for()
    assert (f"/api/projects/{WORKING}-plot3/rerun", {"step": "render"}) in api.posts
    page.locator(".plot[data-plot='1'] .stop").click()                                   # running: asks first
    page.locator(".plot[data-plot='1'] .stop", has_text="STOP?").click()
    page.wait_for_function("() => document.querySelectorAll('.plot')[1].textContent.includes('STOPPED')")
    pick(page, 2)
    page.wait_for_function("() => document.querySelector('#rvPlayer').textContent.includes('stopped by you at ASSEMBLE')")
    player.get_by_role("button", name="RESUME").click()
    page.wait_for_timeout(200)
    assert (f"/api/projects/{WORKING}-plot2/rerun", {"step": "assemble"}) in api.posts


def test_GP5_stop_on_a_recording_stops_all_of_its_work_waiting_first(open_page, api):
    page = open_page(REC)
    row = page.locator(f"#recordings li:has([data-slug='{REC}'])")
    row.locator(".stop").click()
    row.locator(".stop", has_text="STOP?").click()
    page.locator(".toast", has_text="stopped 2 jobs").wait_for()
    assert [p for p, _ in api.posts] == [f"/api/projects/{WORKING}-plot3/stop", f"/api/projects/{WORKING}-plot2/stop"]
    assert api.projects["2026-12-16_studio-tour"]["status"] == "running"                 # another recording's work goes on


def test_GP5_a_clip_that_could_not_be_planned(open_page, api):
    page = open_page(REC, FAILED)
    text = page.locator("#reviewBody").inner_text()
    assert "no plots yet" in text and "failed at PLOT: the model server is not answering at" in text
    assert page.locator("#approve, .plot").count() == 0 and caption(page).is_hidden()
    assert page.locator("#reject").get_attribute("data-slug") == FAILED                    # it can still be put aside
    page.locator("#rvPlayer").get_by_role("button", name="TRY AGAIN").click()
    page.wait_for_timeout(200)
    assert (f"/api/projects/{FAILED}/rerun", {"step": "plot"}) in api.posts


def test_GP5_a_reel_from_before_plots_reads_as_it_did(open_page, api):
    page = open_page(OLD)
    page.locator("#rvPlayer video").wait_for()
    assert page.locator(".plot, #rvPlots h2").count() == 0 and page.locator("#rvShown").inner_text() == ""
    assert page.locator("#approve").inner_text() == "APPROVE ✓" and page.locator("#captionLabel").inner_text().upper() == "CAPTION"
    assert page.locator("#partShared, #partPlot").first.is_hidden()
    asked = []
    page.on("dialog", lambda d: (asked.append(d.message), d.dismiss()))
    page.get_by_role("button", name=re.compile("EXPAND ALL|COLLAPSE ALL")).click()
    page.locator(".step[data-step=plot] .rerun").click()                                  # would replace the finished reel: asks
    page.locator(".step[data-step=render] .rerun").click()                                # runs in place: does not
    page.locator(".toast", has_text="re-running from Render").wait_for()
    assert len(asked) == 1 and "made before plots existed" in asked[0]
    assert [b for p, b in api.posts if p.endswith("/rerun")] == [{"step": "render"}]


def test_GP5_one_plot_has_no_numbers(open_page, api):
    api.plans[ONE] = api.plans[ONE][:1]
    page = open_page(ONE)
    page.locator("#rvPlayer video").wait_for()
    assert page.locator("#approve").inner_text() == "APPROVE ✓" and page.locator("#rvPlots h2").inner_text().strip().upper() == "PLOT"


def test_GP5_loading_and_a_recording_that_cannot_be_read(open_page, api):
    api.hold.append("^/api/recordings/")
    page = open_page(REC)
    assert "loading" in page.locator("#reviewBody").inner_text()
    api.hold.clear()
    api.fail["GET /api/recordings/"] = (409, "project.json is damaged")
    page = open_page(REC)
    page.locator("#reviewBody", has_text="could not load this: project.json is damaged").wait_for()
    api.fail.clear()
    page.locator("#reviewBody").get_by_role("button", name="TRY AGAIN").click()
    page.locator(".clip.made").first.wait_for()


def test_GP5_new_plots_are_asked_for_and_confirmed(open_page, api):
    page = open_page(REC, READY)
    page.once("dialog", lambda d: d.dismiss())
    page.get_by_role("button", name="PLAN NEW PLOTS").click()
    page.wait_for_timeout(150)
    assert not any("replan" in p for p, _ in api.posts)
    page.once("dialog", lambda d: d.accept())
    page.get_by_role("button", name="PLAN NEW PLOTS").click()
    page.locator(".toast", has_text="planning new plots").wait_for()
    assert (f"/api/clips/{READY}/replan", {}) in api.posts


# ------------------------------------------------------------------ GP6: keyboard, phone, hostile text

def test_GP6_keyboard_from_the_recording_to_another_plot_and_back(open_page, api):
    page = open_page(None)
    focused = lambda: page.evaluate("(document.activeElement.innerText || document.activeElement.value || '').trim()")
    page.locator(f"#recordings [data-slug='{REC}']").focus()
    page.keyboard.press("Enter")
    page.locator(".clip.made").first.wait_for()
    page.locator(f"#reviewBody [data-act=goto][data-slug='{READY}']").focus()
    page.keyboard.press("Enter")
    page.locator(".plot").first.wait_for()
    page.wait_for_function("() => document.activeElement.textContent.includes('ALL CLIPS')")          # not lost: on the way back
    page.get_by_role("radio", name=re.compile("PLOT 1")).focus()
    page.keyboard.press("ArrowDown")
    page.wait_for_function("() => document.querySelector('#rvShown').textContent.includes('PLOT 2')")
    page.keyboard.press("ArrowDown")                                                                  # focus was kept
    page.wait_for_function("() => document.querySelector('#rvShown').textContent.includes('PLOT 3')")
    page.get_by_role("button", name="ALL CLIPS").focus()
    page.keyboard.press("Enter")
    page.wait_for_function("() => document.activeElement.matches('[data-act=goto]')")
    assert focused().startswith("THE PRIVACY-FIRST")


@pytest.mark.parametrize("width", [390, 320])
def test_GP6_on_a_phone_a_choice_is_on_the_screen_and_nothing_sticks_out(open_page, api, width):
    api.plans[READY][0]["hook"]["kind"] = "preview"                                       # the longest note a hook has
    page = open_page(REC, width=width, height=780)
    seen = lambda s: page.evaluate("s => { const r = document.querySelector(s).getBoundingClientRect(); return r.top >= 60 && r.top < innerHeight; }", s)
    page.locator(".clip.made").first.wait_for()
    page.wait_for_timeout(200)
    assert seen("#projHead") and seen("#crumbs")                                          # not below the list of recordings
    page.click(f"#reviewBody [data-act=goto][data-slug='{READY}']")
    page.locator(".plot").first.wait_for()
    page.locator(".plot[data-plot='1'] .t").tap()
    page.wait_for_timeout(300)
    assert seen("#rvShown") and "SHOWING PLOT 2" in page.locator("#rvShown").inner_text()  # the video, not only the card
    order = page.evaluate("['#projHead', '#rvPlayer', '#rvPlots', '#pipeline'].map(s => document.querySelector(s).getBoundingClientRect().top)")
    assert order == sorted(order)                                                         # the review comes before 10 step cards
    size = page.evaluate("""() => ({scroll: document.documentElement.scrollWidth, view: innerWidth,
        out: [...document.querySelectorAll('.plot *')].filter(e => e.getClientRects().length
            && e.getBoundingClientRect().right > e.closest('.plot').getBoundingClientRect().right).map(e => e.textContent.slice(0, 40)),
        cut: [...document.querySelectorAll('.right *')].filter(e => e.getClientRects().length && e.getBoundingClientRect().right > innerWidth).map(e => e.className || e.tagName)})""")
    assert size["scroll"] <= size["view"] and size["cut"] == [] and size["out"] == [], size
    page.get_by_role("button", name="RECORDINGS").tap()
    page.wait_for_timeout(300)
    assert seen("#recordings")


def test_GP6_hostile_titles_plans_and_reasons_are_text(open_page, api):
    p = plan(1, XSS, XSS, XSS, XSS, 50, kind=XSS, why=XSS, cta=XSS, weak=True, weak_reason=XSS, suggested_line=XSS,
             middle=[{"point": XSS, "text": XSS}], pace={"cuts_per_10s": XSS, "median_shot": XSS})
    evil = "2026-12-22_evil"
    api.clip(evil, f"Evil: {XSS}", [p, plan(2, "x", "learn", "h", "e", 50)], parent=REC, source_name=XSS)
    api.found[REC][0].update(title=XSS, reason=XSS, score=XSS, pieces=[[XSS, XSS], "x", None])
    # and a plot list that is not what the contract says must not break the page
    api.plans[evil].append({"id": "x", "status": "held"})
    page = open_page(REC)
    page.locator(".clip.made").first.wait_for()
    assert page.locator("#reviewBody img, #recordings img").count() == 0
    page.click(f"#reviewBody [data-act=goto][data-slug='{evil}']")
    page.locator(".plot").first.wait_for()
    page.locator(".plot summary").first.click()
    page.wait_for_timeout(200)
    assert page.locator(".plot").count() == 2 and page.locator("#reviewBody img, #projHead img, #crumbs img").count() == 0
    assert page.evaluate("window.__xss") is None and "<img src=x" in page.locator(".plot").first.inner_text().lower()


@pytest.mark.parametrize("scheme", ["light", "dark"])
@pytest.mark.parametrize("where", [(REC, None), (REC, READY), (REC, FAILED), (REC, WORKING)])
def test_GP6_contrast_names_headings_and_target_sizes(open_page, api, scheme, where):
    page = open_page(*where, scheme=scheme)
    page.locator("#reviewBody .clip, #rvPlayer > *").first.wait_for()
    assert page.evaluate(CONTRAST) == []
    snapshot = page.locator("body").aria_snapshot()
    assert [line for line in snapshot.splitlines() if re.fullmatch(r"\s*- (button|textbox|checkbox|radio|link|img)(\s\[.*\])?:?", line)] == []
    small = page.evaluate("""() => [...document.querySelectorAll('button, select, input, summary')]
        .filter(e => e.getClientRects().length && !e.closest('label')).map(e => [e.className || e.tagName, e.getBoundingClientRect()])
        .filter(([, r]) => r.width < 24 || r.height < 24).map(([n, r]) => `${n} ${r.width}x${r.height}`)""")
    assert small == []
    assert page.get_by_role("heading", level=1).count() == 1
