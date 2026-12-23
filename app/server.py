"""ReelStudio web server: REST for actions, WebSocket for the live step stream."""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import os
import shutil
import subprocess
import sys
import threading
import time
import uuid
from datetime import date, datetime
from pathlib import Path

from fastapi import Body, FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.requests import ClientDisconnect

from . import core

from .core import (BUS, FINISHED, INBOX, ROOT, VIDEO_EXT, Project, SettingsError, StateError, file_lock,
                   load_settings, save_settings)
from .guard import Guard
from .llm import available_models
from .pipeline import STEP_NAMES, STEPS, jobs, step_path

STATIC = ROOT / "app" / "static"


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    BUS.attach(asyncio.get_running_loop())
    jobs()
    from .llm import ensure_server
    threading.Thread(target=lambda: _try(ensure_server), daemon=True).start()
    # anything left "running"/"queued" by a stop, crash or restart is really stopped
    for p in Project.all():
        try:
            _mark_interrupted(p)
        except (StateError, OSError) as e:          # one unreadable project must not stop the server
            print(f"could not tidy up {p.slug}: {e}")
    _drop_unfinished_uploads()
    tasks = [asyncio.create_task(_gpu_pusher()), asyncio.create_task(_post_scheduler())]
    yield
    for t in tasks:
        t.cancel()
    BUS.loop = None


def _mark_interrupted(p: Project) -> None:
    st = p.state
    if st["status"] == "stopping":                  # the user had pressed STOP: that is what it is
        from .pipeline import mark_stopped
        return mark_stopped(p.slug)
    if st["status"] not in ("running", "queued"):
        return
    for name, s in st["steps"].items():
        if s.get("status") == "running":
            p.step_update(name, status="error", error="interrupted (server stopped)",
                          ended=st.get("updated") or s.get("started"), activity=None)
    p.update(status="error", current_step=None, note="interrupted (server stopped) - use Re-run")


app = FastAPI(title="ReelStudio", lifespan=_lifespan)
app.add_middleware(Guard, extra_hosts=lambda: load_settings().get("server", {}).get("allowed_hosts") or ())


@app.exception_handler(SettingsError)
async def _settings_error(_request, exc: SettingsError):
    """A broken settings file is the user's to fix: say which file and how, not a bare 500."""
    return JSONResponse({"detail": str(exc), "kind": "settings"}, status_code=500)


@app.exception_handler(StateError)
async def _state_error(_request, exc: StateError):
    """The project's own file is damaged: nothing was changed, and the message says what to do."""
    return JSONResponse({"detail": str(exc), "kind": "state"}, status_code=409)


class ScheduleError(RuntimeError):
    """Finished/schedule.json cannot be used, so it is left alone; the message says what to do."""


@app.exception_handler(ScheduleError)
async def _schedule_error(_request, exc: ScheduleError):
    """The post planner's file is damaged: nothing was changed and nothing is posted."""
    return JSONResponse({"detail": str(exc), "kind": "schedule"}, status_code=409)


@app.exception_handler(Exception)
async def _unexpected(_request, exc: Exception):
    """A bug. The traceback goes to the server log (uvicorn prints it); the browser gets JSON it
    can show, with the kind of error but no paths, values or stack."""
    return JSONResponse({"detail": f"unexpected error ({type(exc).__name__}) - see the server log"}, status_code=500)


def _try(fn) -> None:
    try:
        fn()
    except Exception:
        pass        # already logged; steps report it when they need a model


async def _gpu_pusher() -> None:
    """Live VRAM meter: push GPU stats every second while a browser is connected."""
    while True:
        await asyncio.sleep(1.0)
        if BUS.queues:
            g = await asyncio.to_thread(gpu)
            if g:
                BUS.publish({"type": "gpu", **g})


def _project(slug: str) -> Project:
    """The project named in a URL. `slug` is a folder name and nothing else: anything that is not
    one plain path component (.., a/b, a NUL) or that the disk refuses (5000 characters) is
    "no such project"."""
    plain = slug not in (".", "..") and not any(c in slug for c in "/\\\0")
    try:
        if not plain or not Project(slug).state_path.is_file():
            raise HTTPException(404, "no such project")
    except (OSError, ValueError):
        raise HTTPException(404, "no such project") from None
    return Project(slug)


def _public(settings: dict) -> dict:
    """Settings as the browser may see them: API keys stay on the server."""
    return {k: v for k, v in settings.items() if k != "keys"}


def _not_busy(slug: str) -> None:
    """Re-running a project that is running or waiting would run it twice, on top of itself."""
    if jobs().busy(slug):
        raise HTTPException(409, "this project is already running or queued - wait for it to finish")


def _inbox_entries(waiting: bool | None = False) -> list:
    """What waits in Inbox/, one entry per future project: a plain video, or the files of one
    Insta360 recording together (insta360.inbox_entries, E1). A file stays in Inbox/ until its
    project's ingest step moves it, so an entry with a file that a queued or running project
    already owns is not offered (or started) again. waiting=True: the recordings that cannot
    be run yet instead (a lens file is still missing); waiting=None: both."""
    from .insta360 import inbox_entries
    INBOX.mkdir(parents=True, exist_ok=True)       # the user may have deleted the folder
    taken: set[Path] = set()
    for p in Project.all():
        st = p.state
        if st.get("status") not in ("queued", "running", "stopping"):
            continue
        src = Path(st.get("source_path") or "")
        taken.add(src)
        group = st.get("insta360") if isinstance(st.get("insta360"), dict) else {}
        for name in [*(group.get("masters") or []), group.get("proxy"), *(group.get("extras") or [])]:
            if isinstance(name, str) and name:
                taken.add(src.parent / Path(name).name)     # the group's files lie beside the first one
    names = [p.name for p in INBOX.iterdir()
             if p.is_file() and p.suffix.lower() in VIDEO_EXT and not p.name.startswith(".")]
    return [e for e in inbox_entries(names, VIDEO_EXT)
            if waiting in (None, bool(e.waiting_for)) and not any(INBOX / f in taken for f in e.files)]


def _inbox_videos() -> list[str]:
    """The names in the Inbox list (one per entry that can be run)."""
    return [e.name for e in _inbox_entries()]


def _open_path(path: Path, app_cmd: str | None = None) -> dict:
    """Open a folder/file with the desktop (or `app_cmd`). Never raises: on a machine with no
    desktop opener the browser gets {"ok": False, "path": ...} and shows the path instead."""
    if app_cmd:
        from .tools import find, missing_message
        exe = find(app_cmd)
        if not exe:
            return {"ok": False, "path": str(path), "error": missing_message(app_cmd)}
        cmd = [exe, str(path)]
    elif sys.platform == "darwin":
        cmd = ["open", str(path)]
    elif os.name == "nt":
        cmd = ["explorer", str(path)]
    else:
        cmd = ["xdg-open", str(path)]
    try:
        subprocess.Popen(cmd, start_new_session=True,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError as e:
        return {"ok": False, "path": str(path), "error": f"could not run {cmd[0]}: {e}"}
    return {"ok": True, "path": str(path)}


# ------------------------------------------------------------------ state

@app.get("/api/ping")
def ping():
    """Also tells the launcher WHICH ReelStudio answers on this port (another checkout?)."""
    return {"ok": True, "app": "reelstudio", "root": str(ROOT), "data": str(core.DATA), "pid": os.getpid()}


@app.get("/api/doctor")
def doctor(full: bool = False):
    """What is missing on this machine and how to fix it (the GUI shows the FAILs in a banner).
    full=true also imports torch and launches Chromium (slow) - same as `./launch.sh --doctor`."""
    from . import doctor as d
    checks = [c for c in d.run_checks(quick=not full) if c.name != "Server port"]   # it is us
    return d.as_json(checks)


@app.get("/api/state")
def state():
    j = jobs()
    inbox = _inbox_videos()
    entries = _inbox_entries(waiting=None)
    return {
        "steps": [{"name": n, "title": t, "kind": k} for n, t, k in STEPS],
        "settings": _public(load_settings()),
        "inbox": inbox,
        # Insta360 recordings: what the entry is made of (the badge beside its name), and the
        # ones that are not offered yet with the reason
        "inbox_info": {e.name: {"badge": e.badge, "files": list(e.files)} for e in entries
                       if e.insta360 and not e.waiting_for},
        "inbox_waiting": [{"name": e.name, "why": e.waiting_for} for e in entries if e.waiting_for],
        "upload": {"max_bytes": _upload_limit(), "ext": sorted(VIDEO_EXT)},      # the page checks before it sends
        # kind / parent / plot_of / plot_id are always there (None when the project has none)
        "projects": [{"kind": None, "parent": None, "plot_of": None, "plot_id": None, **p.state}
                     for p in Project.all()],
        "current": j.current, "queue": j.pending(),
    }


@app.get("/api/models")
def models():
    return available_models()


@app.get("/api/gpu")
def gpu():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True,
                             timeout=3).stdout.strip().splitlines()[0].split(", ")
        return {"name": out[0], "used": int(out[1]), "total": int(out[2]), "util": int(out[3])}
    except Exception:
        return {}


def _change_settings(change) -> dict:
    """Read-modify-write of the settings as one step (two GUI clicks must not lose one)."""
    with file_lock(core.LOCAL_CONFIG):
        s = load_settings()
        change(s)
        save_settings(s)
        return s


@app.post("/api/settings/step")
def set_step_model(step: str = Body(...), model: str = Body(...)):
    if step not in STEP_NAMES:
        raise HTTPException(400, "unknown step")
    if not model.strip() or len(model) > 200:
        raise HTTPException(400, "model must be a model name")
    _change_settings(lambda s: s.setdefault("steps", {}).__setitem__(step, model))
    return {"ok": True}


@app.post("/api/settings/think")
def set_step_think(step: str = Body(...), think: bool = Body(...)):
    if step not in STEP_NAMES:
        raise HTTPException(400, "unknown step")
    _change_settings(lambda s: s.setdefault("think", {}).__setitem__(step, think))
    return {"ok": True}


@app.post("/api/settings")
def set_settings(patch: dict = Body(...)):
    if "target_seconds" in patch:
        t = patch["target_seconds"]
        if isinstance(t, bool) or not isinstance(t, (int, float)) or not 10 <= t <= 600:
            raise HTTPException(400, "target_seconds must be a number of seconds from 10 to 600")
    if "keys" in patch:
        k = patch["keys"]
        if not isinstance(k, dict) or not all(isinstance(v, str) for v in k.values()):
            raise HTTPException(400, "keys must be an object of name -> text")

    def change(s: dict) -> None:
        if "target_seconds" in patch:
            s["target_seconds"] = patch["target_seconds"]
        if "keys" in patch:
            s["keys"] = {**s.get("keys", {}), **patch["keys"]}
    return _public(_change_settings(change))


# ------------------------------------------------------------------ run
_run_lock = threading.Lock()

@app.post("/api/run")
def run(files: list[str] | None = Body(None, embed=True)):
    started = []
    with _run_lock:                                # two clicks at once must not both take a file
        entries = _inbox_entries()
        by_file = {f: e for e in entries for f in e.files}     # any file of a recording names the recording
        wanted = [by_file.get(Path(f).name) for f in files] if files else entries
        done: set[str] = set()
        for e in wanted:
            if e is None or e.name in done:
                continue
            done.add(e.name)
            p = Project.create(INBOX / e.name, e.group)
            jobs().submit(p.slug)
            started.append(p.slug)
    return {"started": started}


@app.get("/api/projects/{slug}")
def project(slug: str):
    p = _project(slug)
    logs = {}
    for name in STEP_NAMES:
        try:
            logs[name] = (step_path(p, name) / "log.txt").read_text(encoding="utf-8")[-20000:]
        except Exception:
            logs[name] = ""
    caption = (p.dir / "caption.md").read_text(encoding="utf-8") if (p.dir / "caption.md").exists() else ""
    return {"state": p.state, "logs": logs, "caption": caption}


@app.get("/api/projects/{slug}/file")
def project_file(slug: str, path: str):
    p = _project(slug)
    try:
        f = (p.dir / path).resolve()
        inside = f.is_relative_to(p.dir.resolve()) and f.is_file()
    except (OSError, ValueError):                  # a NUL or a 5000-character name is not a file either
        inside = False
    if not inside:
        raise HTTPException(404)
    return FileResponse(f)


@app.get("/api/projects/{slug}/io/{step}")
def model_io(slug: str, step: str):
    """Every model call this step made: prompt, thinking, reply, timing."""
    import json as _json
    p = _project(slug)
    try:
        f = step_path(p, step) / "model_io.jsonl"
        calls = [_json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
    except Exception:
        calls = []
    return {"calls": calls[-60:], "activity": p.state.get("steps", {}).get(step, {}).get("activity")}


@app.get("/api/projects/{slug}/audit")
def audit_report(slug: str):
    """AUDIT.md for this reel (rebuilt now): every decision, its reason, rule and prompt."""
    from fastapi.responses import PlainTextResponse
    from .audit_report import write_report
    p = _project(slug)
    return PlainTextResponse(write_report(p.dir).read_text(encoding="utf-8"), media_type="text/markdown; charset=utf-8")


@app.get("/api/projects/{slug}/audit/{step}")
def audit_records(slug: str, step: str):
    """The raw audit records of one step: this run and every earlier run."""
    from .audit import load
    p = _project(slug)
    try:
        d = step_path(p, step)
    except Exception:
        raise HTTPException(404)
    runs = [{"run": "current", "records": load(d / "audit.jsonl")}]
    hist = d / "history"
    for h in sorted(hist.glob("*"), reverse=True) if hist.exists() else []:
        runs.append({"run": h.name, "records": load(h / "audit.jsonl")})
    return {"runs": runs}


@app.post("/api/projects/{slug}/rerun")
def rerun(slug: str, step: str = Body(..., embed=True)):
    if step not in STEP_NAMES:
        raise HTTPException(400, "unknown step")
    _project(slug)
    _not_busy(slug)
    jobs().submit(slug, step)
    return {"ok": True}


STOP_WAIT = 10.0        # seconds the stop request waits for the running step to let go


@app.post("/api/projects/{slug}/stop")
def stop(slug: str):
    """The STOP button (pipeline.JobQueue.stop, invariants ST1-ST6).
    Waiting -> out of the queue, "stopped". Running -> the step is told to stop and the programs
    it started are ended; the answer comes when nothing runs for the project any more
    ("stopped") or, when the step is inside something that cannot be interrupted, after
    STOP_WAIT seconds ("stopping" - it becomes "stopped" by itself, and the page is told over
    the live stream). Neither running nor waiting -> 409. The queue goes on with the next one."""
    p = _project(slug)
    was = jobs().stop(slug)
    if was == "stopping":
        raise HTTPException(409, "this project is already stopping - the current step is letting go")
    if was is None:
        if p.state.get("status") not in ("running", "queued", "stopping"):
            raise HTTPException(409, "this project is not running or queued - there is nothing to stop")
        from .pipeline import mark_stopped
        mark_stopped(slug)                         # ST1: it only said so; nothing runs for it
        was = "stale"
    elif was == "running":
        jobs().wait_until_idle(slug, STOP_WAIT)
    from .pipeline import current_slug
    return {"ok": True, "was": was, "status": Project(current_slug(slug) or slug).state.get("status")}


# ------------------------------------------------------------------ recordings, clips, plots
# docs/plots-and-pacing-plan.md, "API contract". The three GETs only read (app/plots.py): opening
# the page never moves or rewrites anything in a project, old or new.

@app.get("/api/recordings")
def recordings():
    from . import plots
    return plots.recordings()


@app.get("/api/recordings/{slug}")
def recording(slug: str):
    from . import plots
    _project(slug)
    return plots.recording(slug)


@app.get("/api/clips/{slug}/plots")
def clip_plots(slug: str):
    from . import plots
    _project(slug)
    return plots.clip_plots(slug)


def _clip(slug: str) -> Project:
    """The clip named in a URL (a plot reel's name means its clip). 400 for a recording with
    several topics: its clips have the plots."""
    from .pipeline import current_slug, is_plot_reel
    p = _project(slug)
    st = p.state
    if is_plot_reel(st):
        p = _project(current_slug(str(st["plot_of"])) or "")
        st = p.state
    if st.get("kind") == "source":
        raise HTTPException(400, "this is a recording with several clips - plots belong to one clip")
    return p


@app.post("/api/clips/{slug}/plot")
def choose_plot(slug: str, plot_id: int = Body(..., embed=True)):
    """Remember which plot of the clip is shown. Never renders anything."""
    from . import plots
    p = _clip(slug)
    if plot_id not in [x.get("id") for x in plots.load(p).get("plots", [])]:
        raise HTTPException(400, "no such plot for this clip")
    p.update(selected_plot=plot_id)
    return {"ok": True}


_render_lock = threading.Lock()


@app.post("/api/clips/{slug}/plots/{plot_id}/render")
def render_plot(slug: str, plot_id: int):
    """RENDER ANYWAY: make and queue the reel of a held plot (one with a weak ending).
    409 when that plot already has a reel (rendered, running or waiting)."""
    from . import plots
    p = _clip(slug)
    plot = next((x for x in plots.load(p).get("plots", []) if x.get("id") == plot_id), None)
    if plot is None:
        raise HTTPException(404, "no such plot for this clip")
    with _render_lock:                             # two clicks make one reel
        if jobs().busy(p.slug):
            raise HTTPException(409, "this clip is being planned right now - wait for it to finish")
        if plot_id in plots.reels_of(p.slug):
            raise HTTPException(409, "this plot is already rendered or queued")
        reel = plots.make_reel(p, plot)
        jobs().submit(reel, "cut")
    BUS.publish({"type": "project", "slug": p.slug, "state": p.state})
    return {"ok": True, "reel": reel}


@app.post("/api/clips/{slug}/replan")
def replan(slug: str):
    """Run the Plot step again. The reels of the old plots are set aside in Projects/_old/
    (never deleted). 409 when a plot is approved, or the clip or one of its reels is busy."""
    from . import plots
    p = _clip(slug)
    reels = plots.reels_of(p.slug)
    if jobs().busy(p.slug) or any(jobs().busy(r) for r in reels.values()):
        raise HTTPException(409, "this clip or one of its plots is running or queued - wait, or stop it first")
    states = {r: Project(r).state for r in reels.values()}
    if any(st.get("status") == "approved" for st in states.values()) or p.state.get("status") == "approved":
        raise HTTPException(409, "a plot of this clip is approved - unapprove it before planning again")
    if any(_held(st) for st in states.values()):
        raise HTTPException(409, "a plot of this clip is on the calendar - approve or reject it before planning again")
    if any(st.get("status") in ("running", "queued", "stopping") for st in states.values()):
        raise HTTPException(409, "a plot of this clip is running or queued - wait, or stop it first")
    moved = plots.archive_reels(p)
    jobs().submit(p.slug, "plot")
    return {"ok": True, "archived": moved}


_making: set[tuple[str, int]] = set()      # (source project, clip) being cut right now
_making_lock = threading.Lock()


@app.post("/api/projects/{slug}/clips")
def make_clips(slug: str, indices: list[int] = Body(..., embed=True)):
    """Make (more) clips of a long source video: cut each in the background, then queue it.
    A clip is made once (R6): one that already has a project, or is being cut right now by an
    earlier request, is left out of the answer."""
    from .clips import make_child
    from .core import read_json
    p = _project(slug)
    if p.state.get("kind") != "source":
        raise HTTPException(400, "not a long source video")
    try:
        sdir, idir = step_path(p, "split"), step_path(p, "ingest")
        tr = read_json(step_path(p, "transcribe") / "transcript.json")
    except FileNotFoundError:
        tr = None
    clips = (read_json(sdir / "split.json") or {}).get("clips") if tr else None
    if not isinstance(tr, dict) or not isinstance(clips, list):
        raise HTTPException(409, "the clip list of this video is missing or damaged - re-run Find Clips first")
    fps = load_settings()["fps"]
    with _making_lock:
        todo = [i for i in dict.fromkeys(indices) if 0 <= i < len(clips) and isinstance(clips[i], dict)
                and not clips[i].get("slug") and (slug, i) not in _making]
        _making.update((slug, i) for i in todo)
    if not todo:
        return {"queued": []}

    def work() -> None:
        for i in todo:
            try:
                jobs().submit(make_child(p, sdir, idir, tr, clips[i], i, fps))
            except Exception as e:
                BUS.publish({"type": "toast", "text": f"clip {i + 1} failed: {e or type(e).__name__}"})
            finally:
                with _making_lock:
                    _making.discard((slug, i))
        BUS.publish({"type": "project", "slug": p.slug, "state": p.state})

    threading.Thread(target=work, daemon=True).start()
    return {"queued": todo}


MAX_CAPTION = 50_000       # characters; a post caption is a few hundred


@app.post("/api/projects/{slug}/caption")
def save_caption(slug: str, text: str = Body(..., embed=True)):
    p = _project(slug)
    if len(text) > MAX_CAPTION:
        raise HTTPException(400, f"the caption is too long (over {MAX_CAPTION} characters)")
    (p.dir / "caption.md").write_text(text, encoding="utf-8")
    return {"ok": True}


@app.post("/api/projects/{slug}/approve")
def approve(slug: str):
    p = _project(slug)
    _not_busy(slug)                                # the render on disk is about to be replaced
    video = p.dir / "render" / f"{slug}.mp4"
    if not video.exists():
        raise HTTPException(400, "nothing rendered yet")
    dest = FINISHED / slug
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copy2(video, dest / video.name)
    if (p.dir / "caption.md").exists():
        shutil.copy2(p.dir / "caption.md", dest / "caption.md")
    p.update(status="approved", finished_path=str(dest), approved_at=time.time())
    try:
        _take_slot(p)                              # HO1: a new version goes out on the old one's day
        planner_state()                            # lands on the calendar right away
    except ScheduleError:
        pass                                       # the reel IS approved; the planner tab says what is wrong
    BUS.publish({"type": "planner"})
    return {"ok": True, "path": str(dest)}


def _take_slot(reel: Project) -> None:
    """An approved plot reel takes over the calendar slot its clip holds from before the clip was
    made again (planner.hand_over HO1/HO2). The old video stays in Finished/, off the calendar."""
    from .pipeline import current_slug
    from .planner import hand_over
    clip = current_slug(str(reel.state.get("plot_of") or ""))
    if not clip:
        return
    with file_lock(SCHEDULE):
        old = _entries()
        entries = hand_over(old, clip, reel.slug)
        if entries == old:
            return
        core.write_json(SCHEDULE, {"entries": entries})
    c = Project(clip)
    c.update(approved_at=None, finished_path=None,
             replaced={"by": reel.slug, "approved_at": c.state.get("approved_at"), "finished_path": c.state.get("finished_path")})


def _give_slot_back(reel: Project) -> None:
    """The new version is unapproved or rejected after all: the video it replaced goes out on that
    day again (HO1), as long as it is still in Finished/. Call it before planner_state drops the entry."""
    from .pipeline import current_slug
    from .planner import hand_over
    clip = current_slug(str(reel.state.get("plot_of") or ""))
    was = Project(clip).state.get("replaced") if clip else None
    if not isinstance(was, dict) or was.get("by") != reel.slug or not (FINISHED / clip / f"{clip}.mp4").is_file():
        return
    with file_lock(SCHEDULE):
        old = _entries()
        entries = hand_over(old, reel.slug, clip)
        if entries == old:
            return
        Project(clip).update(approved_at=was.get("approved_at"), finished_path=was.get("finished_path"), replaced=None)
        core.write_json(SCHEDULE, {"entries": entries})


def _held(st: dict) -> bool:
    """Approved once, never unapproved or rejected, and its video is still in Finished/: the reel is
    only being made again, so it keeps its calendar slot (planner SY2)."""
    slug = st["slug"]
    return bool(st.get("approved_at")) and st.get("status") not in ("approved", "rejected") \
        and (FINISHED / slug / f"{slug}.mp4").is_file()


@app.post("/api/projects/{slug}/unapprove")
def unapprove(slug: str):
    """Undo an approval: off the calendar, out of Finished/, back to review. Refused once any
    platform has posted it (a published post can't be pulled back from here)."""
    p = _project(slug)
    if p.state.get("status") != "approved":
        raise HTTPException(400, "this reel is not approved")
    with file_lock(SCHEDULE):
        entry = next((e for e in _entries() if e["slug"] == slug), {})
        posted = [k for k, r in (entry.get("results") or {}).items() if r.get("status") == "posted"]
        if posted or entry.get("status") == "posted":
            raise HTTPException(409, f"already posted ({', '.join(posted) or 'posted'}) - it can't be unapproved")
        dest = FINISHED / slug                     # only the copy APPROVE made; Projects/<slug> is untouched
        try:                                       # (_project: slug is one plain folder name)
            if dest.is_dir():
                shutil.rmtree(dest)
        except OSError as e:
            raise HTTPException(409, f"could not remove Finished/{slug} ({e.strerror or type(e).__name__}) "
                                     "- it is still approved") from None
        p.update(status="awaiting_review", finished_path=None, approved_at=None)
        _give_slot_back(p)                         # the video it replaced takes its day again
        planner_state()                            # SY2: else the reel leaves the calendar
    BUS.publish({"type": "planner"})
    return {"ok": True}


@app.post("/api/projects/{slug}/reject")
def reject(slug: str, note: str = Body("", embed=True)):
    p = _project(slug)
    _not_busy(slug)                                # the pipeline would overwrite the status
    try:
        _give_slot_back(p)
    except ScheduleError:
        pass                                       # the planner tab says what is wrong
    p.update(status="rejected", notes=p.state.get("notes", []) + [note] if note else p.state.get("notes", []))
    return {"ok": True}


@app.post("/api/projects/{slug}/open")
def open_in(slug: str, what: str = Body(..., embed=True)):
    p = _project(slug)
    targets = {
        "kdenlive": (p.dir / f"{slug}.kdenlive", "kdenlive"),
        "project_folder": (p.dir, None),
        "finished_folder": (FINISHED / slug if (FINISHED / slug).exists() else FINISHED, None),
    }
    if what not in targets:
        raise HTTPException(400, "unknown target")
    return _open_path(*targets[what])


@app.post("/api/open_inbox")
def open_inbox():
    INBOX.mkdir(parents=True, exist_ok=True)
    return _open_path(INBOX)


# ------------------------------------------------------------------ transfer: videos in from another device, reels out
# The name rules are app/transfer.py (U1-U3, D1); this is the IO. Invariants (tests/test_transfer.py):
#   T1  a video shows up in Inbox/ only when all of it has arrived: it is written under a hidden
#       ".upload-*.part" name (never listed, never run) and renamed at the end. An upload that
#       is cancelled, cut off, too big or refused leaves nothing behind.
#   T2  an upload never replaces a file: a name that is taken gets " (2)" - except an Insta360
#       file (.insv / .lrv), which is refused instead (409): its name pairs it with its other
#       files, so it is stored under the camera's name or not at all (U4).
#   T3  the upload is never held in memory: it is streamed to disk chunk by chunk.
#   T4  nothing a client sends (name, size, body) gives a 5xx or a file outside Inbox/.

_upload_lock = threading.Lock()
DISK_RESERVE = 2 * 1024 ** 3           # an upload never fills the disk: this much stays free


def _upload_limit() -> int:
    """Largest upload in bytes: settings transfer.max_upload_gb (20 when missing or unusable)."""
    gb = (load_settings().get("transfer") or {}).get("max_upload_gb")
    if isinstance(gb, bool) or not isinstance(gb, (int, float)) or not 0 < gb <= 1000:
        gb = 20
    return int(gb * 1024 ** 3)


def _drop_unfinished_uploads() -> None:
    """Uploads that were under way when the server stopped (T1)."""
    try:
        for part in INBOX.glob(".upload-*.part"):
            part.unlink(missing_ok=True)
    except OSError as e:
        print(f"could not tidy up unfinished uploads: {e}")


@app.post("/api/inbox/upload")
async def upload(request: Request, name: str = ""):
    """One video from the device the browser runs on, into Inbox/. The request body is the file
    itself (not a form), so it can be streamed; the file name is the `name` parameter."""
    from .transfer import NameTaken, safe_name, upload_name
    try:
        clean = safe_name(name, tuple(sorted(VIDEO_EXT)))                         # T4 (U1)
    except ValueError as e:
        raise HTTPException(400, str(e)) from None
    limit = _upload_limit()
    too_big = HTTPException(413, f"the video is too big (over {limit / 1024 ** 3:g} GB) - "
                                 "raise transfer.max_upload_gb in the settings to allow it")
    declared = request.headers.get("content-length", "")
    declared = int(declared) if declared.isdigit() else None
    if declared is not None and declared > limit:
        raise too_big
    part = None
    try:
        INBOX.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(INBOX).free < (declared or 0) + DISK_RESERVE:
            raise HTTPException(413, "not enough free disk space on the ReelStudio computer for this video")
        part = INBOX / f".upload-{uuid.uuid4().hex}.part"                        # T1
        size = 0
        with open(part, "wb") as f:
            async for chunk in request.stream():                                 # T3
                size += len(chunk)
                if size > limit:
                    raise too_big
                await asyncio.to_thread(f.write, chunk)
        if size == 0:
            raise HTTPException(400, "the upload was empty - send the video file as the request body")
        if declared is not None and size != declared:
            raise HTTPException(400, "the upload was cut off - send it again")
        with _upload_lock:                                                       # T2: two uploads, one name
            final = INBOX / upload_name(clean, [p.name for p in INBOX.iterdir()])
            part.replace(final)
    except NameTaken as e:
        raise HTTPException(409, str(e)) from None
    except ClientDisconnect:
        raise HTTPException(400, "the upload was cancelled") from None
    except OSError as e:
        raise HTTPException(409, f"could not save the video ({e.strerror or type(e).__name__})") from None
    finally:
        if part is not None:
            try:
                part.unlink(missing_ok=True)                                     # T1: gone unless it was renamed
            except OSError:
                pass
    BUS.publish({"type": "inbox"})
    return {"ok": True, "name": final.name, "size": size}


def _as_download(video: Path, title, slug: str) -> FileResponse:
    """A reel as a file to keep: the browser saves it (attachment) under the reel's title."""
    from .transfer import download_name
    return FileResponse(video, media_type="video/mp4", filename=download_name(title, slug))


@app.get("/api/projects/{slug}/download")
def download(slug: str):
    """The rendered reel of this project, to save on the device that asks."""
    p = _project(slug)
    video = p.dir / "render" / f"{slug}.mp4"
    try:
        there = video.is_file()
    except (OSError, ValueError):
        there = False
    if not there:
        raise HTTPException(404, "nothing rendered yet")
    return _as_download(video, p.state.get("title"), slug)


# ------------------------------------------------------------------ post planner
# Which approved reel goes out on which day: the rules are app/planner.py, this is the IO.
# Finished/schedule.json is the only record of what was already posted, and a file the user can
# edit or lose power on - so it is input, not memory (tests/test_planner_api.py):
#   P1  a schedule that is not valid (planner.valid_entry, EN1) is NEVER rewritten and nothing is
#       posted from it: the planner answers 409 with what to do. Treating it as empty would
#       forget what was posted and send those reels again.
#   P2  every read-modify-write of the file happens under its lock, and no upload runs under it.
#   P3  unusable planner settings, titles, captions and dates in project files never give a 5xx.

SCHEDULE = FINISHED / "schedule.json"


def _planner_cfg() -> dict:
    from .planner import clean_settings
    return clean_settings(load_settings().get("planner"))                          # P3 (CF1)


def _entries() -> list[dict]:
    """The stored schedule, or ScheduleError (P1). No file yet = an empty calendar."""
    from .planner import valid_entry
    if not SCHEDULE.exists():
        return []
    data = core.read_json(SCHEDULE, None)
    entries = data.get("entries") if isinstance(data, dict) else None
    if not isinstance(entries, list) or not all(valid_entry(e) for e in entries):
        raise ScheduleError("Finished/schedule.json is damaged (not a list of calendar entries), so the post "
                            "planner is paused and nothing is posted. Fix the file - or delete it to start "
                            "the calendar again, which also forgets what was already posted. Nothing was "
                            "overwritten.")
    return entries


def _number(x) -> float:
    return x if isinstance(x, (int, float)) and not isinstance(x, bool) else 0


def _caption(slug: str) -> str:
    try:
        return (FINISHED / slug / "caption.md").read_text(encoding="utf-8", errors="replace")
    except (OSError, ValueError):
        return ""


def _thumb(slug: str) -> Path | None:
    """A small still of the reel for the calendar cell (made once with ffmpeg)."""
    from .tools import find
    video = FINISHED / slug / f"{slug}.mp4"
    thumb = FINISHED / slug / "thumb.jpg"
    if not video.is_file():
        return None
    with file_lock(thumb):                         # two calendars open: one ffmpeg, not two writers
        if not thumb.exists() or thumb.stat().st_mtime < video.stat().st_mtime:
            tmp = thumb.with_name("thumb.tmp.jpg")
            from . import gpu
            # the graphics card decodes first; the plain run after it is the CPU (one frame: no warning)
            for at, on_gpu in [(at, g) for g in ([True, False] if gpu.wanted("video") else [False]) for at in ("1.5", "0")]:
                # a reel shorter than 1.5 s still gets its first frame
                subprocess.run([find("ffmpeg") or "ffmpeg", "-v", "error", "-y", *gpu.decode_args(on_gpu), "-ss", at,
                                "-i", str(video),
                                "-frames:v", "1", "-vf", "scale=180:-2:out_range=full,format=yuvj420p",
                                "-q:v", "4", str(tmp)], timeout=30,
                               stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                if tmp.is_file() and tmp.stat().st_size:
                    tmp.replace(thumb)
                    break
            tmp.unlink(missing_ok=True)
    return thumb if thumb.is_file() else None


def planner_state() -> dict:
    """Sync the schedule with the approved reels (planner.sync SY1-SY7) and return it for the GUI."""
    from . import publish
    from .planner import first_day, sync, window
    cfg = _planner_cfg()
    states = [p.state for p in Project.all()]
    held = {st["slug"] for st in states if _held(st)}
    approved = [st for st in states
                if st.get("status") == "approved" and (FINISHED / st["slug"] / f"{st['slug']}.mp4").is_file()]
    approved.sort(key=lambda st: _number(st.get("approved_at")) or _number(st.get("updated")))
    with file_lock(SCHEDULE):                                                      # P2
        old = _entries()
        entries = sync(old, [st["slug"] for st in approved], first_day(datetime.now(), cfg["post_time"]),
                       cfg["per_day"], cfg["post_time"], cfg["platforms"], held)
        if entries != old:
            core.write_json(SCHEDULE, {"entries": entries})
    info = {st["slug"]: st for st in approved}
    out = []
    for e in entries:
        st = info.get(e["slug"]) or Project(e["slug"]).state
        title, duration = st.get("title"), st.get("duration")
        out.append({**e, "title": title if isinstance(title, str) and title.strip() else e["slug"],
                    "caption": _caption(e["slug"])[:600], "duration": _number(duration) or None})
    first, last = window(date.today())
    return {"today": date.today().isoformat(), "first": first.isoformat(), "last": last.isoformat(),
            "settings": cfg, "entries": out,
            "accounts": {p: publish.connected(p) for p in cfg["platforms"]}, "names": publish.NAMES}


def _same(a: dict, b: dict) -> bool:
    return {k: v for k, v in a.items() if k != "at"} == {k: v for k, v in b.items() if k != "at"}


def _dispatch() -> bool:
    """Send every reel whose day + time has arrived (planner.due DU1/DU2) to its platforms.
    Per platform: posted once, never again; not connected -> "waiting"; an error is retried
    after 10 minutes. Returns True when the schedule changed. Uploads run outside the file's
    lock (P2) and their results are then merged into the schedule as it is by then."""
    from . import publish
    from .planner import due
    with file_lock(SCHEDULE):
        todo = due(_entries(), datetime.now())
    sent: dict[str, dict[str, dict]] = {}
    for e in todo:
        res = e.get("results") or {}
        for plat in e.get("platforms") or []:
            r = res.get(plat) or {}
            if r.get("status") == "posted":
                continue
            if r.get("status") == "error" and time.time() - _number(r.get("at")) < 600:
                continue
            try:
                out = publish.post(plat, FINISHED / e["slug"] / f'{e["slug"]}.mp4', _caption(e["slug"]))
                new = {"status": "posted", "at": time.time(), **(out if isinstance(out, dict) else {})}
            except publish.NotConnected as x:
                new = {"status": "waiting", "detail": str(x)}
            except Exception as x:
                new = {"status": "error", "at": time.time(), "detail": f"{x.__class__.__name__}: {x}"[:300]}
            sent.setdefault(e["slug"], {})[plat] = new
    with file_lock(SCHEDULE):
        entries, changed = _entries(), False
        still_due = {e["slug"] for e in due(entries, datetime.now())}
        for i, e in enumerate(entries):
            if e["slug"] not in {t["slug"] for t in todo}:
                continue
            res = dict(e.get("results") or {})
            for plat, new in sent.get(e["slug"], {}).items():
                if res.get(plat, {}).get("status") != "posted" and not _same(res.get(plat) or {}, new):
                    res[plat], changed = new, True
            plats = e.get("platforms") or []
            status = ("posted" if plats and all(res.get(p, {}).get("status") == "posted" for p in plats)
                      else "due" if e["slug"] in still_due else e.get("status"))
            if e.get("status") != status:
                changed = True
            entries[i] = {**e, "results": res, "status": status}
        if changed:
            core.write_json(SCHEDULE, {"entries": entries})
    return changed


async def _post_scheduler() -> None:
    """Every 30 s: post whatever is due. Also runs right after start-up, so a reel whose
    time passed while ReelStudio was closed goes out as soon as it is opened again."""
    said = None
    while True:
        try:
            if await asyncio.to_thread(_dispatch):
                BUS.publish({"type": "planner"})
            said = None
        except Exception as x:                     # a damaged schedule (P1) or a bug: say it once, keep going
            if str(x) != said:
                said = str(x)
                print("post scheduler:", x)
        await asyncio.sleep(30)


@app.get("/api/planner")
def planner():
    return planner_state()


def _change_schedule(change) -> dict:
    """One planner edit: `change(entries) -> entries` under the file's lock; planner.py's
    KeyError / ValueError become "not on the calendar" / the reason."""
    with file_lock(SCHEDULE):
        try:
            entries = change(_entries())
        except KeyError:
            raise HTTPException(404, "that reel is not on the calendar") from None
        except ValueError as e:
            raise HTTPException(400, str(e)[:200]) from None
        core.write_json(SCHEDULE, {"entries": entries})
    BUS.publish({"type": "planner"})
    return planner_state()


@app.post("/api/planner/move")
def planner_move(slug: str = Body(...), day: str = Body(...)):
    from .planner import move
    try:
        to = date.fromisoformat(day)
    except ValueError:
        raise HTTPException(400, "day must be a date like 2026-12-24") from None
    return _change_schedule(lambda entries: move(entries, slug, to, date.today()))


@app.post("/api/planner/entry")
def planner_entry(slug: str = Body(...), platforms: list[str] | None = Body(None), time: str | None = Body(None)):
    from .planner import set_entry
    return _change_schedule(lambda entries: set_entry(entries, slug, platforms, time))


@app.get("/api/finished/{slug}/{what}")
def finished_file(slug: str, what: str, download: bool = False):
    """The approved copy of a reel, for the calendar: its video or a thumbnail.
    download=true sends the video as a file to keep, named after the reel."""
    plain = not slug.startswith(".") and not any(c in slug for c in "/\\\0")
    try:
        if not plain or what not in ("video", "thumb"):
            raise HTTPException(404)
        f = _thumb(slug) if what == "thumb" else FINISHED / slug / f"{slug}.mp4"
        if not f or not f.is_file():
            raise HTTPException(404)
    except (OSError, ValueError, subprocess.SubprocessError):     # a 5000-character name, no ffmpeg, a hung ffmpeg
        raise HTTPException(404) from None
    if download is True and what == "video":
        return _as_download(f, Project(slug).state.get("title"), slug)
    return FileResponse(f)


# ------------------------------------------------------------------ live stream

@app.websocket("/ws")
async def ws(sock: WebSocket):
    await sock.accept()
    q = BUS.subscribe()
    try:
        while True:
            await sock.send_json(await q.get())
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        BUS.unsubscribe(q)


app.mount("/fonts", StaticFiles(directory=ROOT / "assets" / "fonts", check_dir=False), name="fonts")
app.mount("/", StaticFiles(directory=STATIC, html=True), name="static")
