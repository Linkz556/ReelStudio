"""ReelStudio web server: REST for actions, WebSocket for the live step stream."""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path

from fastapi import Body, FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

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
    pusher = asyncio.create_task(_gpu_pusher())
    yield
    pusher.cancel()
    BUS.loop = None


def _mark_interrupted(p: Project) -> None:
    st = p.state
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


def _inbox_videos() -> list[str]:
    """Videos waiting in Inbox/. A file stays there until its project's ingest step moves it, so
    one that a queued or running project already owns is not offered (or started) again."""
    INBOX.mkdir(parents=True, exist_ok=True)       # the user may have deleted the folder
    taken = {Path(p.state.get("source_path", "")) for p in Project.all()
             if p.state.get("status") in ("queued", "running")}
    return sorted(p.name for p in INBOX.iterdir()
                  if p.is_file() and p.suffix.lower() in VIDEO_EXT and not p.name.startswith(".")
                  and p not in taken)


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
    return {
        "steps": [{"name": n, "title": t, "kind": k} for n, t, k in STEPS],
        "settings": _public(load_settings()),
        "inbox": _inbox_videos(),
        "projects": [p.state for p in Project.all()],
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
        free = _inbox_videos()
        for name in ([Path(f).name for f in files] if files else free):
            if name not in free:
                continue
            p = Project.create(INBOX / name)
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


@app.post("/api/projects/{slug}/hook")
def choose_hook(slug: str, hook_id: int = Body(..., embed=True)):
    p = _project(slug)
    try:
        options = (core.read_json(step_path(p, "hooks") / "hooks.json") or {}).get("options", [])
    except FileNotFoundError:
        options = []
    if hook_id not in [h.get("id") for h in options]:
        raise HTTPException(400, "no such hook for this project")
    _not_busy(slug)
    p.update(selected_hook=hook_id)
    jobs().submit(slug, "assemble")
    return {"ok": True}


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
    p.update(status="approved", finished_path=str(dest))
    return {"ok": True, "path": str(dest)}


@app.post("/api/projects/{slug}/reject")
def reject(slug: str, note: str = Body("", embed=True)):
    p = _project(slug)
    _not_busy(slug)                                # the pipeline would overwrite the status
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
