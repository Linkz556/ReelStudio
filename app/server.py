"""ReelStudio web server: REST for actions, WebSocket for the live step stream."""
from __future__ import annotations

import asyncio
import shutil
import subprocess
from pathlib import Path

from fastapi import Body, FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .core import (BUS, FINISHED, INBOX, ROOT, VIDEO_EXT, Project, load_settings,
                   save_settings)
from .llm import available_models
from .pipeline import STEP_NAMES, STEPS, jobs, step_path

app = FastAPI(title="ReelStudio")
STATIC = ROOT / "app" / "static"


@app.on_event("startup")
async def _startup() -> None:
    BUS.attach(asyncio.get_running_loop())
    jobs()
    import threading
    from .llm import ensure_server
    threading.Thread(target=lambda: _try(ensure_server), daemon=True).start()
    # anything left "running"/"queued" by a stop, crash or restart is really stopped
    for p in Project.all():
        if p.state.get("status") in ("running", "queued"):
            for name, s in (p.state.get("steps") or {}).items():
                if s.get("status") == "running":
                    p.step_update(name, status="error", error="interrupted (server stopped)",
                                  ended=p.state.get("updated") or s.get("started"), activity=None)
            p.update(status="error", current_step=None,
                     note="interrupted (server stopped) - use Re-run")
    asyncio.create_task(_gpu_pusher())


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
    p = Project(slug)
    if not p.state_path.exists():
        raise HTTPException(404, "no such project")
    return p


# ------------------------------------------------------------------ state

@app.get("/api/ping")
def ping():
    return {"ok": True}


@app.get("/api/state")
def state():
    j = jobs()
    return {
        "steps": [{"name": n, "title": t, "kind": k} for n, t, k in STEPS],
        "settings": load_settings(),
        "inbox": sorted(p.name for p in INBOX.iterdir() if p.suffix.lower() in VIDEO_EXT),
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
                             timeout=3).stdout.strip().split(", ")
        return {"name": out[0], "used": int(out[1]), "total": int(out[2]), "util": int(out[3])}
    except Exception:
        return {}


@app.post("/api/settings/step")
def set_step_model(step: str = Body(...), model: str = Body(...)):
    s = load_settings()
    s["steps"][step] = model
    save_settings(s)
    return {"ok": True}


@app.post("/api/settings/think")
def set_step_think(step: str = Body(...), think: bool = Body(...)):
    s = load_settings()
    s.setdefault("think", {})[step] = think
    save_settings(s)
    return {"ok": True}


@app.post("/api/settings")
def set_settings(patch: dict = Body(...)):
    s = load_settings()
    for k in ("target_seconds", "keys"):
        if k in patch:
            s[k] = patch[k] if k != "keys" else {**s["keys"], **patch["keys"]}
    save_settings(s)
    return s


# ------------------------------------------------------------------ run

@app.post("/api/run")
def run(files: list[str] | None = Body(None, embed=True)):
    names = files or sorted(p.name for p in INBOX.iterdir() if p.suffix.lower() in VIDEO_EXT)
    started = []
    for name in names:
        src = INBOX / Path(name).name
        if not src.exists():
            continue
        p = Project.create(src)
        jobs().submit(p.slug)
        started.append(p.slug)
    return {"started": started}


@app.get("/api/projects/{slug}")
def project(slug: str):
    p = _project(slug)
    logs = {}
    for name in STEP_NAMES:
        try:
            logs[name] = (step_path(p, name) / "log.txt").read_text()[-20000:]
        except Exception:
            logs[name] = ""
    caption = (p.dir / "caption.md").read_text() if (p.dir / "caption.md").exists() else ""
    return {"state": p.state, "logs": logs, "caption": caption}


@app.get("/api/projects/{slug}/file")
def project_file(slug: str, path: str):
    p = _project(slug)
    f = (p.dir / path).resolve()
    if not str(f).startswith(str(p.dir.resolve())) or not f.is_file():
        raise HTTPException(404)
    return FileResponse(f)


@app.get("/api/projects/{slug}/io/{step}")
def model_io(slug: str, step: str):
    """Every model call this step made: prompt, thinking, reply, timing."""
    import json as _json
    p = _project(slug)
    try:
        f = step_path(p, step) / "model_io.jsonl"
        calls = [_json.loads(l) for l in f.read_text().splitlines() if l.strip()]
    except Exception:
        calls = []
    return {"calls": calls[-60:], "activity": p.state.get("steps", {}).get(step, {}).get("activity")}


@app.get("/api/projects/{slug}/audit")
def audit_report(slug: str):
    """AUDIT.md for this reel (rebuilt now): every decision, its reason, rule and prompt."""
    from fastapi.responses import PlainTextResponse
    from .audit_report import write_report
    p = _project(slug)
    return PlainTextResponse(write_report(p.dir).read_text(), media_type="text/markdown; charset=utf-8")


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
    jobs().submit(slug, step)
    return {"ok": True}


@app.post("/api/projects/{slug}/hook")
def choose_hook(slug: str, hook_id: int = Body(..., embed=True)):
    p = _project(slug)
    p.update(selected_hook=hook_id)
    jobs().submit(slug, "assemble")
    return {"ok": True}


@app.post("/api/projects/{slug}/clips")
def make_clips(slug: str, indices: list[int] = Body(..., embed=True)):
    """Make (more) clips of a long source video: cut each in the background, then queue it."""
    import threading
    from .clips import make_child
    from .core import read_json
    p = _project(slug)
    if p.state.get("kind") != "source":
        raise HTTPException(400, "not a long source video")
    sdir, idir = step_path(p, "split"), step_path(p, "ingest")
    data = read_json(sdir / "split.json") or {}
    clips = data.get("clips", [])
    todo = [i for i in dict.fromkeys(indices) if 0 <= i < len(clips) and not clips[i].get("slug")]
    if not todo:
        return {"queued": []}
    tr = read_json(step_path(p, "transcribe") / "transcript.json")
    fps = load_settings()["fps"]

    def work() -> None:
        for i in todo:
            try:
                jobs().submit(make_child(p, sdir, idir, tr, clips[i], i, fps))
            except Exception as e:
                BUS.publish({"type": "toast", "text": f"clip {i + 1} failed: {e}"})
        BUS.publish({"type": "project", "slug": p.slug, "state": p.state})

    threading.Thread(target=work, daemon=True).start()
    return {"queued": todo}


@app.post("/api/projects/{slug}/caption")
def save_caption(slug: str, text: str = Body(..., embed=True)):
    p = _project(slug)
    (p.dir / "caption.md").write_text(text)
    return {"ok": True}


@app.post("/api/projects/{slug}/approve")
def approve(slug: str):
    p = _project(slug)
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
    p.update(status="rejected", notes=p.state.get("notes", []) + [note] if note else p.state.get("notes", []))
    return {"ok": True}


@app.post("/api/projects/{slug}/open")
def open_in(slug: str, what: str = Body(..., embed=True)):
    p = _project(slug)
    targets = {
        "kdenlive": ["kdenlive", str(p.dir / f"{slug}.kdenlive")],
        "project_folder": ["xdg-open", str(p.dir)],
        "finished_folder": ["xdg-open", str(FINISHED / slug if (FINISHED / slug).exists() else FINISHED)],
    }
    if what not in targets:
        raise HTTPException(400)
    subprocess.Popen(targets[what], start_new_session=True,
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return {"ok": True}


@app.post("/api/open_inbox")
def open_inbox():
    subprocess.Popen(["xdg-open", str(INBOX)], start_new_session=True)
    return {"ok": True}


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


app.mount("/", StaticFiles(directory=STATIC, html=True), name="static")
