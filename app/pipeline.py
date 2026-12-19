"""Step registry, per-step context, and the single background job queue."""
from __future__ import annotations

import importlib
import threading
import time
import traceback
from pathlib import Path
from typing import Any

from . import audit, llm
from .core import BUS, Project, load_settings

# (name, title, model-kind or None, module)
STEPS: list[tuple[str, str, str | None]] = [
    ("ingest",       "Ingest",            None),
    ("transcribe",   "Transcribe",        "transcribe"),
    ("split",        "Find Clips",        "llm"),
    ("reframe",      "Reframe 9:16",      None),
    ("cut",          "Clip & Cut",        "llm"),
    ("hooks",        "Hooks",             "llm"),
    ("assemble",     "Assemble",          None),
    ("overlay_plan", "Overlay Plan",      "llm"),
    ("overlays",     "Overlays",          "image"),
    ("overlay_check", "Overlay Check",    "vision"),
    ("captions",     "Synced Captions",   None),
    ("motion",       "Motion Graphics",   None),
    ("kdenlive",     "Kdenlive Project",  None),
    ("render",       "Render",            None),
    ("post_caption", "Post Caption",      "llm"),
]
STEP_NAMES = [s[0] for s in STEPS]


def step_path(project: Project, name: str) -> Path:
    """Exact folder for a step at its current position (steps/NN_name)."""
    d = project.dir / "steps" / f"{STEP_NAMES.index(name) + 1:02d}_{name}"
    if not d.exists():
        raise FileNotFoundError(f"step output '{name}' missing - run that step first")
    return d


def _remove_stale_dirs(project: Project) -> None:
    """Step folders from an older step order (e.g. 03_reframe before 'split' existed) are
    renumbered to the current order so their outputs stay usable; folders of steps that no
    longer exist move to steps/_old/."""
    import shutil
    base = project.dir / "steps"
    valid = {f"{i + 1:02d}_{n}" for i, n in enumerate(STEP_NAMES)}
    for d in sorted(base.glob("[0-9][0-9]_*")) if base.exists() else []:
        if d.name in valid:
            continue
        name = d.name[3:]
        target = base / f"{STEP_NAMES.index(name) + 1:02d}_{name}" if name in STEP_NAMES else None
        if target is not None and not target.exists():
            d.rename(target)
        else:
            (base / "_old").mkdir(exist_ok=True)
            shutil.move(str(d), base / "_old" / d.name)
    _fix_artifact_paths(project)


def _fix_artifact_paths(project: Project) -> None:
    """Point recorded artifacts (steps/NN_name/...) at the current step numbers."""
    st = project.state
    changed = False
    for name, s in (st.get("steps") or {}).items():
        if name not in STEP_NAMES:
            continue
        want = f"steps/{STEP_NAMES.index(name) + 1:02d}_{name}/"
        for a in s.get("artifacts") or []:
            p = a.get("path", "")
            if p.startswith("steps/") and f"_{name}/" in p and not p.startswith(want):
                a["path"] = want + p.split(f"_{name}/", 1)[1]
                changed = True
    if changed:
        project.update(steps=st["steps"])


class Ctx:
    """What each step's run(ctx) receives."""

    def __init__(self, project: Project, index: int, name: str) -> None:
        self.project = project
        self.index = index
        self.name = name
        self.settings = load_settings()
        self.dir = project.step_dir(index, name)
        self.log_path = self.dir / "log.txt"
        self._last_progress = 0.0
        self._call: dict | None = None        # model call in progress (for model_io.jsonl)
        self._buf: dict[str, str] = {}        # streamed text waiting to be sent to the GUI
        self._last_flush = 0.0

    @property
    def model(self) -> str | None:
        return self.settings["steps"].get(self.name)

    def log(self, msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
        audit.write("log", msg=str(msg))
        BUS.publish({"type": "log", "slug": self.project.slug, "step": self.name, "line": line})

    def status(self, msg: str) -> None:
        """Current sub-task, shown live on the step card and in its live view."""
        self.project.step_update(self.name, activity=msg)
        BUS.publish({"type": "io", "slug": self.project.slug, "step": self.name,
                     "kind": "status", "text": msg})

    # -- live model I/O (installed as the llm sink while this step runs) ----
    def _flush(self) -> None:
        for kind, text in self._buf.items():
            if text:
                BUS.publish({"type": "io", "slug": self.project.slug, "step": self.name,
                             "kind": kind, "text": text})
        self._buf = {}
        self._last_flush = time.time()

    def model_io(self, kind: str, payload) -> None:
        import json as _json
        if kind == "status":
            self.status(payload)
            return
        if kind == "call_start":
            self._flush()
            self._call = {"t": time.time(), **payload, "think_text": "", "output": ""}
            BUS.publish({"type": "io", "slug": self.project.slug, "step": self.name,
                         "kind": "call_start", "call": {k: v for k, v in self._call.items()}})
            self.status(f"asking {payload.get('model')}")
        elif kind in ("think", "output"):
            if self._call is not None:
                self._call["think_text" if kind == "think" else "output"] += payload
            self._buf[kind] = self._buf.get(kind, "") + payload
            if time.time() - self._last_flush > 0.25:
                self._flush()
        elif kind == "call_end":
            self._flush()
            if self._call is not None:
                self._call.update(payload)
                with (self.dir / "model_io.jsonl").open("a", encoding="utf-8") as f:
                    f.write(_json.dumps(self._call, ensure_ascii=False) + "\n")
                self._calls = getattr(self, "_calls", 0) + 1
                audit.write("model", call=self._calls, model=self._call.get("model"),
                            image=self._call.get("image"), think=self._call.get("think"),
                            seconds=round(float(self._call.get("seconds") or 0), 2),
                            error=self._call.get("error"), prompt_chars=len(self._call.get("prompt") or ""),
                            output_chars=len(self._call.get("output") or ""),
                            detail=f"model_io.jsonl line {self._calls}")
            BUS.publish({"type": "io", "slug": self.project.slug, "step": self.name,
                         "kind": "call_end", "info": payload})
            self._call = None

    def decide(self, what: str, choice, why: str, rule: str | None = None, **evidence) -> None:
        """Record a decision in the audit trail (audit.jsonl) - see app/audit.py."""
        audit.decision(what, choice, why, rule, **evidence)

    def progress(self, frac: float) -> None:
        now = time.time()
        if now - self._last_progress > 0.4 or frac >= 1.0:   # throttle UI updates
            self._last_progress = now
            self.project.step_update(self.name, progress=round(float(frac), 3))

    def out(self, step: str) -> Path:
        return step_path(self.project, step)

    def artifact(self, path: Path, label: str | None = None) -> None:
        rel = self.project.rel(path)
        arts = self.project.state.get("steps", {}).get(self.name, {}).get("artifacts", [])
        if not any(a["path"] == rel for a in arts):
            arts.append({"path": rel, "label": label or Path(rel).name})
        self.project.step_update(self.name, artifacts=arts)


# --------------------------------------------------------------------------- runner

THINK_DEFAULT = {"split": False, "cut": True, "hooks": False, "overlay_plan": True, "overlay_check": False,
                 "post_caption": False}


def project_settings_think(step: str) -> bool:
    return load_settings().get("think", {}).get(step, THINK_DEFAULT.get(step, True))


def _rename_by_topic(project: Project) -> Project:
    """Projects/<date>-<filename> -> Projects/<date>_<topic> once Clip & Cut knows the topic."""
    import shutil
    from .core import PROJECTS, read_json, slugify
    st = project.state
    topic = (read_json(step_path(project, "cut") / "cuts.json") or {}).get("topic", "").strip()
    if not topic:
        return project
    short = topic.split(":", 1)[1] if ":" in topic and len(topic.split(":", 1)[1].strip()) > 8 else topic
    date = time.strftime("%Y-%m-%d", time.localtime(st.get("created", time.time())))
    base = f"{date}_{slugify(short)[:40].strip('-')}"
    new, n = base, 2
    while (PROJECTS / new).exists() and new != project.slug:
        new, n = f"{base}-{n}", n + 1
    if new == project.slug:
        project.update(title=topic)
        return project
    old = project.slug
    shutil.move(str(project.dir), PROJECTS / new)
    p = Project(new)
    src = st.get("source_path", "")
    p.update(slug=new, title=topic, renamed_from=old,
             source_path=src.replace(f"/{old}/", f"/{new}/"))
    if JOBS is not None and JOBS.current == old:
        JOBS.current = new
    if p.state.get("parent"):
        from .clips import relink_renamed
        relink_renamed(p, old)
    BUS.publish({"type": "renamed", "old": old, "new": new, "title": topic})
    return p


def run_project(project: Project, start: str = "ingest", keep: tuple[str, ...] = ()) -> None:
    """Run every step from `start` to the end. Steps named in `keep` that already finished are
    left exactly as they are (e.g. keep=("cut", "hooks") re-renders a reel with new overlays or
    framing without asking the LLM for new cuts or hooks)."""
    # a long video's own project only ever runs up to Find Clips (its clips are the reels)
    if project.state.get("kind") == "source" and STEP_NAMES.index(start) > STEP_NAMES.index("split"):
        start = "split"
    start_i = STEP_NAMES.index(start)
    keep = tuple(k for k in keep if (project.state.get("steps", {}).get(k) or {}).get("status") == "done")
    _remove_stale_dirs(project)
    # reset this step and everything after it (except the kept ones)
    for name in STEP_NAMES[start_i:]:
        if name in keep:
            continue
        project.step_update(name, status="pending", progress=0, error=None,
                            artifacts=[], started=None, ended=None)
    project.update(status="running", current_step=start)

    for i, (name, title, _kind) in enumerate(STEPS):
        if i < start_i or name in keep:
            continue
        ctx = Ctx(project, i + 1, name)
        think = bool(project_settings_think(name))
        audit.begin(ctx.dir, name, ctx.model if _kind else None, think, ctx.settings)   # archives the last run
        ctx.log_path.write_text("", encoding="utf-8")
        llm.set_sink(ctx.model_io)
        llm.set_think(think)
        t_step = time.time()
        project.update(current_step=name)
        project.step_update(name, status="running", started=time.time(),
                            model=ctx.model if _kind else None)
        ctx.log(f"── {title} ──")
        try:
            mod = importlib.import_module(f"app.steps.{name}")
            mod.run(ctx)
        except Exception as e:
            from .tools import explain
            reason = explain(e) or str(e) or e.__class__.__name__
            ctx.log("ERROR: " + (explain(e) or "".join(traceback.format_exception_only(type(e), e)).strip()))
            ctx.log(traceback.format_exc())
            project.step_update(name, status="error", error=reason, ended=time.time())
            project.update(status="error", current_step=name)
            audit.end("error", time.time() - t_step, reason)
            _write_audit_report(project)
            return
        audit.end("done", time.time() - t_step)
        project.step_update(name, status="done", progress=1.0, ended=time.time(), activity=None)
        if name == "cut":
            try:
                project = _rename_by_topic(project)
            except Exception as e:
                ctx.log(f"could not rename project folder: {e}")
        if name == "split" and project.state.get("kind") == "source":
            for later in STEP_NAMES[i + 1:]:
                project.step_update(later, status="skipped", progress=0)
            new = project.state.get("new_children") or []
            project.update(status="split", current_step=None, new_children=[])
            for slug in new:
                jobs().submit(slug)
            BUS.publish({"type": "split_done", "slug": project.slug, "children": new})
            _write_audit_report(project)
            return

    project.update(status="awaiting_review", current_step=None)
    _write_audit_report(project)
    BUS.publish({"type": "review_ready", "slug": project.slug})


def _write_audit_report(project: Project) -> None:
    try:
        from .audit_report import write_report
        write_report(project.dir)
    except Exception:
        traceback.print_exc()


def current_slug(slug: str) -> str | None:
    """The folder a project lives in now: `slug` itself, or the name it was given after
    Clip & Cut (a queued job can still carry the old name). None when it is gone."""
    from .core import PROJECTS
    if (PROJECTS / slug / "project.json").exists():
        return slug
    for p in Project.all():
        if p.state.get("renamed_from") == slug:
            return p.slug
    return None


def _mark_failed(slug: str, exc: Exception) -> None:
    """R3: a run that ended for a reason no step caught (settings that cannot be read, a step
    folder that cannot be made, a full disk) still ends as "error" with the reason on the
    project and on the step it was at - never left showing "running" with nothing running."""
    from .tools import explain
    reason = explain(exc) or str(exc) or type(exc).__name__
    try:
        p = Project(current_slug(slug) or slug)
        step = p.state.get("current_step")
        if step in STEP_NAMES and p.state["steps"].get(step, {}).get("status") in ("pending", "running"):
            p.step_update(step, status="error", error=reason, ended=time.time(), activity=None)
        p.update(status="error", note=reason)
    except Exception:                       # e.g. project.json itself is damaged: it says so already
        traceback.print_exc()
    BUS.publish({"type": "toast", "text": f"{slug} stopped: {reason}"})


class JobQueue:
    """One job at a time - the GPU can't share 16 GB between steps anyway.
    Invariants (tests/test_state_and_queue.py):
      Q1  a project is in the waiting list at most once
      Q2  submitting a project that already waits keeps the EARLIER start step (nothing it
          was going to redo is skipped)
      Q3  jobs run one at a time, in submission order
      Q4  a job whose project no longer exists is dropped, never re-created"""

    def __init__(self) -> None:
        self._cv = threading.Condition()
        self._waiting: list[tuple[str, str]] = []
        self.current: str | None = None
        threading.Thread(target=self._worker, daemon=True).start()

    def submit(self, slug: str, start: str = "ingest") -> bool:
        """Queue `slug` from step `start`. Returns False when the project does not exist."""
        slug = current_slug(slug) or ""
        if not slug:
            return False
        with self._cv:
            for i, (s, st) in enumerate(self._waiting):
                if s == slug:                                             # Q1, Q2
                    if STEP_NAMES.index(start) < STEP_NAMES.index(st):
                        self._waiting[i] = (slug, start)
                    break
            else:
                self._waiting.append((slug, start))
            if slug != self.current:
                Project(slug).update(status="queued")
            self._cv.notify()
        return True

    def pending(self) -> list[str]:
        with self._cv:
            return [s for s, _ in self._waiting]

    def busy(self, slug: str) -> bool:
        """True while `slug` is running or waiting."""
        with self._cv:
            return slug == self.current or any(s == slug for s, _ in self._waiting)

    def _worker(self) -> None:
        while True:
            with self._cv:
                while not self._waiting:
                    self._cv.wait()
                slug, start = self._waiting.pop(0)
                slug = current_slug(slug) or ""
                self.current = slug or None
            try:
                if slug:                                                  # Q4
                    run_project(Project(slug), start)
            except Exception as e:
                traceback.print_exc()
                _mark_failed(slug, e)
            finally:
                with self._cv:
                    self.current = None


JOBS: Any = None


def jobs() -> JobQueue:
    global JOBS
    if JOBS is None:
        JOBS = JobQueue()
    return JOBS
