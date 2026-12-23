"""Step registry, per-step context, and the single background job queue."""
from __future__ import annotations

import importlib
import threading
import time
import traceback
from pathlib import Path
from typing import Any

from . import audit, cancel, gpu, llm
from .core import BUS, Project, load_settings

# (name, title, model-kind or None, module)
STEPS: list[tuple[str, str, str | None]] = [
    ("ingest",       "Ingest",            None),
    ("transcribe",   "Transcribe",        "transcribe"),
    ("split",        "Find Clips",        "llm"),
    ("reframe",      "Reframe 9:16",      None),
    ("plot",         "Plot",              "llm"),
    ("cut",          "Pace & Cut",        None),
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

# Who runs what (docs/plots-and-pacing-plan.md, "Model of the data"):
#   a RECORDING with several topics (kind "source") runs ingest .. split; its clips are made from it
#   a CLIP (kind "clip", one topic) runs ingest .. plot - the steps every plot of it shares
#   a PLOT REEL (kind "reel" with plot_of) runs cut .. post_caption and READS the shared steps in
#     its clip's folder: no copy, no second reframe
#   a reel made before plots existed (kind "reel", no plot_of) keeps the folders it has
SHARED = STEP_NAMES[:STEP_NAMES.index("plot") + 1]
REEL_STEPS = STEP_NAMES[STEP_NAMES.index("cut"):]
RETIRED = ("hooks",)                 # steps of older versions: their folders are still readable


def is_plot_reel(state: dict) -> bool:
    return bool(state.get("plot_of"))


def is_legacy_reel(state: dict) -> bool:
    """A reel made before plots existed: one project that holds every step, hooks included.
    Such a project is kind "reel" - or, older still, has no kind at all but a Hooks step."""
    if state.get("plot_of") or state.get("kind") in ("source", "clip"):
        return False
    return state.get("kind") == "reel" or "hooks" in (state.get("steps") or {})


def owner(project: Project, name: str) -> Project:
    """The project whose folder holds step `name` for `project`: its clip for a shared step of a
    plot reel (found under the clip's current name, should it have been renamed), else itself."""
    st = project.state
    if name in SHARED and is_plot_reel(st):
        clip = current_slug(str(st["plot_of"]))
        if clip and clip != project.slug:
            return Project(clip)
    return project


def find_step_dir(project: Project, name: str) -> Path | None:
    """The folder of step `name` in this project, whatever number it carries: the current one
    (steps/NN_name) or the one an older step order gave it (a reel made before the Plot step has
    05_cut and 06_hooks). Reading never renames anything: opening an old project changes nothing."""
    base = project.dir / "steps"
    if name in STEP_NAMES:
        d = base / f"{STEP_NAMES.index(name) + 1:02d}_{name}"
        if d.is_dir():
            return d
    found = sorted(d for d in base.glob(f"[0-9][0-9]_{name}") if d.is_dir()) if base.is_dir() else []
    return found[0] if found else None


def step_path(project: Project, name: str) -> Path:
    """The folder that holds step `name` for this project (see owner, find_step_dir)."""
    d = find_step_dir(owner(project, name), name)
    if d is None:
        raise FileNotFoundError(f"step output '{name}' missing - run that step first")
    return d


def _remove_stale_dirs(project: Project, keep_retired: bool = False) -> list[str]:
    """Step folders from an older step order (e.g. 03_reframe before 'split' existed, 05_cut
    before 'plot') are renumbered to the current order so their outputs stay usable; folders of
    steps that no longer exist move to steps/_old/ (keep_retired: they stay - a reel made before
    plots existed that is run again in place still shows its hooks). Only ever called when a
    project is RUN (run_project) - never when it is opened, listed or played.
    Returns what it did, for the log."""
    base = project.dir / "steps"
    valid = {f"{i + 1:02d}_{n}" for i, n in enumerate(STEP_NAMES)}
    done: list[str] = []
    for d in sorted(base.glob("[0-9][0-9]_*")) if base.exists() else []:
        if d.name in valid or not d.is_dir():
            continue
        name = d.name[3:]
        if name in RETIRED and keep_retired:
            continue
        target = base / f"{STEP_NAMES.index(name) + 1:02d}_{name}" if name in STEP_NAMES else None
        if target is not None and not target.exists():
            d.rename(target)
            done.append(f"{d.name} -> {target.name}")
        else:
            done.append(f"{d.name} -> _old/{_retire(base, d).name}")
    _fix_artifact_paths(project)
    return done


def _retire(base: Path, d: Path) -> Path:
    """Move a step folder to steps/_old/ under a name that is free (nothing is ever replaced)."""
    import shutil
    (base / "_old").mkdir(exist_ok=True)
    dest, n = base / "_old" / d.name, 2
    while dest.exists():
        dest, n = base / "_old" / f"{d.name}.{n}", n + 1
    shutil.move(str(d), dest)
    return dest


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
    """What each step's run(ctx) receives.
    Every method a step calls to report something (log, status, progress, artifact, decide, a
    model token) first asks whether the job was stopped and raises cancel.Stopped if so: these
    are the places a running step lets go (see app/cancel.py)."""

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
        cancel.check()
        self._log(msg)

    def _log(self, msg: str) -> None:
        """log() without the stop check: for the lines written while a run is being ended."""
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
        audit.write("log", msg=str(msg))
        BUS.publish({"type": "log", "slug": self.project.slug, "step": self.name, "line": line})

    def status(self, msg: str) -> None:
        """Current sub-task, shown live on the step card and in its live view."""
        cancel.check()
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
        if kind != "call_end":                        # a stop ends a model call at its next token;
            cancel.check()                            # the call's record is still written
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
        cancel.check()
        audit.decision(what, choice, why, rule, **evidence)

    def warn(self, msg: str, **evidence) -> None:
        """Something worked, but not the way it should (app/gpu.py: work the graphics card was
        to do ran on the CPU). Told three times: the log, the audit trail, and a line that
        stays on the step's card in the GUI."""
        cancel.check()
        seen = self.project.state.get("steps", {}).get(self.name, {}).get("warnings") or []
        if msg in seen:                               # said once: melt reports every decoder it could not open
            return
        self._log("WARNING: " + msg)
        audit.decision("warning", msg, "the step went on, in a slower or second-best way", "gpu-first", **evidence)
        self.project.step_update(self.name, warnings=seen + [msg])

    def progress(self, frac: float) -> None:
        cancel.check()
        now = time.time()
        if now - self._last_progress > 0.4 or frac >= 1.0:   # throttle UI updates
            self._last_progress = now
            self.project.step_update(self.name, progress=round(float(frac), 3))

    def out(self, step: str) -> Path:
        return step_path(self.project, step)

    def artifact(self, path: Path, label: str | None = None) -> None:
        cancel.check()
        rel = self.project.rel(path)
        arts = self.project.state.get("steps", {}).get(self.name, {}).get("artifacts", [])
        if not any(a["path"] == rel for a in arts):
            arts.append({"path": rel, "label": label or Path(rel).name})
        self.project.step_update(self.name, artifacts=arts)


# --------------------------------------------------------------------------- runner

THINK_DEFAULT = {"split": False, "plot": False, "overlay_plan": True, "overlay_check": False,
                 "post_caption": False}


def project_settings_think(step: str) -> bool:
    return load_settings().get("think", {}).get(step, THINK_DEFAULT.get(step, True))


def _rename_by_topic(project: Project) -> Project:
    """Projects/<date>-<filename> -> Projects/<date>_<topic> once the Plot step knows the topic.
    Done once, and only while no plot reel exists: a reel reads its clip's folder and its
    Kdenlive project names files in it, so a clip that has reels is never moved (RN1)."""
    import shutil
    from .core import PROJECTS, read_json, slugify
    from . import plots
    st = project.state
    topic = str((read_json(step_path(project, "plot") / "plots.json") or {}).get("topic") or "").strip()
    if not topic:
        return project
    if st.get("renamed_from") or st.get("approved_at") or plots.reels_of(project.slug):   # RN1; Finished/ and the calendar use this name
        project.update(title=topic)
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


def upgrade_legacy(project: Project) -> list[str]:
    """A reel made before plots existed is planned again: its project becomes a CLIP. Its shared
    steps (ingest .. reframe) stay; the folders of its old cut, hooks and everything after them
    move to steps/_old/ (nothing is deleted - the old render stays in render/ too), and its
    plots are rendered as plot reels beside it. Returns the lines to put in the log.
    Only ever called when the user re-runs such a reel from Assemble or an earlier step."""
    base = project.dir / "steps"
    moved = []
    for d in sorted(base.glob("[0-9][0-9]_*")) if base.exists() else []:
        if d.name[3:] in REEL_STEPS or d.name[3:] in RETIRED:
            moved.append(f"{d.name} -> _old/{_retire(base, d).name}")
    st = project.state
    project.update(kind="clip", upgraded_from="reel", upgraded_at=time.time(),
                   steps={k: v for k, v in st["steps"].items() if k in SHARED})
    return ["this reel was made before plots existed: it is planned again as a clip, and each plot "
            "becomes its own reel beside it",
            "its old cut, hooks and edit were moved to steps/_old/ (" + ", ".join(moved) + "); the old "
            "render stays in render/" if moved else "it had no old edit to set aside"]


def first_step(state: dict, start: str) -> str:
    """The step a run of this project really starts at, given the one asked for.
    Invariants: FS1 a recording with several topics never runs past Find Clips; FS2 a clip never
    runs past Plot; FS3 a plot reel never runs a shared step (they are its clip's); FS4 any
    other project starts where it was asked to."""
    i = STEP_NAMES.index(start)
    if state.get("kind") == "source":
        return STEP_NAMES[min(i, STEP_NAMES.index("split"))]
    if is_plot_reel(state):
        return STEP_NAMES[max(i, STEP_NAMES.index("cut"))]
    if state.get("kind") == "clip" or (is_legacy_reel(state) and i <= STEP_NAMES.index("assemble")):
        return STEP_NAMES[min(i, STEP_NAMES.index("plot"))]
    return start


def _next_local_model(i: int, keep: tuple[str, ...]) -> str | None:
    """The llama.cpp model the step after step number `i` runs (None: it runs none, or there
    is no next step)."""
    for name, _title, kind in STEPS[i + 1:]:
        if name in keep:
            continue
        spec = (load_settings().get("steps") or {}).get(name) or ""
        if kind not in ("llm", "vision") or spec.partition(":")[0] not in (llm.LOCAL, "lmstudio"):
            return None
        try:
            return llm.resolve(spec).partition(":")[2] or None
        except Exception:
            return spec.partition(":")[2] or None
    return None


def run_project(project: Project, start: str = "ingest", keep: tuple[str, ...] = ()) -> None:
    """Run every step this project runs, from `start` on (first_step: a recording stops after
    Find Clips, a clip after Plot, a plot reel runs Pace & Cut .. Post Caption). Steps named in
    `keep` that already finished are left exactly as they are (e.g. keep=("reframe",) plans a
    clip again without framing it again).
    A reel made before plots existed is run in place from Overlay Plan or later; from an earlier
    step it is planned again (upgrade_legacy) - both said in the log.
    A stop (JobQueue.stop) ends the run at the step it is in: that step and the project become
    "stopped" - see _step_stopped. A step that had already finished stays "done"."""
    st = project.state
    legacy = is_legacy_reel(st)
    start = first_step(st, start)
    start_i = STEP_NAMES.index(start)
    if cancel.stopped():                              # stopped before it began: nothing is reset
        mark_stopped(project.slug, start)
        return
    notes: list[str] = []
    in_place = legacy and start_i > STEP_NAMES.index("plot")
    if legacy and not in_place:
        notes += upgrade_legacy(project)
    elif legacy:
        notes.append("this reel was made before plots existed: it is run again in place, with the cut "
                     "and hook it already has (re-run from Assemble or earlier to plan it as plots)")
    keep = tuple(k for k in keep if (project.state.get("steps", {}).get(k) or {}).get("status") == "done")
    renumbered = _remove_stale_dirs(project, keep_retired=in_place)
    if renumbered:
        notes.append("step folders of an older step order were renumbered: " + ", ".join(renumbered))
    mine = REEL_STEPS if is_plot_reel(st) else STEP_NAMES
    # reset this step and everything after it (except the kept ones)
    for name in STEP_NAMES[start_i:]:
        if name in keep or name not in mine:
            continue
        project.step_update(name, status="pending", progress=0, error=None,
                            artifacts=[], started=None, ended=None, warnings=[])
    project.update(status="running", current_step=start)

    for i, (name, title, _kind) in enumerate(STEPS):
        if i < start_i or name in keep:
            continue
        if cancel.stopped():                          # between two steps: the next one never starts
            mark_stopped(project.slug, name)
            _write_audit_report(project)
            return
        ctx = Ctx(project, i + 1, name)
        think = bool(project_settings_think(name))
        audit.begin(ctx.dir, name, ctx.model if _kind else None, think, ctx.settings)   # archives the last run
        ctx.log_path.write_text("", encoding="utf-8")
        llm.set_sink(ctx.model_io)
        llm.set_think(think)
        gpu.bind(ctx)                                 # warnings and "waiting for the GPU" go to this step
        t_step = time.time()
        project.update(current_step=name)
        project.step_update(name, status="running", started=time.time(),
                            model=ctx.model if _kind else None)
        try:
            ctx.log(f"── {title} ──")
            for note in notes:
                ctx.log("note: " + note)
            notes = []
            gpu.wait_for_interactive()                # interactive wins: never start while someone is being answered
            mod = importlib.import_module(f"app.steps.{name}")
            mod.run(ctx)
            # a step that emptied the model server for its own GPU work, or used another model
            # than the one the interactive apps expect: put theirs back (unless the next step
            # loads its own right away)
            if llm.changed_server():
                llm.restore_home(ctx.log, _next_local_model(i, keep))
        except cancel.Stopped:
            _step_stopped(project, ctx, name, t_step)
            return
        except Exception as e:
            if cancel.stopped():                      # e.g. "ffmpeg failed" - because we ended it
                _step_stopped(project, ctx, name, t_step)
                return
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
        if name == "plot":                            # a clip ends here: its plots are the reels
            _finish_clip(project, ctx, i)
            return

    project.update(status="awaiting_review", current_step=None)
    _write_audit_report(project)
    BUS.publish({"type": "review_ready", "slug": project.slug})


def _finish_clip(project: Project, ctx: Ctx, i: int) -> None:
    """The Plot step is done: name the clip's folder after its topic (before any reel points at
    it, RN1), make one reel project per plot that is not weak, and queue them. A weak-ending
    plot is held: it is rendered only when the user asks (POST .../plots/{id}/render)."""
    from . import plots
    try:
        project = _rename_by_topic(project)
    except Exception as e:
        ctx._log(f"could not rename project folder: {e}")
    if project is not ctx.project:                 # the folder moved: the log moved with it
        ctx = Ctx(project, i + 1, STEP_NAMES[i])
    for later in STEP_NAMES[i + 1:]:
        project.step_update(later, status="skipped", progress=0)
    made: list[str] = []
    try:
        made = plots.make_reels(project, log=ctx._log)
    except Exception as e:
        ctx._log(f"could not make the plot reels: {e}")
        traceback.print_exc()
    project.update(status="plotted", current_step=None, kind="clip")
    for slug in made:
        jobs().submit(slug, "cut")
    BUS.publish({"type": "plot_done", "slug": project.slug, "reels": made})
    _write_audit_report(project)


RECORDS = ("log.txt", "model_io.jsonl", "audit.jsonl")


def discard_partial(step_dir: Path, since: float) -> list[str]:
    """Remove what a stopped step wrote into its own folder since `since`, so that a half-written
    file is never taken for a finished one when the step runs again (it runs from scratch).
    Kept: the records of the run (log, model I/O, audit) and history/ (AU2), and every file
    older than `since` (a finished output of an earlier run). Only ever looks inside `step_dir`
    - raw footage lives in source/ or the Inbox and is out of reach (ST6). Returns the names."""
    gone = []
    for p in sorted(step_dir.rglob("*")):
        rel = p.relative_to(step_dir)
        if rel.parts[0] == "history" or rel.name in RECORDS and len(rel.parts) == 1:
            continue
        try:
            if p.is_file() and p.stat().st_mtime >= since:
                p.unlink()
                gone.append(rel.as_posix())
        except OSError:
            continue
    return gone


def _step_stopped(project: Project, ctx: Ctx, name: str, t_step: float) -> None:
    """The step `name` was stopped while running: wait for the programs it started to be gone
    (they may still be writing), drop its half-made outputs, and say so on the step and the
    project. Nothing here can raise Stopped again."""
    token = cancel.current()
    if token is not None and not token.exited():
        ctx._log("a program this step started has not exited yet")
    gone = discard_partial(ctx.dir, t_step - 1)
    ctx._log(cancel.NOTE + (f" - dropped the unfinished {', '.join(gone[:8])}" + (" ..." if len(gone) > 8 else "")
                            if gone else ""))
    audit.end("stopped", time.time() - t_step)
    mark_stopped(project.slug, name)
    _write_audit_report(project)


def mark_stopped(slug: str, step: str | None = None) -> None:
    """The project is "stopped" (by the user, not by an error), remembering the step to start
    again from; a step still marked running becomes "stopped" with no artifacts and no error."""
    p = Project(current_slug(slug) or slug)
    st = p.state
    for name, s in st.get("steps", {}).items():
        if s.get("status") == "running":
            p.step_update(name, status="stopped", error=None, progress=0, artifacts=[],
                          ended=time.time(), activity=None)
            step = step or name
    step = step if step in STEP_NAMES else st.get("current_step") if st.get("current_step") in STEP_NAMES else "ingest"
    p.update(status="stopped", current_step=step, stopped_step=step, note=cancel.NOTE)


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
      Q4  a job whose project no longer exists is dropped, never re-created
    Stopping (tests/test_stop.py; the mechanism is app/cancel.py):
      ST1 once stop() has been called for a project it is never shown "running": it is
          "stopping" while its thread is still inside something that cannot be interrupted,
          and "stopped" from the moment nothing runs for it
      ST2 a stopped WAITING project is no longer in the queue, and no file of it was touched
          (only project.json says "stopped")
      ST3 stopping the running job lets the next waiting one start; the order of the others
          is unchanged (Q3)
      ST4 every program the stopped job started has exited within cancel.GRACE + 2 seconds
      ST5 stop() of a project that is neither running nor waiting changes nothing and returns
          None; a second stop of a job that is already stopping returns "stopping"
      ST6 stop never deletes raw footage: it removes nothing outside the stopped step's own
          steps/NN_name folder"""

    def __init__(self) -> None:
        cancel.install()
        self._cv = threading.Condition()
        self._waiting: list[tuple[str, str]] = []
        self.current: str | None = None
        self._token: cancel.CancelToken | None = None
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

    def stop(self, slug: str) -> str | None:
        """Stop `slug`. Returns what it was: "queued" (taken out of the waiting list, now
        "stopped"), "running" (told to stop: "stopping" until its thread lets go, then
        "stopped"), "stopping" (it was told already) or None (neither running nor waiting)."""
        slug = current_slug(slug) or slug
        token = None
        with self._cv:
            mine = [(s, st) for s, st in self._waiting if (current_slug(s) or s) == slug]
            self._waiting = [j for j in self._waiting if j not in mine]                     # ST2
            if self.current == slug and self._token is not None:
                if self._token.cancelled:
                    return "stopping"
                token = self._token
                token.previous = Project(slug).state.get("status")
                Project(slug).update(status="stopping", note=cancel.NOTE)                   # ST1
            elif mine:
                mark_stopped(slug, mine[0][1])
            else:
                return None
        if token is None:
            return "queued"
        token.cancel()                                                                      # ST4
        return "running"

    def wait_until_idle(self, slug: str, timeout: float) -> bool:
        """True once `slug` is neither running nor waiting (waits up to `timeout` seconds)."""
        t0 = time.time()
        while self.busy(current_slug(slug) or slug):
            if time.time() - t0 >= timeout:
                return False
            time.sleep(0.05)
        return True

    def _worker(self) -> None:
        while True:
            with self._cv:
                while not self._waiting:
                    self._cv.wait()
                slug, start = self._waiting.pop(0)
                slug = current_slug(slug) or ""
                self.current = slug or None
                self._token = token = cancel.CancelToken()
            ended = True                                                  # False: it raised
            try:
                if slug:                                                  # Q4
                    with cancel.bind(token):
                        run_project(Project(slug), start)
            except cancel.Stopped:
                ended = False
            except Exception as e:
                ended = False
                if not token.cancelled:
                    traceback.print_exc()
                    _mark_failed(slug, e)
            finally:
                gpu.bind(None)
                try:
                    llm.restore_home()                                    # also after a job that failed or was stopped
                except Exception:
                    traceback.print_exc()
                with self._cv:
                    slug = self.current or slug                           # renamed while it ran
                    self.current = self._token = None
                if token.cancelled:
                    token.exited()                                        # ST4, also for a job that ignored the flag
                    self._settle(slug, token, ended)
                    with self._cv:                                        # asked for again meanwhile: it waits
                        if slug and any(s == slug for s, _ in self._waiting) and current_slug(slug) == slug:
                            Project(slug).update(status="queued")

    @staticmethod
    def _settle(slug: str, token: cancel.CancelToken, ended: bool) -> None:
        """ST1: a job that was told to stop has ended - whatever it left on the project, it
        does not go on saying "running" or "stopping". (A run that finished in the same instant
        as the stop keeps the status it finished with.)"""
        try:
            if not slug or not current_slug(slug):
                return
            status = Project(current_slug(slug)).state.get("status")
            if status == "stopping" and ended and token.previous not in (None, "running", "queued", "stopping"):
                Project(current_slug(slug)).update(status=token.previous, note=None)
            elif status in ("running", "stopping"):
                mark_stopped(slug)
        except Exception:                   # e.g. project.json is damaged: it says so already
            traceback.print_exc()


JOBS: Any = None


def jobs() -> JobQueue:
    global JOBS
    if JOBS is None:
        JOBS = JobQueue()
    return JOBS
