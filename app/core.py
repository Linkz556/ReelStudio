"""Shared paths, settings, project state and the live event bus."""
from __future__ import annotations

import asyncio
import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent          # .../ReelStudio (the code)
# Where footage, projects, logs and your own settings live. Default: next to the code.
# Set REELSTUDIO_HOME to keep them elsewhere (another disk, or a throwaway folder in tests).
DATA = Path(os.environ.get("REELSTUDIO_HOME") or ROOT).expanduser().resolve()
INBOX = DATA / "Inbox"
PROJECTS = DATA / "Projects"
FINISHED = DATA / "Finished"
CONFIG = ROOT / "config" / "settings.json"              # defaults, tracked in git, never written
LOCAL_CONFIG = DATA / "config" / "settings.local.json"  # your changes (GUI + hand edits), untracked
STATE_DIR = DATA / ".reelstudio"                        # history, logs
ASSETS = ROOT / "assets"                                # fonts, workflows
FONTS = ASSETS / "fonts"

for d in (INBOX, PROJECTS, FINISHED, STATE_DIR):
    d.mkdir(parents=True, exist_ok=True)

VIDEO_EXT = {".mp4", ".mov", ".mkv", ".m4v", ".webm", ".avi",
             ".insv", ".lrv"}       # Insta360 X-series: 360 footage + its low-resolution proxy (app/insta360.py)


# --------------------------------------------------------------------------- files

_locks: dict[str, threading.RLock] = {}
_locks_guard = threading.Lock()


def file_lock(path: Path) -> threading.RLock:
    """One process-wide lock per file, so every read-modify-write of that file is serialised
    (a lock held by a Project *instance* protects nothing: each caller builds its own)."""
    key = os.path.abspath(path)
    with _locks_guard:
        return _locks.setdefault(key, threading.RLock())


def write_json(path: Path, data: Any) -> None:
    """Atomic: readers see the old file or the new one, never half of it. The temp name is
    unique per writer, so two threads writing the same file cannot steal each other's temp."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    deadline = time.monotonic() + 5.0
    while True:
        try:
            tmp.replace(path)
            return
        except PermissionError:          # Windows: a reader has the target open right now
            if time.monotonic() > deadline:
                tmp.unlink(missing_ok=True)
                raise
            time.sleep(0.005)


def read_json(path: Path, default: Any = None) -> Any:
    deadline = time.monotonic() + 5.0
    while True:
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError, UnicodeDecodeError):
            return default
        except PermissionError:          # Windows: a writer is replacing it right now
            if time.monotonic() > deadline:
                raise                    # never report a file that exists as "missing"
            time.sleep(0.005)


# --------------------------------------------------------------------------- settings

class SettingsError(RuntimeError):
    """config/settings.json or settings.local.json cannot be used; the message says how to fix it."""


def deep_merge(base: Any, over: Any) -> Any:
    """`over` laid on `base`: dicts merge key by key, anything else is replaced.
    Invariants (tests/test_settings.py):
      M1  deep_merge(b, {}) == b
      M2  deep_merge(b, deep_diff(b, x)) == x   for dicts b, x where x keeps every key of b
      M3  neither argument is modified"""
    if isinstance(base, dict) and isinstance(over, dict):
        out = {k: deep_merge(v, over[k]) if k in over else _copy(v) for k, v in base.items()}
        out.update({k: _copy(v) for k, v in over.items() if k not in base})
        return out
    return _copy(over)


def deep_diff(base: dict, data: dict) -> dict:
    """The smallest overlay d with deep_merge(base, d) == data (keys of `data` only)."""
    out: dict = {}
    for k, v in data.items():
        if k not in base:
            out[k] = _copy(v)
        elif isinstance(v, dict) and isinstance(base[k], dict):
            d = deep_diff(base[k], v)
            if d:
                out[k] = d
        elif v != base[k]:
            out[k] = _copy(v)
    return out


def _copy(v: Any) -> Any:
    return json.loads(json.dumps(v))


def _read_settings_file(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise SettingsError(f"{path} is not valid JSON (line {e.lineno}: {e.msg}). Fix that line, or "
                            + ("delete the file to go back to the defaults." if path == LOCAL_CONFIG
                               else "restore it with `git checkout config/settings.json`.")) from None
    if not isinstance(data, dict):
        raise SettingsError(f"{path} must contain a JSON object")
    return data


def default_settings() -> dict:
    if not CONFIG.exists():
        raise SettingsError(f"{CONFIG} is missing - restore it with `git checkout config/settings.json`")
    return _read_settings_file(CONFIG)


def load_settings() -> dict:
    """The defaults (config/settings.json) with your own changes (settings.local.json) on top."""
    with file_lock(LOCAL_CONFIG):
        base = default_settings()
        return deep_merge(base, _read_settings_file(LOCAL_CONFIG)) if LOCAL_CONFIG.exists() else base


def save_settings(data: dict) -> None:
    """Store only what differs from the defaults, in the untracked settings.local.json - so
    `git pull` never conflicts with choices made in the GUI and new defaults still arrive."""
    with file_lock(LOCAL_CONFIG):
        write_json(LOCAL_CONFIG, deep_diff(default_settings(), data))


def slugify(name: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "-", name).strip("-").lower()
    return s[:48] or "reel"


# --------------------------------------------------------------------------- events

class EventBus:
    """Thread-safe broadcaster: pipeline threads publish, websocket clients receive."""

    def __init__(self) -> None:
        self.loop: asyncio.AbstractEventLoop | None = None
        self.queues: set[asyncio.Queue] = set()

    def attach(self, loop: asyncio.AbstractEventLoop) -> None:
        self.loop = loop

    def subscribe(self) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=2000)
        self.queues.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        self.queues.discard(q)

    def publish(self, event: dict) -> None:
        event.setdefault("ts", time.time())
        if not self.loop:
            return

        def _push() -> None:
            for q in list(self.queues):
                if q.full():
                    try:
                        q.get_nowait()
                    except asyncio.QueueEmpty:
                        pass
                q.put_nowait(event)

        try:
            self.loop.call_soon_threadsafe(_push)
        except RuntimeError:             # the server is shutting down: nobody is listening
            self.loop = None


BUS = EventBus()


# --------------------------------------------------------------------------- project

class StateError(RuntimeError):
    """A project's project.json cannot be read, so it will not be changed; the message says what to do."""


# project.json is read in ONE place. It is a file the user can edit, copy or lose power on,
# so it is input, not memory. Invariants (tests/test_backend_robustness.py, R2):
#   S1  whatever the file holds, `state` is a dict with slug == the folder name, `steps` a
#       dict of dicts, `status` text and `created` a number - callers never re-check
#   S2  a file that cannot be read as a JSON object is NEVER written to: the state shown
#       is {"status": "error", "damaged": True, ...} and update()/step_update() raise
#   S3  no file yet -> {} (a project being created)
def read_state(folder: Path, to_change: bool = False) -> dict:
    path, slug = Path(folder) / "project.json", Path(folder).name
    if not path.exists():
        return {}
    st = read_json(path, None)
    if not isinstance(st, dict):
        why = (f"Projects/{slug}/project.json is damaged (not a JSON object). Fix the file, or "
               "delete it and drop the video into Inbox again - nothing was overwritten.")
        if to_change:
            raise StateError(why)
        return {"slug": slug, "source_name": slug, "status": "error", "damaged": True,
                "note": why, "steps": {}, "created": 0}
    st["slug"] = slug
    steps = st.get("steps")
    st["steps"] = {k: v for k, v in steps.items() if isinstance(v, dict)} if isinstance(steps, dict) else {}
    if not isinstance(st.get("status"), str):
        st["status"] = "error"
    if isinstance(st.get("created"), bool) or not isinstance(st.get("created"), (int, float)):
        st["created"] = 0
    for key, kind in (("notes", list), ("children", dict)):
        if key in st and not isinstance(st[key], kind):
            st[key] = kind()
    return st


class Project:
    """A folder in Projects/<slug>/ plus its project.json state file."""

    def __init__(self, slug: str) -> None:
        self.slug = slug
        self.dir = PROJECTS / slug
        self.state_path = self.dir / "project.json"
        self._lock = file_lock(self.state_path)

    # -- state ---------------------------------------------------------------
    @property
    def state(self) -> dict:
        return read_state(self.dir)

    def update(self, **fields: Any) -> dict:
        with self._lock:
            st = read_state(self.dir, to_change=True)
            st.update(fields)
            st["updated"] = time.time()
            write_json(self.state_path, st)
        BUS.publish({"type": "project", "slug": self.slug, "state": st})
        return st

    def step_update(self, step: str, **fields: Any) -> None:
        with self._lock:
            st = read_state(self.dir, to_change=True)
            st.setdefault("steps", {}).setdefault(step, {}).update(fields)
            st["updated"] = time.time()
            write_json(self.state_path, st)
        BUS.publish({"type": "step", "slug": self.slug, "step": step,
                     "data": st["steps"][step]})

    # -- paths ---------------------------------------------------------------
    def step_dir(self, index: int, name: str) -> Path:
        d = self.dir / "steps" / f"{index:02d}_{name}"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def rel(self, path: Path) -> str:
        return str(Path(path).resolve().relative_to(self.dir.resolve()))

    @staticmethod
    def create(source: Path, insta360: dict | None = None) -> "Project":
        """A new queued project for the video `source`. insta360: the files of an Insta360
        recording ({"masters": [...], "proxy": name or None, ...}, names beside `source`) - the
        ingest step moves all of them (nothing is stitched: app/reel360.py)."""
        base = time.strftime("%Y-%m-%d") + "-" + slugify(source.stem)
        slug, n = base, 2
        while (PROJECTS / slug).exists():
            slug, n = f"{base}-{n}", n + 1
        p = Project(slug)
        p.dir.mkdir(parents=True)
        p.update(slug=slug, source_name=source.name, source_path=str(source),
                 status="queued", created=time.time(), steps={}, selected_hook=None,
                 notes=[], **({"insta360": insta360} if insta360 else {}))
        return p

    @staticmethod
    def all() -> list["Project"]:
        out = [Project(d.name) for d in PROJECTS.iterdir()
               if d.is_dir() and (d / "project.json").exists()]
        return sorted(out, key=lambda p: p.state["created"], reverse=True)
