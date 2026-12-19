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

VIDEO_EXT = {".mp4", ".mov", ".mkv", ".m4v", ".webm", ".avi"}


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
        return read_json(self.state_path, {}) or {}

    def update(self, **fields: Any) -> dict:
        with self._lock:
            st = self.state
            st.update(fields)
            st["updated"] = time.time()
            write_json(self.state_path, st)
        BUS.publish({"type": "project", "slug": self.slug, "state": st})
        return st

    def step_update(self, step: str, **fields: Any) -> None:
        with self._lock:
            st = self.state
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

    def find_step_dir(self, name: str) -> Path:
        base = self.dir / "steps"
        for d in sorted(base.glob(f"*_{name}")):
            return d
        raise FileNotFoundError(f"step output '{name}' missing - run that step first")

    def rel(self, path: Path) -> str:
        return str(Path(path).resolve().relative_to(self.dir.resolve()))

    @staticmethod
    def create(source: Path) -> "Project":
        base = time.strftime("%Y-%m-%d") + "-" + slugify(source.stem)
        slug, n = base, 2
        while (PROJECTS / slug).exists():
            slug, n = f"{base}-{n}", n + 1
        p = Project(slug)
        p.dir.mkdir(parents=True)
        p.update(slug=slug, source_name=source.name, source_path=str(source),
                 status="queued", created=time.time(), steps={}, selected_hook=None,
                 notes=[])
        return p

    @staticmethod
    def all() -> list["Project"]:
        out = [Project(d.name) for d in PROJECTS.iterdir()
               if d.is_dir() and (d / "project.json").exists()]
        return sorted(out, key=lambda p: p.state.get("created", 0), reverse=True)
