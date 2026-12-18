"""Shared paths, settings, project state and the live event bus."""
from __future__ import annotations

import asyncio
import json
import re
import threading
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent          # .../ReelStudio
INBOX = ROOT / "Inbox"
PROJECTS = ROOT / "Projects"
FINISHED = ROOT / "Finished"
CONFIG = ROOT / "config" / "settings.json"
STATE_DIR = ROOT / ".reelstudio"                        # history, logs
ASSETS = ROOT / "assets"                                # fonts, workflows
FONTS = ASSETS / "fonts"

for d in (INBOX, PROJECTS, FINISHED, STATE_DIR):
    d.mkdir(parents=True, exist_ok=True)

VIDEO_EXT = {".mp4", ".mov", ".mkv", ".m4v", ".webm", ".avi"}

_settings_lock = threading.Lock()


def load_settings() -> dict:
    with _settings_lock:
        return json.loads(CONFIG.read_text())


def save_settings(data: dict) -> None:
    with _settings_lock:
        tmp = CONFIG.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2))
        tmp.replace(CONFIG)


def slugify(name: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "-", name).strip("-").lower()
    return s[:48] or "reel"


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False))
    tmp.replace(path)


def read_json(path: Path, default: Any = None) -> Any:
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return default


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

        self.loop.call_soon_threadsafe(_push)


BUS = EventBus()


# --------------------------------------------------------------------------- project

class Project:
    """A folder in Projects/<slug>/ plus its project.json state file."""

    def __init__(self, slug: str) -> None:
        self.slug = slug
        self.dir = PROJECTS / slug
        self.state_path = self.dir / "project.json"
        self._lock = threading.Lock()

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
