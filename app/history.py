"""Cross-video memory so consecutive reels don't look the same."""
from __future__ import annotations

import time

from .core import STATE_DIR, file_lock, read_json, write_json

PATH = STATE_DIR / "history.json"


def recent(exclude_slug: str, n: int, group: str | None = None) -> list[dict]:
    """The last n videos, newest first, without `exclude_slug` - and without its SIBLINGS: the
    other plots of the same clip (`group` = the clip) are the same video told another way, not
    "recent videos" to steer away from.
    Invariants: HR1 no entry has the excluded slug; HR2 with a group, no entry has that group;
    HR3 at most n, newest first."""
    vids = (read_json(PATH, {}) or {}).get("videos", [])
    vids = [v for v in vids if v["slug"] != exclude_slug and not (group and v.get("group") == group)]
    return sorted(vids, key=lambda v: v["ts"], reverse=True)[:n]


def group_of(state: dict) -> str | None:
    """The clip a plot reel belongs to (its siblings share it), else None."""
    g = state.get("plot_of")
    return g if isinstance(g, str) and g else None


def record(slug: str, entry: dict) -> None:
    with file_lock(PATH):
        data = read_json(PATH, {}) or {}
        vids = [v for v in data.get("videos", []) if v["slug"] != slug]
        vids.append({"slug": slug, "ts": time.time(), **entry})
        data["videos"] = vids[-50:]
        write_json(PATH, data)


def hamming(a: str, b: str) -> int:
    return bin(int(a, 16) ^ int(b, 16)).count("1")
