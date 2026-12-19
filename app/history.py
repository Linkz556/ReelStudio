"""Cross-video memory so consecutive reels don't look the same."""
from __future__ import annotations

import time

from .core import STATE_DIR, file_lock, read_json, write_json

PATH = STATE_DIR / "history.json"


def recent(exclude_slug: str, n: int) -> list[dict]:
    vids = (read_json(PATH, {}) or {}).get("videos", [])
    vids = [v for v in vids if v["slug"] != exclude_slug]
    return sorted(vids, key=lambda v: v["ts"], reverse=True)[:n]


def record(slug: str, entry: dict) -> None:
    with file_lock(PATH):
        data = read_json(PATH, {}) or {}
        vids = [v for v in data.get("videos", []) if v["slug"] != slug]
        vids.append({"slug": slug, "ts": time.time(), **entry})
        data["videos"] = vids[-50:]
        write_json(PATH, data)


def hamming(a: str, b: str) -> int:
    return bin(int(a, 16) ^ int(b, 16)).count("1")
