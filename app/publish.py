"""Posting a reel to a platform. One adapter per platform in planner.PLATFORMS.

No account is connected yet (the connection step comes next), so every adapter raises
NotConnected and nothing is ever sent. The scheduler (server._dispatch) records that as
"waiting for account" on the calendar and tries again later.
"""
from __future__ import annotations

from pathlib import Path

NAMES = {"instagram": "Instagram Reels", "youtube": "YouTube Shorts", "x": "X"}


class NotConnected(Exception):
    pass


def connected(platform: str) -> bool:
    return False                                   # filled in by the account-connection step


def post(platform: str, video: Path, caption: str) -> dict:
    """Upload `video` with `caption`; returns {"id": ..., "url": ...} once adapters exist."""
    if not connected(platform):
        raise NotConnected(f"connect {NAMES.get(platform, platform)} to post automatically")
    raise NotImplementedError(platform)
