"""Post planner: which approved reel goes out on which day.

Pure scheduling math (no IO) - the server keeps the entries in Finished/schedule.json.

An entry is {"slug", "day": "YYYY-MM-DD", "time": "HH:MM", "status": "scheduled"|"posted",
"platforms": [...], "auto": bool}. Approved reels are placed automatically on the first free
day; the user can then drag them to any day that has not passed.

Invariants
  FS1  first_day(now, t) is today while t has not passed yet today, otherwise tomorrow.
  SY1  after sync every approved slug has exactly one entry.
  SY2  an entry whose reel is no longer approved is dropped - unless it was already posted, or the
       reel is held: approved once and now being made again (it keeps its day and its video).
       A held reel without an entry gets none.
  SY3  entries that survive sync are unchanged (a manual move is never undone).
  SY4  a new entry lands on a day >= first.
  SY5  a new entry never makes a day hold more than per_day entries.
  SY6  new entries keep approval order: a later approval never lands on an earlier day.
  SY7  sync is idempotent.
  HO1  hand_over puts a new reel in the entry of the reel it replaces: same day, time, platforms and
       place in the list; every other entry is unchanged.
  HO2  hand_over changes nothing when there is no such entry, when the new reel already has one,
       or when any platform has posted it.
  MO1  move changes only the moved entry's day (and marks it manual).
  MO2  move refuses a day before today, an unknown slug, and a posted entry.
  MO3  move refuses a day past the planning horizon (today + AHEAD days).
  WI1  window(today) starts on CAL_START (or today's month, if earlier) and ends on today + AHEAD.
  WI2  the months listed cover every day of the window, in order, without gaps or repeats.
  SE1  set_entry changes only the named entry, only platforms/time; platforms stay a subset of PLATFORMS.
  DU1  due(entries, now) = the scheduled entries whose day + time is not after now, oldest first.
  DU2  a posted entry is never due again.
  EN1  valid_entry(e) is true only for an entry every function here (and the server) can use
       without re-checking: a dict whose slug is one plain folder name, day a real date, time
       HH:MM, platforms (if any) a list within PLATFORMS, results (if any) a dict of dicts.
       Whatever else it is given - any JSON value at all - it answers False, never raises.
  CF1  clean_settings(raw) always returns usable settings: per_day an int >= 1, post_time HH:MM,
       platforms a non-empty list within PLATFORMS; anything unusable becomes its default.
"""
from __future__ import annotations

from collections import Counter
from datetime import date, datetime, timedelta
from typing import Collection

PLATFORMS = ("instagram", "youtube", "x")
CAL_START = date(2026, 12, 1)       # the calendar opens on December 2026
AHEAD = 90                          # and always reaches 90 days past today
DEFAULTS = {"per_day": 1, "post_time": "18:00", "platforms": list(PLATFORMS)}


def parse_hhmm(text: str) -> tuple[int, int]:
    h, m = (int(x) for x in str(text).split(":"))
    if not (0 <= h < 24 and 0 <= m < 60):
        raise ValueError(f"bad time {text!r}")
    return h, m


def valid_entry(e) -> bool:
    """EN1: is this stored entry usable as it is? (schedule.json is a file people can edit)"""
    if not isinstance(e, dict):
        return False
    slug, plats, results = e.get("slug"), e.get("platforms", []), e.get("results", {})
    if not isinstance(slug, str) or not slug or slug in (".", "..") or any(c in slug for c in "/\\\0"):
        return False
    try:
        if not isinstance(e.get("day"), str) or date.fromisoformat(e["day"]).isoformat() != e["day"]:
            return False
        if not isinstance(e.get("time"), str):
            return False
        parse_hhmm(e["time"])
    except ValueError:
        return False
    return (isinstance(plats, list) and all(isinstance(p, str) and p in PLATFORMS for p in plats)
            and isinstance(results, dict) and all(isinstance(r, dict) for r in results.values()))


def clean_settings(raw) -> dict:
    """CF1: the "planner" block of the settings, with every unusable value replaced by its default."""
    raw = raw if isinstance(raw, dict) else {}
    out = {**DEFAULTS, "platforms": list(PLATFORMS)}
    n = raw.get("per_day")
    if isinstance(n, int) and not isinstance(n, bool) and 1 <= n <= 50:
        out["per_day"] = n
    try:
        if isinstance(raw.get("post_time"), str):
            h, m = parse_hhmm(raw["post_time"])
            out["post_time"] = f"{h:02d}:{m:02d}"
    except ValueError:
        pass
    plats = raw.get("platforms")
    if isinstance(plats, list) and any(p in plats for p in PLATFORMS):
        out["platforms"] = [p for p in PLATFORMS if p in plats]
    return out


def first_day(now: datetime, post_time: str) -> date:
    """FS1: the earliest day a new post can still go out at post_time."""
    h, m = parse_hhmm(post_time)
    return now.date() if (now.hour, now.minute) < (h, m) else now.date() + timedelta(days=1)


def sync(entries: list[dict], approved: list[str], first: date, per_day: int = 1,
         post_time: str = "18:00", platforms: list[str] | tuple = PLATFORMS,
         held: Collection[str] = ()) -> list[dict]:
    """Bring the schedule in line with the approved reels (SY1-SY7).
    `approved` is in approval order (oldest first); `held` reels keep the entry they have."""
    per_day = max(1, int(per_day))
    ok = set(approved)
    kept, seen = [], set()
    for e in entries:
        if e["slug"] in seen:                                   # SY1: one entry per reel
            continue
        if e["slug"] in ok or e["slug"] in held or e.get("status") == "posted":      # SY2
            kept.append(e)
            seen.add(e["slug"])
    load = Counter(e["day"] for e in kept)
    day = first
    out = list(kept)                                            # SY3: survivors untouched
    for slug in approved:
        if slug in seen:
            continue
        while load[day.isoformat()] >= per_day:                 # SY4/SY5/SY6: walk forward only
            day += timedelta(days=1)
        out.append({"slug": slug, "day": day.isoformat(), "time": post_time,
                    "status": "scheduled", "platforms": list(platforms), "auto": True})
        load[day.isoformat()] += 1
        seen.add(slug)
    return out


def hand_over(entries: list[dict], old: str, new: str) -> list[dict]:
    """HO1/HO2: the reel `new` takes the calendar slot of `old`, the reel it was made to replace."""
    if any(e["slug"] == new for e in entries):
        return entries
    def posted(e):
        return e.get("status") == "posted" or any(r.get("status") == "posted" for r in (e.get("results") or {}).values())
    return [{**e, "slug": new} if e["slug"] == old and not posted(e) else e for e in entries]


def window(today: date, start: date = CAL_START, ahead: int = AHEAD) -> tuple[date, date]:
    """WI1: first and last day the calendar shows."""
    return min(start, today.replace(day=1)), today + timedelta(days=ahead)


def months(first: date, last: date) -> list[tuple[int, int]]:
    """WI2: (year, month) for every month touching [first, last]."""
    out, y, m = [], first.year, first.month
    while (y, m) <= (last.year, last.month):
        out.append((y, m))
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def set_entry(entries: list[dict], slug: str, platforms=None, time: str | None = None) -> list[dict]:
    """SE1: choose where / when one reel goes out."""
    if not any(e["slug"] == slug for e in entries):
        raise KeyError(slug)
    patch = {}
    if platforms is not None:
        bad = [p for p in platforms if p not in PLATFORMS]
        if bad:
            raise ValueError(f"unknown platform {bad[0]!r}")
        patch["platforms"] = [p for p in PLATFORMS if p in platforms]
    if time is not None:
        h, m = parse_hhmm(time)
        patch["time"] = f"{h:02d}:{m:02d}"
    return [{**e, **patch} if e["slug"] == slug else e for e in entries]


def due(entries: list[dict], now: datetime) -> list[dict]:
    """DU1/DU2: reels whose posting moment has arrived and that are not posted yet."""
    def at(e):
        h, m = parse_hhmm(e["time"])
        return datetime.fromisoformat(e["day"]).replace(hour=h, minute=m)
    return sorted((e for e in entries if e.get("status") != "posted" and at(e) <= now), key=at)


def move(entries: list[dict], slug: str, day: date, today: date, ahead: int = AHEAD) -> list[dict]:
    """MO1-MO3: put one scheduled reel on another day."""
    if day < today:
        raise ValueError("that day has already passed")
    if day > today + timedelta(days=ahead):
        raise ValueError(f"the calendar plans {ahead} days ahead - pick an earlier day")
    hit = [e for e in entries if e["slug"] == slug]
    if not hit:
        raise KeyError(slug)
    if hit[0].get("status") == "posted":
        raise ValueError("already posted - it can't be moved")
    return [{**e, "day": day.isoformat(), "auto": False, "status": "scheduled"} if e["slug"] == slug else e
            for e in entries]
