"""Property tests for app/planner.py - every invariant in its docstring (FS1 ... DU2, EN1, CF1)."""
from datetime import date, datetime, timedelta

import pytest
from hypothesis import given, strategies as st

from app.planner import (AHEAD, PLATFORMS, clean_settings, due, first_day, hand_over, months, move, parse_hhmm, set_entry,
                         sync, valid_entry, window)

D0 = date(2026, 12, 17)
slugs = st.lists(st.sampled_from([f"r{i}" for i in range(12)]), unique=True, max_size=12)
days = st.integers(0, 20).map(lambda k: (D0 + timedelta(days=k)).isoformat())


@st.composite
def schedules(draw):
    """An existing schedule (some manual, some posted) plus the approved list."""
    have = draw(slugs)
    entries = [{"slug": s, "day": draw(days), "time": "18:00",
                "status": draw(st.sampled_from(["scheduled", "posted"])), "platforms": [], "auto": False}
               for s in have]
    approved = draw(st.permutations(draw(slugs)))
    return entries, list(approved)


@given(st.datetimes(min_value=datetime(2026, 1, 1), max_value=datetime(2027, 12, 31)),
       st.integers(0, 23), st.integers(0, 59))
def test_FS1_first_day(now, h, m):
    d = first_day(now, f"{h}:{m:02d}")
    assert d == (now.date() if (now.hour, now.minute) < (h, m) else now.date() + timedelta(days=1))


@given(schedules(), st.integers(1, 3))
def test_SY_sync(sched, per_day):
    entries, approved = sched
    out = sync(entries, approved, D0, per_day)
    by = {}
    for e in out:
        by.setdefault(e["slug"], []).append(e)
    assert all(len(v) == 1 for v in by.values())                                   # SY1
    for s in approved:
        assert s in by                                                              # SY1
    for e in out:                                                                   # SY2
        assert e["slug"] in approved or e["status"] == "posted"
    old = {e["slug"]: e for e in entries}
    new = [e for e in out if e["slug"] not in old]
    for e in out:
        if e["slug"] in old:
            assert e == old[e["slug"]]                                              # SY3
    for e in new:
        assert e["day"] >= D0.isoformat()                                           # SY4
        assert sum(1 for x in new if x["day"] == e["day"]) + sum(
            1 for x in out if x["slug"] in old and x["day"] == e["day"]) <= per_day # SY5 strictly for new ones
    order = [e["day"] for s in approved for e in new if e["slug"] == s]
    assert order == sorted(order)                                                   # SY6
    assert sync(out, approved, D0, per_day) == out                                  # SY7


@given(schedules(), st.integers(-5, 100))
def test_MO_move(sched, k):
    entries, approved = sched
    out = sync(entries, approved, D0)
    if not out:
        return
    e = out[0]
    day = D0 + timedelta(days=k)
    if k < 0 or e["status"] == "posted" or k > AHEAD:
        with pytest.raises(ValueError):                                             # MO2
            move(out, e["slug"], day, D0)
        return
    moved = move(out, e["slug"], day, D0)
    assert moved[0] == {**e, "day": day.isoformat(), "auto": False}                 # MO1
    assert moved[1:] == out[1:]                                                     # MO1


def test_MO2_unknown_slug():
    with pytest.raises(KeyError):
        move([], "nope", D0, D0)


def test_example_fills_one_per_day():
    out = sync([], ["a", "b", "c"], D0)
    assert [e["day"] for e in out] == ["2026-12-17", "2026-12-18", "2026-12-19"]
    out = move(out, "a", D0 + timedelta(days=1), D0)          # stack a onto b's day
    out = sync(out, ["a", "b", "c", "d"], D0)
    assert [e["day"] for e in out][-1] == "2026-12-17"       # d takes the day a freed


@given(st.dates(min_value=date(2026, 12, 1), max_value=date(2030, 12, 31)))
def test_WI_window(today):
    first, last = window(today)
    assert first == date(2026, 12, 1) and last == today + timedelta(days=90)           # WI1
    ms = months(first, last)
    assert ms[0] == (2026, 12) and ms[-1] == (last.year, last.month)                   # WI2
    for (y1, m1), (y2, m2) in zip(ms, ms[1:]):
        assert (y2, m2) == ((y1 + 1, 1) if m1 == 12 else (y1, m1 + 1))                 # WI2 no gaps


@given(schedules(), st.lists(st.sampled_from(PLATFORMS)), st.integers(0, 23), st.integers(0, 59))
def test_SE1_set_entry(sched, plats, h, m):
    out = sync(*sched, D0)
    if not out:
        return
    new = set_entry(out, out[-1]["slug"], plats, f"{h}:{m}")
    assert new[:-1] == out[:-1]
    assert set(new[-1]["platforms"]) == set(plats) and new[-1]["time"] == f"{h:02d}:{m:02d}"
    assert {k: v for k, v in new[-1].items() if k not in ("platforms", "time")} == \
           {k: v for k, v in out[-1].items() if k not in ("platforms", "time")}


@given(schedules(), st.datetimes(min_value=datetime(2026, 12, 10), max_value=datetime(2027, 1, 20)))
def test_DU_due(sched, now):
    out = sync(*sched, D0)
    got = due(out, now)
    want = [e for e in out if e["status"] != "posted"
            and datetime.fromisoformat(f'{e["day"]}T{e["time"]}') <= now]
    assert sorted(map(id, got)) == sorted(map(id, want))                               # DU1/DU2
    keys = [(e["day"], e["time"]) for e in got]
    assert keys == sorted(keys)


# any JSON value at all, leaning towards the shapes a hand-edited file would have
KEYS = ["slug", "day", "time", "status", "platforms", "results", "per_day", "post_time", "x"]
scalars = (st.none() | st.booleans() | st.integers() | st.floats(allow_nan=False) | st.text(max_size=8)
           | st.sampled_from(["r1", "../x", "a/b", "..", "", "2026-12-24", "2026-13-40", "2026-12-1", "18:00", "9:5",
                              "25:00", "teatime", "instagram", "x", "myspace", "posted"]))
anything = st.recursive(scalars, lambda inner: st.lists(inner, max_size=4)
                        | st.dictionaries(st.sampled_from(KEYS), inner, max_size=7), max_leaves=14)


@given(anything)
def test_EN1_any_value_is_judged_without_raising_and_a_valid_one_needs_no_more_checks(v):
    if not valid_entry(v):                                    # never raises, whatever it is given
        return
    assert v["slug"] not in ("", ".", "..") and not set(v["slug"]) & set("/\\\0")   # one plain folder name
    assert set(v.get("platforms", [])) <= set(PLATFORMS)
    # ... and every function takes it as it is
    due([v], datetime(2030, 1, 1))
    assert sync([v], [v["slug"]], D0) == [v]
    set_entry([v], v["slug"], ["x"], "7:30")
    if v.get("status") != "posted":
        move([v], v["slug"], D0, D0)


@given(schedules(), st.integers(1, 3))
def test_EN1_everything_the_planner_writes_is_valid(sched, per_day):
    entries, approved = sched
    out = sync(entries, approved, D0, per_day)
    assert all(valid_entry(e) for e in out)
    for e in out:
        assert all(valid_entry(x) for x in set_entry(out, e["slug"], ["instagram"], "6:05"))
        if e["status"] != "posted":
            assert all(valid_entry(x) for x in move(out, e["slug"], D0 + timedelta(days=3), D0))


@pytest.mark.parametrize("bad", [None, [], "x", {}, {"slug": "a"}, {"slug": 5, "day": "2026-12-24", "time": "18:00"},
                                 {"slug": "../a", "day": "2026-12-24", "time": "18:00"},
                                 {"slug": "a", "day": "tomorrow", "time": "18:00"},
                                 {"slug": "a", "day": "2026-12-24", "time": "25:00"},
                                 {"slug": "a", "day": "2026-12-24", "time": 18},
                                 {"slug": "a", "day": "2026-12-24", "time": "18:00", "platforms": ["myspace"]},
                                 {"slug": "a", "day": "2026-12-24", "time": "18:00", "platforms": "x"},
                                 {"slug": "a", "day": "2026-12-24", "time": "18:00", "results": {"x": "posted"}}])
def test_EN1_examples_that_are_refused(bad):
    assert valid_entry(bad) is False


@given(anything)
def test_CF1_settings_are_always_usable(raw):
    c = clean_settings(raw)
    assert type(c["per_day"]) is int and c["per_day"] >= 1
    assert parse_hhmm(c["post_time"]) and c["platforms"] and set(c["platforms"]) <= set(PLATFORMS)
    out = sync([], ["a", "b"], first_day(datetime(2026, 12, 17, 12), c["post_time"]),
               c["per_day"], c["post_time"], c["platforms"])
    assert all(valid_entry(e) for e in out)


def test_CF1_good_values_are_kept_and_bad_ones_become_defaults():
    assert clean_settings({"per_day": 2, "post_time": "7:05", "platforms": ["x", "instagram"]}) == \
        {"per_day": 2, "post_time": "07:05", "platforms": ["instagram", "x"]}
    assert clean_settings({"per_day": "many", "post_time": "teatime", "platforms": []}) == \
        {"per_day": 1, "post_time": "18:00", "platforms": list(PLATFORMS)}
    assert clean_settings({"per_day": True})["per_day"] == 1


@given(schedules(), slugs, st.integers(1, 3))
def test_SY2_a_held_reel_keeps_its_entry_and_never_gains_one(sched, held, per_day):
    entries, approved = sched
    out = {e["slug"]: e for e in sync(entries, approved, D0, per_day, held=held)}
    old = {e["slug"]: e for e in entries}
    for s in held:
        assert out.get(s) == old.get(s) or s in approved
    for s in out:
        assert s in approved or s in held or old[s]["status"] == "posted"


@given(schedules(), st.sampled_from([f"r{i}" for i in range(12)]), st.sampled_from(["new", "r3"]), st.booleans())
def test_HO_hand_over(sched, old, new, partly_posted):
    entries, _ = sched
    if partly_posted:
        entries = [{**e, "results": {"x": {"status": "posted"}}} for e in entries]
    out = hand_over(entries, old, new)
    e = next((e for e in entries if e["slug"] == old), None)
    if e is None or partly_posted or e["status"] == "posted" or any(x["slug"] == new for x in entries):
        assert out == entries                                                       # HO2
    else:
        assert out == [{**x, "slug": new} if x is e else x for x in entries]        # HO1
