"""Overlay plan rules (_enforce) with realistic model output: value titles and diagrams only.

Run:  .venv/bin/python -m pytest -q tests/test_overlay_plan.py
"""
from __future__ import annotations

from app.steps.overlay_plan import _enforce

CFG = {"min_gap": 2.0, "max_gap": 5.0, "max_fullscreen": 2, "max_terminal": 2}


def _words(text: str, start: float, step: float = 0.3) -> list[dict]:
    return [{"w": w, "s": start + i * step, "e": start + i * step + 0.25} for i, w in enumerate(text.split())]


WORDS = (_words("So models being different in the amount of parameters and what they're built upon", 34.0)
         + _words("that could be like you choosing your class", 39.0))


def test_echo_titles_and_unknown_diagrams_are_dropped_value_diagrams_kept():
    logs = []
    plan = _enforce([
        {"start": 36.5, "end": 39.5, "layout": "mid_left", "kind": "ai", "prompt": "vortex",
         "label": "AMOUNT OF PARAMETERS"},                                        # echo of the speech
        {"start": 34.5, "end": 37.0, "layout": "top", "kind": "diagram", "label": "PARAMETERS",
         "spec": {"type": "big_number", "value": "UNKNOWN", "unit": "PARAMETERS"}},  # the clip-2 card
        {"start": 39.5, "end": 42.5, "layout": "full", "kind": "diagram", "label": "MODEL = GAME CLASS",
         "spec": {"type": "mapping", "heading": "Models are classes",
                  "rows": [{"from": "game class", "to": "AI model"},
                           {"from": "character stats", "to": "parameters"}]}},
    ], 60.0, CFG, logs.append, WORDS)
    assert [o["label"] for o in plan] == ["MODEL = GAME CLASS"]
    assert plan[0]["kind"] == "diagram" and plan[0]["layout"] != "full"       # diagrams live in windows
    assert plan[0]["spec"]["rows"][0] == {"from": "GAME CLASS", "to": "AI MODEL"}
    assert any("repeats the speech" in m for m in logs)
    assert any("drop diagram" in m for m in logs)


def test_short_value_titles_on_images_are_kept():
    plan = _enforce([{"start": 1.0, "end": 3.5, "layout": "top", "kind": "web", "query": "graphics card",
                      "label": "CHECK VRAM FIRST"}], 30.0, CFG, lambda m: None,
                    _words("before you pick your model you need to know what hardware you have", 0.5))
    assert [o["label"] for o in plan] == ["CHECK VRAM FIRST"]


# --------------------------------------------------------------------------- the pace of a reel (PC1, PC2, PL1)
# docs/overlay-readability-plan.md: some reels show one window at a time, long enough to read
# (focus), others move fast with two at once (fast). _enforce keeps the plan to the pace.

from hypothesis import given, settings as hsettings, strategies as st  # noqa: E402

from app.layout_rules import MAX_DELAY, PACES, pace_of  # noqa: E402
from app.steps.overlay_plan import FIRST_START, PAIR  # noqa: E402

_TOPICS = ["graphics card", "server rack", "laptop", "robot arm", "memory chip", "power supply", "cooling fan",
           "data center", "keyboard", "network switch", "hard drive", "monitor wall"]


@st.composite
def _model_plan(draw):
    n = draw(st.integers(0, 12))
    topics = draw(st.permutations(_TOPICS))
    items = []
    for i in range(n):
        s = draw(st.floats(-2, 62))
        items.append({"start": s, "end": s + draw(st.floats(-1, 8)),
                      "layout": draw(st.sampled_from(["top", "top_left", "top_right", "mid_left", "mid_right", "full", "x"])),
                      "kind": draw(st.sampled_from(["web", "ai"])), "query": topics[i], "prompt": topics[i],
                      "label": f"TOPIC {i}"})
    return items


@hsettings(max_examples=200, deadline=None)
@given(_model_plan(), st.sampled_from(["focus", "fast"]), st.floats(8, 60))
def test_enforce_keeps_the_pace_PC1_PC2_PL1(items, pace, dur):
    plan = _enforce(items, dur, CFG, lambda m: None, [], pace)
    rule = PACES[pace]
    for o in plan:
        assert FIRST_START <= o["start"] < o["end"] <= dur - 0.2 + 0.006                 # PL1 (times have 2 decimals)
        assert rule["min_show"] - 0.011 <= o["end"] - o["start"] <= 4.0 + 0.011          # PC1 / PC2: time to read
        at_once = [x for x in plan if x["start"] <= o["start"] < x["end"]]               # on screen as it starts
        assert len(at_once) <= rule["max_live"]                                          # one at a time / two
        for x in at_once:
            if x is not o:                                                               # two at once (fast only):
                assert o["layout"] != "full" and x["layout"] != "full"                   # never beside a full screen
                assert {o["layout"], x["layout"]} & {"mid_left", "mid_right"}            # one above the other
                assert {o["layout"], x["layout"]} & {"top", "top_left", "top_right"}
    assert sum(o["layout"] == "full" for o in plan) <= CFG["max_fullscreen"]


def test_focus_makes_an_overlapping_overlay_wait_or_go():
    items = [{"start": 2.0, "end": 5.0, "layout": "top", "kind": "web", "query": "graphics card", "label": "THE CARD"},
             {"start": 4.0, "end": 6.0, "layout": "top", "kind": "web", "query": "server rack", "label": "THE RACK"},
             {"start": 12.0, "end": 16.0, "layout": "top", "kind": "web", "query": "laptop", "label": "THE LAPTOP"},
             {"start": 13.0, "end": 15.0, "layout": "top", "kind": "web", "query": "robot arm", "label": "THE ARM"}]
    focus = _enforce(items, 40.0, CFG, lambda m: None, [], "focus")
    assert [(o["label"], o["start"], o["end"]) for o in focus] == [
        ("THE CARD", 2.0, 5.0), ("THE RACK", 5.0, 7.5),          # waited 1 s, stays 2.5 s
        ("THE LAPTOP", 12.0, 16.0)]                              # THE ARM would wait 3 s (> MAX_DELAY): dropped
    assert MAX_DELAY == 1.5
    fast = _enforce(items, 40.0, CFG, lambda m: None, [], "fast")
    assert [o["label"] for o in fast] == ["THE CARD", "THE RACK", "THE LAPTOP", "THE ARM"]
    assert fast[1]["start"] == 4.0 and fast[1]["layout"] == PAIR["top"]      # beside the first, lower down


def test_pace_setting_and_the_models_answer():
    assert pace_of("auto", "fast") == "fast" and pace_of("auto", "focus") == "focus"
    assert pace_of("auto", None) == pace_of("auto", "quick") == pace_of(None, None) == "focus"   # missing / invalid
    assert pace_of("fast", "focus") == "fast" and pace_of("focus", "fast") == "focus"           # the setting decides
    from app import core
    assert core.load_settings()["overlays"]["pace"] == "auto"                                   # the default
