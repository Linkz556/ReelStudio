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
