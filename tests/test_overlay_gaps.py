"""Never more than 10 s with nothing on screen: planner gap fill, checker rescue and hold.
Fake model, no GPU.  Run:  .venv/bin/python -m pytest -q tests/test_overlay_gaps.py
"""
from __future__ import annotations

import app.steps.overlay_plan as plan_step
from app.overlay_rules import uncovered
from app.steps.overlay_check import _hold_gaps, _rescue_gaps

CFG = {"min_gap": 2.0, "max_gap": 5.0, "max_silence": 10.0, "max_fullscreen": 2, "max_terminal": 2}


class Ctx:
    model = "fake:model"

    def __init__(self):
        self.logs = []

    def log(self, m):
        self.logs.append(m)


def _words(dur):
    return [{"w": f"word{i}", "s": i * 0.4, "e": i * 0.4 + 0.3} for i in range(int(dur / 0.4))]


def test_planner_fills_the_clip2_interim_hole(monkeypatch):
    """Clip 2 interim: the plan had nothing before 26.7 s. The gap-fill round must fill it."""
    asked = []

    def fake_chat(model, system, user, log=None, **kw):
        asked.append(user)
        wins = [l for l in user.splitlines() if l.startswith("window")]
        out = []
        for i, line in enumerate(wins):
            a = float(line.split(": ")[1].split("-")[0])
            out.append({"window": i, "start": a, "end": a + 3, "layout": "top", "kind": "web",
                        "query": f"photo {i}", "label": f"IDEA NUMBER {i}"})
        return {"overlays": out}

    monkeypatch.setattr(plan_step, "chat_json", fake_chat)
    plan = [{"start": 26.7, "end": 30.7, "layout": "top", "kind": "web", "query": "gpu", "label": "MODEL = CLASS"},
            {"start": 36.1, "end": 39.0, "layout": "top", "kind": "web", "query": "ram", "label": "STRENGTHS"},
            {"start": 43.0, "end": 47.0, "layout": "top", "kind": "web", "query": "crash", "label": "RISKS"}]
    ctx = Ctx()
    out = plan_step._fill_gaps(ctx, plan, 48.8, CFG, _words(48.8))
    assert asked, "the planner never asked to fill the hole"
    assert uncovered([(o["start"], o["end"]) for o in out], 48.8, 10.0) == []
    assert not any("WARNING" in m for m in ctx.logs)


def test_planner_warns_when_the_model_cannot_fill(monkeypatch):
    monkeypatch.setattr(plan_step, "chat_json", lambda *a, **k: {"overlays": []})
    ctx = Ctx()
    plan_step._fill_gaps(ctx, [], 30.0, CFG, _words(30.0))
    assert any("WARNING" in m for m in ctx.logs)


def _slot(i, s, e, tm, sm, flaws=()):
    return {"index": i, "start": s, "end": e, "title": f"T{i}", "spoken": "x",
            "candidates": [{"verdict": {"title_match": tm, "speech_match": sm, "flaws": list(flaws),
                                        "score": tm * 2 + sm, "pass": False}}]}


def test_checker_rescues_the_best_near_miss_but_never_a_homonym():
    slots = [_slot(0, 2, 5, 9, 9) | {"pick": {"verdict": {}}},
             _slot(1, 8, 11, 0, 0),                       # homonym: never comes back
             _slot(2, 12, 15, 5, 4),                      # near miss: comes back
             _slot(3, 13, 16, 4, 3, ["deformed"]),        # flawed: never comes back
             _slot(4, 24, 27, 9, 9) | {"pick": {"verdict": {}}}]
    ctx = Ctx()
    _rescue_gaps(ctx, slots, [], [], 30.0, CFG)
    assert slots[2].get("pick") and not slots[1].get("pick") and not slots[3].get("pick")
    assert uncovered([(s["start"], s["end"]) for s in slots if s.get("pick")], 30.0, 10.0) == []


def test_checker_holds_neighbours_to_close_a_small_overshoot():
    kept = [{"start": 1.0, "end": 4.0}, {"start": 16.0, "end": 19.0}, {"start": 22.0, "end": 25.0}]
    ctx = Ctx()
    _hold_gaps(ctx, kept, 28.0, CFG)                     # hole 4-16 = 12 s
    assert uncovered([(k["start"], k["end"]) for k in kept], 28.0, 10.0 + 1e-6) == []
    assert kept[0]["end"] - kept[0]["start"] <= 6.0 + 1e-9
