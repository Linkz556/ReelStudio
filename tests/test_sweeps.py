"""Step-level tests for the keep-list cut and the multi-sweep Find Clips, with a fake model.
No GPU, no network, no LLM: chat_json and make_child are replaced.

Run:  .venv/bin/python -m pytest -q tests/test_sweeps.py
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

import app.steps.cut as cut
import app.steps.split as split


def _segs(n: int, each: float = 10.0) -> list[dict]:
    out = []
    for i in range(n):
        s = i * each
        out.append({"id": i, "start": s, "end": s + each - 0.5, "text": f"Sentence number {i} makes a point.",
                    "words": [{"w": f"w{i}", "s": s, "e": s + each - 0.5}]})
    return out


class FakeProject:
    def __init__(self):
        self.state = {}

    def update(self, **kw):
        self.state.update(kw)


class FakeCtx:
    def __init__(self, tmp: Path, segs: list[dict], settings: dict):
        self.dir = tmp / "step"
        self.dir.mkdir()
        (tmp / "transcribe").mkdir()
        dur = segs[-1]["end"] if segs else 0.0
        (tmp / "transcribe" / "transcript.json").write_text(json.dumps({"segments": segs, "duration": dur}))
        self._tmp, self.settings, self.project = tmp, settings, FakeProject()
        self.model, self.logs = "fake:model", []

    def out(self, name):
        return self._tmp / name

    def log(self, msg):
        self.logs.append(msg)

    status = log

    def progress(self, x):
        pass

    def artifact(self, *a, **k):
        pass

    def decide(self, what, choice, why, rule=None, **evidence):
        from app import audit
        audit.decision(what, choice, why, rule, **evidence)


CUT_SETTINGS = {"target_seconds": 60, "cutting": {"max_pause": 0.3, "pad_before": 0.05,
                                                  "pad_after": 0.08, "fillers": ["um"]}}


def test_cut_keep_list_becomes_removals(tmp_path, monkeypatch):
    monkeypatch.setattr(cut, "chat_json", lambda *a, **k: {"topic": "T", "keep": [1, 3, 4]})
    ctx = FakeCtx(tmp_path, _segs(6), CUT_SETTINGS)
    cut.run(ctx)
    out = json.loads((ctx.dir / "cuts.json").read_text())
    assert sorted(r["id"] for r in out["llm_removed"]) == [0, 2, 5]
    assert out["kept_ids"] == [1, 3, 4]


def test_cut_bare_list_reply_is_the_keep_list(tmp_path, monkeypatch):
    monkeypatch.setattr(cut, "chat_json", lambda *a, **k: [0, 2])
    ctx = FakeCtx(tmp_path, _segs(4), CUT_SETTINGS)
    cut.run(ctx)
    assert json.loads((ctx.dir / "cuts.json").read_text())["kept_ids"] == [0, 2]


def test_cut_old_remove_reply_still_works(tmp_path, monkeypatch):
    monkeypatch.setattr(cut, "chat_json", lambda *a, **k: {"topic": "T", "remove": [0, 1]})
    ctx = FakeCtx(tmp_path, _segs(4), CUT_SETTINGS)
    cut.run(ctx)
    assert json.loads((ctx.dir / "cuts.json").read_text())["kept_ids"] == [2, 3]


def test_cut_empty_keep_stops_with_a_clear_error(tmp_path, monkeypatch):
    monkeypatch.setattr(cut, "chat_json", lambda *a, **k: {"topic": "Video production", "keep": []})
    ctx = FakeCtx(tmp_path, _segs(3), CUT_SETTINGS)
    with pytest.raises(RuntimeError, match="kept no segments"):
        cut.run(ctx)


def _split_settings():
    return {"fps": 30, "think": {}, "split": {"min_seconds": 100, "min_raw": 30, "max_raw": 60,
                                              "max_clips": 8, "min_score": 6, "max_listed": 16}}


def test_split_sweeps_one_clip_per_idea_without_shared_footage(tmp_path, monkeypatch):
    segs = _segs(30)                                   # 30 x 9.5 s of speech
    calls = []

    def fake_chat(model, system, user, **k):
        calls.append(user)
        if "JSON schema: {\"ideas\"" in system:
            return {"ideas": [{"title": "A", "topic": "a"}, {"title": "B", "topic": "b"},
                              {"title": "a", "topic": "dupe"}, "C", {"title": "D"}]}
        if "A - a" in system:
            return {"keep": [0, 1, 2, 3, 4], "score": 9, "hook_id": 0}
        if "B - b" in system:                          # wants some of A's footage too
            return {"keep": [3, 4, 10, 11, 12, 13], "score": 8, "hook_id": 3}
        if "C - C" in system:
            raise RuntimeError("model never returned valid JSON")
        return {"keep": [20], "score": 9}              # D: too short for a reel

    made = []
    monkeypatch.setattr(split, "chat_json", fake_chat)
    monkeypatch.setattr(split, "make_child", lambda proj, sd, idir, tr, clip, i, fps, log: made.append(clip) or f"child{i}")
    ctx = FakeCtx(tmp_path, segs, _split_settings())
    split.run(ctx)

    res = json.loads((ctx.dir / "split.json").read_text())
    clips = res["clips"]
    assert [c["title"] for c in clips] == ["A", "B"]                 # dupe skipped, C failed, D too short
    assert not set(clips[0]["ids"]) & set(clips[1]["ids"])         # S3: no shared footage
    assert clips[1]["ids"] == [10, 11, 12, 13]                       # A's 3, 4 were hidden from B's sweep
    b_sweep_listing = calls[2]
    assert "\n3: [" not in b_sweep_listing and "\n10: [" in b_sweep_listing
    assert clips[0]["hook_id"] == 0 and clips[1]["hook_id"] is None  # hook 3 was not in B's clip
    assert len(made) == 2
    assert any("sweep 3/4 'C': failed" in m for m in ctx.logs)
    assert any("sweep 4/4 'D': not a standalone reel" in m for m in ctx.logs)


def test_split_no_ideas_is_a_clear_error(tmp_path, monkeypatch):
    monkeypatch.setattr(split, "chat_json", lambda *a, **k: {"ideas": []})
    ctx = FakeCtx(tmp_path, _segs(30), _split_settings())
    with pytest.raises(RuntimeError, match="no topic ideas"):
        split.run(ctx)
