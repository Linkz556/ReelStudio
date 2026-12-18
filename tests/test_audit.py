"""Audit trail invariants (app/audit.py, app/audit_report.py).
Run:  .venv/bin/python -m pytest -q tests/test_audit.py
"""
from __future__ import annotations

import json
import time

from hypothesis import given, settings, strategies as st

from app import audit
from app.audit_report import build_report


def _records(d):
    return [json.loads(l) for l in (d / "audit.jsonl").read_text().splitlines()]


def test_AU1_AU3_records_are_valid_and_decisions_have_reasons(tmp_path):
    audit.begin(tmp_path, "cut", "llamacpp:gemma", True, {"target_seconds": 60})
    audit.write("log", msg="hello")
    audit.decision("sentence 3", "cut", "", rule="TE3", text="Or even crash, right?")
    audit.tool("ffmpeg", ["ffmpeg", "-i", "a.mp4"])
    audit.end("done", 1.234)
    recs = _records(tmp_path)
    assert [r["kind"] for r in recs] == ["run", "log", "decision", "tool", "end"]
    for r in recs:                                                                    # AU1
        assert isinstance(r["t"], float) and r["kind"] and r["run"] == recs[0]["run"]
    d = recs[2]
    assert d["what"] == "sentence 3" and d["why"] and d["rule"] == "TE3"              # AU3
    assert recs[0]["settings"] == {"target_seconds": 60} and recs[0]["code"]["app"]


def test_AU4_no_current_step_is_a_silent_no_op(tmp_path):
    audit.end("done", 0)                       # nothing open
    audit.decision("x", 1, "y")                # must not raise or write anywhere
    assert not list(tmp_path.iterdir())


def test_jsonable_odd_evidence_never_breaks_a_record(tmp_path):
    audit.begin(tmp_path, "reframe", None, False, {})
    audit.decision("odd", {1, 2}, "sets and objects become text", path=tmp_path, obj=object())
    audit.end("done", 0)
    assert _records(tmp_path)[1]["choice"] == [1, 2]


@settings(max_examples=25, deadline=None)
@given(st.lists(st.sets(st.sampled_from(audit.RECORD_FILES)), min_size=1, max_size=5))
def test_AU2_reruns_never_delete_a_record(tmp_path_factory, runs):
    d = tmp_path_factory.mktemp("step")
    written = []
    for k, files in enumerate(runs):
        audit.archive(d)
        for f in sorted(files):
            text = f"run {k} {f}\n"
            (d / f).write_text(text)
            written.append(text)
    audit.archive(d)
    kept = [p.read_text() for p in (d / "history").rglob("*") if p.is_file()] if (d / "history").exists() else []
    assert sorted(kept) == sorted(written)                                             # AU2
    assert not any((d / f).exists() for f in audit.RECORD_FILES)


def test_report_ties_decisions_to_prompts_and_keeps_history(tmp_path):
    step = tmp_path / "steps" / "05_cut"
    step.mkdir(parents=True)
    for k in range(2):                                         # two runs of the step
        audit.begin(step, "cut", "llamacpp:gemma", True, {})
        (step / "model_io.jsonl").write_text(json.dumps(
            {"model": "llamacpp:gemma", "prompt": f"SYSTEM PROMPT run {k}", "think_text": "I keep 0-9",
             "output": '{"keep": [0, 1]}', "seconds": 3.2}) + "\n")
        audit.decision("sentence 12", "cut", "the reel must not end on it", "TE1-TE4", text="Or even crash, right?")
        audit.end("done", 2.0)
        time.sleep(1.05)                                       # distinct run ids
    md = build_report(tmp_path)
    assert "SYSTEM PROMPT run 1" in md and "I keep 0-9" in md
    assert "| 1 | sentence 12 | cut | the reel must not end on it | TE1-TE4 |" in md
    assert "Earlier runs (1)" in md and "done, 1 decision(s)" in md


def test_cut_step_records_a_decision_for_every_sentence(tmp_path, monkeypatch):
    import app.steps.cut as cut
    from tests.test_sweeps import CUT_SETTINGS, FakeCtx, _segs
    segs = _segs(10)
    ctx = FakeCtx(tmp_path, segs, CUT_SETTINGS)
    monkeypatch.setattr(cut, "chat_json", lambda *a, **k: {"keep": list(range(10)), "topic": "t"})
    audit.begin(ctx.dir, "cut", "fake", False, {})
    cut.run(ctx)
    audit.end("done", 0)
    whats = [r["what"] for r in _records(ctx.dir) if r["kind"] == "decision"]
    for s in segs:
        assert any(w.startswith(f"sentence {s['id']} [") for w in whats)
    assert "content: which sentences to keep (model)" in whats and "word-level trim" in whats
