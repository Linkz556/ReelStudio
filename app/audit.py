"""Audit trail: every decision ReelStudio makes, why, and what it was based on.

Per step run (Projects/<slug>/steps/NN_<step>/):
  audit.jsonl     one JSON record per line, in order:
                    run       - start: run id, model, think, settings snapshot, code fingerprint
                    log       - every ctx.log line (the human-readable narrative)
                    decision  - what was decided, the choice, why, the rule, the evidence
                    tool      - an external program run (ffmpeg, ComfyUI, ...) with its arguments
                    model     - pointer to a model call (full prompt/think/output in model_io.jsonl)
                    end       - status, seconds, error
  model_io.jsonl  every model call in full: prompt, thinking, output, seconds
  log.txt         the same narrative as the GUI shows
  history/<run id>/  the previous runs of this step - a re-run never deletes a record

Projects/<slug>/AUDIT.md is rebuilt from these after every run (app/audit_report.py).

Invariants (tests/test_audit.py):
  AU1  every record is one valid JSON object with "t" (unix time), "kind" and "run"
  AU2  archive() never deletes: every file present before is present after, under history/
  AU3  a decision always has non-empty "what" and "why"
  AU4  records written with no current step are dropped silently (never crash the pipeline)
"""
from __future__ import annotations

import hashlib
import json
import shutil
import threading
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
RECORD_FILES = ("log.txt", "model_io.jsonl", "audit.jsonl")

_lock = threading.Lock()
_current: dict[str, Any] = {"dir": None, "run": None}


# --------------------------------------------------------------------------- pure helpers

def run_id(t: float | None = None) -> str:
    """Sortable id of one step run, e.g. 20261215-195236."""
    return time.strftime("%Y%m%d-%H%M%S", time.localtime(time.time() if t is None else t))


def code_fingerprint(step: str | None = None) -> dict:
    """Short hashes of the code that ran: all of app/ together, and the step's own module."""
    h = hashlib.sha256()
    for p in sorted((ROOT / "app").rglob("*.py")):
        h.update(p.relative_to(ROOT).as_posix().encode())
        h.update(p.read_bytes())
    out = {"app": h.hexdigest()[:12]}
    if step:
        f = ROOT / "app" / "steps" / f"{step}.py"
        if f.exists():
            out["step"] = hashlib.sha256(f.read_bytes()).hexdigest()[:12]
    return out


def _jsonable(x: Any) -> Any:
    try:
        json.dumps(x)
        return x
    except (TypeError, ValueError):
        if isinstance(x, dict):
            return {str(k): _jsonable(v) for k, v in x.items()}
        if isinstance(x, (list, tuple, set)):
            return [_jsonable(v) for v in x]
        return str(x)


def archive(step_dir: Path) -> Path | None:
    """Move the last run's records into history/<its run id>/ (AU2). Returns that folder."""
    present = [step_dir / f for f in RECORD_FILES if (step_dir / f).exists() and (step_dir / f).stat().st_size]
    if not present:
        for f in RECORD_FILES:
            (step_dir / f).unlink(missing_ok=True)       # empty files only
        return None
    rid = None
    a = step_dir / "audit.jsonl"
    if a.exists():
        try:
            rid = json.loads(a.open().readline()).get("run")
        except (ValueError, AttributeError):
            rid = None
    rid = rid or run_id(max(p.stat().st_mtime for p in present))
    dest = step_dir / "history" / rid
    n = 1
    while dest.exists():
        n += 1
        dest = step_dir / "history" / f"{rid}-{n}"
    dest.mkdir(parents=True)
    for p in present:
        shutil.move(str(p), dest / p.name)
    for f in RECORD_FILES:
        (step_dir / f).unlink(missing_ok=True)
    return dest


# --------------------------------------------------------------------------- current step

def begin(step_dir: Path, step: str, model: str | None, think: bool, settings: dict) -> str:
    """Start recording a step run (archives the previous run first)."""
    archive(step_dir)
    rid = run_id()
    with _lock:
        _current.update(dir=step_dir, run=rid)
    write("run", step=step, model=model, think=think, code=code_fingerprint(step), settings=settings)
    return rid


def end(status: str, seconds: float, error: str | None = None) -> None:
    write("end", status=status, seconds=round(seconds, 2), error=error)
    with _lock:
        _current.update(dir=None, run=None)


def write(kind: str, **fields: Any) -> None:
    """Append one record to the current step's audit.jsonl (AU1, AU4)."""
    with _lock:
        d, rid = _current["dir"], _current["run"]
        if d is None:
            return
        rec = {"t": round(time.time(), 3), "kind": kind, "run": rid, **_jsonable(fields)}
        try:
            with (d / "audit.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except OSError:
            pass


def decision(what: str, choice: Any, why: str, rule: str | None = None, **evidence: Any) -> None:
    """Record one decision (AU3): what was decided, the choice, why, the rule id (e.g. "TE3"),
    and the evidence it was based on (scores, text, timings)."""
    what, why = str(what).strip() or "(unnamed decision)", str(why).strip() or "(no reason given)"
    write("decision", what=what, choice=choice, why=why, rule=rule, evidence=evidence)


def tool(name: str, args: list | str, **info: Any) -> None:
    """Record an external program run (ffmpeg, ComfyUI, WhisperX ...)."""
    write("tool", name=name, args=[str(a) for a in args] if isinstance(args, (list, tuple)) else str(args), **info)


def load(path: Path) -> list[dict]:
    """Records of one audit.jsonl (bad lines are skipped)."""
    out = []
    if path.exists():
        for line in path.read_text(errors="replace").splitlines():
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if isinstance(rec, dict):
                out.append(rec)
    return out
