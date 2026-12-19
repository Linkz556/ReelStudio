"""AUDIT.md: one readable page per reel that ties every decision to its reason and its prompt.

Built from steps/*/audit.jsonl + model_io.jsonl (see app/audit.py) after every run, and on
demand:  .venv/bin/python -m app.audit_report Projects/<slug>
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from .audit import load

FENCE = "````"


def _block(title: str, text: str) -> str:
    text = (text or "").strip()
    if not text:
        return ""
    return f"<details><summary>{title}</summary>\n\n{FENCE}text\n{text}\n{FENCE}\n</details>\n"


def _cell(x) -> str:
    if isinstance(x, (dict, list)):
        x = json.dumps(x, ensure_ascii=False)
    s = " ".join(str(x).split())
    return (s[:300] + " …") if len(s) > 300 else s.replace("|", "\\|")


def _calls(step_dir: Path) -> list[dict]:
    return load(step_dir / "model_io.jsonl")


def _step_section(step_dir: Path, recs: list[dict]) -> list[str]:
    name = step_dir.name
    run = next((r for r in recs if r["kind"] == "run"), {})
    end = next((r for r in recs if r["kind"] == "end"), {})
    out = [f"## {name}", ""]
    status = end.get("status") or ("running, or interrupted before it finished" if recs else
                                   "not recorded (this step ran before the audit trail existed)")
    out.append(f"- **run** `{run.get('run', '?')}` - status **{status}**"
               + (f" in {end['seconds']:.1f}s" if end.get("seconds") is not None else "")
               + (f" - error: `{_cell(end['error'])}`" if end.get("error") else ""))
    if not recs:
        out.append("")
        out += _calls_section(step_dir)
        if (step_dir / "log.txt").exists():
            out.append(_block("Step log", (step_dir / "log.txt").read_text(errors="replace")))
        return out + _history(step_dir)
    if run:
        out.append(f"- **model** `{run.get('model') or 'none (rules only)'}` - thinking {'on' if run.get('think') else 'off'}"
                   f" - code `{run.get('code', {}).get('app', '?')}` (step `{run.get('code', {}).get('step', '-')}`)")
    out.append("")

    decisions = [r for r in recs if r["kind"] == "decision"]
    if decisions:
        out += ["### Decisions", "", "| # | what | choice | why | rule |", "|---|---|---|---|---|"]
        for k, d in enumerate(decisions, 1):
            out.append(f"| {k} | {_cell(d.get('what'))} | {_cell(d.get('choice'))} | {_cell(d.get('why'))} | "
                       f"{_cell(d.get('rule') or '')} |")
        out.append("")
        ev = [(k, d) for k, d in enumerate(decisions, 1) if d.get("evidence")]
        if ev:
            body = "\n".join(f"#{k} {d.get('what')}: {json.dumps(d['evidence'], ensure_ascii=False)}" for k, d in ev)
            out.append(_block(f"Evidence for {len(ev)} decision(s)", body))

    tools = [r for r in recs if r["kind"] == "tool"]
    if tools:
        out += ["### Tools run", ""]
        for t in tools:
            args = t.get("args")
            args = " ".join(args) if isinstance(args, list) else str(args)
            extra = {k: v for k, v in t.items() if k not in ("t", "kind", "run", "name", "args")}
            out.append(f"- `{t.get('name')}` {_cell(extra) if extra else ''}")
            out.append(f"  {FENCE[:3]}\n  {args}\n  {FENCE[:3]}")
        out.append("")

    out += _calls_section(step_dir)

    logs = [r.get("msg", "") for r in recs if r["kind"] == "log"]
    if logs:
        out.append(_block(f"Step log ({len(logs)} lines)", "\n".join(logs)))

    return out + _history(step_dir)


def _calls_section(step_dir: Path) -> list[str]:
    out: list[str] = []
    calls = _calls(step_dir)
    if calls:
        out += [f"### Model calls ({len(calls)})", ""]
        for k, c in enumerate(calls, 1):
            out.append(f"**Call {k}** - `{c.get('model')}`"
                       + (f" on image `{Path(c['image']).name}`" if c.get("image") else "")
                       + f" - {float(c.get('seconds') or 0):.1f}s"
                       + (f" - ERROR `{_cell(c['error'])}`" if c.get("error") else ""))
            out.append("")
            out.append(_block("Prompt", c.get("prompt", "")))
            out.append(_block("Model reasoning (thinking)", c.get("think_text", "")))
            out.append(_block("Output", c.get("output", "")))
    return out


def _history(step_dir: Path) -> list[str]:
    out: list[str] = []
    hist = sorted((step_dir / "history").glob("*")) if (step_dir / "history").exists() else []
    if hist:
        out += [f"### Earlier runs ({len(hist)})", ""]
        for h in reversed(hist):
            old = load(h / "audit.jsonl")
            nd = sum(r["kind"] == "decision" for r in old)
            st = next((r.get("status") for r in old if r["kind"] == "end"),
                      "interrupted (no end record)" if old else "no audit trail (ran before auditing)")
            out.append(f"- `{h.name}` - {st}, {nd} decision(s) - records in `{h.relative_to(step_dir.parent.parent)}`")
        out.append("")
    return out


def build_report(project_dir: Path) -> str:
    project_dir = Path(project_dir)
    steps = sorted(d for d in (project_dir / "steps").glob("[0-9][0-9]_*") if d.is_dir())
    state = {}
    if (project_dir / "project.json").exists():
        try:
            state = json.loads((project_dir / "project.json").read_text(encoding="utf-8"))
        except ValueError:
            pass
    head = [f"# Audit: {project_dir.name}", "",
            f"Generated {time.strftime('%Y-%m-%d %H:%M:%S')}. Status: **{state.get('status', '?')}**."
            + (f" Topic: {state.get('topic')}." if state.get("topic") else ""), "",
            "Every step below lists its decisions (what, the choice, why, and the rule), the tools it ran,",
            "and every model call with the full prompt, the model's reasoning and its output.",
            "Earlier runs of a step are kept under `steps/<step>/history/`.", "",
            "| step | status | decisions | model calls | tools |", "|---|---|---|---|---|"]
    body: list[str] = []
    for d in steps:
        recs = load(d / "audit.jsonl")
        end = next((r for r in recs if r["kind"] == "end"), {})
        head.append(f"| [{d.name}](#{d.name.replace('_', '_')}) | {end.get('status', '-' if not recs else 'running')} | "
                    f"{sum(r['kind'] == 'decision' for r in recs)} | {len(_calls(d))} | "
                    f"{sum(r['kind'] == 'tool' for r in recs)} |")
        body += _step_section(d, recs)
    return "\n".join(head + [""] + body) + "\n"


def write_report(project_dir: Path) -> Path:
    out = Path(project_dir) / "AUDIT.md"
    out.write_text(build_report(Path(project_dir)), encoding="utf-8")
    return out


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        print(write_report(Path(arg)))
