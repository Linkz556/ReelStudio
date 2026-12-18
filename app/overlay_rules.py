"""Pure rules for overlay text: on-screen words must add value, never echo the speech.

No I/O - every invariant here is property-tested in tests/test_overlay_rules.py (Hypothesis).

Captions already show what is being said, so an overlay that repeats the spoken phrase
("AMOUNT OF PARAMETERS" while someone says "...the amount of parameters...") adds nothing.
Overlays state the POINT: a takeaway, a definition, an analogy mapping, a comparison, a
process, or a number the speaker actually gives. Diagrams are checked here before they are
drawn: placeholders ("UNKNOWN"), invented numbers, verbatim quotes and empty layouts are
rejected, and the window is dropped rather than shown with nothing of value.
"""
from __future__ import annotations

import re

DIAGRAM_TYPES = ("big_number", "comparison", "flow", "list", "mapping", "checklist")
PLACEHOLDERS = {"unknown", "n/a", "na", "tbd", "none", "null", "?", "??", "...", "…", "x", "-", "todo"}
MAX_WORDS = 5            # per box / row / step: a diagram is read in about a second
_WORD = re.compile(r"[a-z0-9']+")
_DIGITS = re.compile(r"\d+(?:[.,]\d+)?")


def _words(text: str) -> list[str]:
    return _WORD.findall(str(text).lower())


def _short(x, max_words: int = MAX_WORDS) -> str | None:
    """A non-empty, non-placeholder phrase of at most max_words words, else None."""
    if not isinstance(x, (str, int, float)) or isinstance(x, bool):
        return None
    t = " ".join(str(x).split())
    if not t or t.lower().strip(" .!") in PLACEHOLDERS or not _words(t):
        return None
    if len(t.split()) > max_words:
        return None
    return t


def is_echo(text: str, spoken: str, min_words: int = 3) -> bool:
    """True when `text` just repeats the speech: >= min_words words that appear, in order and
    contiguously, in `spoken`. Short labels (1-2 words) are never echoes by this rule.
    Invariants: EC1 a phrase of >= min_words words cut out of spoken is an echo; EC2 text with
    fewer than min_words words is never an echo; EC3 case and punctuation don't matter."""
    t, s = _words(text), _words(spoken)
    if len(t) < min_words or len(t) > len(s):
        return False
    return any(s[i:i + len(t)] == t for i in range(len(s) - len(t) + 1))


def clean_diagram(spec, spoken: str = "") -> dict | None:
    """A model's diagram spec -> a safe spec to draw, or None (drop the window).
    Types: big_number {value, unit, note} | comparison {heading, items[{label, value, text}]}
    | flow {steps[]} | list {heading, items[{text, ok}]} | mapping {heading, rows[{from, to}]}
    | checklist {heading, items[{text}]} (every point gets a red check, animated one by one).
    Invariants:
      CD1  None, or a dict whose "type" is in DIAGRAM_TYPES
      CD2  no placeholder ("UNKNOWN", "N/A", "?") and no field longer than MAX_WORDS words
           (headings: 6) anywhere in the output
      CD3  big_number: the value contains a digit, and when `spoken` is given every number in
           the value was actually said (never an invented number)
      CD4  sizes: comparison 2-3 items with values > 0; flow 2-4 steps; list 2-4 items;
           mapping 2-4 rows; checklist 2-5 items
      CD5  no field is a verbatim echo of `spoken` (is_echo)
      CD6  idempotent: clean_diagram(clean_diagram(x)) == clean_diagram(x)
    """
    if not isinstance(spec, dict) or spec.get("type") not in DIAGRAM_TYPES:
        return None
    kind = spec["type"]

    def ok(t: str | None) -> bool:
        return t is not None and not (spoken and is_echo(t, spoken))

    heading = _short(spec.get("heading"), 6)
    heading = heading.upper() if ok(heading) else None
    out: dict = {"type": kind}
    if kind == "big_number":
        value = _short(spec.get("value"), 2)
        if not ok(value) or not re.search(r"\d", value):
            return None
        if spoken:
            said = set(_DIGITS.findall(spoken.replace(",", "")))
            if not all(n in said for n in _DIGITS.findall(value.replace(",", ""))):
                return None
        out["value"] = value.upper()
        unit = _short(spec.get("unit"), 3)
        if ok(unit):
            out["unit"] = unit.upper()
        note = _short(spec.get("note"))
        if ok(note):
            out["note"] = note
        return out
    if kind == "comparison":
        items = []
        for it in spec.get("items") or []:
            if not isinstance(it, dict):
                continue
            label = _short(it.get("label"), 3)
            try:
                v = float(it.get("value"))
            except (TypeError, ValueError):
                continue
            if not ok(label) or not (v > 0) or v != v or v == float("inf"):
                continue
            item = {"label": label.upper(), "value": v}
            text = _short(it.get("text"), 3)
            if ok(text):
                item["text"] = text
            items.append(item)
        if not 2 <= len(items) <= 3:
            return None
        out["items"] = items
    elif kind == "flow":
        steps = [s.upper() for s in (_short(x) for x in spec.get("steps") or []) if ok(s)]
        if not 2 <= len(steps) <= 4:
            return None
        out["steps"] = steps
    elif kind == "list":
        items = []
        for it in spec.get("items") or []:
            text = _short(it.get("text") if isinstance(it, dict) else it)
            if ok(text):
                items.append({"text": text, "ok": not (isinstance(it, dict) and it.get("ok") is False)})
        if not 2 <= len(items) <= 4:
            return None
        out["items"] = items
    elif kind == "checklist":   # steps / requirements the speaker lists, each one ticked off
        items = []
        for it in spec.get("items") or []:
            text = _short(it.get("text") if isinstance(it, dict) else it)
            if ok(text) and text.upper() not in {i["text"] for i in items}:
                items.append({"text": text.upper()})
        if not 2 <= len(items) <= 5:
            return None
        out["items"] = items
    else:  # mapping: an analogy or definition, "THIS -> THAT"
        rows = []
        for r in spec.get("rows") or []:
            if not isinstance(r, dict):
                continue
            a, b = _short(r.get("from")), _short(r.get("to"))
            if ok(a) and ok(b):
                rows.append({"from": a.upper(), "to": b.upper()})
        if not 2 <= len(rows) <= 4:
            return None
        out["rows"] = rows
    if heading:
        out["heading"] = heading
    return out


TITLE_CHARS = 28         # window titles: fit_title keeps longer ones readable, but short reads best


def short_title(text, max_chars: int = TITLE_CHARS) -> str:
    """Upper-case, whitespace-normalised title of at most max_chars characters, cut only between
    words (never mid-word, never an ellipsis).
    Invariants: ST1 the result is a prefix of whole words of the normalised title; ST2 len <= max_chars
    unless the first word alone is longer (then it is that word); ST3 idempotent; ST4 a title that
    already fits is returned unchanged (normalised)."""
    words = str(text or "").upper().split()
    out: list[str] = []
    for w in words:
        if out and len(" ".join(out + [w])) > max_chars:
            break
        out.append(w)
        if len(w) > max_chars:
            break
    return " ".join(out)


def diagram_key(spec: dict) -> str:
    """Stable text key of a diagram (for 'no repeated overlay in this video')."""
    parts = [spec.get("type", ""), spec.get("heading", ""), spec.get("value", ""), spec.get("unit", "")]
    parts += spec.get("steps", []) + [i.get("label", i.get("text", "")) for i in spec.get("items", [])]
    parts += [f'{r["from"]}>{r["to"]}' for r in spec.get("rows", [])]
    return "|".join(str(p) for p in parts).lower()


# --------------------------------------------------------------------------- coverage
# Viewers need something new on screen at least every max_gap seconds (hard limit: settings
# overlays.max_silence, default 10 s). These two pure functions find and fill the holes.

def uncovered(intervals, dur: float, max_gap: float, start: float = 0.0) -> list[tuple[float, float]]:
    """Stretches of [start, dur] with no overlay on screen that are LONGER than max_gap.
    Invariants: UC1 every returned stretch is > max_gap long and inside [start, dur];
    UC2 no returned stretch overlaps any interval; UC3 every overlay-free stretch longer than
    max_gap is returned (so an empty result means no hole > max_gap); UC4 sorted, disjoint."""
    out, t = [], start
    for s, e in sorted((float(a), float(b)) for a, b in intervals if b > a):
        if s - t > max_gap:
            out.append((t, min(s, dur)))
        t = max(t, e)
    if dur - t > max_gap:
        out.append((t, dur))
    return [(a, b) for a, b in out if b - a > max_gap]


def fill_windows(gap: tuple[float, float], max_gap: float, show: float = 3.0) -> list[tuple[float, float]]:
    """Evenly spaced overlay windows (each `show` s long) inside an empty gap so that no part of
    it stays empty for more than max_gap. Needs show > 0 and max_gap > 0.
    Invariants: FW1 windows lie inside the gap, are disjoint, each at most `show` long (shorter
    only when k windows of `show` would not fit); FW2 uncovered(windows, b, max_gap, a) == [] - the gap is filled; FW3 the
    fewest windows of that length that can do it (k = ceil((L - max_gap) / (max_gap + show)))."""
    import math
    a, b = gap
    length = b - a
    if length <= max_gap:
        return []
    if length <= show:
        return [(a, b)]
    k = max(1, math.ceil((length - max_gap) / (max_gap + show) - 1e-9))
    show = min(show, length / k)               # tight gap: windows shrink so they still fit
    space = (length - k * show) / (k + 1)
    return [(a + space * (i + 1) + show * i, a + space * (i + 1) + show * (i + 1)) for i in range(k)]


# --------------------------------------------------------------------------- named things
# "Sam Altman said..." should show Sam Altman, not a generic stock photo or an AI face. WhisperX
# writes names capitalised, so specific things (people, companies, products, models, hardware)
# can be found in the transcript without a model.

_STOP = {
    "i", "i'm", "i've", "i'll", "i'd", "the", "a", "an", "and", "but", "so", "or", "if", "when", "then",
    "this", "that", "these", "those", "it", "it's", "its", "my", "your", "you", "you're", "we", "we're",
    "they", "they're", "he", "she", "what", "why", "how", "there", "here", "now", "just", "like",
    "because", "also", "even", "okay", "ok", "yeah", "yes", "no", "well", "right", "um", "uh", "oh",
    "hey", "to", "of", "in", "on", "for", "with", "is", "are", "was", "be", "do", "don't", "not", "all",
    "let's", "let", "go", "say", "said", "think", "know", "one", "first", "next", "last", "every",
    "everything", "something", "anything", "nothing", "someone", "everyone", "people", "today",
}
GENERIC = {"ai", "gpu", "gpus", "cpu", "cpus", "ram", "vram", "api", "apis", "llm", "llms", "usb", "ssd",
           "pc", "pcs", "os", "app", "apps", "ui", "ok", "faq", "diy", "tv", "id"}
_TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9.+\-'/]*")


def _strong(tok: str) -> bool:
    """Clearly a name on its own: inner capitals (NVIDIA, OpenAI, LM) or letters+digits (GPT-4, M2)."""
    return (any(c.isupper() for c in tok[1:]) and tok.lower() not in GENERIC) or (
        any(c.isdigit() for c in tok) and any(c.isalpha() for c in tok))


def named_things(spoken: str) -> list[str]:
    """Specific named things in a transcript snippet, in order of first mention.
    A name is a run of capitalised words (plus numbers right after one: "RTX 5080", "Gemma 4").
    A single capitalised word that starts a sentence is only kept when it is clearly a name
    (_strong), so "Everything you do..." gives nothing.
    Invariants:
      NT1  every result is a run of consecutive tokens of `spoken` (it appears in it verbatim,
           up to trailing punctuation)
      NT2  no result is made only of stop words, generic acronyms (AI, GPU) or numbers
      NT3  all-lower-case text gives []
      NT4  no duplicates (case-insensitive), first mention first"""
    out: list[str] = []
    seen: set[str] = set()
    run: list[str] = []
    run_at_start = False
    sentence_start = True

    def flush() -> None:
        nonlocal run
        while run and (run[-1].lower() in _STOP or run[-1].isdigit() and len(run) == 1):
            run.pop()
        words = [w for w in run if w.lower() not in _STOP]
        meaningful = [w for w in words if not w.isdigit() and w.lower() not in GENERIC]
        keep = bool(meaningful) and (len(run) >= 2 or _strong(run[0]) or not run_at_start)
        if keep and run[0].lower() not in _STOP:
            name = " ".join(run)
            if name.lower() not in seen:
                seen.add(name.lower())
                out.append(name)
        run = []

    for raw in str(spoken).split():
        m = _TOKEN.search(raw)
        tok = m.group(0).rstrip(".-'/") if m else ""
        ends = raw.rstrip()[-1:] in ".!?,;:"
        if tok:
            cap = tok[0].isupper() and tok.lower() not in _STOP
            num = tok.isdigit() or _strong(tok)
            if cap or (run and num):
                if not run:
                    run_at_start = sentence_start
                run.append(tok)
            else:
                flush()
        else:
            flush()
        if ends:
            flush()
        sentence_start = raw.rstrip()[-1:] in ".!?" if raw else sentence_start
    flush()
    return out
