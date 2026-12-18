"""Property tests for app/overlay_rules.py: EC (echo) and CD (diagram cleaning) invariants.

Run:  .venv/bin/python -m pytest -q tests/test_overlay_rules.py
"""
from __future__ import annotations

from hypothesis import given, strategies as st

from app.overlay_rules import DIAGRAM_TYPES, MAX_WORDS, PLACEHOLDERS, clean_diagram, is_echo

word = st.sampled_from(["model", "gpu", "vram", "class", "game", "weights", "26", "4", "fast", "slow",
                        "unknown", "the", "of", "parameters", "N/A", "?", "settings"])
phrase = st.lists(word, min_size=0, max_size=8).map(" ".join)
anything = st.one_of(phrase, st.integers(-5, 100), st.floats(-5, 100), st.none(), st.booleans())


@st.composite
def specs(draw):
    kind = draw(st.sampled_from(list(DIAGRAM_TYPES) + ["quote", "pie", None]))
    spec = {"type": kind, "heading": draw(anything)}
    if kind == "big_number":
        spec.update(value=draw(anything), unit=draw(anything), note=draw(anything))
    elif kind == "comparison":
        spec["items"] = draw(st.lists(st.fixed_dictionaries(
            {"label": anything, "value": anything, "text": anything}), max_size=5))
    elif kind == "flow":
        spec["steps"] = draw(st.lists(anything, max_size=6))
    elif kind == "list":
        spec["items"] = draw(st.lists(st.one_of(anything, st.fixed_dictionaries(
            {"text": anything, "ok": st.booleans()})), max_size=6))
    elif kind == "mapping":
        spec["rows"] = draw(st.lists(st.fixed_dictionaries({"from": anything, "to": anything}), max_size=6))
    else:
        spec["text"] = draw(anything)
    return spec


def _fields(spec):
    out = [spec.get("heading"), spec.get("value"), spec.get("unit"), spec.get("note")]
    out += spec.get("steps", [])
    out += [i.get("label") for i in spec.get("items", [])] + [i.get("text") for i in spec.get("items", [])]
    out += [r["from"] for r in spec.get("rows", [])] + [r["to"] for r in spec.get("rows", [])]
    return [f for f in out if isinstance(f, str)]


@given(specs(), phrase)
def test_clean_diagram_CD1_to_CD6(spec, spoken):
    out = clean_diagram(spec, spoken)
    if out is None:
        return
    assert out["type"] in DIAGRAM_TYPES                                              # CD1
    for f in _fields(out):                                                           # CD2
        assert f.lower().strip(" .!") not in PLACEHOLDERS
        assert len(f.split()) <= (6 if f == out.get("heading") else MAX_WORDS)
        assert not is_echo(f, spoken)                                                # CD5
    if out["type"] == "big_number":                                                  # CD3
        assert any(c.isdigit() for c in out["value"])
    n = {"comparison": len(out.get("items", [])), "flow": len(out.get("steps", [])),
         "list": len(out.get("items", [])), "mapping": len(out.get("rows", []))}.get(out["type"])
    if out["type"] == "comparison":                                                  # CD4
        assert 2 <= n <= 3 and all(i["value"] > 0 for i in out["items"])
    elif out["type"] == "flow":
        assert 2 <= n <= 4
    elif out["type"] in ("list", "mapping"):
        assert 2 <= n <= 4
    assert clean_diagram(out, spoken) == out                                         # CD6


def test_clean_diagram_rejects_the_unknown_parameters_card():
    """Regression (clip 2, 37 s): Gemma filled a big_number with 'UNKNOWN'."""
    spoken = "So models being different in the amount of parameters and what they're"
    bad = {"type": "big_number", "value": "UNKNOWN", "unit": "PARAMETERS", "note": "models being different"}
    assert clean_diagram(bad, spoken) is None


def test_clean_diagram_never_invents_a_number():
    assert clean_diagram({"type": "big_number", "value": "70B", "unit": "params"}, "a 26 billion model") is None
    ok = clean_diagram({"type": "big_number", "value": "26B", "unit": "params"}, "a 26 billion model")
    assert ok == {"type": "big_number", "value": "26B", "unit": "PARAMS"}


def test_clean_diagram_keeps_an_analogy_mapping():
    spec = {"type": "mapping", "heading": "Models are game classes",
            "rows": [{"from": "game class", "to": "AI model"}, {"from": "character stats", "to": "parameters"}]}
    assert clean_diagram(spec, "it's like choosing your class in a game") == {
        "type": "mapping", "heading": "MODELS ARE GAME CLASSES",
        "rows": [{"from": "GAME CLASS", "to": "AI MODEL"}, {"from": "CHARACTER STATS", "to": "PARAMETERS"}]}


real_word = st.sampled_from(["model", "gpu", "vram", "class", "game", "weights", "26", "fast", "the", "of"])


@given(st.lists(real_word, min_size=3, max_size=20), st.data())
def test_is_echo_EC1_EC3(words, data):
    spoken = " ".join(words)
    i = data.draw(st.integers(0, len(words) - 3))
    j = data.draw(st.integers(i + 3, len(words)))
    cut = " ".join(words[i:j])
    assert is_echo(cut.upper() + "!", spoken)                                        # EC1 + EC3


@given(st.lists(real_word, max_size=2), phrase)
def test_is_echo_EC2_short_labels(words, spoken):
    assert not is_echo(" ".join(words), spoken)                                      # EC2


# --------------------------------------------------------------------------- coverage
from app.overlay_rules import fill_windows, uncovered

ivals = st.lists(st.tuples(st.floats(0, 60), st.floats(0.1, 6)).map(lambda t: (t[0], t[0] + t[1])), max_size=12)


@given(ivals, st.floats(10, 80), st.floats(1, 12))
def test_uncovered_UC1_to_UC4(iv, dur, g):
    out = uncovered(iv, dur, g)
    for a, b in out:
        assert b - a > g and 0 <= a < b <= dur + 1e-9                                  # UC1
        assert not any(s < b - 1e-9 and e > a + 1e-9 for s, e in iv)                  # UC2
    assert all(out[i][1] <= out[i + 1][0] for i in range(len(out) - 1))              # UC4
    # UC3: sample points: any point not covered and not in a reported gap lies in a short hole
    for k in range(200):
        t = min(dur * k / 199, dur)
        if any(s <= t <= e for s, e in iv) or any(a <= t <= b for a, b in out):
            continue
        lo = max([e for s, e in iv if e <= t] + [0.0])
        hi = min([s for s, e in iv if s >= t] + [dur])
        assert hi - lo <= g + 1e-6


@given(st.floats(0, 30), st.floats(0.5, 60), st.floats(1, 12), st.floats(0.5, 5))
def test_fill_windows_FW1_to_FW3(a, length, g, show):
    import math
    b = a + length
    length = b - a
    w = fill_windows((a, b), g, show)
    if length <= g:
        assert w == []
        return
    for s, e in w:
        assert a - 1e-9 <= s < e <= b + 1e-9                                            # FW1
    assert all(w[i][1] <= w[i + 1][0] + 1e-9 for i in range(len(w) - 1))
    assert uncovered(w, b, g + 1e-6, a) == []                                         # FW2
    if length > show:
        assert len(w) == max(1, math.ceil((length - g) / (g + show) - 1e-9))          # FW3


def test_clip2_interim_gap_is_found_and_filled():
    """Clip 2 interim: nothing on screen 0-26.7 s."""
    kept = [(26.7, 30.7), (36.1, 39.0), (38.5, 42.5), (43.0, 47.0)]
    holes = uncovered(kept, 48.8, 10)
    assert holes == [(0.0, 26.7)]
    fill = fill_windows(holes[0], 6, 3)
    assert uncovered(kept + fill, 48.8, 6) == []
