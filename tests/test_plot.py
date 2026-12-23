"""Property tests for app/plot_math.py (PL1-PL7): every invariant written in a docstring there,
against random inputs (Hypothesis), plus the real sentences the rules were written for."""
from __future__ import annotations

from hypothesis import assume, given, settings, strategies as st

from app.pace_math import filler_indexes, flat_words, pieces_seconds, play_pieces
from app.plot_math import (GOALS, KINDS, STARTERS, add_to_middle, alike, as_line, clauses, clean_verdict,
                           cta_shortlist, distinct, fit_max, hook_candidates, normalize_plot, opening_hook,
                           place_hook, play_order, segment_ranges, stands_alone, trim_body_start, unused,
                           to_render, weak_by_rule)
from app.pace_math import norm_word
from app.timing import is_good_opener

settings.register_profile("default", max_examples=300, deadline=None)
settings.load_profile("default")

FILLERS = ["um", "uh"]
VOCAB = ["These", "models", "are", "scary,", "but", "they", "run", "locally.", "um", "I", "check", "the",
         "memory,", "first.", "Why", "is", "it", "slow?", "and", "we", "fix", "that", "today.", "Yeah."]


@st.composite
def transcript(draw, max_segs=7):
    segs, t = [], draw(st.floats(0, 1))
    for i in range(draw(st.integers(1, max_segs))):
        words = []
        for _ in range(draw(st.integers(1, 12))):
            t += draw(st.sampled_from([0.02, 0.1, 0.3, 0.5, 0.9, 1.5]))
            d = draw(st.floats(0.1, 0.7))
            words.append({"w": draw(st.sampled_from(VOCAB)), "s": round(t, 3), "e": round(t + d, 3)})
            t += d
        segs.append({"id": i * 3 + 2, "start": words[0]["s"], "end": words[-1]["e"],
                     "text": " ".join(w["w"] for w in words), "words": words})
    return segs, round(t + 1, 3)


def setup(segs):
    words = flat_words(segs)
    return words, filler_indexes(words, FILLERS), segment_ranges(segs)


ids_strategy = st.lists(st.one_of(st.integers(-2, 25), st.text(max_size=2), st.none(),
                                  st.lists(st.integers(0, 25), max_size=2)), max_size=8)


@st.composite
def raw_plot(draw):
    return {"title": draw(st.text(max_size=120)), "goal": draw(st.sampled_from(list(GOALS) + ["sell", "", None])),
            "why": draw(st.text(max_size=20)),
            "hook": draw(st.one_of(st.none(), st.text(max_size=3),
                                   st.fixed_dictionaries({"id": st.sampled_from(["H1", "h2", "", None, 3]),
                                                          "kind": st.sampled_from(list(KINDS) + ["bold", None])}))),
            "middle": draw(st.one_of(st.none(), ids_strategy, st.lists(
                st.fixed_dictionaries({"point": st.text(max_size=100), "ids": ids_strategy}), max_size=5))),
            "ending": draw(st.one_of(st.none(), st.integers(0, 25), ids_strategy,
                                     st.fixed_dictionaries({"ids": ids_strategy}))),
            "order_reason": draw(st.sampled_from(["", "", "the result is said first", None]))}


@given(transcript())
def test_clauses_CL1_CL2(tr):
    segs, _ = tr
    words, _, ranges = setup(segs)
    for g in segs:
        a, b = ranges[g["id"]]
        cl = clauses(words, a, b)
        assert all(y > x for x, y in cl)                                             # CL2
        assert [i for x, y in cl for i in range(x, y)] == list(range(a, b))          # CL1


@given(transcript(), st.sampled_from([1.0, 2.0]), st.sampled_from([3.0, 5.0]), st.integers(1, 4), st.integers(1, 12))
def test_hook_candidates_HC1_to_HC6(tr, lo, hi, per_segment, limit):
    segs, dur = tr
    words, removed, ranges = setup(segs)
    skip = [segs[0]["id"]] if len(segs) > 2 else []
    cands = hook_candidates(segs, words, removed, dur, lo, hi, per_segment, limit, skip=skip)
    assert [c["id"] for c in cands] == [f"H{k + 1}" for k in range(len(cands))]      # HC4
    assert len(cands) <= limit
    for g in segs:
        assert sum(c["seg"] == g["id"] for c in cands) <= per_segment
    for c in cands:
        a, b = ranges[c["seg"]]
        assert c["seg"] not in skip
        assert a <= c["i0"] < c["i1"] <= b                                           # HC1: inside one segment
        edges = clauses(words, a, b)
        starts = {x for x, _ in edges}
        ends = {y for _, y in edges}
        back = c["i0"]
        while back not in starts and back - 1 in removed:
            back -= 1
        assert back in starts                                                        # on clause edges, fillers aside
        fwd = c["i1"]
        while fwd not in ends and fwd in removed:
            fwd += 1
        assert fwd in ends
        assert c["i0"] not in removed and c["i1"] - 1 not in removed                 # HC5
        secs = pieces_seconds(play_pieces(words, [{"role": "hook", "i0": c["i0"], "i1": c["i1"]}], removed, dur))
        assert lo - 1e-6 <= secs <= hi + 1e-6 and abs(secs - c["seconds"]) < 0.01    # HC2
        assert stands_alone(c["text"]) and is_good_opener(c["text"], 4)              # HC3
        assert not any(norm_word(w) in FILLERS for w in c["text"].split())
        if back != a:                                                                # HC6
            raw = words[c["i0"]]["w"]
            assert norm_word(raw) in STARTERS or raw[:1].isupper()


def _real(texts, gap=0.12, d=0.28, pause=None):
    """Segments from real sentences, words evenly timed; pause = {word index in all: seconds}."""
    segs, t, n = [], 0.5, 0
    for i, text in enumerate(texts):
        words = []
        for w in text.split():
            t += (pause or {}).get(n, gap)
            words.append({"w": w, "s": round(t, 3), "e": round(t + d, 3)})
            t += d
            n += 1
        segs.append({"id": i, "start": words[0]["s"], "end": words[-1]["e"], "text": text, "words": words})
        t += 0.6
    return segs, t + 1


def test_hook_lines_of_the_real_intro_recording():
    """The lines the first real run offered and should not have: a speaker's pause in the middle
    of a phrase is not the end of a thought, and a line from inside a sentence starts like one."""
    segs, dur = _real(["This is gonna be the start of a little series that I like to call AI Inferencing.",
                       "I'm not gonna lie, these frontier models are kind of scary, but the thing about owning "
                       "your own AI is that it's not these companies doing experiments to see if, oh, if we train "
                       "a model this way, will it turn into Ultron?",
                       "I'll be here, hanging out, making sure that I have the best material for y'all.",
                       "I'm gonna teach you how to apply it, to give you more hands so that you can do things."],
                      pause={6: 0.9, 20: 0.7})          # pauses after "start" and after "gonna"
    words, removed, _ = setup(segs)
    texts = [c["text"] for c in hook_candidates(segs, words, removed, dur, 1.5, 6.0, per_segment=9)]
    assert "These frontier models are kind of scary." in texts
    assert "I'm not gonna lie, these frontier models are kind of scary." in texts
    assert "If we train a model this way, will it turn into Ultron?" in texts
    for bad in ("Lie, these frontier models are kind of scary.", "Of a little series that I like to call AI Inferencing.",
                "Hanging out, making sure that I have the best material for y'all.",
                "To give you more hands so that you can do things.",
                "Making sure that I have the best material for y'all."):
        assert bad not in texts, bad
    assert not any(t.rstrip(".").endswith(" if") or t.endswith("to see if.") for t in texts)


def test_as_line_and_stands_alone():
    assert as_line("these models are scary,") == "These models are scary."
    assert as_line("will it turn into Ultron?") == "Will it turn into Ultron?"
    assert as_line("  ") == ""
    assert stands_alone("these frontier models are kind of scary,")
    assert not stands_alone("it's not these companies doing experiments to see if,")     # stops mid-thought
    assert not stands_alone("but the thing about owning your own AI")                    # continues a thought
    assert not stands_alone("kind of scary")                                             # too short


INTRO = ["Hey, welcome in, everybody.", "So, join me on this journey.",
         "I'm gonna teach y'all everything I know about AI, so be on the lookout.",
         "I'll be here, making sure that I have the best material for y'all.", "Um, so join us.",
         "Every day, I'm gonna be posting a reel and I'm gonna be showing you guys everything I know about AI.",
         "Anyways, peace out."]


def test_cta_of_the_real_intro_recording_PL7():
    segs, _ = _real(INTRO)
    found = cta_shortlist(segs)
    assert found[0]["tier"] == "daily" and found[0]["ids"] == [4, 5]
    assert found[0]["text"].startswith("Um, so join us. Every day")
    assert all(c["tier"] == "follow" for c in found[1:])                             # CT3
    assert cta_shortlist(_real(["I check the memory first.", "Then I pick a model.", "Every day is a gift."])[0]) == []


@given(transcript(), st.lists(st.sampled_from(INTRO), max_size=3))
def test_cta_shortlist_CT1_to_CT3_never_invents(tr, extra):
    segs, _ = tr
    t = segs[-1]["end"] + 1
    for k, text in enumerate(extra):
        words = [{"w": w, "s": t + j * 0.3, "e": t + j * 0.3 + 0.25} for j, w in enumerate(text.split())]
        segs.append({"id": 100 + k, "start": words[0]["s"], "end": words[-1]["e"], "text": text, "words": words})
        t = words[-1]["e"] + 0.5
    found = cta_shortlist(segs)
    pos = {g["id"]: k for k, g in enumerate(segs)}
    by_id = {g["id"]: g for g in segs}
    tiers = [c["tier"] for c in found]
    assert tiers == sorted(tiers)                                                    # CT3: "daily" < "follow"
    for c in found:
        ps = [pos[i] for i in c["ids"]]
        assert ps == list(range(ps[0], ps[0] + len(ps)))                             # CT1
        assert by_id[c["ids"][-1]]["end"] - by_id[c["ids"][0]]["start"] <= 12.0 + 1e-9
        assert c["text"] == " ".join(by_id[i]["text"].strip() for i in c["ids"])     # the speaker's own words
        last = by_id[c["ids"][-1]]["text"].lower()
        assert any(k in last for k in ("every day", "join", "lookout", "follow", "subscribe"))   # CT2
    if not any(x in g["text"].lower() for g in segs for x in ("every", "join", "follow", "subscribe", "lookout", "daily",
                                                              "tuned", "tune", "next", "part two", "come along", "see you")):
        assert found == []


def _check_plot(p, seg_ids, banned):
    pos = {i: k for k, i in enumerate(seg_ids)}
    mid = [i for m in p["middle"] for i in m["ids"]]
    end = p["ending"]["ids"]
    assert p["body"] == mid + end and end                                            # PL3c, NP1
    assert len(set(p["body"])) == len(p["body"])                                     # PL3a
    assert all(i in pos for i in p["body"]) and not set(p["body"]) & set(banned)     # NP1, PL7a
    assert [pos[i] for i in mid] == sorted(pos[i] for i in mid)                      # PL3b
    assert [pos[i] for i in end] == sorted(pos[i] for i in end)
    assert all(m["ids"] for m in p["middle"])
    if not p["order_reason"]:
        assert [pos[i] for i in p["body"]] == sorted(pos[i] for i in p["body"])
    assert p["goal"] in GOALS and p["hook"]["kind"] in KINDS and len(p["title"]) <= 80


@given(raw_plot(), st.lists(st.integers(0, 25), min_size=1, max_size=15, unique=True), st.sets(st.integers(0, 25), max_size=3))
def test_normalize_plot_PL3_PL7a_NP1_NP2(raw, seg_ids, banned):
    seg_ids = sorted(seg_ids)
    p = normalize_plot(raw, seg_ids, banned)
    if p is None:
        return
    _check_plot(p, seg_ids, banned)
    again = normalize_plot({**p, "hook": {"id": p["hook"]["id"], "kind": p["hook"]["kind"]}}, seg_ids, banned)
    assert again == p                                                                # NP2


def test_normalize_plot_examples():
    ids = list(range(10))
    p = normalize_plot({"title": "T", "goal": "try", "hook": {"id": "h3", "kind": "result"},
                        "middle": [{"point": "b", "ids": [5, 6]}, {"point": "a", "ids": [2, 5]}, {"point": "late", "ids": [8]}],
                        "ending": {"ids": [7, 9]}}, ids, banned=[9])
    assert p["hook"] == {"id": "H3", "kind": "result"}
    assert p["middle"] == [{"point": "a", "ids": [2]}, {"point": "b", "ids": [5, 6]}]      # 8 is after the ending began
    assert p["ending"] == {"ids": [7]} and p["body"] == [2, 5, 6, 7]
    q = normalize_plot({"middle": [{"point": "x", "ids": [5, 8]}], "ending": {"ids": [3]},
                        "order_reason": "the result is said first"}, ids)
    assert q["body"] == [5, 8, 3] and q["order_reason"]
    assert normalize_plot({"middle": [], "ending": {"ids": []}}, ids) is None
    assert normalize_plot("nonsense", ids) is None
    r = normalize_plot({"middle": [{"point": "", "ids": [1, 2, 3]}]}, ids)                  # no ending named
    assert r["ending"] == {"ids": [3]} and r["body"] == [1, 2, 3]


@st.composite
def planned(draw):
    """A transcript with a normalised plot over it and its hook candidates."""
    segs, dur = draw(transcript())
    seg_ids = [g["id"] for g in segs]
    body = draw(st.lists(st.sampled_from(seg_ids), min_size=1, max_size=len(seg_ids), unique=True))
    body.sort()
    cut = draw(st.integers(1, len(body)))
    raw = {"title": "t", "goal": draw(st.sampled_from(GOALS)), "hook": {"id": "H1", "kind": draw(st.sampled_from(KINDS))},
           "middle": [{"point": "p", "ids": body[:cut - 1]}], "ending": {"ids": body[cut - 1:]}}
    plot = normalize_plot(raw, seg_ids)
    assume(plot is not None)
    return segs, dur, plot


@given(planned(), st.data())
def test_place_hook_PL2_and_play_order_PO(pl, data):
    segs, dur, plot = pl
    words, removed, ranges = setup(segs)
    cands = hook_candidates(segs, words, removed, dur, 0.5, 6.0, per_segment=4)
    assume(cands)
    c = data.draw(st.sampled_from(cands))

    def secs(order):
        return pieces_seconds(play_pieces(words, order, removed, dur))

    def before(seg):
        return secs(play_order({**plot, "hook": {}, "body": plot["body"][:plot["body"].index(seg)]}, ranges))

    hook, problem = place_hook(plot, c, ranges, words, removed, before, 6.0, 3.0)
    assert place_hook(plot, None, ranges, words, removed, before)[0] is None
    if hook is None:
        assert problem and c["seg"] in plot["body"]
        return
    assert all(hook[k] == c[k] for k in ("seg", "i0", "i1", "text", "seconds"))      # PH1
    in_body = c["seg"] in plot["body"]
    assert (hook["kind"] == "preview") == (hook["mode"] == "front" and in_body)      # PL2a
    a0 = ranges[c["seg"]][0]
    first = min((i for i in range(a0, ranges[c["seg"]][1]) if i not in removed), default=a0)
    inside = max(0.0, words[c["i0"]]["s"] - words[first]["s"])
    if hook["kind"] == "preview":
        assert before(c["seg"]) + inside >= 6.0                                      # PL2b
        assert c["seg"] not in plot["ending"]["ids"]                                 # PL2d
    if hook["mode"] == "opening":
        assert c["seg"] == plot["body"][0] and inside <= 3.0                         # PL2c
    full = {**plot, "hook": hook}
    cta = [i for i in ranges if i not in plot["body"] and i != c["seg"]][:1]     # a hook is never taken from the call to action
    order = play_order(full, ranges, cta)
    hooks = [b for b in order if b["role"] == "hook"]
    assert len(hooks) == (1 if hook["mode"] == "front" else 0)                       # PO1
    if hooks:
        assert order[0] == hooks[0] and (hooks[0]["i0"], hooks[0]["i1"]) == (c["i0"], c["i1"])
    body_blocks = [b for b in order if b["role"] in ("middle", "ending")]
    assert [b["seg"] for b in body_blocks] == plot["body"]                           # PO2
    for k, b in enumerate(body_blocks):
        assert b["role"] == ("ending" if b["seg"] in plot["ending"]["ids"] else "middle")
        a, e = ranges[b["seg"]]
        assert b["i1"] == e and (b["i0"] == a or (k == 0 and hook["mode"] == "opening" and b["i0"] == max(a, min(c["i0"], e - 1))))
    assert [b["seg"] for b in order if b["role"] == "cta"] == cta                    # PO3
    assert all(b["role"] != "cta" for b in order[:len(order) - len(cta)])
    # the words of the line are heard: once, or twice for a preview
    heard = sum(1 for b in order for i in range(b["i0"], b["i1"]) if i == c["i0"])
    assert heard == (2 if hook["kind"] == "preview" else 1)


@given(planned())
def test_opening_hook_and_trim_body_start_TB(pl):
    segs, dur, plot = pl
    words, removed, ranges = setup(segs)
    by_id = {g["id"]: g for g in segs}
    t = trim_body_start(plot, segs)
    assert t["ending"] == plot["ending"]                                             # TB1
    assert t["body"] == plot["body"][len(plot["body"]) - len(t["body"]):]
    assert is_good_opener(by_id[t["body"][0]]["text"]) or t["body"][0] == plot["ending"]["ids"][0]   # TB2
    assert trim_body_start(t, segs) == t                                             # TB3
    cands = hook_candidates(segs, words, removed, dur, 0.5, 6.0)
    h = opening_hook(t, cands, ranges, words, removed)
    a, b = ranges[t["body"][0]]
    assert h["mode"] == "opening" and h["kind"] != "preview" and h["seg"] == t["body"][0]
    assert a <= h["i0"] <= h["i1"] <= b


@given(planned(), st.floats(1, 40))
def test_fit_max_FM1_to_FM3(pl, max_seconds):
    segs, dur, plot = pl
    words, removed, ranges = setup(segs)
    plot = {**plot, "hook": {}}

    def seconds(p):
        return pieces_seconds(play_pieces(words, play_order(p, ranges), removed, dur))

    out = fit_max(plot, seconds, max_seconds)
    assert out["ending"] == plot["ending"] and out["hook"] == plot["hook"]           # FM1
    mid = [i for m in out["middle"] for i in m["ids"]]
    was = [i for m in plot["middle"] for i in m["ids"]]
    assert mid == was[:len(mid)] and out["body"] == mid + out["ending"]["ids"]
    assert seconds(out) <= max_seconds or not mid                                    # FM2
    if seconds(plot) <= max_seconds:
        assert out["body"] == plot["body"] and out["middle"] == plot["middle"]       # FM3


@given(planned(), st.lists(st.integers(0, 25), max_size=6))
def test_add_to_middle_AM1_AM2_and_unused(pl, extra):
    segs, dur, plot = pl
    seg_ids = [g["id"] for g in segs]
    plot = {**plot, "hook": {"seg": seg_ids[0]}}
    spare = unused(plot, segs, banned=seg_ids[-1:])
    assert not set(spare) & (set(plot["body"]) | {seg_ids[0], seg_ids[-1]})
    out = add_to_middle(plot, extra + spare, seg_ids)
    _check_plot({**out, "hook": {"kind": "claim"}}, seg_ids, [])                     # AM1
    assert out["ending"] == plot["ending"]
    assert [i for i in out["body"] if i in plot["body"]] == plot["body"]             # AM2
    assert set(out["body"]) - set(plot["body"]) <= set(extra + spare)


def _plot(goal, hook, body, ending):
    return {"goal": goal, "hook": {"seg": hook[0], "i0": hook[1], "i1": hook[2], "mode": "front"},
            "body": body, "ending": {"ids": ending}}


def test_alike_PL5_examples():
    length = lambda i: 5.0
    a = _plot("learn", (1, 0, 5), [1, 2, 3, 4], [4])
    assert alike(a, _plot("try", (1, 0, 5), [1, 2, 3, 4], [4]), length)              # the same video under another goal
    assert not alike(a, _plot("try", (1, 0, 5), [1, 2, 3], [3]), length)             # another goal, another video
    assert not alike(a, _plot("learn", (7, 0, 5), [1, 2, 3, 6], [6]), length)        # other hook AND other ending
    assert alike(a, _plot("learn", (7, 0, 5), [1, 2, 3, 4], [4]), length)            # only the hook differs
    assert not alike(a, _plot("learn", (1, 0, 5), [1, 7, 8, 9, 4], [4]), length)     # under 70 % shared body
    assert alike(a, _plot("try", (1, 0, 5), [1, 2, 3, 4, 5], [4, 5]), length)        # the endings share a sentence
    assert alike(a, _plot("try", (1, 0, 5), [1, 2, 8, 9, 4], [4]), length)           # same hook, same ending, half the body
    assert not alike(a, _plot("try", (7, 0, 5), [1, 2, 8, 9, 4], [4]), length)       # ... but not with another hook


plot_st = st.builds(lambda goal, hs, body, n_end: _plot(goal, (hs, 0, 4), body, body[-n_end:]),
                    st.sampled_from(GOALS), st.integers(0, 3),
                    st.lists(st.integers(0, 6), min_size=1, max_size=6, unique=True).map(sorted), st.integers(1, 2))


@given(st.lists(plot_st, max_size=7), st.integers(1, 4))
def test_distinct_DI1_to_DI4(plots, limit):
    length = lambda i: 3.0 + i
    kept, dropped = distinct(plots, length, limit)
    assert len(kept) <= limit                                                        # DI3
    idx, k = [], 0
    for p in kept:                                                                   # DI1: a subsequence
        k = next(j for j in range(k, len(plots)) if plots[j] is p)
        idx.append(k)
        k += 1
    assert not plots or idx[0] == 0
    assert all(not alike(kept[a], kept[b], length) for a in range(len(kept)) for b in range(a + 1, len(kept)))   # DI2
    for d, twin in dropped:                                                          # DI4
        assert twin < d and twin in idx and alike(plots[d], plots[twin], length)
    seen = set(idx) | {d for d, _ in dropped}
    assert all(j in seen for j in range(max(idx, default=-1) + 1))


def test_weak_by_rule_and_clean_verdict_PL6():
    segs, _ = _real(["Local models are yours.", "Or even crash, right?", "Exactly.", "It runs on", "Check it out."])
    def last(i):
        return {"ending": {"ids": [i]}}
    assert weak_by_rule(last(0), segs) is None
    assert "question" in weak_by_rule(last(1), segs)
    assert "interjection" in weak_by_rule(last(2), segs)
    assert weak_by_rule(last(3), segs)
    assert weak_by_rule({"ending": {"ids": [99]}}, segs)
    assert clean_verdict({"payoff": "strong", "reason": "it lands", "suggested_line": "x"}) == {
        "weak": False, "reason": "it lands", "suggested_line": None}                 # CV1
    v = clean_verdict({"payoff": "Weak", "reason": "trails off", "suggested_line": " So that is  why. "})
    assert v == {"weak": True, "reason": "trails off", "suggested_line": "So that is why."}
    for junk in (None, [], "strong", {"payoff": 1}, {}):
        assert clean_verdict(junk)["weak"] is True                                   # unreadable never passes


@given(st.lists(st.booleans(), max_size=6), st.integers(0, 4))
def test_TR_to_render(weak, n):
    ps = [{"id": i, "weak": w} for i, w in enumerate(weak)]
    out = to_render(ps, n)
    strong = [p["id"] for p in ps if not p["weak"]]
    assert out == (strong if strong else [p["id"] for p in ps][:n])                 # TR1, TR2


def test_an_ending_said_before_the_story_does_not_throw_the_story_away_NP3():
    raw = {"title": "Dirty data", "goal": "learn", "hook": {"id": "H1", "kind": "claim"},
           "middle": [{"point": "dirty", "ids": [3, 4]}, {"point": "sandbox", "ids": [6, 7]}, {"point": "context", "ids": [9]}],
           "ending": {"ids": [0, 1]}}
    out = normalize_plot(raw, list(range(10)))
    assert out["body"] == [0, 1, 3, 4, 6, 7, 9] and out["ending"]["ids"] == [9]
    assert normalize_plot(out, list(range(10))) == out                               # NP2
    raw["ending"] = {"ids": [7]}                                                     # one stray sentence after it: as before
    raw["middle"] = [{"point": "dirty", "ids": [3, 4, 6]}, {"point": "context", "ids": [9]}]
    assert normalize_plot(raw, list(range(10)))["body"] == [3, 4, 6, 7]


@given(st.lists(st.integers(0, 14), max_size=10), st.lists(st.integers(0, 14), min_size=1, max_size=3))
def test_NP3_never_keeps_less_than_half(mid, end):
    out = normalize_plot({"middle": [{"point": "", "ids": mid}], "ending": {"ids": end}}, list(range(15)))
    asked = set(mid) | set(end)
    assert set(out["body"]) <= asked and 2 * len(out["body"]) >= len(asked)
    assert out["body"] == sorted(out["body"]) and normalize_plot(out, list(range(15))) == out
