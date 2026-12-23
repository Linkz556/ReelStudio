"""Pure plot math: a reel's planned shape - hook, middle, ending, call to action
(docs/plots-and-pacing-plan.md: PL1-PL7).

No I/O: every invariant here is property-tested in tests/test_plot.py (Hypothesis).

The model proposes plots; these functions decide what a plot may be. A hook is never typed by
the model: it PICKS one of the hook lines the rules found in the recording (hook_candidates),
so the words are the speaker's own and start and end on whole words by construction.

segments: [{"id", "start", "end", "text", "words": [{"w", "s", "e"}]}] in recorded order.
words:    pace_math.flat_words(segments); a word is named by its index in that list.
plot:     {"title", "goal", "why", "hook": {...}, "middle": [{"point", "ids"}],
           "ending": {"ids"}, "order_reason", "body": [segment ids in play order]}
"""
from __future__ import annotations

import re
from typing import Sequence

from .pace_math import norm_word, pieces_seconds, play_pieces
from .timing import INTERJECTIONS, is_good_opener, normalize_ids

GOALS = ("journey", "learn", "try")
KINDS = ("claim", "question", "problem", "result", "preview")
CLAUSE_END = ",.;:?!"
# a hook line taken from INSIDE a sentence must begin like a sentence does: with its subject or a
# question word ("these frontier models...", "if we train...") - never "to give you...", "of a
# little series...", "making sure..."
STARTERS = {"i", "i'm", "i'll", "i've", "i'd", "you", "you're", "you'll", "we", "we're", "we'll", "we've", "they",
            "they're", "this", "these", "those", "there", "there's", "the", "a", "an", "my", "your", "our",
            "if", "when", "what", "what's", "why", "who", "where", "every", "everyone", "everybody", "all",
            "most", "no", "nobody", "never", "don't", "do", "does", "can", "let's", "let", "here", "here's",
            "one", "people", "imagine", "stop", "is", "are", "have", "how"}
# a line that stops on one of these stops mid-thought ("...to see if,")
DANGLERS = {"a", "an", "the", "and", "but", "or", "so", "if", "to", "of", "in", "on", "at", "for", "with",
            "that", "which", "who", "because", "cause", "is", "are", "was", "were", "be", "it's", "that's",
            "i'm", "you're", "we're", "they're", "like", "as", "than", "then", "when", "where", "while", "my",
            "your", "our", "their", "this", "these", "those", "its", "his", "her", "from", "by", "about",
            "into", "not", "very", "really", "just", "can", "will", "would", "should", "could", "i", "we",
            "you", "they", "he", "she", "it", "there", "what", "how", "why"}


# --------------------------------------------------------------------------- words of a segment

def segment_ranges(segments: Sequence[dict]) -> dict:
    """segment id -> (i0, i1): its words in the flat word list.
    Invariant SR1: the ranges are disjoint, in order, and cover every word."""
    out, i = {}, 0
    for g in segments:
        n = len(g.get("words", []))
        out[g["id"]] = (i, i + n)
        i += n
    return out


def clauses(words: Sequence[dict], i0: int, i1: int) -> list[tuple[int, int]]:
    """Split the words i0..i1 of one segment into clauses: after every word that ends in
    , . ; : ? ! (the transcriber's punctuation is the only sign of where a thought may stop: a
    speaker also pauses in the middle of one - "I'm not gonna ... lie").
    Invariants: CL1 the clauses partition [i0, i1) in order; CL2 no clause is empty."""
    out, start = [], i0
    for i in range(i0, i1):
        if i == i1 - 1 or str(words[i]["w"])[-1:] in CLAUSE_END:
            out.append((start, i + 1))
            start = i + 1
    return out


def span_text(words: Sequence[dict], i0: int, i1: int, removed: set[int] = frozenset()) -> str:
    return " ".join(str(words[i]["w"]) for i in range(i0, i1) if i not in removed)


def as_line(text: str) -> str:
    """A span of words written as a line of its own: first letter upper-case, a trailing comma
    or dash dropped, a full stop when it ends on none ("these models are scary," -> "These
    models are scary.")."""
    t = str(text or "").strip().rstrip(",;:-– ").strip()
    if not t:
        return ""
    t = t[0].upper() + t[1:]
    return t if t[-1] in ".!?" else t + "."


def stands_alone(text: str, min_words: int = 4) -> bool:
    """PL1's rule half of "understandable with no context": the line passes timing.is_good_opener
    once written as a line of its own, and does not stop on a word that needs a next one."""
    line = as_line(text)
    tokens = [norm_word(w) for w in line.split()]
    tokens = [t for t in tokens if t]
    if not tokens or tokens[-1] in DANGLERS:
        return False
    return is_good_opener(line, min_words)


def hook_candidates(segments: Sequence[dict], words: Sequence[dict], removed: set[int], duration: float,
                    lo: float = 2.0, hi: float = 5.0, per_segment: int = 3, limit: int = 60,
                    skip: Sequence[int] = (), pace: dict | None = None) -> list[dict]:
    """Every line of the recording that may open a reel (PL1): one or more whole clauses of ONE
    sentence, lo..hi seconds long once cut, that stands alone.
    Returns [{"id": "H1", "seg", "i0", "i1", "text", "seconds", "start", "whole"}], recorded order.
    skip: segment ids that never give a hook (the call to action).
    Invariants:
      HC1  a candidate is a range of whole words inside one segment, on clause edges
      HC2  lo <= seconds <= hi, seconds = its length in the reel (pace_math.play_pieces)
      HC3  stands_alone(text)
      HC4  at most per_segment per segment and `limit` in all; ids are H1..Hn, unique
      HC5  it has a word that is not a filler at both ends
      HC6  a candidate that does not begin its sentence begins with a word a sentence can
           begin with (STARTERS, or a word the transcriber wrote with a capital)
    """
    pace = pace or {}
    ranges = segment_ranges(segments)
    out: list[dict] = []
    for g in segments:
        if g["id"] in set(skip):
            continue
        i0, i1 = ranges[g["id"]]
        cl = clauses(words, i0, i1)
        found = []
        for a in range(len(cl)):
            for b in range(a, len(cl)):
                s0, s1 = cl[a][0], cl[b][1]
                while s0 < s1 and s0 in removed:                 # HC5: never starts or ends on a filler
                    s0 += 1
                while s1 > s0 and s1 - 1 in removed:
                    s1 -= 1
                if s1 <= s0:
                    continue
                secs = pieces_seconds(play_pieces(words, [{"role": "hook", "i0": s0, "i1": s1}], removed,
                                                  duration, **pace))
                if secs > hi + 1e-9:
                    break
                if secs < lo - 1e-9:
                    continue
                text = span_text(words, s0, s1, removed)
                if not stands_alone(text):
                    continue
                if a > 0:                                        # HC6: from inside the sentence
                    raw = str(words[s0]["w"])
                    if norm_word(raw) not in STARTERS and not (raw[:1].isupper() and norm_word(raw) != "oh"):
                        continue
                whole = s0 == min((i for i in range(i0, i1) if i not in removed), default=i0) and b == len(cl) - 1
                # best first: a line that ends its sentence, then one that begins it, then the shorter
                rank = (0 if str(words[s1 - 1]["w"])[-1:] in ".!?" else 1, 0 if a == 0 else 1, secs)
                found.append((rank, {"seg": g["id"], "i0": s0, "i1": s1, "text": as_line(text),
                                     "seconds": round(secs, 2), "start": a == 0, "whole": bool(whole)}))
        seen: set[tuple[int, int]] = set()
        for _, c in sorted(found, key=lambda x: x[0]):
            if (c["i0"], c["i1"]) in seen or sum(1 for x in out if x["seg"] == g["id"]) >= per_segment:
                continue
            seen.add((c["i0"], c["i1"]))
            out.append(c)
    out.sort(key=lambda c: (c["i0"], c["i1"]))
    if len(out) > limit:                                         # spread over the whole recording
        step = len(out) / limit
        out = [out[int(k * step)] for k in range(limit)]
    return [{"id": f"H{k + 1}", **c} for k, c in enumerate(out)]


# --------------------------------------------------------------------------- the call to action

DAILY = re.compile(r"\b(every\s?day|everyday|daily|each day|every single day)\b", re.I)
SERIES = re.compile(r"\b(post|posting|reel|reels|video|videos|upload|uploading|series|episode|show(?:ing)? you)\b", re.I)
FOLLOW = re.compile(r"\b(follow (?:me|us|along|for)|follow this|subscribe|join (?:me|us)|stay tuned|"
                    r"be on the lookout|come along|see you (?:tomorrow|in the next)|tune in|part two|next (?:video|reel|one))\b",
                    re.I)


def cta_shortlist(segments: Sequence[dict], max_len: float = 12.0) -> list[dict]:
    """Lines that MAY be a call to action (PL7), strongest first: [{"ids", "text", "tier"}].
    tier "daily" = says it is posted every day (with a word about posting or the series);
    tier "follow" = asks to follow along / join / stay tuned. A short follow line right before
    one ("So join us. Every day I'm posting a reel...") is taken with it.
    Among equals the LAST one said wins (a sign-off is said at the end).
    Invariants: CT1 ids are consecutive segments of the recording, <= max_len seconds together;
    CT2 every entry really matches its tier; CT3 "daily" entries come before "follow" entries.
    Never invents one: no match, no entry."""
    out = []
    for k, g in enumerate(segments):
        text = str(g.get("text", ""))
        daily = bool(DAILY.search(text) and SERIES.search(text))
        follow = bool(FOLLOW.search(text))
        if not daily and not follow:
            continue
        group = [g]
        if k > 0:
            p = segments[k - 1]
            if (FOLLOW.search(str(p.get("text", ""))) and p["end"] - p["start"] <= 2.5
                    and g["start"] - p["end"] <= 1.0 and g["end"] - p["start"] <= max_len):
                group = [p, g]
        if group[-1]["end"] - group[0]["start"] > max_len:
            continue
        out.append({"ids": [x["id"] for x in group], "text": " ".join(str(x.get("text", "")).strip() for x in group),
                    "tier": "daily" if daily else "follow", "_k": k})
    out.sort(key=lambda c: (0 if c["tier"] == "daily" else 1, -c["_k"]))
    return [{k: v for k, v in c.items() if k != "_k"} for c in out]


# --------------------------------------------------------------------------- one plot

def _points(raw, seg_ids: Sequence[int], banned: set[int]) -> list[dict]:
    """The model's middle -> [{"point", "ids"}]: valid ids, no id twice, every id in recorded
    order (a point whose sentences lie around another point's is split in two)."""
    label: dict[int, str] = {}
    taken = set(banned)
    for r in raw if isinstance(raw, list) else []:
        if isinstance(r, dict):
            ids, point = r.get("ids", r.get("segments", [])), str(r.get("point") or r.get("title") or "")
        else:
            ids, point = [r], ""
        if not isinstance(ids, list):
            ids = [ids]
        for i in normalize_ids(ids, seg_ids):
            if i not in taken:
                taken.add(i)
                label[i] = " ".join(point.split())[:80]
    out: list[dict] = []
    for i in seg_ids:
        if i not in label:
            continue
        if out and out[-1]["point"] == label[i]:
            out[-1]["ids"].append(i)
        else:
            out.append({"point": label[i], "ids": [i]})
        label.pop(i)
    return out


def normalize_plot(raw, seg_ids: Sequence[int], banned: Sequence[int] = ()) -> dict | None:
    """One plot as the model wrote it -> a plot the rules accept, or None when it has no body.
    banned: segment ids a body may never hold (the call to action, PL7).
    The ending is the LAST thing of the body. Without an order_reason the body is in recorded
    order and stops at the ending: sentences recorded after the ending's first one are dropped
    from the middle. With an order_reason the ending may be played after later-recorded middle
    sentences - the one reordering a plot may ask for.
    Invariants:
      PL3a no segment is in the body twice; middle points and ending are pairwise disjoint
      PL3b the middle is in recorded order, and so is the ending; without order_reason the
           whole body is
      PL3c body == middle ids (point after point) + ending ids
      PL7a no banned id is in the body
      NP1  goal is one of GOALS, hook kind one of KINDS, only ids of seg_ids, ending not empty
      NP2  idempotent: normalizing the result again changes nothing
      NP3  an ending said before most of the middle is no ending (cutting there would throw the
           story away): the last sentence of the middle ends the plot, and nothing is lost
    """
    if not isinstance(raw, dict):
        return None
    ban = set(banned)
    pos = {i: k for k, i in enumerate(seg_ids)}
    end_raw = raw.get("ending")
    if isinstance(end_raw, dict):
        end_raw = end_raw.get("ids", end_raw.get("segments", []))
    if not isinstance(end_raw, list):
        end_raw = [end_raw]
    ending = [i for i in normalize_ids(end_raw, seg_ids) if i not in ban]
    middle = _points(raw.get("middle"), seg_ids, ban | set(ending))
    reason = " ".join(str(raw.get("order_reason") or "").split())[:200]
    if not ending and middle:                         # no ending named: the last sentence is it
        last = middle[-1]["ids"].pop()
        ending = [last]
        middle = [p for p in middle if p["ids"]]
    if not ending:
        return None
    if not reason:
        ids = [i for p in middle for i in p["ids"]]
        late = sum(pos[i] > pos[ending[0]] for i in ids)
        if late > len(ids) - late:                    # NP3: the "ending" was said first
            last = max(ids, key=pos.get)
            middle = _points([{"point": "", "ids": ending}] + middle, seg_ids, ban | {last})
            ending = [last]
    if not reason:                                    # recorded order: nothing plays after the payoff began
        first = pos[ending[0]]
        middle = [{**p, "ids": [i for i in p["ids"] if pos[i] < first]} for p in middle]
        middle = [p for p in middle if p["ids"]]
    elif all(pos[i] < pos[ending[0]] for p in middle for i in p["ids"]):
        reason = ""                                   # nothing is out of order after all
    hook = raw.get("hook") if isinstance(raw.get("hook"), dict) else {"id": raw.get("hook")}
    kind = str(hook.get("kind") or "").strip().lower()
    goal = str(raw.get("goal") or "").strip().lower()
    return {"title": " ".join(str(raw.get("title") or "").split())[:80],
            "goal": goal if goal in GOALS else "learn",
            "why": " ".join(str(raw.get("why") or "").split())[:300],
            "hook": {"id": str(hook.get("id") or "").strip().upper() or None,
                     "kind": kind if kind in KINDS else "claim"},
            "middle": middle, "ending": {"ids": ending}, "order_reason": reason,
            "body": [i for p in middle for i in p["ids"]] + ending}


def trim_body_start(plot: dict, segments: Sequence[dict]) -> dict:
    """A reel never opens on a fragment: leading body sentences that are not a good opener
    (timing.is_good_opener) are dropped while the hook does not play in front of them.
    Invariants: TB1 only leading MIDDLE sentences are dropped (never the ending); TB2 the first
    body sentence is a good opener, or it is the ending's first; TB3 idempotent."""
    by_id = {g["id"]: g for g in segments}
    middle = [{**p, "ids": list(p["ids"])} for p in plot["middle"]]
    while middle and not is_good_opener(by_id[middle[0]["ids"][0]].get("text", "")):
        middle[0]["ids"].pop(0)
        if not middle[0]["ids"]:
            middle.pop(0)
    return {**plot, "middle": middle, "body": [i for p in middle for i in p["ids"]] + list(plot["ending"]["ids"])}


def place_hook(plot: dict, cand: dict | None, ranges: dict, words: Sequence[dict], removed: set[int],
               seconds_before, min_repeat_gap: float = 6.0, max_skip: float = 3.0) -> tuple[dict | None, str]:
    """Decide how the picked hook line `cand` plays in `plot` (PL2). Returns (hook, problem):
    hook is None with a reason when this line cannot open this plot.
    seconds_before(seg) -> reel seconds of body that play before that body segment.
      mode "front"   - the line plays first, as its own block
      mode "opening" - the line is in the first body sentence: the reel starts ON the line (the
                       at most max_skip seconds that sentence says before it are left out) and
                       goes on from there - the line is heard once, in place
    Invariants:
      PL2a kind == "preview"  <=>  mode "front" and the line's sentence is in the body: it is
           heard again, in full, in its place
      PL2b a preview's own words come again at least min_repeat_gap seconds into the body, so a
           teaser is never repeated right after itself
      PL2c a line from the opening sentence is mode "opening" when at most max_skip seconds of
           that sentence come before it; later in that sentence it is a preview (PL2b) or refused
      PL2d a preview is never taken from the ending: the payoff would be heard first and the
           ending would only repeat the hook
      PH1  the hook keeps the candidate's words exactly (seg, i0, i1, text, seconds)
    """
    if cand is None:
        return None, "no such hook line"
    body = plot["body"]
    kind = plot["hook"]["kind"]
    base = {"id": cand["id"], "seg": cand["seg"], "i0": cand["i0"], "i1": cand["i1"], "text": cand["text"],
            "seconds": cand["seconds"]}
    question = "question" if cand["text"].rstrip().endswith("?") else "claim"
    if cand["seg"] not in body:
        return {**base, "mode": "front", "kind": question if kind == "preview" else kind}, ""
    i0, i1 = ranges[cand["seg"]]
    first = min((i for i in range(i0, i1) if i not in removed), default=i0)
    inside = max(0.0, words[cand["i0"]]["s"] - words[first]["s"])
    if cand["seg"] == body[0] and inside <= max_skip:
        return {**base, "mode": "opening", "kind": question if kind == "preview" else kind}, ""
    if cand["seg"] in plot["ending"]["ids"]:
        return None, "it is the ending of this video: the ending would only repeat the hook"
    if seconds_before(cand["seg"]) + inside < min_repeat_gap:
        return None, f"its words would be heard again less than {min_repeat_gap:g}s into the reel"
    return {**base, "mode": "front", "kind": "preview"}, ""


def opening_hook(plot: dict, cands: Sequence[dict], ranges: dict, words: Sequence[dict], removed: set[int],
                 lo: float = 2.0, hi: float = 5.0) -> dict:
    """The hook when no picked line is usable: the reel simply opens on its first body sentence.
    The hook shown is the candidate that starts that sentence, else the sentence's first words:
    up to the last clause end inside lo..hi seconds, else up to hi seconds.
    Always mode "opening" from the sentence's first word (PL2c), never a preview."""
    seg = plot["body"][0]
    i0, i1 = ranges[seg]
    first = min((i for i in range(i0, i1) if i not in removed), default=i0)
    for c in cands:
        if c["seg"] == seg and c["i0"] == first:
            return {"id": c["id"], "seg": seg, "i0": c["i0"], "i1": c["i1"], "text": c["text"],
                    "seconds": c["seconds"], "mode": "opening", "kind": "claim"}
    if first >= i1:
        return {"id": None, "seg": seg, "i0": i0, "i1": i1, "text": "", "seconds": 0.0, "mode": "opening", "kind": "claim"}
    t0 = words[first]["s"]
    inside = [i + 1 for i in range(first, i1) if words[i]["e"] - t0 <= hi] or [first + 1]
    ends = [b for _, b in clauses(words, i0, i1) if b in inside and words[b - 1]["e"] - t0 >= lo]
    end = ends[-1] if ends else inside[-1]
    return {"id": None, "seg": seg, "i0": first, "i1": end, "text": as_line(span_text(words, first, end, removed)),
            "seconds": round(max(words[end - 1]["e"] - t0, 0.0), 2), "mode": "opening", "kind": "claim"}


def play_order(plot: dict, ranges: dict, cta_ids: Sequence[int] = ()) -> list[dict]:
    """The plot as blocks of words in play order (pace_math's `order`): the hook when it plays in
    front, every body sentence, then the call to action (PL7: last, after the payoff).
    Invariants: PO1 a "front" hook is the first block and the only "hook" block; PO2 body
    blocks follow plot["body"] exactly, role "ending" for the ending's sentences and "middle"
    for the others - whole sentences, except that an "opening" hook makes the first one start
    on the hook's first word; PO3 the call to action's blocks are last and are never body
    sentences."""
    out = []
    hook = plot.get("hook") or {}
    if hook.get("mode") == "front":
        out.append({"role": "hook", "i0": hook["i0"], "i1": hook["i1"], "seg": hook["seg"]})
    ending = set(plot["ending"]["ids"])
    for k, i in enumerate(plot["body"]):
        a, b = ranges[i]
        if k == 0 and hook.get("mode") == "opening" and hook.get("seg") == i:
            a = min(max(a, int(hook.get("i0", a))), max(b - 1, a))
        out.append({"role": "ending" if i in ending else "middle", "i0": a, "i1": b, "seg": i})
    for i in cta_ids:
        if i in ranges and i not in plot["body"]:
            a, b = ranges[i]
            out.append({"role": "cta", "i0": a, "i1": b, "seg": i})
    return out


def fit_max(plot: dict, seconds, max_seconds: float) -> dict:
    """PL4: a plot over max_seconds loses middle sentences from the END of the middle until it
    fits. seconds(plot) -> its length in the reel.
    Invariants: FM1 the ending, the hook and the order of what is left are untouched; FM2 the
    result is at most max_seconds long, or its middle is empty; FM3 a plot that fits is unchanged."""
    middle = [{**p, "ids": list(p["ids"])} for p in plot["middle"]]
    cur = {**plot, "middle": middle}
    while middle and seconds(cur) > max_seconds:
        middle[-1]["ids"].pop()
        if not middle[-1]["ids"]:
            middle.pop()
        cur = {**plot, "middle": middle, "body": [i for p in middle for i in p["ids"]] + list(plot["ending"]["ids"])}
    return {**cur, "body": [i for p in middle for i in p["ids"]] + list(plot["ending"]["ids"])}


def unused(plot: dict, segments: Sequence[dict], banned: Sequence[int] = (), min_len: float = 1.0) -> list[int]:
    """Segment ids a too-short plot could still take (PL4): not in its body, not its hook's
    sentence, not banned, at least min_len long and not a bare interjection."""
    have = set(plot["body"]) | set(banned) | {(plot.get("hook") or {}).get("seg")}
    out = []
    for g in segments:
        toks = [norm_word(w) for w in str(g.get("text", "")).split()]
        toks = [t for t in toks if t]
        if g["id"] in have or g["end"] - g["start"] < min_len or not toks or all(t in INTERJECTIONS for t in toks):
            continue
        out.append(g["id"])
    return out


def add_to_middle(plot: dict, ids: Sequence[int], seg_ids: Sequence[int]) -> dict:
    """Put more sentences into the middle (PL4, the answer to "too short"): each goes where it
    was recorded, never after the ending began (unless the plot reorders), never twice.
    Invariants: AM1 normalize_plot's invariants still hold; AM2 nothing already in the plot moves."""
    pos = {i: k for k, i in enumerate(seg_ids)}
    have = set(plot["body"])
    first_end = pos[plot["ending"]["ids"][0]]
    new = [i for i in normalize_ids(list(ids), seg_ids)
           if i not in have and (plot.get("order_reason") or pos[i] < first_end)]
    if not new:
        return plot
    flat = [(i, k) for k, p in enumerate(plot["middle"]) for i in p["ids"]]
    middle = [{**p, "ids": list(p["ids"])} for p in plot["middle"]]
    for i in new:
        before = [k for j, k in flat if pos[j] < pos[i]]
        if not middle:
            middle.append({"point": "", "ids": [i]})
        else:
            k = before[-1] if before else 0
            middle[k]["ids"] = sorted(middle[k]["ids"] + [i], key=lambda j: pos[j])
        flat = [(j, k) for k, p in enumerate(middle) for j in p["ids"]]
    middle.sort(key=lambda p: pos[p["ids"][0]])
    return {**plot, "middle": middle, "body": [i for p in middle for i in p["ids"]] + list(plot["ending"]["ids"])}


# --------------------------------------------------------------------------- several plots

def _hook_key(p: dict) -> tuple:
    h = p.get("hook") or {}
    return (h.get("seg"), h.get("i0"), h.get("i1"), h.get("mode"))


def _same_hook(a: dict, b: dict) -> bool:
    ha, hb = a.get("hook") or {}, b.get("hook") or {}
    if ha.get("seg") != hb.get("seg"):
        return False
    lo, hi = max(ha.get("i0", 0), hb.get("i0", 0)), min(ha.get("i1", 0), hb.get("i1", 0))
    short = min(ha.get("i1", 0) - ha.get("i0", 0), hb.get("i1", 0) - hb.get("i0", 0))
    return short > 0 and (hi - lo) / short > 0.5


def shared_body(a: dict, b: dict, length) -> float:
    """How much of two bodies is the same footage: seconds in both / seconds in either (0..1).
    length(seg id) -> seconds."""
    sa, sb = set(a["body"]), set(b["body"])
    either = sum(length(i) for i in sa | sb)
    return sum(length(i) for i in sa & sb) / either if either > 0 else 1.0


SAME_ENDS = 0.5            # PL5: body share that makes two plots with the same hook and ending one video


def alike(a: dict, b: dict, length, max_shared: float = 0.7) -> bool:
    """PL5: two plots that would give (nearly) the same video.
    They are NOT alike when hook AND ending differ, or under max_shared of the body is shared,
    or the goal differs AND the ending does. Two endings differ when they share no sentence.
    A goal is only a word on the plan: two plots that end the same way and share most of their
    body are the same video whatever goal is written on them, and whichever three seconds open
    them ("changing the hook barely changes the reel"). With the same hook AND the same ending,
    half the body shared is enough (SAME_ENDS)."""
    other_end = not set(a["ending"]["ids"]) & set(b["ending"]["ids"])
    if other_end and (not _same_hook(a, b) or a["goal"] != b["goal"]):
        return False
    both = _same_hook(a, b) and not other_end
    return shared_body(a, b, length) >= (min(max_shared, SAME_ENDS) if both else max_shared)


def distinct(plots: Sequence[dict], length, limit: int = 3, max_shared: float = 0.7) -> tuple[list[dict], list[tuple[int, int]]]:
    """PL5: keep plots, best first, dropping each one that is alike an earlier kept one.
    Returns (kept, dropped) with dropped = [(index dropped, index of the plot it is alike)].
    Invariants: DI1 kept is a subsequence of plots, the first plot is always kept; DI2 no two
    kept plots are alike; DI3 len(kept) <= limit; DI4 every plot left out below the limit is
    alike a kept one that came before it."""
    kept: list[tuple[int, dict]] = []
    dropped: list[tuple[int, int]] = []
    for k, p in enumerate(plots):
        if len(kept) >= limit:
            break
        twin = next((j for j, q in kept if alike(p, q, length, max_shared)), None)
        if twin is None:
            kept.append((k, p))
        else:
            dropped.append((k, twin))
    return [p for _, p in kept], dropped


# --------------------------------------------------------------------------- the ending

def to_render(plots: Sequence[dict], weak_render: int = 2) -> list[int]:
    """The ids of the plots that are rendered without being asked for, in the order given (best first).
    Invariants:
      TR1  every plot with a strong ending is rendered, and then no weak one
      TR2  when every plot is weak the first `weak_render` are rendered, so a clip always gives
           something to watch; the others are held (0: all are held)"""
    strong = [p["id"] for p in plots if not p.get("weak")]
    return strong or [p["id"] for p in plots][:max(0, int(weak_render))]


def weak_by_rule(plot: dict, segments: Sequence[dict], min_len: float = 1.0) -> str | None:
    """The dangling-end rules (timing._dangling) as a reason, or None: a reel that ENDS on a
    question, an interjection or a fragment has a weak ending whatever the judge says (PL6)."""
    by_id = {g["id"]: g for g in segments}
    last = by_id.get(plot["ending"]["ids"][-1])
    if last is None:
        return "the ending names no sentence of the recording"
    text = str(last.get("text", "")).strip()
    toks = [norm_word(w) for w in text.split()]
    toks = [t for t in toks if t]
    if text.endswith("?"):
        return "the last line is a question that is left open"
    if not toks or all(t in INTERJECTIONS for t in toks):
        return "the last line is only an interjection"
    if last["end"] - last["start"] < min_len:
        return f"the last line is a fragment under {min_len:g}s"
    if text[-1:] not in ".!":
        return "the last line does not finish its sentence"
    return None


def clean_verdict(raw) -> dict:
    """The judge's answer -> {"weak": bool, "reason": str, "suggested_line": str | None}.
    Anything that is not a clear "strong" is weak (a judge that cannot be read never passes a reel).
    Invariant CV1: suggested_line is only kept for a weak ending."""
    raw = raw if isinstance(raw, dict) else {}
    weak = str(raw.get("payoff") or "").strip().lower() != "strong"
    line = " ".join(str(raw.get("suggested_line") or "").split())[:240]
    return {"weak": weak, "reason": " ".join(str(raw.get("reason") or "").split())[:300],
            "suggested_line": (line or None) if weak else None}


