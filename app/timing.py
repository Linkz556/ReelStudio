"""Pure timing math for ReelStudio - no I/O, no GPU, so every rule here is property-tested
(tests/test_invariants.py). Steps call these functions; they never re-implement the math.

Notation: an interval is [s, e] with s < e. A list of intervals is "normal" when it is
sorted and pairwise disjoint: e_i < s_{i+1}.
"""
from __future__ import annotations

from typing import Callable, Sequence



# --------------------------------------------------------------------------- intervals

def merge(intervals: Sequence[Sequence[float]], gap: float = 0.0) -> list[list[float]]:
    """Union of intervals, also joining neighbours closer than `gap`.
    Invariants:
      M1  output is normal: sorted and e_i + gap < s_{i+1}
      M2  every input interval is contained in exactly one output interval
      M3  every output point lies in some input interval or in a gap < `gap` between two
      M4  idempotent: merge(merge(x)) == merge(x)
    """
    out: list[list[float]] = []
    for s, e in sorted([float(a), float(b)] for a, b in intervals if b > a):
        if out and s <= out[-1][1] + gap:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def subtract(a: Sequence[int], b: Sequence[int]) -> list[list[int]]:
    """a minus b, for half-open intervals [s, e).
    Invariants: S1 pieces are inside a, S2 pieces don't touch b, S3 len(a) = len(pieces) + len(a ∩ b)."""
    s, e = a
    bs, be = b
    if be <= s or bs >= e:
        return [[s, e]]
    out = []
    if bs > s:
        out.append([s, bs])
    if be < e:
        out.append([be, e])
    return out


def keep_intervals(words: Sequence[dict], duration: float, max_pause: float,
                   pad_before: float, pad_after: float, blocked: Sequence[dict] = ()) -> list[list[float]]:
    """Speech islands -> padded keep intervals (source seconds).
    words:   [{"s","e"}] kept words in time order.
    blocked: [{"s","e"}] words that were cut (content cuts, fillers) - padding never reaches into
             them and two islands are never joined across one, so no clipped "Ex-" of a removed
             word is heard at a cut.
    Invariants:
      K1  output is normal (sorted, disjoint) and inside [0, duration]
      K2  every word [s, e] (clipped to [0, duration]) is fully inside one keep interval
      K3  no gap inside an interval is longer than max_pause + pad_before + pad_after,
          i.e. a pause > that is always removed
      K4  a blocked word that no kept word overlaps is never inside a keep interval
    """
    eps = 1e-9
    kept = sorted(words, key=lambda w: w["s"])
    # blocked words that really stand apart from every kept word (WhisperX times can overlap)
    free = sorted(((b["s"], b["e"]) for b in blocked
                   if b["e"] > b["s"] and not any(w["s"] < b["e"] - eps and w["e"] > b["s"] + eps for w in kept)))
    islands: list[list[float]] = []
    for w in kept:
        if islands and w["s"] - islands[-1][1] <= max_pause and not any(
                islands[-1][1] - eps <= bs and be <= w["s"] + eps for bs, be in free):
            islands[-1][1] = max(islands[-1][1], w["e"])
        else:
            islands.append([w["s"], w["e"]])
    padded = []
    for s, e in islands:
        lo = max([0.0, s - pad_before] + [be for bs, be in free if be <= s + eps])
        hi = min([duration, e + pad_after] + [bs for bs, be in free if bs >= e - eps])
        padded.append([min(lo, s), max(hi, e) if hi >= e else e])
    padded = [[max(0.0, a), min(duration, b)] for a, b in padded]
    return merge([p for p in padded if p[1] > p[0]])


MODEL_CUT_REASON = "cut by model"


def _as_id(x) -> int | None:
    """An int segment id from 3, "3" or 3.0; None for anything else (bools included)."""
    if isinstance(x, bool):
        return None
    if isinstance(x, int):
        return x
    if isinstance(x, float) and x.is_integer():
        return int(x)
    if isinstance(x, str):
        t = x.strip()
        body = t[1:] if t.startswith("-") else t
        if body and body.isascii() and body.isdigit():        # "¹" or "٣" are digits to Python, not ids
            return int(t)
    return None


def normalize_removals(raw, segment_ids: Sequence[int]) -> list[dict]:
    """The model's "remove" list -> [{"id", "reason"}]. Accepts bare ids (the format the
    prompt asks for: [3, 7]) and {"id", "reason"} objects (older replies, hand edits).
    Invariants:
      N1  every output id exists in segment_ids
      N2  output ids are unique (first occurrence wins, order kept)
      N3  every valid id in raw appears in the output (nothing the model cut is dropped)
      N4  idempotent: normalize(normalize(x)) == normalize(x)
    """
    ids, out, seen = set(segment_ids), [], set()
    for r in raw if isinstance(raw, list) else []:
        if isinstance(r, dict):
            i, reason = _as_id(r.get("id")), str(r.get("reason") or MODEL_CUT_REASON)
        else:
            i, reason = _as_id(r), MODEL_CUT_REASON
        if i is not None and i in ids and i not in seen:
            seen.add(i)
            out.append({"id": i, "reason": reason})
    return out


MAX_RANGE = 2000          # a model "range" [a, b] never expands past this many ids


def normalize_ids(raw, segment_ids: Sequence[int]) -> list[int]:
    """A model's list of segment ids -> clean ids, in transcript order.
    Accepts bare ids (3, "3", 3.0), {"id": 3} objects and two-int ranges [a, b] (inclusive).
    Invariants:
      I1  every output id exists in segment_ids
      I2  unique, in the order of segment_ids (transcript order)
      I3  every valid bare id in raw is in the output (nothing the model chose is lost)
      I4  idempotent: normalize_ids(normalize_ids(x)) == normalize_ids(x)
    """
    chosen: set[int] = set()
    for r in raw if isinstance(raw, list) else []:
        if isinstance(r, dict):
            r = r.get("id")
        if isinstance(r, (list, tuple)):
            ab = [_as_id(x) for x in r]
            if len(ab) == 2 and None not in ab:
                a, b = sorted(ab)
                chosen.update(range(a, min(b, a + MAX_RANGE) + 1))
            continue
        i = _as_id(r)
        if i is not None:
            chosen.add(i)
    out, seen = [], set()
    for i in segment_ids:
        if i in chosen and i not in seen:
            seen.add(i)
            out.append(i)
    return out


def keep_to_removals(kept: Sequence[int], segment_ids: Sequence[int],
                     reason: str = "not kept by model") -> list[dict]:
    """The model's keep list -> the removal list every later step reads ([{"id", "reason"}]).
    Invariants:
      KR1  no kept id is removed
      KR2  kept (valid ids) + removed = every segment id, exactly once
      KR3  removals follow transcript order
    """
    keep = set(kept)
    out, seen = [], set()
    for i in segment_ids:
        if i not in keep and i not in seen:
            seen.add(i)
            out.append({"id": i, "reason": reason})
    return out


INTERJECTIONS = {"exactly", "yeah", "yes", "yep", "right", "mm", "hmm", "mm-hmm", "mhm", "uh-huh", "okay",
                 "ok", "sure", "true", "totally", "definitely", "absolutely", "nice", "cool", "wow", "oh"}


def _dangling(seg: dict, min_len: float) -> bool:
    """A sentence a reel must not END on: a question, an interjection, or a fragment < min_len s."""
    text = str(seg.get("text", "")).strip()
    words = [w.strip(".,!?;:\"'").lower() for w in text.split()]
    words = [w for w in words if w]
    return (text.endswith("?") or not words or all(w in INTERJECTIONS for w in words)
            or seg["end"] - seg["start"] < min_len)


LEAD_INS = {"um", "uh", "er", "erm", "hmm", "so", "well", "okay", "ok", "now", "yeah", "alright", "right"}
CONTINUATIONS = {"and", "but", "or", "nor", "yet", "because", "cause", "cuz", "which", "that", "then", "also",
                 "too", "really", "plus", "though", "although", "whereas", "while", "until", "unless",
                 "anyway", "otherwise", "instead", "like", "basically", "actually", "even", "either"}


def is_good_opener(text: str, min_words: int = 5) -> bool:
    """A line a reel (or its hook) may START with - the hard veto for obvious fragments.
    Spoken lead-ins are skipped first ("Um,", "So,", "Well,", "you know,"): the edit cuts fillers
    and a leading "So" is fine. Then the line is a fragment when it continues an earlier thought
    (first word "and/but/or/really/because/which/like..." as in "Or, or what class...", "Um, really
    what you're...", "but the harness..."), starts lower-case with no lead-in (the transcriber's mark
    of a mid-sentence start), has fewer than min_words words, or does not end a sentence (. ! ?).
    Whether a line passing this veto makes sense on its own is judged by the model, which only
    gets these lines to choose from."""
    t = str(text or "").strip()
    raw = t.split()
    words = [w.strip(".,!?;:\"'()-").lower() for w in raw]
    i = 0
    while i < len(words) and (words[i] in LEAD_INS or not words[i]
                              or (words[i] == "you" and i + 1 < len(words) and words[i + 1] == "know")
                              or (words[i] == "know" and i > 0 and words[i - 1] == "you")):
        i += 1
    rest = [w for w in words[i:] if w]
    if len(rest) < min_words or not t or t[-1] not in ".!?":
        return False
    if i == 0 and not t[0].isupper():
        return False
    return rest[0] not in CONTINUATIONS


def trim_fragment_start(kept: Sequence[int], segments: Sequence[dict], min_keep: float) -> list[int]:
    """Drop leading kept sentences a reel must not OPEN on (see is_good_opener).
    Invariants:
      TS1  the result is kept minus a (possibly empty) run of its FIRST sentences, order unchanged
      TS2  if anything was dropped, the kept speech left is >= min_keep seconds
      TS3  the first kept sentence is a good opener - unless dropping it would go below min_keep
           or it is the only one
      TS4  idempotent
    """
    by_id = {g["id"]: g for g in segments}
    order = [g["id"] for g in segments if g["id"] in set(kept)]
    while len(order) > 1 and not is_good_opener(by_id[order[0]].get("text", "")):
        if sum(by_id[i]["end"] - by_id[i]["start"] for i in order[1:]) < min_keep:
            break
        order.pop(0)
    return order


def trim_dangling_end(kept: Sequence[int], segments: Sequence[dict], min_keep: float,
                      min_len: float = 1.0) -> list[int]:
    """Drop trailing kept sentences a reel must not end on ("Or even crash, right?", "Exactly.").
    kept: kept segment ids; segments: [{"id", "start", "end", "text"}] in transcript order.
    Invariants:
      TE1  the result is kept minus a (possibly empty) run of its LAST sentences, order unchanged
      TE2  if anything was dropped, the kept speech left is >= min_keep seconds
      TE3  the last kept sentence is not dangling - unless dropping it would go below min_keep
      TE4  idempotent
    """
    by_id = {g["id"]: g for g in segments}
    order = [g["id"] for g in segments if g["id"] in set(kept)]
    while len(order) > 1 and _dangling(by_id[order[-1]], min_len):
        if sum(by_id[i]["end"] - by_id[i]["start"] for i in order[:-1]) < min_keep:
            break
        order.pop()
    return order


def content_removals(llm_removed: Sequence[dict], force_keep: Sequence[int],
                     segment_ids: Sequence[int]) -> dict[int, str]:
    """Segments to cut for content -> reason.
    Invariants: C1 never contains a force_keep id, C2 only ids that exist."""
    ids, keep = set(segment_ids), set(force_keep)
    return {r["id"]: r.get("reason", "") for r in llm_removed
            if r.get("id") in ids and r["id"] not in keep}


# --------------------------------------------------------------------------- timeline

def build_clips(segments: Sequence[Sequence[int]]) -> list[dict]:
    """Lay source frame ranges end to end on the output timeline.
    Invariants:
      T1  out_in_0 = 0 and out_out_k = out_in_{k+1} (no holes, no overlap)
      T2  out_out - out_in = src_out - src_in for every clip (no speed change)
      T3  total output length = sum of input lengths
    """
    clips, pos = [], 0
    for a, b in segments:
        if b - a <= 0:
            continue
        clips.append({"src_in": int(a), "src_out": int(b), "out_in": pos, "out_out": pos + int(b - a)})
        pos += int(b - a)
    return clips


def hook_first(keep: Sequence[Sequence[int]], hook: Sequence[int] | None,
               min_len: int = 2) -> list[list[int]]:
    """Reorder kept frame ranges so the spoken hook [hs, he) plays first.
    Invariants:
      H1  output ranges are pairwise disjoint and each is inside some kept range
      H2  every kept frame is in the output unless its piece is shorter than min_len
      H3  the leading pieces are exactly keep ∩ hook, in source order
    """
    keep = [[int(a), int(b)] for a, b in keep if b - a >= min_len]
    if hook is None:
        return keep
    hs, he = hook
    front = [[max(a, hs), min(b, he)] for a, b in keep if min(b, he) - max(a, hs) >= min_len]
    rest = []
    for k in keep:
        parts = [k]
        for f in front:
            parts = [p for q in parts for p in subtract(q, f)]
        rest += [p for p in parts if p[1] - p[0] >= min_len]
    return front + rest


def out_to_src(clips: Sequence[dict], out_frame: int) -> int | None:
    """Output frame -> source frame: every output frame shows exactly one source frame.
    Invariant TM1: out_frame is in src_to_outs(clips, out_to_src(clips, out_frame)) for every
    out_frame in [0, total) - and when no source frame is in the reel twice,
    src_to_out(out_to_src(f)) == f."""
    for c in clips:
        if c["out_in"] <= out_frame < c["out_out"]:
            return c["src_in"] + out_frame - c["out_in"]
    return None


def src_to_outs(clips: Sequence[dict], src_frame: int) -> list[int]:
    """Source frame -> EVERY output frame that shows it, in output order: none when it was cut,
    two when the moment is a teaser hook AND plays again in its sentence.
    Invariant TM2: out_to_src(clips, f) == src_frame for every f returned, and no other output
    frame shows src_frame."""
    return [c["out_in"] + src_frame - c["src_in"] for c in clips if c["src_in"] <= src_frame < c["src_out"]]


def src_to_out(clips: Sequence[dict], src_frame: int) -> int | None:
    """Source frame -> the FIRST output frame that shows it, None if that frame was cut.
    A reel with a teaser shows some source frames twice: use src_to_outs for all of them."""
    found = src_to_outs(clips, src_frame)
    return found[0] if found else None


# --------------------------------------------------------------------------- captions

def caption_pages(words: Sequence[dict], clean: Callable[[str], str], max_words: int,
                  max_chars: int, break_gap: float) -> list[list[dict]]:
    """Group words into single-line caption pages.
    Invariants:
      P1  partition: concatenating the pages gives back `words` in order (no word lost/duplicated)
      P2  len(page) <= max_words
      P3  len(page text) <= max_chars, unless the page is a single (long) word
      P4  no page spans a pause > break_gap or continues past sentence punctuation
    """
    pages: list[list[dict]] = []
    for w in words:
        cur = pages[-1] if pages else None
        text = (" ".join(clean(x["w"]) for x in (cur or [])) + " " + clean(w["w"])).strip()
        if (cur is None or len(cur) >= max_words or len(text) > max_chars
                or w["s"] - cur[-1]["e"] > break_gap or cur[-1]["w"][-1:] in ".?!,:;"):
            pages.append([])
        pages[-1].append(w)
    return pages


def caption_events(pages: Sequence[Sequence[dict]], tail: float = 0.12,
                   min_dur: float = 0.04) -> list[tuple[float, float, int, int]]:
    """One event per spoken word: (start, end, page index, word index in page).
    Invariants:
      E1  sorted by start, and end_i <= start_{i+1}: at most ONE caption on screen at any time
      E2  end - start >= min_dur for every event (nothing flickers)
      E3  every event starts at its word's start time
    """
    ev: list[list] = []
    for pi, p in enumerate(pages):
        for wi, w in enumerate(p):
            end = p[wi + 1]["s"] if wi + 1 < len(p) else w["e"] + tail
            ev.append([float(w["s"]), float(end), pi, wi])
    ev.sort(key=lambda e: (e[0], e[2], e[3]))
    for k in range(len(ev) - 1):
        ev[k][1] = min(ev[k][1], ev[k + 1][0])
    return [(s, e, pi, wi) for s, e, pi, wi in ev if e - s >= min_dur]
