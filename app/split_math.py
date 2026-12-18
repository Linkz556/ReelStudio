"""Pure math for splitting a long video into topic clips (the Find Clips step).

No I/O: every invariant here is property-tested in tests/test_split.py (Hypothesis).

A *clip* is a set of transcript segments (WhisperX sentences), so every cut lands on a
sentence boundary by construction. Its segments need not be next to each other: a topic
touched at 3:10 and again at 22:40 becomes one clip of two *pieces*, played in source order.

segments: [{"id", "start", "end", "text", "words": [{"w", "s", "e"}]}], sorted by start.
Positions (index into `segments`) are used internally; ids are what the LLM sees.
"""
from __future__ import annotations

from typing import Sequence

from .timing import merge


# --------------------------------------------------------------------------- pieces

def runs(positions: Sequence[int]) -> list[tuple[int, int]]:
    """Maximal runs of consecutive positions: [1,2,3,7,8] -> [(1,3), (7,8)].
    Invariants: RU1 runs are sorted and separated by >= 1 missing position,
                RU2 their union is exactly set(positions)."""
    out: list[list[int]] = []
    for p in sorted(set(positions)):
        if out and p == out[-1][1] + 1:
            out[-1][1] = p
        else:
            out.append([p, p])
    return [(a, b) for a, b in out]


def pieces(segs: Sequence[dict], positions: Sequence[int]) -> list[list[float]]:
    """Source-time pieces of a clip: one [start of first, end of last] per run.
    Invariants:
      PC1  normal: sorted and disjoint (overlapping WhisperX segments are merged)
      PC2  every selected segment lies inside a piece
      PC3  every piece starts at a selected segment's start and ends at a selected segment's end
    """
    return merge([[segs[a]["start"], segs[b]["end"]] for a, b in runs(positions)
                  if segs[b]["end"] > segs[a]["start"]])


def raw_length(ps: Sequence[Sequence[float]]) -> float:
    return sum(e - s for s, e in ps)


def trim_to(segs: Sequence[dict], positions: Sequence[int], max_raw: float) -> list[int]:
    """Drop segments from the END of the clip until it is at most max_raw seconds long.
    Invariants: TR1 result is a prefix of sorted(positions), TR2 raw length <= max_raw
    (or empty), TR3 nothing is dropped if it already fits."""
    pos = sorted(set(positions))
    while pos and raw_length(pieces(segs, pos)) > max_raw:
        pos.pop()
    return pos


# --------------------------------------------------------------------------- sweeps

def normalize_ideas(raw, n: int) -> list[dict]:
    """The model's topic-idea list -> [{"title", "topic"}] to sweep, one sweep per idea.
    Accepts {"title", "topic"} objects or bare strings.
    Invariants:
      ID1  len <= n
      ID2  every title is a non-empty string (<= 80 chars); topic is a string
      ID3  titles are unique ignoring case and surrounding space (first one wins, order kept)
    """
    out: list[dict] = []
    seen: set[str] = set()
    for r in raw if isinstance(raw, list) else []:
        if len(out) >= n:
            break
        if isinstance(r, str):
            r = {"title": r}
        if not isinstance(r, dict):
            continue
        title = str(r.get("title") or r.get("topic") or "").strip()[:80].strip()
        key = title.casefold()
        if not title or key in seen:
            continue
        seen.add(key)
        out.append({"title": title, "topic": str(r.get("topic") or title).strip()})
    return out


# --------------------------------------------------------------------------- clips

def enforce_clips(cands: Sequence[dict], segs: Sequence[dict], min_raw: float, max_raw: float,
                  max_listed: int) -> list[dict]:
    """LLM proposals -> valid, non-overlapping clips, best first.

    cands: [{"ids": [segment ids], "score": num, ...anything else is kept}].
    Greedy by score (highest first): each clip loses segments a better clip already took,
    is trimmed to max_raw, and is dropped if under min_raw.
    Returns [{...cand, "ids", "positions", "pieces", "raw"}].
    Invariants:
      S1  pieces of every clip are normal, inside [first start, last end], on segment boundaries
      S2  min_raw <= raw <= max_raw for every clip
      S3  clips are pairwise disjoint: no segment is in two clips
      S4  sorted by score, descending; len <= max_listed
      S5  only ids that exist in `segs`
    """
    pos_of = {s["id"]: i for i, s in enumerate(segs)}

    def score(c: dict) -> float:
        try:
            return float(c.get("score", 0) or 0)
        except (TypeError, ValueError):
            return 0.0

    taken: set[int] = set()
    out: list[dict] = []
    for c in sorted((c for c in cands if isinstance(c, dict)), key=score, reverse=True):
        ids = c.get("ids") if isinstance(c.get("ids"), list) else []
        pos = {pos_of[i] for i in ids if isinstance(i, int) and i in pos_of} - taken
        pos = trim_to(segs, pos, max_raw)
        ps = pieces(segs, pos)
        raw = raw_length(ps)
        if not pos or raw < min_raw:
            continue
        taken |= set(pos)
        out.append({**c, "score": score(c), "ids": [segs[p]["id"] for p in pos], "positions": pos,
                    "pieces": ps, "raw": round(raw, 3)})
        if len(out) >= max_listed:
            break
    return out


def select_auto(clips: Sequence[dict], max_clips: int, min_score: float) -> list[int]:
    """Indices of the clips made automatically: the best `max_clips` that score >= min_score.
    Invariants: AU1 len <= max_clips, AU2 all scores >= min_score, AU3 no better-scoring
    eligible clip is left out while a worse one is in."""
    return [i for i, c in enumerate(clips) if c["score"] >= min_score][:max_clips]


# --------------------------------------------------------------------------- stitching

def pad_pieces(ps: Sequence[Sequence[float]], pad: float, duration: float) -> list[list[float]]:
    """Grow each piece by `pad` seconds per side (WhisperX clips word onsets), inside [0, duration].
    Invariants: PD1 normal, PD2 contains every input piece (clipped to [0, duration]),
    PD3 inside [0, duration]."""
    return merge([[max(0.0, s - pad), min(duration, e + pad)] for s, e in ps if min(duration, e + pad) > max(0.0, s - pad)])


def to_frames(ps: Sequence[Sequence[float]], fps: int) -> list[list[int]]:
    """Seconds -> frame ranges [fs, fe) (what ffmpeg cuts).
    Invariants: FR1 sorted and disjoint (fe_i <= fs_{i+1}), FR2 fe > fs for every range."""
    out = []
    for s, e in ps:
        fs, fe = round(s * fps), round(e * fps)
        if out and fs < out[-1][1]:
            fs = out[-1][1]
        if fe > fs:
            out.append([fs, fe])
    return out


def remap_segments(segs: Sequence[dict], positions: Sequence[int], frames: Sequence[Sequence[int]],
                   fps: int) -> tuple[list[dict], float]:
    """Transcript of the stitched clip: selected segments, times moved onto the clip timeline
    (piece k starts at the sum of the earlier pieces' lengths), ids renumbered 0..n-1.
    Returns (segments, duration).
    Invariants:
      RM1  every time is inside [0, duration]; duration = total frames / fps
      RM2  monotone: source order of words is kept (t1 <= t2  =>  f(t1) <= f(t2))
      RM3  inside one piece, gaps between times are unchanged (a pure shift)
      RM4  every word of every selected segment is kept; ids are 0..n-1 in order; src_id kept
    """
    offs, acc = [], 0
    for fs, fe in frames:
        offs.append(acc)
        acc += fe - fs
    duration = acc / fps
    out = []
    for n, p in enumerate(sorted(set(positions))):
        seg = segs[p]
        mid = (seg["start"] + seg["end"]) / 2 * fps
        k = min(range(len(frames)), key=lambda j: 0 if frames[j][0] <= mid <= frames[j][1]
                else min(abs(mid - frames[j][0]), abs(mid - frames[j][1]))) if frames else 0
        fs, fe = frames[k] if frames else (0, 0)
        lo, hi = offs[k] / fps if frames else 0.0, (offs[k] + fe - fs) / fps if frames else 0.0

        def f(t: float) -> float:          # round first, then clamp: RM1 holds exactly
            return min(hi, max(lo, round(t - fs / fps + lo, 3)))

        out.append({"id": n, "src_id": seg["id"], "start": f(seg["start"]), "end": f(seg["end"]),
                    "text": seg.get("text", ""),
                    "words": [{**w, "s": f(w["s"]), "e": f(w["e"])} for w in seg.get("words", [])]})
    return out, duration


def match_existing(clips: Sequence[dict], existing: dict[str, Sequence[int]],
                   min_overlap: float = 0.5) -> list[str | None]:
    """After re-running Find Clips: which already-made child project (slug -> its segment ids)
    each new clip corresponds to, so the same reel is never made twice.
    A clip matches a child when >= min_overlap of the clip's ids are in that child.
    Invariants: ME1 len(out) == len(clips), ME2 each slug is used at most once (best clip first,
    clips are already sorted best-first), ME3 a match really overlaps >= min_overlap."""
    used: set[str] = set()
    out: list[str | None] = []
    for c in clips:
        ids = set(c["ids"])
        best, frac = None, 0.0
        for slug, child in existing.items():
            if slug in used or not ids:
                continue
            f = len(ids & set(child)) / len(ids)
            if f >= min_overlap and f > frac:
                best, frac = slug, f
        if best:
            used.add(best)
        out.append(best)
    return out
