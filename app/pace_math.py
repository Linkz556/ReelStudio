"""Pure pace math: which stretches of the recording a reel plays, in which order, and how fast
that feels (docs/plots-and-pacing-plan.md: PC-A, PC-B, PC-C, "Time mapping").

No I/O: every invariant here is property-tested in tests/test_pace.py (Hypothesis).

A reel is a PLAY ORDER of word ranges of the transcript (the hook, the body's sentences, the
call to action). A cut is made only for a reason:
  - a word was removed (a filler, or speech the plot left out),
  - the play order jumps (the hook is played first, sentences were left out),
  - a silence is longer than `keep_pause`: it is shortened to `long_pause`, cut inside the silence.
Everything else plays exactly as recorded, pauses included.

words:  every word of the transcript in order, [{"w", "s", "e", "seg"}] (flat_words); a word is
        named by its index in that list.
order:  [{"role", "i0", "i1"}] - the words i0 <= i < i1 play, block after block. One source
        moment may be in two blocks (a teaser and, later, the sentence it was taken from).
piece:  {"s", "e", "runs": [[role, i0, i1]]} - one uninterrupted stretch of source time.
"""
from __future__ import annotations

import math
import re
import statistics
from typing import Sequence

WORD_RE = re.compile(r"[^a-z']")

ROLES = ("hook", "middle", "ending", "cta")


def norm_word(w: str) -> str:
    return WORD_RE.sub("", str(w).lower())


def flat_words(segments: Sequence[dict]) -> list[dict]:
    """Every word of the transcript in order, each with its segment id.
    Invariants: FW1 order of segments and of words inside a segment is kept; FW2 no word is lost."""
    return [{"w": w["w"], "s": float(w["s"]), "e": float(w["e"]), "seg": g["id"]}
            for g in segments for w in g.get("words", [])]


def filler_indexes(words: Sequence[dict], fillers) -> set[int]:
    """Indexes of the filler words ("um", "uh" - settings cutting.fillers), punctuation ignored."""
    fill = {norm_word(f) for f in fillers}
    return {i for i, w in enumerate(words) if norm_word(w["w"]) in fill}


def hand_cuts(raw, words: Sequence[dict]) -> list[dict]:
    """cuts.json cut_words - single words the user wants out of this reel - brought into shape:
    [{"i": index in the recording's words, "w": the word}].
    Invariants: HC1 every entry names an existing word whose text is still `w` (after a new
    transcript an old index is another word: it is ignored); HC2 sorted, no index twice."""
    out = {}
    for r in raw if isinstance(raw, list) else []:
        i = r.get("i") if isinstance(r, dict) else None
        if isinstance(i, int) and not isinstance(i, bool) and 0 <= i < len(words) \
                and norm_word(str(r.get("w") or "")) == norm_word(words[i]["w"]):
            out[i] = {"i": i, "w": words[i]["w"]}
    return [out[i] for i in sorted(out)]


def _kept(order: Sequence[dict], removed: set[int], n: int) -> list[tuple[int, str]]:
    return [(i, str(b.get("role") or "middle")) for b in order
            for i in range(max(0, int(b["i0"])), min(n, int(b["i1"]))) if i not in removed]


def play_pieces(words: Sequence[dict], order: Sequence[dict], removed: set[int], duration: float,
                keep_pause: float = 0.8, long_pause: float = 0.6, beat: float = 0.8,
                guard: float = 0.04) -> list[dict]:
    """The stretches of source time a reel plays, in play order.

    removed: indexes of words that never play (fillers). keep_pause: a silence up to this long
    between two words that follow each other in the recording is left alone. long_pause: what a
    longer silence is shortened to. beat: the same, where the reel goes from one part to the
    next (hook -> middle -> ending -> call to action): "a little longer".
    At a cut the piece is padded into the silence around its words, never into another word.
    Invariants (K = the kept words in play order, each an occurrence):
      PA1  every occurrence of K lies fully inside exactly one piece, and the pieces list the
           occurrences in play order, none lost, none added
      PA2  no cut for no reason: two occurrences that are neighbours in the recording (index
           i, i+1), play in that order and are at most keep_pause apart are in the same piece
      PA3  a silence longer than keep_pause between such neighbours is shortened: the two pieces
           leave long_pause of it (beat when the role changes), half on each side
      PA4  a piece never reaches into a word it does not play: its padding ends `guard` before
           the neighbouring word of the recording (a filler, or speech that was left out), so
           that rounding to whole frames does not let that word's first sound in - unless that
           word overlaps a played word in the transcript itself
      PA5  every piece is inside [0, duration] and s < e
      PA6  what is added around a cut is at most beat / 2 per side
    """
    n = len(words)
    seq = _kept(order, removed, n)
    if not seq:
        return []

    def free_after(i: int, want: float) -> float:
        nxt = words[i + 1]["s"] if i + 1 < n else duration
        room = nxt - words[i]["e"] - (guard if i + 1 < n else 0.0)
        return max(0.0, min(want, room, duration - words[i]["e"]))

    def free_before(i: int, want: float) -> float:
        prv = words[i - 1]["e"] if i > 0 else 0.0
        return max(0.0, min(want, words[i]["s"] - prv - (guard if i > 0 else 0.0), words[i]["s"]))

    islands: list[dict] = []                       # {"words": [(i, role)], "lead", "tail"}
    for k, (i, role) in enumerate(seq):
        if k == 0:
            islands.append({"words": [(i, role)], "lead": free_before(i, beat / 2), "tail": 0.0})
            continue
        pi, prole = seq[k - 1]
        a, b = words[pi], words[i]
        gap = b["s"] - a["e"]
        target = beat if role != prole else long_pause
        between = range(pi + 1, i)
        follows = i > pi and all(j in removed for j in between)
        if follows and not between and gap <= keep_pause:                        # PA2
            islands[-1]["words"].append((i, role))
            continue
        if follows and not between:                                              # PA3: inside the silence
            tail = lead = min(target, gap) / 2
        elif follows:                                                            # fillers in between
            tail = max(0.0, min(target / 2, words[pi + 1]["s"] - a["e"] - guard))
            lead = max(0.0, min(target / 2, b["s"] - words[i - 1]["e"] - guard))
        else:                                                                    # the play order jumps
            tail, lead = free_after(pi, target / 2), free_before(i, target / 2)
        islands[-1]["tail"] = tail
        islands.append({"words": [(i, role)], "lead": lead, "tail": 0.0})
    islands[-1]["tail"] = free_after(seq[-1][0], beat / 2)

    out = []
    for isl in islands:
        ws = [words[i] for i, _ in isl["words"]]
        s = max(0.0, min(w["s"] for w in ws) - isl["lead"])
        e = min(duration, max(w["e"] for w in ws) + isl["tail"])
        s, e = min(s, min(w["s"] for w in ws)), max(e, max(w["e"] for w in ws))   # PA1 even past `duration`
        runs: list[list] = []
        for i, role in isl["words"]:
            if runs and runs[-1][0] == role and runs[-1][2] <= i and all(j in removed for j in range(runs[-1][2], i)):
                runs[-1][2] = i + 1
            else:
                runs.append([role, i, i + 1])
        if e > s:
            out.append({"s": round(s, 4), "e": round(e, 4), "runs": runs})
    return out


def pieces_seconds(pieces: Sequence[dict]) -> float:
    return sum(p["e"] - p["s"] for p in pieces)


# --------------------------------------------------------------------------- frames, clips, words

def piece_frames(pieces: Sequence[dict], fps: int) -> list[list[int]]:
    """Seconds -> source frame ranges [fs, fe), one per piece, in play order. A piece is rounded
    OUTWARD (its words are never clipped by rounding); when that makes it meet the piece that
    follows it in the recording, the later one starts where the earlier one ends - no frame is
    shown twice at a cut.
    Invariants: PF1 one range per piece, fe - fs >= 1; PF2 [fs / fps, fe / fps] contains the
    piece, except where PF3 moved a start; PF3 when piece k+1 lies after piece k in the
    recording (s_{k+1} >= e_k) then fs_{k+1} >= fe_k."""
    out: list[list[int]] = []
    for k, p in enumerate(pieces):
        fs, fe = int(math.floor(p["s"] * fps + 1e-6)), int(math.ceil(p["e"] * fps - 1e-6))
        if out and p["s"] >= pieces[k - 1]["e"] - 1e-9 and fs < out[-1][1]:
            fs = out[-1][1]
        out.append([fs, max(fe, fs + 1)])
    return out


def join_frames(frames: Sequence[Sequence[int]]) -> tuple[list[list[int]], list[int]]:
    """Frame ranges that touch (fe_k == fs_{k+1}) are one shot: nothing is cut there.
    Returns (shots, shot_of) with shot_of[k] = the shot piece k is in.
    Invariants: JF1 the shots played end to end show the same frames in the same order as the
    pieces; JF2 two neighbouring shots never touch."""
    shots: list[list[int]] = []
    shot_of: list[int] = []
    for fs, fe in frames:
        if shots and shots[-1][1] == fs:
            shots[-1][1] = fe
        else:
            shots.append([int(fs), int(fe)])
        shot_of.append(len(shots) - 1)
    return shots, shot_of


def out_words(pieces: Sequence[dict], frames: Sequence[Sequence[int]], clips: Sequence[dict],
              shot_of: Sequence[int], words: Sequence[dict], removed: set[int], fps: int) -> list[dict]:
    """The reel's words on the OUTPUT timeline, in play order: [{"w", "s", "e", "seg", "part", "i"}].
    A word that plays twice (teaser + its sentence) is two entries with the same "i".
    clips: timing.build_clips of the shots (frames). part = the role of the block it plays in.
    Invariants:
      OW1  one entry per occurrence of a kept word, in play order (PA1)
      OW2  starts never go back: s_k <= s_{k+1}
      OW3  every entry lies inside its clip's output range, and
           timing.out_to_src(clips, frame of the word) is a frame of the word's own piece - the
           word's own source frame, unless PF3 moved that piece's start: what is heard at an
           output time is that word, for the teaser as for its repeat
      OW4  inside one piece the gaps between words are the recording's (a pure shift)
    """
    out: list[dict] = []
    for k, p in enumerate(pieces):
        c = clips[shot_of[k]]
        lo, hi = c["out_in"] / fps, c["out_out"] / fps
        shift = (c["out_in"] - c["src_in"]) / fps
        for role, i0, i1 in p["runs"]:
            for i in range(i0, i1):
                if i in removed:
                    continue
                w = words[i]
                s = min(max(w["s"] + shift, lo), hi)
                e = min(max(w["e"] + shift, s), hi)
                if out and s < out[-1]["s"]:
                    s = out[-1]["s"]
                # up to the next ms, never down: a start on a cut would fall in the frame before it (OW3)
                s = math.ceil(s * 1000 - 1e-6) / 1000
                out.append({"w": w["w"], "s": s, "e": max(s, round(max(e, min(s + 0.05, hi)), 3)),
                            "seg": w["seg"], "part": role, "i": i})
    return out


def sentences(ow: Sequence[dict]) -> list[dict]:
    """The reel's sentences on the output timeline: a new one starts when the segment changes or
    the recording jumps back (the sentence a teaser came from is a second entry with the same id).
    Invariants: SN1 concatenating their words gives `ow` back; SN2 sorted by start;
    SN3 an entry never mixes two segments or two parts."""
    out: list[dict] = []
    last = None
    for w in ow:
        if out and last is not None and w["seg"] == last["seg"] and w["part"] == last["part"] and w["i"] > last["i"]:
            out[-1]["e"] = max(out[-1]["e"], w["e"])
            out[-1]["text"].append(w["w"])
        else:
            out.append({"id": w["seg"], "s": w["s"], "e": w["e"], "part": w["part"], "text": [w["w"]]})
        last = w
    return [{**s, "text": " ".join(s["text"])} for s in out]


# --------------------------------------------------------------------------- how fast it feels

def pace_stats(clips: Sequence[dict], ow: Sequence[dict], fps: int, keep_pause: float = 0.8) -> dict:
    """PC-C: the numbers a viewer feels. cuts = places where the picture jumps (shots - 1);
    cuts_per_10s; median_shot (s); longest_pause (s between two words of the reel);
    pauses = how many silences of 0.3 s or more are left in.
    Invariants: PS1 cuts == len(clips) - 1 (0 for an empty reel); PS2 all numbers >= 0;
    PS3 median_shot <= seconds."""
    seconds = (clips[-1]["out_out"] / fps) if clips else 0.0
    shots = [(c["out_out"] - c["out_in"]) / fps for c in clips]
    gaps = [b["s"] - a["e"] for a, b in zip(ow, ow[1:])]
    cuts = max(len(clips) - 1, 0)
    return {"seconds": round(seconds, 2), "cuts": cuts,
            "cuts_per_10s": round(cuts / seconds * 10, 2) if seconds > 0 else 0.0,
            "median_shot": round(statistics.median(shots), 2) if shots else 0.0,
            "longest_pause": round(max([0.0] + gaps), 2),
            "pauses": sum(1 for g in gaps if g >= 0.3)}


def old_pace(timeline: dict) -> dict | None:
    """pace_stats of a timeline.json written before plots existed (it has clips and words)."""
    try:
        fps = int(timeline.get("fps") or 30)
        return pace_stats(timeline["clips"], sorted(timeline["words"], key=lambda w: w["s"]), fps)
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return None


def stretched(words: Sequence[dict], played: Sequence[int], longest: float = 0.9, per_letter: float = 0.22) -> list[int]:
    """Played words the transcript gives an impossible length: longer than `longest` seconds AND
    than `per_letter` per letter ("not" over 1.1 s). The aligner does that when it lost speech
    there: the reel then says something its captions and its plan do not know about.
    Invariant SW1: a subsequence of `played`; every word in it is longer than `longest`."""
    out = []
    for i in played:
        w = words[i]
        d = float(w["e"]) - float(w["s"])
        if d > longest and d > per_letter * max(len(norm_word(w["w"])), 1):
            out.append(i)
    return out


def pace_settings(cutting: dict | None) -> dict:
    """settings.cutting -> the keyword arguments of play_pieces: max_pause (a silence up to this
    is left alone), pause_target (what a longer one is shortened to), beat (the same between the
    parts of the reel). Missing or unusable numbers fall back to 0.8 / 0.6 / 0.8.
    Invariant PT1: 0 < long_pause <= keep_pause and long_pause <= beat - a silence is never
    made longer than it was (play_pieces takes min(target, the silence))."""
    c = cutting if isinstance(cutting, dict) else {}

    def num(key: str, default: float) -> float:
        v = c.get(key)
        return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0 else default

    keep = num("max_pause", 0.8)
    long_pause = min(num("pause_target", 0.6), keep)
    return {"keep_pause": keep, "long_pause": long_pause, "beat": max(num("beat", 0.8), long_pause)}
