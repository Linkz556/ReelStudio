"""Pure math for following the person who is TALKING (the Reframe step) - no I/O, no video.

Every invariant here is property-tested in tests/test_speaker.py (Hypothesis).

Pipeline (reframe.py does the video reading and feeds these):
  1. link_tracks     faces per sample -> a stable person id per face (who is who over time)
  2. (reframe.py)    per person, mouth motion between samples, minus eye-region motion
                     (cancels head movement) = "activity"
  3. choose_speaker  activity during speech -> one person per sample, with hysteresis so the
                     camera only changes person after the other one clearly took over
  4. camera_path     follow the chosen person's face (dead-zone + smoothing); a change of
                     speaker is a hard cut, never a pan across the room

samples: [{"t": seconds, "faces": [{"x", "y", "w"}]}], x/y = face centre, w = face width,
all as fractions of the frame (0-1), sorted by t.

360 footage (app/sphere.py): x is the yaw as a fraction of the full turn, so it WRAPS - 0.99 and
0.01 are neighbours. link_tracks, camera_path and crop_at take wrap=True for that; with the
default wrap=False they do exactly what they did for flat footage.
"""
from __future__ import annotations

from typing import Sequence


# --------------------------------------------------------------------------- 1. who is who

def link_tracks(frames: Sequence[Sequence[dict]], max_jump: float = 0.08, wrap: bool = False,
                also: Sequence[Sequence[dict]] | None = None, expire: int | None = None,
                fresh: Sequence[int] = ()) -> list[list[int]]:
    """Give every face a person id, stable over time.
    A face continues the track whose last known centre is nearest (within max_jump of the
    frame width); otherwise it starts a new track. Greedy, closest pairs first.
    Invariants:
      LT1  shape: one id per face, len(out[k]) == len(frames[k])
      LT2  within one sample, no two faces share an id
      LT3  ids are 0..n-1, numbered in order of first appearance
      LT4  a face that stays put (moves <= max_jump between samples) keeps its id
      LT5  wrap=True: x is a circle (360 footage) - a face that crosses the seam between
           x = 1 and x = 0 keeps its id, and LT1-LT4 hold with distances taken the short way round
      LT6  also=frames2 (the same faces, placed a second way - 360 footage from a hand: in the
           picture AND in the room): a face that stays put in EITHER placing keeps its id; the
           distance between a face and a track is the smaller of the two. Tracks seen within
           the last `FRESH` samples are served first: a face found once, long ago, cannot take
           over the person who now stands where it was. LT1-LT3 hold.
           Without `also` nothing changes.
      LT7  (with also) expire=E: a face never continues a track that was last seen more than E
           samples ago - over a long recording people change places, and whoever stands where
           somebody stood a minute ago is not that somebody. expire=None: tracks never end.
      LT8  (with also) fresh=[k, ...]: sample k starts a new piece of footage (a clip cut out of a
           recording jumps in time there): no id is on both sides of it.
    """
    if also is not None:
        linker = Linker(max_jump, wrap, expire)
        starts = set(fresh)
        out: list[list[int]] = []
        for k, (faces, faces2) in enumerate(zip(frames, also)):
            if k in starts:
                linker.fresh()
            out.append(linker.step(faces, faces2))
        return out
    last: list[tuple[float, float]] = []          # track id -> last centre
    out = []

    def dx(a: float, b: float) -> float:
        d = a - b
        return min(abs(d) % 1.0, 1.0 - abs(d) % 1.0) if wrap else d

    for faces in frames:
        pairs = sorted(
            ((dx(f["x"], lx) ** 2 + (f["y"] - ly) ** 2) ** 0.5, fi, ti)
            for fi, f in enumerate(faces) for ti, (lx, ly) in enumerate(last))
        ids: list[int | None] = [None] * len(faces)
        used: set[int] = set()
        for d, fi, ti in pairs:
            if d <= max_jump and ids[fi] is None and ti not in used:
                ids[fi] = ti
                used.add(ti)
        for fi, f in enumerate(faces):
            if ids[fi] is None:
                ids[fi] = len(last)
                last.append((f["x"], f["y"]))
            else:
                last[ids[fi]] = (f["x"], f["y"])
        out.append([int(i) for i in ids])
    return out


FRESH = 6        # samples (~1 s): a track seen this recently is "fresh" (LT6)


class Linker:
    """link_tracks with two placings per face (LT6-LT8), one sample at a time: a whole recording
    is read as a stream, and what is measured on a face (how much it changed since the sample
    before) needs to know who it is while the pictures are still at hand.
    The same greedy closest-pairs-first rule, the distance being the smaller of the two placings'
    distances; fresh tracks first. step() after step() gives exactly link_tracks(also=...)."""

    def __init__(self, max_jump: float, wrap: bool = True, expire: int | None = None) -> None:
        self.max_jump, self.wrap, self.expire = max_jump, wrap, expire
        self.last: list[tuple[tuple[float, float], tuple[float, float]]] = []
        self.seen_at: list[int] = []              # track id -> the sample it was last seen in
        self.k = 0                                # samples seen so far
        self.closed = 0                           # tracks below this id are over (LT8)

    def fresh(self) -> None:
        """A new piece of footage starts with the next sample: every track so far is over."""
        self.closed = len(self.last)

    def _dist(self, f: dict, at: tuple[float, float]) -> float:
        d = f["x"] - at[0]
        if self.wrap:
            d = min(abs(d) % 1.0, 1.0 - abs(d) % 1.0)
        return (d ** 2 + (f["y"] - at[1]) ** 2) ** 0.5

    def step(self, faces: Sequence[dict], faces2: Sequence[dict]) -> list[int]:
        """The person id of every face of the next sample (faces / faces2: its two placings)."""
        k = self.k
        open_ = [ti for ti in range(self.closed, len(self.last))
                 if self.expire is None or k - self.seen_at[ti] <= self.expire]          # LT7, LT8
        pairs = sorted((k - self.seen_at[ti] > FRESH, min(self._dist(f, self.last[ti][0]), self._dist(g, self.last[ti][1])), fi, ti)
                       for fi, (f, g) in enumerate(zip(faces, faces2)) for ti in open_)
        ids: list[int | None] = [None] * len(faces)
        used: set[int] = set()
        for _, d, fi, ti in pairs:
            if d <= self.max_jump and ids[fi] is None and ti not in used:
                ids[fi] = ti
                used.add(ti)
        for fi, (f, g) in enumerate(zip(faces, faces2)):
            if ids[fi] is None:
                ids[fi] = len(self.last)
                self.last.append(((f["x"], f["y"]), (g["x"], g["y"])))
                self.seen_at.append(k)
            else:
                self.last[ids[fi]] = ((f["x"], f["y"]), (g["x"], g["y"]))
                self.seen_at[ids[fi]] = k
        self.k += 1
        return ids               # type: ignore[return-value]


# --------------------------------------------------------------------------- 2. who is talking

def choose_speaker(times: Sequence[float], activity: Sequence[dict[int, float]],
                   speech: Sequence[bool], fallback: Sequence[int | None],
                   window: float = 3.0, ratio: float = 1.3, min_hold: float = 2.0,
                   eps: float = 0.05, pauses: Sequence[Sequence[float]] = (),
                   lead: float = 0.1) -> list[int | None]:
    """One person per sample: the one whose mouth moves most while someone is speaking.

    activity[k]: person id -> mouth activity at sample k (only people seen at k).
    speech[k]:   is there speech at sample k (from the transcript's word times)?
    fallback[k]: who to start on if nobody has talked yet (e.g. the largest face).
    Score of a person at k = mean activity over the speech samples within +-window/2.
    Defaults tuned on a two-person couch recording (checked against the video frames):
    3 s window + 2 s hold follows real handovers and ignores "mm-hmm"s and shared lines.
    The camera switches from A to B only after B has out-scored A by `ratio` (and by more
    than eps) - or A has been out of frame while B is in it - for min_hold seconds straight.
    That evidence arrives late, so the cut is then moved BACK to where the turn really began:
    the longest pause (silence between words, from `pauses`) in the stretch where B took over,
    `lead` seconds before B's first word - never closer than min_hold to the previous cut.
    Invariants:
      SP1  len(out) == len(times)
      SP2  every chosen id was seen somewhere in the clip (or comes from fallback); the camera
           only ever starts on, or switches to, a person visible in that sample
      SP3  switches are at least min_hold apart: no flicker between people
      SP4  only one person ever seen -> that person, from their first appearance on
      SP5  a person who out-talks everyone by `ratio` at every sample is chosen throughout
           (after the start)
      SP6  a handover that happens at a pause is cut at that pause (within one sample), not
           min_hold seconds later
    """
    n = len(times)
    # window sums by two pointers: score[k][p] = mean activity of p over speech samples in window
    scores: list[dict[int, float]] = []
    lo = hi = 0
    acc: dict[int, list[float]] = {}
    for k in range(n):
        t = times[k]
        while hi < n and times[hi] <= t + window / 2:
            if speech[hi]:
                for p, a in activity[hi].items():
                    s = acc.setdefault(p, [0.0, 0])
                    s[0] += a
                    s[1] += 1
            hi += 1
        while lo < hi and times[lo] < t - window / 2:
            if speech[lo]:
                for p, a in activity[lo].items():
                    s = acc[p]
                    s[0] -= a
                    s[1] -= 1
            lo += 1
        scores.append({p: s[0] / s[1] for p, s in acc.items() if s[1] > 0})

    out: list[int | None] = []
    current: int | None = None
    pending: int | None = None
    since = 0.0
    last_cut = float("-inf")
    for k in range(n):
        t, seen = times[k], activity[k]
        sc = {p: v for p, v in scores[k].items() if p in seen}     # only people in this frame
        if current is None:
            if sc:
                current = max(sc, key=lambda p: (sc[p], -p))
            elif seen:
                fb = fallback[k]
                current = fb if fb in seen else min(seen)
            out.append(current)
            continue
        best = max(sc, key=lambda p: (sc[p], -p)) if sc else None
        challenger = None
        if best is not None and best != current:
            cur = sc.get(current, 0.0)
            if sc[best] > cur * ratio and sc[best] - cur > eps:
                challenger = best
        if challenger is None and current not in seen and seen:
            challenger = best if best is not None else min(seen)   # current person left the frame
        if challenger is None:
            pending = None
        elif challenger != pending:
            pending, since = challenger, t
        elif t - since >= min_hold:
            # cut where the turn began: the longest pause in [since - window/2, t]
            lo = since - window / 2
            best_gap, cut_t = 0.0, since
            for a, b in pauses:
                ov = min(b, t) - max(a, lo)
                if ov > best_gap:
                    best_gap, cut_t = ov, min(max(b - lead, lo), t)
            cut_t = max(cut_t, last_cut + min_hold)
            j = k
            for i in range(k - 1, -1, -1):           # earliest sample >= cut_t where B is in frame
                if times[i] < cut_t or out[i] != current:
                    break
                if challenger in activity[i]:
                    j = i
            for i in range(j, k):
                out[i] = challenger
            current, pending, last_cut = challenger, None, times[j]
        out.append(current)
    return out


def pauses_from_words(words: Sequence[dict], min_gap: float = 0.15) -> list[tuple[float, float]]:
    """Silences between words (where a speaker turn can start), from transcript word times.
    Invariants: PA1 sorted and disjoint; PA2 each pause >= min_gap long; PA3 no word overlaps
    the inside of a pause."""
    out: list[tuple[float, float]] = []
    end = None
    for w in sorted(words, key=lambda w: w["s"]):
        if end is not None and w["s"] - end >= min_gap:
            out.append((end, w["s"]))
        end = w["e"] if end is None else max(end, w["e"])
    return out


def normalize_activity(activity: Sequence[dict[int, float]], floor: float = 0.0) -> list[dict[int, float]]:
    """Per-person z-scores: each person's activity relative to their OWN mean and spread, so a
    listener whose face shows more motion (beard, cap, nodding) is not mistaken for the talker.
    Invariants: NA1 same shape as the input; NA2 for every person seen twice or more, their
    scores have mean 0 (within float error); NA3 order-preserving within a person.
    floor > 0: a spread smaller than `floor` counts as `floor` (see normalize_by_silence, NS5)."""
    sums: dict[int, list[float]] = {}
    for a in activity:
        for p, v in a.items():
            sums.setdefault(p, []).append(v)
    stats = {}
    for p, vs in sums.items():
        m = sum(vs) / len(vs)
        sd = (sum((v - m) ** 2 for v in vs) / len(vs)) ** 0.5
        stats[p] = (m, max(sd, floor) if floor > 0 else sd if sd > 1e-9 else 1.0)
    return [{p: (v - stats[p][0]) / stats[p][1] for p, v in a.items()} for a in activity]


def speaker_by_segment(times: Sequence[float], activity: Sequence[dict[int, float]],
                       segments: Sequence[dict], fallback: Sequence[int | None],
                       min_len: float = 1.0, margin: float = 0.3, lead: float = 0.1,
                       join_gap: float = 0.5, explain: list | None = None,
                       assigned: Sequence[int | None] | None = None) -> list[int | None]:
    """Who is talking, decided once per transcript sentence (WhisperX segments follow turns).

    activity: per-sample mouth motion per person (raw; normalised here per person).
    segments: [{"start", "end"}] sentences, sorted. A sentence is "decisive" when it is at least
    min_len long and one person's mean normalised activity over it beats everyone else's by
    `margin`; the camera then cuts to that person `lead` seconds before the sentence starts (or
    at the first sample inside the sentence where they are in frame). Short interjections
    ("mm-hmm", "yeah") and ambiguous sentences never move the camera.
    Invariants:
      SS1  len(out) == len(times)
      SS2  the camera only changes person at the start of a decisive sentence (within the
           sentence's [start - lead, end])
      SS3  a sentence shorter than min_len never causes a change
      SS4  only one person ever seen -> that person, from their first appearance on
      SS5  the person chosen at a change is in frame at that sample
      SS6  the camera starts on whoever says the first decisive sentence (when they are in frame),
           so a reel never opens with a flash cut
      SS7  a turn that opens with a short sentence ("Exactly. So different models...") cuts at
           that short sentence, not at the long one after it: short sentences right before a
           decisive one (gaps <= join_gap) whose most active person is the same join its turn
      SS8  with `assigned` (who says each sentence, from the voices - match_voices): a sentence
           with an assigned person is decided by it alone (mouth motion cannot overrule the
           voice), and a sentence without one never moves the camera
    """
    n = len(times)
    z = normalize_activity(activity)                                                  # NA1-NA3
    out: list[int | None] = [None] * n
    # decisions: (from_time, until_time, person) per decisive sentence
    decisions: list[tuple[float, float, int]] = []

    def ranked(a: float, b: float) -> list[tuple[float, int]]:
        acc: dict[int, list[float]] = {}
        for k in range(n):
            if a <= times[k] <= b:
                for p, v in z[k].items():
                    acc.setdefault(p, []).append(v)
        return sorted(((sum(v) / len(v), p) for p, v in acc.items()), reverse=True)

    segs = [(float(g["start"]), float(g["end"])) for g in segments]
    def note(i, choice, why, means=None, start=None):
        if explain is not None:
            explain.append({"sentence": i, "start": round(segs[i][0], 2), "end": round(segs[i][1], 2),
                            "text": str(segments[i].get("text", ""))[:120], "choice": choice, "why": why,
                            "mouth_scores": {f"person {p}": round(m, 2) for m, p in (means or [])},
                            **({"turn_starts": round(start, 2)} if start is not None else {})})

    if assigned is not None:                                                          # SS8
        for i, (a, b) in enumerate(segs):
            who = assigned[i] if i < len(assigned) else None
            if who is None:
                note(i, "no cut here", "voice not linked to a face (too short, an outlier, or off camera)")
                continue
            start, j = a, i - 1        # SS7 with voices: pull the turn back over same-voice openers
            while j >= 0 and (assigned[j] == who or assigned[j] is None and segs[j][1] - segs[j][0] < min_len) \
                    and start - segs[j][1] <= join_gap and segs[j][1] - segs[j][0] < min_len:
                start = segs[j][0]
                j -= 1
            decisions.append((start - lead, b, who))
            note(i, f"person {who}", "this voice belongs to this face (voice match over the whole clip)",
                 ranked(a, b), start - lead)
        segs_iter: list = []
    else:
        segs_iter = list(enumerate(segs))
    for i, (a, b) in segs_iter:
        if b - a < min_len:
            note(i, "no cut here", f"shorter than {min_len}s - too short to decide (SS3); joins its turn if it opens one (SS7)")
            continue
        means = ranked(a, b)
        if not means:
            note(i, "no cut here", "no face with a visible mouth during this sentence")
            continue
        if not (len(means) == 1 or means[0][0] - means[1][0] >= margin):
            note(i, "no cut here", f"mouth motion too close between people (gap {means[0][0] - means[1][0]:.2f} < "
                                   f"margin {margin}) - camera stays where it is", means)
        if len(means) == 1 or means[0][0] - means[1][0] >= margin:
            who, start = means[0][1], a
            j = i - 1                      # SS7: pull the turn back over its short opener(s)
            while j >= 0 and segs[j][1] - segs[j][0] < min_len and start - segs[j][1] <= join_gap:
                r = ranked(*segs[j])
                if not r or r[0][1] != who:
                    break
                start = segs[j][0]
                j -= 1
            decisions.append((start - lead, b, who))
            note(i, f"person {who}", ("only person visible" if len(means) == 1 else
                                      f"clearly the most mouth motion (lead {means[0][0] - means[1][0]:.2f} >= {margin})")
                 + (f"; turn starts {a - start:.1f}s earlier at its short opener (SS7)" if start < a else ""),
                 means, start - lead)
    current: int | None = None
    d = 0
    for k in range(n):
        t, seen = times[k], activity[k]
        while d < len(decisions) and decisions[d][1] < t:      # sentence already over
            d += 1
        if d < len(decisions) and decisions[d][0] <= t and decisions[d][2] != current \
                and decisions[d][2] in seen:
            current = decisions[d][2]                           # cut: a new sentence, a new speaker
        if current is None and seen:             # start on whoever says the first sentence
            nxt = next((dp for _, end, dp in decisions[d:] if end >= t), None)
            fb = fallback[k]
            current = nxt if nxt in seen else fb if fb in seen else min(seen)
        out[k] = current
    return out


# --------------------------------------------------------------------------- 2b. voices -> faces
# The voice says WHO is talking far more reliably than a face does: a listener who nods, shakes
# their head or turns to look at the talker moves their face as much as a talker moves their
# mouth. app/voices.py clusters the sentences by voice; these functions link each voice to the
# face whose mouth moves most (against its own average) over ALL of that voice's sentences.

def tidy_voices(labels: Sequence[int | None], min_size: int = 2) -> list[int | None]:
    """Voice ids renumbered 0..k-1 by first appearance; voices heard in fewer than min_size
    sentences become None (an outlier sentence never moves the camera on its own).
    Invariants: TV1 same length; TV2 ids are 0..k-1 in order of first appearance; TV3 every
    remaining voice has >= min_size sentences; TV4 two sentences share an id iff they shared one."""
    from collections import Counter
    n = Counter(v for v in labels if v is not None)
    ids: dict[int, int] = {}
    out: list[int | None] = []
    for v in labels:
        if v is None or n[v] < min_size:
            out.append(None)
            continue
        ids.setdefault(v, len(ids))
        out.append(ids[v])
    return out


def voice_face_scores(voice: Sequence[int | None], seg_scores: Sequence[dict[int, float]],
                      min_share: float = 0.5) -> dict[tuple[int, int], float]:
    """How strongly each face (person) looks like the owner of each voice. (voice, person) -> score.
    Comparative on purpose - an absolute "mouth moves more than its own average" fails when one
    voice talks most of the clip (then that IS the average):
      r_i(p) = p's mouth score in sentence i minus the mean of the OTHER faces' scores then
               (0 when p is alone in frame): is p's mouth busier than everyone else's right now?
      score(v, p) = mean of r_i(p) over v's sentences, minus its mean over the other voices'
               sentences (when there are any): busier while v talks than while others talk?
    Invariants:
      VS1  only voices heard in >= 1 sentence and people seen in >= min_share of that voice's
           sentences get a score (a face detected for a moment never owns a voice)
      VS2  two people, one voice: score(v, a) == -score(v, b) when both are always in frame
      VS3  adding the same constant to every face's scores in a sentence changes nothing
           (only who is busier counts, not overall motion such as a camera shake)"""
    rel: list[dict[int, float]] = []
    for sc in seg_scores:
        r = {}
        for p, m in sc.items():
            others = [x for q, x in sc.items() if q != p]
            r[p] = m - sum(others) / len(others) if others else 0.0
        rel.append(r)
    voices = sorted({v for v in voice if v is not None})
    out: dict[tuple[int, int], float] = {}
    for v in voices:
        mine = [i for i, x in enumerate(voice) if x == v]
        rest = [i for i, x in enumerate(voice) if x is not None and x != v]
        people = {p for i in mine for p in rel[i]}
        for p in people:
            a = [rel[i][p] for i in mine if p in rel[i]]
            if len(a) < max(1, min_share * len(mine)):                                    # VS1
                continue
            sc = sum(a) / len(a)
            b = [rel[i][p] for i in rest if p in rel[i]]
            if b:
                sc -= sum(b) / len(b)
            out[(v, p)] = sc
    return out


def match_voices(voice: Sequence[int | None], seg_scores: Sequence[dict[int, float]],
                 min_share: float = 0.5) -> dict[int, int]:
    """voice -> person. voice[i]: voice id of sentence i (None = unknown); seg_scores[i]: person ->
    mean normalised mouth activity during sentence i (people in frame then).
    Picks the one-to-one assignment with the highest total voice_face_scores; a voice is left
    unmatched rather than given a face with score <= 0 (e.g. the talker is off camera).
    Invariants:
      MV1  one-to-one: no two voices get the same person
      MV2  every matched pair has a positive score (voice_face_scores)
      MV3  optimal: no other one-to-one assignment of positive pairs has a higher total
      MV4  a person whose mouth is the busiest in every sentence of voice v, and not in the
           others, is matched to v - however much of the clip v talks
      MV5  only people that voice_face_scores scores (VS1) can be matched
      MV6  deterministic: of several assignments with the same total (within 1e-12) the one
           whose sorted (voice, person) pairs come first is returned
    Solved as an assignment problem (Hungarian method, scipy), so ten people round a table
    cost no more than two; tests/test_speaker.py checks it against trying every assignment (MV-H)."""
    import numpy as np
    from scipy.optimize import linear_sum_assignment
    sc = voice_face_scores(voice, seg_scores, min_share)
    voices = sorted({v for v, _ in sc})
    people = sorted({p for _, p in sc})
    if not voices:
        return {}
    nv, npl = len(voices), len(people)
    # one row per voice; one column per person, then one "no face" column per voice (cost 0).
    # A pair costs minus its score; pairs that are not allowed (score <= 0, or none) cost infinity.
    cost = np.zeros((nv, npl + nv))
    cost[:, :npl] = np.inf
    for (v, p), x in sc.items():
        if x > 0:
            cost[voices.index(v), people.index(p)] = -x

    def best(rows: list[int], free: list[int]) -> float:
        """Highest total the voices `rows` can still reach with the people `free`."""
        if not rows or not free:
            return 0.0
        sub = cost[np.ix_(rows, free + list(range(npl, npl + len(rows))))]
        r, c = linear_sum_assignment(sub)
        return float(-sub[r, c].sum())

    tol = 1e-12
    target = best(list(range(nv)), list(range(npl)))
    out: dict[int, int] = {}
    total, free = 0.0, list(range(npl))
    for vi in range(nv):                                   # MV6: voice by voice, the first choice that
        if total >= target - tol:                          # still reaches the best total
            break                                          # ... nothing more to gain: the shortest list
        rest = list(range(vi + 1, nv))
        for pi in free:
            x = -cost[vi, pi]
            if np.isfinite(x) and total + x + best(rest, [q for q in free if q != pi]) >= target - tol:
                out[voices[vi]] = people[pi]
                total += x
                free = [q for q in free if q != pi]
                break
    return out


# --------------------------------------------------------------------------- 2c. not sure? go wide
# 360 footage (three people standing round a handheld camera) showed what the couch rules cannot
# do. Someone who talks to a whiteboard has no mouth to measure; a listener who laughs moves
# theirs; and a reel cut out of a long recording (a few of one person's sentences, from here and
# there) holds neither silence to measure anybody against nor a second voice to contrast with.
# So there the question "whose voice is this?" is asked ONCE, of the whole RECORDING:
#   - every person is measured against THEMSELVES: how much more does their mouth (or, when it
#     cannot be seen, their body) move while this voice is heard than while it is not?
#     (contrast_scores - no comparing of one person with another: with three people that leaks)
#   - a sentence gets a face only when the answer is clear, and when nobody else in the picture
#     could be the one (sentence_links). Otherwise it is shown WIDE: the people who may be
#     talking in one picture, nobody singled out (wide_people).
# A clip is then handed the answers for its own sentences - a restriction, never a new guess.

SILENT = -1      # the state of a sample in which nobody speaks (contrast_scores)


def contrast_scores(obs: dict[int, Sequence[tuple]], min_n: int = 18,
                    min_sentences: int = 3) -> dict[tuple[int, int], float]:
    """(voice, person) -> how much more that person moves while that voice is heard than while
    it is not, in units of the person's own spread.
    obs: person -> [(state, sentence, value)], one entry per sample in which something of the
    person could be measured. state: a voice id (>= 0) when the sample lies in a sentence of that
    voice, SILENT when nobody speaks, None when someone speaks in a voice that could not be told
    (says nothing either way). sentence: which sentence the sample lies in (anything hashable).
      score(v, p) = (mean of p's values in v's sentences - mean of p's other values) / spread of both
    "Other values" are the silent samples and the other voices' sentences. Each person against
    their own baseline, so a person who fidgets all the time, or a face that is always a bit
    blurred, is not mistaken for the talker.
    A score needs at least min_n values on either side and v's values spread over at least
    min_sentences sentences (3 values or more each): one sentence at which a listener happened to
    laugh never names them the talker.
    min_n = 18 (3 s at 6 samples a second) and min_sentences = 3 were measured on a real 12 minute
    shoot with hand-made truth (docs/insta360-plan.md, "Recording-level links").
    Invariants:
      CS1  only pairs with enough values on both sides and enough sentences get a score
      CS2  a person's scores do not change when all their values are scaled and shifted
           (a * x + b, a > 0), nor when another person's values change in any way
      CS3  values of v's sentences all above the person's other values -> score > 0; all below -> < 0
      CS4  samples in an unknown voice (state None) change nothing"""
    out: dict[tuple[int, int], float] = {}
    for p, rows in obs.items():
        rows = [r for r in rows if r[0] is not None]                                     # CS4
        for v in sorted({r[0] for r in rows if r[0] != SILENT}):
            mine = [r[2] for r in rows if r[0] == v]
            rest = [r[2] for r in rows if r[0] != v]
            if len(mine) < min_n or len(rest) < min_n:                                   # CS1
                continue
            per: dict = {}
            for r in rows:
                if r[0] == v:
                    per[r[1]] = per.get(r[1], 0) + 1
            if sum(1 for n in per.values() if n >= 3) < min_sentences:
                continue
            both = mine + rest
            m = sum(both) / len(both)
            sd = (sum((x - m) ** 2 for x in both) / len(both)) ** 0.5
            if sd <= 1e-12 * max(1.0, abs(m)):
                continue                           # nothing ever changed: nothing to tell
            out[(v, p)] = (sum(mine) / len(mine) - sum(rest) / len(rest)) / sd
    return out


def own_voices(scores: dict[tuple[int, int], float], min_score: float = 0.35) -> dict[int, int]:
    """person -> the voice they answer to most, when that answer is at least min_score (ties: the
    lower voice id). A person has one voice: whoever clearly answers to voice u is not the owner
    of voice v."""
    best: dict[int, tuple[float, int]] = {}
    for (v, p), x in scores.items():
        if p not in best or (x, -v) > (best[p][0], -best[p][1]):
            best[p] = (x, v)
    return {p: v for p, (x, v) in best.items() if x >= min_score}


def sentence_links(voices: Sequence[int | None], present: Sequence[Sequence[int]],
                   scores: dict[tuple[int, int], float], min_score: float = 0.35,
                   margin: float = 0.3) -> list[int | None]:
    """Who is shown for each sentence: a person, or None (nobody for sure - show it wide).
    voices[i]: the voice of sentence i (None: not known); present[i]: the people in the picture
    while it is said; scores: contrast_scores of the whole recording.
    Sentence i of voice v is linked to person p only when ALL of this holds:
      - p is in the picture and has the highest score for v there, at least min_score
      - v is the voice p answers to most (own_voices)
      - everybody else in the picture is known not to be the one: their score for v is lower by
        at least `margin`, or - when they have no score for v - they clearly answer to another
        voice. A person nothing is known about could be the talker: no link.
    min_score = 0.35, margin = 0.3: on the real shoot (whole, and every 40 / 80 / 160 s stretch of
    it taken as a recording of its own) no sentence was given a wrong face with these; with
    0.25 / 0.25 two short stretches were.
    Invariants:
      SL1  a linked person is present, has a score >= min_score for the sentence's voice, and
           that voice is their own (so nobody is ever linked to two voices)
      SL2  every other present person scores at least `margin` lower for that voice, or has no
           score for it and owns another voice
      SL3  one more person in the picture about whom nothing is known unlinks the sentence;
           taking away a person who was not the linked one never does
      SL4  each sentence is decided from its own voice and its own people alone: the answers for
           some of the sentences (a clip) are those sentences' answers for all of them
      SL5  a sentence in an unknown voice, or with nobody in the picture, is never linked"""
    own = own_voices(scores, min_score)
    out: list[int | None] = []
    for v, people in zip(voices, present):
        people = sorted(set(people))
        known = sorted(((-scores[(v, p)], p) for p in people if (v, p) in scores)) if v is not None else []
        who: int | None = None
        if known and -known[0][0] >= min_score and own.get(known[0][1]) == v:           # SL1
            top, who = -known[0][0], known[0][1]
            for q in people:
                if q == who:
                    continue
                if (v, q) in scores:
                    if top - scores[(v, q)] < margin:                                    # SL2
                        who = None
                        break
                elif own.get(q, v) == v:                                                 # SL2, SL3: could be the one
                    who = None
                    break
        out.append(who)
    return out


def wide_people(voice: int | None, people: Sequence[int], scores: dict[tuple[int, int], float],
                k: int = 2, not_them: Sequence[int] = ()) -> list[int]:
    """The people of a wide shot for a sentence nobody could be linked to: those in the picture
    who may be the one talking, the most likely first.
    not_them: people known NOT to be talking in this voice (the caller says how it knows) - they
    are left out. Of the rest the k most likely remain: by score for that voice (no score counts
    as 0; ties: the lower id); an unknown voice may be anybody's - the first k of them.
    Invariants: WP1 a sublist of `people` without repeats, at most k long (k >= 1); WP2 nobody
    of not_them is in it; WP3 nobody left out for being the (k+1)th scores higher than somebody
    kept."""
    maybe = [p for p in sorted(set(people)) if p not in set(not_them)]                   # WP2
    if voice is None:
        return maybe[:max(1, k)]
    return sorted(maybe, key=lambda p: (-scores.get((voice, p), 0.0), p))[:max(1, k)]     # WP3


def zoom_at(ts: Sequence[float], vs: Sequence[float], shots: Sequence, t: float) -> float:
    """A per-sample value that belongs to the shot - the field of view of 360 footage - at time
    t, the way crop_at gives the position: inside one shot it changes smoothly, between two
    shots it jumps at the first sample of the new one. shots: anything that is equal within a
    shot and differs between shots.
    Invariants: ZA1 between two samples of different shots the result is exactly the earlier
    sample's value; ZA2 between two samples of the same shot it is the linear interpolation;
    ZA3 outside the sampled range it is the nearest sample's value (no samples: 0)."""
    import bisect
    n = len(ts)
    if n == 0:
        return 0.0
    j = bisect.bisect_right(ts, t)
    if j == 0:
        return vs[0]
    if j >= n:
        return vs[-1]
    i = j - 1
    if shots[i] != shots[j]:
        return vs[i]
    span = ts[j] - ts[i]
    return vs[i] + (vs[j] - vs[i]) * ((t - ts[i]) / span if span > 0 else 0.0)


def normalize_by_silence(activity: Sequence[dict[int, float]], speech: Sequence[bool],
                         min_n: int = 5, floor: float = 0.0) -> list[dict[int, float]]:
    """Each person's activity measured against their OWN motion while nobody speaks: idle
    motion (a beard, nodding, fidgeting, laughing silently) becomes the zero line, so only a
    mouth that moves MORE when there is speech scores high. People seen in fewer than min_n
    silent samples fall back to normalize_activity (their whole-clip mean and spread).
    Chosen on 4 hand-checked couch clips: the only normalisation that picked the talker in all
    (whole-clip z-scores fail when one person talks the entire clip - that IS their average).
    Invariants: NS1 same shape as the input; NS2 a person with >= min_n silent samples has mean
    0 over those samples (float error); NS3 order-preserving within a person; NS4 adding a
    constant to one person's activity everywhere changes nothing.
    floor > 0 (360 footage): the spread a person's motion is measured in is never taken smaller
    than `floor`. NS5: someone whose activity stays within d of their silent mean then scores
    within d / floor - two people who do not move at all are both near 0, instead of the noise
    of the video compression being blown up into a clear "winner". floor = 0: as before."""
    base: dict[int, list[float]] = {}
    for a, sp in zip(activity, speech):
        if not sp:
            for p, v in a.items():
                base.setdefault(p, []).append(v)
    stats = {}
    for p, vs in base.items():
        if len(vs) >= min_n:
            m = sum(vs) / len(vs)
            sd = (sum((v - m) ** 2 for v in vs) / len(vs)) ** 0.5
            stats[p] = (m, max(sd, floor) if floor > 0 else sd if sd > 1e-9 else 1.0)
    fallback = normalize_activity(activity, floor)
    return [{p: (v - stats[p][0]) / stats[p][1] if p in stats else fallback[k][p] for p, v in a.items()}
            for k, a in enumerate(activity)]


def sentence_scores(times: Sequence[float], activity: Sequence[dict[int, float]],
                    segments: Sequence[dict], speech: Sequence[bool] | None = None,
                    floor: float = 0.0) -> list[dict[int, float]]:
    """Per sentence: person -> mean normalised mouth activity while it is said. With `speech`
    (who-is-speaking mask per sample) activity is measured against each face's silent motion.
    floor: the smallest spread taken seriously (NS5; 0 = as before)."""
    z = (normalize_by_silence(activity, speech, floor=floor) if speech is not None    # NS1-NS5
         else normalize_activity(activity, floor))                                     # NA1-NA3
    out = []
    for g in segments:
        a, b = float(g["start"]), float(g["end"])
        acc: dict[int, list[float]] = {}
        for t, zz in zip(times, z):
            if a <= t <= b:
                for p, v in zz.items():
                    acc.setdefault(p, []).append(v)
        out.append({p: sum(v) / len(v) for p, v in acc.items()})
    return out


# --------------------------------------------------------------------------- 3. the camera

def camera_path(samples: Sequence[dict], ids: Sequence[Sequence[int]], speaker: Sequence[int | None],
                deadzone: float = 0.04, smooth: float = 0.15, wrap: bool = False) -> list[dict]:
    """Crop centre per sample, following the chosen person.
    Within one speaker: dead-zone + exponential smoothing (a calm camera). When the speaker
    changes: jump straight to the new face (a cut). When the speaker is not detected in a
    sample: hold the last position - never drift toward somebody else's face.
    Invariants:
      CP1  len(out) == len(samples); every x, y in [0, 1]
      CP2  while the same speaker is chosen, each step moves at most |face - camera| * smooth
           (no jumps mid-speaker)
      CP3  after a speaker change the camera sits exactly on the new speaker's face
           (when that face is visible at the change)
      CP4  samples where the speaker is not visible leave the camera where it was
      CP5  wrap=True (360 footage, x is a circle): the camera goes the SHORT way round to the
           face - across the seam when that is nearer, never a 300 degree pan the other way -
           and x is in [0, 1); CP1-CP4 hold with x distances taken the short way round
    """
    out: list[dict] = []
    cx = cy = None
    prev_spk: int | None = None
    for s, row_ids, spk in zip(samples, ids, speaker):
        face = None
        if spk is not None:
            for f, i in zip(s["faces"], row_ids):
                if i == spk:
                    face = f
                    break
        if face is not None:
            if cx is None or spk != prev_spk:                 # first sight / new speaker: cut
                cx, cy = face["x"], face["y"]
            else:
                dx = face["x"] - cx
                if wrap:
                    dx = (dx + 0.5) % 1.0 - 0.5               # CP5: the short way round
                if abs(dx) > deadzone:
                    cx += dx * smooth
                if abs(face["y"] - cy) > deadzone:
                    cy += (face["y"] - cy) * smooth
            if wrap:
                cx %= 1.0
            prev_spk = spk
        x = min(1.0, max(0.0, cx)) if cx is not None else 0.5
        y = min(1.0, max(0.0, cy)) if cy is not None else 0.4
        x = round(x, 4)
        out.append({"t": s["t"], "x": x % 1.0 if wrap else x, "y": round(y, 4), "speaker": prev_spk})
    return out


def crop_at(ts: Sequence[float], xs: Sequence[float], ys: Sequence[float],
            speakers: Sequence[int | None], t: float, wrap: bool = False) -> tuple[float, float]:
    """Crop centre at time t (between ~6/s samples). Within one speaker it is interpolated (smooth);
    across a change of speaker it is a HARD CUT at the first sample of the new speaker - never a
    whip-pan through the space between two people.
    Invariants: HC1 between two samples with different speakers the result is exactly one of the
    two samples' positions (the old one before the later sample's time, the new one from it);
    HC2 between two samples with the same speaker it is the linear interpolation; HC3 outside the
    sampled range it is the nearest sample; HC4 wrap=True (360 footage): x is interpolated the
    short way round the circle (0.98 -> 0.02 passes 0, not 0.5) and stays in [0, 1)."""
    import bisect
    n = len(ts)
    if n == 0:
        return 0.5, 0.4
    j = bisect.bisect_right(ts, t)                 # ts[j-1] <= t < ts[j]
    if j == 0:
        return xs[0], ys[0]
    if j >= n:
        return xs[-1], ys[-1]
    i = j - 1
    if speakers[i] != speakers[j]:
        return xs[i], ys[i]                        # hold the old speaker until the new sample: cut
    span = ts[j] - ts[i]
    f = (t - ts[i]) / span if span > 0 else 0.0
    if wrap:
        return (xs[i] + ((xs[j] - xs[i] + 0.5) % 1.0 - 0.5) * f) % 1.0, ys[i] + (ys[j] - ys[i]) * f
    return xs[i] + (xs[j] - xs[i]) * f, ys[i] + (ys[j] - ys[i]) * f


def speech_mask(times: Sequence[float], words: Sequence[dict], pad: float = 0.25) -> list[bool]:
    """Is someone speaking at each sample time? (word times from the transcript, +-pad)
    Invariants: SM1 len == len(times); SM2 a time inside a word is True; SM3 no words -> all True
    (no transcript: treat everything as speech rather than never choosing)."""
    if not words:
        return [True] * len(times)
    iv: list[list[float]] = []                      # merged, disjoint, sorted speech intervals
    for a, b in sorted((w["s"] - pad, w["e"] + pad) for w in words):
        if iv and a <= iv[-1][1]:
            iv[-1][1] = max(iv[-1][1], b)
        else:
            iv.append([a, b])
    out, j = [], 0
    for t in times:                                 # times are sorted
        while j < len(iv) and iv[j][1] < t:
            j += 1
        out.append(j < len(iv) and iv[j][0] <= t)
    return out
