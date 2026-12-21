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
                also: Sequence[Sequence[dict]] | None = None) -> list[list[int]]:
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
    """
    if also is not None:
        return _link_two_ways(frames, also, max_jump, wrap)
    last: list[tuple[float, float]] = []          # track id -> last centre
    out: list[list[int]] = []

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


def _link_two_ways(frames, also, max_jump: float, wrap: bool) -> list[list[int]]:
    """link_tracks with two placings per face (LT6): the same greedy closest-pairs-first rule,
    the distance being the smaller of the two placings' distances; fresh tracks first."""
    last: list[tuple[tuple[float, float], tuple[float, float]]] = []
    seen_at: list[int] = []                       # track id -> the sample it was last seen in
    out: list[list[int]] = []

    def dist(f: dict, at: tuple[float, float]) -> float:
        d = f["x"] - at[0]
        if wrap:
            d = min(abs(d) % 1.0, 1.0 - abs(d) % 1.0)
        return (d ** 2 + (f["y"] - at[1]) ** 2) ** 0.5

    for k, (faces, faces2) in enumerate(zip(frames, also)):
        pairs = sorted((k - seen_at[ti] > FRESH, min(dist(f, a), dist(g, b)), fi, ti)
                       for fi, (f, g) in enumerate(zip(faces, faces2)) for ti, (a, b) in enumerate(last))
        ids: list[int | None] = [None] * len(faces)
        used: set[int] = set()
        for _, d, fi, ti in pairs:
            if d <= max_jump and ids[fi] is None and ti not in used:
                ids[fi] = ti
                used.add(ti)
        for fi, (f, g) in enumerate(zip(faces, faces2)):
            if ids[fi] is None:
                ids[fi] = len(last)
                last.append(((f["x"], f["y"]), (g["x"], g["y"])))
                seen_at.append(k)
            else:
                last[ids[fi]] = ((f["x"], f["y"]), (g["x"], g["y"]))
                seen_at[ids[fi]] = k
        out.append(ids)               # type: ignore[arg-type]
    return out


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
# 360 footage (three people standing round a handheld camera) showed what mouths cannot: someone
# who talks to a whiteboard has no mouth to measure, and a listener who laughs moves theirs more
# than the talker. So there a second kind of evidence joins in - how much a person's BODY moves
# (hands, shoulders, a pen) - and a voice only gets a face when the evidence is clear. A sentence
# whose voice has no face is shown WIDE: both likely faces in one picture, nobody singled out.

def combine_evidence(mouth: Sequence[dict[int, float]], body: Sequence[dict[int, float]],
                     mouth_share: Sequence[dict[int, float]], w_mouth: float = 0.25,
                     min_share: float = 0.5) -> list[dict[int, float]]:
    """Per sentence: person -> how much they look like the one talking, from two kinds of evidence.
    mouth[i] / body[i]: person -> score for sentence i (sentence_scores of mouth and of body
    activity); mouth_share[i]: person -> the share of the sentence in which their mouth could be
    measured (the face turned to the camera). A mouth that was measurable for at least min_share
    of the sentence counts with weight w_mouth beside the body (weight 1); otherwise the body
    speaks alone - so a person turned away can still own a voice.
    w_mouth = 0.25 was measured on three excerpts of a real handheld shoot (six voice-to-face
    links, hand-checked): 0 and 0.25 got all six right, 0.5 and 1 five (a listener who laughs
    out-moves the talker's mouth); 0.25 keeps the mouth as the tie-breaker when bodies are still.
    Invariants:
      CE1  same number of sentences; a person is scored iff they have a body score or a usable mouth
      CE2  no usable mouth -> exactly the body score; no body score -> exactly the mouth score
      CE3  both -> a value between the two scores (their weighted mean)
      CE4  raising either score of a person never lowers their evidence"""
    out: list[dict[int, float]] = []
    for i in range(len(body)):
        m, b = (mouth[i] if i < len(mouth) else {}), body[i]
        share = mouth_share[i] if i < len(mouth_share) else {}
        e: dict[int, float] = {}
        for p in set(m) | set(b):
            usable = p in m and share.get(p, 0.0) >= min_share
            if p in b and usable:
                e[p] = (w_mouth * m[p] + b[p]) / (w_mouth + 1.0)
            elif p in b:
                e[p] = b[p]
            elif usable:
                e[p] = m[p]
        out.append(e)
    return out


def voice_candidates(scores: dict[tuple[int, int], float], k: int = 2) -> dict[int, list[int]]:
    """voice -> its k most likely faces, best first (ties: the lower person id). scores:
    voice_face_scores. Every voice with any scored face is listed."""
    by: dict[int, list[tuple[float, int]]] = {}
    for (v, p), x in scores.items():
        by.setdefault(v, []).append((-x, p))
    return {v: [p for _, p in sorted(c)[:k]] for v, c in by.items()}


def confident_links(scores: dict[tuple[int, int], float], margin: float = 0.25) -> dict[int, int]:
    """voice -> person, only where the evidence is clear. scores: voice_face_scores.
    A voice is linked to its best face when that face's score is positive AND beats the voice's
    second-best face by at least `margin` (a voice with one scored face: the runner-up counts as
    0). If two voices claim the same face, the higher score keeps it and the other voice stays
    unlinked. An unlinked voice is shown wide - never guessed.
    margin = 0.25: on the three real excerpts every wrong best face (over a range of settings
    round the chosen ones) led by at most 0.23; right ones on steady footage led by 0.29 or more.
    Invariants:
      WV1  a voice whose best face does not beat its second best by >= margin, or whose best
           score is <= 0, is never linked
      WV2  raising the score of a linked (voice, face) pair never unlinks it
      WV4  one-to-one: no two voices share a face; every linked face is its voice's best"""
    claims: dict[int, tuple[float, int]] = {}          # person -> (score, voice)
    for v in sorted({v for v, _ in scores}):
        c = sorted((-x, p) for (vv, p), x in scores.items() if vv == v)
        top, who = -c[0][0], c[0][1]
        second = -c[1][0] if len(c) > 1 else 0.0
        if top > 0 and top - second >= margin:                                        # WV1
            if who not in claims or top > claims[who][0]:
                claims[who] = (top, v)
    return {v: p for p, (_, v) in sorted(claims.items(), key=lambda kv: kv[1][1])}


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
