"""Who talks on 360 footage: asked once, of the whole RECORDING - never of a clip.

A reel is a handful of pieces cut out of a long recording: a few sentences of one person from
minute 2, a few more from minute 4. Such a clip cannot say whose voice it hears. It holds no
silence to measure anybody against, often no second voice, and from one piece to the next the
people have moved and the camera has turned. (Seen on a real shoot: a 71 s reel of eight pieces
showed the silent bystander for 66 s while the presenter talked.)
The recording can: twelve minutes hold every voice many times over, with silence in between.

So the work is split in two:
  the recording   every person is followed while they stay in sight (speaker.Linker - a track ends
                  when the person is gone for a second, and at every jump in the footage), and
                  each track is measured against ITSELF: does this mouth - or, when the mouth
                  cannot be seen, this body - move more while voice v is heard than while it is
                  not (speaker.contrast_scores)? Every sentence then gets a face, or "nobody for
                  sure" (speaker.sentence_links) - see `links`.
  the clip        is handed the samples and the answers that lie inside its pieces
                  (`clip_samples`), each piece starting afresh: nothing is measured, linked or
                  smoothed across the jump from one piece to the next.
A project that is not a clip of a recording (an excerpt put in the Inbox by itself) is its own
recording: the same code, on less to go by - so more of it is shown wide.

Everything here is plain numbers (property-tested in tests/test_links360.py); the pictures are
read in app/steps/reframe.py. The constants were measured on a real 12 minute handheld shoot of
three people with hand-made truth: docs/insta360-plan.md, "Recording-level links".
"""
from __future__ import annotations

import bisect
import hashlib
import json
import os
import threading
from pathlib import Path
from typing import Sequence

from .speaker import SILENT, contrast_scores, own_voices, sentence_links, wide_people

VERSION = 1          # of the two files kept in the recording's project (an older one is made anew)
EXPIRE = 6           # samples (~1 s): a person unseen for longer is a new track (speaker LT7)
MIN_SCORE = 0.35     # a face answers to a voice from this much self-contrast on (speaker.sentence_links)
MARGIN = 0.3         # ... and everybody else in the picture must trail by this much
MIN_N = 18           # samples (3 s) on either side before a track has a score (speaker.contrast_scores)
MIN_SENTENCES = 3    # ... and the voice's samples must come from this many sentences
PRESENT = 0.5        # in the picture for a sentence = seen in at least this share of its samples
PAD = 0.1            # s round every word that count as speech, not silence
WIDE_MOST = 3        # a wide shot is asked to hold at most this many people (sphere.wide_view lets go of the
                     # least likely when the picture cannot hold them)


# --------------------------------------------------------------------------- which frames are looked at

def sample_frames(pieces: Sequence[Sequence[int]], every: int) -> list[tuple[int, int]]:
    """(frame of the camera's files, piece) of every sample that is looked at when `pieces`
    ([first, end) on the camera's frame grid) are read one after the other and every `every`th
    frame of that stream is kept - which is what insta360_io.analysis_frames hands over.
    Invariants:
      SF1  as many as reel360.samples(total frames, every), in the order they are read
      SF2  sample j is frame j * every of the stream: reel360.to_master(pieces, j * every)
      SF3  every frame lies inside its piece; pieces never decrease"""
    every = max(1, int(every))
    out: list[tuple[int, int]] = []
    off = 0
    for k, (fs, fe) in enumerate(pieces):
        for m in range(fs + (-off) % every, fe, every):
            out.append((m, k))
        off += max(0, fe - fs)
    return out


def clip_samples(frames: Sequence[int], pieces: Sequence[Sequence[int]], rate,
                 starts: Sequence[float] | None = None) -> list[tuple[int, int, float]]:
    """The recording's samples that a clip is made of. frames: the frame of every sample of the
    recording (increasing); pieces: the clip's pieces on the same frame grid (sorted, apart);
    rate: frames a second. Returns (index into frames, piece, seconds on the clip's own
    timeline), in clip order.
    The first sample of every piece is put AT the start of the piece (it is at most one sampling
    step late): the picture of a piece is set from its very first frame by what is seen in that
    piece, never by where the camera looked at the end of the piece before. starts[k], when
    given, is the moment the reel shows the first frame of piece k (the reel plays at 30 a second,
    the camera films 29.97: half a frame either way) - the sample is put at the earlier of the two.
    Invariants:
      CL1  only samples whose frame lies inside a piece, each once, and all of those: a clip
           never sees anything from outside its pieces
      CL2  times increase strictly
      CL3  the first sample of a piece is at the piece's first frame - (frames before the piece)
           / rate, or starts[k] when that is earlier; every other sample is where its frame is:
           (frames before the piece + frame - first) / rate
      CL4  a piece that holds no sample adds nothing and moves nothing"""
    out: list[tuple[int, int, float]] = []
    off = 0
    for k, (fs, fe) in enumerate(pieces):
        lo, hi = bisect.bisect_left(frames, fs), bisect.bisect_left(frames, fe)
        for j in range(lo, hi):
            t = float((off if j == lo else off + frames[j] - fs) / rate)                    # CL3
            if j == lo and starts is not None and k < len(starts):
                t = min(t, float(starts[k]))
            if out and t <= out[-1][2]:                # a start given too early: keep the order (CL2)
                t = (out[-1][2] + float((off + frames[j] - fs + 1) / rate)) / 2
            out.append((j, k, t))
        off += max(0, fe - fs)
    return out


# --------------------------------------------------------------------------- what is heard in each sample

def sample_states(times: Sequence[float], sentences: Sequence[dict], voices: Sequence[int | None],
                  pad: float = PAD) -> list[tuple[int | None, int | None]]:
    """(state, sentence) per sample - what speaker.contrast_scores wants to know.
    state: the voice of the sentence the sample lies in ([start, end]; of two, the later one);
    None when that voice is not known, or when the sample is within `pad` of a word but in no
    sentence; SILENT when nobody speaks. sentence: its index, or None outside every sentence.
    times must increase.
    Invariants:
      ST1  one entry per sample; a sample inside sentence i carries (voices[i], i) for the last
           such i
      ST2  SILENT only where no word is nearer than `pad` and no sentence holds the sample
      ST3  a sentence added far from a sample does not change that sample's entry"""
    out: list[tuple[int | None, int | None]] = [(SILENT, None)] * len(times)

    def span(a: float, b: float) -> range:
        return range(bisect.bisect_left(times, a), bisect.bisect_right(times, b))

    for g in sentences:
        for w in g.get("words", []):
            s, e = w.get("s", w.get("start")), w.get("e", w.get("end"))
            if s is not None and e is not None:
                for k in span(float(s) - pad, float(e) + pad):
                    out[k] = (None, None)
    for i, g in enumerate(sentences):
        v = voices[i] if i < len(voices) else None
        for k in span(float(g["start"]), float(g["end"])):
            out[k] = (v, i)                                                                # ST1
    return out


def in_the_picture(times: Sequence[float], rows: Sequence[Sequence[int]], sentences: Sequence[dict],
                   share: float = PRESENT) -> tuple[list[list[int]], list[list[int]]]:
    """Per sentence: the people seen in at least `share` of its samples, and the people seen in
    it at all (both sorted). rows[k]: the person ids of sample k. A "face" that flickers up for a
    sample or two - a pattern on a blanket - is nobody.
    Invariant IP1: the first list is a subset of the second; both only hold people seen in
    samples inside [start, end]."""
    often: list[list[int]] = []
    ever: list[list[int]] = []
    for g in sentences:
        lo, hi = bisect.bisect_left(times, float(g["start"])), bisect.bisect_right(times, float(g["end"]))
        seen: dict[int, int] = {}
        for k in range(lo, hi):
            for p in set(rows[k]):
                seen[p] = seen.get(p, 0) + 1
        often.append(sorted(p for p, n in seen.items() if n >= share * (hi - lo)))
        ever.append(sorted(seen))
    return often, ever


# --------------------------------------------------------------------------- the recording's answer

def links(samples: Sequence[dict], sentences: Sequence[dict], voices: Sequence[int | None] | None) -> dict:
    """Who is shown for every sentence of a recording.
    samples: [{"t", "faces": [{"p": person, "m": mouth change or None, "b": body change or None}]}]
    (app/steps/reframe.py: what changed since the sample before, where it could be measured);
    sentences: the transcript's, on the same timeline; voices: the voice of each (app/voices.py),
    or None when the voices were not told apart because nobody is ever in sight with a second person.
    Returns {"scores": {(voice, person): score}, "by": {(voice, person): "mouth" | "body"},
             "sentences": [{"voice", "person", "wide", "why"}]}:
    person = the face of that sentence, or None; wide = the people of its wide shot when there is
    no face: those in the picture who may be the one, the most likely first (speaker.wide_people) -
    not whose mouth clearly answers to another voice, and not whose mouth was watched and stayed
    still while this voice was heard (a mouth score under MIN_SCORE - MARGIN). If that leaves
    nobody, the talker's face was not found, and everybody in the picture is shown: a wide picture
    of the room is all that is honest then.
    A track's score for a voice is its MOUTH's self-contrast when that can be measured (the mouth
    of a face that looks at the camera says most), else its BODY's.
    Invariants:
      LK1  one answer per sentence; a person or a wide person is in the picture during it
      LK2  person is not None only as speaker.sentence_links says (SL1-SL5): never two voices for
           one person, never while somebody unknown is in the picture
      LK3  the answer for a sentence does not depend on which sentences are asked about later: a
           clip is handed the recording's answers for its own sentences, so adding a piece to
           a clip, or taking one away - a piece of pure silence too - changes no other answer
      LK4  voices None (one person at a time): the person most seen in the sentence, no wide"""
    times = [float(s["t"]) for s in samples]
    rows = [[f["p"] for f in s["faces"]] for s in samples]
    often, ever = in_the_picture(times, rows, sentences)                                    # IP1
    if voices is None:                                                                      # LK4
        out = []
        for i, g in enumerate(sentences):
            lo, hi = bisect.bisect_left(times, float(g["start"])), bisect.bisect_right(times, float(g["end"]))
            n: dict[int, int] = {}
            for k in range(lo, hi):
                for p in rows[k]:
                    n[p] = n.get(p, 0) + 1
            who = min(n, key=lambda p: (-n[p], p)) if n else None
            out.append({"voice": None, "person": who, "wide": [],
                        "why": "the only person in sight" if who is not None else "nobody in sight"})
        return {"scores": {}, "by": {}, "sentences": out}
    states = sample_states(times, sentences, voices)                                        # ST1-ST3
    mouth: dict[int, list[tuple]] = {}
    body: dict[int, list[tuple]] = {}
    for (state, sentence), s in zip(states, samples):
        for f in s["faces"]:
            if f.get("m") is not None:
                mouth.setdefault(f["p"], []).append((state, sentence, f["m"]))
            if f.get("b") is not None:
                body.setdefault(f["p"], []).append((state, sentence, f["b"]))
    by_body = contrast_scores(body, MIN_N, MIN_SENTENCES)                                   # CS1-CS4
    by_mouth = contrast_scores(mouth, MIN_N, MIN_SENTENCES)
    scores = {**by_body, **by_mouth}
    by = {**{k: "body" for k in by_body}, **{k: "mouth" for k in by_mouth}}
    voice_of = [voices[i] if i < len(voices) else None for i in range(len(sentences))]
    who_ = sentence_links(voice_of, often, scores, MIN_SCORE, MARGIN)                       # SL1-SL5
    own = own_voices(scores, MIN_SCORE)
    own_mouth = own_voices(by_mouth, MIN_SCORE)
    # for the order of a wide shot's people: a body that stayed still says nothing against its owner
    likely = {key: x if by[key] == "mouth" else max(x, 0.0) for key, x in scores.items()}

    def told(v: int, people: Sequence[int]) -> str:
        return ", ".join(f"person {p} {scores[(v, p)]:+.2f} by {by[(v, p)]}" if (v, p) in scores
                         else f"person {p} " + (f"answers to voice {own[p]}" if p in own else "not measured")
                         for p in people) or "nobody in sight"

    out = []
    for i, v in enumerate(voice_of):
        people = often[i] or ever[i]
        if who_[i] is not None:
            out.append({"voice": v, "person": who_[i], "wide": [],
                        "why": f"voice {v} is this face's ({told(v, often[i])}; needs {MIN_SCORE:g}, "
                               f"and {MARGIN:g} more than anybody else in the picture)"})
            continue
        # Known NOT to be the one talking: whose mouth was watched and stayed still while this voice was
        # heard, and whose mouth clearly answers to another voice. (On the real shoot the talkers'
        # mouths scored 0.50 and up, everybody else's 0.34 and down. A body says less - people who
        # talk to a whiteboard scored -0.39 .. +0.42 by body - so a body never rules anybody out.)
        not_them = [] if v is None else [
            p for p in people if (by.get((v, p)) == "mouth" and scores[(v, p)] < MIN_SCORE - MARGIN)
            or own_mouth.get(p, v) != v]
        wide = wide_people(v, people, likely, WIDE_MOST, not_them) or list(people)          # WP1-WP3
        if v is None:
            why = "this voice could not be told (heard too little of it to know it)"
        else:
            why = f"voice {v} has no sure face here ({told(v, people)})"
        out.append({"voice": v, "person": None, "wide": wide, "why": why})
    return {"scores": scores, "by": by, "sentences": out}


def summary(answer: dict) -> dict:
    """What a recording's answer comes to, for the log: per voice, how many sentences got a face
    and how many are shown wide. {voice: (faces, wide)}; the unknown voice is None."""
    out: dict = {}
    for a in answer["sentences"]:
        f, w = out.get(a["voice"], (0, 0))
        out[a["voice"]] = (f + (a["person"] is not None), w + (a["person"] is None))
    return out


# --------------------------------------------------------------------------- kept in the recording's project

def digest(thing) -> str:
    """A short fingerprint of anything JSON can hold (what a kept file was made from)."""
    return hashlib.sha1(json.dumps(thing, sort_keys=True, default=str).encode()).hexdigest()[:16]


def pack_samples(samples: Sequence[dict]) -> list:
    """Samples as short lists (a 12 minute recording is 4,400 samples): [frame, piece, turned,
    [[yaw, pitch, face width, person, mouth, body], ...]]. unpack_samples(pack_samples(x)) == x
    for samples that came out of unpack_samples (PK1)."""
    return [[s["frame"], s["piece"], s["turned"],
             [[f["yaw"], f["pitch"], f["ang_w"], f["p"], f["m"], f["b"]] for f in s["faces"]]] for s in samples]


def unpack_samples(packed: Sequence) -> list[dict]:
    """The samples back from pack_samples, each face with its place as the tracker wants it:
    x = yaw as a share of the full turn, y = 0 straight up .. 1 straight down, w = width as a
    share of the full turn."""
    from . import sphere
    out = []
    for frame, piece, turned, faces in packed:
        row = []
        for yaw, pitch, ang_w, p, m, b in faces:
            x, y = sphere.angles_to_xy(yaw, pitch)
            row.append({"x": x, "y": y, "w": ang_w / 360.0, "yaw": yaw, "pitch": pitch, "ang_w": ang_w,
                        "p": p, "m": m, "b": b})
        out.append({"frame": frame, "piece": piece, "turned": turned, "faces": row})
    return out


def pack_answer(answer: dict) -> dict:
    return {"scores": [[v, p, round(x, 4), answer["by"][(v, p)]] for (v, p), x in sorted(answer["scores"].items())],
            "sentences": answer["sentences"]}


def unpack_answer(packed: dict) -> dict:
    return {"scores": {(v, p): x for v, p, x, _ in packed["scores"]},
            "by": {(v, p): how for v, p, _, how in packed["scores"]}, "sentences": packed["sentences"]}


def read_kept(path: Path, made_from: str):
    """What is kept in `path`, if it was made from the same things (`made_from`: a digest) by
    this version; else None."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or data.get("version") != VERSION or data.get("made_from") != made_from:
        return None
    return data.get("data")


def keep(path: Path, made_from: str, data) -> None:
    """Write `data` to `path` in one go (readers see the old file or the new one), compactly."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps({"version": VERSION, "made_from": made_from, "data": data}, separators=(",", ":")),
                   encoding="utf-8")
    tmp.replace(path)
