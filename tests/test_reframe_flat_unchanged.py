"""Flat (ordinary) footage is reframed exactly as before the 360 work: byte for byte.

tests/data/flat_tracks_before_wide.json holds what Reframe's tracker (_follow_speaker with its
defaults - the flat path) answered for the scenes below BEFORE any Insta360 / 360 work: the file
was written by the code of commit 2be12b8 (and the code of cda080f, the last commit before body
evidence, confident links and wide shots, wrote the same bytes). The scenes are rebuilt here from seeds, run through today's code, and the
result must be the same text: every x, y, speaker, every cut the renderer would make, every log
line. A change to the flat path - meant or not - fails here first.

To write the file again on purpose (after a change to flat footage that is wanted):
    REELSTUDIO_WRITE_GOLDEN=1 .venv/bin/python -m pytest -q tests/test_reframe_flat_unchanged.py
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

GOLDEN = Path(__file__).parent / "data" / "flat_tracks_before_wide.json"

# name: (seed, people, samples, a transcript?, voices per sentence or None)
SCENES = {
    "one person, a transcript": (1, 1, 90, True, None),
    "two people take turns, no voices": (2, 2, 120, True, None),
    "two people take turns, two voices": (3, 2, 120, True, "by turn"),
    "two people, one voice for everything": (4, 2, 100, True, "one"),
    "three people, voices with an unknown sentence": (5, 3, 150, True, "by turn, one unknown"),
    "two people, no transcript": (6, 2, 100, False, None),
    "three people, no transcript": (7, 3, 90, False, None),
    "nobody in shot": (8, 0, 40, True, None),
    "two people, faces come and go": (9, 2, 140, True, "by turn"),
}


def scene(seed: int, people: int, n: int, transcript: bool, voices):
    """A talk between `people` people as Reframe's detector would hand it over: ~6 samples a second,
    every face with a mouth and an upper-face patch. Whoever has the turn moves their mouth; the
    others a little. All from one seeded generator, so it is the same scene on every machine."""
    rnd = np.random.RandomState(seed)
    spots = [(0.25, 0.42), (0.72, 0.40), (0.5, 0.45)][:people]
    base = [(rnd.uniform(60, 180, (16, 32)), rnd.uniform(60, 180, (16, 32))) for _ in range(people)]
    turn_len = 2.5
    samples = []
    for k in range(n):
        t = round(k / 6, 3)
        talker = int(t // turn_len) % people if people else None
        speaking = (t % turn_len) < 2.0                              # half a second of silence ends every turn
        faces = []
        for p, (x, y) in enumerate(spots):
            if seed == 9 and rnd.uniform() < 0.15:                   # this scene: a face is missed now and then
                continue
            lively = 14.0 if (p == talker and speaking) else 2.0
            faces.append({"x": float(x + rnd.normal(0, 0.004)), "y": float(y + rnd.normal(0, 0.004)), "w": 0.12 + 0.01 * p,
                          "mouth": (base[p][0] + rnd.normal(0, lively, (16, 32))).astype(np.float32),
                          "upper": (base[p][1] + rnd.normal(0, 2.0, (16, 32))).astype(np.float32)})
        samples.append({"t": t, "faces": faces})
    segments, said = [], []
    if transcript:
        i, t = 0, 0.0
        while t + 2.0 <= n / 6:
            words = [{"w": f"w{j}", "s": round(t + 0.1 + 0.45 * j, 3), "e": round(t + 0.45 + 0.45 * j, 3)} for j in range(4)]
            segments.append({"id": i, "start": round(t + 0.1, 3), "end": round(t + 1.9, 3), "text": f"sentence {i}", "words": words})
            said.append(i % people if people else None)
            i, t = i + 1, t + turn_len
        if seed == 5:                                                # a short "mm-hmm" inside the second turn
            segments.insert(2, {"id": 99, "start": 3.9, "end": 4.3, "text": "mm-hmm", "words": [{"w": "mm-hmm", "s": 3.9, "e": 4.3}]})
            said.insert(2, None)
    voice = None
    if voices == "one":
        voice = [0] * len(segments)
    elif voices is not None:
        voice = list(said)
        if "unknown" in voices and len(voice) > 4:
            voice[4] = None
    return samples, segments, voice


def answer(name: str) -> dict:
    """Today's flat tracker on one scene: the track, the log, and where the renderer puts the crop."""
    from app.speaker import crop_at
    from app.steps import reframe
    samples, segments, voices = scene(*SCENES[name])
    log: list[str] = []
    track = reframe._follow_speaker(samples, segments, log.append, voices)
    ts, xs, ys = [p["t"] for p in track], [p["x"] for p in track], [p["y"] for p in track]
    spk = [p.get("speaker") for p in track]
    frames = [list(crop_at(ts, xs, ys, spk, k / 30)) for k in range(0, int(SCENES[name][2] / 6 * 30), 7)]
    return {"track": track, "log": log, "crop": frames}


def as_text(result: dict) -> str:
    return json.dumps(result, sort_keys=True, separators=(",", ":"))


def test_the_golden_file_is_there_and_covers_every_scene():
    if os.environ.get("REELSTUDIO_WRITE_GOLDEN") == "1":
        GOLDEN.parent.mkdir(exist_ok=True)
        GOLDEN.write_text(json.dumps({name: as_text(answer(name)) for name in SCENES}, indent=1) + "\n")
    assert GOLDEN.is_file(), f"{GOLDEN} is missing - see this file's docstring"
    assert sorted(json.loads(GOLDEN.read_text())) == sorted(SCENES)


@pytest.mark.parametrize("name", list(SCENES))
def test_flat_footage_is_tracked_byte_for_byte_as_before(name):
    before = json.loads(GOLDEN.read_text())[name]
    now = as_text(answer(name))
    assert now.encode() == before.encode(), f"the flat path changed for scene {name!r}"
    track = json.loads(now)["track"]
    assert all(set(p) == {"t", "x", "y", "speaker"} for p in track)      # no 360 fields (vfov, wide) on flat footage


def test_the_scenes_are_worth_checking():
    """The golden scenes are not trivial: turns produce cuts, voices produce other cuts than mouths alone."""
    from app.steps import reframe
    def cuts(name):
        track = json.loads(json.loads(GOLDEN.read_text())[name])["track"]
        return sum(1 for a, b in zip(track, track[1:]) if a["speaker"] != b["speaker"] and None not in (a["speaker"], b["speaker"]))
    assert cuts("two people take turns, two voices") >= 3 and cuts("three people, voices with an unknown sentence") >= 3
    assert cuts("two people take turns, no voices") >= 2 and cuts("one person, a transcript") == 0
    assert reframe.OUT_W == 1080
