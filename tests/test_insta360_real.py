"""Insta360 intake against a REAL card (X-series shoot of 2026-12-14), when it is on this machine.

The folder is not part of the repository: set REELSTUDIO_INSTA360_SAMPLES to it, or keep it where
it was first looked at. Every test here is skipped when the folder (or the file it needs) is
absent, so the suite runs anywhere. The files are only read: short excerpts are cut into a
temporary folder (stream copy) for the tests that run the pipeline.

What the real files settled (docs/insta360-plan.md, "Facts"): two master files, one 2880x2880
fisheye each (_00_ / _10_), a 1024x512 side-by-side proxy named _11_, plain stereo sound, a
fisheye angle of 195 degrees, and single-lens recordings under the same kind of name.
Nothing is stitched as a whole any more: Ingest is the sound and one still, and the faces are
looked for on frames read straight from the two fisheye files (app/reel360.py)."""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from app.insta360 import classify_layout, group_files, inbox_entries
from tests.conftest import isolate, needs_ffmpeg
from tests.test_insta360_e2e import frame, ingest, queue, streams


def faces(project) -> list[dict]:
    """The face samples of an ingested 360 project, read as its Reframe step reads them."""
    from fractions import Fraction

    from app import insta360, insta360_io
    from app.steps import reframe
    probe_ = json.loads((project.dir / "steps" / "01_ingest" / "probe.json").read_text())
    return reframe.detect_clip(insta360_io.lens_files(project.dir, project.state["insta360"]), probe_["layout"],
                               probe_["pieces"], Fraction(*probe_["rate"]), insta360.stitch_settings({}),
                               probe_["fisheye"][1], lambda m: None)

CARD = Path(os.environ.get("REELSTUDIO_INSTA360_SAMPLES") or "/home/finn/Downloads/OneDrive_1_12-20-2026")
SHOOT = ["VID_20261214_211526_00_079.insv", "VID_20261214_211526_10_079.insv", "LRV_20261214_211526_11_079.lrv"]
pytestmark = [pytest.mark.e2e, needs_ffmpeg,
              pytest.mark.skipif(not CARD.is_dir(), reason=f"no real Insta360 card at {CARD}")]


def need(*names: str) -> list[Path]:
    paths = [CARD / n for n in names]
    if not all(p.is_file() for p in paths):
        pytest.skip(f"{', '.join(names)} not in {CARD}")
    return paths


def probe(path: Path) -> list[dict]:
    from app import insta360_io
    return insta360_io.streams(path)


# 40 s from 2:00 of the real shoot, as WhisperX and the voice model heard it (start, end, voice):
# voice 0 is the presenter at the whiteboard, voice 1 the man who holds the camera; None = a
# sentence the voice model could not place. Checked by hand on face close-ups, sentence by sentence.
HEARD = [(0.331, 1.892, 0), (2.032, 3.153, 1), (3.413, 4.533, 0), (6.794, 10.216, None), (11.037, 14.538, 0),
         (14.959, 19.781, 0), (19.861, 29.266, 0), (30.9, 32.743, 1), (32.783, 33.945, 1), (33.985, 34.926, None),
         (35.066, 35.807, None), (37.19, 39.093, 0), (39.493, 39.894, None)]


def excerpt(dest: Path, start: float, seconds: float) -> None:
    """The same stretch of both masters and the proxy, cut without re-encoding."""
    for src in need(*SHOOT):
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(start), "-t", str(seconds), "-i", str(src),
                        "-map", "0:v", "-map", "0:a", "-c", "copy", "-f", "mp4", str(dest / src.name)], check=True)


def test_the_card_is_grouped_into_recordings():
    names = [p.name for p in CARD.iterdir()]
    by_name = {g.name: g for g in group_files(names)}
    if SHOOT[0] in names:
        g = by_name[SHOOT[0]]
        assert g.masters == (SHOOT[0], SHOOT[1]) and g.proxy == SHOOT[2] and g.waiting_for is None
    for e in inbox_entries(names, (".mp4", ".mov", ".insv", ".lrv")):
        assert e.insta360 == e.name.lower().endswith((".insv", ".lrv"))          # the .mov files stay plain videos
    assert not any(n.endswith(".txt") for g in by_name.values() for n in g.files)


def test_the_layouts_are_read_from_the_real_files():
    a, b, lrv = need(*SHOOT)
    assert classify_layout([probe(a), probe(b)]) == "two_files"                   # one 2880x2880 fisheye per file
    assert classify_layout([probe(lrv)]) == "sbs"                                 # 1024x512, both circles side by side
    with pytest.raises(ValueError, match="ONE lens"):
        classify_layout([probe(a)])                                               # half a recording is not stitched


@pytest.mark.parametrize("name, layout", [("LRV_20261214_204613_11_078.lrv", "sbs"),       # its masters never arrived
                                          ("LRV_20261216_181309_11_083.lrv", "flat"),      # single-lens, 640x360
                                          ("LRV_20261214_215505_11_080.lrv", "flat")])
def test_lone_proxies_are_360_or_flat_by_their_picture(name, layout):
    (path,) = need(name)
    assert classify_layout([probe(path)]) == layout


@pytest.fixture(scope="module")
def shoot(tmp_path_factory):
    """Six seconds of the real shoot through Ingest."""
    need(*SHOOT)
    mp = pytest.MonkeyPatch()
    ws = isolate(mp, tmp_path_factory.mktemp("real"))
    excerpt(ws.inbox, 150.0, 6.0)
    projects = queue(ws)
    assert len(projects) == 1
    ws.project, ws.probe = projects[0], ingest(projects[0])
    yield ws
    mp.undo()


def test_real_ingest_stitches_nothing(shoot):
    p, probe_ = shoot.project, shoot.probe
    assert probe_["projection"] == "dfisheye" and probe_["layout"] == "two_files" and probe_["audio_channels_in"] == 2
    assert probe_["fisheye"] == [5760, 2880] and probe_["rate"] == [30000, 1001]          # 29.97, the camera's own grid
    assert probe_["pieces"] == [[0, probe_["frames"]]] and 180 <= probe_["frames"] <= 200     # 6 s (+ the lead-in a stream copy keeps)
    assert sorted(f.name for f in (p.dir / "source").iterdir()) == sorted(SHOOT)
    step = p.dir / "steps" / "01_ingest"
    assert not list(step.glob("*.mp4")) and (step / "sound.m4a").stat().st_size > 50_000
    assert (step / "equirect.jpg").stat().st_size > 50_000


def seam_error(picture: Path) -> float:
    """How badly the stitched picture breaks where the two lenses meet (columns W/4 and 3W/4): mean
    grey level step across the seam, the lenses' different exposure taken out. Rows near the hand
    holding the camera (too close for any stitch) are left out."""
    pic = frame(picture, None, (1920, 960))
    errs = []
    for s in (480, 1440):
        a, b = pic[100:630, s - 1], pic[100:630, s]
        errs.append(float(np.abs(a - np.median(a - b) - b).mean()))
    return float(np.mean(errs))


def test_the_default_fisheye_angle_lines_the_real_seam_up(shoot, tmp_path):
    """195 degrees was measured on this shoot; a stitch at 185 shows things twice at the seam."""
    from app import insta360, insta360_io
    masters = [shoot.project.dir / "source" / n for n in SHOOT[:2]]
    seen = {}
    for fov in (195.0, 185.0):
        cfg = {**insta360.stitch_settings({}), "fisheye_fov": fov}
        insta360_io.still(masters, "two_files", tmp_path / f"{fov:g}.jpg", 3.0, cfg, (1920, 960), log=lambda m: None)
        seen[fov] = seam_error(tmp_path / f"{fov:g}.jpg")
    good, wrong = seen[195.0], seen[185.0]
    print(f"\nseam step at 195 degrees: {good:.1f} grey levels, at 185: {wrong:.1f}")
    assert insta360.stitch_settings({})["fisheye_fov"] == 195 and good < 8 and wrong > 1.5 * good
    assert abs(seam_error(shoot.project.dir / "steps" / "01_ingest" / "equirect.jpg") - good) < 3    # Ingest's still: the same stitch


def test_real_faces_are_found_round_the_camera_and_keep_their_identity(shoot):
    """Three people stand round the handheld camera: each is one track for the whole excerpt (no
    half faces counted as extra people), and they are where they are in the picture."""
    samples = faces(shoot.project)
    seen: dict[int, list[float]] = {}
    for s in samples:
        for f in s["faces"]:
            seen.setdefault(f["p"], []).append(f["yaw"])
    steady = {i: y for i, y in seen.items() if len(y) >= 0.8 * len(samples)}
    print("\ntracks:", {i: (len(y), round(float(np.median(y)))) for i, y in seen.items()})
    assert len(steady) == 3                                                       # the three men, nobody twice
    assert sum(len(y) for i, y in seen.items() if i not in steady) <= 0.05 * len(samples) * 3    # few false faces
    spots = sorted(float(np.median(y)) for y in steady.values())
    assert 20 < spots[0] < 70 and 110 < spots[1] < 150 and 180 < spots[2] < 220   # whiteboard, bystander, camera holder


def test_a_real_single_lens_proxy_goes_down_the_ordinary_path(tmp_path, monkeypatch):
    (src,) = need("LRV_20261216_181309_11_083.lrv")
    ws = isolate(monkeypatch, tmp_path / "ws")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", "5", "-t", "4", "-i", str(src), "-c", "copy", "-f", "mp4",
                    str(ws.inbox / src.name)], check=True)
    p = queue(ws)[0]
    out = ingest(p)
    assert "projection" not in out and p.state["insta360"]["layout"] == "flat"
    assert (out["normalized"]["width"], out["normalized"]["height"], out["normalized"]["fps"]) == (640, 360, 30)


def test_a_real_clip_reads_exactly_its_frames_of_the_29_97_grid(shoot):
    """Pieces on the camera's own frame grid (30000/1001 a second): what ffmpeg hands over for a
    clip of three pieces is frame for frame what it hands over for the whole excerpt at
    reel360.to_master - no frame early, none late, none twice."""
    from fractions import Fraction

    from app import insta360_io, reel360
    files = [shoot.project.dir / "source" / n for n in SHOOT[:2]]
    rate, pieces = Fraction(30000, 1001), [[11, 24], [60, 61], [100, 131]]
    whole = list(insta360_io.analysis_frames(files, "two_files", [[0, 140]], rate, False, 1, 180))
    got = list(insta360_io.analysis_frames(files, "two_files", pieces, rate, False, 1, 180))
    assert len(whole) == 140 and len(got) == reel360.clip_frames(pieces)
    for m, pic in enumerate(got):
        assert np.array_equal(pic, whole[reel360.to_master(pieces, m)]), f"clip frame {m}"


def test_real_voices_find_their_faces_and_the_silent_man_is_never_shown(tmp_path_factory):
    """The case that failed with mouths alone: the presenter talks to the whiteboard, a third man
    stands by and says nothing. Forty seconds put in the Inbox by themselves are their own
    recording (app/links360.py): little to go by, so a sentence gets a face only where a track
    clearly answers to its voice - the presenter's sentences do - and is shown WIDE otherwise.
    Whatever it is short of, nobody is ever shown in close-up while somebody else talks, and the
    silent man is never the one the camera looks at."""
    need(*SHOOT)
    from fractions import Fraction

    from app import links360
    from app.steps import reframe
    mp = pytest.MonkeyPatch()
    try:
        ws = isolate(mp, tmp_path_factory.mktemp("real40"))
        excerpt(ws.inbox, 120.0, 40.0)
        project = queue(ws)[0]
        probe_ = ingest(project)
        samples = faces(project)
    finally:
        mp.undo()
    pieces, rate = probe_["pieces"], Fraction(*probe_["rate"])
    where = links360.sample_frames(pieces, 5)                                         # SF1-SF3
    assert [(s["frame"], s["piece"]) for s in samples] == where[:len(samples)]       # (a stream copy's last frames
    assert len(where) - 5 <= len(samples)                                             # may not decode: a few short)
    for s, (_, _, t) in zip(samples, links360.clip_samples([s["frame"] for s in samples], pieces, rate)):
        s["t"] = round(t, 3)
    yaws: dict[int, list[float]] = {}
    for s in samples:
        for f in s["faces"]:
            yaws.setdefault(f["p"], []).append(f["yaw"])
    place = {i: float(np.median(y)) for i, y in yaws.items()}
    who = {name: {i for i, y in place.items() if lo < y < hi}                       # a person may be several tracks
           for name, (lo, hi) in {"presenter": (15, 75), "silent": (105, 155), "holder": (175, 225)}.items()}
    assert all(who.values())
    segments = [{"id": i, "start": a, "end": b, "text": f"sentence {i}", "words": [{"w": "x", "s": a, "e": b}]}
                for i, (a, b, _) in enumerate(HEARD)]
    voices = [v for _, _, v in HEARD]
    answer = links360.links(samples, segments, voices)                                # the excerpt answers for itself
    print("\n" + "\n".join(f"{g['start']:6.2f}-{g['end']:6.2f} voice {a['voice']}: "
                           + (f"person {a['person']}" if a["person"] is not None else f"wide {a['wide']}") + f" - {a['why']}"
                           for g, a in zip(segments, answer["sentences"])))
    talker = {0: "presenter", 1: "holder"}
    for a in answer["sentences"]:
        if a["person"] is not None:
            assert a["person"] in who[talker[a["voice"]]]                              # a face is the right face
    long_ones = [a for (start, end, v), a in zip(HEARD, answer["sentences"]) if v == 0 and end - start > 3]
    assert all(a["person"] in who["presenter"] for a in long_ones)                    # the presenter's long sentences: him
    mine, shown = reframe.clip_of(samples, answer, list(range(len(segments))), pieces, rate)
    assert len(mine) == len(samples) and [a["person"] for a in shown] == [a["person"] for a in answer["sentences"]]
    log: list[str] = []
    track = reframe.follow_360(mine, segments, shown, log.append, vfov=80.0, wide_vfov=110.0)
    print("\n".join(log))
    for (start, end, v), a in zip(HEARD, answer["sentences"]):
        if v is None:
            continue
        for p in track:
            if start + 0.3 <= p["t"] <= end and p["speaker"] is not None:             # a close-up while this voice talks ...
                assert p["speaker"] in who[talker[v]], (p["t"], p["speaker"])         # ... is a close-up of its owner
    assert not who["silent"] & {p["speaker"] for p in track}                          # never a close-up of the silent man
    assert not any(p.get("wide") and p["wide"][0] in who["silent"] for p in track)   # nor is a wide shot built round him
    at = lambda t: min(track, key=lambda p: abs(p["t"] - t))
    assert at(20.0)["speaker"] in who["presenter"] and at(25.0)["speaker"] in who["presenter"]     # mid-sentence, his own
    assert all(p["vfov"] == 80.0 or p.get("wide") is not None for p in track)                      # wide only where it says so
    assert all(80.0 <= p["vfov"] <= 110.0 for p in track)
