"""Make one child project per topic clip of a long "source" video (thin I/O around split_math).

A child is an ordinary ReelStudio project whose raw footage is the clip's pieces stitched
frame-exactly from the source's normalized video, and whose transcript is the source's
transcript re-timed onto that stitched clip (no second WhisperX run). It then runs the
normal pipeline from Ingest. The source project keeps the list (steps/NN_split/split.json).

A clip of 360 footage (Insta360) is NOT a video file: the recording is never stitched, so there
is nothing flat to cut. The child gets the recording's own files again - hard links in its
source/ folder, no copy - and the list of pieces it is made of, frame-exact on the camera's
frame grid (project.json insta360.pieces; app/reel360.py). Its Reframe step reads only those.
"""
from __future__ import annotations

import shutil
import time
from pathlib import Path

import os
from fractions import Fraction

from .core import PROJECTS, Project, read_json, slugify, write_json
from .media import run_ffmpeg
from .split_math import pad_pieces, remap_segments, to_frames

PAD = 0.15        # s added around every piece: WhisperX segment edges clip word onsets


def _child_slug(parent: Project, n: int, title: str) -> str:
    base = time.strftime("%Y-%m-%d") + "-" + slugify(title or parent.slug)[:36].strip("-") + f"-clip{n + 1:02d}"
    slug, k = base, 2
    while (PROJECTS / slug).exists():
        slug, k = f"{base}-{k}", k + 1
    return slug


def make_child(parent: Project, split_dir: Path, ingest_dir: Path, transcript: dict, clip: dict,
               n: int, fps: int, log=print) -> str:
    """Create, stitch and register child project #n for `clip`. Returns its slug (not queued)."""
    if not isinstance(clip.get("pieces"), list) or not isinstance(clip.get("ids"), list):
        raise ValueError(f"clip {n + 1} in split.json has no pieces/ids lists")
    if parent.state.get("projection") == "dfisheye":
        return _make_child_360(parent, split_dir, ingest_dir, transcript, clip, n, log)
    segs = transcript["segments"]
    norm = ingest_dir / "normalized.mp4"
    frames = to_frames(pad_pieces(clip["pieces"], PAD, transcript["duration"]), fps)   # PD, FR
    if not frames:
        raise ValueError(f"clip {n + 1} has no footage")
    slug = _child_slug(parent, n, clip.get("title", ""))
    child = Project(slug)
    try:
        (child.dir / "source").mkdir(parents=True)
        out = child.dir / "source" / f"{slug}.mp4"

        # one input per piece (accurate seek), then concat - frame-exact because the source is CFR
        from . import gpu
        k = len(frames)
        graph = "".join(f"[{i}:v:0]setpts=PTS-STARTPTS[v{i}];[{i}:a:0]asetpts=PTS-STARTPTS[a{i}];" for i in range(k))
        graph += "".join(f"[v{i}][a{i}]" for i in range(k)) + f"concat=n={k}:v=1:a=1[v][a]"
        probe = (read_json(ingest_dir / "probe.json") or {}).get("normalized") or {}       # written by Ingest
        size = (int(probe.get("width") or 0), int(probe.get("height") or 0))              # only picks the card's encoder

        def cut(on_gpu: bool) -> None:
            args: list[str] = []
            for fs, fe in frames:
                args += [*gpu.decode_args(on_gpu), "-ss", f"{fs / fps:.6f}", "-t", f"{(fe - fs) / fps:.6f}", "-i", str(norm)]
            run_ffmpeg(args + ["-filter_complex", graph, "-map", "[v]", "-map", "[a]",
                               "-r", str(fps), *gpu.encode_args(16, "fast", size, on_gpu),
                               "-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "192k",
                               "-movflags", "+faststart", str(out)], log=log)

        gpu.make_room(gpu.vram_mb(decode=[size] * k, encode=[size]), log)
        gpu.first("video", f"clip {n + 1} is cut out and encoded", cut, log)

        positions = [i for i, s in enumerate(segs) if s["id"] in set(clip["ids"])]
        new_segs, dur = remap_segments(segs, positions, frames, fps)                       # RM1-RM4
        write_json(child.dir / "source" / "transcript.json",
                   {"language": transcript.get("language", "en"), "duration": dur, "segments": new_segs,
                    "from_source": parent.slug, "source_frames": frames})
        child.update(slug=slug, source_name=f"{parent.state.get('source_name', parent.slug)} · clip {n + 1}",
                     source_path=str(out), status="queued", created=time.time(), steps={},
                     selected_hook=None, notes=[], parent=parent.slug, clip_index=n,
                     title=clip.get("title", ""), transcript_from="source/transcript.json",
                     clip_ids=list(clip["ids"]))
        log(f"clip {n + 1} '{clip.get('title', '')}': {len(frames)} piece(s), {dur:.1f}s raw -> {slug}")
        _link(parent, split_dir, n, slug)
    except BaseException:
        shutil.rmtree(child.dir, ignore_errors=True)      # no half-made project is left behind (R6)
        raise
    return slug


def link_files(folder: Path, names: list[str], dest: Path) -> bool:
    """Give `dest` the files `names` of `folder` as hard links (the same bytes on disk under a
    second name: no copy, and deleting either project leaves the other's files alone).
    True when all are there; False when the disk cannot link (another drive, a filesystem
    without links) - nothing is left half done then."""
    made: list[Path] = []
    try:
        for name in names:
            if not (dest / name).exists():
                os.link(folder / name, dest / name)
                made.append(dest / name)
        return True
    except OSError:
        for p in made:
            p.unlink(missing_ok=True)
        return False


def _make_child_360(parent: Project, split_dir: Path, ingest_dir: Path, transcript: dict, clip: dict,
                    n: int, log=print) -> str:
    """Child project #n of a 360 recording: the recording's files (linked) + the clip's pieces."""
    from . import insta360_io
    probe = read_json(ingest_dir / "probe.json") or {}
    group = parent.state.get("insta360")
    if not isinstance(group, dict) or not isinstance(probe.get("rate"), list) or probe.get("pieces") != [[0, probe.get("frames")]]:
        raise ValueError("this 360° recording has no usable Ingest result (probe.json) - re-run it from Ingest")
    rate = Fraction(int(probe["rate"][0]), int(probe["rate"][1]))
    segs = transcript["segments"]
    # the pieces on the camera's own frame grid (29.97 a second is not 30): what is cut is whole frames
    length = min(float(transcript["duration"]), float(probe["frames"] / rate))
    frames = to_frames(pad_pieces(clip["pieces"], PAD, length), float(rate))             # PD, FR
    frames = [[fs, min(fe, probe["frames"])] for fs, fe in frames if fs < probe["frames"]]
    if not frames:
        raise ValueError(f"clip {n + 1} has no footage")
    slug = _child_slug(parent, n, clip.get("title", ""))
    child = Project(slug)
    try:
        (child.dir / "source").mkdir(parents=True)
        files = insta360_io.lens_files(parent.dir, group)
        names = [f.name for f in files]
        kept = {"masters": [m for m in group.get("masters") or [] if m in names],
                "proxy": group.get("proxy") if not group.get("masters") else None, "extras": [],
                "layout": group.get("layout"), "pieces": frames,
                "rate": [rate.numerator, rate.denominator], "from": parent.slug}
        if link_files(files[0].parent, names, child.dir / "source"):
            where = child.dir / "source"
            log(f"clip {n + 1}: the recording's files are linked into the clip's project (no copy)")
        else:
            where = files[0].parent
            kept["dir"] = str(where)
            log(f"clip {n + 1}: this disk cannot link files - the clip reads them from {where} "
                "(keep the recording's project while the clip is being made)")

        positions = [i for i, s in enumerate(segs) if s["id"] in set(clip["ids"])]
        new_segs, dur = remap_segments(segs, positions, frames, float(rate))               # RM1-RM4
        write_json(child.dir / "source" / "transcript.json",
                   {"language": transcript.get("language", "en"), "duration": dur, "segments": new_segs,
                    "from_source": parent.slug, "source_frames": frames})
        child.update(slug=slug, source_name=f"{parent.state.get('source_name', parent.slug)} · clip {n + 1}",
                     source_path=str(where / names[0]), status="queued", created=time.time(), steps={},
                     selected_hook=None, notes=[], parent=parent.slug, clip_index=n,
                     title=clip.get("title", ""), transcript_from="source/transcript.json",
                     clip_ids=list(clip["ids"]), projection="dfisheye", insta360=kept)
        log(f"clip {n + 1} '{clip.get('title', '')}': {len(frames)} piece(s), {dur:.1f}s raw -> {slug} "
            "(nothing cut or encoded: the pieces are read from the camera's files when the reel is framed)")
        _link(parent, split_dir, n, slug)
    except BaseException:
        shutil.rmtree(child.dir, ignore_errors=True)      # no half-made project is left behind (R6)
        raise
    return slug


def _link(parent: Project, split_dir: Path, n: int, slug: str | None) -> None:
    """Record clip n -> child slug in split.json and the parent's state."""
    path = split_dir / "split.json"
    data = read_json(path) or {}
    if n < len(data.get("clips", [])):
        data["clips"][n]["slug"] = slug
        write_json(path, data)
    kids = dict(parent.state.get("children") or {})
    kids[str(n)] = slug
    parent.update(children=kids)


def relink_renamed(child: Project, old: str) -> None:
    """A child was renamed after Clip & Cut: point its source project at the new folder."""
    ps = child.state.get("parent")
    if not ps or not (PROJECTS / ps / "project.json").exists():
        return
    parent = Project(ps)
    n = child.state.get("clip_index")
    if n is None:
        return
    try:
        split_dir = next((parent.dir / "steps").glob("*_split"))
    except StopIteration:
        return
    _link(parent, split_dir, int(n), child.slug)
