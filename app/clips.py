"""Make one child project per topic clip of a long "source" video (thin I/O around split_math).

A child is an ordinary ReelStudio project whose raw footage is the clip's pieces stitched
frame-exactly from the source's normalized video, and whose transcript is the source's
transcript re-timed onto that stitched clip (no second WhisperX run). It then runs the
normal pipeline from Ingest. The source project keeps the list (steps/NN_split/split.json).
"""
from __future__ import annotations

import shutil
import time
from pathlib import Path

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
        args: list[str] = []
        for fs, fe in frames:
            args += ["-ss", f"{fs / fps:.6f}", "-t", f"{(fe - fs) / fps:.6f}", "-i", str(norm)]
        k = len(frames)
        graph = "".join(f"[{i}:v:0]setpts=PTS-STARTPTS[v{i}];[{i}:a:0]asetpts=PTS-STARTPTS[a{i}];" for i in range(k))
        graph += "".join(f"[v{i}][a{i}]" for i in range(k)) + f"concat=n={k}:v=1:a=1[v][a]"
        run_ffmpeg(args + ["-filter_complex", graph, "-map", "[v]", "-map", "[a]",
                           "-r", str(fps), "-c:v", "libx264", "-preset", "fast", "-crf", "16",
                           "-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "192k",
                           "-movflags", "+faststart", str(out)], log=log)

        positions = [i for i, s in enumerate(segs) if s["id"] in set(clip["ids"])]
        new_segs, dur = remap_segments(segs, positions, frames, fps)                       # RM1-RM4
        write_json(child.dir / "source" / "transcript.json",
                   {"language": transcript.get("language", "en"), "duration": dur, "segments": new_segs,
                    "from_source": parent.slug, "source_frames": frames})
        child.update(slug=slug, source_name=f"{parent.state.get('source_name', parent.slug)} · clip {n + 1}",
                     source_path=str(out), status="queued", created=time.time(), steps={},
                     selected_hook=None, notes=[], parent=parent.slug, clip_index=n,
                     title=clip.get("title", ""), transcript_from="source/transcript.json",
                     clip_ids=list(clip["ids"]),
                     # a clip of a stitched 360 recording is 360 footage itself: its Reframe step
                     # must cut the 9:16 view out of the sphere too, not crop the 2:1 picture
                     **({"projection": "equirect"} if parent.state.get("projection") == "equirect" else {}))
        log(f"clip {n + 1} '{clip.get('title', '')}': {len(frames)} piece(s), {dur:.1f}s raw -> {slug}")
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
