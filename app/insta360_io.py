"""Insta360 footage: the reading and writing (thin I/O around app/insta360.py and app/reel360.py,
which hold the rules).

ffprobe says how the lenses are stored. The recording itself is never stitched: ffmpeg reads the
pieces of the camera's files that a step needs (app/reel360.py) - the sound for Transcribe, one
stitched still to look at, ~6 small frames a second for finding faces, and the 9:16 view of the
reel, cut straight out of the two fisheye pictures. Used by steps/ingest.py and steps/reframe.py.
"""
from __future__ import annotations

import subprocess
from fractions import Fraction
from pathlib import Path
from typing import Callable, Iterator, Sequence

from . import insta360, reel360
from .media import ffprobe, run_ffmpeg
from .tools import need

STILL_W = 1920           # the stitched still on the Ingest card
SOUND = "sound.m4a"      # the clip's sound, in the Ingest step's folder


def streams(path: Path) -> list[dict]:
    """ffprobe's stream list of one file (always a list of dicts)."""
    data = ffprobe(path)
    found = data.get("streams") if isinstance(data, dict) else None
    return [s for s in found if isinstance(s, dict)] if isinstance(found, list) else []


def audio_channels(stream_list: list[dict]) -> int:
    """Channels of the first audio stream, 0 when there is no sound."""
    for s in stream_list:
        if s.get("codec_type") == "audio":
            ch = s.get("channels")
            return ch if isinstance(ch, int) and not isinstance(ch, bool) and 0 < ch <= 64 else 2
    return 0


def lens_files(project_dir: Path, group: dict) -> list[Path]:
    """The file(s) that hold the two lenses of a project's recording: its masters, or its proxy
    when that is all there is. They are in the project's own source/ folder (a clip's are hard
    links to its recording's files - no copy), or in the folder the group names ("dir": the
    fallback when linking was not possible)."""
    folder = Path(group["dir"]) if isinstance(group.get("dir"), str) and group["dir"] else project_dir / "source"
    names = [Path(n).name for n in group.get("masters") or [] if isinstance(n, str) and n]
    if not names and isinstance(group.get("proxy"), str) and group["proxy"]:
        names = [Path(group["proxy"]).name]
    return [folder / n for n in names]


def sound(src: Path, out: Path, pieces: Sequence[Sequence[int]] | None, rate: Fraction, af: str,
          log: Callable[[str], None] = print) -> None:
    """The sound of a clip as stereo AAC: the whole file's (pieces None) or its pieces one after
    the other. No picture is decoded."""
    args: list[str] = []
    if pieces is None:
        args, graph = ["-i", str(src)], reel360.sound_graph(1, af)
    else:
        for start, length in reel360.seeks(pieces, rate):
            args += ["-ss", f"{start:.6f}", "-t", f"{length:.6f}", "-i", str(src)]
        graph = reel360.sound_graph(len(pieces), af)
    run_ffmpeg(args + ["-filter_complex", graph, "-map", "[a]", "-vn", "-c:a", "aac", "-ar", "48000", "-ac", "2",
                       "-b:a", "192k", "-movflags", "+faststart", str(out)], log=log)


def still(files: Sequence[Path], layout: str, out: Path, at: float, cfg: dict, size: tuple[int, int],
          log: Callable[[str], None] = print) -> None:
    """ONE frame of the recording stitched into a 360 picture (to see the lens order and the seam
    at a glance): the only stitching Ingest does."""
    graph = insta360.stitch_filter(layout, cfg["fisheye_fov"], cfg["yaw"], cfg["pitch"], cfg["roll"],
                                   cfg["swap_lenses"], size)                                    # I1
    args: list[str] = []
    for f in files:
        args += reel360.decode_args(f, max(0.0, at))
    run_ffmpeg(args + ["-filter_complex", graph, "-map", "[v]", "-frames:v", "1", "-q:v", "3", "-update", "1", str(out)],
               log=log)


def analysis_frames(files: Sequence[Path], layout: str, pieces: Sequence[Sequence[int]], rate: Fraction, swap: bool,
                    every: int, side: int) -> Iterator:
    """Every `every`-th frame of the clip as a BGR picture of the two fisheye circles side by side
    (2*side x side), straight from the camera's files: frames are dropped right after decoding,
    and nothing is written to disk."""
    import numpy as np

    from . import audit
    cmd = [need("ffmpeg"), "-v", "error", "-nostdin", *reel360.lens_inputs(files, layout, pieces, rate),
           "-filter_complex", reel360.analysis_graph(layout, len(pieces), swap, every, side), "-map", "[v]",
           "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    audit.tool("ffmpeg", cmd, purpose="read ~6 small frames a second of the clip's pieces (to look for faces)")
    size = 2 * side * side * 3
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        while True:
            raw = proc.stdout.read(size)
            if len(raw) < size:
                break
            yield np.frombuffer(raw, np.uint8).reshape(side, 2 * side, 3)
        err = proc.stderr.read().decode(errors="replace").strip()
        if proc.wait() != 0:
            raise RuntimeError("ffmpeg failed while reading the camera's files:\n" + "\n".join(err.splitlines()[-10:]))
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        proc.stdout.close()
        proc.stderr.close()


def render(files: Sequence[Path], layout: str, pieces: Sequence[Sequence[int]], rate: Fraction, cfg: dict,
           first: dict[str, str], script: str | None, sound_file: Path, out: Path, size: tuple[int, int], fps: float,
           folder: Path, duration: float | None = None, progress: Callable[[float], None] | None = None,
           log: Callable[[str], None] = print) -> None:
    """The reel's picture: the flat view of the clip's pieces, straight from the two fisheye
    pictures (reel360.render_graph), with the clip's sound copied in. script: the sendcmd file in
    `folder` that steers the view (ffmpeg runs there, so its name needs no escaping)."""
    graph = reel360.render_graph(layout, len(pieces), cfg["swap_lenses"], fps, cfg["fisheye_fov"], first,
                                 size[0], size[1], script)
    inputs = reel360.lens_inputs(files, layout, pieces, rate)
    sound_at = inputs.count("-i")
    run_ffmpeg([*inputs, "-i", str(sound_file), "-filter_complex", graph, "-map", "[v]", "-map", f"{sound_at}:a:0",
                *reel360.encode_args(), "-c:a", "copy", "-shortest", "-movflags", "+faststart", str(out)],
               duration=duration, progress=progress, log=log, cwd=folder)
