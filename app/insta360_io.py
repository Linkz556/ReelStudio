"""Insta360 footage: the reading and writing (thin I/O around app/insta360.py, which holds the rules).

ffprobe says how the lenses are stored, ffmpeg's v360 filter stitches the two fisheye circles
into one 360 picture ("equirect": 2:1, the whole sphere), and the sound of master and proxy is
compared when their lengths differ. Used by steps/ingest.py.
"""
from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Callable

from . import insta360
from .media import ffprobe, run_ffmpeg
from .tools import need

ANALYSIS_W = 1920        # faces are looked for on a 1920x960 copy: fast, and enough for a face 3 m away
SR = 16000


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


def read_audio(path: Path, seconds: float = 180.0):
    """The first `seconds` of a file's sound as mono float32 at 16 kHz (empty when it has none)."""
    import numpy as np
    p = subprocess.run([need("ffmpeg"), "-v", "error", "-t", str(seconds), "-i", str(path), "-vn", "-ac", "1",
                        "-ar", str(SR), "-f", "f32le", "-"], capture_output=True)
    return np.frombuffer(p.stdout if p.returncode == 0 else b"", np.float32).copy()


def proxy_offset(master: Path, proxy: Path, max_seconds: float) -> float | None:
    """Seconds the proxy plays later than the master (I3: best_offset on their sound), or None
    when one of them has no sound to compare."""
    a, b = read_audio(master), read_audio(proxy)
    if a.size < SR or b.size < SR:
        return None
    return insta360.best_offset(a, b, int(max_seconds * SR)) / SR


def stitch(inputs: list[Path], layout: str, out: Path, size: tuple[int, int], fps: float, cfg: dict,
           audio: tuple[int, str] | None, duration: float | None = None, shift: float = 0.0, crf: int = 16,
           small: Path | None = None, progress: Callable[[float], None] | None = None,
           log: Callable[[str], None] = print) -> None:
    """Dual-fisheye file(s) -> one equirect video `out` of `size`, constant `fps`.
    audio: (index of the input that carries the sound, its -af filter) or None for a silent file.
    shift: seconds this footage plays LATER than the timeline it must match (the proxy against
    its master): > 0 skips that much of its start, < 0 holds its first frame that long.
    small: also write a silent ANALYSIS_W-wide copy there, in the same pass (to look for faces on)."""
    graph = insta360.stitch_filter(layout, cfg["fisheye_fov"], cfg["yaw"], cfg["pitch"], cfg["roll"],
                                   cfg["swap_lenses"], size, fps)                                    # I1
    if shift < 0:
        graph = graph[:-3] + f",tpad=start_mode=clone:start_duration={-shift:.3f}[v]"
    args: list[str] = []
    for p in inputs:
        args += (["-ss", f"{shift:.3f}"] if shift > 0 else []) + ["-i", str(p)]
    if small is not None:
        graph = graph[:-3] + f",split[v][s0];[s0]scale={ANALYSIS_W}:{ANALYSIS_W // 2}:flags=area[s]"
    args += ["-filter_complex", graph, "-map", "[v]"]
    if audio is not None:
        args += ["-map", f"{audio[0]}:a:0", "-af", audio[1], "-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "192k"]
    else:
        args += ["-an"]
    args += ["-c:v", "libx264", "-preset", "fast", "-crf", str(crf), "-movflags", "+faststart", str(out)]
    if small is not None:
        args += ["-map", "[s]", "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-movflags", "+faststart", str(small)]
    run_ffmpeg(args, duration=duration, progress=progress, log=log)


def downscale(src: Path, out: Path, width: int, log: Callable[[str], None] = print) -> None:
    """A smaller, silent copy of an equirect video (2:1 kept) to look for faces on."""
    run_ffmpeg(["-i", str(src), "-vf", f"scale={width}:{width // 2}:flags=area,format=yuv420p", "-an",
                "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-movflags", "+faststart", str(out)], log=log)


def still(src: Path, out: Path, at: float, log: Callable[[str], None] = print) -> None:
    """One frame of the stitched video as a picture (to see the lens order and the seam at a glance)."""
    run_ffmpeg(["-ss", f"{max(0.0, at):.2f}", "-i", str(src), "-frames:v", "1", "-vf", "scale=1920:-2",
                "-q:v", "3", str(out)], log=log)
