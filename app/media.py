"""ffmpeg / ffprobe helpers."""
from __future__ import annotations

import json
import math
import re
import subprocess
from pathlib import Path
from typing import Callable

from .tools import need


def ffprobe(path: Path) -> dict:
    p = subprocess.run([need("ffprobe"), "-v", "error", "-print_format", "json",
                        "-show_format", "-show_streams", str(path)],
                       capture_output=True, text=True, errors="replace")
    if p.returncode != 0:
        why = (p.stderr or "").strip().splitlines()[-1:] or ["unknown reason"]
        raise RuntimeError(f"cannot read {Path(path).name} - is it a complete video file? (ffprobe: {why[0]})")
    try:
        return json.loads(p.stdout)
    except ValueError:
        raise RuntimeError(f"cannot read {Path(path).name} - ffprobe gave no usable answer") from None


def _number(x) -> float | None:
    """x as a finite float, else None ("N/A", None, lists, NaN ... are all things ffprobe prints)."""
    if isinstance(x, bool):
        return None
    try:
        f = float(x)
    except (TypeError, ValueError, OverflowError):
        return None
    return f if math.isfinite(f) else None


def _rate(text) -> float | None:
    """"30000/1001" -> 29.97; None for "0/0", "N/A" or anything outside 1..1000 fps."""
    if not isinstance(text, str):
        return None
    num, _, den = text.partition("/")
    n, d = _number(num), _number(den) if den else 1.0
    return n / d if n is not None and d and 1 <= n / d <= 1000 else None


def _dict(x) -> dict:
    return x if isinstance(x, dict) else {}


def video_info(path: Path) -> dict:
    """Size, rate and length of a video. ffprobe's answer is another program's output, so every
    field is checked: the result always has width, height, fps > 0 and duration >= 0, or this
    raises a RuntimeError naming the file - never a KeyError or ZeroDivisionError (R5)."""
    data = _dict(ffprobe(path))
    streams = [s for s in data.get("streams") or [] if isinstance(s, dict)] if isinstance(data.get("streams"), list) else []

    def size(s: dict) -> tuple[int, int] | None:
        w, h = _number(s.get("width")), _number(s.get("height"))
        return (int(w), int(h)) if w and h and 1 <= w <= 16384 and 1 <= h <= 16384 else None

    v = next((s for s in streams if s.get("codec_type") == "video" and size(s)), None)   # skips cover art without a size
    if not v:
        raise RuntimeError(f"{Path(path).name} has no usable video stream")
    w, h = size(v)
    rot = 0.0
    for sd in v.get("side_data_list") if isinstance(v.get("side_data_list"), list) else []:
        rot = _number(_dict(sd).get("rotation")) or rot
    rot = int(_number(_dict(v.get("tags")).get("rotate")) or rot)
    if abs(rot) in (90, 270):
        w, h = h, w
    fps = _rate(v.get("avg_frame_rate")) or _rate(v.get("r_frame_rate")) or 30.0
    duration = _number(_dict(data.get("format")).get("duration")) or _number(v.get("duration")) or 0.0
    return {"width": w, "height": h, "fps": round(fps, 3), "rotation": rot,
            "duration": max(0.0, duration),
            "has_audio": any(s.get("codec_type") == "audio" for s in streams),
            "vcodec": v.get("codec_name") if isinstance(v.get("codec_name"), str) else None,
            "aspect": round(w / h, 4)}


def sound_file(ingest_dir: Path) -> Path:
    """Where a project's sound is after Ingest: in normalized.mp4 - or, for 360 footage, which
    has no normalized video (it is never stitched as a whole), in sound.m4a."""
    video = ingest_dir / "normalized.mp4"
    return video if video.exists() else ingest_dir / "sound.m4a"


_TIME = re.compile(r"time=(\d+):(\d+):(\d+\.?\d*)")


def run_ffmpeg(args: list[str], duration: float | None = None,
               progress: Callable[[float], None] | None = None,
               log: Callable[[str], None] = print, cwd: Path | None = None, stdout=None) -> None:
    """Run ffmpeg, streaming progress from its stderr. cwd: the folder to run it in (for a
    filter that reads a file by its plain name); stdout: where its standard output goes (a
    pipe into another program, when it writes raw frames to "-").
    Inside a job the process is one the STOP button ends (app/cancel.py tracks every Popen of
    the job's thread); an ffmpeg we ended ourselves is reported as Stopped, not as a failure."""
    cmd = [need("ffmpeg"), "-y", "-hide_banner", "-loglevel", "info", *args]
    log("$ " + " ".join(cmd))
    from . import audit, cancel
    audit.tool("ffmpeg", cmd)
    proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
                            errors="replace", bufsize=1, cwd=cwd, stdout=stdout)
    tail: list[str] = []
    assert proc.stderr
    for line in proc.stderr:
        tail = (tail + [line.rstrip()])[-25:]
        m = _TIME.search(line)
        if m and duration and progress:
            t = int(m[1]) * 3600 + int(m[2]) * 60 + float(m[3])
            progress(min(t / duration, 1.0))
    if proc.wait() != 0:
        cancel.check()
        raise RuntimeError("ffmpeg failed:\n" + "\n".join(tail))
