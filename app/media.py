"""ffmpeg / ffprobe helpers."""
from __future__ import annotations

import json
import math
import re
import subprocess
from pathlib import Path
from typing import Callable, Iterator, Sequence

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
    from . import audit, cancel, gpu
    audit.tool("ffmpeg", cmd)
    proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
                            errors="replace", bufsize=1, cwd=cwd, stdout=stdout)
    tail: list[str] = []
    assert proc.stderr
    for line in proc.stderr:
        tail = (tail + [line.rstrip()])[-25:]
        gpu.decoder_warning(tail, log)            # a stream the card could not decode: ffmpeg goes on, on the CPU
        gpu.breathe(hold=proc)                    # interactive wins: ffmpeg sleeps while somebody else is answered
        m = _TIME.search(line)
        if m and duration and progress:
            t = int(m[1]) * 3600 + int(m[2]) * 60 + float(m[3])
            progress(min(t / duration, 1.0))
    if proc.wait() != 0:
        cancel.check()
        raise RuntimeError("ffmpeg failed:\n" + "\n".join(tail))


def pick_filter(every: int = 1, numbers: Sequence[int] | None = None) -> str | None:
    """The ffmpeg `select` expression that keeps every `every`-th frame (counted from the first),
    or exactly the frames `numbers` (0 = the first; given in any order, each kept once). None:
    keep them all."""
    if numbers is not None:
        return "select='" + "+".join(f"eq(n\\,{n})" for n in sorted({max(0, int(n)) for n in numbers})) + "'" if numbers else "select=0"
    return None if every <= 1 else f"select='not(mod(n\\,{int(every)}))'"


def frames(src: Path, size: tuple[int, int], on_gpu: bool, every: int = 1, purpose: str = "read the video's frames",
           numbers: Sequence[int] | None = None) -> Iterator:
    """The frames of a video (every `every`-th one, counted from the first - or just the frames
    `numbers`, in rising order) as BGR pictures of `size` (width, height - the video's own size),
    in order, decoded by ffmpeg - on the graphics card when on_gpu (NVDEC; the frames come back
    into memory for the caller). Nothing is written to disk. Raises RuntimeError when ffmpeg fails."""
    import numpy as np

    from . import audit, cancel, gpu
    w, h = int(size[0]), int(size[1])
    # The card hands its pictures back with the two colour planes woven together (NV12), and
    # ffmpeg turns that into BGR with slightly different rounding than the CPU decoder's layout.
    # Unweaving first (format=yuv420p loses nothing) makes the two give the same pixels.
    chain = [f for f in (pick_filter(every, numbers), "format=yuv420p" if on_gpu else None) if f]
    pick = ["-vf", ",".join(chain)] if chain else []
    cmd = [need("ffmpeg"), "-v", "error", "-nostdin", *gpu.decode_args(on_gpu), "-i", str(src), "-map", "0:v:0", *pick,
           "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    audit.tool("ffmpeg", cmd, purpose=purpose)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    n = w * h * 3
    try:
        while True:
            raw = proc.stdout.read(n)
            if len(raw) < n:
                break
            yield np.frombuffer(raw, np.uint8).reshape(h, w, 3)
        err = proc.stderr.read().decode(errors="replace").strip().splitlines()
        if proc.wait() != 0:
            cancel.check()
            raise RuntimeError("ffmpeg failed while reading " + Path(src).name + ":\n" + "\n".join(err[-10:]))
        for i in range(len(err)):
            gpu.decoder_warning(err[:i + 1])
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        proc.stdout.close()
        proc.stderr.close()
