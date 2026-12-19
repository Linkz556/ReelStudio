"""ffmpeg / ffprobe helpers."""
from __future__ import annotations

import json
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
    return json.loads(p.stdout)


def video_info(path: Path) -> dict:
    data = ffprobe(path)
    v = next((s for s in data["streams"] if s["codec_type"] == "video"), None)
    a = next((s for s in data["streams"] if s["codec_type"] == "audio"), None)
    if not v:
        raise RuntimeError(f"{path.name} has no video stream")
    w, h = int(v["width"]), int(v["height"])
    rot = 0
    for sd in v.get("side_data_list", []) or []:
        if "rotation" in sd:
            rot = int(float(sd["rotation"]))
    rot = int(v.get("tags", {}).get("rotate", rot))
    if abs(rot) in (90, 270):
        w, h = h, w
    num, _, den = v.get("avg_frame_rate", "30/1").partition("/")
    fps = float(num) / float(den or 1) if float(den or 1) else 30.0
    return {"width": w, "height": h, "fps": round(fps, 3), "rotation": rot,
            "duration": float(data["format"].get("duration", 0)),
            "has_audio": a is not None, "vcodec": v.get("codec_name"),
            "aspect": round(w / h, 4)}


_TIME = re.compile(r"time=(\d+):(\d+):(\d+\.?\d*)")


def run_ffmpeg(args: list[str], duration: float | None = None,
               progress: Callable[[float], None] | None = None,
               log: Callable[[str], None] = print) -> None:
    """Run ffmpeg, streaming progress from its stderr."""
    cmd = [need("ffmpeg"), "-y", "-hide_banner", "-loglevel", "info", *args]
    log("$ " + " ".join(cmd))
    from . import audit
    audit.tool("ffmpeg", cmd)
    proc = subprocess.Popen(cmd, stderr=subprocess.PIPE, text=True,
                            errors="replace", bufsize=1)
    tail: list[str] = []
    assert proc.stderr
    for line in proc.stderr:
        tail = (tail + [line.rstrip()])[-25:]
        m = _TIME.search(line)
        if m and duration and progress:
            t = int(m[1]) * 3600 + int(m[2]) * 60 + float(m[3])
            progress(min(t / duration, 1.0))
    if proc.wait() != 0:
        raise RuntimeError("ffmpeg failed:\n" + "\n".join(tail))
