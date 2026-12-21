"""Synthetic Insta360 recordings for the tests: there is no real .insv / .lrv on this machine.

A talking-head clip (samples/clip-ollama-vs-llamacpp.mp4) is painted onto the inside of a
sphere at a chosen yaw (app/sphere.py), ffmpeg turns that 360 picture into the two fisheye
circles a camera would record (v360 equirect -> dfisheye), and the result is written in each of
the three ways a camera may store them, under the camera's file names:

    "sbs"          VID_..._00_001.insv   one stream, the circles side by side
    "two_streams"  VID_..._00_001.insv   two streams, one per lens
    "two_files"    VID_..._00_001.insv + VID_..._10_001.insv   one lens per file (X3)
    and always     LRV_..._01_001.lrv    the 640-wide proxy (side by side)

Run by hand to look at them:  python -m tests.insta360_fixtures <folder> [yaw] [layout]
Nothing made here is kept in git (.gitignore: *.insv, *.lrv).
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
CLIP = "clip-ollama-vs-llamacpp.mp4"
FOV = 193                      # what the stitcher assumes by default (settings insta360.fisheye_fov)
STAMP = "20261220_120000"


def sample_clip() -> Path | None:
    """The talking-head clip: in samples/ of this checkout, or of the main checkout when this is a
    git worktree (samples/ is not in git)."""
    here = REPO / "samples" / CLIP
    if here.is_file():
        return here
    try:
        common = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--git-common-dir"], capture_output=True,
                                text=True, check=True).stdout.strip()
        main = (Path(common) if Path(common).is_absolute() else REPO / common).resolve().parent / "samples" / CLIP
        return main if main.is_file() else None
    except (OSError, subprocess.CalledProcessError):
        return None


def paint_map(W: int, H: int, yaw: float, pitch: float, vfov: float, w: int, h: int):
    """cv2.remap tables that paint a flat w x h picture onto a W x H equirect picture, centred on
    (yaw, pitch) and vfov degrees high; pixels the picture does not reach map to -1."""
    from app.sphere import View
    view = View.of(yaw, pitch, w, h, vfov=vfov)
    u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    yw, pt = np.radians((u / W - 0.5) * 360.0), np.radians(90.0 - v / H * 180.0)
    x, y, z = np.cos(pt) * np.sin(yw), np.sin(pt), np.cos(pt) * np.cos(yw)
    cy, sy = np.cos(np.radians(view.yaw)), np.sin(np.radians(view.yaw))
    x, z = x * cy - z * sy, x * sy + z * cy
    cp, sp = np.cos(np.radians(view.pitch)), np.sin(np.radians(view.pitch))
    y, z = y * cp - z * sp, y * sp + z * cp
    ok = z > 0.05
    zz = np.where(ok, z, 1.0)
    i, j = w / 2 + view.f * x / zz - 0.5, h / 2 - view.f * y / zz - 0.5
    ok &= (i >= 0) & (i <= w - 1) & (j >= 0) & (j <= h - 1)
    return np.where(ok, i, -1).astype(np.float32), np.where(ok, j, -1).astype(np.float32)


def make_equirect(out: Path, clip: Path, yaw: float, seconds: float = 6.0, start: float = 2.0, size: int = 1920,
                  pitch: float = 5.0, vfov: float = 60.0, listener_yaw: float | None = None, fps: int = 30,
                  pauses: tuple = ()) -> Path:
    """A 360 video (equirect, size x size/2) of a room with the clip's talker at `yaw`, with the
    clip's sound. listener_yaw: a second person there who never moves (a frozen frame).
    pauses: [(from, to)] seconds in which the talker holds still too (says nothing)."""
    import cv2
    W, H = size, size // 2
    cap = cv2.VideoCapture(str(clip))
    cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
    w, h = 270, 480
    talker = paint_map(W, H, yaw, pitch, vfov, w, h)
    still = paint_map(W, H, listener_yaw, pitch, vfov, w, h) if listener_yaw is not None else None
    # the room: a soft pattern, so that a wrong stitch or lens order shows when you look at it
    uu, vv = np.meshgrid(np.arange(W), np.arange(H))
    room = np.stack([90 + 40 * np.sin(uu / W * 2 * np.pi * 3), 100 + 30 * np.cos(vv / H * np.pi * 4),
                     110 + 0 * uu], axis=-1).astype(np.uint8)
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                           "-s", f"{W}x{H}", "-r", str(fps), "-i", "-", "-ss", str(start), "-t", str(seconds), "-i", str(clip),
                           "-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "14",
                           "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(out)], stdin=subprocess.PIPE)
    frozen = None
    held = None
    for k in range(int(seconds * fps)):
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
        frozen = frame if frozen is None else frozen
        if any(a <= k / fps < b for a, b in pauses):
            frame = held if held is not None else frame
        held = frame
        pic = room.copy()
        layers = [(talker, frame)] + ([(still, cv2.flip(frozen, 1))] if still is not None else [])
        for (mx, my), src in layers:
            warped = cv2.remap(src, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
            mask = mx >= 0
            pic[mask] = warped[mask]
        ff.stdin.write(pic.tobytes())
    cap.release()
    ff.stdin.close()
    if ff.wait() != 0:
        raise RuntimeError("ffmpeg could not write the synthetic 360 video")
    return out


def names(layout: str, seq: int = 1) -> dict:
    vid = f"VID_{STAMP}_00_{seq:03d}.insv"
    return {"masters": [vid] + ([f"VID_{STAMP}_10_{seq:03d}.insv"] if layout == "two_files" else []),
            "proxy": f"LRV_{STAMP}_01_{seq:03d}.lrv"}


def make_recording(folder: Path, equirect: Path, layout: str, seq: int = 1, size: int = 1920, proxy: bool = True,
                   audio_channels: int = 2, proxy_trim: float = 0.0) -> dict:
    """What the camera would have written for the 360 video `equirect`, in `folder`.
    audio_channels=4: a four-channel (ambisonic-like) track whose first channel is the sound.
    proxy_trim: seconds missing from the START of the proxy (to test the alignment)."""
    folder.mkdir(parents=True, exist_ok=True)
    n = names(layout, seq)
    fish = f"v360=input=equirect:output=dfisheye:h_fov={FOV}:v_fov={FOV}:w={{w}}:h={{h}}"
    audio = (["-af", "pan=4.0|c0=c0|c1=0*c0|c2=0*c0|c3=0*c0", "-c:a", "aac"] if audio_channels == 4
             else ["-c:a", "aac", "-ac", str(audio_channels)])
    enc = ["-c:v", "libx264", "-preset", "ultrafast", "-crf", "16", "-pix_fmt", "yuv420p"]
    base = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(equirect)]
    out = [str(folder / m) for m in n["masters"]]
    half = f"{fish.format(w=size, h=size // 2)},split[a][b];[a]crop=iw/2:ih:0:0[l];[b]crop=iw/2:ih:iw/2:0[r]"
    if layout == "sbs":
        cmd = base + ["-vf", fish.format(w=size, h=size // 2), *enc, *audio, "-f", "mp4", out[0]]
    elif layout == "two_streams":
        cmd = base + ["-filter_complex", "[0:v]" + half, "-map", "[l]", "-map", "[r]", "-map", "0:a", *enc, *audio,
                      "-f", "mp4", out[0]]
    elif layout == "two_files":
        cmd = base + ["-filter_complex", "[0:v]" + half, "-map", "[l]", "-map", "0:a", *enc, *audio, "-f", "mp4", out[0],
                      "-map", "[r]", "-map", "0:a", *enc, *audio, "-f", "mp4", out[1]]
    else:
        raise ValueError(layout)
    subprocess.run(cmd, check=True)
    if proxy:
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", str(proxy_trim), "-i", str(equirect),
                        "-vf", fish.format(w=640, h=320), *enc, "-c:a", "aac", "-ac", "2", "-f", "mp4",
                        str(folder / n["proxy"])], check=True)
    else:
        n["proxy"] = None
    return n


if __name__ == "__main__":
    dest = Path(sys.argv[1])
    yaw = float(sys.argv[2]) if len(sys.argv) > 2 else 200.0
    layout = sys.argv[3] if len(sys.argv) > 3 else "sbs"
    clip = sample_clip()
    if clip is None:
        raise SystemExit(f"samples/{CLIP} is missing")
    dest.mkdir(parents=True, exist_ok=True)
    eq = make_equirect(dest / "equirect-truth.mp4", clip, yaw, listener_yaw=(yaw + 150) % 360)
    print(make_recording(dest, eq, layout))
