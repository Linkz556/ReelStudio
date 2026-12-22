"""1. Ingest: move raw footage into the project and normalise it.

Phone footage is often variable-frame-rate and rotated via metadata; every later
step assumes constant fps and upright pixels, so we transcode once here.
Outputs: source/<original>, steps/01_ingest/normalized.mp4, probe.json

Insta360 X-series footage (.insv + .lrv, app/insta360.py) is a recording of several files: all
of them are moved, and that is nearly all. The two fisheye lenses are NOT stitched into a 360
video here (that took longer than everything else together, for pixels no reel ever showed):
Ingest writes the sound (sound.m4a - all Transcribe and Find Clips need), ONE stitched still to
look at (equirect.jpg) and probe.json - projection "dfisheye", how the lenses are stored, the
frame rate and which frames of the recording this project is made of ("pieces"). The Reframe
step then reads only those frames, straight from the camera's files (app/reel360.py).
A clip of a 360 recording (Find Clips) is the same files again - hard links, no copy - with the
pieces it is made of: its Ingest cuts the clip's sound and nothing else.
Outputs (360): source/<the camera's files>, steps/01_ingest/sound.m4a, equirect.jpg, probe.json
The same camera also records with ONE lens (the same file names, an ordinary 16:9 picture):
that is seen in the picture (layout "flat") and handled exactly like any other video.
"""
import os
import shutil
from pathlib import Path

from ..core import write_json
from ..media import run_ffmpeg, video_info


def _move_in(src: Path, kept: Path) -> bool:
    """Inbox -> project (raw is never modified). True when the file is in the project.
    The move may be a copy across disks and may be interrupted, so it lands under a .part name
    and only a COMPLETE file is ever called `kept`:
      kept exists                -> done earlier
      src exists                 -> (re)do the move; a .part beside it is a broken copy
      only .part exists          -> the move finished (src is deleted last); just rename"""
    part = kept.with_name(kept.name + ".part")
    if kept.exists():
        return True
    if src.exists():
        part.unlink(missing_ok=True)
        shutil.move(str(src), part)
        os.replace(part, kept)
        return True
    if part.exists():
        os.replace(part, kept)
        return True
    return False


def run(ctx) -> None:
    st = ctx.project.state
    if not isinstance(st.get("source_path"), str) or not st["source_path"]:
        raise FileNotFoundError("this project does not say where its raw footage is (source_path in project.json)")
    src = Path(st["source_path"])
    keep_dir = ctx.project.dir / "source"
    keep_dir.mkdir(exist_ok=True)
    if isinstance(st.get("insta360"), dict):
        return _run_insta360(ctx, st, src, keep_dir)
    if st.get("projection") in ("equirect", "dfisheye"):
        # a clip made by an older ReelStudio: a stitched 360 video, which is no longer read
        raise RuntimeError("this clip was cut from a stitched 360° video by an older ReelStudio - make it again "
                           "from its recording (Find Clips): it is then read from the camera's files directly")
    kept = keep_dir / src.name
    arrives = not kept.exists() and src.exists()
    if not _move_in(src, kept):
        raise FileNotFoundError(f"raw footage not found: {src}")
    if arrives:
        ctx.log(f"moved raw footage into project: source/{src.name}")
    ctx.project.update(source_path=str(kept))
    _normalize_flat(ctx, st, kept)


def _normalize_flat(ctx, st: dict, kept: Path) -> None:
    """An ordinary (flat) video -> normalized.mp4: constant fps, upright pixels, stereo sound."""
    info = video_info(kept)
    ctx.log(f"raw: {info['width']}x{info['height']} @ {info['fps']}fps, "
            f"{info['duration']:.1f}s, rotation {info['rotation']}")
    if not info["has_audio"]:
        raise RuntimeError("footage has no audio track - nothing to transcribe")

    fps = ctx.settings["fps"]
    out = ctx.dir / "normalized.mp4"
    from .. import gpu
    size = (info["width"], info["height"])
    card_decodes = gpu.can_decode(info.get("vcodec"))                                             # EN4
    if not card_decodes:
        gpu.cpu_only("video", "the raw footage is decoded", f"the graphics card has no decoder for "
                     f"{info.get('vcodec') or 'this kind of video'} (the normalized video is still encoded on the card)", ctx.log)
    gpu.make_room(gpu.vram_mb(decode=[size] if card_decodes else [], encode=[size]), ctx.log)
    gpu.first("video", "the normalized video is decoded and encoded", lambda on_gpu: run_ffmpeg(
        [*gpu.decode_args(on_gpu and card_decodes), "-i", str(kept), "-vf", f"fps={fps},format=yuv420p",
         *gpu.encode_args(16, "fast", size, on_gpu),
         "-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "192k",
         "-movflags", "+faststart", str(out)],
        duration=info["duration"], progress=ctx.progress, log=ctx.log), ctx.log)
    norm = video_info(out)
    write_json(ctx.dir / "probe.json", {"raw": info, "normalized": norm})
    ctx.artifact(out, "normalized video")
    ctx.artifact(ctx.dir / "probe.json")


# --------------------------------------------------------------------------- Insta360 (.insv / .lrv)

def _run_insta360(ctx, st: dict, src: Path, keep_dir: Path) -> None:
    """One Insta360 recording (or a clip of one) -> its sound, one stitched still, probe.json.
    No video is written: Reframe reads the frames it needs from the camera's files."""
    from fractions import Fraction

    from .. import insta360, insta360_io, reel360

    group = st["insta360"]
    masters = [Path(n).name for n in group.get("masters") or [] if isinstance(n, str) and n]
    proxy = Path(group["proxy"]).name if isinstance(group.get("proxy"), str) and group["proxy"] else None
    extras = [Path(n).name for n in group.get("extras") or [] if isinstance(n, str) and n]
    if not masters and not proxy:
        raise FileNotFoundError("this project lists no Insta360 file (insta360.masters / proxy in project.json)")

    # 1. every file of the recording into source/, under the camera's own names (they pair the files).
    #    A clip's files are there already (links to its recording's), or stay where "dir" says.
    elsewhere = isinstance(group.get("dir"), str) and bool(group["dir"])
    for name in [] if elsewhere else masters + ([proxy] if proxy else []) + extras:
        arrives = not (keep_dir / name).exists() and (src.parent / name).exists()
        if _move_in(src.parent / name, keep_dir / name):
            if arrives:
                ctx.log(f"moved raw footage into project: source/{name}")
        elif name in masters or not masters:
            raise FileNotFoundError(f"raw footage not found: {src.parent / name}")
        else:
            ctx.log(f"{name} is gone - carrying on without it")
            proxy = None if name == proxy else proxy
    first = masters[0] if masters else proxy
    group = {**group, "masters": masters, "proxy": proxy}
    main = insta360_io.lens_files(ctx.project.dir, group)
    missing = [p.name for p in main if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"raw footage not found: {', '.join(missing)} (looked in {main[0].parent})")
    if not elsewhere:
        ctx.project.update(source_path=str(keep_dir / first))
    cfg = insta360.stitch_settings(ctx.settings)                                             # ST1

    # 2. how are the two lenses stored? Read it, never assume it.
    if not masters:
        ctx.log("only the low-resolution proxy (.lrv) is here: the reel is made from it and will look soft - "
                "drop the .insv in with it for full quality")
        ctx.decide("footage quality", "low-resolution proxy only", "the recording's .insv master is not in the Inbox, "
                   "only its .lrv", files=[proxy])
    per_file = [insta360_io.streams(p) for p in main]
    try:
        layout = insta360.classify_layout(per_file)                                          # IN5
    except ValueError as e:
        raise RuntimeError(f"{first}: {e}") from None
    if layout == insta360.FLAT:
        # one lens: an ordinary video. Its proxy (if any) stays in source/ and is not needed.
        ctx.log(f"{first} is a single-lens recording (an ordinary flat picture, not 360°) - handled like any other video")
        ctx.decide("how the two lenses are stored", "flat", "read from ffprobe: one stream that is neither two circles "
                   "side by side (2:1) nor one circle (square) - a single-lens recording", "IN5", files=[first])
        ctx.project.update(insta360={**group, "layout": layout})
        return _normalize_flat(ctx, st, main[0])
    info = video_info(main[0])
    fw, fh = insta360.fisheye_size(layout, per_file)
    rate = reel360.frame_rate(per_file[0]) or Fraction(round(info["fps"] * 1000), 1000)
    lengths = [video_info(p)["duration"] for p in main]
    frames = min(reel360.frame_count(s, rate, d) for s, d in zip(per_file, lengths))
    if frames < 1:
        raise RuntimeError(f"{first} holds no video frames")
    words = {"sbs": "one stream, the two circles side by side", "two_streams": "two streams, one per lens",
             "two_files": "two files, one per lens"}[layout]
    ctx.log(f"raw: {len(main)} file(s), layout '{layout}' ({words}), fisheye {fw}x{fh} @ {float(rate):.3f}fps, "
            f"{frames} frames = {float(frames / rate):.1f}s")
    ctx.decide("how the two lenses are stored", layout, f"read from ffprobe: {words}", "IN5",
               files=[p.name for p in main], fisheye=f"{fw}x{fh}", fisheye_fov=cfg["fisheye_fov"],
               swap_lenses=cfg["swap_lenses"])

    # 3. which frames of the recording is this project? All of them - or, for a clip, its pieces.
    is_clip = group.get("pieces") is not None
    try:
        pieces = reel360.normal([[fs, min(fe, frames)] for fs, fe in group["pieces"]]) if is_clip else [[0, frames]]
    except (ValueError, TypeError) as e:
        raise RuntimeError(f"this clip's pieces (insta360.pieces in project.json) cannot be used: {e}") from None
    total = reel360.clip_frames(pieces)                                                        # PT1
    if is_clip:
        ctx.log(f"a clip of {group.get('from') or 'a recording'}: {len(pieces)} piece(s), {total} frames = "
                f"{float(total / rate):.1f}s - "
                + " + ".join(f"{float(fs / rate):.2f}-{float(fe / rate):.2f}s" for fs, fe in pieces))
    ctx.progress(0.1)

    # 4. sound: from the footage itself. 4 channels = ambisonics: take W (every direction).
    with_sound = next((i for i, s in enumerate(per_file) if insta360_io.audio_channels(s)), None)
    if with_sound is None:
        raise RuntimeError("footage has no audio track - nothing to transcribe")
    channels = insta360_io.audio_channels(per_file[with_sound])
    af, said = insta360.audio_filter(channels)
    ctx.log(f"sound: {said}")
    ctx.status("taking the sound out of the recording")
    out = ctx.dir / insta360_io.SOUND
    insta360_io.sound(main[with_sound], out, pieces if is_clip else None, rate, af, ctx.log)
    ctx.progress(0.7)

    # 5. one stitched picture to look at (the middle of the clip) - the only stitching done here
    size = insta360.equirect_size(fw, fh, insta360_io.STILL_W)                                # I2
    middle = float(reel360.to_master(pieces, total // 2) / rate)
    insta360_io.still(main, layout, ctx.dir / "equirect.jpg", middle, cfg, size, ctx.log)
    ctx.progress(0.95)

    write_json(ctx.dir / "probe.json", {
        "raw": info, "projection": "dfisheye", "layout": layout, "lenses": [p.name for p in main],
        "fisheye": [fw, fh], "rate": [rate.numerator, rate.denominator], "frames": frames, "pieces": pieces,
        "duration": round(float(total / rate), 3), "audio_channels_in": channels, "sound": out.name, "stitch": cfg})
    ctx.project.update(projection="dfisheye", insta360={**group, "layout": layout})
    ctx.log(f"360°: layout {layout} · fisheye {cfg['fisheye_fov']:g}° per lens · sound in {channels} channel(s) · "
            "nothing is stitched here: Reframe reads the frames it needs from the camera's files"
            " - look at the 360° picture below: things should appear once and unbroken where the lenses meet")
    ctx.artifact(out, "sound of the recording")
    ctx.artifact(ctx.dir / "equirect.jpg", "360° picture - check the lens order and the seam")
    ctx.artifact(ctx.dir / "probe.json")
