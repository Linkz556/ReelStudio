"""1. Ingest: move raw footage into the project and normalise it.

Phone footage is often variable-frame-rate and rotated via metadata; every later
step assumes constant fps and upright pixels, so we transcode once here.
Outputs: source/<original>, steps/01_ingest/normalized.mp4, probe.json

Insta360 X-series footage (.insv + .lrv, app/insta360.py) is a recording of several files: all
of them are moved, the two fisheye lenses are stitched into ONE 360 picture ("equirect") at
full resolution (normalized.mp4), and a small copy to look for faces on is made from the
camera's low-resolution proxy (analysis.mp4). probe.json then says projection: "equirect", and
the Reframe step cuts the 9:16 view out of the sphere.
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
    run_ffmpeg(["-i", str(kept), "-vf", f"fps={fps},format=yuv420p",
                "-c:v", "libx264", "-preset", "fast", "-crf", "16",
                "-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "192k",
                "-movflags", "+faststart", str(out)],
               duration=info["duration"], progress=ctx.progress, log=ctx.log)
    norm = video_info(out)
    probe = {"raw": info, "normalized": norm}
    if st.get("projection") == "equirect":
        # a clip cut from a stitched 360 video (Clip & Cut): already one 360 picture, so it only
        # needs the small copy to look for faces on
        from .. import insta360_io
        probe["projection"] = "equirect"
        if norm["width"] > insta360_io.ANALYSIS_W:
            insta360_io.downscale(out, ctx.dir / "analysis.mp4", insta360_io.ANALYSIS_W, ctx.log)
            ctx.artifact(ctx.dir / "analysis.mp4", "small 360° copy (faces are looked for on this)")
        ctx.log("360° footage (a clip of a stitched recording): Reframe follows the talker round the sphere")
    write_json(ctx.dir / "probe.json", probe)
    ctx.artifact(out, "normalized video")
    ctx.artifact(ctx.dir / "probe.json")


# --------------------------------------------------------------------------- Insta360 (.insv / .lrv)

def _run_insta360(ctx, st: dict, src: Path, keep_dir: Path) -> None:
    """One Insta360 recording -> normalized.mp4 (equirect, full size) + analysis.mp4 (small)."""
    from .. import insta360, insta360_io

    group = st["insta360"]
    masters = [Path(n).name for n in group.get("masters") or [] if isinstance(n, str) and n]
    proxy = Path(group["proxy"]).name if isinstance(group.get("proxy"), str) and group["proxy"] else None
    extras = [Path(n).name for n in group.get("extras") or [] if isinstance(n, str) and n]
    if not masters and not proxy:
        raise FileNotFoundError("this project lists no Insta360 file (insta360.masters / proxy in project.json)")

    # 1. every file of the recording into source/, under the camera's own names (they pair the files)
    for name in masters + ([proxy] if proxy else []) + extras:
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
    ctx.project.update(source_path=str(keep_dir / first))
    cfg = insta360.stitch_settings(ctx.settings)                                             # ST1
    fps = ctx.settings["fps"]

    # 2. how are the two lenses stored? Read it, never assume it.
    main = [keep_dir / m for m in masters] if masters else [keep_dir / proxy]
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
        ctx.project.update(insta360={**group, "masters": masters, "proxy": proxy, "layout": layout})
        return _normalize_flat(ctx, st, main[0])
    info = video_info(main[0])
    fw, fh = insta360.fisheye_size(layout, per_file)
    size = insta360.equirect_size(fw, fh, cfg["max_width"])                                  # I2
    words = {"sbs": "one stream, the two circles side by side", "two_streams": "two streams, one per lens",
             "two_files": "two files, one per lens"}[layout]
    ctx.log(f"raw: {len(main)} file(s), layout '{layout}' ({words}), fisheye {fw}x{fh} @ {info['fps']}fps, "
            f"{info['duration']:.1f}s -> 360° picture {size[0]}x{size[1]}")
    ctx.decide("how the two lenses are stored", layout, f"read from ffprobe: {words}", "IN5",
               files=[p.name for p in main], fisheye=f"{fw}x{fh}", equirect=f"{size[0]}x{size[1]}",
               fisheye_fov=cfg["fisheye_fov"], swap_lenses=cfg["swap_lenses"])

    # 3. sound: from the footage itself. 4 channels = ambisonics: take W (every direction).
    with_sound = next((i for i, s in enumerate(per_file) if insta360_io.audio_channels(s)), None)
    if with_sound is None:
        raise RuntimeError("footage has no audio track - nothing to transcribe")
    channels = insta360_io.audio_channels(per_file[with_sound])
    af, said = insta360.audio_filter(channels)
    ctx.log(f"sound: {said}")

    # 4. what will faces be looked for on? The camera's proxy when it is good enough (ST1 "analysis")
    analysis, offset, source = ctx.dir / "analysis.mp4", 0.0, "the master"
    analysis.unlink(missing_ok=True)
    p_layout = p_streams = None
    if masters and proxy:
        try:
            p_streams = [insta360_io.streams(keep_dir / proxy)]
            p_layout = insta360.classify_layout(p_streams)
            pw = insta360.equirect_size(*insta360.fisheye_size(p_layout, p_streams), cfg["max_width"])[0] \
                if p_layout != insta360.FLAT else None
        except Exception as e:                       # the proxy is a convenience: never fail the step over it
            ctx.log(f"proxy {proxy} could not be read ({type(e).__name__}) - looking for faces on the master instead")
            pw = None
        use = insta360.analyse_on(cfg["analysis"], pw, insta360_io.ANALYSIS_W)
        if use == "master" and pw is not None:
            ctx.log(f"the proxy is only {pw} wide as a 360° picture (faces are looked for at {insta360_io.ANALYSIS_W}): "
                    "using a small copy of the master instead" if cfg["analysis"] == "auto" else
                    "settings insta360.analysis = master: faces are looked for on a small copy of the master")
        if use == "master":
            p_layout = None
    small = analysis if p_layout is None and size[0] > insta360_io.ANALYSIS_W else None

    # 5. stitch at full size: the 9:16 view only shows about a sixth of the width
    out = ctx.dir / "normalized.mp4"
    ctx.status("stitching the two lenses into one 360° picture")
    insta360_io.stitch(main, layout, out, size, fps, cfg, (with_sound, af), duration=info["duration"], small=small,
                       progress=lambda f: ctx.progress(0.8 * f), log=ctx.log)
    norm = video_info(out)

    # 6. ... or stitch the proxy for it, when it matches the master's timeline
    if p_layout is not None:
        try:
            p_len = video_info(keep_dir / proxy)["duration"]
            measured = None
            if abs(p_len - info["duration"]) > 0.5:
                measured = insta360_io.proxy_offset(main[with_sound], keep_dir / proxy,
                                                    abs(p_len - info["duration"]) + 0.5)
            use, shift = insta360.proxy_plan(info["duration"], p_len, measured)
            if use == "proxy":
                ctx.status("stitching the proxy (for finding faces)")
                insta360_io.stitch([keep_dir / proxy], p_layout, analysis, (insta360_io.ANALYSIS_W, insta360_io.ANALYSIS_W // 2),
                                   fps, cfg, None, shift=shift, crf=18, log=ctx.log)
                offset, source = shift, f"the proxy {proxy}"
                if shift:
                    ctx.log(f"proxy is {p_len:.2f}s, master {info['duration']:.2f}s: aligned by sound, "
                            f"proxy shifted {shift:+.3f}s")
            else:
                ctx.log(f"proxy is {p_len:.2f}s but the master {info['duration']:.2f}s and their sound does not "
                        "line up - looking for faces on a downscale of the master instead")
        except Exception as e:                       # the proxy is a convenience: never fail the step over it
            ctx.log(f"proxy {proxy} could not be used ({type(e).__name__}: {str(e).splitlines()[-1] if str(e) else ''}) "
                    "- looking for faces on a downscale of the master instead")
            analysis.unlink(missing_ok=True)
            offset, source = 0.0, "the master"
    if not analysis.exists() and norm["width"] > insta360_io.ANALYSIS_W:
        insta360_io.downscale(out, analysis, insta360_io.ANALYSIS_W, ctx.log)
    ctx.progress(0.95)

    insta360_io.still(out, ctx.dir / "equirect.jpg", norm["duration"] / 2, ctx.log)
    write_json(ctx.dir / "probe.json", {
        "raw": info, "normalized": norm, "projection": "equirect", "layout": layout,
        "audio_channels_in": channels, "proxy_offset": round(offset, 3), "analysis_from": source,
        "fisheye": [fw, fh], "stitch": cfg})
    ctx.project.update(projection="equirect", insta360={**group, "masters": masters, "proxy": proxy, "layout": layout})
    ctx.log(f"360°: layout {layout} · fisheye {cfg['fisheye_fov']:g}° per lens · sound in {channels} channel(s) · faces are "
            f"looked for on {source}" + (f" (shifted {offset:+.2f}s)" if offset else "")
            + " - look at the 360° picture below: things should appear once and unbroken where the lenses meet")
    ctx.artifact(out, "normalized video (360°)")
    if analysis.exists():
        ctx.artifact(analysis, "small 360° copy (faces are looked for on this)")
    ctx.artifact(ctx.dir / "equirect.jpg", "360° picture - check the lens order and the seam")
    ctx.artifact(ctx.dir / "probe.json")
