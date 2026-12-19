"""1. Ingest: move raw footage into the project and normalise it.

Phone footage is often variable-frame-rate and rotated via metadata; every later
step assumes constant fps and upright pixels, so we transcode once here.
Outputs: source/<original>, steps/01_ingest/normalized.mp4, probe.json
"""
import os
import shutil
from pathlib import Path

from ..core import write_json
from ..media import run_ffmpeg, video_info


def run(ctx) -> None:
    st = ctx.project.state
    if not isinstance(st.get("source_path"), str) or not st["source_path"]:
        raise FileNotFoundError("this project does not say where its raw footage is (source_path in project.json)")
    src = Path(st["source_path"])
    keep_dir = ctx.project.dir / "source"
    keep_dir.mkdir(exist_ok=True)
    kept = keep_dir / src.name
    # Inbox -> project (raw is never modified). The move may be a copy across disks and may be
    # interrupted, so it lands under a .part name and only a COMPLETE file is ever called `kept`:
    #   kept exists                -> done earlier
    #   src exists                 -> (re)do the move; a .part beside it is a broken copy
    #   only .part exists          -> the move finished (src is deleted last); just rename
    part = kept.with_name(kept.name + ".part")
    if kept.exists():
        pass
    elif src.exists():
        part.unlink(missing_ok=True)
        shutil.move(str(src), part)
        os.replace(part, kept)
        ctx.log(f"moved raw footage into project: source/{src.name}")
    elif part.exists():
        os.replace(part, kept)
    else:
        raise FileNotFoundError(f"raw footage not found: {src}")
    ctx.project.update(source_path=str(kept))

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
    write_json(ctx.dir / "probe.json", {"raw": info, "normalized": norm})
    ctx.artifact(out, "normalized video")
    ctx.artifact(ctx.dir / "probe.json")
