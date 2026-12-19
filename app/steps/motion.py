"""11. Motion Graphics: animate the overlay windows, terminal inserts and captions.

Each kept overlay becomes its own transparent clip (clips/NN.mov) and the captions one clip
(clips/captions.mov), all 1080x1920 QuickTime Animation with alpha, so the Kdenlive project
still has one movable clip per overlay. Rendered with the seek-and-capture technique ported
from HyperFrames (app/motion.py, assets/motion/NOTICE): deterministic, frame-exact.
Turn it off with settings.motion.enabled = false -> the Kdenlive step uses the still PNGs and
the .ass subtitles exactly as before. If one clip fails, only that overlay falls back to its PNG.
Output: clips/*.mov, motion.json (what was rendered; read by the Kdenlive step)
"""
from __future__ import annotations

import time
import zlib

from ..core import read_json, write_json
from ..motion import Stage, captions_spec, overlay_item, window_box, window_picture
from ..motion_math import capture_box, pick_enters

DEFAULTS = {"enabled": True, "overlays": True, "captions": True}


def run(ctx) -> None:
    cfg = {**DEFAULTS, **ctx.settings.get("motion", {})}
    out = ctx.dir / "motion.json"
    if not cfg["enabled"]:
        write_json(out, {"enabled": False})
        ctx.log("motion graphics off (settings.motion.enabled = false) - Kdenlive uses still overlays")
        return
    proj, fps = ctx.project, ctx.settings["fps"]
    tl = read_json(ctx.out("assemble") / "timeline.json")
    total = max(c["out_out"] for c in tl["clips"])
    ovs = sorted(read_json(ctx.out("overlay_check") / "overlays.json")["overlays"], key=lambda o: o["start"])
    if not cfg["overlays"]:
        ovs = []
    enters = pick_enters([o["layout"] for o in ovs], seed=zlib.crc32(proj.slug.encode()) % 997)
    clips = ctx.dir / "clips"
    clips.mkdir(exist_ok=True)
    manifest: dict = {"enabled": True, "fps": fps, "overlays": {}, "captions": None}
    jobs = len(ovs) + (1 if cfg["captions"] else 0)
    t_start = time.time()

    try:
        stage_cm = Stage()
        stage = stage_cm.__enter__()
    except Exception as ex:
        # no Playwright / no Chromium / missing system libraries: the reel is still made, with
        # still overlays and .ass subtitles, exactly as with settings.motion.enabled = false
        hint = "run ./setup.sh again (it installs headless Chromium), or: .venv/bin/python -m playwright install --with-deps chromium"
        ctx.log(f"motion graphics skipped - headless Chromium could not start ({ex}). To fix: {hint}")
        write_json(out, {"enabled": False, "reason": f"headless Chromium could not start: {ex}"})
        ctx.artifact(out, "motion clips manifest")
        return
    try:
        for k, (o, enter) in enumerate(zip(ovs, enters)):
            s, e = round(o["start"] * fps), min(round(o["end"] * fps), total)
            if e - s < 2:
                continue
            ctx.status(f'animating {k + 1}/{len(ovs)}: {o["label"]} ({o.get("kind")}, {enter})')
            image = None
            if o.get("kind") != "terminal":
                pic = window_picture(proj.dir, o, ctx.dir / "bodies")
                if pic is None:      # never animate an empty window: the Kdenlive step uses the PNG
                    ctx.log(f'#{o["index"]} no usable picture - this overlay stays a still PNG')
                    continue
                image = pic.as_uri()
            item = overlay_item(o, enter, image, fps, frames=e - s)
            path = clips / f'{o["index"]:02d}.mov'
            try:
                n = stage.render({"seed": o["index"] + 1, "items": [item]}, window_box(item), path,
                                 item["duration"], fps, opaque=item["type"] == "full",
                                 progress=lambda f, k=k: ctx.progress((k + f) / jobs))
            except Exception as ex:
                ctx.log(f'#{o["index"]} animation failed ({ex}) - this overlay stays a still PNG')
                continue
            manifest["overlays"][str(o["index"])] = {"path": proj.rel(path), "frames": n, "enter": enter,
                                                     "type": item["type"]}
            ctx.log(f'#{o["index"]} {o["label"]}: {item["type"]}, {enter} in, {n} frames')
        if cfg["captions"]:
            c = read_json(ctx.out("captions") / "captions.json")
            ctx.status("animating captions")
            spec = {"seed": 1, "captions": captions_spec(c["pages"], c["sizes"], c["events"], c["y"])}
            groups = [[p["t0"], p["t1"]] for p in spec["captions"]["pages"] if p["t1"] > p["t0"]]
            box = capture_box((0, c["y"] - 210, 1080, 420), 0)
            path = clips / "captions.mov"
            try:
                n = stage.render(spec, box, path, total / fps, fps, active=groups,
                                 progress=lambda f: ctx.progress((jobs - 1 + f) / jobs))
                manifest["captions"] = {"path": proj.rel(path), "frames": n}
                ctx.log(f"captions: {len(groups)} animated groups, {n} frames")
            except Exception as ex:
                ctx.log(f"caption animation failed ({ex}) - Kdenlive uses the .ass subtitles")
    finally:
        stage_cm.__exit__(None, None, None)

    write_json(out, manifest)
    ctx.log(f"rendered {len(manifest['overlays'])}/{len(ovs)} overlay clips"
            f"{' + captions' if manifest['captions'] else ''} in {time.time() - t_start:.0f}s")
    ctx.artifact(out, "motion clips manifest")
