"""11. Render the .kdenlive project with melt -> Projects/<slug>/render/<slug>.mp4"""
import os
import re
import subprocess

from ..core import read_json
from ..tools import SPLIT_PLUGIN, MissingTool, install_hint, melt_missing_plugins, need

PCT = re.compile(r"percentage:\s*(\d+)")


def run(ctx) -> None:
    proj = ctx.project
    kd = proj.dir / f"{proj.slug}.kdenlive"
    out_dir = proj.dir / "render"
    out_dir.mkdir(exist_ok=True)
    out = out_dir / f"{proj.slug}.mp4"
    melt = need("melt")
    # a split moves the speaker with qtblend: without it the panel would sit on the face
    uses_split = '"mlt_service">qtblend<' in kd.read_text(encoding="utf-8", errors="replace")
    lacking = melt_missing_plugins(melt, (SPLIT_PLUGIN,) if uses_split else ())
    if lacking:
        raise MissingTool("melt cannot render this project: it lacks " + ", ".join(lacking)
                          + ". The video would come out black behind the captions. Install it with:  "
                          + install_hint("melt") + "  then RE-RUN FROM HERE")
    from .. import audit, gpu
    tl = read_json(ctx.out("assemble") / "timeline.json")
    size = (int(tl.get("width") or 1080), int(tl.get("height") or 1920))

    def render(on_gpu: bool) -> None:
        """One melt run. The reel is encoded by the graphics card (NVENC) and the clips it is made
        of are decoded there (melt's MLT_AVFORMAT_HWACCEL; a clip the card cannot decode is
        decoded by the CPU, melt's own rule) - or, on_gpu False, everything as it always was."""
        cmd = [melt, str(kd), "-progress", "-consumer", f"avformat:{out}",
               *gpu.melt_args(19, "medium", size, on_gpu, gop=60),
               "acodec=aac", "ab=192k", "ar=48000", "channels=2", "movflags=+faststart",
               "real_time=-4"]
        env = {**os.environ, "MLT_AVFORMAT_HWACCEL": "cuda"} if on_gpu else None
        ctx.log("$ " + ("MLT_AVFORMAT_HWACCEL=cuda " if on_gpu else "") + " ".join(cmd))
        audit.tool("melt", cmd, purpose="render the Kdenlive project to the final mp4")
        if out.exists():
            out.unlink()
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             errors="replace", bufsize=1, env=env)
        tail, buf, ignored = [], "", None
        assert p.stdout
        while True:
            ch = p.stdout.read(256)
            if not ch:
                break
            buf += ch
            gpu.breathe(hold=p)                       # interactive wins: melt sleeps while somebody else is answered
            parts = re.split(r"[\r\n]", buf)
            buf = parts.pop()
            for line in parts:
                m = PCT.search(line)
                if m:
                    ctx.progress(int(m[1]) / 100)
                elif line.strip():
                    tail = (tail + [line.strip()])[-20:]
                    gpu.decoder_warning(tail, ctx.log)
                    if "unrecognised - ignoring" in line:
                        ignored = line.strip()
        if p.wait() != 0 or not out.exists() or out.stat().st_size < 10_000:
            raise RuntimeError("melt render failed:\n" + "\n".join(tail))
        if on_gpu and ignored:
            # a melt that does not know the card's encoder goes on with one of its own choosing,
            # at its own quality, and says so in one line: that is not the reel that was asked for
            raise RuntimeError("melt does not know the graphics card's encoder: " + ignored)

    # melt keeps several decoders of the reframed video open at once: measured 1054 MB in all for
    # a 1080x1920 reel (404 of it the encoder) - what seven decoders and one encoder come to.
    # With 1506 MB free its decoders did not all open (the CPU decoded, with the warning); with
    # 1574 MB they did. The estimate asks for 1631: beside the loaded model the server is
    # usually emptied first and the model put back after the step (4 s).
    gpu.make_room(gpu.vram_mb(decode=[size] * 7, encode=[size]), ctx.log)
    gpu.first("video", "the reel is encoded", render, ctx.log)
    dur = tl["duration"]
    ctx.log(f"rendered {out.name} ({out.stat().st_size / 1e6:.1f} MB, {dur:.1f}s)")
    ctx.artifact(out, "rendered reel")
