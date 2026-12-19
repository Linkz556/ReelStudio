"""11. Render the .kdenlive project with melt -> Projects/<slug>/render/<slug>.mp4"""
import re
import subprocess

from ..core import read_json
from ..tools import MissingTool, install_hint, melt_missing_plugins, need

PCT = re.compile(r"percentage:\s*(\d+)")


def run(ctx) -> None:
    proj = ctx.project
    kd = proj.dir / f"{proj.slug}.kdenlive"
    out_dir = proj.dir / "render"
    out_dir.mkdir(exist_ok=True)
    out = out_dir / f"{proj.slug}.mp4"
    melt = need("melt")
    lacking = melt_missing_plugins(melt)
    if lacking:
        raise MissingTool("melt cannot render this project: it lacks " + ", ".join(lacking)
                          + ". The video would come out black behind the captions. Install it with:  "
                          + install_hint("melt") + "  then RE-RUN FROM HERE")
    cmd = [melt, str(kd), "-progress", "-consumer", f"avformat:{out}",
           "vcodec=libx264", "preset=medium", "crf=19", "pix_fmt=yuv420p", "g=60",
           "acodec=aac", "ab=192k", "ar=48000", "channels=2", "movflags=+faststart",
           "real_time=-4"]
    ctx.log("$ " + " ".join(cmd))
    from .. import audit
    audit.tool("melt", cmd, purpose="render the Kdenlive project to the final mp4")
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         errors="replace", bufsize=1)
    tail, buf = [], ""
    assert p.stdout
    while True:
        ch = p.stdout.read(256)
        if not ch:
            break
        buf += ch
        parts = re.split(r"[\r\n]", buf)
        buf = parts.pop()
        for line in parts:
            m = PCT.search(line)
            if m:
                ctx.progress(int(m[1]) / 100)
            elif line.strip():
                tail = (tail + [line.strip()])[-20:]
    if p.wait() != 0 or not out.exists() or out.stat().st_size < 10_000:
        raise RuntimeError("melt render failed:\n" + "\n".join(tail))
    dur = read_json(ctx.out("assemble") / "timeline.json")["duration"]
    ctx.log(f"rendered {out.name} ({out.stat().st_size / 1e6:.1f} MB, {dur:.1f}s)")
    ctx.artifact(out, "rendered reel")
