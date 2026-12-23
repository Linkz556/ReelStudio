"""Seek-and-capture renderer for animated overlays and captions (thin I/O around motion_math).

Technique ported from HyperFrames (Apache-2.0, assets/motion/NOTICE): assets/motion/stage.html
holds one paused GSAP timeline; for every frame k we call window.__rs.seek(k / fps) and take a
transparent screenshot of just the region that can change (capture_box), then ffmpeg pads it
back onto the 1080x1920 canvas and writes QuickTime Animation (qtrle) - lossless RGBA that
melt/Kdenlive composite pixel-exactly (ProRes 4444 shifted colours in testing).

Every output clip is full-frame and transparent, exactly like the old PNG layers, so the
Kdenlive project keeps one clip per overlay that you can move, trim or delete.
"""
from __future__ import annotations

import io
import subprocess
from pathlib import Path
from typing import Callable, Sequence

from PIL import Image

from .core import ASSETS
from .motion_math import (H, TITLE_H, W, active_frames, capture_box, caption_groups, check_times, envelope,
                          fit_title, frame_count, pick_enters, term_cols, term_font, type_schedule, wrap_line)

STAGE = ASSETS / "motion" / "stage.html"
MARGIN = 90          # px around a window: drop shadow, pop-in overshoot, glitch ghosts
TERM_PAD = 26        # must match .rs-win.term .body padding in motion.css


# --------------------------------------------------------------------------- specs (pure)

def overlay_rect(o: dict) -> list[int]:
    """The window an overlay is drawn in: the split panel's for a split, else its own rect."""
    if o.get("layout") == "split":
        from .graphics import split_rect
        return list(split_rect())
    return list(o.get("rect") or [0, 0, W, H])


def overlay_item(o: dict, enter_style: str, image_url: str | None, fps: int,
                 frames: int | None = None) -> dict:
    """Spec for one overlay clip (window | full | terminal | checklist), times in clip seconds.
    `frames` = the clip's exact length on the Kdenlive timeline (default: its duration rounded).
    A split (layout "split") is the same window drawn as the full-width panel: item["split"] is
    set, the panel itself neither enters nor leaves (it is opaque on its first and its last
    frame - only its content animates in), so nothing black shows behind it (SP2)."""
    dur = (frames if frames is not None else frame_count(o["end"] - o["start"], fps)) / fps
    e_in, e_out = envelope(dur, enter=0.45 if enter_style == "glitch" else 0.35)
    split = o.get("layout") == "split"
    if split:
        e_out = 0.0
    rect = overlay_rect(o)
    title_px, title_lines = fit_title(o.get("label", ""), rect[2])      # FT1-FT6: never cut off
    item = {"duration": dur, "enter": enter_style, "enter_d": e_in, "exit_d": e_out,
            "label": "\n".join(title_lines), "title_px": title_px, "rect": rect, "split": split}
    spec = o.get("spec") if isinstance(o.get("spec"), dict) else {}
    if o.get("kind") == "terminal":
        item.update(terminal_lines(o.get("lines") or [], item["rect"], e_in, dur - e_out))
        item["type"] = "terminal"
    elif spec.get("type") == "checklist" and o.get("layout") != "full" and spec.get("items"):
        from .graphics import CHECK_PTS, checklist_layout
        _, _, bw, bh = body_box(rect)
        lay = checklist_layout(spec, bw, bh)
        # checks start once the window has landed; the last one is done >= 0.5 s before the exit
        times = check_times(len(lay["rows"]), e_in + 0.2, max(e_in + 0.2, dur - e_out - 0.5))
        item.update(type="checklist", checklist=lay, checks=[list(t) for t in times],
                    check_pts=[list(p) for p in CHECK_PTS], image=image_url)
    elif o.get("layout") == "full":    # opaque cutaway: ends on a hard cut (rendered as JPEG frames)
        # a full-screen diagram (FS2) is a finished 1080x1920 picture with its own title bar:
        # shown plain - no tag over it, and only a slight push so its text is never cropped
        item.update(type="full", image=image_url, rect=[0, 0, W, H], exit_d=0.0, plain=bool(spec))
    else:
        item.update(type="window", image=image_url)
    return item


def terminal_lines(lines: Sequence[dict], rect: Sequence[int], start: float, end: float) -> dict:
    """Font size, pre-wrapped text and typing schedule for a terminal window (the font and the
    columns come from the body's width, exactly as graphics.terminal_body draws the still)."""
    from .graphics import BORDER
    w = rect[2] - 2 * BORDER
    font_px = term_font(w, TERM_PAD)                                      # >= 32 px (TX1)
    cols = term_cols(w, font_px, TERM_PAD)
    clean = []
    for ln in lines:
        kind = "cmd" if ln.get("kind", "cmd") == "cmd" else "out"
        text = str(ln.get("text", "")).replace("\t", "  ").strip()
        if not text:
            continue
        if kind == "cmd":   # "> " prompt is drawn in front: wrap to cols-2, indent continuations by 2
            text = "\n  ".join(wrap_line(text, cols - 2))
        else:
            text = "\n".join(wrap_line(text, cols))
        clean.append({"kind": kind, "text": text})
    # leave the finished terminal on screen for >= 0.6 s before it exits
    sched = type_schedule(clean, start, max(start, end - 0.6))
    return {"font_px": font_px, "lines": sched}


def captions_spec(pages_text: list[list[str]], sizes: list[int], events, y: int) -> dict:
    """Caption groups with their on-screen windows (caption_groups: CG1-CG3)."""
    groups = caption_groups(pages_text, events)
    return {"y": y,
            "pages": [{"words": ws, "size": s, "t0": g[0], "t1": g[1]}
                      for ws, s, g in zip(pages_text, sizes, groups)],
            "events": [list(e) for e in events]}


# --------------------------------------------------------------------------- browser + encoder

class Stage:
    """One headless Chromium page with the motion stage loaded. Use as a context manager."""

    def __enter__(self) -> "Stage":
        from playwright.sync_api import sync_playwright
        self._pw = sync_playwright().start()
        try:
            self._browser = self._pw.chromium.launch(args=["--force-color-profile=srgb",
                                                           "--font-render-hinting=none",
                                                           "--allow-file-access-from-files"])
        except Exception:
            self._pw.stop()              # do not leave the driver process behind
            raise
        self.page = self._browser.new_page(viewport={"width": W, "height": H}, device_scale_factor=1)
        return self

    def __exit__(self, *exc) -> None:
        try:
            self._browser.close()
        finally:
            self._pw.stop()

    def render(self, spec: dict, box: Sequence[int], out: Path, duration: float, fps: int,
               active: Sequence[Sequence[float]] | None = None,
               progress: Callable[[float], None] | None = None, opaque: bool = False) -> int:
        """Render `spec` to a full-canvas transparent .mov. Returns the frame count.
        Only `box` is screenshotted; frames outside `active` intervals are written blank.
        opaque=True (full-screen cutaways): JPEG frames, no alpha - ~6x faster at 1080x1920."""
        self.page.goto(STAGE.as_uri())
        self.page.evaluate("spec => window.__rs.load(spec)", spec)
        # an image that failed to load would be captured as an empty window: refuse instead
        broken = self.page.evaluate(
            "Array.from(document.images).filter(i => !(i.complete && i.naturalWidth > 0)).map(i => i.src)")
        if broken:
            raise RuntimeError(f"image did not load in the stage: {broken[:3]}")
        x, y, w, h = box
        n = frame_count(duration, fps)
        live = active_frames(n, fps, active) if active is not None else [True] * n
        blank = io.BytesIO()
        Image.new("RGBA", (w, h), (0, 0, 0, 0)).save(blank, "PNG")
        blank_png = blank.getvalue()
        out.parent.mkdir(parents=True, exist_ok=True)
        if opaque:
            cmd = ["ffmpeg", "-v", "error", "-y", "-f", "image2pipe", "-framerate", str(fps),
                   "-c:v", "mjpeg", "-i", "-", "-vf", f"pad={W}:{H}:{x}:{y}",
                   "-c:v", "qtrle", "-pix_fmt", "rgb24", str(out)]
        else:
            cmd = ["ffmpeg", "-v", "error", "-y", "-f", "image2pipe", "-framerate", str(fps),
                   "-c:v", "png", "-i", "-",
                   "-vf", f"format=rgba,pad={W}:{H}:{x}:{y}:color=0x00000000",
                   "-c:v", "qtrle", "-pix_fmt", "argb", str(out)]
        from . import audit
        audit.tool("ffmpeg", cmd, purpose=f"encode motion-graphics clip {out.name}")
        enc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        assert enc.stdin
        clip = {"x": x, "y": y, "width": w, "height": h}
        try:
            for k in range(n):
                if live[k]:
                    self.page.evaluate(f"window.__rs.seek({k / fps!r})")
                    shot = (self.page.screenshot(clip=clip, type="jpeg", quality=93) if opaque else
                            self.page.screenshot(clip=clip, omit_background=True, type="png"))
                    enc.stdin.write(shot)
                else:
                    enc.stdin.write(blank_png)
                if progress and k % 15 == 0:
                    progress(k / n)
        finally:
            enc.stdin.close()
            err = enc.stderr.read().decode(errors="replace") if enc.stderr else ""
            code = enc.wait()
        if code != 0 or not out.exists():
            raise RuntimeError(f"ffmpeg failed for {out.name}: {err[-800:]}")
        return n


def body_box(rect: Sequence[int]) -> tuple[int, int, int, int]:
    """Where graphics.window pastes the picture inside a window at `rect` (canvas pixels).
    Invariant BB1: the box lies inside rect and below the title bar."""
    from .graphics import BORDER, body_size
    x, y, w, h = (int(v) for v in rect)
    return (x + BORDER, y + TITLE_H + BORDER // 2, *body_size(rect))


def looks_blank(img: Image.Image, min_std: float = 3.0) -> bool:
    """True when a picture is (nearly) one flat colour - an empty white/black window.
    Invariant LB1: any single-colour image is blank; LB2: an image with two well-separated
    colours covering >= 5% each is not."""
    from PIL import ImageStat
    g = img.convert("L")
    g.thumbnail((128, 128))
    return ImageStat.Stat(g).stddev[0] < min_std


def window_picture(proj_dir: Path, o: dict, cache: Path) -> Path | None:
    """The picture a window animates. Never empty: the overlay's raw image if it opens and is not
    blank, else the window body cut out of its still PNG layer (diagrams, quote cards), else None
    (caller keeps the still PNG). Pictures are re-checked here because a missing/broken file used
    to animate as an empty white window."""
    def usable(p: Path) -> Image.Image | None:
        try:
            im = Image.open(p)
            im.load()
            return None if looks_blank(im) else im
        except Exception:
            return None

    proj_dir = Path(proj_dir).resolve()          # callers build file:// URIs from the result
    if o.get("raw") and usable(proj_dir / o["raw"]) is not None:
        return proj_dir / o["raw"]
    layer = usable(proj_dir / o["layer"]) if o.get("layer") else None
    if layer is None:
        return None
    if o.get("layout") == "full":
        crop = layer.convert("RGB")
    else:
        x, y, w, h = body_box(overlay_rect(o))
        crop = layer.crop((x, y, x + w, y + h)).convert("RGB")
    if looks_blank(crop):
        return None
    cache = Path(cache).resolve()
    cache.mkdir(parents=True, exist_ok=True)
    out = cache / f'{int(o["index"]):02d}.png'
    crop.save(out)
    return out


def window_box(item: dict) -> tuple[int, int, int, int]:
    if item["type"] == "full":
        return (0, 0, W, H)
    if item.get("split"):              # the panel: nothing moves outside it, and it has no shadow
        from .graphics import SPLIT_H
        return capture_box((0, 0, W, SPLIT_H), 0)
    return capture_box(item["rect"], MARGIN)


__all__ = ["Stage", "overlay_item", "overlay_rect", "terminal_lines", "captions_spec", "window_box",
           "pick_enters", "body_box", "looks_blank", "window_picture"]
