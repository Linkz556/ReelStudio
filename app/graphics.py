"""Poster-style graphics (black / white / red, Anton italic, JetBrains Mono, retro windows).

Every overlay is rendered as a full 1080x1920 transparent PNG with the image already
placed, so the Kdenlive timeline is simple: one clip per overlay, stacked on tracks.
"""
from __future__ import annotations

from PIL import Image, ImageDraw, ImageFont, ImageOps

from .core import FONTS, load_settings

W, H = 1080, 1920
BORDER = 6
SHADOW = 14
from .motion_math import TITLE_H          # noqa: E402  the one definition of the title bar's height

# layout -> (x, y, w, h) on the 1080x1920 canvas: where the plan would like a window. Every one is
# a readable size (RD1, RD2) inside the safe area (RD3); place() moves it off the eyes and mouth.
LAYOUTS = {
    "top":       (81, 150, 918, 560),
    "top_left":  (40, 160, 640, 480),
    "top_right": (400, 200, 640, 480),
    "mid_left":  (30, 800, 640, 440),
    "mid_right": (410, 820, 640, 440),
    "full":      (0, 0, W, H),
}
RD_W = (594, 918)        # RD1: a window is 55-85 % of the screen width ...
RD_H = (360, 640)        # RD2: ... and at most a third of its height, never lower than 360 px

# split layout: an opaque panel over the top of the frame, the speaker moved down below it
SPLIT_H = 700            # the panel covers y 0 .. SPLIT_H
SPLIT_TOP = 120          # its title bar starts under the IG top bar
# full-screen diagram: one big window on black, above the caption band
FULL_WIN = (20, 120, 1040, 1120)


def _hex(c: str) -> tuple[int, int, int]:
    c = c.lstrip("#")
    return tuple(int(c[i:i + 2], 16) for i in (0, 2, 4))  # type: ignore


def colors():
    st = load_settings()["style"]
    return _hex(st["red"]), _hex(st["black"]), _hex(st["white"])


def anton(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONTS / "Anton-Regular.ttf"), size)


def mono(size: int, bold: bool = True) -> ImageFont.FreeTypeFont:
    f = ImageFont.truetype(str(FONTS / "JetBrainsMono.ttf"), size)
    try:
        f.set_variation_by_name("Bold" if bold else "Regular")
    except Exception:
        pass
    return f


def cover(img: Image.Image, w: int, h: int) -> Image.Image:
    return ImageOps.fit(img.convert("RGB"), (w, h), Image.LANCZOS, centering=(0.5, 0.4))


def italic(layer: Image.Image, k: float = 0.2) -> Image.Image:
    """Shear a text layer to fake Anton italic, like the posters."""
    w, h = layer.size
    extra = int(k * h)
    return layer.transform((w + extra, h), Image.AFFINE, (1, k, -k * h, 0, 1, 0),
                           resample=Image.BICUBIC)


# ------------------------------------------------------------------ windows

def window(img: Image.Image, w: int, h: int, label: str) -> Image.Image:
    """Retro OS window: title bar with rules + label, black border, hard drop shadow.
    Invariant WN1: total - any w, h (clamped to >= 1) gives an image of (w + SHADOW, h + SHADOW);
    a window too small to have a body is just the frame."""
    red, black, white = colors()
    w, h = max(1, int(w)), max(1, int(h))
    out = Image.new("RGBA", (w + SHADOW, h + SHADOW), (0, 0, 0, 0))
    d = ImageDraw.Draw(out)
    d.rectangle([SHADOW, SHADOW, w + SHADOW - 1, h + SHADOW - 1], fill=black + (255,))
    d.rectangle([0, 0, w - 1, h - 1], fill=white + (255,), outline=black + (255,), width=BORDER)
    # title bar
    d.line([0, TITLE_H, w, TITLE_H], fill=black, width=BORDER)
    mid = (BORDER + TITLE_H - BORDER // 2) // 2          # centre line of the bar
    d.rectangle([16, mid - 12, 40, mid + 12], outline=black, width=4)
    from .motion_math import TITLE_LINE_H, fit_title
    size, lines = fit_title(label, w)                 # FT1-FT6: same fit as the animated window
    f = mono(size)
    tw = max(d.textlength(l, font=f) for l in lines)
    tx = (w - tw) / 2
    for y in (mid - 8, mid, mid + 8):  # the horizontal rules either side of the title
        d.line([52, y, tx - 18, y], fill=black, width=3)
        d.line([tx + tw + 18, y, w - 16, y], fill=black, width=3)
    lh = size * TITLE_LINE_H
    top = BORDER // 2 + (TITLE_H - BORDER // 2 - lh * len(lines)) / 2
    for k, l in enumerate(lines):
        lw = d.textlength(l, font=f)
        d.text(((w - lw) / 2, top + k * lh), l, font=f, fill=black)
    iw, ih = w - 2 * BORDER, h - TITLE_H - BORDER - BORDER // 2
    if iw >= 1 and ih >= 1:
        out.paste(cover(img, iw, ih), (BORDER, TITLE_H + BORDER // 2))
    return out


def body_size(rect) -> tuple[int, int]:
    """(w, h) of the picture inside a window at `rect`: borders and the title bar taken off.
    The one definition - motion.body_box, the diagrams and the terminals all use it."""
    return int(rect[2]) - 2 * BORDER, int(rect[3]) - TITLE_H - BORDER - BORDER // 2


def split_rect() -> tuple[int, int, int, int]:
    """The split panel's window: full width, from under the IG top bar down to the seam."""
    return (0, SPLIT_TOP, W, SPLIT_H - SPLIT_TOP)


def split_canvas(img: Image.Image, label: str) -> Image.Image:
    """The full-frame layer of a split: an opaque panel over y 0 .. SPLIT_H (black under the IG top
    bar, then a full-width retro window with `img` as its body), transparent below.
    Invariant SP1: every pixel of rows 0 .. SPLIT_H - 1 is opaque, every pixel below is clear -
    so the panel hides whatever moving the speaker down uncovers (layout_rules SPL4)."""
    red, black, white = colors()
    canvas = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    canvas.paste(black + (255,), (0, 0, W, SPLIT_H))
    x, y, w, h = split_rect()
    canvas.paste(window(img, w, h, label).crop((0, 0, w, h)), (x, y))     # no drop shadow: full bleed
    return canvas


def full_diagram(spec: dict, label: str) -> Image.Image | None:
    """A diagram DRAWN for the whole 1080x1920 frame (FS2): black, one big window at FULL_WIN
    (y 120 .. 1240, so the captions below stay clear), every text >= FULL_TEXT px. None when the
    spec cannot be shown whole even there.
    Invariant FD1: None, or an opaque (W, H) picture whose rows below FULL_WIN are black."""
    x, y, w, h = FULL_WIN
    body = diagram(spec, *body_size(FULL_WIN), min_text=FULL_TEXT)
    if body is None:
        return None
    red, black, white = colors()
    canvas = Image.new("RGB", (W, H), black)
    win = window(body, w, h, label)
    canvas.paste(win, (x, y), win)
    canvas.info["text_px"] = body.info.get("text_px")
    return canvas


def overlay_canvas(img: Image.Image, layout: str, label: str, rect=None) -> Image.Image:
    """The full-frame transparent layer with `img` in its window at `rect` (or the layout's spot);
    layout "full" fills the frame, "split" is the split panel (split_canvas).
    Invariant OC1: total - any rect (tiny, zero, negative, partly or wholly off the frame) gives
    an image of exactly (W, H); the window is clipped to the frame."""
    if layout == "split":
        return split_canvas(img, label)
    canvas = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    x, y, w, h = rect or LAYOUTS.get(layout, LAYOUTS["top"])
    if layout == "full":
        canvas.paste(cover(img, W, H), (0, 0))
        red, black, white = colors()
        d = ImageDraw.Draw(canvas)
        f = mono(30)
        tag = f"> {label.upper()} _"
        tw = d.textlength(tag, font=f)
        d.rectangle([40, 120, 40 + tw + 40, 180], fill=black)
        d.text((60, 130), tag, font=f, fill=white)
    else:
        # the canvas is empty, so pasting equals compositing - and paste clips at the frame edge
        canvas.paste(window(img, w, h, label), (int(x), int(y)))
    return canvas


# ------------------------------------------------------------------ face-aware placement
# A window may cover hair, forehead, neck or shoulders - never the eyes or the mouth. The part of
# the face that must stay visible is its CORE ZONE; windows keep a readable size (RD1, RD2) and
# are moved, never shrunk below it. When no readable window clears the core zone there is no
# window (place() -> None) and layout_rules decides between a split and dropping the overlay.

SAFE_TOP, SAFE_BOTTOM = 120, 1300      # under the IG top bar, above the caption band
SAFE_LEFT, SAFE_RIGHT = 20, W - SHADOW
CORE_BOX = (0.08, 0.92, 0.22, 0.92)    # x0, x1, y0, y1 of the face box: eyes to mouth (no landmarks)
CORE_GAP = 12                          # px a window keeps from the core zone when it sits right next to it
COVER_OK, COVER_RELIEF = 0.15, 0.30    # share of the face box a window may cover (layout_rules SPL1, SPL2)


def _overlap(a, b) -> int:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    return max(0, min(ax + aw, bx + bw) - max(ax, bx)) * max(0, min(ay + ah, by + bh) - max(ay, by))


def core_zone(face, marks=None) -> tuple[int, int, int, int]:
    """The part of a face no window may cover: eyes to mouth, as (x, y, w, h).
    `marks` = YuNet's five landmarks (x, y each: right eye, left eye, nose, right and left mouth
    corner), when the detector gave them: the zone is then their bounding box plus the brows /
    glasses above the eyes (0.40 of the eye-mouth distance), the lower lip (0.35 of it) and 0.60
    of the eye distance either side. Without landmarks it is CORE_BOX of the face box. Both were
    checked on frames of the 2026-12-22 close-ups (glasses, a head that tilts and leans).
    Invariants (tests/test_layout_rules.py):
      CZ1  total; w >= 1 and h >= 1
      CZ2  without landmarks the zone lies inside the face box
      CZ3  with landmarks every landmark lies inside the zone"""
    fx, fy, fw, fh = (float(v) for v in face)
    pts = None
    if marks is not None:
        try:
            m = [float(v) for v in marks]
            pts = [(m[i], m[i + 1]) for i in range(0, 10, 2)] if len(m) >= 10 and all(abs(v) < 1e7 for v in m[:10]) else None
        except (TypeError, ValueError):
            pts = None
    if pts:
        eyes, mouth = pts[:2], pts[3:]
        em = max(1.0, sum(p[1] for p in mouth) / 2 - sum(p[1] for p in eyes) / 2)
        ie = max(1.0, abs(eyes[1][0] - eyes[0][0]))
        x0 = min(min(p[0] for p in pts), min(p[0] for p in eyes) - 0.60 * ie)
        x1 = max(max(p[0] for p in pts), max(p[0] for p in eyes) + 0.60 * ie)
        y0 = min(min(p[1] for p in pts), min(p[1] for p in eyes) - 0.40 * em)
        y1 = max(max(p[1] for p in pts), max(p[1] for p in mouth) + 0.35 * em)
    else:
        x0, x1 = fx + CORE_BOX[0] * fw, fx + CORE_BOX[1] * fw
        y0, y1 = fy + CORE_BOX[2] * fh, fy + CORE_BOX[3] * fh
    import math
    x0, y0 = math.floor(x0), math.floor(y0)
    return (x0, y0, max(1, math.ceil(x1) - x0), max(1, math.ceil(y1) - y0))


def union(boxes) -> tuple[int, int, int, int] | None:
    """Bounding box of (x, y, w, h) boxes; None for no boxes. A window is up for seconds while the
    head moves, so placement works on the union of the zones seen in that time."""
    boxes = [b for b in boxes if b]
    if not boxes:
        return None
    x0, y0 = min(b[0] for b in boxes), min(b[1] for b in boxes)
    x1, y1 = max(b[0] + b[2] for b in boxes), max(b[1] + b[3] for b in boxes)
    return (int(x0), int(y0), int(x1 - x0), int(y1 - y0))


def face_cover(rect, face) -> float:
    """Share of the face box that `rect` covers, 0 .. 1 (0 for an empty face box)."""
    area = max(0, face[2]) * max(0, face[3])
    return _overlap(rect, face) / area if area > 0 else 0.0


def cover_class(rect, face) -> int:
    """0 the window touches no part of the face box; 1 it covers at most COVER_OK of it (fine for
    a window: hair, forehead, chin); 2 at most COVER_RELIEF; 3 more."""
    if face is None or _overlap(rect, face) == 0:
        return 0
    c = face_cover(rect, face)
    return 1 if c <= COVER_OK else 2 if c <= COVER_RELIEF else 3


def place_options(layout: str, face=None, core=None) -> list[tuple[int, int, int, int]]:
    """Candidate rects for a layout: the planned spot plus moved variants, lower and narrower ones
    too - but every one a readable size (RD1, RD2) inside the safe area
    SAFE = [SAFE_LEFT, SAFE_RIGHT] x [SAFE_TOP, SAFE_BOTTOM] (RD3). There is no shrink ladder."""
    base = LAYOUTS.get(layout, LAYOUTS["top"])
    bx, by, bw, bh = base
    if core is None and face is not None:
        core = core_zone(face)
    options = [tuple(base)]
    widths = sorted({bw, max(RD_W[0], int(bw * 0.82)), RD_W[0]}, reverse=True)
    heights = sorted(set(range(bh, RD_H[0] - 1, -40)) | {RD_H[0]}, reverse=True)
    for w in widths:
        xs = {bx, bx + (bw - w) // 2, SAFE_LEFT, SAFE_RIGHT - w - 20}
        for h in heights:
            ys = set(range(SAFE_TOP, SAFE_BOTTOM - h + 1, 20)) | {by}
            if core:
                ys |= {core[1] - h - CORE_GAP, core[1] + core[3] + CORE_GAP}
            for x in xs:
                for y in ys:
                    if SAFE_LEFT <= x <= SAFE_RIGHT - w and SAFE_TOP <= y <= SAFE_BOTTOM - h:
                        options.append((x, y, w, h))
    return options


def place(layout: str, face=None, avoid=(), core=None) -> tuple[int, int, int, int] | None:
    """Rect (x, y, w, h) for a window on the 1080x1920 frame - or None when no readable window
    keeps clear of the eyes and mouth.

    `face` = the face box, `core` = the core zone (default: core_zone(face)); both are unions over
    the time the window is up. Among place_options() that do not touch the core zone:
        minimise ( touches a rect of `avoid`,  cover_class(rect, face),  sum overlap(rect, avoid),
                   distance from the planned spot + size given up,  face_cover(rect, face) )
    `avoid` = the window already on screen (fast pace, two at once): staying off it comes first -
    two windows on top of each other help nobody. The cover comes in classes so that a window which only covers a little hair or forehead keeps
    its planned size instead of being squeezed to the minimum for a few pixels less.
    Invariants (tests/test_invariants.py):
      G1  the result is None or one of place_options(): RD1 594 <= w <= 918, RD2 360 <= h <= 640,
          RD3 inside the safe area
      G2  RD4: the result never touches the core zone, and it is None only when no option clears it
      G3  the result's cover class is the lowest any core-clearing option has (among those that
          touch no `avoid` rect, when there are such) - so when some option stays off the whole
          face box, the result does too
      G4  "full" layouts are returned unchanged
      G5  a reframed face up to 420 px wide (centre x 300-800, y 400-1000) always leaves room for
          a window: the result is not None
      G6  no face: the planned spot, unless `avoid` asks for another
    """
    base = LAYOUTS.get(layout, LAYOUTS["top"])
    if layout == "full":
        return base
    if core is None and face is not None:
        core = core_zone(face)
    bx, by, bw, bh = base

    def cost(r):
        x, y, w, h = r
        hit = sum(_overlap(r, o) for o in avoid)
        return (hit > 0, cover_class(r, face) if face is not None else 0, hit,
                abs(x - bx) + abs(y - by) + (bw * bh - w * h) / 100,
                face_cover(r, face) if face is not None else 0.0)

    options = [r for r in place_options(layout, face, core) if core is None or _overlap(r, core) == 0]
    return min(options, key=cost) if options else None


# ------------------------------------------------------------------ literal diagrams

MIN_TEXT = 36                    # px (TX1): the smallest text in a diagram shown in a window or a split
FULL_TEXT = 48                   # px (FS2): the smallest text in a diagram drawn for the full screen
TERM_TEXT = 32                   # px (TX1): the smallest text in a terminal (motion_math.term_font)
FLOW_GAPS = (40, 32, 24, 16)     # px between flow boxes: the planned gap first, then tighter


def _wrap(words, f, max_w):
    lines, cur = [], ""
    for wd in words:
        t = (cur + " " + wd).strip()
        if f.getlength(t) <= max_w or not cur:
            cur = t
        else:
            lines.append(cur)
            cur = wd
    lines.append(cur)
    return [l for l in lines if l]


def _fit(text: str, font_fn, max_w: int, max_lines: int, start: int, min_size: int = MIN_TEXT,
         max_h: int | None = None):
    """Largest font size where `text` wraps into <= max_lines lines that fit max_w AND max_h.
    Never returns lines that overflow: at the minimum size, extra text is cut with '…' - a diagram
    never shows that (it checks _whole first and does not fit instead, TX1); the cut only keeps
    this function total.
    Total for any box (F4): a box too narrow for even '…' gives empty lines, a box lower than
    one line of min_size text still gives one line.
    F5: when the text shows whole at min_size (_whole), every word of it is returned - whatever
    `start` is (an odd start used to step over an even min_size, and the cut then ate a word)."""
    words = str(text).split()
    size = max(start, min_size)
    while size >= min_size:
        f = font_fn(size)
        lines = _wrap(words, f, max_w)
        asc, desc = f.getmetrics()
        tall = len(lines) * int((asc + desc) * 0.95)
        if (len(lines) <= max_lines and all(f.getlength(l) <= max_w for l in lines)
                and (max_h is None or tall <= max_h)):
            return f, lines
        size = size - 2 if size - 2 >= min_size or size == min_size else min_size    # F5: min_size is always tried
    f = font_fn(min_size)
    asc, desc = f.getmetrics()
    fit_n = max_lines if max_h is None else max(1, min(max_lines, max_h // int((asc + desc) * 0.95)))
    every = _wrap(words, f, max_w)
    lines = every[:fit_n]
    if lines and len(every) > fit_n:                     # only a text that is really cut loses words
        while f.getlength(lines[-1] + "…") > max_w and " " in lines[-1]:
            lines[-1] = lines[-1].rsplit(" ", 1)[0]
        lines[-1] += "…"
    # a single word wider than the box even at min size: cut characters (invariant F1)
    lines = [_clip(l, f, max_w) for l in lines]
    return f, lines


def _clip(line: str, f, max_w: int) -> str:
    if f.getlength(line) <= max_w:
        return line
    while len(line) > 1 and f.getlength(line + "…") > max_w:
        line = line[:-1]
    return line + "…" if f.getlength(line + "…") <= max_w else ""


def _text_block(d, xy, text, font_fn, max_w, max_lines, start, fill, center=False,
                max_h=None, vcenter=False, min_size: int = MIN_TEXT, used: list | None = None):
    """Draw wrapped text inside (x, y, max_w, max_h); returns the y below the text.
    `used` collects the font size drawn (the smallest one is reported as the diagram's text size)."""
    f, lines = _fit(text, font_fn, max_w, max_lines, start, min_size, max_h=max_h)
    asc, desc = f.getmetrics()
    lh = int((asc + desc) * 0.95)
    x, y = xy
    if vcenter and max_h:
        y += max(0, (max_h - lh * len(lines)) // 2)
    for l in lines:
        lx = x + (max_w - f.getlength(l)) / 2 if center else x
        d.text((lx, y), l, font=f, fill=fill)
        y += lh
    if used is not None and lines:
        used.append(f.size)
    return y


CHECK_PTS = ((0.16, 0.50), (0.42, 0.80), (1.04, -0.06))   # tick in box units: ends past the corner


def checklist_layout(spec: dict, w: int, h: int, min_text: int = MIN_TEXT) -> dict:
    """Geometry of a checklist body (w x h): used for the still PNG AND the animated window, so
    both look the same. Text is fitted with the real Anton font (never overflows: _fit F1).
    Rows share the space under the heading; box and text are centred in their row.
    "whole" says whether every text shows in full at >= min_text px (TX1) - when it does not,
    the checklist does not fit this body and is not drawn."""
    items = [str(i.get("text", i) if isinstance(i, dict) else i).upper() for i in (spec.get("items") or [])][:5]
    pad = max(24, w // 18)
    inner = w - 2 * pad
    y = pad
    out: dict = {"pad": pad, "heading": None, "rows": [], "whole": True}
    if spec.get("heading"):
        text = str(spec["heading"]).upper()
        f, lines = _fit(text, anton, inner, 2, int(h * 0.13), min_text, max_h=int(h * 0.24))
        asc, desc = f.getmetrics()
        lh = int((asc + desc) * 0.95)
        out["whole"] &= _whole(text, anton, inner, 2, int(h * 0.24), min_text)
        out["heading"] = {"x": pad, "y": y, "px": f.size, "lh": lh, "lines": lines}
        y += lh * len(lines) + max(10, h // 40)
    n = max(1, len(items))
    rh = max(24, (h - y - pad) // n)
    box = int(min(rh * 0.62, 74))
    tx = pad + box + max(18, box // 3)
    for k, text in enumerate(items):
        ty = y + k * rh
        f, lines = _fit(text, anton, w - pad - tx, 2, int(box * 0.82), min_text, max_h=rh - 6)
        asc, desc = f.getmetrics()
        lh = int((asc + desc) * 0.95)
        out["whole"] &= _whole(text, anton, w - pad - tx, 2, rh - 6, min_text)
        out["rows"].append({"y": ty, "h": rh, "box": box, "bx": pad, "by": ty + (rh - box) // 2,
                            "tx": tx, "ty": ty + (rh - lh * len(lines)) // 2, "px": f.size, "lh": lh,
                            "lines": lines})
    return out


def draw_check(d, bx: float, by: float, box: float, fill) -> None:
    pts = [(bx + px * box, by + py * box) for px, py in CHECK_PTS]
    d.line(pts, fill=fill, width=max(5, int(box / 6.5)), joint="curve")


class _NoFit(Exception):
    """Raised inside _draw_diagram when the window is too small; diagram() turns it into None."""


def _need(ok) -> None:
    if not ok:
        raise _NoFit()


def _mono(size: int):
    return mono(size)


def _line_h(font_fn, size: int = MIN_TEXT) -> int:
    asc, desc = font_fn(size).getmetrics()
    return int((asc + desc) * 0.95)


def _room(font_fn, max_w, max_h, min_text: int = MIN_TEXT) -> bool:
    """A box that holds at least one line of the smallest readable text."""
    return max_w >= 3 * min_text and max_h >= _line_h(font_fn, min_text)


def _whole(text, font_fn, max_w, max_lines: int, max_h, min_text: int = MIN_TEXT) -> bool:
    """True when ALL of `text` shows (no '…') at the smallest readable size inside the box."""
    if not _room(font_fn, max_w, max_h, min_text):
        return False
    f = font_fn(min_text)
    lines = _wrap(str(text).split(), f, max_w)
    return (len(lines) <= max_lines and all(f.getlength(l) <= max_w for l in lines)
            and len(lines) * _line_h(font_fn, min_text) <= max_h)


def _lines(font_fn, max_h, least: int, min_text: int) -> int:
    """How many lines of the smallest text a box max_h high holds, at least `least`."""
    return max(least, int(max_h) // max(1, _line_h(font_fn, min_text)))


def _box(d, size, xy, **kw) -> None:
    """The only way a diagram draws a rectangle (invariant DG2): ordered corners, inside the
    canvas - otherwise the diagram does not fit."""
    x0, y0, x1, y1 = (int(v) for v in xy)
    _need(0 <= x0 <= x1 <= size[0] - 1 and 0 <= y0 <= y1 <= size[1] - 1)
    d.rectangle([x0, y0, x1, y1], **kw)


def _num(x) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return 0.0
    return v if v == v and 0 <= v < float("inf") else 0.0


def _dicts(xs, key: str) -> list[dict]:
    return [x if isinstance(x, dict) else {key: x} for x in (xs or [])]


def flow_layout(steps: list[str], w: int, h: int, pad: int, min_text: int = MIN_TEXT) -> dict | None:
    """Box geometry of a flow diagram in a w x h body, or None when it cannot be read there.

    Candidates, in order: the orientation the shape asks for (stacked when the body is tall or
    side-by-side boxes would be under 190 px wide) with gaps 40, 32, 24, 16; then the other
    orientation with the same gaps. Every step is kept - a flow with a step missing says
    something else.
    Invariants (tests/test_diagram_fit.py):
      FL1  the result is None or a candidate whose boxes all lie inside the body
      FL2  the result shows every step in full at >= min_text px (_whole) - TX1: never cut text,
           never smaller text
      FL3  it is the first candidate that does; None when no candidate does
    """
    n = len(steps)
    inner = w - 2 * pad
    if n < 1 or inner < 1:
        return None

    def inset(gap):                 # text keeps 8 px from the box edge, 6 px once gaps are tightened
        return 8 if gap == FLOW_GAPS[0] else 6

    def stacked(gap):
        bh = (h - 2 * pad - gap * (n - 1)) // n
        th = bh - 2 * inset(gap)
        return {"vertical": True, "gap": gap, "bw": inner, "bh": bh, "y": pad,
                "tw": inner - 28, "th": th, "lines": _lines(anton, th, 2, min_text)}

    def side(gap):
        bw = (inner - gap * (n - 1)) // n
        bh = int(h * 0.5)
        th = bh - 2 * inset(gap) - 4
        return {"vertical": False, "gap": gap, "bw": bw, "bh": bh, "y": (h - bh) // 2,
                "tw": bw - 20, "th": th, "lines": _lines(anton, th, 3, min_text)}

    tall = h > w * 0.9 or (inner - FLOW_GAPS[0] * (n - 1)) / n < 190
    cands = [f(g) for f in ((stacked, side) if tall else (side, stacked)) for g in FLOW_GAPS]
    for c in cands:
        if c["bh"] >= 1 and c["bw"] >= 1 and all(_whole(s, anton, c["tw"], c["lines"], c["th"], min_text) for s in steps):
            return c
    return None


def diagram(spec: dict, w: int, h: int, min_text: int = MIN_TEXT) -> Image.Image | None:
    """Poster-style diagram (real text, no AI): big_number | comparison | flow | list | mapping |
    checklist | quote, drawn as a w x h window body. Returns None when it does not fit.

    Readable or not at all (TX1): every text is drawn whole at >= min_text px (36 in a window or a
    split, FULL_TEXT = 48 for the full screen). Before giving up the layout gets tighter: flow
    gaps shrink, then the flow turns the other way (flow_layout); comparison / list / mapping
    leave their heading out (the window title already names the diagram), mapping also tightens
    its row gap. The first layout that shows every text in full wins. The one text that may be
    left out is a big number's note (it is an extra). overlay_check then tries the next bigger
    place for the diagram: the split panel, then the full screen (FS2).
    The image's info["text_px"] is the smallest font size drawn.
    Invariants (tests/test_diagram_fit.py):
      DG1  total: never raises, for any w, h (zero and negative too) and any spec
           clean_diagram can return
      DG2  every rectangle drawn has x0 <= x1, y0 <= y1 and lies inside the w x h canvas (_box)
      DG3  the result is None or an image of exactly (w, h)
      DG4  None means "does not fit": no layout shows every text in full at >= min_text px, or a
           box would leave the canvas. overlay_check then shows it larger (split, full screen) or
           drops that window with an audit decision and carries on - a diagram never fails the step
      DG5  TX1: info["text_px"] >= min_text for every image returned, and no text ends in '…'
      DG6  a diagram of everyday size - every field at most 3 words of at most 9 letters - fits
           the full-screen body (body_size(FULL_WIN)) at FULL_TEXT px
    """
    try:
        w, h, min_text = int(w), int(h), int(min_text)
    except (TypeError, ValueError):
        return None
    if not isinstance(spec, dict) or w < 1 or h < 1 or min_text < 1:
        return None
    try:
        return _draw_diagram(spec, w, h, min_text)
    except _NoFit:
        return None


def _draw_diagram(spec: dict, w: int, h: int, mt: int = MIN_TEXT) -> Image.Image:
    red, black, white = colors()
    size = (w, h)
    img = Image.new("RGB", size, white)
    d = ImageDraw.Draw(img)
    pad = max(24, w // 18)
    kind = spec.get("type", "big_number")
    inner = w - 2 * pad
    _need(inner >= 3 * mt and h >= mt)
    heading = str(spec.get("heading") or "").upper()
    used: list[int] = []

    def text(xy, s, font_fn, max_w, max_lines, start, fill, max_h, **kw):
        """Draw `s` whole at >= mt px, or the diagram does not fit (TX1)."""
        _need(_whole(s, font_fn, max_w, max_lines, max_h, mt))
        return _text_block(d, xy, s, font_fn, max_w, max_lines, start, fill, max_h=max_h,
                           min_size=mt, used=used, **kw)

    def head(font_fn, max_lines, start, max_h, after):
        """(font, lines, y below the heading) - or None when the heading does not show in full."""
        if not heading or not _whole(heading, font_fn, inner, max_lines, max_h, mt):
            return None
        f, lines = _fit(heading, font_fn, inner, max_lines, start, mt, max_h=max_h)
        return f, lines, pad + _line_h(font_fn, f.size) * len(lines) + after

    def choose(options, measure):
        """measure(option) -> (geometry, everything shown in full). The first option that shows
        everything, else no fit (each option once)."""
        seen = []
        for o in options:
            if o in seen:
                continue
            seen.append(o)
            geo, whole = measure(o)
            if whole:
                return geo
        raise _NoFit()

    def draw_head(hd):
        f, lines, _ = hd
        lh = _line_h(lambda s: f, f.size)
        for k, l in enumerate(lines):
            d.text((pad, pad + k * lh), l, font=f, fill=black)
        used.append(f.size)

    if kind == "comparison":
        items = _dicts(spec.get("items"), "label")[:3] or [{"label": "A", "value": 1}, {"label": "B", "value": 2}]
        vmax = max(_num(i.get("value", 1)) for i in items) or 1
        rows = len(items)

        def measure(hd):
            y = hd[2] if hd else pad
            rh = (h - y - pad) // rows
            bh = int(rh * 0.32)
            return ((hd, y, rh),
                    bh >= 8 and all(_whole(str(i.get("label", "")).upper(), anton, inner, 1, int(rh * 0.46), mt)
                                    and (not i.get("text") or _whole(i["text"], _mono, inner - 20, 1, bh, mt))
                                    for i in items))

        hd, y, rh = choose((head(_mono, 1, 34, int(h * 0.18), 10), None), measure)
        if hd:
            draw_head(hd)
        for k, it in enumerate(items):
            ty = y + k * rh
            text((pad, ty), str(it.get("label", "")).upper(), anton, inner, 1, int(rh * 0.38), black, int(rh * 0.46))
            bw = min(inner, int(inner * _num(it.get("value", 0)) / vmax))
            by = ty + int(rh * 0.48)
            bh = int(rh * 0.32)
            _box(d, size, [pad, by, pad + inner, by + bh], outline=black, width=4)
            _box(d, size, [pad, by, pad + max(bw, 8), by + bh], fill=red if k == rows - 1 else black)
            if it.get("text"):
                f, tl = _fit(str(it["text"]), _mono, inner - 20, 1, max(mt, int(bh * 0.5)), mt, max_h=bh)
                label_w = f.getlength(tl[0]) if tl else 0
                inside = bw >= label_w + 30                 # label fits on the filled bar
                tx = pad + 10 if inside else pad + max(bw, 8) + 12
                if not inside and tx + label_w > pad + inner - 6:
                    tx = pad + inner - 10 - label_w
                if not inside and tx < pad + max(bw, 8) + 6:      # no room beside the bar either: on it
                    inside, tx = True, pad + 10
                d.text((tx, by + (bh - _line_h(_mono, f.size)) / 2), tl[0] if tl else "", font=f,
                       fill=white if inside else black)
                used.append(f.size)
    elif kind == "flow":
        steps = [str(s).upper() for s in (spec.get("steps") or [])[:4]] or ["IN", "OUT"]
        n = len(steps)
        lay = flow_layout(steps, w, h, pad, mt)
        _need(lay is not None)
        gap, bw, bh, y0 = lay["gap"], lay["bw"], lay["bh"], lay["y"]
        tip = min(16, gap * 2 // 5)                     # half-width of the arrow head
        for k, s in enumerate(steps):
            ink = white if k == n - 1 else black
            if lay["vertical"]:
                x, y = pad, y0 + k * (bh + gap)
            else:
                x, y = pad + k * (bw + gap), y0
            _box(d, size, [x + 8, y + 8, x + bw + 8, y + bh + 8], fill=black)
            _box(d, size, [x, y, x + bw, y + bh], fill=red if k == n - 1 else white, outline=black, width=5)
            if lay["vertical"]:
                text((x + 14, y + (bh - lay["th"]) // 2), s, anton, lay["tw"], lay["lines"], int(bh * 0.6), ink,
                     lay["th"], center=True, vcenter=True)
                if k < n - 1:
                    cx = w // 2
                    d.polygon([(cx - tip, y + bh + min(10, gap // 3)), (cx + tip, y + bh + min(10, gap // 3)),
                               (cx, y + bh + gap - min(4, gap // 8))], fill=black)
            else:
                text((x + 10, y + (bh - lay["th"]) // 2), s, anton, lay["tw"], lay["lines"], int(bh * 0.3), ink,
                     lay["th"], center=True, vcenter=True)
                if k < n - 1:
                    ax = x + bw + 6
                    d.polygon([(ax, h // 2 - tip + 2), (ax, h // 2 + tip - 2), (ax + gap - 10, h // 2)], fill=black)
    elif kind == "list":
        items = _dicts(spec.get("items"), "text")[:4] or [{"text": spec.get("heading", ""), "ok": True}]

        def measure(hd):
            y = hd[2] if hd else pad
            rh = (h - y - pad) // len(items)
            box = int(min(rh * 0.55, 60))
            n_lines = _lines(_mono, rh - 6, 2, mt)
            return ((hd, y, rh, box, n_lines),
                    box >= 14 and all(_whole(i.get("text", ""), _mono, inner - box - 20, n_lines, rh - 6, mt)
                                      for i in items))

        hd, y, rh, box, n_lines = choose((head(anton, 2, int(h * 0.14), int(h * 0.3), 14), None), measure)
        if hd:
            draw_head(hd)
        for k, it in enumerate(items):
            ty = y + k * rh
            _box(d, size, [pad, ty, pad + box, ty + box], outline=black, width=4)
            m = box * 0.22
            if it.get("ok", True):   # drawn check mark (font has no ✓ glyph)
                d.line([(pad + m, ty + box * 0.52), (pad + box * 0.42, ty + box - m),
                        (pad + box - m, ty + m)], fill=black, width=max(4, box // 9))
            else:
                d.line([(pad + m, ty + m), (pad + box - m, ty + box - m)], fill=red, width=max(4, box // 9))
                d.line([(pad + m, ty + box - m), (pad + box - m, ty + m)], fill=red, width=max(4, box // 9))
            text((pad + box + 20, ty), str(it.get("text", "")), _mono, inner - box - 20, n_lines,
                 int(box * 0.75), black, rh - 6)
    elif kind == "checklist":               # black boxes + text, red checks (animated in motion.js)
        # the animated window lays the same spec out with checklist_layout, so nothing is left
        # out here: it fits as planned or not at all
        lay = checklist_layout(spec, w, h, mt)
        hd = lay["heading"]
        _need(lay["rows"] and lay["whole"])
        _need(hd is None or hd["y"] + hd["lh"] * len(hd["lines"]) <= lay["rows"][0]["y"])
        for r in lay["rows"]:
            _need(r["y"] + r["h"] <= h and r["box"] >= 14 and w - pad - r["tx"] >= 3 * mt
                  and r["lh"] * len(r["lines"]) <= r["h"] + 1)
        if hd:
            f = anton(hd["px"])
            for k, l in enumerate(hd["lines"]):
                d.text((hd["x"], hd["y"] + k * hd["lh"]), l, font=f, fill=black)
            used.append(hd["px"])
        for r in lay["rows"]:
            b = r["box"]
            _box(d, size, [r["bx"], r["by"], r["bx"] + b, r["by"] + b], outline=black, width=max(4, b // 12))
            f = anton(r["px"])
            for k, l in enumerate(r["lines"]):
                d.text((r["tx"], r["ty"] + k * r["lh"]), l, font=f, fill=black)
            used.append(r["px"])
            draw_check(d, r["bx"], r["by"], b, red)
    elif kind == "mapping":                 # an analogy / definition: THIS -> THAT, one row each
        rows = _dicts(spec.get("rows"), "from")[:4] or [{"from": "A", "to": "B"}]
        n = len(rows)
        aw = max(36, inner // 9)                       # arrow column
        bw = (inner - aw) // 2

        def measure(o):
            hd, gap = o
            y = hd[2] if hd else pad
            rh = (h - y - pad - gap * (n - 1)) // n
            n_lines = _lines(anton, rh - 8, 2, mt)
            return ((hd, y, gap, rh, n_lines),
                    all(_whole(str(r.get(k, "")).upper(), anton, bw - 16, n_lines, rh - 8, mt)
                        for r in rows for k in ("from", "to")))

        hd, y, gap, rh, n_lines = choose([(hd, gap) for hd in (head(anton, 2, int(h * 0.12), int(h * 0.26), 12), None)
                                          for gap in (14, 8)], measure)
        if hd:
            draw_head(hd)
        for k, r in enumerate(rows):
            ty = y + k * (rh + gap)
            for col, (txt, fill, ink) in enumerate(((r.get("from", ""), white, black), (r.get("to", ""), red, white))):
                bx = pad + col * (bw + aw)
                _box(d, size, [bx + 6, ty + 6, bx + bw + 6, ty + rh + 6], fill=black)
                _box(d, size, [bx, ty, bx + bw, ty + rh], fill=fill, outline=black, width=4)
                text((bx + 8, ty + 4), str(txt).upper(), anton, bw - 16, n_lines, int(rh * 0.5), ink,
                     rh - 8, center=True, vcenter=True)
            ax, cy = pad + bw + 8, ty + rh // 2
            d.polygon([(ax, cy - 12), (ax, cy + 12), (ax + aw - 16, cy)], fill=black)
    elif kind == "quote":
        y = pad
        if heading:
            y = text((pad, y), heading, anton, inner, 2, int(min(h * 0.17, 130)), red, int(h * 0.4)) + 16
        quote = f'"{spec.get("text", "")}"'
        _box(d, size, [pad, y, pad + 8, h - pad], fill=black)
        text((pad + 28, y), quote, _mono, inner - 28, 5, int(min(h * 0.08, 48)), black, h - pad - y)
    else:  # big_number
        value = str(spec.get("value", "?"))
        y = pad
        num_w = inner - int(h * 0.1)
        _need(_whole(value, anton, num_w, 1, int(h * 0.5), mt))        # the number itself is never cut
        f, _ = _fit(value, anton, num_w, 1, int(h * 0.45), mt, max_h=int(h * 0.5))
        _need(f.getlength(value) <= num_w)
        layer = Image.new("RGBA", (int(f.getlength(value)) + 20, f.size + 30), (0, 0, 0, 0))
        ImageDraw.Draw(layer).text((0, 0), value, font=f, fill=red)
        layer = italic(layer)
        img.paste(layer, ((w - layer.width) // 2, y), layer)
        used.append(f.size)
        y += layer.height
        _need(y <= h)
        if spec.get("unit"):
            unit_h = min(max(int(h * 0.18), _line_h(anton, mt)), h - y)
            y = text((pad, y), str(spec["unit"]).upper(), anton, inner, 1, int(h * 0.16), black, unit_h, center=True)
        y += 8
        note = "> " + str(spec["note"]) + " _" if spec.get("note") else ""
        if note and _whole(note, _mono, inner, 2, h - pad - y, mt):     # the note is extra: no room, no note
            text((pad, y), note, _mono, inner, 2, int(h * 0.07), black, h - pad - y, center=True)
    img.info["text_px"] = min(used) if used else None
    return img


# ------------------------------------------------------------------ terminal inserts (static)

def terminal_body(lines: list[dict], w: int, h: int) -> Image.Image:
    """Finished state of a terminal insert (the animated version is in assets/motion/motion.js):
    black body, '> ' red prompt before commands, dimmer output lines, red caret at the end.
    Lines are wrapped with motion_math.wrap_line and bottom-aligned (overflow scrolls off the top),
    so the PNG fallback matches the last frame of the animation. The font is motion_math.term_font
    of the body width: never under TERM_TEXT px (TX1)."""
    from .motion_math import term_cols, term_font, wrap_line
    red, black, white = colors()
    img = Image.new("RGB", (max(w, 8), max(h, 8)), black)
    d = ImageDraw.Draw(img)
    pad = 26
    font_px = term_font(w, pad)
    cols = term_cols(w, font_px, pad)
    fb, fr = mono(font_px, True), mono(font_px, False)
    lh = int(font_px * 1.32)
    rows: list[tuple[str, str, bool]] = []          # (prompt, text, is_output)
    for ln in lines:
        text = " ".join(str(ln.get("text", "")).split())
        if not text:
            continue
        if ln.get("kind", "cmd") == "cmd":
            for i, r in enumerate(wrap_line(text, cols - 2)):
                rows.append(("> " if i == 0 else "  ", r, False))
        else:
            rows += [("", r, True) for r in wrap_line(text, cols)]
    visible = rows[-max(1, (h - 2 * pad) // lh):]
    y = h - pad - lh * len(visible)
    dim = tuple(int(c * 0.72 + b * 0.28) for c, b in zip(white, black))
    for prompt, text, out in visible:
        x = pad
        if prompt:
            d.text((x, y), prompt, font=fb, fill=red)
            x += fb.getlength(prompt)
        d.text((x, y), text, font=fr if out else fb, fill=dim if out else white)
        y += lh
    if visible:
        p, t, out = visible[-1]
        f = fr if out else fb
        d.text((pad + fb.getlength(p) + f.getlength(t) + 4, y - lh), "_", font=fb, fill=red)
    return img
