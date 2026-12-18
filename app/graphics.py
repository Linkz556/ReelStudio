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
TITLE_H = 48

# layout -> (x, y, w, h) on the 1080x1920 canvas. Face sits around y 700-1150,
# captions around y 1300-1450.
LAYOUTS = {
    "top":       (80, 150, 920, 620),
    "top_left":  (40, 160, 500, 470),
    "top_right": (540, 220, 500, 470),
    "mid_left":  (30, 760, 450, 420),
    "mid_right": (600, 800, 450, 420),
    "full":      (0, 0, W, H),
}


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
    """Retro OS window: title bar with rules + label, black border, hard drop shadow."""
    red, black, white = colors()
    out = Image.new("RGBA", (w + SHADOW, h + SHADOW), (0, 0, 0, 0))
    d = ImageDraw.Draw(out)
    d.rectangle([SHADOW, SHADOW, w + SHADOW - 1, h + SHADOW - 1], fill=black + (255,))
    d.rectangle([0, 0, w - 1, h - 1], fill=white + (255,), outline=black + (255,), width=BORDER)
    # title bar
    d.line([0, TITLE_H, w, TITLE_H], fill=black, width=BORDER)
    d.rectangle([16, 12, 40, 36], outline=black, width=4)
    from .motion_math import TITLE_LINE_H, fit_title
    size, lines = fit_title(label, w)                 # FT1-FT5: same fit as the animated window
    f = mono(size)
    tw = max(d.textlength(l, font=f) for l in lines)
    tx = (w - tw) / 2
    for y in (16, 24, 32):  # the horizontal rules either side of the title
        d.line([52, y, tx - 18, y], fill=black, width=3)
        d.line([tx + tw + 18, y, w - 16, y], fill=black, width=3)
    lh = size * TITLE_LINE_H
    top = (TITLE_H - BORDER // 2 - lh * len(lines)) / 2
    for k, l in enumerate(lines):
        lw = d.textlength(l, font=f)
        d.text(((w - lw) / 2, top + k * lh), l, font=f, fill=black)
    inner = cover(img, w - 2 * BORDER, h - TITLE_H - BORDER - BORDER // 2)
    out.paste(inner, (BORDER, TITLE_H + BORDER // 2))
    return out


def overlay_canvas(img: Image.Image, layout: str, label: str, rect=None) -> Image.Image:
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
        canvas.alpha_composite(window(img, w, h, label), (x, y))
    return canvas


# ------------------------------------------------------------------ face-aware placement

SAFE_TOP, SAFE_BOTTOM = 120, 1300      # under the IG top bar, above the caption band


def _overlap(a, b) -> int:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    return max(0, min(ax + aw, bx + bw) - max(ax, bx)) * max(0, min(ay + ah, by + bh) - max(ay, by))


def face_zone(face):
    """The face box plus breathing room (hair, chin) that windows must keep clear of."""
    fx, fy, fw, fh = face
    return (fx - 40, fy - 60, fw + 80, fh + 100)


def place_options(layout: str, face=None) -> list[tuple[int, int, int, int]]:
    """Candidate rects for a layout: the planned spot plus moved/shrunk variants, all inside
    the safe area SAFE = [20, W - SHADOW] x [SAFE_TOP, SAFE_BOTTOM]."""
    base = LAYOUTS.get(layout, LAYOUTS["top"])
    bx, by, bw, bh = base
    zone = face_zone(face) if face is not None else None
    options = [tuple(base)]
    for scale in (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.45, 0.4):
        w, h = int(bw * scale), int(bh * scale)
        xs = {bx, bx + (bw - w) // 2, 20, W - w - 20 - SHADOW}
        if zone:
            xs |= {zone[0] - w - 20, zone[0] + zone[2] + 20}
        ys = set(range(SAFE_TOP, SAFE_BOTTOM - h + 1, 20)) | {by}
        if zone:
            ys |= {zone[1] - h - 20, zone[1] + zone[3] + 20}
        for x in xs:
            for y in ys:
                if 20 <= x <= W - w - SHADOW and SAFE_TOP <= y <= SAFE_BOTTOM - h:
                    options.append((x, y, w, h))
    return options


def place(layout: str, face=None, avoid=()) -> tuple[int, int, int, int]:
    """Rect (x, y, w, h) for a window on the 1080x1920 frame.

    Lexicographic optimisation over place_options():
        minimise ( overlap(rect, face_zone),  sum overlap(rect, avoid),  distance from planned spot )
    Invariants (tests/test_invariants.py):
      G1  the result is one of place_options(), so it lies inside the safe area
      G2  if any option clears the face, the result clears the face
      G3  face overlap is never worse than the planned spot's
      G4  "full" layouts are returned unchanged
      G5  a realistic reframed face (centre x 300-800, y 400-1000, width 180-420) is never
          covered; windows shrink to at most 40% of the planned size to make room
    """
    base = LAYOUTS.get(layout, LAYOUTS["top"])
    if layout == "full":
        return base
    zone = face_zone(face) if face is not None else None
    bx, by, bw, bh = base

    def cost(r):
        x, y, w, h = r
        return (_overlap(r, zone) if zone else 0,
                sum(_overlap(r, o) for o in avoid),
                abs(x - bx) + abs(y - by) + (bw * bh - w * h) / 100)

    return min(place_options(layout, face), key=cost)


# ------------------------------------------------------------------ literal diagrams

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


def _fit(text: str, font_fn, max_w: int, max_lines: int, start: int, min_size: int = 16,
         max_h: int | None = None):
    """Largest font size where `text` wraps into <= max_lines lines that fit max_w AND max_h.
    Never returns lines that overflow: at the minimum size, extra text is cut with '…'."""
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
        size -= 2
    f = font_fn(min_size)
    asc, desc = f.getmetrics()
    fit_n = max_lines if max_h is None else max(1, min(max_lines, max_h // int((asc + desc) * 0.95)))
    lines = _wrap(words, f, max_w)[:fit_n]
    while lines and f.getlength(lines[-1] + "…") > max_w and " " in lines[-1]:
        lines[-1] = lines[-1].rsplit(" ", 1)[0]
    if lines and len(_wrap(words, f, max_w)) > fit_n:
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


def _text_block(d, xy, text, font_fn, max_w, max_lines, start, fill, center=False, slant=False,
                max_h=None, vcenter=False):
    """Draw wrapped text inside (x, y, max_w, max_h); returns the y below the text."""
    f, lines = _fit(text, font_fn, max_w, max_lines, start, max_h=max_h)
    asc, desc = f.getmetrics()
    lh = int((asc + desc) * 0.95)
    x, y = xy
    if vcenter and max_h:
        y += max(0, (max_h - lh * len(lines)) // 2)
    for l in lines:
        lx = x + (max_w - f.getlength(l)) / 2 if center else x
        d.text((lx, y), l, font=f, fill=fill)
        y += lh
    return y


CHECK_PTS = ((0.16, 0.50), (0.42, 0.80), (1.04, -0.06))   # tick in box units: ends past the corner


def checklist_layout(spec: dict, w: int, h: int) -> dict:
    """Geometry of a checklist body (w x h): used for the still PNG AND the animated window, so
    both look the same. Text is fitted with the real Anton font (never overflows: _fit F1).
    Rows share the space under the heading; box and text are centred in their row."""
    items = [str(i.get("text", i) if isinstance(i, dict) else i).upper() for i in (spec.get("items") or [])][:5]
    pad = max(24, w // 18)
    inner = w - 2 * pad
    y = pad
    out: dict = {"pad": pad, "heading": None, "rows": []}
    if spec.get("heading"):
        f, lines = _fit(str(spec["heading"]).upper(), anton, inner, 2, int(h * 0.13), max_h=int(h * 0.24))
        asc, desc = f.getmetrics()
        lh = int((asc + desc) * 0.95)
        out["heading"] = {"x": pad, "y": y, "px": f.size, "lh": lh, "lines": lines}
        y += lh * len(lines) + max(10, h // 40)
    n = max(1, len(items))
    rh = max(24, (h - y - pad) // n)
    box = int(min(rh * 0.62, 74))
    tx = pad + box + max(18, box // 3)
    for k, text in enumerate(items):
        ty = y + k * rh
        f, lines = _fit(text, anton, w - pad - tx, 2, int(box * 0.82), max_h=rh - 6)
        asc, desc = f.getmetrics()
        lh = int((asc + desc) * 0.95)
        out["rows"].append({"y": ty, "h": rh, "box": box, "bx": pad, "by": ty + (rh - box) // 2,
                            "tx": tx, "ty": ty + (rh - lh * len(lines)) // 2, "px": f.size, "lh": lh,
                            "lines": lines})
    return out


def draw_check(d, bx: float, by: float, box: float, fill) -> None:
    pts = [(bx + px * box, by + py * box) for px, py in CHECK_PTS]
    d.line(pts, fill=fill, width=max(5, int(box / 6.5)), joint="curve")


def diagram(spec: dict, w: int, h: int) -> Image.Image:
    """Poster-style diagram (real text, no AI): big_number | comparison | flow | list | mapping | checklist."""
    red, black, white = colors()
    img = Image.new("RGB", (w, h), white)
    d = ImageDraw.Draw(img)
    pad = max(24, w // 18)
    kind = spec.get("type", "big_number")
    inner = w - 2 * pad
    if kind == "comparison":
        items = (spec.get("items") or [])[:3] or [{"label": "A", "value": 1}, {"label": "B", "value": 2}]
        vmax = max(float(i.get("value", 1) or 1) for i in items) or 1
        y = pad
        if spec.get("heading"):
            y = _text_block(d, (pad, y), spec["heading"].upper(), lambda s: mono(s), inner, 1, 34, black,
                            max_h=int(h * 0.18)) + 10
        rows = len(items)
        rh = (h - y - pad) // rows
        for k, it in enumerate(items):
            ty = y + k * rh
            _text_block(d, (pad, ty), str(it.get("label", "")).upper(), anton, inner, 1, int(rh * 0.38), black,
                        max_h=int(rh * 0.46))
            bw = int(inner * float(it.get("value", 0) or 0) / vmax)
            by = ty + int(rh * 0.48)
            bh = int(rh * 0.32)
            d.rectangle([pad, by, pad + inner, by + bh], outline=black, width=4)
            d.rectangle([pad, by, pad + max(bw, 8), by + bh], fill=red if k == rows - 1 else black)
            if it.get("text"):
                f, tl = _fit(str(it["text"]), lambda sz: mono(sz), inner - 20, 1, max(16, int(bh * 0.5)),
                             max_h=bh)
                label_w = f.getlength(tl[0]) if tl else 0
                inside = bw >= label_w + 30                 # label fits on the filled bar
                tx = pad + 10 if inside else pad + max(bw, 8) + 12
                if not inside and tx + label_w > pad + inner - 6:
                    tx = pad + inner - 10 - label_w
                d.text((tx, by + (bh - f.size) / 2), tl[0] if tl else "", font=f,
                       fill=white if inside else black)
    elif kind == "flow":
        steps = [str(s).upper() for s in (spec.get("steps") or [])[:4]] or ["IN", "OUT"]
        n = len(steps)
        gap = 40
        vertical = h > w * 0.9 or (w - 2 * pad - gap * (n - 1)) / n < 190
        if vertical:
            bh = (h - 2 * pad - gap * (n - 1)) // n
            for k, s in enumerate(steps):
                y = pad + k * (bh + gap)
                d.rectangle([pad + 8, y + 8, w - pad + 8, y + bh + 8], fill=black)
                d.rectangle([pad, y, w - pad, y + bh], fill=red if k == n - 1 else white, outline=black, width=5)
                _text_block(d, (pad + 14, y + 8), s, anton, inner - 28, 2, int(bh * 0.6),
                            white if k == n - 1 else black, center=True, max_h=bh - 16, vcenter=True)
                if k < n - 1:
                    cx = w // 2
                    d.polygon([(cx - 16, y + bh + 10), (cx + 16, y + bh + 10), (cx, y + bh + gap - 4)], fill=black)
        else:
            bw = (w - 2 * pad - gap * (n - 1)) // n
            bh = int(h * 0.5)
            y = (h - bh) // 2
            for k, s in enumerate(steps):
                x = pad + k * (bw + gap)
                d.rectangle([x + 8, y + 8, x + bw + 8, y + bh + 8], fill=black)
                d.rectangle([x, y, x + bw, y + bh], fill=red if k == n - 1 else white, outline=black, width=5)
                _text_block(d, (x + 10, y + 10), s, anton, bw - 20, 3, int(bh * 0.3),
                            white if k == n - 1 else black, center=True, max_h=bh - 20, vcenter=True)
                if k < n - 1:
                    ax = x + bw + 6
                    d.polygon([(ax, h // 2 - 14), (ax, h // 2 + 14), (ax + gap - 10, h // 2)], fill=black)
    elif kind == "list":
        items = (spec.get("items") or [])[:4] or [{"text": spec.get("heading", ""), "ok": True}]
        y = pad
        if spec.get("heading"):
            y = _text_block(d, (pad, y), spec["heading"].upper(), anton, inner, 2, int(h * 0.14), black,
                            max_h=int(h * 0.3)) + 14
        rh = (h - y - pad) // len(items)
        for k, it in enumerate(items):
            ty = y + k * rh
            box = int(min(rh * 0.55, 60))
            d.rectangle([pad, ty, pad + box, ty + box], outline=black, width=4)
            m = box * 0.22
            if it.get("ok", True):   # drawn check mark (font has no ✓ glyph)
                d.line([(pad + m, ty + box * 0.52), (pad + box * 0.42, ty + box - m),
                        (pad + box - m, ty + m)], fill=black, width=max(4, box // 9))
            else:
                d.line([(pad + m, ty + m), (pad + box - m, ty + box - m)], fill=red, width=max(4, box // 9))
                d.line([(pad + m, ty + box - m), (pad + box - m, ty + m)], fill=red, width=max(4, box // 9))
            _text_block(d, (pad + box + 20, ty), str(it.get("text", "")), lambda s: mono(s),
                        inner - box - 20, 2, int(box * 0.75), black, max_h=rh - 6)
    elif kind == "checklist":               # black boxes + text, red checks (animated in motion.js)
        lay = checklist_layout(spec, w, h)
        hd = lay["heading"]
        if hd:
            f = anton(hd["px"])
            for k, l in enumerate(hd["lines"]):
                d.text((hd["x"], hd["y"] + k * hd["lh"]), l, font=f, fill=black)
        for r in lay["rows"]:
            b = r["box"]
            d.rectangle([r["bx"], r["by"], r["bx"] + b, r["by"] + b], outline=black, width=max(4, b // 12))
            f = anton(r["px"])
            for k, l in enumerate(r["lines"]):
                d.text((r["tx"], r["ty"] + k * r["lh"]), l, font=f, fill=black)
            draw_check(d, r["bx"], r["by"], b, red)
    elif kind == "mapping":                 # an analogy / definition: THIS -> THAT, one row each
        rows = (spec.get("rows") or [])[:4] or [{"from": "A", "to": "B"}]
        y = pad
        if spec.get("heading"):
            y = _text_block(d, (pad, y), str(spec["heading"]).upper(), anton, inner, 2, int(h * 0.12), black,
                            max_h=int(h * 0.26)) + 12
        n = len(rows)
        gap = 14
        rh = max(30, (h - y - pad - gap * (n - 1)) // n)
        aw = max(36, inner // 9)                       # arrow column
        bw = (inner - aw) // 2
        for k, r in enumerate(rows):
            ty = y + k * (rh + gap)
            for col, (txt, fill, ink) in enumerate(((r.get("from", ""), white, black), (r.get("to", ""), red, white))):
                bx = pad + col * (bw + aw)
                d.rectangle([bx + 6, ty + 6, bx + bw + 6, ty + rh + 6], fill=black)
                d.rectangle([bx, ty, bx + bw, ty + rh], fill=fill, outline=black, width=4)
                _text_block(d, (bx + 8, ty + 4), str(txt).upper(), anton, bw - 16, 2, int(rh * 0.5), ink,
                            center=True, max_h=rh - 8, vcenter=True)
            ax, cy = pad + bw + 8, ty + rh // 2
            d.polygon([(ax, cy - 12), (ax, cy + 12), (ax + aw - 16, cy)], fill=black)
    elif kind == "quote":
        y = pad
        y = _text_block(d, (pad, y), str(spec.get("heading", "")).upper(), anton, inner, 2,
                        int(min(h * 0.17, 130)), red, max_h=int(h * 0.4)) + 16
        quote = f'"{spec.get("text", "")}"'
        size = int(min(h * 0.08, 48))
        while size > 16:                    # shrink until the quote fits the space left
            f, lines = _fit(quote, lambda sz: mono(sz), inner - 28, 5, size)
            asc, desc = f.getmetrics()
            if y + len(lines) * (asc + desc) <= h - pad:
                break
            size -= 3
        d.rectangle([pad, y, pad + 8, h - pad], fill=black)
        _text_block(d, (pad + 28, y), quote, lambda sz: mono(sz), inner - 28, 5, size, black, max_h=h - pad - y)
    else:  # big_number
        value = str(spec.get("value", "?"))
        y = pad
        f, _ = _fit(value, anton, inner - int(h * 0.1), 1, int(h * 0.45), max_h=int(h * 0.5))
        layer = Image.new("RGBA", (int(f.getlength(value)) + 20, f.size + 30), (0, 0, 0, 0))
        ImageDraw.Draw(layer).text((0, 0), value, font=f, fill=red)
        layer = italic(layer)
        img.paste(layer, ((w - layer.width) // 2, y), layer)
        y += layer.height
        y = _text_block(d, (pad, y), str(spec.get("unit", "")).upper(), anton, inner, 1, int(h * 0.16), black,
                        center=True, max_h=int(h * 0.18)) + 8
        if spec.get("note"):
            _text_block(d, (pad, y), "> " + str(spec["note"]) + " _", lambda s: mono(s), inner, 2,
                        int(h * 0.07), black, center=True, max_h=max(20, h - pad - y))
    return img


# ------------------------------------------------------------------ terminal inserts (static)

def terminal_body(lines: list[dict], w: int, h: int) -> Image.Image:
    """Finished state of a terminal insert (the animated version is in assets/motion/motion.js):
    black body, '> ' red prompt before commands, dimmer output lines, red caret at the end.
    Lines are wrapped with motion_math.wrap_line and bottom-aligned (overflow scrolls off the top),
    so the PNG fallback matches the last frame of the animation."""
    from .motion_math import term_cols, wrap_line
    red, black, white = colors()
    img = Image.new("RGB", (max(w, 8), max(h, 8)), black)
    d = ImageDraw.Draw(img)
    pad = 26
    font_px = max(18, min(34, int((w - 2 * pad) / (0.6 * 24))))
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
