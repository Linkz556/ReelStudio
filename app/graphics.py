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
    iw, ih = w - 2 * BORDER, h - TITLE_H - BORDER - BORDER // 2
    if iw >= 1 and ih >= 1:
        out.paste(cover(img, iw, ih), (BORDER, TITLE_H + BORDER // 2))
    return out


def overlay_canvas(img: Image.Image, layout: str, label: str, rect=None) -> Image.Image:
    """The full-frame transparent layer with `img` in its window at `rect` (or the layout's spot).
    Invariant OC1: total - any rect (tiny, zero, negative, partly or wholly off the frame) gives
    an image of exactly (W, H); the window is clipped to the frame."""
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
    Never returns lines that overflow: at the minimum size, extra text is cut with '…'.
    Total for any box (F4): a box too narrow for even '…' gives empty lines, a box lower than
    one line of min_size text still gives one line - callers that care check _room first."""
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


def _text_block(d, xy, text, font_fn, max_w, max_lines, start, fill, center=False,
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


MIN_TEXT = 16                    # px: the smallest font _fit uses; below this nothing is readable
MIN_TEXT_W = 3 * MIN_TEXT        # px: the narrowest box that still holds a few letters
FLOW_GAPS = (40, 32, 24, 16)     # px between flow boxes: the planned gap first, then tighter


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


def _room(font_fn, max_w, max_h) -> bool:
    """A box that holds at least one line of the smallest readable text."""
    return max_w >= MIN_TEXT_W and max_h >= _line_h(font_fn)


def _whole(text, font_fn, max_w, max_lines: int, max_h) -> bool:
    """True when ALL of `text` shows (no '…') at the smallest readable size inside the box."""
    if not _room(font_fn, max_w, max_h):
        return False
    f = font_fn(MIN_TEXT)
    lines = _wrap(str(text).split(), f, max_w)
    return (len(lines) <= max_lines and all(f.getlength(l) <= max_w for l in lines)
            and len(lines) * _line_h(font_fn) <= max_h)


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


def flow_layout(steps: list[str], w: int, h: int, pad: int) -> dict | None:
    """Box geometry of a flow diagram in a w x h body, or None when it cannot be read there.

    Candidates, in order: the orientation the shape asks for (stacked when the body is tall or
    side-by-side boxes would be under 190 px wide) with gaps 40, 32, 24, 16; then the other
    orientation with the same gaps. Every step is kept - a flow with a step missing says
    something else.
    Invariants (tests/test_diagram_fit.py):
      FL1  the result is None or a candidate whose boxes all lie inside the body and whose text
           area holds one line of MIN_TEXT px text (_room)
      FL2  if some candidate shows every step in full at >= MIN_TEXT px (_whole), the first such
           candidate is returned
      FL3  otherwise the planned layout (first candidate) if it is readable - a long step is cut
           with '…' there, as it always was - else None. A tightened layout is only ever used
           when it shows everything: windows that drew before draw the same now
    """
    n = len(steps)
    inner = w - 2 * pad
    if n < 1 or inner < 1:
        return None

    def inset(gap):                 # text keeps 8 px from the box edge, 6 px once gaps are tightened
        return 8 if gap == FLOW_GAPS[0] else 6

    def stacked(gap):
        bh = (h - 2 * pad - gap * (n - 1)) // n
        return {"vertical": True, "gap": gap, "bw": inner, "bh": bh, "y": pad,
                "tw": inner - 28, "th": bh - 2 * inset(gap), "lines": 2}

    def side(gap):
        bw = (inner - gap * (n - 1)) // n
        bh = int(h * 0.5)
        return {"vertical": False, "gap": gap, "bw": bw, "bh": bh, "y": (h - bh) // 2,
                "tw": bw - 20, "th": bh - 2 * inset(gap) - 4, "lines": 3}

    tall = h > w * 0.9 or (inner - FLOW_GAPS[0] * (n - 1)) / n < 190
    cands = [f(g) for f in ((stacked, side) if tall else (side, stacked)) for g in FLOW_GAPS]
    for c in cands:
        if all(_whole(s, anton, c["tw"], c["lines"], c["th"]) for s in steps):
            return c
    return cands[0] if _room(anton, cands[0]["tw"], cands[0]["th"]) else None


def diagram(spec: dict, w: int, h: int) -> Image.Image | None:
    """Poster-style diagram (real text, no AI): big_number | comparison | flow | list | mapping |
    checklist | quote, drawn as a w x h window body. Returns None when it does not fit.

    The window rect comes from face-avoiding placement (place()), so the body can be as small as
    168 x 111. A diagram that cannot be read there is not drawn at all: the caller drops it.
    Before giving up the layout gets tighter: flow gaps shrink, then the flow turns the other
    way (flow_layout); comparison / list / mapping leave their heading out (the window title
    already names the diagram), mapping also tightens its row gap. The first layout that shows
    every text in full wins; if none does, the planned one is used when it is readable (long
    text is cut with '…' there, as before). A tightened layout is never used with cut text - a
    small diagram of cut words tells the viewer nothing.
    Invariants (tests/test_diagram_fit.py):
      DG1  total: never raises, for any w, h (zero and negative too) and any spec
           clean_diagram can return
      DG2  every rectangle drawn has x0 <= x1, y0 <= y1 and lies inside the w x h canvas (_box)
      DG3  the result is None or an image of exactly (w, h)
      DG4  None means "does not fit": the planned layout cannot hold one line of MIN_TEXT px text
           per box, no tightened layout shows every text in full, or a box would leave the canvas. overlay_check then drops that window with an audit
           decision and carries on - a diagram never fails the step
      DG5  nothing that drew before is lost: every clean spec fits the planned layouts at full
           size (LAYOUTS, not "full")
    """
    try:
        w, h = int(w), int(h)
    except (TypeError, ValueError):
        return None
    if not isinstance(spec, dict) or w < 1 or h < 1:
        return None
    try:
        return _draw_diagram(spec, w, h)
    except _NoFit:
        return None


def _draw_diagram(spec: dict, w: int, h: int) -> Image.Image:
    red, black, white = colors()
    size = (w, h)
    img = Image.new("RGB", size, white)
    d = ImageDraw.Draw(img)
    pad = max(24, w // 18)
    kind = spec.get("type", "big_number")
    inner = w - 2 * pad
    _need(inner >= MIN_TEXT_W and h >= MIN_TEXT)
    heading = str(spec.get("heading") or "").upper()

    def head(font_fn, max_lines, start, max_h, after):
        """(font, lines, y below the heading) - or None when the heading has no room."""
        if not heading or not _room(font_fn, inner, max_h):
            return None
        f, lines = _fit(heading, font_fn, inner, max_lines, start, max_h=max_h)
        return f, lines, pad + _line_h(font_fn, f.size) * len(lines) + after

    def pick(options):
        """(planned?, option) pairs, each option once. An option is a heading (or None) or a
        tuple starting with one; the planned layout is the first - if it has the heading the spec
        asks for (a heading with no room leaves only tightened layouts)."""
        seen = []
        for o in options:
            if o not in seen:
                seen.append(o)
                hd = o[0] if isinstance(o, tuple) and len(o) == 2 else o
                yield len(seen) == 1 and (hd is not None) == bool(heading), o

    def choose(options, measure):
        """measure(option) -> (geometry, readable, everything shown in full). Like flow_layout:
        the first option that shows everything, else the planned one if readable, else no fit."""
        fallback = None
        for planned, o in pick(options):
            geo, room, whole = measure(o)
            if room and whole:
                return geo
            if planned and room:
                fallback = geo
        _need(fallback is not None)
        return fallback

    def draw_head(hd):
        f, lines, _ = hd
        lh = _line_h(lambda s: f, f.size)
        for k, l in enumerate(lines):
            d.text((pad, pad + k * lh), l, font=f, fill=black)

    if kind == "comparison":
        items = _dicts(spec.get("items"), "label")[:3] or [{"label": "A", "value": 1}, {"label": "B", "value": 2}]
        vmax = max(_num(i.get("value", 1)) for i in items) or 1
        rows = len(items)
        texts = any(i.get("text") for i in items)

        def measure(hd):
            y = hd[2] if hd else pad
            rh = (h - y - pad) // rows
            bh = int(rh * 0.32)
            return ((hd, y, rh),
                    _room(anton, inner, int(rh * 0.46)) and bh >= (MIN_TEXT + 2 if texts else 8),
                    all(_whole(str(i.get("label", "")).upper(), anton, inner, 1, int(rh * 0.46))
                        and (not i.get("text") or _whole(i["text"], _mono, inner - 20, 1, bh)) for i in items))

        hd, y, rh = choose((head(_mono, 1, 34, int(h * 0.18), 10), None), measure)
        if hd:
            draw_head(hd)
        for k, it in enumerate(items):
            ty = y + k * rh
            _text_block(d, (pad, ty), str(it.get("label", "")).upper(), anton, inner, 1, int(rh * 0.38), black,
                        max_h=int(rh * 0.46))
            bw = min(inner, int(inner * _num(it.get("value", 0)) / vmax))
            by = ty + int(rh * 0.48)
            bh = int(rh * 0.32)
            _box(d, size, [pad, by, pad + inner, by + bh], outline=black, width=4)
            _box(d, size, [pad, by, pad + max(bw, 8), by + bh], fill=red if k == rows - 1 else black)
            if it.get("text"):
                f, tl = _fit(str(it["text"]), _mono, inner - 20, 1, max(16, int(bh * 0.5)), max_h=bh)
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
        lay = flow_layout(steps, w, h, pad)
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
                _text_block(d, (x + 14, y + (bh - lay["th"]) // 2), s, anton, lay["tw"], 2, int(bh * 0.6), ink,
                            center=True, max_h=lay["th"], vcenter=True)
                if k < n - 1:
                    cx = w // 2
                    d.polygon([(cx - tip, y + bh + min(10, gap // 3)), (cx + tip, y + bh + min(10, gap // 3)),
                               (cx, y + bh + gap - min(4, gap // 8))], fill=black)
            else:
                _text_block(d, (x + 10, y + (bh - lay["th"]) // 2), s, anton, lay["tw"], 3, int(bh * 0.3), ink,
                            center=True, max_h=lay["th"], vcenter=True)
                if k < n - 1:
                    ax = x + bw + 6
                    d.polygon([(ax, h // 2 - tip + 2), (ax, h // 2 + tip - 2), (ax + gap - 10, h // 2)], fill=black)
    elif kind == "list":
        items = _dicts(spec.get("items"), "text")[:4] or [{"text": spec.get("heading", ""), "ok": True}]

        def measure(hd):
            y = hd[2] if hd else pad
            rh = (h - y - pad) // len(items)
            box = int(min(rh * 0.55, 60))
            return ((hd, y, rh, box), box >= 14 and _room(_mono, inner - box - 20, rh - 6),
                    all(_whole(i.get("text", ""), _mono, inner - box - 20, 2, rh - 6) for i in items))

        hd, y, rh, box = choose((head(anton, 2, int(h * 0.14), int(h * 0.3), 14), None), measure)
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
            _text_block(d, (pad + box + 20, ty), str(it.get("text", "")), _mono,
                        inner - box - 20, 2, int(box * 0.75), black, max_h=rh - 6)
    elif kind == "checklist":               # black boxes + text, red checks (animated in motion.js)
        # the animated window lays the same spec out with checklist_layout, so nothing is left
        # out here: it fits as planned or not at all
        lay = checklist_layout(spec, w, h)
        hd = lay["heading"]
        _need(lay["rows"])
        _need(hd is None or hd["y"] + hd["lh"] * len(hd["lines"]) <= lay["rows"][0]["y"])
        for r in lay["rows"]:
            _need(r["y"] + r["h"] <= h and r["box"] >= 14 and w - pad - r["tx"] >= MIN_TEXT_W
                  and r["lh"] * len(r["lines"]) <= r["h"] + 1)
        if hd:
            f = anton(hd["px"])
            for k, l in enumerate(hd["lines"]):
                d.text((hd["x"], hd["y"] + k * hd["lh"]), l, font=f, fill=black)
        for r in lay["rows"]:
            b = r["box"]
            _box(d, size, [r["bx"], r["by"], r["bx"] + b, r["by"] + b], outline=black, width=max(4, b // 12))
            f = anton(r["px"])
            for k, l in enumerate(r["lines"]):
                d.text((r["tx"], r["ty"] + k * r["lh"]), l, font=f, fill=black)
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
            return ((hd, y, gap, rh), _room(anton, bw - 16, rh - 8),
                    all(_whole(str(r.get(k, "")).upper(), anton, bw - 16, 2, rh - 8)
                        for r in rows for k in ("from", "to")))

        hd, y, gap, rh = choose([(hd, gap) for hd in (head(anton, 2, int(h * 0.12), int(h * 0.26), 12), None)
                                 for gap in (14, 8)], measure)
        if hd:
            draw_head(hd)
        for k, r in enumerate(rows):
            ty = y + k * (rh + gap)
            for col, (txt, fill, ink) in enumerate(((r.get("from", ""), white, black), (r.get("to", ""), red, white))):
                bx = pad + col * (bw + aw)
                _box(d, size, [bx + 6, ty + 6, bx + bw + 6, ty + rh + 6], fill=black)
                _box(d, size, [bx, ty, bx + bw, ty + rh], fill=fill, outline=black, width=4)
                _text_block(d, (bx + 8, ty + 4), str(txt).upper(), anton, bw - 16, 2, int(rh * 0.5), ink,
                            center=True, max_h=rh - 8, vcenter=True)
            ax, cy = pad + bw + 8, ty + rh // 2
            d.polygon([(ax, cy - 12), (ax, cy + 12), (ax + aw - 16, cy)], fill=black)
    elif kind == "quote":
        y = pad
        if heading:
            _need(_room(anton, inner, int(h * 0.4)))
            y = _text_block(d, (pad, y), heading, anton, inner, 2,
                            int(min(h * 0.17, 130)), red, max_h=int(h * 0.4)) + 16
        _need(_room(_mono, inner - 28, h - pad - y))
        quote = f'"{spec.get("text", "")}"'
        size_px = int(min(h * 0.08, 48))
        while size_px > 16:                 # shrink until the quote fits the space left
            f, lines = _fit(quote, _mono, inner - 28, 5, size_px)
            asc, desc = f.getmetrics()
            if y + len(lines) * (asc + desc) <= h - pad:
                break
            size_px -= 3
        _box(d, size, [pad, y, pad + 8, h - pad], fill=black)
        _text_block(d, (pad + 28, y), quote, _mono, inner - 28, 5, size_px, black, max_h=h - pad - y)
    else:  # big_number
        value = str(spec.get("value", "?"))
        y = pad
        num_w = inner - int(h * 0.1)
        _need(_room(anton, num_w, int(h * 0.5)))
        f, _ = _fit(value, anton, num_w, 1, int(h * 0.45), max_h=int(h * 0.5))
        _need(f.getlength(value) <= num_w)              # the number itself is never cut
        layer = Image.new("RGBA", (int(f.getlength(value)) + 20, f.size + 30), (0, 0, 0, 0))
        ImageDraw.Draw(layer).text((0, 0), value, font=f, fill=red)
        layer = italic(layer)
        img.paste(layer, ((w - layer.width) // 2, y), layer)
        y += layer.height
        _need(y <= h)
        if spec.get("unit"):
            unit_h = min(max(int(h * 0.18), _line_h(anton)), h - y)
            _need(_room(anton, inner, unit_h))
            y = _text_block(d, (pad, y), str(spec["unit"]).upper(), anton, inner, 1, int(h * 0.16), black,
                            center=True, max_h=unit_h)
        y += 8
        if spec.get("note") and _room(_mono, inner, h - pad - y):     # the note is extra: no room, no note
            _text_block(d, (pad, y), "> " + str(spec["note"]) + " _", _mono, inner, 2,
                        int(h * 0.07), black, center=True, max_h=h - pad - y)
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
