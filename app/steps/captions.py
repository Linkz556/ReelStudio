"""10. Synced captions -> captions.ass (Kdenlive subtitle track, editable there).

Captions stay in ONE place so they're easy to follow:
- every line is anchored to the same point (\\an5\\pos) - no margin/alignment drift
- short single-line groups (max `max_chars`), shrunk to fit if a word is long - never wraps
- no box or bar behind the words: a thick black outline keeps them readable
One event per word shows the group with the spoken word in red.
"""
from PIL import ImageFont

from ..core import FONTS, read_json, write_json
from ..timing import caption_events, caption_pages

DEFAULTS = {"y": 1400, "font_size": 112, "max_chars": 16, "max_words": 3, "max_width": 940}
BREAK_GAP = 0.35


def _ass_time(t: float) -> str:
    cs = max(int(round(t * 100)), 0)
    h, cs = divmod(cs, 360000)
    m, cs = divmod(cs, 6000)
    s, cs = divmod(cs, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _bgr(hex_color: str) -> str:
    c = hex_color.lstrip("#")
    return f"&H00{c[4:6]}{c[2:4]}{c[0:2]}&".upper()


def _clean(w: str) -> str:
    return w.upper().strip(".,!?;:\"'").replace("{", "(").replace("}", ")").replace("\\", "/")


def run(ctx) -> None:
    tl = read_json(ctx.out("assemble") / "timeline.json")
    st = ctx.settings["style"]
    cfg = {**DEFAULTS, **ctx.settings.get("captions", {})}
    words = [w for w in tl["words"] if _clean(w["w"])]
    font = ImageFont.truetype(str(FONTS / "Anton-Regular.ttf"), cfg["font_size"])

    def width(text: str) -> float:      # rendered width incl. italic slant + letter spacing
        return font.getlength(text) * 1.08 + 2 * len(text)

    # ---- group words into short single-line pages (invariants P1-P4 in app/timing.py)
    pages = caption_pages(words, _clean, cfg["max_words"], cfg["max_chars"], BREAK_GAP)

    red, white, black = _bgr(st["red"]), _bgr(st["white"]), _bgr(st["black"])
    x, y = 540, cfg["y"]
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,{st['display_font']},{cfg['font_size']},{white},{white},{black},{black},0,-1,0,0,100,100,2,0,1,5,0,5,0,0,0,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines = []
    sizes = []
    for p in pages:
        full = " ".join(_clean(w["w"]) for w in p)
        fs = cfg["font_size"]
        if width(full) > cfg["max_width"]:           # long word: shrink, never wrap or move
            fs = int(fs * cfg["max_width"] / width(full))
        sizes.append(fs)
    # one event per word, never overlapping (invariants E1-E3 in app/timing.py)
    events = caption_events(pages)
    n_words = sum(len(p) for p in pages)
    for st_, en, pi, wi in events:
        p = pages[pi]
        parts = [f"{{\\c{red}}}{_clean(x['w'])}{{\\c{white}}}" if j == wi else _clean(x["w"])
                 for j, x in enumerate(p)]
        lines.append(f"Dialogue: 1,{_ass_time(st_)},{_ass_time(en)},Default,,0,0,0,,"
                     f"{{\\an5\\pos({x},{y})\\fs{sizes[pi]}}}" + " ".join(parts))
    if len(events) < n_words:
        ctx.log(f"{n_words - len(events)} caption frame(s) skipped because word timings overlapped")

    out = ctx.dir / "captions.ass"
    out.write_text(header + "\n".join(lines) + "\n", encoding="utf-8")
    # same pages / sizes / events for the animated captions (Motion Graphics step)
    write_json(ctx.dir / "captions.json", {
        "y": y,
        "pages": [[_clean(w["w"]) for w in p] for p in pages], "sizes": sizes,
        "events": [list(e) for e in events]})
    ctx.log(f"{len(words)} words in {len(pages)} single-line groups, all anchored at ({x},{y}), no bar")
    ctx.artifact(out, "captions (.ass)")
