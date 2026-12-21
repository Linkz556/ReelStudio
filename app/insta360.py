"""Insta360 X-series footage (.insv / .lrv): the file-name, grouping, layout and stitch rules.

Pure functions (no IO, no ffmpeg) - app/insta360_io.py and steps/ingest.py do the reading and
writing. Every invariant here is property-tested in tests/test_insta360.py (Hypothesis).

What the camera writes (Insta360 manual, and a real shoot looked at on 2026-12-20):
    [VID|LRV]_YYYYMMDD_HHMMSS_<lens><proxy>_<seq>.[insv|lrv]
    lens 0 / 1 = the two lenses; proxy 0 = master, 1 = low-resolution proxy
    seen:    TWO  VID files (_00_ and _10_), one 2880x2880 fisheye each, + ONE LRV_..._11_ with
             both circles side by side at 1024x512 (lens 0 left) - so files are grouped by
             (date, time, seq) and never by the lens digits
    X4 / X5: expected ONE  VID_..._00_...insv  with both lenses  + one LRV (not seen yet)
    A recording made with ONE lens (not 360) has the same names and a flat 16:9 picture: it is
    told apart by its picture (classify_layout "flat") and goes down the ordinary path.
A file manager that copies a file onto itself adds " (2)" before the extension; that counter is
read as part of the name, so the copies pair with each other and not with the originals.
How the two lenses sit inside one file is not documented, so it is read from ffprobe
(classify_layout) and never assumed.

Invariants
  IN1  parse_name(format_name(x)) == x for every valid name; text that is not an Insta360 name
       gives None (it never raises).
  IN2  group_files puts every Insta360 name in exactly one group, and no other name in any.
  IN3  a group's proxy is never a VID; a group with a VID never uses an LRV as a master.
  IN4  grouping does not depend on the order of the names.
  IN5  classify_layout is total: whatever ffprobe printed, the answer is a layout ("flat" for
       an ordinary single-lens picture) or a ValueError whose message names the sizes it saw.
  I1   stitch_filter: for every layout the filter's output is labelled [v] and it holds
       exactly one v360.
  I2   equirect_size(w, h, cap) = (W, H) with W == 2 * H, both even, W <= max(cap, 4).
  I3   best_offset(a, b, max_lag) recovers a known shift of a signal within 1 sample, and is 0
       for identical signals.
  ST1  stitch_settings: whatever the settings file holds, every value is of its type and in
       range (the default otherwise).
  E1   inbox_entries: every name is in at most one entry; a plain video is its own entry; the
       files of an Insta360 group are one entry, named after its first master (the LRV when
       there is no master), and never an entry of their own.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Sequence

EXT = (".insv", ".lrv")
LAYOUTS = ("sbs", "two_streams", "two_files")      # the ways two fisheye lenses are stored (360 footage)
FLAT = "flat"                                      # one lens, an ordinary picture: not 360 footage

_NAME = re.compile(r"(VID|LRV)_(\d{8})_(\d{6})_([01])([01])_(\d{3,9})(?: \(([1-9]\d{0,3})\))?\.(insv|lrv)",
                   re.IGNORECASE | re.ASCII)


# --------------------------------------------------------------------------- names

@dataclass(frozen=True)
class InstaName:
    kind: str            # "VID" (a master) or "LRV" (the low-resolution proxy)
    date: str            # YYYYMMDD
    time: str            # HHMMSS
    lens: int            # 0 rear, 1 front
    proxy: int           # the camera's own master/proxy digit (kept so the name survives a round trip)
    seq: int
    ext: str             # ".insv" or ".lrv" (older cameras write their proxy as LRV_....insv)
    copy: int = 0        # the " (2)" a file manager adds to a copy; 0 = none


def parse_name(name) -> InstaName | None:
    """IN1: the parts of an Insta360 file name, or None for anything else."""
    if not isinstance(name, str):
        return None
    m = _NAME.fullmatch(name)
    if not m:
        return None
    return InstaName(m[1].upper(), m[2], m[3], int(m[4]), int(m[5]), int(m[6]),
                     "." + m[8].lower(), int(m[7] or 0))


def format_name(n: InstaName) -> str:
    """The file name the camera gives these parts (IN1: the inverse of parse_name)."""
    copy = f" ({n.copy})" if n.copy else ""
    return f"{n.kind}_{n.date}_{n.time}_{n.lens}{n.proxy}_{n.seq:03d}{copy}{n.ext}"


def is_insta360(name) -> bool:
    """Does the name end in .insv / .lrv (camera-named or renamed)?"""
    return isinstance(name, str) and name.lower().endswith(EXT)


# --------------------------------------------------------------------------- groups

@dataclass(frozen=True)
class Group:
    """One recording: its master file(s) and its proxy."""
    key: tuple                       # (date, time, seq, copy)
    masters: tuple[str, ...]         # VID files, sorted by lens
    proxy: str | None                # the LRV, when there is one
    extras: tuple[str, ...] = ()     # further LRVs of the same recording (moved along, not used)

    @property
    def files(self) -> tuple[str, ...]:
        return self.masters + ((self.proxy,) if self.proxy else ()) + self.extras

    @property
    def name(self) -> str:
        """What the recording is called in the Inbox list: its first master, else its LRV."""
        return self.masters[0] if self.masters else self.proxy or ""

    @property
    def lenses(self) -> tuple[int, ...]:
        return tuple(sorted({parse_name(m).lens for m in self.masters}))

    @property
    def waiting_for(self) -> str | None:
        """Why this recording cannot be queued yet, or None when it can. An X3 writes one file per
        lens: the front-lens file (_10_) alone is half a recording."""
        if self.masters and 0 not in self.lenses:
            return "waiting for the other lens file (_00_) of this recording"
        return None

    @property
    def badge(self) -> str:
        """What the recording is made of. (Whether it is 360 footage is only known once ingest
        has looked at the picture: the same names are used for single-lens recordings.)"""
        if not self.masters:
            return "Insta360 · LRV only (low quality)"
        what = "VID" if len(self.masters) == 1 else f"{len(self.masters)} lenses"
        return f"Insta360 · {what}" + ("+LRV" if self.proxy else "")


def group_files(names: Iterable) -> list[Group]:
    """IN2-IN4: the recordings among `names`, sorted by key. Names that are not Insta360 names
    are left out; the same name given twice counts once."""
    by_key: dict[tuple, list[tuple[InstaName, str]]] = {}
    for name in sorted({n for n in names if isinstance(n, str)}):
        p = parse_name(name)
        if p is not None:
            by_key.setdefault((p.date, p.time, p.seq, p.copy), []).append((p, name))
    out = []
    for key in sorted(by_key):
        rows = sorted(by_key[key], key=lambda r: (r[0].lens, r[0].proxy, r[1]))
        masters = tuple(n for p, n in rows if p.kind == "VID")
        proxies = [n for p, n in rows if p.kind == "LRV"]
        out.append(Group(key, masters, proxies[0] if proxies else None, tuple(proxies[1:])))
    return out


# --------------------------------------------------------------------------- the Inbox list

@dataclass(frozen=True)
class Entry:
    """One line of the Inbox list = one project when it is run."""
    name: str                        # the file the entry is called after
    files: tuple[str, ...]           # every file it owns (one for a plain video)
    masters: tuple[str, ...] = ()
    proxy: str | None = None
    insta360: bool = False
    badge: str = ""
    waiting_for: str | None = None   # not None: listed as waiting, never queued

    @property
    def group(self) -> dict | None:
        """What a project stores about its Insta360 files (project.json "insta360")."""
        return {"masters": list(self.masters), "proxy": self.proxy, "extras":
                [f for f in self.files if f not in self.masters and f != self.proxy],
                "layout": None} if self.insta360 else None


def inbox_entries(names: Iterable[str], video_ext: Iterable[str]) -> list[Entry]:
    """E1: plain videos as they are, the files of one Insta360 recording as one entry.
    A .insv / .lrv whose name the camera did not write (it was renamed) cannot be paired: it is
    an entry of its own - a master for .insv, a proxy-only recording for .lrv."""
    exts = tuple(e.lower() for e in video_ext)
    names = sorted({n for n in names if isinstance(n, str) and n.lower().endswith(exts)})
    out: list[Entry] = []
    for g in group_files(names):
        out.append(Entry(g.name, g.files, g.masters, g.proxy, True, g.badge, g.waiting_for))
    grouped = {f for e in out for f in e.files}
    for n in names:
        if n in grouped:
            continue
        if n.lower().endswith(".insv"):
            out.append(Entry(n, (n,), (n,), None, True, "Insta360 · VID"))
        elif n.lower().endswith(".lrv"):
            out.append(Entry(n, (n,), (), n, True, "Insta360 · LRV only (low quality)"))
        else:
            out.append(Entry(n, (n,)))
    return sorted(out, key=lambda e: e.name)


# --------------------------------------------------------------------------- layouts

def _sizes(streams) -> list[tuple[int, int]]:
    """(width, height) of every real video stream in one file's ffprobe stream list."""
    out = []
    for s in streams if isinstance(streams, (list, tuple)) else []:
        if not isinstance(s, dict) or s.get("codec_type") != "video":
            continue
        disp = s.get("disposition")
        if isinstance(disp, dict) and disp.get("attached_pic") == 1:       # a thumbnail, not footage
            continue
        w, h = s.get("width"), s.get("height")
        if all(isinstance(v, int) and not isinstance(v, bool) and 16 <= v <= 16384 for v in (w, h)):
            out.append((w, h))
    return out


def _square(size: tuple[int, int]) -> bool:
    return 0.9 <= size[0] / size[1] <= 1.1


def classify_layout(files) -> str:
    """IN5: how the two lenses are stored. `files`: one ffprobe stream list per master file.
      "sbs"          one file, one video stream twice as wide as high (two circles side by side)
      "two_streams"  one file, two square video streams of one size (one per lens)
      "two_files"    two files, one square video stream each, of one size (X3)
      "flat"         one file, one video stream that is neither: a single-lens recording
                     (16:9, 9:16, 4:3 ...), an ordinary video and not 360 footage
    Anything else raises ValueError naming the sizes it saw."""
    per_file = [_sizes(f) for f in files] if isinstance(files, (list, tuple)) else []
    if len(per_file) == 1 and len(per_file[0]) == 1 and 1.8 <= per_file[0][0][0] / per_file[0][0][1] <= 2.2:
        return "sbs"
    if len(per_file) == 1 and len(per_file[0]) == 2 and per_file[0][0] == per_file[0][1] and _square(per_file[0][0]):
        return "two_streams"
    if len(per_file) == 2 and all(len(f) == 1 for f in per_file) and per_file[0] == per_file[1] \
            and _square(per_file[0][0]):
        return "two_files"
    if len(per_file) == 1 and len(per_file[0]) == 1 and not _square(per_file[0][0]):
        return FLAT
    saw = "; ".join(f"file {i + 1}: " + (", ".join(f"{w}x{h}" for w, h in f) or "no video stream")
                    for i, f in enumerate(per_file)) or "no files"
    hint = (" - one square video looks like ONE lens of a two-file recording (X3): drop the other lens file "
            "(_00_ / _10_) in as well" if len(per_file) == 1 and len(per_file[0]) == 1 and _square(per_file[0][0]) else "")
    raise ValueError(f"this is not a dual-fisheye layout ReelStudio knows ({saw}){hint}")


def fisheye_size(layout: str, files) -> tuple[int, int]:
    """Size of the side-by-side dual-fisheye picture the layout gives (both circles in one frame)."""
    w, h = _sizes(files[0])[0]
    return (w, h) if layout == "sbs" else (2 * w, h)


# --------------------------------------------------------------------------- settings

DEFAULTS = {"fisheye_fov": 195.0, "swap_lenses": False, "yaw": 0.0, "pitch": 0.0, "roll": 0.0,
            "view_vfov": 80.0, "wide_vfov": 110.0, "max_width": 7680, "analysis": "auto"}
_CHOICES = {"analysis": ("auto", "proxy", "master")}
_RANGES = {"fisheye_fov": (150.0, 240.0), "yaw": (-360.0, 360.0), "pitch": (-180.0, 180.0), "roll": (-360.0, 360.0),
           "view_vfov": (30.0, 120.0), "wide_vfov": (30.0, 150.0), "max_width": (640, 16384)}


def stitch_settings(settings) -> dict:
    """ST1: the "insta360" section of the settings with every value usable: a missing, mistyped or
    out-of-range value is the default (the settings file is hand-edited, so it is input).
      fisheye_fov  degrees each lens sees, counted across the whole square picture (195 lines
                   the seam up on a real two-file recording, measured 2026-12-20)
      swap_lenses  the other lens is the front one
      yaw/pitch/roll  turn the stitched sphere (a camera that was mounted tilted or backwards)
      view_vfov    degrees the 9:16 reel shows from top to bottom
      wide_vfov    the widest that picture may open when the talker cannot be named (a wide shot
                   of the likely people; 110: beyond that the picture is mostly stretch and hand)
      max_width    widest 360 picture kept (the full 8K is 7680)
      analysis     what faces are looked for on: "proxy" (the camera's .lrv), "master" (a small
                   copy of the stitched master) or "auto" (the proxy when it is big enough)"""
    given = settings.get("insta360") if isinstance(settings, dict) else None
    given = given if isinstance(given, dict) else {}
    out = dict(DEFAULTS)
    for key, default in DEFAULTS.items():
        v = given.get(key)
        if isinstance(default, str):
            if isinstance(v, str) and v in _CHOICES[key]:
                out[key] = v
            continue
        if isinstance(default, bool):
            if isinstance(v, bool):
                out[key] = v
            continue
        if isinstance(v, bool) or not isinstance(v, (int, float)) or v != v:
            continue
        lo, hi = _RANGES[key]
        if lo <= v <= hi:
            out[key] = int(v) if isinstance(default, int) else float(v)
    return out


# --------------------------------------------------------------------------- stitching

def _num(x: float) -> str:
    return f"{float(x):.4f}".rstrip("0").rstrip(".")


def stitch_filter(layout: str, fov: float = 193.0, yaw: float = 0.0, pitch: float = 0.0, roll: float = 0.0,
                  swap: bool = False, size: tuple[int, int] | None = None, fps: float | None = None) -> str:
    """I1: the ffmpeg filter graph that turns the master(s) into one equirect picture, [v].
    Inputs: "sbs" and "two_streams" read input 0; "two_files" reads inputs 0 and 1 (lens 0, lens 1).
    swap: the other lens is the front one (the first circle goes to the right half).
    size: (W, H) of the equirect; fps: constant frame rate of the result."""
    if layout not in LAYOUTS:
        raise ValueError(f"no two lenses to stitch in layout {layout!r} (known: {', '.join(LAYOUTS)})")
    if layout == "sbs":
        head = ("[0:v:0]split[s0][s1];[s0]crop=iw/2:ih:0:0[l];[s1]crop=iw/2:ih:iw/2:0[r];[r][l]hstack[df];[df]"
                if swap else "[0:v:0]")
    else:
        a, b = ("[0:v:0]", "[0:v:1]") if layout == "two_streams" else ("[0:v:0]", "[1:v:0]")
        if swap:
            a, b = b, a
        head = f"{a}{b}hstack[df];[df]"
    v360 = (f"v360=input=dfisheye:output=equirect:ih_fov={_num(fov)}:iv_fov={_num(fov)}"
            f":yaw={_num(yaw)}:pitch={_num(pitch)}:roll={_num(roll)}")
    if size:
        v360 += f":w={int(size[0])}:h={int(size[1])}"
    tail = (f",fps={_num(fps)}" if fps else "") + ",format=yuv420p"
    return f"{head}{v360}{tail}[v]"


def equirect_size(w_in: int, h_in: int, cap: int = 7680) -> tuple[int, int]:
    """I2: size of the equirect made from a side-by-side dual-fisheye picture of w_in x h_in.
    Each circle is h_in across and covers a little over 180 degrees, so 360 degrees is two of
    them: as wide as the two circles, never wider than `cap` (settings insta360.max_width)."""
    w = max(4, min(int(w_in), 2 * int(h_in), int(cap)))
    w -= w % 4                                   # W = 2H with H even
    return w, w // 2


def audio_filter(channels: int) -> tuple[str, str]:
    """(ffmpeg -af filter, what it does in words). The camera records stereo, or 4 channels of
    ambisonics (first channel W = every direction equally): 4 channels -> W on both sides,
    anything else -> a normal stereo downmix."""
    if channels == 4:
        return "pan=stereo|c0=c0|c1=c0", "4 channels (ambisonic): channel 0 (W, all directions) on both sides"
    return "aformat=channel_layouts=stereo", f"{channels} channel(s): downmixed to stereo"


def best_offset(a, b, max_lag: int) -> int:
    """I3: how many samples later `b` plays what `a` plays: b[n + d] ~ a[n], |d| <= max_lag.
    The peak of the cross-correlation; of equal peaks, the smallest shift. 0 when either signal
    is empty or silent."""
    import numpy as np
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    max_lag = max(0, min(int(max_lag), max(a.size, b.size) - 1))
    if a.size == 0 or b.size == 0 or not a.any() or not b.any():
        return 0
    a, b = a - a.mean(), b - b.mean()
    n = 1 << int(np.ceil(np.log2(a.size + b.size)))
    corr = np.fft.irfft(np.fft.rfft(b, n) * np.conj(np.fft.rfft(a, n)), n)     # corr[d] = sum b[n + d] a[n]
    lags = sorted(range(-max_lag, max_lag + 1), key=abs)
    vals = np.array([corr[d % n] for d in lags])
    best = float(vals.max())
    tol = 1e-9 * max(1.0, abs(best))
    return int(next(d for d, v in zip(lags, vals) if v >= best - tol))


def analyse_on(choice: str, proxy_width: int | None, want: int) -> str:
    """"proxy" or "master": what faces are looked for on. proxy_width: how wide the proxy is as a
    360 picture (None: there is no usable proxy); want: the width faces are looked for at.
    A real proxy is 1024 wide - under 3 pixels per degree, a face across the room is 25 pixels and
    its mouth a smudge - so "auto" only takes a proxy that is at least `want` wide."""
    if proxy_width is None or choice == "master":
        return "master"
    return "proxy" if choice == "proxy" or proxy_width >= want else "master"


def proxy_plan(master_s: float, proxy_s: float, offset_s: float | None, tol: float = 0.5) -> tuple[str, float]:
    """What to analyse faces on: ("proxy", shift) to use the LRV moved `shift` seconds onto the
    master's timeline, or ("master", 0.0) to fall back to a downscale of the master.
    Same length (within tol): the proxy as it is. Different: only with a measured audio offset
    that explains the difference (|offset| <= difference + tol)."""
    diff = abs(master_s - proxy_s)
    if diff <= tol:
        return "proxy", 0.0
    if offset_s is not None and abs(offset_s) <= diff + tol:
        return "proxy", float(offset_s)
    return "master", 0.0

