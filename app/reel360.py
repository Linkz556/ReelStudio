"""A reel out of 360 footage WITHOUT stitching the recording: which frames of the camera's files a
clip is made of, how ffmpeg reads exactly those, and how the 9:16 view is steered frame by frame.

Stitching a whole recording into one 360 video cost more than everything else together (12 minutes
of two 2880x2880 lenses: about 28 minutes on 20 cores and 21 GB), and most of it was never looked
at: a reel shows a seventh of the sphere, for a minute or two of the recording. So nothing is
stitched up front. A 360 clip is a list of PIECES of the camera's own files, and the only pixels
ever computed are the ones a step needs:
  - Reframe looks for faces on ~6 frames a second of the clip's pieces (steps/reframe.py), and
  - renders the 1080x1920 view straight from the two fisheye pictures, one resampling, with
    ffmpeg's v360 filter steered by a list of timed commands (sendcmd).

Pure functions (no IO, no ffmpeg) - app/insta360_io.py runs what is built here. Every invariant
is property-tested in tests/test_reel360.py (Hypothesis); that ffmpeg does what the graphs and
commands say is checked against the filter itself in tests/test_sphere_fisheye.py.

Pieces
  A piece is [fs, fe): frames of the masters, counted on the masters' own frame grid (frame n is
  shown at n / rate seconds; rate is the camera's, e.g. 30000/1001). A clip's pieces are sorted
  and do not overlap; the clip plays them one after the other, so clip frame m is one master frame.

Invariants
  PT1  to_master is strictly increasing over the clip's frames, always inside a piece, and hits
       every frame of every piece exactly once
  PT2  to_clip(to_master(m)) == m, and to_clip is None exactly for frames in no piece
  PT3  master_time / clip_time are each other's inverse on the clip, strictly increasing, and
       agree with to_master on whole frames (clip time m / rate <-> master time to_master(m) / rate)
  PT4  seeks: the frames whose time lies in [start, start + length) of piece k's seek are exactly
       fs .. fe - 1 - with half a frame to spare on either side, so the rounding of a printed
       number can never move a cut
  SM1  samples: every `every`-th clip frame from 0, each inside the clip; sample_phases gives each
       piece the count-from that picks exactly those frames when the piece is read on its own
  OP1  out_plan: the pieces' shares of the reel's frames follow each other without a gap from
       frame 0, add up to the reel's length (the clip's length at the output rate, rounded), and
       every piece starts within half an output frame of where its sound starts
  CS1  held: at every output frame the view in force is within `still` degrees of the camera
       path's view (yaw the short way round, pitch, field of view), and equal to it at the frame
       where it was set
  CS2  cuts stay cuts: where the camera path jumps by more than 2 x still between two frames,
       the new view is set exactly AT the later frame - never a frame early, never late
  CS3  commands: replaying them from the first view gives, at every frame, exactly the numbers of
       the view in force (only what changed is sent: each command makes v360 rebuild its table)
  CS4  sendcmd: every command line is timed half a frame BEFORE its frame, strictly after the
       frame before it, and the times strictly increase
  CS5  piece_changes: the pieces are rendered one after the other, each with its own share of
       the view changes; played back in order they are the view in force of the whole reel,
       frame for frame

The pieces are read ONE AT A TIME (one ffmpeg run each, their frames piped into one encoder): a
decoder of a 2880x2880 lens holds hundreds of megabytes, and a clip of eight pieces opened all
at once (two lenses each) took 12-14 GB of memory - more than the full stitch it replaces.
"""
from __future__ import annotations

import math
from fractions import Fraction
from typing import Sequence

from . import sphere
from .speaker import crop_at, zoom_at

STILL_DEG = 0.05          # the view is left alone while the camera path moved less than this (a pixel is 0.04)
MIN_VFOV, MAX_VFOV = 10.0, 150.0


# --------------------------------------------------------------------------- pieces

def frame_rate(streams) -> Fraction | None:
    """The exact frame rate of the first video stream ffprobe listed ("30000/1001"), or None."""
    for s in streams if isinstance(streams, (list, tuple)) else []:
        if not isinstance(s, dict) or s.get("codec_type") != "video":
            continue
        for key in ("r_frame_rate", "avg_frame_rate"):
            num, _, den = str(s.get(key) or "").partition("/")
            try:
                rate = Fraction(int(num), int(den or 1))
            except (ValueError, ZeroDivisionError):
                continue
            if 1 <= rate <= 1000:
                return rate
    return None


def frame_count(streams, rate: Fraction, duration: float) -> int:
    """How many frames the first video stream holds: what ffprobe counted, else length x rate."""
    for s in streams if isinstance(streams, (list, tuple)) else []:
        if isinstance(s, dict) and s.get("codec_type") == "video":
            try:
                n = int(s.get("nb_frames"))
            except (TypeError, ValueError):
                n = 0
            if n > 0:
                return n
            break
    return max(0, int(math.floor(duration * rate + 1e-6)))


def normal(pieces) -> list[list[int]]:
    """The pieces as [[fs, fe], ...] of whole numbers, or a ValueError saying what is wrong:
    every piece holds at least one frame, they are sorted and do not overlap."""
    out: list[list[int]] = []
    for p in pieces if isinstance(pieces, (list, tuple)) else []:
        if not (isinstance(p, (list, tuple)) and len(p) == 2
                and all(isinstance(v, int) and not isinstance(v, bool) for v in p)):
            raise ValueError(f"a piece must be [first frame, frame after the last], not {p!r}")
        fs, fe = p
        if fs < 0 or fe <= fs or (out and fs < out[-1][1]):
            raise ValueError(f"pieces must be sorted, apart and not empty: {list(pieces)!r}")
        out.append([fs, fe])
    if not out:
        raise ValueError("a clip needs at least one piece")
    return out


def clip_frames(pieces: Sequence[Sequence[int]]) -> int:
    return sum(fe - fs for fs, fe in pieces)


def to_master(pieces: Sequence[Sequence[int]], m: int) -> int:
    """PT1: the master frame shown as clip frame m (0 <= m < clip_frames)."""
    left = m
    for fs, fe in pieces:
        if left < fe - fs:
            return fs + left
        left -= fe - fs
    raise IndexError(f"clip frame {m} is outside the clip ({clip_frames(pieces)} frames)")


def to_clip(pieces: Sequence[Sequence[int]], n: int) -> int | None:
    """PT2: the clip frame that shows master frame n, or None when no piece holds it."""
    before = 0
    for fs, fe in pieces:
        if fs <= n < fe:
            return before + n - fs
        before += fe - fs
    return None


def master_time(pieces: Sequence[Sequence[int]], rate: Fraction, t) -> Fraction:
    """PT3: the moment of the recording shown at clip time t (0 <= t < the clip's length)."""
    at = Fraction(t) * rate
    m = math.floor(at)
    return (to_master(pieces, m) + (at - m)) / rate


def clip_time(pieces: Sequence[Sequence[int]], rate: Fraction, t) -> Fraction | None:
    """PT3: when the clip shows the recording's moment t, or None when no piece holds it."""
    at = Fraction(t) * rate
    n = math.floor(at)
    m = to_clip(pieces, n)
    return None if m is None else (m + (at - n)) / rate


def seeks(pieces: Sequence[Sequence[int]], rate: Fraction) -> list[tuple[float, float]]:
    """PT4: (start, length) in seconds for ffmpeg to read each piece frame-exactly: it keeps the
    frames timed in [start, start + length), so both ends sit half a frame off the grid."""
    out = []
    for fs, fe in pieces:
        start = max(Fraction(0), (Fraction(fs) - Fraction(1, 2)) / rate)
        end = (Fraction(fe) - Fraction(1, 2)) / rate
        out.append((round(float(start), 6), round(float(end - start), 6)))
    return out


def samples(total: int, every: int) -> list[int]:
    """SM1: the clip frames faces are looked for on."""
    return list(range(0, max(0, total), max(1, every)))


def sample_phases(pieces: Sequence[Sequence[int]], every: int) -> list[int]:
    """SM1: per piece, the number p (0 <= p < every) such that frame n of the piece (counted from
    0) is a sample exactly when (n + p) is a multiple of `every`."""
    every = max(1, every)
    out, before = [], 0
    for fs, fe in pieces:
        out.append(before % every)
        before += fe - fs
    return out


def out_plan(pieces: Sequence[Sequence[int]], rate: Fraction, fps) -> list[tuple[int, int]]:
    """OP1: (first output frame, number of output frames) of every piece in the reel, which plays
    at `fps` (the camera's 29.97 becomes 30: about one frame in a thousand is shown twice).
    A piece may get no frame at all (a single camera frame that falls on such a seam)."""
    step = Fraction(fps) / rate
    out, before = [], 0
    for fs, fe in pieces:
        a, b = round(before * step), round((before + fe - fs) * step)
        out.append((a, b - a))
        before += fe - fs
    return out


# --------------------------------------------------------------------------- reading the camera's files
#
# Decoding and encoding are each described in ONE place - and which processor does them is
# app/gpu.py's business (the graphics card first: NVDEC before the -i, NVENC for the reel).

def decode_args(path, start: float | None = None, length: float | None = None, on_gpu: bool = False) -> list[str]:
    """ffmpeg input arguments for one file, optionally only [start, start + length) of it
    (an accurate seek: decoding starts at the key frame before and drops what comes too early)."""
    from . import gpu
    seek = [] if start is None else ["-ss", f"{start:.6f}"]
    return gpu.decode_args(on_gpu) + seek + ([] if length is None else ["-t", f"{length:.6f}"]) + ["-i", str(path)]


REEL_CRF, REEL_PRESET = 17, "fast"       # what Reframe has always asked x264 for


def encode_args(size: Sequence[int] = (1080, 1920), on_gpu: bool = False) -> list[str]:
    """ffmpeg output arguments for the reel's picture."""
    from . import gpu
    return gpu.encode_args(REEL_CRF, REEL_PRESET, size, on_gpu)


def lens_inputs(files: Sequence, start: float, length: float, on_gpu: bool = False) -> list[str]:
    """One piece as ffmpeg input(s): the file, or the two lens files of a "two_files" recording."""
    args: list[str] = []
    for f in files:
        args += decode_args(f, start, length, on_gpu)
    return args


def lens_graph(layout: str, swap: bool, per_lens: str, out: str = "df") -> str:
    """The filter graph that turns one piece (lens_inputs) into ONE side-by-side fisheye picture,
    labelled [out]. per_lens: filters run on each lens's stream before the two are put side by
    side (dropping frames there keeps the big pictures from being copied for nothing)."""
    if layout == "sbs":
        lenses = ["[0:v:0]"]
    elif layout == "two_streams":
        lenses = ["[0:v:0]", "[0:v:1]"]
    elif layout == "two_files":
        lenses = ["[0:v:0]", "[1:v:0]"]
    else:
        raise ValueError(f"no two lenses to read in layout {layout!r}")
    graph = "".join(f"{pad}setpts=PTS-STARTPTS,{per_lens}[l{s}];" for s, pad in enumerate(lenses))
    if len(lenses) == 2:
        return graph + ("[l1][l0]" if swap else "[l0][l1]") + f"hstack[{out}]"
    if swap:
        return graph + f"[l0]split[sa][sb];[sa]crop=iw/2:ih:0:0[cl];[sb]crop=iw/2:ih:iw/2:0[cr];[cr][cl]hstack[{out}]"
    return graph + f"[l0]null[{out}]"


def analysis_graph(layout: str, swap: bool, every: int, phase: int, side: int) -> str:
    """The samples of one piece (sample_phases), each fisheye circle shrunk to side x side: [v]."""
    size = f"{2 * side}:{side}" if layout == "sbs" else f"{side}:{side}"
    return lens_graph(layout, swap, f"select='not(mod(n+{int(phase)}\\,{max(1, every)}))',scale={size}:flags=area", "v")


def _num(x: float) -> str:
    return f"{float(x):.4f}".rstrip("0").rstrip(".") or "0"


def view_numbers(view: tuple[float, float, float], turn: sphere.Matrix, w: int, h: int) -> dict[str, str]:
    """What v360 must be told to show the view (yaw, pitch, vertical field of view), as text."""
    yaw, pitch, fov = view
    y, p, r = sphere.v360_view(yaw, pitch, turn)                                         # FV1
    flat = sphere.View.of(0.0, 0.0, w, h, vfov=fov)
    return {"yaw": _num(y), "pitch": _num(p), "roll": _num(r), "h_fov": _num(flat.hfov), "v_fov": _num(fov)}


def render_graph(layout: str, swap: bool, fps: float, frames: int, fisheye_fov: float, first: dict[str, str],
                 w: int, h: int, script: str | None) -> str:
    """One piece as the flat w x h view, [v]: constant `fps` -> the two circles side by side ->
    exactly `frames` pictures (out_plan: the last one is held or dropped where the rates do not
    divide) -> v360 straight to the flat picture (one resampling) -> video levels (the camera
    records full-range brightness, 0-255; the frames go to the encoder as plain yuv420p, which
    is read as 16-235 - without the change the reel comes out too contrasty, blacks crushed). first: view_numbers of the
    piece's first frame; script: the sendcmd file that steers the view from then on (a plain file
    name: ffmpeg is run in its folder, so no path has to be escaped), or None when it never moves."""
    steer = f"sendcmd=f={script}," if script else ""
    return (lens_graph(layout, swap, f"fps={_num(fps)}")
            + f";[df]tpad=stop_mode=clone:stop_duration=1,trim=end_frame={int(frames)},{steer}v360=input=dfisheye:output=flat"
            f":ih_fov={_num(fisheye_fov)}:iv_fov={_num(fisheye_fov)}:h_fov={first['h_fov']}:v_fov={first['v_fov']}"
            f":yaw={first['yaw']}:pitch={first['pitch']}:roll={first['roll']}:w={int(w)}:h={int(h)}"
            ":interp=cubic:reset_rot=1,scale=out_range=tv,format=yuv420p[v]")


def sound_graph(pieces: int, af: str) -> str:
    """The clip's sound, [a]: the pieces of one file's sound one after the other."""
    if pieces == 1:
        return f"[0:a:0]asetpts=PTS-STARTPTS,{af}[a]"
    return ("".join(f"[{k}:a:0]asetpts=PTS-STARTPTS[a{k}];" for k in range(pieces))
            + "".join(f"[a{k}]" for k in range(pieces)) + f"concat=n={pieces}:v=0:a=1,{af}[a]")


# --------------------------------------------------------------------------- steering the view

def view_path(ts: Sequence[float], xs: Sequence[float], ys: Sequence[float], shots: Sequence, vfovs: Sequence[float],
              frames: int, fps: float, headroom: float) -> list[tuple[float, float, float]]:
    """The view (yaw, pitch, vertical field of view) of every output frame, from the camera track:
    position and field of view are interpolated inside a shot and cut where the shot changes
    (speaker.crop_at HC1-HC4, zoom_at ZA1-ZA3), tilted to keep the headroom (sphere.aim_pitch AP1)."""
    out = []
    for j in range(frames):
        t = j / fps
        px, py = crop_at(ts, xs, ys, shots, t, wrap=True)
        fov = min(max(zoom_at(ts, vfovs, shots, t), MIN_VFOV), MAX_VFOV)
        yaw, face_pitch = sphere.xy_to_angles(float(px), float(py))
        out.append((yaw, sphere.aim_pitch(face_pitch, fov, headroom), fov))
    return out


def _moved(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return max(abs(sphere.arc(a[0], b[0])), abs(a[1] - b[1]), abs(a[2] - b[2]))


def held(views: Sequence[tuple[float, float, float]], still: float = STILL_DEG) -> list[tuple[int, tuple[float, float, float]]]:
    """CS1, CS2: (frame, view) wherever the view is set anew: at frame 0, and whenever the camera
    path has moved more than `still` away from the view in force."""
    out: list[tuple[int, tuple[float, float, float]]] = []
    for j, v in enumerate(views):
        if not out or _moved(out[-1][1], v) > still:
            out.append((j, tuple(v)))
    return out


def piece_changes(changes: Sequence[tuple[int, tuple[float, float, float]]], start: int, count: int
                  ) -> list[tuple[int, tuple[float, float, float]]]:
    """CS5: the view changes of output frames [start, start + count), counted from the piece's own
    first frame: the view in force at `start` as frame 0, then the changes inside the piece."""
    before = [v for j, v in changes if j <= start]
    if not before:
        raise ValueError("no view in force at the piece's first frame")
    return [(0, before[-1])] + [(j - start, v) for j, v in changes if start < j < start + count]


def commands(changes: Sequence[tuple[int, tuple[float, float, float]]], turn: sphere.Matrix, w: int, h: int
             ) -> tuple[dict[str, str], list[tuple[int, list[tuple[str, str]]]]]:
    """CS3: (the first view's numbers, [(frame, [(option, value), ...]), ...]) - for every later
    change of view only the v360 options whose number changed."""
    if not changes:
        raise ValueError("no view to show")
    now = view_numbers(changes[0][1], turn, w, h)
    first, out = dict(now), []
    for j, v in changes[1:]:
        new = view_numbers(v, turn, w, h)
        diff = [(k, new[k]) for k in new if new[k] != now[k]]
        if diff:
            out.append((j, diff))
        now = new
    return first, out


def replay(first: dict[str, str], cmds: Sequence[tuple[int, Sequence[tuple[str, str]]]], frames: int) -> list[dict[str, str]]:
    """What v360 has been told by each output frame (the commands of frame j count for frame j)."""
    out, now, k = [], dict(first), 0
    for j in range(frames):
        while k < len(cmds) and cmds[k][0] <= j:
            now.update(dict(cmds[k][1]))
            k += 1
        out.append(dict(now))
    return out


def command_time(j: int, fps: float) -> float:
    """CS4: when the commands for output frame j are sent: half a frame before it."""
    return (j - 0.5) / fps


def sendcmd(cmds: Sequence[tuple[int, Sequence[tuple[str, str]]]], fps: float) -> str:
    """The commands as a script for ffmpeg's sendcmd filter (one line per frame that changes the view)."""
    return "".join(f"{command_time(j, fps):.6f} " + ", ".join(f"v360 {k} {v}" for k, v in diff) + ";\n"
                   for j, diff in cmds)
