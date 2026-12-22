"""The graphics card before the processor - and never in the way of someone at the keyboard.

Decided 2026-12-21. ReelStudio is a background job on a machine people also talk to (the local
model behind the glasses and the assistant). Three rules, all in this file:

  1. GPU first    video is decoded and encoded on the card (NVDEC / NVENC), faces are found on
                  it, models run on it. The CPU cores stay free for what only they can do.
  2. never silent when the card cannot do a job (codec it does not know, no encoder session
                  free, out of memory, driver trouble, no card at all) the CPU does it - and
                  says so three times: a log line, a decision in the audit trail, and a warning
                  that stays on the step's card in the GUI ("... on the CPU because ...").
  3. interactive wins   before and during GPU-heavy work ReelStudio looks whether the local
                  model server is answering somebody else, and waits at a safe point until it
                  has been quiet for a moment. The step then shows "waiting - GPU in use by an
                  interactive app". (Lower CPU and disk priority is the systemd drop-in in
                  deploy/reelstudio.service.d/.)

The numbers were measured on real footage (README "GPU first", docs/insta360-plan.md): NVENC
High profile at `-cq crf+2`, preset p5, is as close to the source as x264 at that CRF (PSNR
higher, SSIM within 0.001), in half the time. Three things the measurements decided: the
card's own 16 Mbit/s ceiling has to be lifted (-maxrate; under it the quality number did
nothing on detailed pictures), spatial AQ is left out (bigger file, lower PSNR) and so is
preset p7 (1.4 times the time for the same picture).

The card's memory is the scarce thing: the model the interactive apps use fills all but about
1.5 GB of it. What a piece of video work needs is estimated (vram_mb, from measurements), and
only when it does not fit is the model server emptied first (make_room) - the model is put back
when the step is done (llm.restore_home).

Invariants (tests/test_gpu.py):
  EN1  on the CPU the encoder arguments are exactly what ReelStudio has always passed to x264
  EN2  on the GPU: h264_nvenc (High profile) up to 4096 pixels wide and high, hevc_nvenc above
       (H.264 on the card ends at 4096); quality -cq = CRF + CQ_OVER, with no bitrate target
       and the ceiling far above what a reel needs; pixels always yuv420p
  EN3  the melt arguments say the same as the ffmpeg arguments (same codec, same numbers)
  EN4  can_decode is total; what the card cannot decode is decoded by the CPU - with a warning
  VR1  vram_mb grows with every decoder, encoder, process and with the picture size; enough()
       is monotone: what fits in `free` fits in every larger `free`
  FB1  first(): the GPU is tried at most once, the CPU at most once, the CPU only after the GPU
       failed or when the GPU is switched off
  FB2  a warning is given exactly when the CPU did work the GPU was asked to do
  FB3  a stop (cancel.Stopped) and every other BaseException pass straight through: never
       taken for a GPU failure, never followed by a second attempt
  FB4  a program that is not installed or a file that is not there is nobody's fallback: the
       error passes through, no second attempt, no warning
  IW0  others_busy: true exactly when more requests are being answered than ReelStudio itself
       has in flight
  IW1  Quiet never lets ReelStudio go on while the last look showed somebody else at work
  IW2  ... nor before the server has been quiet for `quiet` seconds after such a look; with
       nobody there from the start it never waits
"""
from __future__ import annotations

import os
import subprocess
import threading
import time
from typing import Callable, Sequence, TypeVar

from .core import load_settings

T = TypeVar("T")

H264_MAX = 4096              # NVENC H.264: at most 4096 x 4096
CQ_OVER = 2                  # NVENC -cq = x264 CRF + 2 (measured on the reframed view and on the finished reel)
MAXRATE, BUFSIZE = "100M", "200M"     # left alone the card stops at about 16 Mbit/s whatever -cq says
NVENC_PRESET = {"ultrafast": "p1", "superfast": "p2", "veryfast": "p3", "faster": "p4", "fast": "p5",
                "medium": "p5", "slow": "p6", "slower": "p7", "veryslow": "p7"}   # p7 gained nothing over p5, at 1.8x the time
DEFAULTS = {"video": "auto", "faces": "auto", "models": "auto",
            "yield_to_interactive": True, "quiet_seconds": 2.0}
WAITING = "waiting - GPU in use by an interactive app"


# --------------------------------------------------------------------------- pure: what to ask ffmpeg / melt for

def codec(width: int, height: int = 0) -> str:
    """EN2: the card's encoder for a picture of this size."""
    return "h264_nvenc" if max(int(width), int(height)) <= H264_MAX else "hevc_nvenc"


def cq(crf: int) -> int:
    """EN2: the NVENC quality number that stands for an x264 CRF."""
    return max(1, min(51, int(crf) + CQ_OVER))


def encode_options(crf: int, preset: str, size: Sequence[int], on_gpu: bool, gop: int | None = None) -> list[tuple[str, str]]:
    """The video encoder as (option, value) pairs - the ONE description of how ReelStudio encodes
    pictures; encode_args (ffmpeg) and melt_args (melt) only spell it differently (EN3)."""
    if on_gpu:
        name = codec(*size)
        opts = [("c:v", name), ("preset", NVENC_PRESET.get(preset, "p5")), ("tune", "hq"), ("rc", "vbr"),
                ("cq", str(cq(crf))), ("b:v", "0"), ("maxrate", MAXRATE), ("bufsize", BUFSIZE)]
        # H.264: High profile (the card's default is Main: a tenth more bits for the same picture);
        # HEVC: the tag players that know HEVC in mp4 look for
        opts.append(("profile:v", "high") if name == "h264_nvenc" else ("tag:v", "hvc1"))
    else:
        opts = [("c:v", "libx264"), ("preset", preset), ("crf", str(int(crf)))]      # EN1
    return opts + [("pix_fmt", "yuv420p")] + ([("g", str(int(gop)))] if gop else [])


def encode_args(crf: int, preset: str, size: Sequence[int], on_gpu: bool, gop: int | None = None) -> list[str]:
    """ffmpeg output arguments for a video stream of `size` (width, height)."""
    return [x for k, v in encode_options(crf, preset, size, on_gpu, gop) for x in ("-" + k, v)]


_MELT = {"c:v": "vcodec", "b:v": "vb", "tag:v": "vtag", "profile:v": "vprofile"}


def melt_args(crf: int, preset: str, size: Sequence[int], on_gpu: bool, gop: int | None = None) -> list[str]:
    """The same for melt's avformat consumer (option=value)."""
    return [f"{_MELT.get(k, k)}={v}" for k, v in encode_options(crf, preset, size, on_gpu, gop)]


NVDEC_CODECS = frozenset({"h264", "hevc", "av1", "vp9", "vp8", "mpeg1video", "mpeg2video", "mpeg4", "vc1", "mjpeg"})


def can_decode(codec) -> bool:
    """EN4: does the card decode this codec (ffprobe's codec_name)? For anything else ffmpeg
    would quietly use the CPU - so the caller asks first and says so (cpu_only)."""
    return isinstance(codec, str) and codec.lower() in NVDEC_CODECS


def decode_args(on_gpu: bool, keep: bool = False) -> list[str]:
    """ffmpeg arguments to put before an `-i`: decode on the card (NVDEC). keep: leave the frames
    in the card's memory for a `*_cuda` filter (they must then be fetched with hwdownload);
    otherwise ffmpeg hands them to ordinary filters by itself. A codec the card cannot decode is
    decoded by the CPU without failing (ffmpeg's own rule for -hwaccel)."""
    if not on_gpu:
        return []
    return ["-hwaccel", "cuda"] + (["-hwaccel_output_format", "cuda"] if keep else [])


_TELLING = ("nvenc", "nvdec", "cuda", "cudnn", "nvidia", "gpu", "out of memory", "no capable devices",
            "device", "driver", "hwaccel", "unsupported", "not supported")


def reason(error) -> str:
    """One line out of an error text that says why the card could not: the last line that
    names the card or its encoder, else the last line at all."""
    lines = [l.strip() for l in str(error).splitlines() if l.strip()]
    if not lines:
        return type(error).__name__ if isinstance(error, BaseException) else "unknown reason"
    telling = ([l for l in lines if "out of memory" in l.lower()]          # the cause, not its echoes
               or [l for l in lines if any(k in l.lower() for k in _TELLING)])
    line = (telling or lines)[-1]
    while line.startswith("[") and "] " in line:      # "[h264_nvenc @ 0x55..] message" -> message
        line = line.split("] ", 1)[1]
    return line[:200]


_NO_DECODER = ("hwaccel initialisation returned error", "Failed setup for format cuda", "No decoder surfaces left")


def decoder_gave_up(lines: Sequence[str]) -> str | None:
    """ffmpeg does not fail when the card cannot decode a stream: it decodes it on the CPU and
    only says so in a line of its output. Given its last output lines: the reason when the
    newest line is such a message, else None. (So that this, too, is never silent.)"""
    if not lines or not any(k in lines[-1] for k in _NO_DECODER):
        return None
    return reason("\n".join(l for l in lines[-4:] if "returned error" not in l and "Failed setup" not in l) or lines[-1])


def decoder_warning(lines: Sequence[str], log: Callable[[str], None] | None = None) -> None:
    why = decoder_gave_up(lines)
    if why:
        warn(f"video decoded on the CPU because the graphics card could not open a decoder: {why}", log, kind="video")


# --------------------------------------------------------------------------- pure: does it fit in the card's memory
#
# Measured on the RTX 5080 (nvidia-smi per process, 2026-12-21): every program that touches the
# card holds ~290 MB just for being there; a decoder 386 MB at 1920x1080 and ~590 MB at 4K or
# 2880x2880 (with its program); an encoder 404 MB at 1080x1920 and 635 MB at 4K; PyTorch with
# the face network 400 MB looking at one picture at a time and 614 MB at six (the 360 views).
# An encoder needs more than it keeps while it is being opened: with the card filled up to a
# chosen amount, a 1080x1920 encoder (404 MB once open) opened with 999 MB free and not with
# 849, a 4K one (635) with 1149 and not 999, a 5760x2880 HEVC one (949) with 1499 and not 1299
# - about 550 MB above what it keeps, so 400 on top of the usual spare.

VRAM_PROGRAM, VRAM_TORCH, VRAM_TORCH_MANY, VRAM_OPENING, VRAM_SPARE = 290, 400, 650, 400, 150


def vram_mb(decode: Sequence[Sequence[int]] = (), encode: Sequence[Sequence[int]] = (), programs: int = 1,
            torch: int = 0, steady: bool = False) -> int:
    """About how many MB of the card's memory a piece of work needs (VR1). decode / encode: the
    picture sizes (w, h) of every decoder and encoder open at the same time; programs: how many
    ffmpeg / melt processes they are spread over; torch: how many pictures PyTorch looks at in
    one go on the card (0: it is not there; True counts as one). steady: only what the work
    keeps once everything is open (what nvidia-smi shows), without what opening an encoder
    takes for a moment."""
    mp = lambda wh: max(0, int(wh[0])) * max(0, int(wh[1])) / 1e6
    looks = max(0, int(torch))
    return round(VRAM_PROGRAM * max(0, int(programs)) + sum(30 + 32 * mp(d) for d in decode)
                 + sum(40 + 37 * mp(e) for e in encode) + (VRAM_OPENING if encode and not steady else 0)
                 + (0 if not looks else VRAM_TORCH if looks == 1 else VRAM_TORCH_MANY))


def enough(free_mb: float, need_mb: float) -> bool:
    """VR1: does work that needs `need_mb` fit into `free_mb` with a little to spare?"""
    return free_mb >= need_mb + VRAM_SPARE


# --------------------------------------------------------------------------- pure: interactive wins

def others_busy(slots: Sequence[dict], mine: int = 0) -> bool:
    """IW0. slots: llama-server's GET /slots; mine: ReelStudio's own requests in flight."""
    return sum(1 for s in slots if isinstance(s, dict) and s.get("is_processing")) > max(0, int(mine))


class Quiet:
    """When may ReelStudio go on? look(now, busy) after every look at the model server.
    IW1, IW2: at once when nobody was there at the first look; after somebody was seen, only
    once the server has been idle for `quiet` seconds in a row (a conversation is many short
    requests: the gap between two of them is not the end of it)."""

    def __init__(self, quiet: float) -> None:
        self.quiet = max(0.0, float(quiet))
        self.seen_busy = False
        self.idle_since: float | None = None

    def look(self, now: float, busy: bool) -> bool:
        if busy:
            self.seen_busy, self.idle_since = True, None
            return False
        if not self.seen_busy:
            return True
        if self.idle_since is None:
            self.idle_since = now
        return now - self.idle_since >= self.quiet


# --------------------------------------------------------------------------- the running step, for warnings and "waiting"

_tls = threading.local()


def bind(ctx) -> None:
    """The step this thread works for (pipeline.Ctx: warn / status / log), or None. Other threads
    (a request handler cutting a clip by hand) have none: their warnings go to their `log`."""
    _tls.ctx = ctx


def settings() -> dict:
    return {**DEFAULTS, **(load_settings().get("gpu") or {})}


_OFF, _ON = ("off", "0", "no", "cpu", "false"), ("on", "1", "yes", "force", "true")
_card: dict = {}


def has_card() -> bool:
    """Is there an NVIDIA card in this machine (does nvidia-smi list one)? Asked once per run of
    the program: a machine does not grow a card while ReelStudio runs."""
    if "is" not in _card:
        try:
            out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=10)
            _card["is"] = out.returncode == 0 and "GPU" in out.stdout
        except (OSError, subprocess.SubprocessError):
            _card["is"] = False
    return _card["is"]


def choice(setting, env, card: bool) -> bool:
    """Pure. Is the GPU to be tried? The environment (REELSTUDIO_GPU) and the setting
    (gpu.<what>) each say "off" (never), "on" (always: a card that is not there then gives the
    warning) or anything else = "auto": when there is a card.
      CH1  nobody says off or on: the answer is `card` - a machine without an NVIDIA card works
           on the CPU, without a warning on every step
      CH2  one "off" wins over everything
      CH3  no "off" and one "on": yes, card or not"""
    said = [str(v if v is not None else "").strip().lower() for v in (env, setting)]
    if any(v in _OFF for v in said):
        return False
    return True if any(v in _ON for v in said) else bool(card)


def wanted(what: str) -> bool:
    """Is the GPU to be tried for `what` ("video", "faces", "models")? See choice()."""
    env, setting = os.environ.get("REELSTUDIO_GPU", ""), settings().get(what, "auto")
    both = [str(v).strip().lower() for v in (env, setting)]
    return choice(setting, env, card=False if any(v in _OFF + _ON for v in both) else has_card())


def warn(msg: str, log: Callable[[str], None] | None = None, **evidence) -> None:
    """Rule 2: the three places a CPU fallback is told (FB2). Outside a step: the log only."""
    ctx = getattr(_tls, "ctx", None)
    if ctx is not None:
        ctx.warn(msg, **evidence)
    else:
        (log or print)("WARNING: " + msg)


def first(what: str, job: str, attempt: Callable[[bool], T], log: Callable[[str], None] | None = None) -> T:
    """Rule 1 + 2: do `job` on the GPU - attempt(True) - and if the card cannot, on the CPU -
    attempt(False) - with a warning. attempt must start from scratch each time (it overwrites
    what a failed try left behind). FB1-FB3."""
    if not wanted(what):
        return attempt(False)
    from .tools import MissingTool
    try:
        return attempt(True)
    except (MissingTool, FileNotFoundError, PermissionError):
        raise                                         # not the card's doing: the CPU could not either (FB4)
    except Exception as e:                            # not BaseException: a stop passes through (FB3)
        from . import cancel
        cancel.check()                                # ... also when the stop looked like a failure
        warn(f"{job} on the CPU because the graphics card could not do it: {reason(e)}", log,
             job=job, kind=what, error=str(e)[-600:])
    return attempt(False)


def cpu_only(what: str, job: str, why: str, log: Callable[[str], None] | None = None) -> None:
    """Say that `job` runs on the CPU although the GPU was wanted (there was nothing to try)."""
    if wanted(what):
        warn(f"{job} on the CPU because {why}", log, job=job, kind=what)


def make_room(need_mb: int, log: Callable[[str], None] | None = None) -> bool:
    """Before GPU work that needs about `need_mb` (vram_mb): when the card has not that much
    free, the models of the local model server are unloaded first (llm.unload_all: it waits
    until nobody is being answered, and settings llamacpp.unload_before_gpu_steps switches it
    off). True when it emptied the server. The pipeline puts the interactive apps' model back
    after the step (llm.restore_home). If there is still too little room the work is tried
    anyway - and falls back to the CPU with a warning (first)."""
    if not (wanted("video") or wanted("faces")):
        return False
    from . import llm
    g = llm._gpu()
    if g is None or enough(g[1] - g[0], need_mb):
        return False
    ctx = getattr(_tls, "ctx", None)
    say = ctx.log if ctx is not None else (log or print)
    say(f"the graphics card has {g[1] - g[0]} MB free and this needs about {need_mb} MB")
    return llm.unload_all(say)


# --------------------------------------------------------------------------- interactive wins: the wait

def _signal(proc, name: str) -> None:
    """SIGSTOP / SIGCONT to a program we started (where the system has them)."""
    import signal
    sig = getattr(signal, name, None)
    if proc is not None and sig is not None and proc.poll() is None:
        try:
            proc.send_signal(sig)
        except (ProcessLookupError, OSError):
            pass


def wait_for_interactive(log: Callable[[str], None] | None = None, poll: float = 0.5,
                         busy: Callable[[], bool] | None = None, hold=None) -> float:
    """Rule 3, a safe point: returns at once when nobody else is using the model server, else
    waits until it has been quiet for gpu.quiet_seconds. Returns the seconds waited. The step
    shows WAITING meanwhile; every round goes through ctx.status, so STOP ends the wait.
    hold: a running program of ours (ffmpeg, melt) that is put to sleep for the wait (SIGSTOP)
    and woken after it (SIGCONT) - also when the wait ends with a stop, so that the stop can
    end the program."""
    cfg = settings()
    if not cfg.get("yield_to_interactive", True) or os.environ.get("REELSTUDIO_YIELD", "").strip().lower() in ("off", "0", "no"):
        return 0.0
    if busy is None:
        from . import llm
        busy = llm.interactive_busy
    ctx = getattr(_tls, "ctx", None)
    gate, t0 = Quiet(float(cfg.get("quiet_seconds", 2.0))), time.monotonic()
    waited = False
    try:
        while not gate.look(time.monotonic(), bool(busy())):
            if not waited:
                waited = True
                _signal(hold, "SIGSTOP")
                (ctx.log if ctx is not None else (log or print))(WAITING + " (the local model is answering someone)")
            if ctx is not None:
                ctx.status(f"{WAITING} ({time.monotonic() - t0:.0f}s)")
            else:
                from . import cancel
                cancel.check()
            time.sleep(poll)
    finally:
        if waited:
            _signal(hold, "SIGCONT")
    took = time.monotonic() - t0 if waited else 0.0
    if waited:
        (ctx.log if ctx is not None else (log or print))(f"the GPU is free again after {took:.0f}s - going on")
        if ctx is not None:
            ctx.status("working")
    return took


_last_look = threading.local()


def breathe(every: float = 1.0, hold=None) -> None:
    """wait_for_interactive for the inside of a loop: looks at most once every `every` seconds.
    hold: the program doing the work, put to sleep while waiting (wait_for_interactive)."""
    from . import cancel
    cancel.check()                                    # a safe point is also a place to stop
    now = time.monotonic()
    if now - getattr(_last_look, "t", 0.0) >= every:
        _last_look.t = now
        wait_for_interactive(hold=hold)
        _last_look.t = time.monotonic()
