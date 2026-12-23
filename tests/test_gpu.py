"""app/gpu.py: the graphics card first, the CPU as a fallback that is never silent, and
interactive apps always first on the card. Everything here runs WITHOUT a graphics card: the
card's failures are forced, the model server is a stand-in (tests/fakes.py). The same rules
against the real card: tests/test_gpu_real.py (opt-in).

  EN1-EN4  what ffmpeg / melt are asked for
  VR1      does it fit in the card's memory
  FB1-FB4  first(): GPU, then CPU with a warning
  IW0-IW2  waiting while somebody else is being answered
  HM1-HM4  putting the interactive apps' model back
  CD1      ComfyUI on the CPU is noticed
"""
from __future__ import annotations

import json
import subprocess
import sys
import threading
import time

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from app import cancel, comfy, core, gpu, llm, pipeline
from app.core import Project
from app.tools import MissingTool
from tests.conftest import make_video, needs_ffmpeg
from tests.fakes import fake_llama

PRESETS = sorted(gpu.NVENC_PRESET)
sizes = st.tuples(st.integers(2, 8192), st.integers(2, 8192))


def pairs(args: list[str]) -> dict[str, str]:
    assert len(args) % 2 == 0 and all(a.startswith("-") for a in args[::2])
    return {a[1:]: b for a, b in zip(args[::2], args[1::2])}


# ------------------------------------------------------------------ EN: encoder / decoder arguments

@given(st.integers(0, 51), st.sampled_from(PRESETS), sizes, st.none() | st.integers(1, 600))
def test_EN1_on_the_cpu_the_arguments_are_what_x264_always_got(crf, preset, size, gop):
    want = ["-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-pix_fmt", "yuv420p"] + (["-g", str(gop)] if gop else [])
    assert gpu.encode_args(crf, preset, size, False, gop) == want


def test_EN1_the_exact_arguments_of_every_step_before_the_gpu():
    """What ingest / clips (16 fast), reframe (17 fast) and render (19 medium, g=60) passed."""
    assert gpu.encode_args(16, "fast", (1920, 1080), False) == ["-c:v", "libx264", "-preset", "fast", "-crf", "16", "-pix_fmt", "yuv420p"]
    from app import reel360
    assert reel360.encode_args() == ["-c:v", "libx264", "-preset", "fast", "-crf", "17", "-pix_fmt", "yuv420p"]
    assert gpu.melt_args(19, "medium", (1080, 1920), False, gop=60) == ["vcodec=libx264", "preset=medium", "crf=19", "pix_fmt=yuv420p", "g=60"]


@given(st.integers(0, 51), st.sampled_from(PRESETS), sizes)
def test_EN2_on_the_gpu_h264_up_to_4096_hevc_above_always_yuv420p(crf, preset, size):
    o = pairs(gpu.encode_args(crf, preset, size, True))
    assert o["c:v"] == ("h264_nvenc" if max(size) <= 4096 else "hevc_nvenc") == gpu.codec(*size)
    assert o["pix_fmt"] == "yuv420p"                                    # Instagram: H.264 or HEVC, 4:2:0
    assert o["rc"] == "vbr" and o["b:v"] == "0" and o["tune"] == "hq"
    assert o["maxrate"] == "100M" and o["bufsize"] == "200M"            # the card's own 16 Mbit/s ceiling lifted
    assert o.get("profile:v") == ("high" if o["c:v"] == "h264_nvenc" else None)
    assert int(o["cq"]) == max(1, min(51, crf + gpu.CQ_OVER)) and 1 <= int(o["cq"]) <= 51
    assert o["preset"] in ("p1", "p2", "p3", "p4", "p5", "p6", "p7")
    assert ("tag:v" in o) == (o["c:v"] == "hevc_nvenc")                  # hvc1: players accept HEVC in mp4


@given(st.integers(0, 51), st.integers(0, 51), st.sampled_from(PRESETS), sizes)
def test_EN2_better_quality_asked_is_never_worse_quality_given(a, b, preset, size):
    lo, hi = min(a, b), max(a, b)
    assert gpu.cq(lo) <= gpu.cq(hi)


@given(st.integers(0, 51), st.sampled_from(PRESETS), sizes, st.booleans(), st.none() | st.integers(1, 600))
def test_EN3_melt_is_told_the_same_as_ffmpeg(crf, preset, size, on_gpu, gop):
    ff = pairs(gpu.encode_args(crf, preset, size, on_gpu, gop))
    melt = dict(a.split("=", 1) for a in gpu.melt_args(crf, preset, size, on_gpu, gop))
    rename = {"c:v": "vcodec", "b:v": "vb", "tag:v": "vtag", "profile:v": "vprofile"}
    assert melt == {rename.get(k, k): v for k, v in ff.items()}
    assert list(melt) == [rename.get(k, k) for k in ff]                 # and in the same order


@given(st.booleans(), st.booleans())
def test_decode_args_touch_the_card_only_when_asked(on_gpu, keep):
    a = gpu.decode_args(on_gpu, keep)
    assert (a[:2] == ["-hwaccel", "cuda"]) == on_gpu and (not on_gpu) == (a == [])
    assert ("-hwaccel_output_format" in a) == (on_gpu and keep)


@given(st.one_of(st.none(), st.text(max_size=12), st.integers(), st.sampled_from(sorted(gpu.NVDEC_CODECS) + ["prores", "dnxhd", "H264"])))
def test_EN4_can_decode_is_total(codec):
    got = gpu.can_decode(codec)
    assert got == (isinstance(codec, str) and codec.lower() in gpu.NVDEC_CODECS)


@given(st.sampled_from(["", "auto", "off", "on", "OFF", "cpu", "1", "0", "what"]),
       st.sampled_from(["", None, "auto", "off", "on", "No", "force", "x"]), st.booleans())
def test_CH_off_always_wins_and_auto_follows_the_card(setting, env, card):
    got = gpu.choice(setting, env, card)
    said = [str(v or "").strip().lower() for v in (env, setting)]
    off, on = any(v in gpu._OFF for v in said), any(v in gpu._ON for v in said)
    assert got == (False if off else True if on else card)              # CH2, CH3, CH1


def test_CH1_a_machine_without_a_card_works_on_the_cpu_without_a_warning(monkeypatch):
    monkeypatch.setenv("REELSTUDIO_GPU", "auto")
    said, tried = [], []
    for card, expect in ((False, [False]), (True, [True])):
        monkeypatch.setattr(gpu, "_card", {"is": card})
        tried.clear()
        assert gpu.wanted("video") is card
        gpu.first("video", "the test is run", lambda on_gpu: tried.append(on_gpu), said.append)
        assert tried == expect and said == []


# ------------------------------------------------------------------ VR: the card's memory

@given(st.lists(sizes, max_size=6), st.lists(sizes, max_size=3), st.integers(0, 4), st.integers(0, 8), sizes)
def test_VR1_more_work_never_needs_less_memory(dec, enc, programs, torch, extra):
    base = gpu.vram_mb(dec, enc, programs, torch)
    assert base >= gpu.vram_mb(dec, enc, programs, torch, steady=True) >= 0      # opening never takes less than keeping
    assert gpu.vram_mb(dec, enc, programs, torch + 1) >= base
    assert gpu.vram_mb(dec + [extra], enc, programs, torch) >= base
    assert gpu.vram_mb(dec, enc + [extra], programs, torch) >= base
    assert gpu.vram_mb(dec, enc, programs + 1, torch) >= base
    assert gpu.vram_mb(dec, enc, programs, max(torch, 1)) >= base
    bigger = [(w + 16, h + 16) for w, h in dec]
    assert gpu.vram_mb(bigger, enc, programs, torch) >= base


@given(st.floats(0, 40000), st.floats(0, 40000), st.floats(0, 40000))
def test_VR1_what_fits_fits_in_more(free, more, need):
    if gpu.enough(free, need):
        assert gpu.enough(free + more, need)
    assert not gpu.enough(need - 1, need)                               # never without a little to spare


def test_VR1_the_measured_cases():
    """nvidia-smi on the RTX 5080, 2026-12-21 (MB): the estimate is within 15% of each."""
    kept = lambda **work: gpu.vram_mb(steady=True, **work)
    cases = [(kept(encode=[(1080, 1920)]), 404), (kept(decode=[(2880, 2880)]), 596),
             (kept(decode=[(2880, 2880)] * 2), 930), (kept(decode=[(1920, 1080)]), 386),
             (kept(decode=[(3840, 2160)]), 572), (kept(decode=[(1920, 1080)], encode=[(1920, 1080)]), 498),
             (kept(decode=[(3840, 2160)], encode=[(3840, 2160)]), 915), (kept(encode=[(3840, 2160)]), 635),
             (kept(encode=[(5760, 2880)]), 949), (kept(decode=[(1080, 1920)] * 7, encode=[(1080, 1920)]), 1054)]   # the last: melt
    for est, seen in cases:
        assert abs(est - seen) <= 0.15 * seen, (est, seen)
    # opening an encoder, the card filled up to a chosen amount: (size, opened with, did not open with) MB free
    for size, opened, failed in [((1080, 1920), 999, 849), ((3840, 2160), 1149, 999), ((5760, 2880), 1499, 1299)]:
        need = gpu.vram_mb(encode=[size])
        assert not gpu.enough(failed, need), (size, need)               # never said to fit where it did not
        assert gpu.enough(opened + 100, need), (size, need)             # ... and not much more careful than needed
    # beside the loaded model (about 1600 MB free): looking for faces in an ordinary video fits;
    # the final render (melt's decoders did not all open with 1506 MB free) and both lenses of the
    # 360 camera with the encoder and PyTorch do not - that is when the model server is emptied
    assert gpu.enough(1600, gpu.vram_mb(decode=[(1920, 1080)], torch=1))
    assert not gpu.enough(1506, gpu.vram_mb(decode=[(1080, 1920)] * 7, encode=[(1080, 1920)]))
    assert not gpu.enough(1600, gpu.vram_mb(decode=[(2880, 2880)] * 2, encode=[(1080, 1920)], programs=2, torch=6))


def test_make_room_empties_the_model_server_only_when_it_does_not_fit(monkeypatch):
    monkeypatch.setenv("REELSTUDIO_GPU", "on")
    calls = []
    monkeypatch.setattr(llm, "unload_all", lambda log, **k: calls.append(1) or True)
    monkeypatch.setattr(llm, "_gpu", lambda: (14700, 16300))
    said = []
    assert gpu.make_room(500, said.append) is False and not calls
    assert gpu.make_room(1700, said.append) is True and calls == [1]
    assert "1600 MB free" in said[0] and "1700 MB" in said[0]
    monkeypatch.setattr(llm, "_gpu", lambda: None)                      # no nvidia-smi: nothing is known, nothing is done
    assert gpu.make_room(99999, said.append) is False and calls == [1]
    monkeypatch.setenv("REELSTUDIO_GPU", "off")                         # the card is not used: no room needed
    monkeypatch.setattr(llm, "_gpu", lambda: (16000, 16300))
    assert gpu.make_room(1700, said.append) is False and calls == [1]


# ------------------------------------------------------------------ reason / the decoder that gave up

NVENC_OOM = """[h264_nvenc @ 0x5d83470eb900] dl_fn->cuda_dl->cuCtxCreate(&ctx->cu_context_internal, 0, cu_device) failed -> CUDA_ERROR_OUT_OF_MEMORY: out of memory
[h264_nvenc @ 0x5d83470eb900] No capable devices found
[vost#0:0/h264_nvenc @ 0x5d83470eb600] [enc:h264_nvenc @ 0x5d8347078180] Error while opening encoder - maybe incorrect parameters such as bit_rate, rate, width or height.
[out#0/mp4 @ 0x5d83470eb100] Nothing was written into output file, because at least one of its streams received no packets."""


@given(st.one_of(st.text(max_size=400), st.builds(RuntimeError, st.text(max_size=80)), st.builds(ValueError)))
def test_reason_is_total_one_line_and_short(error):
    r = gpu.reason(error)
    assert isinstance(r, str) and r and "\n" not in r and len(r) <= 200


def test_reason_names_the_cause_not_its_echo():
    assert gpu.reason(RuntimeError("ffmpeg failed:\n" + NVENC_OOM)).endswith("CUDA_ERROR_OUT_OF_MEMORY: out of memory")
    assert gpu.reason("x\n[h264_nvenc @ 0x1] OpenEncodeSessionEx failed: out of memory (10): (no details)\nConversion failed!").startswith("OpenEncodeSessionEx failed")
    assert gpu.reason("first\n[hevc_nvenc @ 0x2] No capable devices found\nConversion failed!") == "No capable devices found"
    assert gpu.reason("only this") == "only this"


DECODER_OOM = ["[h264 @ 0x55] decoder->cvdl->cuvidCreateDecoder(&decoder->decoder, params) failed -> CUDA_ERROR_OUT_OF_MEMORY: out of memory",
               "[h264 @ 0x55] Failed setup for format cuda: hwaccel initialisation returned error."]


def test_a_decoder_that_gave_up_is_said_once_per_message():
    assert gpu.decoder_gave_up([]) is None and gpu.decoder_gave_up(["frame=  10 fps=30"]) is None
    assert gpu.decoder_gave_up(DECODER_OOM[:1]) is None                 # only the line that says it gave up counts
    assert "CUDA_ERROR_OUT_OF_MEMORY" in gpu.decoder_gave_up(DECODER_OOM)
    assert gpu.decoder_gave_up(DECODER_OOM + ["frame=  11"]) is None    # ... and only when it is the newest line
    said = []
    for i in range(len(DECODER_OOM) + 3):
        gpu.decoder_warning((DECODER_OOM + ["a", "b", "c"])[:i + 1], said.append)
    assert len(said) == 1 and said[0].startswith("WARNING: video decoded on the CPU because")


# ------------------------------------------------------------------ FB: GPU first, CPU with a warning

class Card:
    """A step's work: counts the tries per device, fails as told."""

    def __init__(self, gpu_error=None, cpu_error=None):
        self.tries, self.gpu_error, self.cpu_error = [], gpu_error, cpu_error

    def __call__(self, on_gpu: bool):
        self.tries.append(on_gpu)
        err = self.gpu_error if on_gpu else self.cpu_error
        if err is not None:
            raise err
        return "gpu" if on_gpu else "cpu"


@pytest.fixture
def card_wanted(monkeypatch):
    monkeypatch.setenv("REELSTUDIO_GPU", "on")


@settings(deadline=None)
@given(st.booleans(), st.booleans(), st.booleans(), st.sampled_from(["video", "faces", "models"]))
def test_FB1_FB2_gpu_once_then_cpu_once_and_a_warning_exactly_then(wanted, gpu_fails, cpu_fails, what):
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("REELSTUDIO_GPU", "on" if wanted else "off")
        work = Card(RuntimeError("[h264_nvenc @ 0x1] No capable devices found") if gpu_fails else None,
                    RuntimeError("disk full") if cpu_fails else None)
        said: list[str] = []
        try:
            got = gpu.first(what, "the job", work, said.append)
        except RuntimeError as e:
            got = e
        want_tries = ([True] if wanted else []) + ([False] if not wanted or gpu_fails else [])
        assert work.tries == want_tries                                              # FB1
        assert work.tries.count(True) <= 1 and work.tries.count(False) <= 1
        assert (len(said) == 1) == (wanted and gpu_fails) and len(said) <= 1         # FB2
        if said:
            assert said[0] == "WARNING: the job on the CPU because the graphics card could not do it: No capable devices found"
        if work.tries[-1] is False and cpu_fails:
            assert isinstance(got, RuntimeError) and str(got) == "disk full"         # the CPU's own error, not the card's
        else:
            assert got == ("cpu" if work.tries[-1] is False else "gpu")


@pytest.mark.parametrize("error", [cancel.Stopped(), KeyboardInterrupt(), SystemExit(1)])
def test_FB3_a_stop_is_never_taken_for_a_gpu_failure(card_wanted, error):
    work, said = Card(gpu_error=error), []
    with pytest.raises(type(error)):
        gpu.first("video", "the job", work, said.append)
    assert work.tries == [True] and not said


def test_FB3_a_failure_that_was_really_a_stop_is_a_stop(card_wanted):
    """ffmpeg ended by the stop button exits non-zero: that is not the card failing."""
    token, work, said = cancel.CancelToken(), Card(gpu_error=RuntimeError("ffmpeg failed")), []
    with cancel.bind(token):
        token.cancel()
        with pytest.raises(cancel.Stopped):
            gpu.first("video", "the job", work, said.append)
    assert work.tries == [True] and not said


@pytest.mark.parametrize("error", [MissingTool("ffmpeg is not installed"), FileNotFoundError("no such file"), PermissionError("no")])
def test_FB4_what_is_missing_is_not_the_cards_fault(card_wanted, error):
    work, said = Card(gpu_error=error), []
    with pytest.raises(type(error)):
        gpu.first("video", "the job", work, said.append)
    assert work.tries == [True] and not said


def test_switches(monkeypatch, workspace):
    monkeypatch.setenv("REELSTUDIO_GPU", "on")
    assert gpu.wanted("video") and gpu.wanted("faces") and gpu.wanted("models")
    core.save_settings({**core.load_settings(), "gpu": {**core.load_settings()["gpu"], "faces": "off"}})
    assert gpu.wanted("video") and not gpu.wanted("faces")
    monkeypatch.setenv("REELSTUDIO_GPU", "off")
    assert not gpu.wanted("video")
    said = []
    gpu.cpu_only("video", "x", "y", said.append)                         # not wanted: nothing to warn about
    monkeypatch.setenv("REELSTUDIO_GPU", "on")
    gpu.cpu_only("video", "the raw footage is decoded", "the card has no decoder for prores", said.append)
    assert said == ["WARNING: the raw footage is decoded on the CPU because the card has no decoder for prores"]


# ------------------------------------------------------------------ the warning on the step (log + audit + GUI state)

@pytest.fixture
def step(workspace):
    p = Project("2026-12-21-warn")
    p.update(slug=p.slug, source_name="warn.mp4", status="running", steps={}, created=time.time())
    ctx = pipeline.Ctx(p, 14, "render")
    from app import audit
    audit.begin(ctx.dir, "render", None, False, ctx.settings)
    gpu.bind(ctx)
    yield ctx
    gpu.bind(None)


def test_a_warning_is_told_three_times_and_stays_on_the_step(step, card_wanted):
    work = Card(gpu_error=RuntimeError("ffmpeg failed:\n" + NVENC_OOM))
    assert gpu.first("video", "the reel is encoded", work) == "cpu"
    msg = ("the reel is encoded on the CPU because the graphics card could not do it: dl_fn->cuda_dl->cuCtxCreate("
           "&ctx->cu_context_internal, 0, cu_device) failed -> CUDA_ERROR_OUT_OF_MEMORY: out of memory")
    assert Project(step.project.slug).state["steps"]["render"]["warnings"] == [msg]          # the GUI's copy
    assert f"WARNING: {msg}" in step.log_path.read_text()                                     # the log
    trail = [json.loads(l) for l in (step.dir / "audit.jsonl").read_text().splitlines()]
    d = [e for e in trail if e.get("kind") == "decision" and e.get("what") == "warning"]
    assert len(d) == 1 and d[0]["choice"] == msg and d[0]["rule"] == "gpu-first"              # the audit trail
    assert d[0]["evidence"]["kind"] == "video" and "No capable devices" in d[0]["evidence"]["error"]
    gpu.first("video", "the reel is encoded", Card(gpu_error=RuntimeError("ffmpeg failed:\n" + NVENC_OOM)))
    assert Project(step.project.slug).state["steps"]["render"]["warnings"] == [msg]          # the same again: once on the card


def test_a_new_run_of_the_step_starts_without_old_warnings(step, monkeypatch):
    step.warn("slow")
    p = step.project
    assert p.state["steps"]["render"]["warnings"] == ["slow"]
    monkeypatch.setattr(pipeline.importlib, "import_module", lambda name: type("M", (), {"run": staticmethod(lambda ctx: None)}))
    pipeline.run_project(p, "render")
    assert Project(p.slug).state["steps"]["render"]["warnings"] == []


def test_a_warning_outside_a_step_goes_to_the_log(card_wanted):
    gpu.bind(None)
    said = []
    assert gpu.first("video", "clip 1 is cut out and encoded", Card(gpu_error=RuntimeError("no card")), said.append) == "cpu"
    assert said == ["WARNING: clip 1 is cut out and encoded on the CPU because the graphics card could not do it: no card"]


# ------------------------------------------------------------------ forced failures with the real programs

@needs_ffmpeg
def test_forced_failure_ingest_falls_back_to_x264_and_says_so(workspace, monkeypatch):
    """The 'card' refuses (an encoder and a decoder ffmpeg does not have - nothing touches a real
    card): the normalized video is still made, by x264, and the step carries the warning."""
    from app.media import ffprobe
    from app.steps import ingest
    monkeypatch.setenv("REELSTUDIO_GPU", "on")
    monkeypatch.setattr(gpu, "codec", lambda *a: "h264_nvenc_that_is_not_there")
    monkeypatch.setattr(gpu, "decode_args", lambda on_gpu, keep=False: ["-hwaccel", "cuda_that_is_not_there"] if on_gpu else [])
    monkeypatch.setattr(gpu, "make_room", lambda *a, **k: False)
    p = Project.create(make_video(workspace.inbox / "take.mp4", seconds=1))
    ctx = pipeline.Ctx(p, 1, "ingest")
    gpu.bind(ctx)
    try:
        ingest.run(ctx)
    finally:
        gpu.bind(None)
    v = [s for s in ffprobe(ctx.dir / "normalized.mp4")["streams"] if s["codec_type"] == "video"][0]
    assert v["codec_name"] == "h264" and v["pix_fmt"] == "yuv420p"
    warnings = Project(p.slug).state["steps"]["ingest"]["warnings"]
    assert len(warnings) == 1 and warnings[0].startswith("the normalized video is decoded and encoded on the CPU because the graphics card could not do it: ")
    log = ctx.log_path.read_text()
    assert log.count("$ ") == 2 and "h264_nvenc_that_is_not_there" in log and "-c:v libx264 -preset fast -crf 16" in log


@needs_ffmpeg
def test_forced_failure_a_codec_the_card_cannot_decode_is_said(workspace, monkeypatch):
    from app.steps import ingest
    monkeypatch.setenv("REELSTUDIO_GPU", "on")
    monkeypatch.setattr(gpu, "make_room", lambda *a, **k: False)
    seen = []
    monkeypatch.setattr(ingest, "run_ffmpeg", lambda args, **k: seen.append(args) or (_ for _ in ()).throw(RuntimeError("stop here")))
    src = make_video(workspace.inbox / "take.mp4", seconds=1)
    p = Project.create(src)
    real = ingest.video_info
    monkeypatch.setattr(ingest, "video_info", lambda path: {**real(path), "vcodec": "prores"})
    ctx = pipeline.Ctx(p, 1, "ingest")
    gpu.bind(ctx)
    try:
        with pytest.raises(RuntimeError, match="stop here"):
            ingest.run(ctx)
    finally:
        gpu.bind(None)
    assert "-hwaccel" not in seen[0] and "h264_nvenc" in seen[0]         # decoded by the CPU, encoded by the card
    w = Project(p.slug).state["steps"]["ingest"]["warnings"]
    assert w[0].startswith("the raw footage is decoded on the CPU because the graphics card has no decoder for prores")


@needs_ffmpeg
def test_frames_picks_exactly_the_frames_asked_for(tmp_path):
    from app.media import frames, pick_filter
    assert pick_filter(1) is None and pick_filter(5) == "select='not(mod(n\\,5))'"
    assert pick_filter(numbers=[7, 2, 2]) == "select='eq(n\\,2)+eq(n\\,7)'"
    v = make_video(tmp_path / "v.mp4", seconds=1, size="64x48")          # 30 frames
    everything = list(frames(v, (64, 48), False))
    assert len(everything) == 30 and everything[0].shape == (48, 64, 3)
    fifth = list(frames(v, (64, 48), False, every=5))
    assert len(fifth) == 6 and all((a == everything[i * 5]).all() for i, a in enumerate(fifth))
    some = list(frames(v, (64, 48), False, numbers=[20, 3, 20]))
    assert len(some) == 2 and (some[0] == everything[3]).all() and (some[1] == everything[20]).all()
    assert list(frames(v, (64, 48), False, numbers=[])) == []
    with pytest.raises(RuntimeError, match="ffmpeg failed while reading nothing.mp4"):
        list(frames(tmp_path / "nothing.mp4", (64, 48), False))


# ------------------------------------------------------------------ IW: interactive wins

@given(st.lists(st.one_of(st.none(), st.integers(), st.fixed_dictionaries({"is_processing": st.booleans()}),
                          st.fixed_dictionaries({"id": st.integers()})), max_size=8), st.integers(-2, 5))
def test_IW0_others_are_busy_exactly_when_more_is_answered_than_we_asked(slots, mine):
    working = sum(1 for s in slots if isinstance(s, dict) and s.get("is_processing"))
    assert gpu.others_busy(slots, mine) == (working > max(0, mine))


@given(st.floats(0, 10), st.lists(st.tuples(st.floats(0.01, 5), st.booleans()), min_size=1, max_size=40))
def test_IW1_IW2_never_on_while_somebody_is_there_nor_too_soon_after(quiet, looks):
    gate, now, seen, idle_since = gpu.Quiet(quiet), 0.0, False, None
    for dt, busy in looks:
        now += dt
        go = gate.look(now, busy)
        if busy:
            seen, idle_since = True, None
            assert not go                                                # IW1
        elif not seen:
            assert go                                                    # IW2: nobody there from the start: no wait
        else:
            idle_since = now if idle_since is None else idle_since
            assert go == (now - idle_since >= quiet)                     # IW2: only after `quiet` seconds of quiet


def test_IW2_a_gap_between_two_requests_is_not_the_end_of_the_conversation():
    gate = gpu.Quiet(2.0)
    assert not gate.look(0.0, True)
    assert not gate.look(1.0, False) and not gate.look(2.5, False)       # 1.5 s idle: not yet
    assert not gate.look(2.6, True)                                      # the next request: the wait starts again
    assert not gate.look(3.0, False) and not gate.look(4.9, False)
    assert gate.look(5.0, False)                                         # 2 s of quiet


class FakeCtx:
    def __init__(self):
        self.said, self.logs = [], []

    def status(self, msg):
        cancel.check()
        self.said.append(msg)

    def log(self, msg):
        cancel.check()
        self.logs.append(msg)

    def warn(self, msg, **evidence):
        self.logs.append("WARNING: " + msg)


@pytest.fixture
def yielding(workspace, monkeypatch):
    monkeypatch.setenv("REELSTUDIO_YIELD", "on")
    core.save_settings({**core.load_settings(), "gpu": {**core.load_settings()["gpu"], "quiet_seconds": 0.2}})
    ctx = FakeCtx()
    gpu.bind(ctx)
    yield ctx
    gpu.bind(None)


def test_nobody_there_no_wait_and_no_word(yielding):
    assert gpu.wait_for_interactive(busy=lambda: False) == 0.0
    assert yielding.said == [] and yielding.logs == []


def test_the_step_waits_while_somebody_is_answered_and_says_so(yielding):
    answers = iter([True, True, True, False, False, False, False, False, False])
    t0 = time.monotonic()
    waited = gpu.wait_for_interactive(poll=0.05, busy=lambda: next(answers, False))
    assert 0.3 <= time.monotonic() - t0 < 3 and waited >= 0.3            # three busy looks + 0.2 s of quiet
    assert yielding.said[0].startswith("waiting - GPU in use by an interactive app") and yielding.said[-1] == "working"
    assert yielding.logs[0].startswith(gpu.WAITING) and "free again" in yielding.logs[-1]


def test_stop_ends_the_wait(yielding):
    token, out = cancel.CancelToken(), []

    def job():
        gpu.bind(yielding)
        with cancel.bind(token):
            try:
                gpu.wait_for_interactive(poll=0.05, busy=lambda: True)
            except BaseException as e:                                   # noqa: BLE001 - the test looks at what it was
                out.append(e)
    t = threading.Thread(target=job, daemon=True)
    t.start()
    time.sleep(0.3)
    assert t.is_alive() and yielding.said                                # it is waiting, and shows it
    token.cancel()
    t.join(3)
    assert not t.is_alive() and isinstance(out[0], cancel.Stopped)


def _state(pid: int) -> str:
    """R running, S sleeping, T stopped (Linux /proc)."""
    with open(f"/proc/{pid}/stat") as f:
        return f.read().rsplit(")", 1)[1].split()[0]


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc")
def test_the_program_doing_the_work_sleeps_through_the_wait_and_wakes_after(yielding):
    work = subprocess.Popen([sys.executable, "-c", "import time\nwhile True: time.sleep(0.01)"])
    try:
        seen = []

        def busy():
            seen.append(_state(work.pid))
            return len(seen) <= 4
        gpu.wait_for_interactive(poll=0.05, busy=busy, hold=work)
        assert seen[0] in "RS" and set(seen[1:5]) == {"T"}               # asleep from the first busy look on
        time.sleep(0.1)
        assert _state(work.pid) in "RS" and work.poll() is None          # awake again, and alive
        token = cancel.CancelToken()                                     # a stop during the wait wakes it too
        with cancel.bind(token):
            threading.Timer(0.3, token.cancel).start()
            with pytest.raises(cancel.Stopped):
                gpu.wait_for_interactive(poll=0.05, busy=lambda: True, hold=work)
        time.sleep(0.1)
        assert _state(work.pid) in "RS"
    finally:
        work.kill()
        work.wait()


@needs_ffmpeg
def test_ffmpeg_pauses_while_somebody_is_answered_and_then_finishes(yielding, tmp_path, monkeypatch):
    from app.media import run_ffmpeg
    answers = iter([False, True, True, True, True])
    monkeypatch.setattr(llm, "interactive_busy", lambda: next(answers, False))
    gpu._last_look.t = 0.0
    real = gpu.breathe
    monkeypatch.setattr(gpu, "breathe", lambda every=1.0, hold=None: real(0.0, hold))     # look at every line ffmpeg prints
    out = tmp_path / "out.mp4"
    run_ffmpeg(["-f", "lavfi", "-i", "testsrc=size=64x48:rate=30:duration=2", "-c:v", "libx264", "-preset", "ultrafast", str(out)],
               log=lambda s: None)
    assert out.stat().st_size > 1000
    assert any(s.startswith(gpu.WAITING) for s in yielding.said) and yielding.said[-1] == "working"


def test_switched_off_never_looks(yielding, monkeypatch):
    monkeypatch.setenv("REELSTUDIO_YIELD", "off")
    assert gpu.wait_for_interactive(busy=lambda: (_ for _ in ()).throw(AssertionError("looked"))) == 0.0
    monkeypatch.setenv("REELSTUDIO_YIELD", "on")
    core.save_settings({**core.load_settings(), "gpu": {**core.load_settings()["gpu"], "yield_to_interactive": False}})
    assert gpu.wait_for_interactive(busy=lambda: (_ for _ in ()).throw(AssertionError("looked"))) == 0.0


def test_breathe_looks_at_most_once_a_while_and_is_a_place_to_stop(yielding):
    looks = []
    import app.llm as real
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(real, "interactive_busy", lambda: looks.append(1) and False)
        gpu._last_look.t = 0.0
        for _ in range(50):
            gpu.breathe(every=30)
        assert len(looks) == 1
    token = cancel.CancelToken()
    with cancel.bind(token):
        token.cancel()
        with pytest.raises(cancel.Stopped):
            gpu.breathe(every=30)


# ------------------------------------------------------------------ the model server: who is being answered, whose model

@pytest.fixture
def server(workspace, monkeypatch):
    """A stand-in llama.cpp router with gemma-4 (the interactive apps' model) and qwen."""
    monkeypatch.setattr(llm, "_did", {"ours": None, "emptied": False})
    monkeypatch.setattr(llm, "_mine", 0)
    monkeypatch.setattr(llm, "_gpu", lambda: None)
    with fake_llama(models=("gemma-4", "qwen")) as fake:
        core.save_settings({**core.load_settings(), "llamacpp": {**core.load_settings()["llamacpp"], "base_url": fake.url}})
        fake.state["gemma-4"] = "loaded"
        yield fake


def test_interactive_busy_sees_other_peoples_requests_only(server):
    assert llm.interactive_busy() is False
    assert server.slot_asks == ["gemma-4"]                               # only the LOADED model is asked about
    server.busy = 1
    assert llm.interactive_busy() is True
    server.busy = 0
    server.state["qwen"] = "loading"                                     # somebody asked for another model
    assert llm.interactive_busy() is True
    server.state["qwen"] = "unloaded"
    assert llm.interactive_busy() is False


def test_our_own_request_does_not_count_as_somebody_else(server):
    server.hold = threading.Event()
    server.reply = " ".join(map(str, range(600)))                                        # enough bytes for the first ones to arrive
    seen, done = [], threading.Event()

    def ask():
        llm.set_sink(lambda kind, payload: done.set() if kind == "output" else None)
        llm._stream_local({"model": "gemma-4", "messages": []}, "gemma-4")
    t = threading.Thread(target=ask, daemon=True)
    t.start()
    assert done.wait(5)
    try:
        assert server.in_flight == 1 and llm._mine == 1
        seen.append(llm.interactive_busy())                              # one slot works: it is ours
        server.busy = 1
        seen.append(llm.interactive_busy())                              # two work: one is somebody else's
    finally:
        server.hold.set()
        t.join(5)
    assert seen == [False, True] and llm._mine == 0


def test_a_server_that_is_down_or_plain_is_nobody(workspace, monkeypatch):
    core.save_settings({**core.load_settings(), "llamacpp": {**core.load_settings()["llamacpp"], "base_url": "http://127.0.0.1:9"}})
    assert llm.interactive_busy() is False


offered = st.lists(st.sampled_from(["gemma-4", "qwen", "other"]), unique=True, max_size=3)


@given(st.one_of(st.none(), st.just(""), st.sampled_from(["gemma-4", "qwen"])), offered, offered,
       st.one_of(st.none(), st.sampled_from(["gemma-4", "qwen", "other"])), st.booleans(),
       st.one_of(st.none(), st.sampled_from(["gemma-4", "qwen"])))
def test_HM1_HM4_should_restore(home, offers, live, ours, emptied, next_model):
    got = llm.should_restore(home, offers, live, ours, emptied, next_model)
    if not home or home not in offers or home in live:
        assert not got                                                   # HM1
    if any(m != ours for m in live):
        assert not got                                                   # HM2: somebody else's model stays
    if next_model and next_model != home:
        assert not got                                                   # HM4
    if home and home in offers and not (next_model and next_model != home):
        if not live and emptied:
            assert got                                                   # HM3: we emptied it, it is still empty
        if live and ours is not None and all(m == ours for m in live) and home not in live:
            assert got                                                   # HM3: only our own model is loaded
    if not emptied and ours is None:
        assert not got                                                   # we did nothing: nothing to undo


def test_the_home_model_comes_back_after_reelstudio_emptied_the_server(server):
    said = []
    assert llm.unload_all(said.append) is True and server.unloads == ["gemma-4"]
    assert llm.changed_server()
    assert llm.restore_home(said.append) is True
    assert server.loads == ["gemma-4"] and server.state["gemma-4"] == "loaded"
    assert not llm.changed_server() and llm.restore_home(said.append) is False     # once
    assert any("putting gemma-4 back" in s for s in said)


def test_the_home_model_comes_back_after_a_step_used_another_model(server):
    llm.ensure_loaded("qwen", lambda s: None)
    assert server.state == {"gemma-4": "unloaded", "qwen": "loaded"}
    assert llm.restore_home(lambda s: None, next_model="qwen") is False             # HM4: the next step wants qwen too
    assert server.loads == ["qwen"]
    assert llm.restore_home(lambda s: None, next_model="gemma-4") is True
    assert server.loads == ["qwen", "gemma-4"] and server.state["gemma-4"] == "loaded"


def test_a_model_somebody_else_loaded_is_left_alone(server):
    llm.unload_all(lambda s: None)
    server.state["qwen"] = "loaded"                                      # another app chose qwen meanwhile
    assert llm.restore_home(lambda s: None) is False and server.loads == []
    assert server.state["qwen"] == "loaded"


def test_nothing_is_restored_when_reelstudio_changed_nothing(server):
    server.state["gemma-4"] = "unloaded"                                 # somebody else unloaded it
    assert llm.restore_home(lambda s: None) is False and server.loads == []


def test_no_home_model_set_nothing_is_restored(server):
    core.save_settings({**core.load_settings(), "llamacpp": {**core.load_settings()["llamacpp"], "home_model": ""}})
    llm.unload_all(lambda s: None)
    assert llm.restore_home(lambda s: None) is False and server.loads == []


def test_unload_waits_until_nobody_is_being_answered(server, monkeypatch):
    monkeypatch.setenv("REELSTUDIO_YIELD", "on")
    core.save_settings({**core.load_settings(), "gpu": {**core.load_settings()["gpu"], "quiet_seconds": 0.1}})
    server.busy = 1
    threading.Timer(0.6, lambda: setattr(server, "busy", 0)).start()
    t0, said = time.monotonic(), []
    llm.unload_all(said.append)
    assert time.monotonic() - t0 >= 0.6 and server.unloads == ["gemma-4"]
    assert said[0].startswith(gpu.WAITING)


def test_a_home_model_squeezed_onto_the_cpu_during_our_gpu_work_is_loaded_again(server, monkeypatch):
    llm.unload_all(lambda s: None)
    server.state["gemma-4"] = "loaded"                                   # the glasses asked while WhisperX held the card
    monkeypatch.setattr(llm, "_gpu", lambda: (5000, 16000))              # ... so it sits mostly on the CPU
    said = []
    assert llm.restore_home(said.append) is True
    assert server.unloads == ["gemma-4", "gemma-4"] and server.loads == ["gemma-4"]
    assert "mostly on the CPU" in said[0]
    llm.unload_all(lambda s: None)
    server.state["gemma-4"] = "loaded"
    monkeypatch.setattr(llm, "_gpu", lambda: (14500, 16000))             # it got its share: left as it is
    assert llm.restore_home(said.append) is False and server.loads == ["gemma-4"]


def test_the_pipeline_puts_the_home_model_back_after_a_step_and_after_a_failed_job(server, monkeypatch):
    p = Project("2026-12-21-home")
    p.update(slug=p.slug, source_name="x.mp4", status="queued", steps={}, created=time.time())

    def fake_step(name):
        def run(ctx):
            if name.endswith("transcribe"):
                llm.unload_all(ctx.log)                                  # as the real Transcribe does
                assert server.state["gemma-4"] == "unloaded"
            if name.endswith("split"):
                assert server.state["gemma-4"] == "loaded"               # back before the next step began
                raise RuntimeError("enough")
        return type("M", (), {"run": staticmethod(run)})
    monkeypatch.setattr(pipeline.importlib, "import_module", fake_step)
    pipeline.run_project(p, "transcribe")
    assert server.loads == ["gemma-4"] and Project(p.slug).state["steps"]["split"]["error"] == "enough"
    assert "putting gemma-4 back" in (p.dir / "steps" / "02_transcribe" / "log.txt").read_text()


def test_the_next_steps_model(workspace, monkeypatch):
    monkeypatch.setattr(llm, "resolve", lambda spec: spec)
    names = pipeline.STEP_NAMES
    core.save_settings({**core.load_settings(), "steps": {**core.load_settings()["steps"], "plot": "llamacpp:qwen", "split": "claude:sonnet"}})
    assert pipeline._next_local_model(names.index("reframe"), ()) == "qwen"          # plot is next
    assert pipeline._next_local_model(names.index("transcribe"), ()) is None         # split runs Claude: not local
    assert pipeline._next_local_model(names.index("plot"), ()) is None               # Pace & Cut runs no model
    assert pipeline._next_local_model(names.index("cut"), ()) is None                # nor does assemble
    assert pipeline._next_local_model(names.index("assemble"), ()) == "gemma-4"
    assert pipeline._next_local_model(names.index("reframe"), ("plot",)) is None     # plot is kept: cut is next
    assert pipeline._next_local_model(len(names) - 1, ()) is None


# ------------------------------------------------------------------ CD1: ComfyUI on the CPU

@given(st.one_of(st.none(), st.integers(), st.text(max_size=5), st.dictionaries(st.text(max_size=8), st.integers(), max_size=2),
                 st.fixed_dictionaries({"devices": st.lists(st.one_of(st.none(), st.fixed_dictionaries(
                     {"type": st.sampled_from(["cuda", "cpu", "mps", ""]), "name": st.sampled_from(["cuda:0 NVIDIA", "cpu", ""])})), max_size=3)})))
def test_CD1_cpu_device_is_total_and_only_names_a_cpu(stats):
    got = comfy.cpu_device(stats)
    devices = stats.get("devices") if isinstance(stats, dict) else None
    all_cpu = bool(devices) and isinstance(devices, list) and all(isinstance(d, dict) and d.get("type") == "cpu" for d in devices)
    assert (got is not None) == all_cpu
    assert got is None or (isinstance(got, str) and got)


def test_comfyui_on_the_cpu_is_a_warning_on_the_step(step, monkeypatch, card_wanted):
    class R:
        def __init__(self, data):
            self.data = data

        def json(self):
            return self.data
    monkeypatch.setattr(comfy, "alive", lambda: True)
    monkeypatch.setattr(comfy.requests, "get", lambda url, **k: R({"devices": [{"name": "cuda:0 NVIDIA GeForce RTX 5080", "type": "cuda"}]}))
    comfy.ensure_running(step.log)
    assert not Project(step.project.slug).state["steps"].get("render", {}).get("warnings")
    monkeypatch.setattr(comfy.requests, "get", lambda url, **k: R({"devices": [{"name": "cpu", "type": "cpu"}]}))
    comfy.ensure_running(step.log)
    w = Project(step.project.slug).state["steps"]["render"]["warnings"]
    assert len(w) == 1 and w[0].startswith("images are generated on the CPU because ComfyUI found no graphics card it can use")


# ------------------------------------------------------------------ models: WhisperX and the voices fall back, loudly

def test_whisperx_without_cuda_runs_on_the_cpu_with_a_warning(step, monkeypatch, card_wanted):
    """The Transcribe step with stand-in torch / whisperx modules: no CUDA device -> int8 on the CPU."""
    import sys
    import types

    import numpy as np
    loaded = []
    torch = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: False, empty_cache=lambda: None))
    model = types.SimpleNamespace(transcribe=lambda audio, **k: {"language": "en", "segments": [{"start": 0.0, "end": 1.0, "text": " hello there"}]})
    wx = types.SimpleNamespace(
        load_model=lambda size, device, **k: loaded.append((device, k["compute_type"])) or model,
        load_audio=lambda path: np.zeros(16000, np.float32),
        load_align_model=lambda **k: (object(), {}),
        align=lambda segs, *a, **k: {"segments": [{"start": 0.0, "end": 1.0, "text": " hello there",
                                                   "words": [{"word": "hello", "start": 0.0, "end": 0.4}, {"word": "there", "start": 0.5, "end": 1.0}]}]})
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "whisperx", wx)
    from app.steps import transcribe
    monkeypatch.setattr(transcribe, "unload_all", lambda log: None)
    p = step.project
    (p.dir / "steps" / "01_ingest").mkdir(parents=True)
    (p.dir / "steps" / "01_ingest" / "normalized.mp4").write_bytes(b"x")
    ctx = pipeline.Ctx(p, 2, "transcribe")
    gpu.bind(ctx)
    transcribe.run(ctx)
    assert loaded == [("cpu", "int8")]
    w = Project(p.slug).state["steps"]["transcribe"]["warnings"]
    assert w == ["the speech is transcribed on the CPU because the graphics card could not do it: PyTorch finds no CUDA device"]
    assert json.loads((ctx.dir / "transcript.json").read_text())["segments"][0]["text"] == "hello there"
