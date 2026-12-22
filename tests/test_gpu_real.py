"""The GPU rules against the REAL graphics card (NVDEC, NVENC, PyTorch CUDA). Opt-in, because
the suite must run anywhere and must not take the card from other jobs:

    REELSTUDIO_TEST_GPU=1 pytest tests/test_gpu_real.py

  - NVDEC gives the very pixels the CPU decoder gives
  - NVENC at -cq CRF+3 is as close to the source as x264 at that CRF (within half a dB)
  - a failure of the real encoder (H.264 asked for a picture wider than the card's 4096) ends
    on the CPU with the warning
  - YN1 on the card: the faces OpenCV finds, within a pixel
"""
from __future__ import annotations

import os
import re
import subprocess

import numpy as np
import pytest

from app import faces, gpu
from app.core import ASSETS
from app.media import ffprobe, frames, run_ffmpeg
from tests.test_faces import face_drawing, picture, same

pytestmark = pytest.mark.skipif(os.environ.get("REELSTUDIO_TEST_GPU") != "1", reason="needs the real graphics card: REELSTUDIO_TEST_GPU=1")


@pytest.fixture(autouse=True)
def card_on(monkeypatch):
    monkeypatch.setenv("REELSTUDIO_GPU", "on")


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    """Five seconds of a moving test picture with fine detail, losslessly stored."""
    out = tmp_path_factory.mktemp("gpu-real") / "ref.mkv"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=1080x1920:rate=30:duration=5",
                    "-vf", "noise=alls=6:allf=t,format=yuv420p", "-c:v", "libx264", "-qp", "0", "-preset", "ultrafast", str(out)], check=True)
    return out


def psnr(a, b) -> float:
    out = subprocess.run(["ffmpeg", "-v", "info", "-i", str(a), "-i", str(b), "-lavfi", "psnr", "-f", "null", "-"],
                         capture_output=True, text=True).stderr
    return float(re.search(r"average:([0-9.]+|inf)", out)[1])


def test_nvdec_gives_the_cpu_decoders_pixels(clip, tmp_path):
    # an ordinary H.264 file, as a camera writes it (the lossless reference is a profile no card decodes)
    video = tmp_path / "camera.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(clip), "-c:v", "libx264", "-crf", "12", "-preset", "veryfast", str(video)], check=True)
    cpu = list(frames(video, (1080, 1920), False, every=30))
    card = list(frames(video, (1080, 1920), True, every=30))
    assert len(cpu) == len(card) == 5
    assert all((a == b).all() for a, b in zip(cpu, card))


@pytest.mark.parametrize("crf,preset", [(16, "fast"), (17, "fast"), (19, "medium")])
def test_nvenc_is_as_close_to_the_source_as_x264(clip, tmp_path, crf, preset):
    out = {}
    for on_gpu in (False, True):
        out[on_gpu] = tmp_path / f"{'nvenc' if on_gpu else 'x264'}.mp4"
        run_ffmpeg([*gpu.decode_args(on_gpu), "-i", str(clip), *gpu.encode_args(crf, preset, (1080, 1920), on_gpu),
                    "-movflags", "+faststart", str(out[on_gpu])], log=lambda s: None)
    v = [s for s in ffprobe(out[True])["streams"] if s["codec_type"] == "video"][0]
    assert v["codec_name"] == "h264" and v["pix_fmt"] == "yuv420p"       # what Instagram takes
    assert psnr(out[True], clip) >= psnr(out[False], clip) - 0.5


def test_hevc_above_4096(tmp_path):
    from app import llm
    need, card = gpu.vram_mb(encode=[(5760, 2880)]), llm._gpu()
    if card is not None and not gpu.enough(card[1] - card[0], need):
        pytest.skip(f"the card has {card[1] - card[0]} MB free; a 5760x2880 encoder needs about {need} MB "
                    "(in a real run gpu.make_room unloads the local model first)")
    out = tmp_path / "wide.mp4"
    run_ffmpeg(["-f", "lavfi", "-i", "testsrc2=size=5760x2880:rate=30:duration=1",
                *gpu.encode_args(17, "fast", (5760, 2880), True), "-movflags", "+faststart", str(out)], log=lambda s: None)
    v = [s for s in ffprobe(out)["streams"] if s["codec_type"] == "video"][0]
    assert v["codec_name"] == "hevc" and v["codec_tag_string"] == "hvc1" and v["pix_fmt"] == "yuv420p"


def test_a_real_encoder_failure_ends_on_the_cpu_with_the_warning(tmp_path, monkeypatch):
    """H.264 on the card ends at 4096 pixels: asked for more, NVENC itself refuses."""
    monkeypatch.setattr(gpu, "codec", lambda *a: "h264_nvenc")
    out, said = tmp_path / "wide.mp4", []

    def encode(on_gpu: bool) -> str:
        run_ffmpeg(["-f", "lavfi", "-i", "testsrc2=size=4480x256:rate=30:duration=1",
                    *gpu.encode_args(17, "fast", (4480, 256), on_gpu), str(out)], log=lambda s: None)
        return "gpu" if on_gpu else "cpu"
    assert gpu.first("video", "the wide video is encoded", encode, said.append) == "cpu"
    assert len(said) == 1 and said[0].startswith("WARNING: the wide video is encoded on the CPU because the graphics card could not do it: ")
    v = [s for s in ffprobe(out)["streams"] if s["codec_type"] == "video"][0]
    assert v["codec_name"] == "h264" and v["width"] == 4480


def test_YN1_on_the_card(tmp_path):
    import torch
    assert torch.cuda.is_available()
    size = (640, 800)
    for score in (0.6, 0.02):
        cv, card = faces.CvYuNet(ASSETS / "models" / "yunet.onnx", size, score, 0.3, 5000), faces.detector(size, score, 0.3, 5000)
        assert card.where == "GPU"
        ims = [face_drawing(640, 800, 320, 400, 200), face_drawing(640, 800, 200, 300, 90)] + [picture(s, *size) for s in range(3)]
        for im, got in zip(ims, card.detect_many(ims)):
            want = cv.detect(im)[1]
            if score == 0.6:
                same(want, got, pixels=1.0, score=0.01)
            else:                                                        # at the floor a candidate may fall either side of the bar
                assert abs((0 if want is None else len(want)) - (0 if got is None else len(got))) <= 3
    assert torch.cuda.memory_reserved() < 600 * 2**20                    # it must fit beside the loaded model
    faces.release()
