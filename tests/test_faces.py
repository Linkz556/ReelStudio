"""app/faces.py: YuNet run by PyTorch gives the faces OpenCV gives, and the arithmetic around
the network keeps its promises. The network runs on the CPU here (same code, device "cpu");
on the real card: tests/test_gpu_real.py.

  YN1  same faces as OpenCV          NM1, NM2  which boxes stay          DC1  where a box is put
"""
from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from app import cancel, faces, gpu
from app.core import ASSETS

MODEL = ASSETS / "models" / "yunet.onnx"
cv2 = pytest.importorskip("cv2")
torch = pytest.importorskip("torch")


def picture(seed: int, w: int, h: int) -> np.ndarray:
    """Noise with soft blobs: nothing a person would call a face, but the network gives hundreds
    of low-scored candidates on it - enough to compare every part of its answer."""
    rng = np.random.RandomState(seed)
    small = rng.randint(0, 255, (h // 8 + 1, w // 8 + 1, 3), np.uint8)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)


def face_drawing(w: int, h: int, cx: float, cy: float, r: float) -> np.ndarray:
    """A drawn face (skin oval, eyes, nose, mouth): YuNet finds it with a high score."""
    im = np.full((h, w, 3), 90, np.uint8)
    c = (int(cx), int(cy))
    cv2.ellipse(im, c, (int(r * 0.78), int(r)), 0, 0, 360, (150, 180, 225), -1)
    for sx in (-1, 1):
        cv2.ellipse(im, (int(cx + sx * r * 0.32), int(cy - r * 0.18)), (int(r * 0.14), int(r * 0.07)), 0, 0, 360, (250, 250, 250), -1)
        cv2.circle(im, (int(cx + sx * r * 0.32), int(cy - r * 0.18)), max(1, int(r * 0.06)), (40, 30, 20), -1)
        cv2.line(im, (int(cx + sx * r * 0.5), int(cy - r * 0.36)), (int(cx + sx * r * 0.16), int(cy - r * 0.34)), (60, 50, 40), max(1, int(r * 0.05)))
    cv2.line(im, (c[0], int(cy - r * 0.1)), (int(cx - r * 0.06), int(cy + r * 0.22)), (110, 140, 190), max(1, int(r * 0.05)))
    cv2.ellipse(im, (c[0], int(cy + r * 0.5)), (int(r * 0.3), int(r * 0.1)), 0, 0, 180, (80, 80, 170), max(1, int(r * 0.07)))
    return cv2.GaussianBlur(im, (5, 5), 0)


@pytest.fixture(scope="module")
def nets():
    made = {}

    def get(size, score=0.6):
        key = (size, score)
        if key not in made:
            made[key] = (faces.CvYuNet(MODEL, size, score, 0.3, 5000), faces.TorchYuNet(MODEL, size, score, 0.3, 5000, device="cpu"))
        return made[key]
    return get


def same(a, b, pixels=1.0, score=0.01) -> None:
    assert (a is None) == (b is None)
    if a is None:
        return
    assert len(a) == len(b)
    assert np.abs(a[:, :14] - b[:, :14]).max() <= pixels                 # box and the five landmarks
    assert np.abs(a[:, 14] - b[:, 14]).max() <= score


@pytest.mark.parametrize("size", [(640, 800), (640, 360), (540, 960), (333, 251)])
def test_YN1_the_same_faces_as_opencv_on_drawn_faces(nets, size):
    w, h = size
    cv, tc = nets(size)
    found = 0
    for cx, cy, r in ((0.5, 0.5, 0.25), (0.3, 0.4, 0.16), (0.7, 0.6, 0.1), (0.5, 0.3, 0.33)):
        im = face_drawing(w, h, cx * w, cy * h, r * min(w, h))
        a, b = cv.detect(im)[1], tc.detect(im)[1]
        same(a, b)
        found += a is not None
    assert found >= 2, "the drawing is no longer a face to YuNet: this test compares nothing"
    assert tc.detect(np.zeros((h, w, 3), np.uint8))[1] is None and cv.detect(np.zeros((h, w, 3), np.uint8))[1] is None


@pytest.mark.parametrize("size", [(640, 800), (320, 240), (333, 251)])
def test_YN1_the_same_candidates_as_opencv_at_any_score(nets, size):
    """With the score bar almost on the floor every cell's answer is compared, not only real faces."""
    cv, tc = nets(size, 0.02)
    compared = 0
    for seed in range(4):
        im = picture(seed, *size)
        a, b = cv.detect(im)[1], tc.detect(im)[1]
        same(a, b)
        compared += 0 if a is None else len(a)
    assert compared >= 20


def test_YN1_several_pictures_at_once_give_what_one_at_a_time_gives(nets):
    size = (640, 800)
    _, tc = nets(size, 0.02)
    ims = [picture(s, *size) for s in range(3)] + [face_drawing(640, 800, 320, 400, 200)]
    together = tc.detect_many(ims)
    for im, got in zip(ims, together):
        same(tc.detect(im)[1], got, pixels=1e-2, score=1e-4)
    with pytest.raises(ValueError, match="the detector was made for 640x800"):
        tc.detect_many([np.zeros((10, 10, 3), np.uint8)])


def test_the_onnx_file_is_the_network_this_runner_knows():
    g = faces.read_onnx(MODEL)
    assert {op for op, *_ in g["nodes"]} <= {"Conv", "Relu", "MaxPool", "Resize", "Add", "Transpose", "Reshape", "Sigmoid"}
    assert set(g["outputs"]) >= {f"{k}_{s}" for k in ("cls", "obj", "bbox", "kps") for s in faces.STRIDES}
    with pytest.raises((ValueError, StopIteration, IndexError)):
        faces.read_onnx(__file__)                                        # not an ONNX file: refused, not misread


@given(st.integers(1, 4000), st.integers(1, 4000))
def test_padded_is_the_next_multiple_of_32(w, h):
    pw, ph = faces.padded(w, h)
    assert pw % 32 == 0 and ph % 32 == 0 and 0 <= pw - w < 32 and 0 <= ph - h < 32


# ------------------------------------------------------------------ NM: which boxes stay

boxes = st.lists(st.tuples(st.floats(0, 600), st.floats(0, 600), st.floats(1, 300), st.floats(1, 300), st.floats(0, 1)),
                 max_size=25)


def as_faces(rows) -> np.ndarray:
    out = np.zeros((len(rows), 15), np.float32)
    for i, (x, y, w, h, s) in enumerate(rows):
        out[i, :4], out[i, 14] = (x, y, w, h), s
    return out


@given(boxes, st.floats(0.05, 0.95), st.floats(0.05, 0.9), st.integers(0, 30))
def test_NM1_NM2_keep(rows, score, nms, top_k):
    all_faces = as_faces(rows)
    kept = faces.keep(all_faces, score, nms, top_k)
    assert len(kept) <= top_k and (kept[:, 14] > score).all()                               # NM1
    assert all(kept[i, 14] >= kept[i + 1, 14] for i in range(len(kept) - 1))                # best first
    for i in range(len(kept)):
        for j in range(i):
            assert faces._overlap(kept[i], kept[j]) <= nms                                  # no two kept overlap too much
    above = sorted((f for f in all_faces if f[14] > score), key=lambda f: -f[14])
    if above and top_k > 0:
        assert kept[0, 14] == above[0][14]                                                  # the best one always stays
    looked_at = above[:top_k]
    for f in looked_at:                                                                     # NM2
        is_kept = any((f == k).all() for k in kept)
        covered = any(faces._overlap(f, k) > nms and k[14] >= f[14] for k in kept)
        assert is_kept or covered


@given(boxes, st.floats(0.05, 0.9))
def test_NM_same_as_opencvs_own_suppression(rows, nms):
    """cv2.dnn.NMSBoxes is what FaceDetectorYN uses: keep() picks the same boxes."""
    all_faces = as_faces(rows)
    score = 0.3
    kept = faces.keep(all_faces, score, nms, 5000)
    if not len(all_faces):
        assert len(kept) == 0
        return
    rects = [[int(v) for v in f[:4]] for f in all_faces]
    idx = cv2.dnn.NMSBoxes(rects, [float(f[14]) for f in all_faces], score, nms, top_k=5000)
    want = sorted(float(all_faces[i, 14]) for i in np.array(idx).reshape(-1))
    assert sorted(float(s) for s in kept[:, 14]) == pytest.approx(want)


# ------------------------------------------------------------------ DC: where a box is put

@settings(deadline=None, max_examples=40)
@given(st.integers(1, 8), st.integers(1, 8), st.integers(0, 2**31 - 1))
def test_DC1_every_box_sits_where_its_cell_says(cols32, rows32, seed):
    pw, ph = cols32 * 32, rows32 * 32
    rng = np.random.RandomState(seed)
    cls, obj, box, kps = [], [], [], []
    for s in faces.STRIDES:
        n = (pw // s) * (ph // s)
        cls.append(rng.uniform(-0.5, 1.5, n)); obj.append(rng.uniform(-0.5, 1.5, n))
        box.append(rng.uniform(-2, 2, (n, 4))); kps.append(rng.uniform(-3, 3, (n, 10)))
    out = faces.decode(cls, obj, box, kps, pw, ph)
    assert out.shape == (sum((pw // s) * (ph // s) for s in faces.STRIDES), 15) and np.isfinite(out).all()
    assert ((out[:, 14] >= 0) & (out[:, 14] <= 1)).all() and (out[:, 2] > 0).all() and (out[:, 3] > 0).all()
    at = 0
    for s, b in zip(faces.STRIDES, box):
        cols, lines = pw // s, ph // s
        for i in rng.randint(0, cols * lines, 5):
            row, col = divmod(int(i), cols)
            f = out[at + i]
            assert f[0] + f[2] / 2 == pytest.approx((col + b[i, 0]) * s, abs=1e-2)          # the box's centre
            assert f[1] + f[3] / 2 == pytest.approx((row + b[i, 1]) * s, abs=1e-2)
            assert f[2] == pytest.approx(np.exp(b[i, 2]) * s, rel=1e-4)
        at += cols * lines


def test_decode_of_nothing_is_nothing():
    assert faces.decode([], [], [], [], 0, 0).shape == (0, 15)
    assert faces.keep(np.zeros((0, 15)), 0.6, 0.3, 50).shape == (0, 15)


# ------------------------------------------------------------------ the detector the steps get: GPU first, never silent

class Broken:
    where = "GPU"

    def __init__(self, error):
        self.error, self.calls = error, 0

    def detect_many(self, images):
        self.calls += 1
        raise self.error


def test_with_the_card_switched_off_the_detector_is_opencv_and_says_nothing(monkeypatch):
    monkeypatch.setenv("REELSTUDIO_GPU", "off")
    said = []
    det = faces.detector((320, 240), log=said.append)
    assert det.where == "CPU" and said == []
    assert det.detect(np.zeros((240, 320, 3), np.uint8)) == (1, None)


def test_no_cuda_means_opencv_with_a_warning(monkeypatch):
    monkeypatch.setenv("REELSTUDIO_GPU", "on")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    said = []
    det = faces.detector((320, 240), log=said.append)
    assert det.where == "CPU"
    assert said == ["WARNING: faces are looked for on the CPU because the graphics card could not do it: PyTorch finds no CUDA device"]


def test_a_card_that_gives_up_in_the_middle_hands_over_to_opencv_from_that_picture_on(monkeypatch):
    monkeypatch.setenv("REELSTUDIO_GPU", "on")
    said = []
    cpu = faces.CvYuNet(MODEL, (640, 800), 0.6, 0.3, 50)
    broken = Broken(RuntimeError("CUDA out of memory. Tried to allocate 20.00 MiB"))
    det = faces.Finder(broken, lambda: cpu, said.append)
    im = face_drawing(640, 800, 320, 400, 200)
    first = det.detect_many([im, im])
    assert det.where == "CPU" and broken.calls == 1
    same(first[0], cpu.detect(im)[1], pixels=0, score=0)                 # that very picture was looked at again
    assert said == ["WARNING: faces are looked for on the CPU because the graphics card gave up: CUDA out of memory. Tried to allocate 20.00 MiB"]
    det.detect(im)
    assert broken.calls == 1 and len(said) == 1                          # it stays on the CPU, and says it once


def test_a_stop_during_detection_is_a_stop():
    det = faces.Finder(Broken(cancel.Stopped()), lambda: None)
    with pytest.raises(cancel.Stopped):
        det.detect_many([np.zeros((8, 8, 3), np.uint8)])
    token = cancel.CancelToken()
    det = faces.Finder(Broken(RuntimeError("driver gone")), lambda: None)
    with cancel.bind(token):
        token.cancel()
        with pytest.raises(cancel.Stopped):                              # a failure caused by the stop is the stop
            det.detect_many([np.zeros((8, 8, 3), np.uint8)])
