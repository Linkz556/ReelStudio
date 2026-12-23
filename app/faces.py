"""Finding faces (YuNet, assets/models/yunet.onnx) - on the graphics card first.

OpenCV runs YuNet on the CPU only (the pip build has no CUDA), and so does the onnxruntime that
is installed. PyTorch is already here with CUDA (WhisperX needs it), so the same network is run
with it: the .onnx file is read directly (it is a small protobuf: 53 convolutions and a handful
of other operations), its weights go to the card, and what comes out is turned into faces by the
same arithmetic OpenCV's FaceDetectorYN uses. No package had to be added for this.

    det = faces.detector((w, h))        # GPU, or OpenCV on the CPU with a warning (app/gpu.py)
    _, found = det.detect(bgr_image)    # exactly like cv2.FaceDetectorYN: rows of 15 numbers
                                        # x y w h, 5 landmarks (x y each), score - or None
    det.detect_many([image, ...])       # several pictures of the detector's size in one go

Invariants (tests/test_faces.py):
  YN1  same faces as OpenCV on the CPU: the same number of faces in a picture, every box,
       landmark and score within a pixel / 0.01 (tested on real pictures and on noise)
  NM1  keep(): no two kept boxes overlap by more than `nms`; the best-scored box is always
       kept; kept boxes come best first; at most top_k, none below `score`
  NM2  ... and a box above `score` is only dropped because a better kept box overlaps it by
       more than `nms` (or because top_k was reached)
  DC1  decode() is total and puts every box where its cell says: the centre of a cell's box
       lies at (cell + offset) * stride
"""
from __future__ import annotations

import struct
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

STRIDES = (8, 16, 32)
DIVISOR = 32                 # the picture is padded to a multiple of this (right and bottom), as OpenCV does


# --------------------------------------------------------------------------- reading the .onnx file (protobuf by hand)

def _varint(b: bytes, i: int) -> tuple[int, int]:
    r = s = 0
    while True:
        c = b[i]
        i += 1
        r |= (c & 0x7F) << s
        s += 7
        if c < 0x80:
            return r, i


def _fields(b: bytes):
    """(field number, wire type, value) for every field of one protobuf message."""
    i = 0
    while i < len(b):
        key, i = _varint(b, i)
        f, w = key >> 3, key & 7
        if w == 0:
            v, i = _varint(b, i)
        elif w == 1:
            v, i = b[i:i + 8], i + 8
        elif w == 2:
            n, i = _varint(b, i)
            v, i = b[i:i + n], i + n
        elif w == 5:
            v, i = b[i:i + 4], i + 4
        else:
            raise ValueError(f"not an ONNX file this reader understands (wire type {w})")
        yield f, w, v


def _ints(values: list, packed_or_plain: list) -> list[int]:
    out: list[int] = []
    for w, v in packed_or_plain:
        if w == 0:
            out.append(v)
        else:                                         # packed: varints one after the other
            i = 0
            while i < len(v):
                x, i = _varint(v, i)
                out.append(x)
    return [x - (1 << 64) if x >= 1 << 63 else x for x in out]


def _tensor(b: bytes) -> tuple[str, np.ndarray]:
    dims, dtype, name, raw, floats, int64s = [], 1, "", None, [], []
    for f, w, v in _fields(b):
        if f == 1:
            dims.append((w, v))
        elif f == 2:
            dtype = v
        elif f == 8:
            name = v.decode()
        elif f == 9:
            raw = v
        elif f == 4:
            floats.append((w, v))
        elif f == 7:
            int64s.append((w, v))
    shape = _ints([], dims)
    if dtype == 1:                                    # float32
        if raw is not None:
            data = np.frombuffer(raw, "<f4")
        else:
            data = np.concatenate([np.frombuffer(v, "<f4") for _, v in floats]) if floats else np.zeros(0, "<f4")
    elif dtype == 7:                                  # int64
        data = np.frombuffer(raw, "<i8") if raw is not None else np.array(_ints([], int64s), "<i8")
    else:
        raise ValueError(f"ONNX tensor '{name}' has a type this reader does not know ({dtype})")
    return name, data.reshape(shape).copy()


def read_onnx(path: Path) -> dict:
    """{"nodes": [(op, inputs, outputs, attributes)], "weights": {name: array}, "outputs": [names]}"""
    graph = next(v for f, w, v in _fields(Path(path).read_bytes()) if f == 7)
    nodes, weights, outputs = [], {}, []
    for f, w, v in _fields(graph):
        if f == 1:
            ins, outs, op, attrs = [], [], "", {}
            for nf, nw, nv in _fields(v):
                if nf == 1:
                    ins.append(nv.decode())
                elif nf == 2:
                    outs.append(nv.decode())
                elif nf == 4:
                    op = nv.decode()
                elif nf == 5:
                    name, ints, value = "", [], None
                    for af, aw, av in _fields(nv):
                        if af == 1:
                            name = av.decode()
                        elif af == 2:
                            value = struct.unpack("<f", av)[0]
                        elif af == 3:
                            value = av
                        elif af == 4:
                            value = av.decode()
                        elif af == 8:
                            ints.append((aw, av))
                    attrs[name] = _ints([], ints) if ints else value
            nodes.append((op, ins, outs, attrs))
        elif f == 5:
            name, arr = _tensor(v)
            weights[name] = arr
        elif f == 12:
            outputs.append(next(nv.decode() for nf, nw, nv in _fields(v) if nf == 1))
    return {"nodes": nodes, "weights": weights, "outputs": outputs}


# --------------------------------------------------------------------------- pure: from the network's numbers to faces

def padded(w: int, h: int) -> tuple[int, int]:
    """The size the picture is padded to (OpenCV: the next multiple of 32)."""
    return ((int(w) - 1) // DIVISOR + 1) * DIVISOR, ((int(h) - 1) // DIVISOR + 1) * DIVISOR


def decode(cls: Sequence, obj: Sequence, box: Sequence, kps: Sequence, pad_w: int, pad_h: int) -> np.ndarray:
    """All candidate faces of one picture, (n, 15): what FaceDetectorYN::postProcess computes.
    cls / obj / box / kps: per stride (8, 16, 32) arrays of shape (cells,), (cells,), (cells, 4),
    (cells, 10), cells row by row. DC1."""
    rows = []
    for s, c, o, b, k in zip(STRIDES, cls, obj, box, kps):
        cols, lines = pad_w // s, pad_h // s
        n = cols * lines
        c, o = np.asarray(c, np.float32).reshape(-1)[:n], np.asarray(o, np.float32).reshape(-1)[:n]
        b, k = np.asarray(b, np.float32).reshape(-1, 4)[:n], np.asarray(k, np.float32).reshape(-1, 10)[:n]
        col = np.tile(np.arange(cols, dtype=np.float32), lines)[:len(c)]
        row = np.repeat(np.arange(lines, dtype=np.float32), cols)[:len(c)]
        out = np.empty((len(c), 15), np.float32)
        w, h = np.exp(b[:, 2]) * s, np.exp(b[:, 3]) * s
        out[:, 0] = (col + b[:, 0]) * s - w / 2
        out[:, 1] = (row + b[:, 1]) * s - h / 2
        out[:, 2], out[:, 3] = w, h
        out[:, 4:14:2] = (k[:, 0::2] + col[:, None]) * s
        out[:, 5:14:2] = (k[:, 1::2] + row[:, None]) * s
        out[:, 14] = np.sqrt(np.clip(c, 0, 1) * np.clip(o, 0, 1))
        rows.append(out)
    return np.concatenate(rows) if rows else np.zeros((0, 15), np.float32)


def _overlap(a: np.ndarray, b: np.ndarray) -> float:
    """Intersection over union of two boxes x y w h (whole pixels, as OpenCV's NMSBoxes sees them)."""
    ax, ay, aw, ah = (int(v) for v in a[:4])
    bx, by, bw, bh = (int(v) for v in b[:4])
    iw, ih = min(ax + aw, bx + bw) - max(ax, bx), min(ay + ah, by + bh) - max(ay, by)
    inter = max(iw, 0) * max(ih, 0)
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def keep(faces: np.ndarray, score: float, nms: float, top_k: int) -> np.ndarray:
    """The faces that stay (NM1, NM2): above `score`, best first, at most top_k looked at, none
    overlapping a better one by more than `nms` - cv2.dnn.NMSBoxes, as FaceDetectorYN uses it."""
    faces = np.asarray(faces, np.float32).reshape(-1, 15)
    order = [i for i in np.argsort(-faces[:, 14], kind="stable") if faces[i, 14] > score][:max(0, int(top_k))]
    kept: list[int] = []
    for i in order:
        if all(_overlap(faces[i], faces[j]) <= nms for j in kept):
            kept.append(i)
    return faces[kept]


# --------------------------------------------------------------------------- the network on the card (PyTorch)

class TorchYuNet:
    """YuNet run by PyTorch on `device`. Same interface as cv2.FaceDetectorYN.detect."""

    where = "GPU"

    def __init__(self, model: Path, size: Sequence[int], score: float, nms: float, top_k: int, device: str = "cuda") -> None:
        import torch
        self.torch = torch
        self.size, self.score, self.nms, self.top_k = (int(size[0]), int(size[1])), float(score), float(nms), int(top_k)
        self.device = torch.device(device)
        g = read_onnx(model)
        self.nodes, self.outputs = g["nodes"], g["outputs"]
        self.weights = {k: torch.from_numpy(v).to(self.device) for k, v in g["weights"].items()}
        known = {"Conv", "Relu", "MaxPool", "Resize", "Add", "Transpose", "Reshape", "Sigmoid"}
        strange = {op for op, *_ in self.nodes} - known
        if strange:
            raise RuntimeError("the face model uses operations this GPU runner does not know: " + ", ".join(sorted(strange)))
        if not set(self.outputs) >= {f"{k}_{s}" for k in ("cls", "obj", "bbox", "kps") for s in STRIDES}:
            raise RuntimeError("the face model is not the YuNet this GPU runner knows (other outputs)")
        self.last_use: dict[str, int] = {}            # a value is dropped after the last node that reads it:
        for i, (_, ins, _, _) in enumerate(self.nodes):   # the card's memory is shared with a 14 GB model
            for name in ins:
                self.last_use[name] = i
        self.detect_many([np.zeros((self.size[1], self.size[0], 3), np.uint8)])      # fails here, not in the middle of a clip

    def _run(self, x):
        """The graph, node by node (ONNX lists them in the order they can be computed)."""
        F, v = self.torch.nn.functional, dict(self.weights)
        v[self.nodes[0][1][0]] = x                    # whatever the file calls its input
        for i, (op, ins, outs, a) in enumerate(self.nodes):
            if op == "Conv":
                pads = a.get("pads") or [0, 0, 0, 0]
                y = F.conv2d(v[ins[0]], v[ins[1]], v[ins[2]] if len(ins) > 2 else None, stride=a.get("strides") or 1,
                             padding=(pads[0], pads[1]), dilation=a.get("dilations") or 1, groups=a.get("group") or 1)
            elif op == "Relu":
                y = F.relu(v[ins[0]])
            elif op == "MaxPool":
                y = F.max_pool2d(v[ins[0]], a["kernel_shape"], a.get("strides") or a["kernel_shape"])
            elif op == "Resize":                      # nearest, twice the size (asymmetric / floor)
                y = F.interpolate(v[ins[0]], scale_factor=[float(s) for s in v[ins[2]].tolist()[2:]], mode="nearest")
            elif op == "Add":
                y = v[ins[0]] + v[ins[1]]
            elif op == "Transpose":
                y = v[ins[0]].permute(*a["perm"])
            elif op == "Reshape":                     # (1, -1, c) in the file: one picture; here any number
                y = v[ins[0]].reshape(v[ins[0]].shape[0], -1, int(v[ins[1]].tolist()[-1]))
            else:
                y = self.torch.sigmoid(v[ins[0]])
            v[outs[0]] = y
            for name in ins:
                if self.last_use[name] == i and name not in self.weights:
                    del v[name]
        return {k: v[k] for k in self.outputs}

    def detect_many(self, images: Sequence[np.ndarray]) -> list[np.ndarray | None]:
        """Faces in several pictures of the detector's size, in one run of the network."""
        torch = self.torch
        w, h = self.size
        pw, ph = padded(w, h)
        batch = np.zeros((len(images), ph, pw, 3), np.uint8)
        for i, im in enumerate(images):
            if im.shape[0] != h or im.shape[1] != w:
                raise ValueError(f"picture is {im.shape[1]}x{im.shape[0]}, the detector was made for {w}x{h}")
            batch[i, :h, :w] = im
        with torch.inference_mode():
            x = torch.from_numpy(batch).to(self.device).permute(0, 3, 1, 2).float()
            out = {k: t.float().cpu().numpy() for k, t in self._run(x).items()}
        found = []
        for i in range(len(images)):
            cand = decode([out[f"cls_{s}"][i] for s in STRIDES], [out[f"obj_{s}"][i] for s in STRIDES],
                          [out[f"bbox_{s}"][i] for s in STRIDES], [out[f"kps_{s}"][i] for s in STRIDES], pw, ph)
            faces = keep(cand[cand[:, 14] > self.score], self.score, self.nms, self.top_k)
            found.append(faces if len(faces) else None)
        return found

    def detect(self, image: np.ndarray):
        return 1, self.detect_many([image])[0]


class CvYuNet:
    """OpenCV's own YuNet on the CPU, with the same two methods."""

    where = "CPU"

    def __init__(self, model: Path, size: Sequence[int], score: float, nms: float, top_k: int) -> None:
        import cv2
        self.det = cv2.FaceDetectorYN.create(str(model), "", (int(size[0]), int(size[1])), score, nms, top_k)

    def detect(self, image: np.ndarray):
        return self.det.detect(image)

    def detect_many(self, images: Sequence[np.ndarray]) -> list[np.ndarray | None]:
        return [self.det.detect(im)[1] for im in images]


class Finder:
    """What detector() hands out: the card's YuNet for as long as it works. If it fails in the
    middle of a clip (out of memory, a driver error) OpenCV on the CPU takes over from that
    very picture on - with a warning (app/gpu.py: never silent) - and stays."""

    def __init__(self, det, cpu: Callable[[], "CvYuNet"], log: Callable[[str], None] | None = None) -> None:
        self.det, self._cpu, self._log = det, cpu, log

    @property
    def where(self) -> str:
        return self.det.where

    def _fall_back(self, error: Exception) -> None:
        from . import cancel, gpu
        cancel.check()                                # a stop is not a failure of the card
        gpu.warn(f"faces are looked for on the CPU because the graphics card gave up: {gpu.reason(error)}",
                 self._log, job="faces are looked for", kind="faces", error=str(error)[-600:])
        self.det = self._cpu()
        release()

    def detect_many(self, images: Sequence[np.ndarray]) -> list[np.ndarray | None]:
        if self.det.where == "GPU":
            try:
                return self.det.detect_many(images)
            except Exception as e:                    # not BaseException: a stop passes through
                self._fall_back(e)
        return self.det.detect_many(images)

    def detect(self, image: np.ndarray):
        return 1, self.detect_many([image])[0]


def release() -> None:
    """Give back the memory PyTorch keeps on the card for later (what is in use stays)."""
    import sys
    torch = sys.modules.get("torch")
    try:
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def detector(size: Sequence[int], score: float = 0.6, nms: float = 0.3, top_k: int = 50,
             log: Callable[[str], None] | None = None) -> Finder:
    """A YuNet for pictures of `size` (w, h): on the graphics card, or - with a warning - OpenCV
    on the CPU when the card cannot (no CUDA, out of memory, a model file it does not know)."""
    from . import gpu
    from .core import ASSETS
    model = ASSETS / "models" / "yunet.onnx"

    def cpu() -> CvYuNet:
        return CvYuNet(model, size, score, nms, top_k)

    def make(on_gpu: bool):
        if not on_gpu:
            return cpu()
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("PyTorch finds no CUDA device")
        return TorchYuNet(model, size, score, nms, top_k)

    return Finder(gpu.first("faces", "faces are looked for", make, log), cpu, log)
