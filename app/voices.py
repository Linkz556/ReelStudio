"""Who is speaking each sentence, by VOICE (thin I/O around app/speaker.tidy_voices).

Every transcript sentence of >= MIN_LEN seconds gets a speaker embedding (pyannote's open
WeSpeaker ResNet34 model, runs locally, CPU or GPU); sentences are grouped by voice with
average-linkage clustering on cosine similarity. Two groups are only different people when
their voices are clearly apart (similarity < MAX_SIM, measured on our couch footage: different
people 0.14-0.22, one voice split in two 0.48), and a "voice" heard in a single sentence is
treated as unknown. The reframe step links each voice to a face (speaker.match_voices).

Returns None when anything is unavailable (model, audio) - reframe then falls back to mouth motion.
"""
from __future__ import annotations

import subprocess
import warnings

MODEL = "pyannote/wespeaker-voxceleb-resnet34-LM"
MIN_LEN = 1.0          # s: shorter sentences don't carry enough voice
MAX_SIM = 0.4          # cosine similarity above which two groups are the same person
SR = 16000


def _audio(src: str):
    import numpy as np
    pcm = subprocess.run(["ffmpeg", "-v", "error", "-i", src, "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(pcm, np.float32).copy()


def voice_similarities(E, labels) -> str:
    """Cosine similarity between the average voice of every two speakers, as text for the log.
    E: one unit-length embedding per row; labels: the voice id of each row (None = no voice)."""
    import numpy as np
    cents = {}
    for v in sorted({l for l in labels if l is not None}):
        c = np.mean([e for e, l in zip(E, labels) if l == v], axis=0)
        cents[v] = c / (np.linalg.norm(c) + 1e-12)
    return ", ".join(f"voice {a} / voice {b}: {float(cents[a] @ cents[b]):.2f}"
                     for a in cents for b in cents if a < b) or "only one voice"


def sentence_voices(src: str, segments: list[dict], log) -> list[int | None] | None:
    """Voice id per sentence (None = too short / outlier), or None if voices can't be used."""
    try:
        import numpy as np
        import torch
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            from pyannote.audio import Inference, Model
            from pyannote.core import Segment
            from sklearn.cluster import AgglomerativeClustering
        from .speaker import tidy_voices

        idx = [i for i, g in enumerate(segments) if float(g["end"]) - float(g["start"]) >= MIN_LEN]
        if len(idx) < 2:
            return None
        wav = torch.from_numpy(_audio(src))[None]
        audio = {"waveform": wav, "sample_rate": SR}

        def embed(on_gpu: bool):
            """One voice print per sentence, on one device from the start (the graphics card
            first, app/gpu.py; on the CPU with a warning when it cannot)."""
            if on_gpu and not torch.cuda.is_available():
                raise RuntimeError("PyTorch finds no CUDA device")
            inf = Inference(Model.from_pretrained(MODEL), window="whole", device=torch.device("cuda" if on_gpu else "cpu"))
            try:
                return [np.asarray(inf.crop(audio, Segment(float(segments[i]["start"]), float(segments[i]["end"]))),
                                   dtype=np.float64).ravel() for i in idx]
            finally:
                del inf
                if on_gpu:
                    torch.cuda.empty_cache()

        from . import gpu
        E = np.stack(gpu.first("models", "the voices are told apart", embed, log))
        E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-12
        lab = AgglomerativeClustering(n_clusters=None, metric="cosine", linkage="average",
                                      distance_threshold=1.0 - MAX_SIM).fit_predict(E)
        labels: list[int | None] = [None] * len(segments)
        for i, l in zip(idx, lab):
            labels[i] = int(l)
        out = tidy_voices(labels)                                                     # TV1-TV4
        k = len({v for v in out if v is not None})
        log(f"voices: {k} speaker(s) heard in {len(idx)} sentences "
            f"({sum(v is None for v in out) - (len(segments) - len(idx))} outlier sentence(s) ignored)")
        if k > 2:                                # MAX_SIM was measured on two people: show the numbers for more
            log("voice similarity between speakers: " + voice_similarities(E, [out[i] for i in idx])
                + f" (below {MAX_SIM} = different people)")
        return out
    except Exception as e:                       # never fail the reframe over this
        log(f"voices unavailable ({type(e).__name__}: {e}) - following mouth motion only")
        return None
