"""3. Reframe: any aspect ratio -> 1080x1920 that follows the person who is TALKING.

Face detection (OpenCV YuNet) is sampled ~6x per second. Every face is linked to a person
over time; each person's mouth motion - scored against that person's OWN average, so a
listener with a beard or a moving cap is not mistaken for the talker - decides who says each
transcript sentence (app/speaker.py, property-tested). When two or more people are in shot, the
VOICE decides first (app/voices.py: sentences grouped by speaker embedding, each voice linked
to the face whose mouth moves most over all of its sentences) - a listener who nods or turns
their head can no longer steal the camera. The camera follows that person:
dead-zone + smoothing while they talk, a cut just before the sentence where the speaker
changes, never a drift to a listener; "mm-hmm"s don't move it. Every frame is then cropped and piped to ffmpeg.
Outputs: crop_track.json (editable: x/y centre + speaker per sample), reframed.mp4
"""
import subprocess

from .. import audit

import numpy as np

from ..core import read_json, write_json
from ..speaker import (camera_path, choose_speaker, crop_at, link_tracks, match_voices, pauses_from_words,
                       sentence_scores, speaker_by_segment, speech_mask)

OUT_W, OUT_H = 1080, 1920
DEADZONE = 0.04      # ignore face moves smaller than 4% of frame width
SMOOTH = 0.15        # EMA factor per sample (lower = calmer camera)
HEADROOM = 0.36      # face centre sits 36% down from the top when cropping vertically


def _patch(gray, cx: float, cy: float, w: float, h: float):
    """A small fixed-size grayscale patch (scale-free, so face size doesn't matter)."""
    import cv2
    x0, y0 = int(max(cx - w / 2, 0)), int(max(cy - h / 2, 0))
    p = gray[y0:y0 + max(int(h), 1), x0:x0 + max(int(w), 1)]
    return cv2.resize(p, (32, 16)).astype(np.float32) if p.size else None


def _detect(src: str, fps: float, log) -> tuple[list[dict], int, int, int]:
    """Every face per sample with its mouth + eye patches (full-resolution pixels)."""
    import cv2

    from ..core import ASSETS

    cap = cv2.VideoCapture(src)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    every = max(1, round(fps / 6))
    det = None
    samples, i, W, H = [], 0, 0, 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        if i % every == 0:
            ok, frame = cap.retrieve()
            if not ok:
                break
            H, W = frame.shape[:2]
            sw, sh = 640, int(640 * H / W)
            k = W / sw
            small = cv2.resize(frame, (sw, sh))
            if det is None:   # OpenCV YuNet face detector (assets/models/yunet.onnx)
                det = cv2.FaceDetectorYN.create(str(ASSETS / "models" / "yunet.onnx"), "",
                                                (sw, sh), 0.6, 0.3, 50)
            _, faces = det.detect(small)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            found = []
            for f in faces if faces is not None else []:
                f = f * k                         # YuNet: x y w h, eyes, nose, mouth corners, score
                x, y, w, h = (float(v) for v in f[:4])
                # mouth + jaw relative to the face box: steadier than the mouth-corner landmarks,
                # which jitter on beards (tested on a 2-person clip: 95% vs 61% of speech right)
                # + the upper face (eyes/brows): it changes when the HEAD moves (nodding, shaking,
                # turning to look at the talker) but hardly when only the mouth talks
                found.append({"x": (x + w / 2) / W, "y": (y + h / 2) / H, "w": w / W,
                              "mouth": _patch(gray, x + w / 2, y + 0.80 * h, 0.55 * w, 0.35 * h),
                              "upper": _patch(gray, x + w / 2, y + 0.38 * h, 0.80 * w, 0.30 * h)})
            samples.append({"t": round(i / fps, 3), "faces": found})
        i += 1
    cap.release()
    log(f"sampled {len(samples)} frames, faces found in {sum(1 for s in samples if s['faces'])}, "
        f"2+ faces in {sum(1 for s in samples if len(s['faces']) > 1)}")
    return samples, W, H, n


HEAD_K = 0.8         # mouth motion minus this much upper-face motion = talking, not head movement


def _follow_speaker(samples: list[dict], segments: list[dict], log, voices: list | None = None) -> list[dict]:
    """Faces -> person ids -> mouth activity -> who says each sentence -> camera path.
    voices: voice id per sentence (app/voices.py) - when given, the voice decides who talks."""
    ids = link_tracks([s["faces"] for s in samples])                                   # LT1-LT4
    activity: list[dict[int, float]] = []
    prev: dict[int, tuple] = {}
    for s, row in zip(samples, ids):
        act, cur = {}, {}
        for f, p in zip(s["faces"], row):
            m, u = f["mouth"], f.get("upper")
            if m is None:
                continue
            if p in prev:
                dm = float(np.abs(m - prev[p][0]).mean())
                du = float(np.abs(u - prev[p][1]).mean()) if u is not None and prev[p][1] is not None else 0.0
                act[p] = max(0.0, dm - HEAD_K * du)
            else:
                act[p] = 0.0
            cur[p] = (m, u)
        prev = cur                                # only compare with the sample right before
        activity.append(act)
    times = [s["t"] for s in samples]
    fallback = [max(zip(s["faces"], row), key=lambda fp: fp[0]["w"])[1] if s["faces"] else None
                for s, row in zip(samples, ids)]                       # largest face, to start on
    words = [w for seg in segments for w in seg.get("words", [])]
    assigned = None
    if segments and voices and any(v is not None for v in voices):
        wt = [{"s": w.get("start", w.get("s")), "e": w.get("end", w.get("e"))} for w in words
              if w.get("start", w.get("s")) is not None and w.get("end", w.get("e")) is not None]
        speaking = speech_mask(times, wt, pad=0.1)        # per sample: True = someone speaks, False = silence
        scores = sentence_scores(times, activity, segments, speaking)                   # NS1-NS4
        link = match_voices(voices, scores)                                            # MV1-MV4
        assigned = [link.get(v) if v is not None else None for v in voices]
        log("voice -> face: " + (", ".join(f"voice {v} = person {p}" for v, p in sorted(link.items()))
                                 or "no voice could be linked to a face"))
        audit.decision("voices linked to faces", {f"voice {v}": f"person {p}" for v, p in link.items()} or "none",
                       "each voice goes to the face whose mouth moves most (vs its own average) over all of "
                       "that voice's sentences, one face per voice", "MV1-MV4",
                       sentences=sum(v is not None for v in voices))
        if not link:
            assigned = None
    if segments:
        why: list[dict] = []
        speaker = speaker_by_segment(times, activity, segments, fallback, explain=why,
                                     assigned=assigned)                                 # SS1-SS8
        for w in why:
            audit.decision(f"who is talking: sentence {w['sentence']} [{w['start']}-{w['end']}s]", w["choice"],
                           w["why"], "SS1-SS7", text=w["text"], mouth_scores=w["mouth_scores"],
                           **({"turn_starts": w["turn_starts"]} if "turn_starts" in w else {}))
    else:                                         # no transcript: sliding-window fallback
        speaker = choose_speaker(times, activity, speech_mask(times, words), fallback,
                                 pauses=pauses_from_words(words))                         # SP1-SP6
    track = camera_path(samples, ids, speaker, DEADZONE, SMOOTH)                       # CP1-CP4
    people = len({p for row in ids for p in row})
    switches = sum(1 for a, b in zip(speaker, speaker[1:]) if a is not None and b is not None and a != b)
    log(f"{people} person track(s); following whoever is talking - {switches} speaker change(s)")
    cuts = [(round(times[k], 2), speaker[k]) for k in range(1, len(speaker))
            if speaker[k] is not None and speaker[k - 1] is not None and speaker[k] != speaker[k - 1]]
    audit.decision("camera cuts", [f"{t}s -> person {p}" for t, p in cuts] or "no cut",
                   "hard cut at the first sample of each new speaker's turn (HC1); within a turn the crop "
                   "follows that face smoothly (CP1-CP4)", "HC1-HC3, CP1-CP4", people=people,
                   samples=len(times), deadzone=DEADZONE, smooth=SMOOTH)
    return track


def run(ctx) -> None:
    src = ctx.out("ingest") / "normalized.mp4"
    probe = read_json(ctx.out("ingest") / "probe.json")["normalized"]
    fps = probe["fps"]

    track_path = ctx.dir / "crop_track.json"
    existing = read_json(track_path)
    if existing and existing.get("locked"):
        ctx.log("crop_track.json is marked locked - using your hand-edited track")
        ctx.decide("camera path", "hand-edited track", "crop_track.json is marked locked")
        track, W, H = existing["track"], existing["width"], existing["height"]
    else:
        samples, W, H, _ = _detect(str(src), fps, ctx.log)
        tr = read_json(ctx.out("transcribe") / "transcript.json") or {}
        segments = tr.get("segments", [])
        voices = None
        people_seen = max((len(x["faces"]) for x in samples), default=0)
        if segments and people_seen > 1:          # only needed when there is someone to choose between
            ctx.status("telling the voices apart")
            from ..voices import sentence_voices
            voices = sentence_voices(str(src), segments, ctx.log)
        track = _follow_speaker(samples, segments, ctx.log, voices)
        write_json(track_path, {"width": W, "height": H, "locked": False,
                                "note": "edit x/y (0-1) and set locked:true to keep on re-run",
                                "track": track})
    ctx.artifact(track_path, "crop track (editable)")
    ctx.progress(0.3)

    # crop window in source pixels
    if W / H > OUT_W / OUT_H:          # wider than 9:16 -> crop the sides
        cw, ch = int(H * OUT_W / OUT_H) // 2 * 2, H
    else:                              # taller/narrower -> crop top/bottom
        cw, ch = W, min(H, int(W * OUT_H / OUT_W) // 2 * 2)
    ctx.log(f"source {W}x{H} -> crop {cw}x{ch} -> {OUT_W}x{OUT_H}")

    ts = np.array([p["t"] for p in track]) if track else np.array([0.0])
    xs = np.array([p["x"] for p in track]) if track else np.array([0.5])
    ys = np.array([p["y"] for p in track]) if track else np.array([0.4])
    tsl, xsl, ysl = ts.tolist(), xs.tolist(), ys.tolist()
    spk = [p.get("speaker") for p in track] if track else [None]   # hand-edited tracks: no cuts

    import cv2
    out = ctx.dir / "reframed.mp4"
    ff_cmd = ["ffmpeg", "-y", "-loglevel", "error",
         "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{OUT_W}x{OUT_H}", "-r", str(fps), "-i", "-",
         "-i", str(src), "-map", "0:v", "-map", "1:a",
         "-c:v", "libx264", "-preset", "fast", "-crf", "17", "-pix_fmt", "yuv420p",
         "-c:a", "copy", "-shortest", "-movflags", "+faststart", str(out)]
    audit.tool("ffmpeg", ff_cmd, purpose="encode the 9:16 crop (frames piped from the camera path)")
    ff = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE)
    cap = cv2.VideoCapture(str(src))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = i / fps
        px, py = crop_at(tsl, xsl, ysl, spk, t)       # HC1-HC3: a cut, never a whip-pan
        cx, cy = float(px) * W, float(py) * H
        x0 = int(min(max(cx - cw / 2, 0), W - cw))
        y0 = int(min(max(cy - ch * HEADROOM, 0), H - ch))
        crop = frame[y0:y0 + ch, x0:x0 + cw]
        ff.stdin.write(cv2.resize(crop, (OUT_W, OUT_H), interpolation=cv2.INTER_AREA).tobytes())
        i += 1
        if i % 30 == 0:
            ctx.progress(0.3 + 0.7 * i / total)
    cap.release()
    ff.stdin.close()
    if ff.wait() != 0:
        raise RuntimeError("ffmpeg failed while writing reframed.mp4")
    ctx.artifact(out, "reframed 9:16 video")
