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

360 footage (Insta360, probe.json projection "equirect"): the people can be anywhere round the
camera, so faces are looked for on six flat views cut out of the sphere, and a face's place is
its direction (yaw, pitch - app/sphere.py). The same tracker follows the talker by voice, with
x as a circle (the short way round, never a pan across the whole room), and every frame of the
reel is a flat 9:16 view cut out of the full-size 360 picture in that direction.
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

# 360 footage: where faces are looked for, and how the tracker's numbers translate to a circle
VIEW_YAWS = (0, 60, 120, 180, 240, 300)   # six views round the horizon, each 90 degrees wide and 60 apart:
VIEW_PITCH, VIEW_HFOV = 0.0, 90.0         # a face cut by the side of one view is whole in the next
VIEW_W, VIEW_H = 640, 800                 # taller than wide: 51 degrees up and down (a camera held low looks up at faces)
MAX_JUMP_360 = 12 / 360    # a face moves less than 12 degrees between samples (people sit 20+ apart)
DEADZONE_360 = 0.018       # the same share of the 9:16 view as DEADZONE is of a flat crop (~6 degrees)
STILL_DEG = 0.05           # the view's lookup table is reused while the camera moved less than this
# Where the mouth is in a face box depends on where the camera is: held low it looks up at people
# and the mouth sits much higher in the box than from eye level (seen on real footage: the fixed
# "80% down" patch was all beard and chin, and that man's talking went unnoticed). So on 360
# footage the lower face is kept as a strip, and each PERSON's mouth window is placed where the
# detector's mouth corners are for that person on average (steady: one place per person).
STRIP_TOP, STRIP_BOTTOM, STRIP_ROWS = 0.40, 1.05, 48      # the strip: this part of the box height, in 48 rows
MOUTH_HIGH = 0.35                                         # the mouth window is this much of the box height
JAW = 0.04                                                # centred a little below the mouth corners (mouth + jaw)
# Two more things real handheld footage showed (2026-12-20, three people in a dim room):
#  - a dark beard round a dark mouth changes far fewer grey levels than a mouth in a lit face, so
#    patches are compared by their PATTERN (brightness and contrast evened out), not their levels
#  - a face in profile has no mouth to measure: the patch is half background, which moves when the
#    camera does. Eyes closer together than FRONTAL of the face width = turned away = not measured
FRONTAL = 0.33            # measured: facing the camera 0.40-0.48, in profile 0.12-0.26


def _even(patch):
    """The patch with its brightness and contrast evened out (flat patches stay flat: the +4
    keeps sensor noise from being blown up to full contrast)."""
    return None if patch is None else (patch - patch.mean()) / (patch.std() + 4.0) * 20.0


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


def _faces_360(frame, views: list, det) -> list[dict]:
    """Every face in one 360 picture, each person once, with mouth + upper-face patches.
    views: [(View, map_x, map_y)] - the flat views to look in (their lookup tables made once)."""
    import cv2

    from .. import sphere

    H, W = frame.shape[:2]
    found = []
    for view, mx, my in views:
        flat = cv2.remap(frame, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        _, faces = det.detect(flat)
        for f in faces if faces is not None else []:
            x, y, w, h = (float(v) for v in f[:4])       # YuNet: x y w h, eyes, nose, mouth corners, score
            if w < 4 or h < 4:
                continue
            if x < 2 or x + w > view.w - 2:
                continue        # cut by the side of this view: a half face, with the wrong centre and size -
                                # the neighbouring view has all of it (seen on real footage as a second "person")
            yaw, pitch = sphere.view_to_angles(view, x + w / 2, y + h / 2)
            found.append({"yaw": yaw, "pitch": pitch, "ang_w": sphere.angular_width(view, x + w / 2, y + h / 2, w),
                          "off": sphere.angle_between((yaw, pitch), (view.yaw, view.pitch)), "ratio": h / w,
                          "mouth_at": (float(f[11] + f[13]) / 2 - y) / h,      # mouth corners, as a share of the box height
                          "eyes": abs(float(f[4] - f[6])) / w})                 # eye to eye, as a share of the box width
    out = []
    for d in sphere.merge_detections(found):                                           # SP4
        # the patches come from a small view centred on the face itself: undistorted, and the same
        # whichever of the six views found the face (a person on an edge does not seem to "move")
        box = 60.0                                        # the face is this many pixels wide in its own view
        own = sphere.View(d["yaw"], d["pitch"], 128, 128, box / 2 / np.tan(np.radians(d["ang_w"]) / 2))
        gray = cv2.cvtColor(cv2.remap(frame, *sphere.view_maps(own, W, H), cv2.INTER_LINEAR,
                                      borderMode=cv2.BORDER_WRAP), cv2.COLOR_BGR2GRAY)
        w, h = box, box * min(d["ratio"], 2.0)
        x, y = 64 - w / 2, 64 - h / 2
        fx, fy = sphere.angles_to_xy(d["yaw"], d["pitch"])
        strip_h = (STRIP_BOTTOM - STRIP_TOP) * h
        strip = gray[int(max(y + STRIP_TOP * h, 0)):int(y + STRIP_TOP * h) + max(int(strip_h), 1),
                     int(x + 0.225 * w):int(x + 0.775 * w)]
        out.append({"x": fx, "y": fy, "w": d["ang_w"] / 360.0,
                    "yaw": round(d["yaw"], 2), "pitch": round(d["pitch"], 2), "ang_w": round(d["ang_w"], 2),
                    "mouth_at": round(min(max(d["mouth_at"], 0.0), 1.5), 3), "eyes": round(d["eyes"], 3),
                    "lower": cv2.resize(strip, (32, STRIP_ROWS)).astype(np.float32) if strip.size else None,
                    "mouth": None,                                         # placed per person: _place_mouths
                    "upper": _patch(gray, x + w / 2, y + 0.38 * h, 0.80 * w, 0.30 * h)})
    return out


def mouth_rows(mouth_at: float) -> tuple[int, int]:
    """Rows of the lower-face strip that hold the mouth, for mouth corners `mouth_at` of the way
    down the face box. Invariant MR1: always MOUTH_HIGH of the box high and inside the strip,
    whatever mouth_at is; centred JAW below the corners when that fits."""
    per_box = STRIP_ROWS / (STRIP_BOTTOM - STRIP_TOP)                 # strip rows per box height
    n = round(MOUTH_HIGH * per_box)
    top = round((mouth_at + JAW - MOUTH_HIGH / 2 - STRIP_TOP) * per_box) if mouth_at == mouth_at else 0
    top = min(max(top, 0), STRIP_ROWS - n)
    return top, top + n


def _place_mouths(samples: list[dict]) -> None:
    """Give every face of a 360 video its mouth patch: the rows of its lower-face strip where that
    PERSON's mouth is (the median of the detector's mouth corners over the person's whole track).
    A face turned away (FRONTAL) gets no mouth patch: it is not scored in that sample."""
    ids = link_tracks([s["faces"] for s in samples], MAX_JUMP_360, True)               # LT1-LT5
    seen: dict[int, list[float]] = {}
    for s, row in zip(samples, ids):
        for f, p in zip(s["faces"], row):
            seen.setdefault(p, []).append(f["mouth_at"])
    rows = {p: mouth_rows(float(np.median(v))) for p, v in seen.items()}              # MR1
    for s, row in zip(samples, ids):
        for f, p in zip(s["faces"], row):
            low = f.pop("lower", None)
            f["mouth"] = _even(low[rows[p][0]:rows[p][1]]) if low is not None and f["eyes"] >= FRONTAL else None
            f["upper"] = _even(f["upper"])


def _detect_360(src: str, fps: float, log) -> tuple[list[dict], int]:
    """Every face per sample of a 360 video, as directions. Same samples as _detect, with x = yaw
    as a fraction of the full turn (it wraps) and y = pitch from straight up (0) to straight down (1)."""
    import cv2

    from .. import sphere
    from ..core import ASSETS

    cap = cv2.VideoCapture(src)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    every = max(1, round(fps / 6))
    det, views = None, []
    samples, i = [], 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        if i % every == 0:
            ok, frame = cap.retrieve()
            if not ok:
                break
            if det is None:
                H, W = frame.shape[:2]
                det = cv2.FaceDetectorYN.create(str(ASSETS / "models" / "yunet.onnx"), "",
                                                (VIEW_W, VIEW_H), 0.6, 0.3, 50)
                for yaw in VIEW_YAWS:
                    v = sphere.View.of(yaw, VIEW_PITCH, VIEW_W, VIEW_H, hfov=VIEW_HFOV)
                    views.append((v, *sphere.view_maps(v, W, H)))                          # VM1, made once
            samples.append({"t": round(i / fps, 3), "faces": _faces_360(frame, views, det)})
        i += 1
    cap.release()
    _place_mouths(samples)
    most = max((len(s["faces"]) for s in samples), default=0)
    log(f"sampled {len(samples)} frames of the 360° picture ({len(VIEW_YAWS)} views each), faces found in "
        f"{sum(1 for s in samples if s['faces'])}, 2+ faces in {sum(1 for s in samples if len(s['faces']) > 1)}, "
        f"at most {most} at once")
    return samples, n


HEAD_K = 0.8         # mouth motion minus this much upper-face motion = talking, not head movement


def _follow_speaker(samples: list[dict], segments: list[dict], log, voices: list | None = None,
                    wrap: bool = False) -> list[dict]:
    """Faces -> person ids -> mouth activity -> who says each sentence -> camera path.
    voices: voice id per sentence (app/voices.py) - when given, the voice decides who talks.
    wrap: 360 footage - x is a circle (LT5, CP5)."""
    jump, deadzone = (MAX_JUMP_360, DEADZONE_360) if wrap else (0.08, DEADZONE)
    ids = link_tracks([s["faces"] for s in samples], jump, wrap)                       # LT1-LT5
    activity: list[dict[int, float]] = []
    prev: dict[int, tuple] = {}
    unseen: list[tuple[int, int]] = []            # 360: (sample, person) in shot with the mouth out of sight
    for s, row in zip(samples, ids):
        act, cur = {}, {}
        for f, p in zip(s["faces"], row):
            m, u = f["mouth"], f.get("upper")
            if m is None:
                if wrap:
                    unseen.append((len(activity), p))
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
    if unseen:
        # A face turned away is still a person in shot (the camera may cut to them when their voice
        # says so); their mouth just says nothing then: neither talking nor silent = their own middle.
        own: dict[int, list[float]] = {}
        for act in activity:
            for p, a in act.items():
                own.setdefault(p, []).append(a)
        for k, p in unseen:
            activity[k][p] = float(np.median(own[p])) if p in own else 0.0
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
    track = camera_path(samples, ids, speaker, deadzone, SMOOTH, wrap)                 # CP1-CP5
    people = len({p for row in ids for p in row})
    switches = sum(1 for a, b in zip(speaker, speaker[1:]) if a is not None and b is not None and a != b)
    log(f"{people} person track(s)" + (" round the sphere" if wrap else "")
        + f"; following whoever is talking - {switches} speaker change(s)")
    cuts = [(round(times[k], 2), speaker[k]) for k in range(1, len(speaker))
            if speaker[k] is not None and speaker[k - 1] is not None and speaker[k] != speaker[k - 1]]
    audit.decision("camera cuts", [f"{t}s -> person {p}" for t, p in cuts] or "no cut",
                   "hard cut at the first sample of each new speaker's turn (HC1); within a turn the crop "
                   "follows that face smoothly (CP1-CP4)", "HC1-HC3, CP1-CP4", people=people,
                   samples=len(times), deadzone=deadzone, smooth=SMOOTH)
    return track


def run(ctx) -> None:
    src = ctx.out("ingest") / "normalized.mp4"
    whole = read_json(ctx.out("ingest") / "probe.json")
    probe = whole["normalized"]
    fps = probe["fps"]
    sphere_in = whole.get("projection") == "equirect"        # 360 footage: the frame is the whole sphere
    if sphere_in:
        from .. import sphere
        from ..insta360 import stitch_settings
        vfov = stitch_settings(ctx.settings)["view_vfov"]                                 # ST1

    track_path = ctx.dir / "crop_track.json"
    existing = read_json(track_path)
    if existing and existing.get("locked"):
        ctx.log("crop_track.json is marked locked - using your hand-edited track")
        ctx.decide("camera path", "hand-edited track", "crop_track.json is marked locked")
        track, W, H = existing["track"], existing["width"], existing["height"]
    else:
        if sphere_in:
            small = ctx.out("ingest") / "analysis.mp4"       # the low-resolution copy (from the camera's proxy)
            ctx.status("looking for faces all round the camera")
            samples, _ = _detect_360(str(small if small.exists() else src), fps, ctx.log)
            W, H = probe["width"], probe["height"]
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
        track = _follow_speaker(samples, segments, ctx.log, voices, wrap=sphere_in)
        if sphere_in:
            for p in track:
                if p["speaker"] is None:                     # nobody seen yet: look straight ahead (front lens)
                    p["x"], p["y"] = 0.0, 0.5
                yaw, pitch = sphere.xy_to_angles(p["x"], p["y"])
                p.update(yaw=round(yaw, 2), pitch=round(pitch, 2), vfov=vfov)
            ctx.decide("people round the camera", max((len(x["faces"]) for x in samples), default=0),
                       "most faces seen in one sample of the 360° picture (six flat views, a face seen in two "
                       "views counted once)", "SP4", views=len(VIEW_YAWS), samples=len(samples))
            write_json(track_path, {"width": W, "height": H, "locked": False, "projection": "equirect", "vfov": vfov,
                                    "note": "edit x/y and set locked:true to keep on re-run. x = direction round the "
                                            "camera as a fraction of the full turn (0 = straight ahead, 0.25 = to the "
                                            "right, it wraps at 1); y = 0 straight up, 0.5 the horizon, 1 straight "
                                            "down. yaw/pitch (degrees) are x/y for reading only",
                                    "track": track})
        else:
            write_json(track_path, {"width": W, "height": H, "locked": False,
                                    "note": "edit x/y (0-1) and set locked:true to keep on re-run",
                                    "track": track})
    ctx.artifact(track_path, "crop track (editable)")
    ctx.progress(0.3)

    # crop window in source pixels
    if sphere_in:
        cw = ch = 0
        ctx.log(f"360° source {W}x{H} -> flat view {vfov:g}° high, {sphere.View.of(0, 0, OUT_W, OUT_H, vfov=vfov).hfov:.0f}° "
                f"wide -> {OUT_W}x{OUT_H}")
    elif W / H > OUT_W / OUT_H:        # wider than 9:16 -> crop the sides
        cw, ch = int(H * OUT_W / OUT_H) // 2 * 2, H
    else:                              # taller/narrower -> crop top/bottom
        cw, ch = W, min(H, int(W * OUT_H / OUT_W) // 2 * 2)
    if not sphere_in:
        ctx.log(f"source {W}x{H} -> crop {cw}x{ch} -> {OUT_W}x{OUT_H}")

    ts = np.array([p["t"] for p in track]) if track else np.array([0.0])
    xs = np.array([p["x"] for p in track]) if track else np.array([0.0 if sphere_in else 0.5])
    ys = np.array([p["y"] for p in track]) if track else np.array([0.5 if sphere_in else 0.4])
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
    if sphere_in:
        ctx.status("cutting the 9:16 view out of the 360° picture")
    ff = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE)
    cap = cv2.VideoCapture(str(src))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    i = 0
    looking, maps = None, None                        # 360: where the view looks, and its lookup table
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = i / fps
        if sphere_in:
            px, py = crop_at(tsl, xsl, ysl, spk, t, wrap=True)       # HC1-HC4: a cut, or the short way round
            yaw, face_pitch = sphere.xy_to_angles(float(px), float(py))
            pitch = sphere.aim_pitch(face_pitch, vfov, HEADROOM)                         # AP1
            if looking is None or abs(sphere.arc(looking[0], yaw)) > STILL_DEG or abs(looking[1] - pitch) > STILL_DEG:
                looking = (yaw, pitch)
                maps = sphere.view_maps(sphere.View.of(yaw, pitch, OUT_W, OUT_H, vfov=vfov),
                                        frame.shape[1], frame.shape[0])                  # VM1
            ff.stdin.write(cv2.remap(frame, maps[0], maps[1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP).tobytes())
            i += 1
            if i % 30 == 0:
                ctx.progress(0.3 + 0.7 * i / total)
            continue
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
