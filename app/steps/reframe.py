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

360 footage (Insta360, probe.json projection "dfisheye"): the people can be anywhere round the
camera, so faces are looked for on six flat views cut out of the sphere, and a face's place is
its direction (yaw, pitch - app/sphere.py). The same tracker follows the talker by voice, with
x as a circle (the short way round, never a pan across the whole room), and every frame of the
reel is a flat 9:16 view in that direction.
The recording is never stitched into a 360 video. This step is the only place where pixels of
the sphere are computed, and only for the clip's pieces (app/reel360.py): ~6 frames a second are
read from the camera's files and the flat views cut STRAIGHT out of the two fisheye pictures
(sphere.fisheye_maps); then ffmpeg renders the 1080x1920 view from the same files in one
resampling (v360, fisheye -> flat), piece by piece, steered frame by frame by view-NN.cmd
(sendcmd scripts made from the camera track: a cut stays a cut, reel360 CS1-CS5).
What is different there (all of it only on 360 footage; flat footage is tracked byte for byte as
before - tests/test_reframe_flat_unchanged.py):
  - who is who: a face keeps its id by its place in the picture OR in the room (a hand turns the
    camera; how far is read off the horizon - sphere.turn_between)
  - who talks: each voice gets the person whose BODY moves most while it is heard (a patch hung
    on the face: hands, shoulders, a pen), the mouth counting a little where it can be seen -
    someone talking to a whiteboard has no mouth to measure
  - not sure: a voice gets a face only when one person clearly leads (speaker.confident_links).
    Otherwise its sentences are shown WIDE - the likely people in one picture, up to
    insta360.wide_vfov (sphere.wide_view) - and the log, the audit trail and crop_track.json say so.
"""
import subprocess

from .. import audit

import numpy as np

from ..core import read_json, write_json
from ..speaker import (camera_path, choose_speaker, combine_evidence, confident_links, crop_at, link_tracks,
                       match_voices, pauses_from_words, sentence_scores, speaker_by_segment, speech_mask,
                       voice_candidates, voice_face_scores, zoom_at)

OUT_W, OUT_H = 1080, 1920
DEADZONE = 0.04      # ignore face moves smaller than 4% of frame width
SMOOTH = 0.15        # EMA factor per sample (lower = calmer camera)
HEADROOM = 0.36      # face centre sits 36% down from the top when cropping vertically

# 360 footage: where faces are looked for, and how the tracker's numbers translate to a circle
VIEW_YAWS = (0, 60, 120, 180, 240, 300)   # six views round the horizon, each 90 degrees wide and 60 apart:
VIEW_PITCH, VIEW_HFOV = 0.0, 90.0         # a face cut by the side of one view is whole in the next
VIEW_W, VIEW_H = 640, 800                 # taller than wide: 51 degrees up and down (a camera held low looks up at faces)
MAX_JUMP_360 = 12 / 360    # a face moves less than 12 degrees between samples (people sit 20+ apart)
MIN_FACE_DEG = 4.0         # a "face" narrower than this is a pattern on the wall (real ones: 7 degrees and up)
DEADZONE_360 = 0.018       # the same share of the 9:16 view as DEADZONE is of a flat crop (~6 degrees)
ANALYSIS_SIDE = 1440       # faces are looked for with each fisheye circle shrunk to this (7.4 pixels a degree)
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
# Someone who talks with their face turned away still talks with their BODY: hands, shoulders, a
# pen on a whiteboard. So every person also gets a body patch - a view centred on their own yaw,
# BODY_WIDE face widths wide, from just above the head down BODY_TALL face heights - and how much
# it changes between samples is their body activity. The patch hangs on the face, so a camera
# that turns takes it along; what shake is left moves everybody and cancels in the scoring (VS3).
BODY_WIDE, BODY_TALL, BODY_ABOVE = 3.0, 4.0, 0.6     # in face widths / face heights; above = over the face centre
GRIP_PITCH = -55.0        # below this the picture is the hand and the grip of the camera: never looked at
BODY_W, BODY_H = 48, 64   # the patch, in pixels (small on purpose: gestures, not cloth texture)
BODY_REACH = 2            # the patch may sit this many pixels off between two samples (face box jitter)
# Nothing is measured while the picture itself moves: a camera that turns faster than CAMERA_STILL
# degrees between two samples (18 degrees a second) blurs every patch, and a person who walks
# more than WALK degrees between two samples drags a new background through theirs. Both were
# measured on three excerpts of a real handheld shoot: with the gates anywhere from 2 to 4 degrees
# every voice found its face; without them, or at 5-6 degrees, one or two voices went to a listener.
CAMERA_STILL = 3.0
WALK = 3.0
W_MOUTH = 0.25            # how much a measurable mouth counts beside the body (speaker.combine_evidence)
LINK_MARGIN = 0.25        # a voice gets a face only when its best face leads by this much (speaker.confident_links)
SPREAD_FLOOR = 0.3        # a spread of patch change below this is noise, not motion: just under the calmest real
                          # person standing silent (0.34; others up to 1.7) - speaker NS5
MIN_WIDE = 1.0            # s: a sentence in an unknown voice shorter than this never moves the camera
DEADZONE_WIDE = 6.0       # degrees: a wide shot ignores smaller moves of its people


def body_box(pitch: float, face_w: float, face_h: float) -> tuple[float, float, float] | None:
    """Where a person's body patch is: (centre pitch, degrees wide, degrees tall), or None when
    nothing of it lies above the grip. pitch = the face centre; face_w / face_h in degrees.
    Invariant BB1: the box never reaches below GRIP_PITCH or above straight up, is at most
    BODY_WIDE face widths wide and BODY_TALL face heights tall, and under 120 degrees either way
    (a flat view of more is all stretch)."""
    top = min(pitch + BODY_ABOVE * face_h, 89.0)
    bottom = max(top - BODY_TALL * face_h, GRIP_PITCH)
    tall = min(top - bottom, 119.0)
    wide = min(BODY_WIDE * face_w, 119.0)
    if tall < 1.0 or wide < 1.0:
        return None
    return top - tall / 2, wide, tall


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
    """Every face per sample with its mouth + eye patches (full-resolution pixels). About six
    frames a second are looked at: ffmpeg decodes (on the graphics card first) and hands over
    only those; the faces are found by YuNet (app/faces.py, on the card first)."""
    import cv2

    from .. import faces as face_finder
    from .. import gpu
    from ..media import frames, video_info

    info = video_info(src)
    W, H = info["width"], info["height"]
    every = max(1, round(fps / 6))
    sw, sh = 640, int(640 * H / W)
    k = W / sw
    gpu.make_room(gpu.vram_mb(decode=[(W, H)], torch=True), log)
    det = face_finder.detector((sw, sh), 0.6, 0.3, 50, log)

    def look(on_gpu: bool) -> list[dict]:
        samples = []
        for j, frame in enumerate(frames(src, (W, H), on_gpu, every, "read ~6 frames a second (to look for faces)")):
            if j % 30 == 0:
                gpu.breathe()                     # interactive wins: a safe point every few seconds of video
            small = cv2.resize(frame, (sw, sh))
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
            samples.append({"t": round(j * every / fps, 3), "faces": found})
        return samples

    samples = gpu.first("video", "the video is decoded to look for faces", look, log)
    face_finder.release()
    log(f"sampled {len(samples)} frames, faces found in {sum(1 for s in samples if s['faces'])}, "
        f"2+ faces in {sum(1 for s in samples if len(s['faces']) > 1)}")
    return samples, W, H, round(info["duration"] * fps)


class Lenses:
    """How to cut a flat view out of one frame of the two fisheye circles side by side (w x h
    pixels; fov, turn: the lens angle and the stitch settings' rotation - sphere.fisheye_maps)."""

    def __init__(self, w: int, h: int, fov: float, turn=None) -> None:
        from .. import sphere
        self.w, self.h, self.fov, self.turn = int(w), int(h), float(fov), turn or sphere.NO_TURN

    def maps(self, view):
        from .. import sphere
        return sphere.fisheye_maps(view, self.w, self.h, self.fov, self.turn)                 # FM1

    def cut(self, frame, view):
        import cv2
        return cv2.remap(frame, *self.maps(view), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)

    def band(self):
        """Tables for the strip round the horizon that _ring reads (made once)."""
        from .. import sphere
        return sphere.band_maps(2 * RING, RING_TOP, RING_BOTTOM, self.w, self.h, self.fov, self.turn)


def _faces_360(frame, lenses: Lenses, views: list, det) -> list[dict]:
    """Every face in one frame of 360 footage, each person once, with mouth + upper-face patches.
    views: [(View, map_x, map_y)] - the flat views to look in (their lookup tables made once)."""
    import cv2

    from .. import sphere

    found = []
    flats = [cv2.remap(frame, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT) for _, mx, my in views]
    for (view, _, _), faces in zip(views, det.detect_many(flats)):       # all views in one run of the network
        for f in faces if faces is not None else []:
            x, y, w, h = (float(v) for v in f[:4])       # YuNet: x y w h, eyes, nose, mouth corners, score
            if w < 4 or h < 4 or sphere.angular_width(view, x + w / 2, y + h / 2, w) < MIN_FACE_DEG:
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
        gray = cv2.cvtColor(lenses.cut(frame, own), cv2.COLOR_BGR2GRAY)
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
                    "body": _body(frame, lenses, d["yaw"], d["pitch"], d["ang_w"], d["ang_w"] * min(d["ratio"], 2.0)),
                    "upper": _patch(gray, x + w / 2, y + 0.38 * h, 0.80 * w, 0.30 * h)})
    return out


def _body(frame, lenses: Lenses, yaw: float, pitch: float, face_w: float, face_h: float):
    """The body patch of the person whose face is at (yaw, pitch): BODY_W x BODY_H grey, blurred
    (cloth texture and sensor noise out, limbs in), brightness and contrast evened. None: no body in sight."""
    import cv2

    from .. import sphere
    box = body_box(pitch, face_w, face_h)                                              # BB1
    if box is None:
        return None
    centre, wide, tall = box
    # cut at 2x and shrink (area): averages the noise instead of sampling it
    f = BODY_W / np.tan(np.radians(wide) / 2)
    h = int(round(2 * f * np.tan(np.radians(tall) / 2)))
    view = sphere.View(sphere.wrap360(yaw), centre, 2 * BODY_W, max(h, 2), f)
    cut = lenses.cut(frame, view)
    grey = cv2.resize(cv2.cvtColor(cut, cv2.COLOR_BGR2GRAY), (BODY_W, BODY_H), interpolation=cv2.INTER_AREA)
    return _even(cv2.GaussianBlur(grey, (0, 0), 1.0).astype(np.float32))


def patch_change(a, b, reach: int = BODY_REACH) -> float:
    """How much a patch changed between two samples: the mean absolute difference, at the best
    of all whole-pixel offsets up to `reach` either way (the overlap is compared).
    Invariants: PC1 >= 0, and 0 for two equal patches; PC2 never more than the plain mean
    absolute difference; PC3 symmetric in a and b."""
    h, w = a.shape
    best = None
    for dy in range(-reach, reach + 1):
        for dx in range(-reach, reach + 1):
            x = a[max(dy, 0):h + min(dy, 0), max(dx, 0):w + min(dx, 0)]
            y = b[max(-dy, 0):h + min(-dy, 0), max(-dx, 0):w + min(-dx, 0)]
            if x.size:
                d = float(np.abs(x - y).mean())
                best = d if best is None or d < best else best
    return best if best is not None else 0.0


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
    ids = people_360(samples)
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


RING = 720                # the horizon as a ring of this many columns (half a degree each)
RING_TOP, RING_BOTTOM = 0.28, 0.55    # ... averaged over this band of the picture (above the hand, below the ceiling)


def _ring(frame, band):
    """The brightness of the 360 picture round the horizon, RING numbers (sphere.turn_between).
    band: Lenses.band() - the strip is read straight from the fisheye picture."""
    import cv2
    strip = cv2.cvtColor(cv2.remap(frame, band[0], band[1], cv2.INTER_LINEAR), cv2.COLOR_BGR2GRAY)
    return cv2.resize(strip, (RING, 8), interpolation=cv2.INTER_AREA).astype(np.float64)


def _turn(before, after) -> float:
    """Degrees the picture turned between two rings: the middle answer of their 8 rows (a person
    walking through one row does not count as the camera turning)."""
    from .. import sphere
    return float(np.median([sphere.turn_between(a, b) for a, b in zip(before, after)]))    # TB1-TB3


def room_frames(samples: list[dict]) -> list[list[dict]]:
    """The faces of every sample with x as a place in the ROOM instead of in the picture: the
    camera's turning so far (sample["turned"], degrees) taken out. People are told apart by where
    they stand in the room, so a hand that turns the camera does not break anybody's track -
    except the person holding the camera, who turns with it and keeps their place in the PICTURE.
    Hence both placings go to link_tracks (LT6): people_360."""
    return [[{"x": (f["x"] - s.get("turned", 0.0) / 360.0) % 1.0, "y": f["y"] / 2, "w": f["w"]} for f in s["faces"]]
            for s in samples]


def people_360(samples: list[dict]) -> list[list[int]]:
    """Who is who in a 360 video: a person id per face, steady while the face keeps its place in
    the picture (the camera holder) or in the room (everybody else)."""
    # y is halved for both placings: x counts full turns and y half turns, and a face that moves 8
    # degrees up is no further away than one that moves 8 degrees sideways
    picture = [[{"x": f["x"], "y": f["y"] / 2, "w": f["w"]} for f in s["faces"]] for s in samples]
    return link_tracks(picture, MAX_JUMP_360, True, also=room_frames(samples))                        # LT1-LT6


def _detect_360(frames, lenses: Lenses, step: float, log, progress=None, expect: int = 0) -> list[dict]:
    """Every face per sample of 360 footage, as directions. Same samples as _detect, with x = yaw
    as a fraction of the full turn (it wraps) and y = pitch from straight up (0) to straight down (1).
    frames: the samples' pictures, in order (the two fisheye circles side by side, as `lenses`
    says - insta360_io.analysis_frames); step: seconds from one sample to the next."""
    import cv2

    from .. import faces as face_finder
    from .. import gpu, sphere

    det = face_finder.detector((VIEW_W, VIEW_H), 0.6, 0.3, 50, log)                  # on the graphics card first
    views = []
    for yaw in VIEW_YAWS:
        v = sphere.View.of(yaw, VIEW_PITCH, VIEW_W, VIEW_H, hfov=VIEW_HFOV)
        views.append((v, *lenses.maps(v)))                                             # FM1, made once
    band = lenses.band()
    samples = []
    ring, turned = None, 0.0
    for k, frame in enumerate(frames):
        now = _ring(frame, band)
        turned += _turn(ring, now) if ring is not None else 0.0
        ring = now
        samples.append({"t": round(k * step, 3), "turned": round(turned, 2), "faces": _faces_360(frame, lenses, views, det)})
        if progress and expect and k % 12 == 0:
            progress(min(k / expect, 1.0))
            gpu.breathe()                             # interactive wins: a safe point every two seconds of video
    _place_mouths(samples)
    most = max((len(s["faces"]) for s in samples), default=0)
    log(f"sampled {len(samples)} frames of the two fisheye pictures ({len(VIEW_YAWS)} flat views each), faces found in "
        f"{sum(1 for s in samples if s['faces'])}, 2+ faces in {sum(1 for s in samples if len(s['faces']) > 1)}, "
        f"at most {most} at once")
    return samples


HEAD_K = 0.8         # mouth motion minus this much upper-face motion = talking, not head movement


def _evidence_360(samples: list[dict], ids: list[list[int]]) -> tuple[list[dict], list[dict]]:
    """Per sample: person -> mouth activity, person -> body activity (360 footage). A person is
    left out of a sample when nothing can be measured then: the camera turned (CAMERA_STILL), the
    person walked (WALK - in the room AND in the picture: whoever holds the camera stands still in
    the picture), the face is turned away (mouth only) or there is no sample right before."""
    mouth: list[dict[int, float]] = []
    body: list[dict[int, float]] = []
    before: dict[int, dict] = {}
    turned = samples[0].get("turned", 0.0) if samples else 0.0
    for s, row in zip(samples, ids):
        am, ab, now = {}, {}, {}
        now_turned = s.get("turned", 0.0)
        camera_still = abs(now_turned - turned) <= CAMERA_STILL
        turned = now_turned
        for f, p in zip(s["faces"], row):
            here = {"yaw": f["yaw"], "pitch": f["pitch"], "room": f["yaw"] - now_turned,
                    "mouth": f.get("mouth"), "upper": f.get("upper"), "body": f.get("body")}
            now[p] = here
            o = before.get(p)
            if o is None or not camera_still:
                continue
            dp = here["pitch"] - o["pitch"]
            walked = min(np.hypot((here["yaw"] - o["yaw"] + 180.0) % 360.0 - 180.0, dp),
                         np.hypot((here["room"] - o["room"] + 180.0) % 360.0 - 180.0, dp))
            if walked > WALK:
                continue
            if here["mouth"] is not None and o["mouth"] is not None:
                dm = float(np.abs(here["mouth"] - o["mouth"]).mean())
                du = (float(np.abs(here["upper"] - o["upper"]).mean())
                      if here["upper"] is not None and o["upper"] is not None else 0.0)
                am[p] = max(0.0, dm - HEAD_K * du)
            if here["body"] is not None and o["body"] is not None:
                ab[p] = patch_change(here["body"], o["body"])                          # PC1-PC3
        before = now                              # only compare with the sample right before
        mouth.append(am)
        body.append(ab)
    return mouth, body


def _who_360(samples: list[dict], ids: list[list[int]], times: list[float], segments: list[dict],
             voices: list, speaking: list[bool], lead: float, log) -> tuple[list, dict[int, list[int]], dict[int, str]]:
    """360 footage: who is shown for each sentence. Returns (assigned, groups, reasons):
    assigned[i] = a person id (their voice has a clear face), a negative id (a WIDE shot: its
    people are groups[id], the most likely first; reasons[i] says why) or None (the sentence does
    not move the camera). Evidence = body motion, plus the mouth where it can be seen (CE1-CE4);
    a voice gets a face only when it is clear (WV1-WV4)."""
    mouth, body = _evidence_360(samples, ids)
    ms = sentence_scores(times, mouth, segments, speaking, SPREAD_FLOOR)                # NS1-NS5
    bs = sentence_scores(times, body, segments, speaking, SPREAD_FLOOR)
    present: list[dict[int, float]] = []          # per sentence: person -> share of its samples they are seen in
    in_reach: list[set[int]] = []                 # ... and who is seen at all from `lead` before it to its end
    share: list[dict[int, float]] = []            # ... person -> share of those in which the mouth could be seen
    for g in segments:
        a, b = float(g["start"]), float(g["end"])
        n, seen, frontal, reach = 0, {}, {}, set()
        for t, s, row in zip(times, samples, ids):
            if a - lead <= t <= b:
                reach.update(row)
            if a <= t <= b:
                n += 1
                for f, p in zip(s["faces"], row):
                    seen[p] = seen.get(p, 0) + 1
                    frontal[p] = frontal.get(p, 0) + (f.get("mouth") is not None)
        present.append({p: k / n for p, k in seen.items()})
        share.append({p: frontal[p] / k for p, k in seen.items()})
        in_reach.append(reach)
    evidence = combine_evidence(ms, bs, share, W_MOUTH)                                 # CE1-CE4
    # a "face" that flickers up for a sample or two (a pattern on a blanket) is nobody: only people
    # seen for at least half of a sentence are weighed in it
    evidence = [{p: x for p, x in e.items() if present[i].get(p, 0.0) >= 0.5} for i, e in enumerate(evidence)]
    scores = voice_face_scores(voices, evidence)                                        # VS1-VS3
    link = confident_links(scores, LINK_MARGIN)                                         # WV1, WV2, WV4
    likely = voice_candidates(scores)

    def told(v: int) -> str:
        c = sorted(((x, p) for (vv, p), x in scores.items() if vv == v), reverse=True)
        return ", ".join(f"person {p} {x:+.2f}" for x, p in c[:3]) or "no face seen often enough"

    heard = sorted({v for v in voices if v is not None})
    log("voice -> face (body motion + visible mouths): " + "; ".join(
        f"voice {v} = person {link[v]} ({told(v)})" if v in link else f"voice {v} = nobody for sure ({told(v)}) -> wide shot"
        for v in heard))
    audit.decision("voices linked to faces", {f"voice {v}": (f"person {link[v]}" if v in link else "wide shot") for v in heard},
                   "a voice gets the face that moves most while it talks (body, plus the mouth where it can be "
                   f"seen) - but only when that face leads the next one by {LINK_MARGIN}; otherwise its sentences "
                   "are shown wide", "CE1-CE4, VS1-VS3, WV1-WV4",
                   scores={f"voice {v} / person {p}": round(x, 3) for (v, p), x in sorted(scores.items())},
                   margin=LINK_MARGIN, mouth_weight=W_MOUTH, sentences=sum(v is not None for v in voices))

    groups: dict[int, list[int]] = {}
    key_of: dict[tuple, int] = {}
    reasons: dict[int, str] = {}
    assigned: list[int | None] = []
    for i, g in enumerate(segments):
        v = voices[i] if i < len(voices) else None
        around = sorted((p for p, sh in present[i].items() if sh >= 0.5),
                        key=lambda p: (-evidence[i].get(p, float("-inf")), p))        # everybody seen, busiest first
        who: int | None = None
        people: list[int] = []
        if v is not None and v in link:
            if link[v] in in_reach[i]:
                who = link[v]
            else:
                people, why = around, f"voice {v} belongs to person {link[v]}, who is not in sight during this sentence"
        elif v is not None:
            people = [p for p in likely.get(v, []) if present[i].get(p, 0.0) > 0] or around
            why = f"voice {v} has no clear face ({told(v)}; the best must lead by {LINK_MARGIN})"
        elif float(g["end"]) - float(g["start"]) >= MIN_WIDE:
            people, why = around, "this voice could not be told (heard too little of it to know it)"
        if who is None and people:
            key = tuple(people)
            who = key_of.setdefault(key, -1 - len(key_of))
            groups[who] = people
            reasons[i] = why
        assigned.append(who)
    return assigned, groups, reasons


def _follow_speaker(samples: list[dict], segments: list[dict], log, voices: list | None = None,
                    wrap: bool = False, vfov: float = 80.0, wide_vfov: float = 110.0) -> list[dict]:
    """Faces -> person ids -> mouth activity -> who says each sentence -> camera path.
    voices: voice id per sentence (app/voices.py) - when given, the voice decides who talks.
    wrap: 360 footage - x is a circle (LT5, CP5); a voice without a clear face is shown wide
    (vfov / wide_vfov: the normal and the widest field of view; every sample then carries "vfov")."""
    jump, deadzone = (MAX_JUMP_360, DEADZONE_360) if wrap else (0.08, DEADZONE)
    ids = people_360(samples) if wrap else link_tracks([s["faces"] for s in samples], jump, wrap)    # LT1-LT6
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
    groups: dict[int, list[int]] = {}             # 360: the people of each wide shot (negative ids)
    reasons: dict[int, str] = {}
    if wrap and segments and voices and any(v is not None for v in voices):
        wt = [{"s": w.get("start", w.get("s")), "e": w.get("end", w.get("e"))} for w in words
              if w.get("start", w.get("s")) is not None and w.get("end", w.get("e")) is not None]
        speaking = speech_mask(times, wt, pad=0.1)
        assigned, groups, reasons = _who_360(samples, ids, times, segments, voices, speaking, 0.1, log)
        # a wide shot is "in frame" in every sample: speaker_by_segment may cut to it like to a person
        activity = [{**a, **{k: 0.0 for k in groups}} for a in activity]
    elif segments and voices and any(v is not None for v in voices):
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
            if w["sentence"] in reasons:          # 360: this sentence is shown wide
                people = groups[assigned[w["sentence"]]]
                audit.decision(f"wide shot: sentence {w['sentence']} [{w['start']}-{w['end']}s]",
                               "wide on " + " + ".join(f"person {p}" for p in people), reasons[w["sentence"]],
                               "WV1, WV3", text=w["text"], people=people, widest_vfov=wide_vfov)
                continue
            audit.decision(f"who is talking: sentence {w['sentence']} [{w['start']}-{w['end']}s]", w["choice"],
                           w["why"], "SS1-SS7", text=w["text"], mouth_scores=w["mouth_scores"],
                           **({"turn_starts": w["turn_starts"]} if "turn_starts" in w else {}))
    else:                                         # no transcript: sliding-window fallback
        speaker = choose_speaker(times, activity, speech_mask(times, words), fallback,
                                 pauses=pauses_from_words(words))                         # SP1-SP6
    track = camera_path(samples, ids, speaker, deadzone, SMOOTH, wrap)                 # CP1-CP5
    if wrap:
        _widen(track, samples, ids, speaker, groups, vfov, wide_vfov, log)
    people = len({p for row in ids for p in row})
    switches = sum(1 for a, b in zip(speaker, speaker[1:]) if a is not None and b is not None and a != b)
    log(f"{people} person track(s)" + (" round the sphere" if wrap else "")
        + f"; following whoever is talking - {switches} speaker change(s)")
    cuts = [(round(times[k], 2), speaker[k]) for k in range(1, len(speaker))
            if speaker[k] is not None and speaker[k - 1] is not None and speaker[k] != speaker[k - 1]]
    audit.decision("camera cuts", [f"{t}s -> " + (f"person {p}" if p >= 0 else "wide") for t, p in cuts] or "no cut",
                   "hard cut at the first sample of each new speaker's turn (HC1); within a turn the crop "
                   "follows that face smoothly (CP1-CP4)", "HC1-HC3, CP1-CP4", people=people,
                   samples=len(times), deadzone=deadzone, smooth=SMOOTH)
    return track


def _widen(track: list[dict], samples: list[dict], ids: list[list[int]], speaker: list, groups: dict[int, list[int]],
           vfov: float, wide_vfov: float, log) -> None:
    """360: give every track sample its field of view, and turn the samples of wide shots
    (speaker[k] < 0) into the wide camera: centred between the shot's people, opened to hold
    them (sphere.wide_shots, WV3-WV7). A wide sample has speaker None and "wide": [people]."""
    from .. import sphere
    places = [{p: (f["yaw"], f["pitch"], f["ang_w"]) for f, p in zip(s["faces"], row)} for s, row in zip(samples, ids)]
    wide = sphere.wide_shots(speaker, places, groups, vfov, wide_vfov, DEADZONE_WIDE, SMOOTH, OUT_W, OUT_H, HEADROOM)
    shots: list[tuple[float, float, list[int], float]] = []
    for k, (p, spk) in enumerate(zip(track, speaker)):
        p["vfov"] = vfov
        if spk is None or spk >= 0:
            continue
        w = wide[k]
        if w is None:                             # nobody of this shot is in sight: stay, but open up
            p.update(speaker=None, wide=[], vfov=wide_vfov)
        else:
            x, y = sphere.angles_to_xy(w["yaw"], w["pitch"])
            p.update(x=round(x, 4), y=round(y, 4), speaker=None, wide=list(w["people"]), vfov=round(w["vfov"], 1))
        if shots and k and speaker[k - 1] == spk:
            shots[-1] = (shots[-1][0], p["t"], shots[-1][2], shots[-1][3])
        else:
            shots.append((p["t"], p["t"], p["wide"], p["vfov"]))
    if shots:
        log(f"{len(shots)} wide shot(s) where the talker could not be named: " + ", ".join(
            f"{a:.1f}-{b:.1f}s " + (" + ".join(f"person {q}" for q in people) or "nobody in sight") + f" at {v:g}°"
            for a, b, people, v in shots))


def shot_key(p: dict):
    """What makes two track samples the same shot: the same speaker, or the same wide group."""
    return ("wide", tuple(p["wide"])) if p.get("wide") is not None else p.get("speaker")


def run(ctx) -> None:
    src = ctx.out("ingest") / "normalized.mp4"
    whole = read_json(ctx.out("ingest") / "probe.json")
    if whole.get("projection") == "dfisheye":                # 360 footage: the camera's two fisheye pictures
        return _run_360(ctx, whole)
    if whole.get("projection") == "equirect":
        raise RuntimeError("this project was ingested by an older ReelStudio (a stitched 360° video) - re-run it "
                           "from Ingest: 360° footage is now read from the camera's files directly")
    probe = whole["normalized"]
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

    from .. import gpu
    from ..media import frames
    out = ctx.dir / "reframed.mp4"
    total = max(1, round(probe["duration"] * fps))
    gpu.make_room(gpu.vram_mb(decode=[(W, H)], encode=[(OUT_W, OUT_H)], programs=2, torch=True), ctx.log)

    def render(on_gpu: bool) -> None:
        """Every frame decoded (ffmpeg), cropped along the camera path (here), encoded (ffmpeg)."""
        ff_cmd = ["ffmpeg", "-y", "-loglevel", "error",
                  "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{OUT_W}x{OUT_H}", "-r", str(fps), "-i", "-",
                  "-i", str(src), "-map", "0:v", "-map", "1:a",
                  *gpu.encode_args(17, "fast", (OUT_W, OUT_H), on_gpu),
                  "-c:a", "copy", "-shortest", "-movflags", "+faststart", str(out)]
        audit.tool("ffmpeg", ff_cmd, purpose="encode the 9:16 crop (frames piped from the camera path)")
        ff = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        failed = None
        try:
            try:
                for i, frame in enumerate(frames(src, (W, H), on_gpu, 1, "read every frame (to crop it to 9:16)")):
                    t = i / fps
                    px, py = crop_at(tsl, xsl, ysl, spk, t)       # HC1-HC3: a cut, never a whip-pan
                    cx, cy = float(px) * W, float(py) * H
                    x0 = int(min(max(cx - cw / 2, 0), W - cw))
                    y0 = int(min(max(cy - ch * HEADROOM, 0), H - ch))
                    crop = frame[y0:y0 + ch, x0:x0 + cw]
                    ff.stdin.write(cv2.resize(crop, (OUT_W, OUT_H), interpolation=cv2.INTER_AREA).tobytes())
                    if (i + 1) % 30 == 0:
                        ctx.progress(0.3 + 0.7 * (i + 1) / total)
                        gpu.breathe()                             # interactive wins: a safe point every second of video
            finally:
                try:
                    ff.stdin.close()
                except OSError:
                    pass
        except Exception as e:                                    # perhaps only the echo of the encoder giving up
            failed = e
        except BaseException:                                     # a stop: end the encoder, pass it on
            ff.kill()
            ff.wait()
            raise
        said = ff.stderr.read().decode(errors="replace").strip()
        ff.stderr.close()
        if ff.wait() != 0:
            raise RuntimeError("ffmpeg failed while writing reframed.mp4" + (":\n" + said if said else ""))
        if failed is not None:
            raise failed

    gpu.first("video", "the 9:16 crop is decoded and encoded", render, ctx.log)
    ctx.artifact(out, "reframed 9:16 video")


def detect_clip(files: list, layout: str, pieces: list, rate, cfg: dict, fisheye_h: int, log, progress=None) -> list[dict]:
    """The face samples of a 360 clip: ~6 frames a second of its pieces, read from the camera's
    files (each lens shrunk to at most ANALYSIS_SIDE), the faces found on flat views cut straight
    out of the two fisheye pictures. cfg: insta360.stitch_settings."""
    from .. import insta360_io, reel360, sphere
    side = min(ANALYSIS_SIDE, int(fisheye_h))
    every = max(1, round(float(rate) / 6))
    n = len(reel360.samples(reel360.clip_frames(pieces), every))                           # SM1
    log(f"reading {n} of the clip's {reel360.clip_frames(pieces)} frames from the camera's files "
        f"({len(pieces)} piece(s), every {every}th frame, each lens at {side}x{side})")
    from .. import faces as face_finder
    from .. import gpu
    lenses = Lenses(2 * side, side, cfg["fisheye_fov"], sphere.turn_matrix(cfg["yaw"], cfg["pitch"], cfg["roll"]))
    gpu.make_room(gpu.vram_mb(decode=[(fisheye_h, fisheye_h)] * 2, torch=6), log)
    try:
        return gpu.first("video", "the camera's files are decoded to look for faces", lambda on_gpu: _detect_360(
            insta360_io.analysis_frames(files, layout, pieces, rate, cfg["swap_lenses"], every, side, on_gpu),
            lenses, float(every / rate), log, progress, n), log)
    finally:
        face_finder.release()


def _run_360(ctx, whole: dict) -> None:
    """Reframe for 360 footage: faces, voices and the 9:16 view, all from the clip's pieces of the
    camera's own files - the only place where pixels of the sphere are computed."""
    from fractions import Fraction

    from .. import insta360_io, reel360, sphere
    from ..insta360 import stitch_settings
    cfg = stitch_settings(ctx.settings)                                                   # ST1
    vfov, wide_vfov = cfg["view_vfov"], max(cfg["wide_vfov"], cfg["view_vfov"])
    group = ctx.project.state.get("insta360")
    files = insta360_io.lens_files(ctx.project.dir, group if isinstance(group, dict) else {})
    if not files or not all(f.is_file() for f in files):
        raise FileNotFoundError("the camera's files of this 360° project are not where project.json says "
                                f"({', '.join(f.name for f in files) or 'none listed'}) - re-run it from Ingest")
    layout, rate = whole["layout"], Fraction(int(whole["rate"][0]), int(whole["rate"][1]))
    pieces = reel360.normal(whole["pieces"])                                              # PT1-PT4
    total = reel360.clip_frames(pieces)
    fw, fh = whole["fisheye"]
    fps = ctx.settings["fps"]
    sound = ctx.out("ingest") / str(whole.get("sound") or insta360_io.SOUND)
    turn = sphere.turn_matrix(cfg["yaw"], cfg["pitch"], cfg["roll"])

    track_path = ctx.dir / "crop_track.json"
    existing = read_json(track_path)
    if existing and existing.get("locked"):
        ctx.log("crop_track.json is marked locked - using your hand-edited track")
        ctx.decide("camera path", "hand-edited track", "crop_track.json is marked locked")
        track = existing["track"]
    else:
        ctx.status("looking for faces all round the camera")
        samples = detect_clip(files, layout, pieces, rate, cfg, fh, ctx.log, lambda f: ctx.progress(0.25 * f))
        tr = read_json(ctx.out("transcribe") / "transcript.json") or {}
        segments = tr.get("segments", [])
        voices = None
        people_seen = max((len(x["faces"]) for x in samples), default=0)
        if segments and people_seen > 1:          # only needed when there is someone to choose between
            ctx.status("telling the voices apart")
            from ..voices import sentence_voices
            voices = sentence_voices(str(sound), segments, ctx.log)
        track = _follow_speaker(samples, segments, ctx.log, voices, wrap=True, vfov=vfov, wide_vfov=wide_vfov)
        for p in track:
            if p["speaker"] is None and p.get("wide") is None:   # nobody seen yet: look straight ahead (front lens)
                p["x"], p["y"] = 0.0, 0.5
            yaw, pitch = sphere.xy_to_angles(p["x"], p["y"])
            p.update(yaw=round(yaw, 2), pitch=round(pitch, 2))
        ctx.decide("people round the camera", people_seen,
                   "most faces seen in one sample (six flat views cut out of the two fisheye pictures, a face seen "
                   "in two views counted once)", "SP4", views=len(VIEW_YAWS), samples=len(samples))
        write_json(track_path, {"width": fw, "height": fh, "locked": False, "projection": "equirect", "vfov": vfov,
                                "wide_vfov": wide_vfov,
                                "note": "edit x/y/vfov and set locked:true to keep on re-run. x = direction round the "
                                        "camera as a fraction of the full turn (0 = straight ahead, 0.25 = to the "
                                        "right, it wraps at 1); y = 0 straight up, 0.5 the horizon, 1 straight "
                                        "down. yaw/pitch (degrees) are x/y for reading only. vfov = degrees the "
                                        "picture shows from top to bottom. A sample with \"wide\": [people] is a "
                                        "wide shot (the talker could not be named); the picture cuts wherever "
                                        "speaker or wide changes. t = seconds into this clip. width/height = the "
                                        "camera's two fisheye pictures side by side",
                                "track": track})
    ctx.artifact(track_path, "crop track (editable)")
    ctx.progress(0.3)

    ts = [float(p["t"]) for p in track] if track else [0.0]
    xs = [float(p["x"]) for p in track] if track else [0.0]
    ys = [float(p["y"]) for p in track] if track else [0.5]
    shots = [shot_key(p) for p in track] if track else [None]      # a shot is a speaker or a wide group ...
    vfl = [float(p.get("vfov", vfov)) for p in track] if track else [float(vfov)]      # ... and has a field of view
    plan = reel360.out_plan(pieces, rate, fps)                                            # OP1
    n_out = plan[-1][0] + plan[-1][1]
    views = reel360.view_path(ts, xs, ys, shots, vfl, n_out, fps, HEADROOM)               # HC1-HC4, ZA1-ZA3, AP1
    changes = reel360.held(views)                                                          # CS1, CS2
    ctx.log(f"360° footage {fw}x{fh} (two fisheye pictures) -> flat view {vfov:g}° high, "
            f"{sphere.View.of(0, 0, OUT_W, OUT_H, vfov=vfov).hfov:.0f}° wide -> {OUT_W}x{OUT_H}; {total} frames of the "
            f"camera's files in {len(pieces)} piece(s) -> {n_out} frames, the view is set anew at {len(changes)} of them")
    ctx.status("rendering the 9:16 view straight from the two fisheye pictures")
    out = ctx.dir / "reframed.mp4"
    for old in ctx.dir.glob("view*.cmd"):
        old.unlink()
    from .. import gpu
    gpu.make_room(gpu.vram_mb(decode=[(fh, fh)] * 2, encode=[(OUT_W, OUT_H)], programs=2, torch=6), ctx.log)
    gpu.first("video", "the 9:16 view is decoded and encoded", lambda on_gpu: insta360_io.render(
        files, layout, pieces, rate, cfg, changes, turn, sound, out, (OUT_W, OUT_H), fps, ctx.dir,
        progress=lambda f: ctx.progress(0.3 + 0.7 * f), log=ctx.log, on_gpu=on_gpu), ctx.log)
    ctx.artifact(out, "reframed 9:16 video")
