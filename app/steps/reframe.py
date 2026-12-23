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
the sphere are computed (app/reel360.py): to look for faces, ~6 small frames a second are read
from the camera's files and the flat views cut STRAIGHT out of the two fisheye pictures
(sphere.fisheye_maps) - of the whole recording, once, by the first reel made from it; then ffmpeg
renders the 1080x1920 view of the clip's pieces from the same files in one resampling (v360,
fisheye -> flat), piece by piece, steered frame by frame by view-NN.cmd (sendcmd scripts made
from the camera track: a cut stays a cut, reel360 CS1-CS5).
What is different there (all of it only on 360 footage; flat footage is tracked byte for byte as
before - tests/test_reframe_flat_unchanged.py):
  - who is who: a face keeps its id by its place in the picture OR in the room (a hand turns the
    camera; how far is read off the horizon - sphere.turn_between), for as long as it stays in
    sight: a track ends when the person is gone for a second, and wherever the footage jumps
  - who talks is asked of the whole RECORDING the clip was cut out of, once (app/links360.py):
    every track is measured against itself - does its mouth (a face that looks at the camera) or
    else its body (hands, shoulders, a pen) move more while this voice is heard than while it is
    not? What was seen and what was decided is kept in the recording's project (tracker360/), so
    the first reel of a recording pays for it and the others do not
  - not sure: a sentence gets a face only when that face clearly answers to its voice AND nobody
    else in the picture could be the one (speaker.sentence_links). Otherwise it is shown WIDE -
    the people who may be talking in one picture, up to insta360.wide_vfov (sphere.wide_view) -
    and the log, the audit trail and crop_track.json say so
  - a clip is its pieces: each piece is framed afresh from its first frame; nothing is measured,
    linked or smoothed across the jump from one piece to the next.
"""
import subprocess

from .. import audit

import numpy as np

from ..core import read_json, write_json
from ..speaker import (Linker, camera_path, choose_speaker, crop_at, link_tracks, match_voices, pauses_from_words,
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
MIN_FACE_DEG = 4.0         # a "face" narrower than this is a pattern on the wall (real ones: 7 degrees and up)
DEADZONE_360 = 0.018       # the same share of the 9:16 view as DEADZONE is of a flat crop (~6 degrees)
ANALYSIS_SIDE = 1440       # faces are looked for with each fisheye circle shrunk to this (7.4 pixels a degree)
# The mouth, on 360 footage. Three things real handheld footage showed (2026-12-20/21, three people in
# a dim room, the camera in a hand):
#  - where the mouth is in a face box depends on where the camera is: held low it looks up at
#    people and the mouth sits much higher in the box than from eye level. So the mouth window is
#    placed by the detector's mouth corners (JAW below them: mouth + jaw)
#  - a dark beard round a dark mouth changes far fewer grey levels than a mouth in a lit face, so
#    faces are compared by their PATTERN (brightness and contrast evened out), not their levels
#  - a head that moves changes the whole face, mouth included; taking a share of the upper face's
#    change off the mouth's (the couch rule) left nothing to tell a talker by. What does: put the
#    two pictures of the face ON each other first (the best whole-pixel offset, upper face and
#    mouth each), and take the mouth's change as a RATIO of what is left in the upper face - a
#    blurred or noisy pair of pictures then counts for little, a moving mouth in a still face for
#    much (mouth_change). Talking against not talking, same person: 0.68-0.86 of the pairs in the
#    right order, where the old measure had 0.5 (a coin).
#  - a face in profile has no mouth to measure: the patch is half background, which moves when the
#    camera does. Eyes closer together than FRONTAL of the face width = turned away = not measured
FACE = 96                 # a face's own picture: FACE x FACE grey, the face FACE_BOX pixels wide in its middle
FACE_BOX = 60.0
FACE_TALL = 1.3           # a face box is this much taller than wide (the detector's boxes: 1.25-1.35)
JAW = 0.04                # the mouth window is centred this much of the box height below the mouth corners
MOUTH_REACH, UPPER_REACH = 2, 4     # pixels the mouth / the upper face may sit off between two samples
FRONTAL = 0.33            # measured: facing the camera 0.40-0.48, in profile 0.12-0.26
# Someone who talks with their face turned away still talks with their BODY: hands, shoulders, a
# pen on a whiteboard. So every person also gets a body patch - a view centred on their own yaw,
# BODY_WIDE face widths wide, from just above the head down BODY_TALL face heights - and how much
# it changes between samples is their body activity. The patch hangs on the face, so a camera
# that turns takes it along; each person is scored against themselves (speaker.contrast_scores).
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
    """Every face in one frame of 360 footage, each person once, with its own picture + body patch.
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
        own = sphere.View(d["yaw"], d["pitch"], FACE, FACE, FACE_BOX / 2 / np.tan(np.radians(d["ang_w"]) / 2))
        gray = cv2.cvtColor(lenses.cut(frame, own), cv2.COLOR_BGR2GRAY)
        fx, fy = sphere.angles_to_xy(d["yaw"], d["pitch"])
        out.append({"x": fx, "y": fy, "w": d["ang_w"] / 360.0,
                    "yaw": round(d["yaw"], 2), "pitch": round(d["pitch"], 2), "ang_w": round(d["ang_w"], 2),
                    "mouth_at": round(min(max(d["mouth_at"], 0.0), 1.5), 3), "eyes": round(d["eyes"], 3),
                    "face": _even(cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 1.0)),
                    "body": _body(frame, lenses, d["yaw"], d["pitch"], d["ang_w"], d["ang_w"] * min(d["ratio"], 2.0))})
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


def face_boxes(mouth_at: float) -> tuple[tuple[int, int, int, int], tuple[int, int, int, int]]:
    """Where the mouth and the upper face are in a face's own picture (FACE x FACE, the face
    FACE_BOX wide in the middle), for mouth corners `mouth_at` of the way down the face box:
    (top, bottom, left, right) of each.
    Invariant FB1: both boxes lie inside the picture, whatever mouth_at is; the upper face ends
    above the middle of the mouth window."""
    h = FACE_BOX * FACE_TALL
    top = FACE / 2 - h / 2
    my = top + ((mouth_at if mouth_at == mouth_at else 0.75) + JAW) * h
    my = min(max(my, 0.0), float(FACE))
    mouth = (int(min(max(my - 0.15 * h, 0), FACE)), int(min(my + 0.15 * h, FACE)), 32, 64)
    upper = (int(max(top + 0.15 * h, 0)), int(min(max(my - 0.2 * h, 10), FACE)), 26, 70)
    return mouth, upper


def _laid_on(a, b, box: tuple[int, int, int, int], reach: int) -> float:
    """The mean absolute difference between `box` of picture a and the same box of picture b,
    moved by the best of all whole-pixel offsets up to `reach` (those that stay in the picture)."""
    y0, y1, x0, x1 = box
    h, w = b.shape
    part = a[y0:y1, x0:x1]
    best = None
    for dy in range(-reach, reach + 1):
        for dx in range(-reach, reach + 1):
            if y0 + dy < 0 or y1 + dy > h or x0 + dx < 0 or x1 + dx > w:
                continue
            d = float(np.abs(part - b[y0 + dy:y1 + dy, x0 + dx:x1 + dx]).mean())
            best = d if best is None or d < best else best
    return best if best is not None else 0.0


def mouth_change(a, b, mouth_at: float) -> float | None:
    """How much the mouth moved between two pictures of one face (FACE x FACE, evened):
    the mouth window's change after the two are laid on each other, as a ratio of the upper
    face's change after ITS best laying-on (+1: a perfectly still pair is not a division by 0).
    None when the windows are too low to hold a mouth (mouth corners far off where a mouth is).
    Invariants: MC1 >= 0, and 0 for two equal pictures; MC2 never more than the plain mean
    absolute difference of the mouth windows (the upper face can only make it smaller)."""
    mouth, upper = face_boxes(mouth_at)                                                     # FB1
    if mouth[1] - mouth[0] < 8 or upper[1] - upper[0] < 8:
        return None
    return _laid_on(a, b, mouth, MOUTH_REACH) / (_laid_on(a, b, upper, UPPER_REACH) + 1.0)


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
    Hence both placings go to speaker.Linker (LT6): _Watch."""
    return [[{"x": (f["x"] - s.get("turned", 0.0) / 360.0) % 1.0, "y": f["y"] / 2, "w": f["w"]} for f in s["faces"]]
            for s in samples]


class _Watch:
    """Who is who in 360 footage and what moved, one sample at a time (a whole recording is
    read as a stream: the pictures of a face are let go as soon as the next sample is in).
    A person id per face, steady while the face keeps its place in the picture (the camera
    holder) or in the room (everybody else) and is never gone for longer than links360.EXPIRE
    samples (speaker.Linker, LT6-LT8); and, per face, how much its mouth and its body changed
    since the sample right before. Nothing is measured while the picture itself moves: the camera
    turned (CAMERA_STILL), the person walked (WALK - in the room AND in the picture: whoever holds
    the camera stands still in the picture), the face is turned away in either sample (mouth
    only), or there is no sample of this person right before."""

    def __init__(self) -> None:
        from ..links360 import EXPIRE
        self.linker = Linker(MAX_JUMP_360, True, EXPIRE)
        self.before: dict[int, dict] = {}
        self.turned: float | None = None

    def fresh(self) -> None:
        """The footage jumps here (a new piece): nobody is who they were, nothing is compared."""
        self.linker.fresh()                                                                 # LT8
        self.before, self.turned = {}, None

    def step(self, turned: float, faces: list[dict]) -> list[dict]:
        """The faces of the next sample (from _faces_360; `turned`: degrees the camera has turned
        so far) as {"yaw", "pitch", "ang_w", "p": person, "m": mouth change, "b": body change} -
        m / b None where it could not be measured."""
        # y is halved for both placings: x counts full turns and y half turns, and a face that moves 8
        # degrees up is no further away than one that moves 8 degrees sideways
        picture = [{"x": f["x"], "y": f["y"] / 2} for f in faces]
        ids = self.linker.step(picture, room_frames([{"turned": turned, "faces": faces}])[0])   # LT1-LT8
        still = self.turned is not None and abs(turned - self.turned) <= CAMERA_STILL
        self.turned = turned
        now: dict[int, dict] = {}
        out = []
        for f, p in zip(faces, ids):
            here = {**f, "room": f["yaw"] - turned}
            now[p] = here
            o = self.before.get(p)
            m = b = None
            if o is not None and still:
                dp = here["pitch"] - o["pitch"]
                walked = min(np.hypot((here["yaw"] - o["yaw"] + 180.0) % 360.0 - 180.0, dp),
                             np.hypot((here["room"] - o["room"] + 180.0) % 360.0 - 180.0, dp))
                if walked <= WALK:
                    if here["eyes"] >= FRONTAL and o["eyes"] >= FRONTAL:
                        m = mouth_change(here["face"], o["face"], (here["mouth_at"] + o["mouth_at"]) / 2)   # MC1, MC2
                    if here["body"] is not None and o["body"] is not None:
                        b = patch_change(here["body"], o["body"])                          # PC1-PC3
            out.append({"yaw": f["yaw"], "pitch": f["pitch"], "ang_w": f["ang_w"], "p": int(p),
                        "m": None if m is None else round(m, 4), "b": None if b is None else round(b, 4)})
        self.before = now                         # only compare with the sample right before
        return out


def _detect_360(frames, lenses: Lenses, where: list, log, progress=None) -> list[dict]:
    """Every face per sample of 360 footage: where it is (a direction), who it is, and how much
    its mouth and body moved since the sample before (_Watch).
    frames: the samples' pictures, in order (the two fisheye circles side by side, as `lenses`
    says - insta360_io.analysis_frames); where[k] = (frame of the camera's files, piece) of
    sample k (links360.sample_frames): where the piece changes the footage jumps, and everything
    starts afresh. Returns [{"frame", "piece", "turned", "faces": [{"x", "y", "w", "yaw", "pitch",
    "ang_w", "p", "m", "b"}]}] - x = yaw as a fraction of the full turn (it wraps), y = pitch
    from straight up (0) to straight down (1). No picture is kept."""
    import cv2

    from .. import faces as face_finder
    from .. import gpu, links360, sphere

    det = face_finder.detector((VIEW_W, VIEW_H), 0.6, 0.3, 50, log)                  # on the graphics card first
    views = []
    for yaw in VIEW_YAWS:
        v = sphere.View.of(yaw, VIEW_PITCH, VIEW_W, VIEW_H, hfov=VIEW_HFOV)
        views.append((v, *lenses.maps(v)))                                             # FM1, made once
    band = lenses.band()
    samples = []
    watch = _Watch()
    ring, turned, piece = None, 0.0, None
    expect = len(where)
    for k, frame in enumerate(frames):
        if k >= expect:
            break
        if where[k][1] != piece:                  # the footage jumps: the horizon of the piece before says nothing
            piece, ring = where[k][1], None
            watch.fresh()
        now = _ring(frame, band)
        turned += _turn(ring, now) if ring is not None else 0.0
        ring = now
        samples.append({"frame": int(where[k][0]), "piece": int(piece), "turned": round(turned, 2),
                        "faces": watch.step(round(turned, 2), _faces_360(frame, lenses, views, det))})
        if progress and expect and k % 12 == 0:
            progress(min(k / expect, 1.0))
            gpu.breathe()                             # interactive wins: a safe point every two seconds of video
    samples = links360.unpack_samples(links360.pack_samples(samples))     # exactly what a kept file gives back
    most = max((len(s["faces"]) for s in samples), default=0)
    log(f"sampled {len(samples)} frames of the two fisheye pictures ({len(VIEW_YAWS)} flat views each), faces found in "
        f"{sum(1 for s in samples if s['faces'])}, 2+ faces in {sum(1 for s in samples if len(s['faces']) > 1)}, "
        f"at most {most} at once")
    return samples


HEAD_K = 0.8         # mouth motion minus this much upper-face motion = talking, not head movement


def seen_360(home, files: list, layout: str, pieces: list, rate, cfg: dict, fisheye_h: int, log, progress=None) -> list[dict]:
    """The face samples of `pieces` of a 360 recording (detect_clip), read once: they are kept in
    `home`/faces.json and read back from there for as long as the camera's files, the pieces and
    the settings they were made from are the same."""
    from pathlib import Path

    from .. import links360
    from ..core import file_lock
    path = Path(home) / "faces.json"
    made_from = links360.digest({
        "files": [[f.name, f.stat().st_size] for f in files], "layout": layout, "pieces": pieces, "rate": str(rate),
        "cfg": [cfg["fisheye_fov"], cfg["swap_lenses"], cfg["yaw"], cfg["pitch"], cfg["roll"]],
        "look": [ANALYSIS_SIDE, int(fisheye_h), VIEW_YAWS, VIEW_W, VIEW_H, MIN_FACE_DEG, MAX_JUMP_360, links360.EXPIRE,
                 FRONTAL, CAMERA_STILL, WALK, FACE, FACE_BOX, BODY_W, BODY_H]})
    with file_lock(path):                         # two reels of one recording: the second waits and reads
        kept = links360.read_kept(path, made_from)
        if kept is not None:
            samples = links360.unpack_samples(kept)
            log(f"the faces of these {len(pieces)} piece(s) were looked for before: {len(samples)} samples read from {path.name}")
            return samples
        samples = detect_clip(files, layout, pieces, rate, cfg, fisheye_h, log, progress)
        links360.keep(path, made_from, links360.pack_samples(samples))
    return samples


def answer_360(home, samples: list[dict], pieces: list, rate, sentences: list[dict], sound, log) -> dict:
    """Who is shown for every sentence of a recording (links360.links): its voices are told apart
    (app/voices.py), every track scored against itself, every sentence given a face or "wide".
    samples: seen_360 of `pieces`; sentences: the transcript on the timeline of those pieces.
    Kept in `home`/links.json for as long as samples and sentences are the same."""
    from pathlib import Path

    from .. import links360
    from ..core import file_lock
    path = Path(home) / "links.json"
    spoken = [[g.get("start"), g.get("end"), [[w.get("s", w.get("start")), w.get("e", w.get("end"))] for w in g.get("words", [])]]
              for g in sentences]
    made_from = links360.digest({"samples": links360.digest(links360.pack_samples(samples)), "sentences": spoken,
                                 "sound": [str(getattr(sound, "name", sound)), Path(sound).stat().st_size if Path(sound).is_file() else 0],
                                 "rule": [links360.MIN_SCORE, links360.MARGIN, links360.MIN_N, links360.MIN_SENTENCES,
                                          links360.PRESENT, links360.PAD, links360.WIDE_MOST]})
    with file_lock(path):
        kept = links360.read_kept(path, made_from)
        if kept is not None:
            log(f"who talks was worked out before: read from {path.name}")
            answer = links360.unpack_answer(kept)
        else:
            for s, (_, _, t) in zip(samples, links360.clip_samples([s["frame"] for s in samples], pieces, rate)):   # CL1-CL4
                s["t"] = round(t, 3)
            voices = None
            if sentences and max((len(s["faces"]) for s in samples), default=0) > 1:    # someone to choose between
                from ..voices import sentence_voices
                voices = sentence_voices(str(sound), sentences, log) or [None] * len(sentences)
            answer = links360.links(samples, sentences, voices)                            # LK1-LK4
            links360.keep(path, made_from, links360.pack_answer(answer))
    scores, by = answer["scores"], answer["by"]
    own: dict[int, list[str]] = {}
    for (v, p), x in sorted(scores.items()):
        if x >= links360.MIN_SCORE and all(scores.get((u, p), x) <= x for u in {u for u, _ in scores}):
            own.setdefault(v, []).append(f"track {p} {x:+.2f} by {by[(v, p)]}")
    counts = links360.summary(answer)
    log("voice -> face, over the whole of " + (f"{len(samples)} samples" if samples else "nothing") + ": " + ("; ".join(
        (f"voice {v}" if v is not None else "unknown voice") + f": {f} sentence(s) get a face, {w} are shown wide"
        + (f" (its face: {', '.join(own[v][:4])}{' ...' if len(own.get(v, [])) > 4 else ''})" if v in own else "")
        for v, (f, w) in sorted(counts.items(), key=lambda kv: (kv[0] is None, kv[0] or 0))) or "no sentence"))
    audit.decision("voices linked to faces (whole recording)",
                   {("unknown voice" if v is None else f"voice {v}"): f"{f} sentence(s) with a face, {w} wide" for v, (f, w) in counts.items()},
                   "every track of a person is scored against itself: how much more its mouth (else its body) moves "
                   f"while a voice is heard than while it is not. A sentence gets a face when that score is at least "
                   f"{links360.MIN_SCORE}, the voice is that face's own, and everybody else in the picture trails by "
                   f"{links360.MARGIN} or is known to be another voice; otherwise it is shown wide",
                   "CS1-CS4, SL1-SL5, LK1-LK4",
                   scores={f"voice {v} / track {p}": f"{x:+.3f} by {by[(v, p)]}" for (v, p), x in sorted(scores.items())},
                   min_score=links360.MIN_SCORE, margin=links360.MARGIN, min_samples=links360.MIN_N,
                   min_sentences=links360.MIN_SENTENCES, sentences=len(sentences))
    return answer


def clip_of(samples: list[dict], answer: dict, of_sentence: list, pieces: list, rate, starts: list | None = None
            ) -> tuple[list[dict], list[dict]]:
    """What a clip is handed of its recording: the samples that lie inside its pieces, on the
    clip's own timeline (links360.clip_samples, CL1-CL4), and the recording's answer for each of
    the clip's sentences (of_sentence[i] = which sentence of the recording clip sentence i is;
    None: not one of them - shown wide on whoever is there). Nothing is decided anew."""
    from .. import links360
    mine = []
    for j, k, t in links360.clip_samples([s["frame"] for s in samples], pieces, rate, starts):
        mine.append({"t": round(t, 3), "piece": k, "frame": samples[j]["frame"], "faces": samples[j]["faces"]})
    shown = [dict(answer["sentences"][j]) if j is not None and 0 <= j < len(answer["sentences"])
             else {"voice": None, "person": None, "wide": None, "why": "this sentence is not in the recording's transcript"}
             for j in of_sentence]
    return mine, shown


def follow_360(samples: list[dict], segments: list[dict], shown: list[dict], log,
               vfov: float = 80.0, wide_vfov: float = 110.0) -> list[dict]:
    """The camera track of a 360 clip. samples: the clip's (clip_of: "t", "piece", faces with
    their person "p"); segments: its sentences; shown[i]: the recording's answer for sentence i -
    a person, or the people of a wide shot.
    Every piece is framed by itself: who is shown is decided from the sentences in that piece
    (speaker.speaker_by_segment, SS8: the answer decides, nothing else), the camera follows inside
    it (camera_path CP1-CP5, sphere.wide_shots) and starts anew at its first frame - track samples
    carry "piece", and the picture cuts wherever the piece changes.
    Before the first sentence of a piece that the camera can act on, the piece is shown wide.
    Returns the track: {"t", "x", "y", "speaker", "piece", "vfov"} and "wide": [people] on wide shots."""
    groups: dict[int, list[int]] = {}             # the people of each wide shot (negative ids)
    key_of: dict[tuple, int] = {}

    def wide(people) -> int:
        key = tuple(people)
        k = key_of.setdefault(key, -1 - len(key_of))
        groups[k] = list(people)
        return k

    track: list[dict] = []
    shots: list[tuple] = []
    cuts: list[tuple[float, int]] = []
    n_pieces = max((s["piece"] for s in samples), default=-1) + 1
    bounds = {}
    for k, s in enumerate(samples):
        a, _ = bounds.get(s["piece"], (k, k))
        bounds[s["piece"]] = (a, k + 1)
    for piece in sorted(bounds):
        a, b = bounds[piece]
        part = samples[a:b]
        times = [s["t"] for s in part]
        ids = [[f["p"] for f in s["faces"]] for s in part]
        until = samples[b]["t"] if b < len(samples) else float("inf")
        mine = [i for i, g in enumerate(segments) if times[0] <= (float(g["start"]) + float(g["end"])) / 2 < until]
        seen: dict[int, int] = {}
        for row in ids:
            for p in row:
                seen[p] = seen.get(p, 0) + 1
        everybody = wide(sorted(seen, key=lambda p: (-seen[p], p)))
        assigned: list[int | None] = []
        reasons: dict[int, str] = {}
        for n, i in enumerate(mine):
            sh, g = shown[i], segments[i]
            who: int | None = None
            if sh["person"] is not None:
                who = sh["person"]
            elif sh["voice"] is not None or float(g["end"]) - float(g["start"]) >= MIN_WIDE:
                here = {p for row, t in zip(ids, times) if float(g["start"]) <= t <= float(g["end"]) for p in row}
                people = [p for p in (sh["wide"] if sh["wide"] is not None else sorted(here)) if p in seen]
                who = wide(people)
                reasons[n] = sh["why"]
            assigned.append(who)
        # a wide shot is "in frame" in every sample: speaker_by_segment may cut to it like to a person
        activity = [{**{p: 0.0 for p in row}, **{k: 0.0 for k in groups}} for row in ids]
        why: list[dict] = []
        speaker = speaker_by_segment(times, activity, [segments[i] for i in mine], [everybody] * len(part),
                                     explain=why, assigned=assigned)                    # SS1-SS8
        for w in why:
            i = mine[w["sentence"]]
            if w["sentence"] in reasons:
                people = groups[assigned[w["sentence"]]]
                audit.decision(f"wide shot: sentence {i} [{w['start']}-{w['end']}s]",
                               "wide on " + (" + ".join(f"person {p}" for p in people) or "where the camera was"),
                               reasons[w["sentence"]], "SL1-SL5, WV3", text=w["text"], people=people, widest_vfov=wide_vfov)
            elif assigned[w["sentence"]] is not None:
                audit.decision(f"who is talking: sentence {i} [{w['start']}-{w['end']}s]", w["choice"],
                               shown[i]["why"], "SL1-SL5, SS8", text=w["text"])
            else:
                audit.decision(f"who is talking: sentence {i} [{w['start']}-{w['end']}s]", "no cut here",
                               "a short sentence in a voice that could not be told never moves the camera", "SS8", text=w["text"])
        tr = camera_path(part, ids, speaker, DEADZONE_360, SMOOTH, True)                    # CP1-CP5
        shots += _widen(tr, part, ids, speaker, groups, vfov, wide_vfov)
        for p in tr:
            p["piece"] = piece
        cuts += [(round(times[k], 2), speaker[k]) for k in range(1, len(speaker))
                 if speaker[k] is not None and speaker[k - 1] is not None and speaker[k] != speaker[k - 1]]
        track += tr
    if shots:
        log(f"{len(shots)} wide shot(s) where the talker could not be named: " + ", ".join(
            f"{a:.1f}-{b:.1f}s " + (" + ".join(f"person {q}" for q in people) or "nobody in sight") + f" at {v:g}°"
            for a, b, people, v in shots))
    people = len({f["p"] for s in samples for f in s["faces"]})
    log(f"{people} person track(s) round the sphere in {n_pieces} piece(s); following whoever is talking - "
        f"{len(cuts)} change(s) of shot inside the pieces")
    audit.decision("camera cuts", [f"{t}s -> " + (f"person {p}" if p >= 0 else "wide") for t, p in cuts] or "no cut inside a piece",
                   "hard cut at the first sample of each new speaker's turn (HC1) and at the first frame of every "
                   "piece; within a turn the view follows that face smoothly (CP1-CP5)", "HC1-HC4, CP1-CP5, CL3",
                   people=people, samples=len(samples), pieces=n_pieces, deadzone=DEADZONE_360, smooth=SMOOTH)
    return track


def _follow_speaker(samples: list[dict], segments: list[dict], log, voices: list | None = None) -> list[dict]:
    """Faces -> person ids -> mouth activity -> who says each sentence -> camera path (flat
    footage; 360 footage: follow_360).
    voices: voice id per sentence (app/voices.py) - when given, the voice decides who talks."""
    jump, deadzone = 0.08, DEADZONE
    ids = link_tracks([s["faces"] for s in samples], jump)                                           # LT1-LT4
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
    track = camera_path(samples, ids, speaker, deadzone, SMOOTH)                       # CP1-CP4
    people = len({p for row in ids for p in row})
    switches = sum(1 for a, b in zip(speaker, speaker[1:]) if a is not None and b is not None and a != b)
    log(f"{people} person track(s); following whoever is talking - {switches} speaker change(s)")
    cuts = [(round(times[k], 2), speaker[k]) for k in range(1, len(speaker))
            if speaker[k] is not None and speaker[k - 1] is not None and speaker[k] != speaker[k - 1]]
    audit.decision("camera cuts", [f"{t}s -> person {p}" for t, p in cuts] or "no cut",
                   "hard cut at the first sample of each new speaker's turn (HC1); within a turn the crop "
                   "follows that face smoothly (CP1-CP4)", "HC1-HC3, CP1-CP4", people=people,
                   samples=len(times), deadzone=deadzone, smooth=SMOOTH)
    return track


def _widen(track: list[dict], samples: list[dict], ids: list[list[int]], speaker: list, groups: dict[int, list[int]],
           vfov: float, wide_vfov: float) -> list[tuple]:
    """360: give every track sample its field of view, and turn the samples of wide shots
    (speaker[k] < 0) into the wide camera: centred between the shot's people, opened to hold
    them (sphere.wide_shots, WV3-WV7). A wide sample has speaker None and "wide": [people].
    Returns the wide shots: (from, to, people, field of view)."""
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
    return shots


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
    """The face samples of pieces of 360 footage (_detect_360): ~6 frames a second, read from the
    camera's files (each lens shrunk to at most ANALYSIS_SIDE), the faces found on flat views cut
    straight out of the two fisheye pictures. cfg: insta360.stitch_settings."""
    from .. import insta360_io, links360, reel360, sphere
    side = min(ANALYSIS_SIDE, int(fisheye_h))
    every = max(1, round(float(rate) / 6))
    where = links360.sample_frames(pieces, every)                                          # SF1-SF3 (= SM1)
    log(f"reading {len(where)} of {reel360.clip_frames(pieces)} frames from the camera's files "
        f"({len(pieces)} piece(s), every {every}th frame, each lens at {side}x{side})")
    from .. import faces as face_finder
    from .. import gpu
    lenses = Lenses(2 * side, side, cfg["fisheye_fov"], sphere.turn_matrix(cfg["yaw"], cfg["pitch"], cfg["roll"]))
    gpu.make_room(gpu.vram_mb(decode=[(fisheye_h, fisheye_h)] * 2, torch=6), log)
    try:
        return gpu.first("video", "the camera's files are decoded to look for faces", lambda on_gpu: _detect_360(
            insta360_io.analysis_frames(files, layout, pieces, rate, cfg["swap_lenses"], every, side, on_gpu),
            lenses, where, log, progress), log)
    finally:
        face_finder.release()


def _recording_of(ctx, whole: dict, tr: dict, names: list[str], log) -> dict | None:
    """The recording this 360 clip was cut out of, when it is still there and still the same:
    where its tracker files are kept (its project's tracker360/), its one piece, its sentences
    and sound, and which of its sentences each of the clip's is. None (said in the log) when the
    clip has to answer for itself."""
    from pathlib import Path

    from .. import insta360_io
    from ..core import Project
    slug = tr.get("from_source") or ctx.project.state.get("parent")
    if not slug:
        return None                               # not a clip: the project is its own recording

    def no(why: str) -> None:
        log(f"who talks cannot be asked of the whole recording ({why}) - this clip answers for itself, "
            "which leaves more of it wide")

    parent = Project(str(slug))
    probe = read_json(parent.dir / "steps" / "01_ingest" / "probe.json") or {}
    if probe.get("projection") != "dfisheye" or probe.get("pieces") != [[0, probe.get("frames")]]:
        return no(f"its project '{slug}' is gone or was not ingested as 360° footage")
    if probe.get("rate") != whole.get("rate") or sorted(probe.get("lenses") or []) != sorted(whole.get("lenses") or names):
        return no(f"project '{slug}' holds other camera files than this clip")
    if any(fe > probe["frames"] for _, fe in whole["pieces"]):
        return no(f"this clip reaches past the end of '{slug}'")
    found = sorted((parent.dir / "steps").glob("[0-9][0-9]_transcribe/transcript.json"))
    sentences = (read_json(found[0]) or {}).get("segments") if found else None
    if not sentences:
        return no(f"project '{slug}' has no transcript")
    at = {g.get("id"): i for i, g in enumerate(sentences)}
    of_sentence = [at.get(g.get("src_id")) for g in tr.get("segments", [])]
    if any(i is None for i in of_sentence):
        return no(f"the transcript of '{slug}' has changed since this clip was made")
    sound = parent.dir / "steps" / "01_ingest" / str(probe.get("sound") or insta360_io.SOUND)
    if not Path(sound).is_file():
        return no(f"the sound of '{slug}' is gone")
    return {"home": parent.dir / "tracker360", "pieces": [[0, int(probe["frames"])]], "sentences": sentences,
            "sound": sound, "of_sentence": of_sentence, "what": f"the whole recording '{slug}', once"}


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
        tr = read_json(ctx.out("transcribe") / "transcript.json") or {}
        segments = tr.get("segments", [])
        # who talks is asked of the recording this clip was cut out of (or, without one, of the clip itself)
        rec = _recording_of(ctx, whole, tr, [f.name for f in files], ctx.log) or {
            "home": ctx.dir, "pieces": pieces, "sentences": segments, "sound": sound,
            "of_sentence": list(range(len(segments))), "what": "this clip"}
        ctx.status(f"looking for faces all round the camera ({rec['what']})")
        seen = seen_360(rec["home"], files, layout, rec["pieces"], rate, cfg, fh, ctx.log, lambda f: ctx.progress(0.25 * f))
        ctx.status("working out who talks")
        answer = answer_360(rec["home"], seen, rec["pieces"], rate, rec["sentences"], rec["sound"], ctx.log)
        starts = [a / fps for a, _ in reel360.out_plan(pieces, rate, fps)]                # OP1: when the reel shows each piece
        samples, shown = clip_of(seen, answer, rec["of_sentence"], pieces, rate, starts)   # CL1-CL4: a restriction
        people_seen = max((len(x["faces"]) for x in samples), default=0)
        track = follow_360(samples, segments, shown, ctx.log, vfov, wide_vfov)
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
                                        "speaker, wide or piece changes (piece = which of the clip's pieces of the "
                                        "recording). t = seconds into this clip. width/height = the "
                                        "camera's two fisheye pictures side by side",
                                "track": track})
    ctx.artifact(track_path, "crop track (editable)")
    ctx.progress(0.3)

    ts = [float(p["t"]) for p in track] if track else [0.0]
    xs = [float(p["x"]) for p in track] if track else [0.0]
    ys = [float(p["y"]) for p in track] if track else [0.5]
    # a shot is a speaker or a wide group inside one piece of the recording ...
    shots = [(p.get("piece", 0), shot_key(p)) for p in track] if track else [None]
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
