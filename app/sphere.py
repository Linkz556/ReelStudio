"""Pure math for 360 footage: where things are on the sphere, and flat views cut out of it.

No I/O and no video - reframe.py reads the frames and feeds these. Every invariant here is
property-tested in tests/test_sphere.py (Hypothesis).

Coordinates
  yaw    0 <= yaw < 360 degrees; 0 is the centre column of the equirect picture, growing to the right
  pitch  -90 .. 90 degrees, up is positive (0 = the horizon)
  equirect pixel (u, v): u in [0, W) left to right, v in [0, H] top to bottom, as continuous
         positions (the centre of pixel i is at i + 0.5)
  x, y   the same place as fractions, the shape the speaker tracker works in (app/speaker.py):
         x = yaw / 360 (it wraps: 0.999 and 0.001 are neighbours), y = (90 - pitch) / 180
  view   a flat (rectilinear) picture of w x h pixels taken from the middle of the sphere,
         looking at (yaw, pitch), with focal length f in pixels

Invariants
  SP1  equirect pixel -> (yaw, pitch) -> pixel gives the same pixel (within 1e-6 px, the left
       and right edge being the same place)
  SP2  the centre pixel of a view looking at (yaw0, pitch0) is (yaw0, pitch0)
  SP3  view pixel -> sphere -> the same view gives the same pixel (within 1e-6 px)
  SP4  merge_detections is idempotent, never drops a face that is further than the threshold
       from every face it keeps, and never returns more faces than it was given
  SP5  rotation: turning every face by the same yaw gives the same person tracks, the same
       speaker and a camera path turned by that yaw (with app/speaker.py, wrap=True)
  SP6  shortest arc: within one speaker, consecutive camera yaws differ by at most
       |face - camera| * smooth along the short way round - never more than 180 degrees
  VM1  view_maps (the fast, interpolated table for cv2.remap) agrees with view_to_angles
       (the exact formula) to a small fraction of a pixel (sideways measured at the horizon's
       scale: near a pole a whole pixel of the equirect picture is a sliver of an angle)
  TB1-TB3  turn_between: how far a handheld camera turned between two samples (see there)
  WV3, WV5-WV7  wide_view / wide_shots: the wide picture shown when nobody can be named as the
       talker holds both likely people whenever that is possible (see there)
  AP1  aim_pitch puts the face `headroom` of the way down the view, as long as the view then
       stays clear of straight up / straight down
  FE1-FE3, FM1, FV1  the two fisheye pictures the camera records, read directly (no stitched
       360 picture in between): see "two fisheye lenses" below
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence


# --------------------------------------------------------------------------- angles

def wrap360(a: float) -> float:
    """The angle in [0, 360)."""
    a = math.fmod(a, 360.0)
    if a < 0:
        a += 360.0
    return 0.0 if a >= 360.0 else a


def arc(a: float, b: float) -> float:
    """The short way round from yaw a to yaw b, in degrees: -180 <= arc < 180."""
    return wrap360(b - a + 180.0) - 180.0


def eq_to_angles(u: float, v: float, W: float, H: float) -> tuple[float, float]:
    """Equirect pixel -> (yaw, pitch)."""
    return wrap360((u / W - 0.5) * 360.0), 90.0 - v / H * 180.0


def angles_to_eq(yaw: float, pitch: float, W: float, H: float) -> tuple[float, float]:
    """(yaw, pitch) -> equirect pixel, u in [0, W)."""
    u = (wrap360(yaw + 180.0) / 360.0) * W
    return (0.0 if u >= W else u), (90.0 - pitch) / 180.0 * H


def angles_to_xy(yaw: float, pitch: float) -> tuple[float, float]:
    """(yaw, pitch) -> the tracker's fractions: x wraps, y = 0 straight up, 1 straight down."""
    return wrap360(yaw) / 360.0, (90.0 - pitch) / 180.0


def xy_to_angles(x: float, y: float) -> tuple[float, float]:
    return wrap360(x * 360.0), max(-90.0, min(90.0, 90.0 - y * 180.0))


def to_vec(yaw: float, pitch: float) -> tuple[float, float, float]:
    """Unit vector: x right, y up, z forward (yaw 0, pitch 0)."""
    y, p = math.radians(yaw), math.radians(pitch)
    return math.cos(p) * math.sin(y), math.sin(p), math.cos(p) * math.cos(y)


def from_vec(x: float, y: float, z: float) -> tuple[float, float]:
    """(yaw, pitch) of a direction (any length but zero)."""
    return wrap360(math.degrees(math.atan2(x, z))), math.degrees(math.atan2(y, math.hypot(x, z)))


def angle_between(a: tuple[float, float], b: tuple[float, float]) -> float:
    """Degrees between two (yaw, pitch) directions, 0..180 (accurate for tiny angles too)."""
    ax, ay, az = to_vec(*a)
    bx, by, bz = to_vec(*b)
    cx, cy, cz = ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx
    return math.degrees(math.atan2(math.sqrt(cx * cx + cy * cy + cz * cz), ax * bx + ay * by + az * bz))


# --------------------------------------------------------------------------- flat views

@dataclass(frozen=True)
class View:
    yaw: float
    pitch: float
    w: int
    h: int
    f: float             # focal length in pixels

    @staticmethod
    def of(yaw: float, pitch: float, w: int, h: int, hfov: float | None = None, vfov: float | None = None) -> "View":
        """A view by its horizontal OR vertical field of view in degrees (0 < fov < 180)."""
        if (hfov is None) == (vfov is None):
            raise ValueError("give hfov or vfov, one of them")
        size, fov = (w, hfov) if hfov is not None else (h, vfov)
        if not 0 < fov < 180:
            raise ValueError(f"field of view must be between 0 and 180 degrees, not {fov}")
        return View(wrap360(yaw), float(pitch), int(w), int(h), (size / 2) / math.tan(math.radians(fov) / 2))

    @property
    def hfov(self) -> float:
        return 2 * math.degrees(math.atan(self.w / 2 / self.f))

    @property
    def vfov(self) -> float:
        return 2 * math.degrees(math.atan(self.h / 2 / self.f))


def view_to_angles(view: View, i: float, j: float) -> tuple[float, float]:
    """View pixel (i right, j down; the centre is (w/2, h/2)) -> (yaw, pitch)."""
    x, y, z = (i - view.w / 2) / view.f, (view.h / 2 - j) / view.f, 1.0
    cp, sp = math.cos(math.radians(view.pitch)), math.sin(math.radians(view.pitch))
    y, z = y * cp + z * sp, -y * sp + z * cp                    # tilt up by pitch
    cy, sy = math.cos(math.radians(view.yaw)), math.sin(math.radians(view.yaw))
    x, z = x * cy + z * sy, -x * sy + z * cy                    # turn right by yaw
    return from_vec(x, y, z)


def angles_to_view(view: View, yaw: float, pitch: float) -> tuple[float, float] | None:
    """(yaw, pitch) -> view pixel, or None when the direction is beside or behind the view's
    plane (more than ~89 degrees off its centre). The pixel may lie outside w x h."""
    x, y, z = to_vec(yaw, pitch)
    cy, sy = math.cos(math.radians(view.yaw)), math.sin(math.radians(view.yaw))
    x, z = x * cy - z * sy, x * sy + z * cy
    cp, sp = math.cos(math.radians(view.pitch)), math.sin(math.radians(view.pitch))
    y, z = y * cp - z * sp, y * sp + z * cp
    if z <= 0.02:
        return None
    return view.w / 2 + view.f * x / z, view.h / 2 - view.f * y / z


def angular_width(view: View, i: float, j: float, w: float) -> float:
    """Degrees covered by a horizontal stretch of w pixels centred on view pixel (i, j)."""
    return angle_between(view_to_angles(view, i - w / 2, j), view_to_angles(view, i + w / 2, j))


def aim_pitch(face_pitch: float, vfov: float, headroom: float = 0.36) -> float:
    """AP1: the pitch to look at so that a face at face_pitch sits `headroom` of the way down a
    view of that vertical field of view (0.5 = the middle). Held back so the view never reaches
    straight up or straight down, where a 360 picture has no detail."""
    half = math.tan(math.radians(vfov) / 2)
    want = face_pitch - math.degrees(math.atan((1 - 2 * headroom) * half))
    limit = max(0.0, 89.0 - vfov / 2)
    return max(-limit, min(limit, want))


def view_maps(view: View, W: int, H: int, step: int = 4):
    """VM1: the lookup tables for cv2.remap that cut `view` out of a W x H equirect picture:
    (map_x, map_y) float32 arrays of shape (h, w) in pixel indices. Use BORDER_WRAP: map_x runs
    from -0.5 to W - 0.5 and the left and right edge of the picture are neighbours.
    The exact formula is evaluated once per `step` pixels and filled in linearly between (the
    table is smooth); a view that reaches over a pole is computed pixel by pixel."""
    import numpy as np
    w, h = view.w, view.h
    cp, sp = math.cos(math.radians(view.pitch)), math.sin(math.radians(view.pitch))

    def table(ii, jj):
        """Exact, at view pixels ii x jj (continuous): yaw as pixels from the view's own yaw, v, and
        the smallest forward component (<= 0: part of the view looks backwards, over a pole)."""
        x = ((ii - w / 2) / view.f)[None, :] + np.zeros((jj.size, 1))
        y0 = ((h / 2 - jj) / view.f)[:, None] + np.zeros((1, ii.size))
        y, z = y0 * cp + sp, -y0 * sp + cp
        rel = np.arctan2(x, z) * (W / (2 * math.pi))
        v = (0.5 - np.arctan2(y, np.hypot(x, z)) / math.pi) * H
        return rel, v, float(z.min())

    step = max(1, int(step))
    rel = v = None
    if step > 1:
        import cv2
        # one node per step x step block of a frame padded by `step` on every side, at the block's
        # centre: cv2.resize then fills in linearly, and no pixel of the view lies outside the nodes
        wp, hp = -(-w // step) * step + 2 * step, -(-h // step) * step + 2 * step
        ii = (np.arange(wp // step) + 0.5) * step - step
        jj = (np.arange(hp // step) + 0.5) * step - step
        crel, cv, zmin = table(ii, jj)
        if zmin > 0.05:                       # the whole view looks forward: yaw is smooth across it
            rel = cv2.resize(crel.astype(np.float32), (wp, hp), interpolation=cv2.INTER_LINEAR)[step:step + h, step:step + w]
            v = cv2.resize(cv.astype(np.float32), (wp, hp), interpolation=cv2.INTER_LINEAR)[step:step + h, step:step + w]
    if rel is None:
        rel, v, _ = table(np.arange(w) + 0.5, np.arange(h) + 0.5)
    centre = (view.yaw / 360.0 + 0.5) * W
    map_x = np.mod(rel.astype(np.float32) + np.float32(centre), np.float32(W)) - np.float32(0.5)
    map_x[map_x >= W - 0.5] -= W              # float32 rounding at the seam
    map_y = np.clip(v - 0.5, 0, H - 1)
    return np.ascontiguousarray(map_x, dtype=np.float32), np.ascontiguousarray(map_y, dtype=np.float32)


# --------------------------------------------------------------------------- the wide shot

def circular_mean(yaws: Sequence[float]) -> float:
    """The middle direction of some yaws, the short way round (350 and 10 -> 0, not 180).
    Directions that cancel out (two opposite ones) have no middle: the first is returned."""
    x = sum(math.cos(math.radians(a)) for a in yaws)
    y = sum(math.sin(math.radians(a)) for a in yaws)
    if math.hypot(x, y) < 1e-9:
        return wrap360(yaws[0])
    return wrap360(math.degrees(math.atan2(y, x)))


def shot_view(yaw: float, face_pitch: float, vfov: float, w: int, h: int, headroom: float = 0.36) -> View:
    """The flat view the reel shows for a track sample: looking at `yaw`, `vfov` degrees from top
    to bottom, tilted so that a face at face_pitch sits `headroom` of the way down (AP1)."""
    return View.of(yaw, aim_pitch(face_pitch, vfov, headroom), w, h, vfov=vfov)


def in_view(view: View, yaw: float, pitch: float, face_w: float, pad: float = 0.75) -> bool:
    """Is a whole face in the picture? Its centre and points pad face-widths to either side,
    above and below must all land inside the view."""
    for dy, dp in ((0.0, 0.0), (-pad, 0.0), (pad, 0.0), (0.0, pad), (0.0, -pad)):
        at = angles_to_view(view, yaw + dy * face_w, max(-89.0, min(89.0, pitch + dp * face_w)))
        if at is None or not (0.0 <= at[0] <= view.w and 0.0 <= at[1] <= view.h):
            return False
    return True


def wide_view(people: Sequence[tuple[float, float, float]], vfov: float, cap: float, w: int = 1080, h: int = 1920,
              headroom: float = 0.36) -> tuple[float, float, float, int]:
    """The view for a sentence whose talker cannot be named: the likely people in one picture.
    people: (yaw, pitch, face width in degrees) of the candidates, the most likely first.
    vfov: the normal vertical field of view; cap: the widest allowed (setting insta360.wide_vfov).
    Returns (yaw, face pitch, vfov, n): look at `yaw` with `vfov` (shot_view puts a face at
    `face pitch` on the headroom line); the first n candidates are in the picture.
    The view is centred on the circular mean of the candidates and opened just far enough to hold
    their whole faces. If even the cap cannot hold them, the least likely candidate is dropped
    and the rest tried again; one candidate alone is shown at the cap (a wide picture of where
    they stand - still nobody singled out the way a close shot would).
    Invariants:
      WV3  two candidates that are both in the picture at the cap (centred on their circular
           mean) are both in the picture that is returned (n == 2)
      WV5  vfov <= returned vfov <= cap (cap < vfov: the cap wins), 1 <= n <= len(people), and
           every one of the first n candidates is in the returned picture when n >= 2
      WV6  the returned vfov is the smallest whole step from vfov that holds those n people"""
    if not people:
        raise ValueError("wide_view needs at least one candidate")
    cap = max(1.0, min(cap, 150.0))
    base = min(vfov, cap)
    for n in range(len(people), 1, -1):
        some = people[:n]
        yaw = circular_mean([p[0] for p in some])
        pitch = sum(p[1] for p in some) / n
        v = base
        while True:
            view = shot_view(yaw, pitch, v, w, h, headroom)
            if all(in_view(view, *p) for p in some):
                return yaw, pitch, v, n
            if v >= cap:
                break
            v = min(v + 1.0, cap)
    return wrap360(people[0][0]), people[0][1], cap, 1


def wide_shots(shots: Sequence, places: Sequence[dict[int, tuple[float, float, float]]],
               groups: dict, vfov: float, cap: float, deadzone: float = 6.0, smooth: float = 0.15,
               w: int = 1080, h: int = 1920, headroom: float = 0.36) -> list[dict | None]:
    """The camera for the wide stretches of a 360 track. shots[k]: the shot sample k belongs to -
    a key of `groups` when it is wide, anything else when it is not. groups[key]: the candidate
    people of that wide shot, the most likely first. places[k]: person -> (yaw, pitch, face
    width in degrees) of the faces seen in sample k.
    One wide shot = a run of samples with the same key. Who is in it and how wide it is are
    decided once per run (wide_view on each candidate's middle place over the run); the centre
    then follows the middle of those people like the close camera follows a face (dead-zone +
    smoothing), so a hand that turns the camera does not turn them out of the picture.
    Returns per sample None (not wide, or none of the candidates is seen in the whole run) or
    {"yaw", "pitch", "vfov", "people"}.
    Invariants:
      WV7  same length as shots; non-None exactly on wide runs with a visible candidate; within a
           run vfov and people are constant, vfov is within [min(vfov, cap), cap], and each step
           of the centre is at most `smooth` of its distance to the people's middle"""
    out: list[dict | None] = [None] * len(shots)
    k = 0
    while k < len(shots):
        key = shots[k]
        e = k
        while e < len(shots) and shots[e] == key:
            e += 1
        try:
            cands = groups.get(key)
        except TypeError:                       # an unhashable shot key is not a wide shot
            cands = None
        if cands:
            seen: dict[int, list[tuple[float, float, float]]] = {}
            for j in range(k, e):
                for p in cands:
                    if p in places[j]:
                        seen.setdefault(p, []).append(places[j][p])
            reps = [(p, (circular_mean([a[0] for a in seen[p]]), sum(a[1] for a in seen[p]) / len(seen[p]),
                         sorted(a[2] for a in seen[p])[len(seen[p]) // 2])) for p in cands if p in seen]
            if reps:
                # room for the dead-zone: the picture must still hold everybody when its centre
                # is `deadzone` degrees behind them, so every face counts as that much wider
                roomy = [(a, b, c + deadzone / 0.75) for _, (a, b, c) in reps]
                _, _, v, n = wide_view(roomy, vfov, cap, w, h, headroom)                      # WV3, WV5, WV6
                kept = [p for p, _ in reps[:n]]
                last = {p: r for p, r in reps[:n]}
                cy = cp = None
                for j in range(k, e):
                    for p in kept:
                        if p in places[j]:
                            last[p] = places[j][p]
                    ty = circular_mean([last[p][0] for p in kept])
                    tp = sum(last[p][1] for p in kept) / len(kept)
                    if cy is None:
                        cy, cp = ty, tp
                    else:
                        if abs(arc(cy, ty)) > deadzone:
                            cy = wrap360(cy + arc(cy, ty) * smooth)
                        if abs(tp - cp) > deadzone:
                            cp += (tp - cp) * smooth
                    out[j] = {"yaw": cy, "pitch": cp, "vfov": v, "people": list(kept)}
        k = e
    return out


# --------------------------------------------------------------------------- a camera that turns

def turn_between(before: Sequence[float], after: Sequence[float], max_turn: float = 45.0) -> float:
    """How many degrees the whole 360 picture turned between two samples (a handheld camera).
    before / after: the brightness of the picture round the horizon, one number per column (the
    same number of columns, covering the full turn). Returns d in [-max_turn, max_turn]: what was
    at yaw y is now at yaw y + d. Found as the best match of the two rings (circular
    cross-correlation of their column-to-column changes), to a fraction of a column.
    Invariants:
      TB1  a ring turned by k whole columns (|k| columns within max_turn) gives k columns' worth
           of degrees, when the ring has any detail at all
      TB2  two equal rings, or a ring without detail, give 0
      TB3  the answer is always within [-max_turn, max_turn]"""
    import numpy as np
    a, b = np.asarray(before, dtype=np.float64), np.asarray(after, dtype=np.float64)
    n = a.size
    if n < 4 or b.size != n:
        return 0.0
    a, b = a - np.roll(a, 1), b - np.roll(b, 1)          # changes along the ring: lighting levels drop out
    if not (np.abs(a).max() > 1e-9 and np.abs(b).max() > 1e-9):
        return 0.0                                                                    # TB2
    corr = np.fft.irfft(np.conj(np.fft.rfft(a)) * np.fft.rfft(b), n)        # corr[d] = sum a[i] * b[i + d]
    reach = min(int(max_turn * n / 360.0), (n - 1) // 2)
    lags = np.arange(-reach, reach + 1)
    c = corr[lags % n]
    k = int(np.argmax(c))
    d = float(lags[k])
    if 0 < k < len(c) - 1:                               # between two columns: the top of the parabola
        l, m, r = c[k - 1], c[k], c[k + 1]
        if l - 2 * m + r < -1e-12:
            d += 0.5 * (l - r) / (l - 2 * m + r)
    return max(-max_turn, min(max_turn, round(d * 360.0 / n, 6)))                     # TB3


# --------------------------------------------------------------------------- faces seen twice

def merge_detections(dets: Sequence[dict]) -> list[dict]:
    """SP4: faces found in overlapping views, each person once.
    dets: {"yaw", "pitch", "ang_w" (the face's width in degrees), "off" (degrees from the centre
    of the view it was found in)}. Two detections are the same person when they are closer than
    half the width of the smaller face; the one nearer its view's centre (least distorted) is
    kept. Returns the kept dicts, sorted by yaw."""
    kept: list[dict] = []
    for d in sorted(dets, key=lambda d: (d["off"], d["yaw"], d["pitch"], -d["ang_w"])):
        here = (d["yaw"], d["pitch"])
        if all(angle_between(here, (k["yaw"], k["pitch"])) >= 0.5 * min(d["ang_w"], k["ang_w"]) for k in kept):
            kept.append(d)
    return sorted(kept, key=lambda d: (d["yaw"], d["pitch"], d["off"], -d["ang_w"]))


# --------------------------------------------------------------------------- two fisheye lenses
#
# What an Insta360 records: two fisheye circles, here always side by side in ONE picture of
# w x h pixels (each circle fills its w/2 x h half; two files are put side by side when read).
# A stitched 360 picture is never made of the whole recording: a flat view is looked up straight
# in the two circles, for the frames that are needed (app/reel360.py, steps/reframe.py).
#
# The lens model is the one ffmpeg's v360 filter uses for input=dfisheye (checked against the
# filter itself, tests/test_sphere_fisheye.py), so a view cut directly shows exactly what the
# old way - v360 to a 360 picture, then a view out of that - showed:
#   - equidistant: a direction `a` degrees off the lens axis lands a / fov of the circle's width
#     from its centre (fov = degrees across the whole square picture, setting insta360.fisheye_fov)
#   - the RIGHT circle looks forward (yaw 0), the LEFT one backward and is mirrored
#   - a direction belongs to the lens it is in front of: the picture changes lens at 90 degrees
#     off the axes, a hard seam (the lenses overlap a little there and are 3 cm apart)
# Vectors in this section are ffmpeg's: x right, y DOWN, z forward.
#
# Invariants
#   FE1  angles -> fisheye pixel -> angles gives the same direction (within 1e-6 degrees)
#   FE2  the pixel always lies inside the circle of its own lens, at most 90 / fov of its width
#        from the centre, and the lens is the front one exactly when the direction looks forward
#   FE3  the direct way equals the old way: for any pixel of any view, looking the pixel up in
#        the fisheye picture directly, or going through a stitched 360 picture of any size (view
#        -> equirect pixel -> direction -> fisheye), lands on the same fisheye pixel
#   FM1  fisheye_maps (the table for cv2.remap) is angles_to_fisheye at every pixel of the view
#   FV1  v360_view gives the yaw / pitch / roll that make ffmpeg's v360 look where the view looks:
#        its rotation is `turn` followed by the view's own (and is the view's yaw and pitch, roll
#        0, when the sphere is not turned)

Matrix = tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]
NO_TURN: Matrix = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))


def _mul(a: Matrix, b: Matrix) -> Matrix:
    return tuple(tuple(sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)) for i in range(3))


def _apply(m: Matrix, v: tuple[float, float, float]) -> tuple[float, float, float]:
    return tuple(m[i][0] * v[0] + m[i][1] * v[1] + m[i][2] * v[2] for i in range(3))


def turn_matrix(yaw: float, pitch: float, roll: float) -> Matrix:
    """The rotation ffmpeg's v360 makes of yaw / pitch / roll (its default order, "ypr"): the
    direction a picture pixel looks in is turned by this before it is looked up in the lenses.
    The stitch settings (insta360.yaw / pitch / roll: a camera mounted tilted or backwards) and a
    view's own direction are both such rotations."""
    cy, sy = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    cp, sp = math.cos(math.radians(pitch)), math.sin(math.radians(pitch))
    cr, sr = math.cos(math.radians(roll)), math.sin(math.radians(roll))
    ry: Matrix = ((cy, 0.0, sy), (0.0, 1.0, 0.0), (-sy, 0.0, cy))
    rx: Matrix = ((1.0, 0.0, 0.0), (0.0, cp, -sp), (0.0, sp, cp))
    rz: Matrix = ((cr, -sr, 0.0), (sr, cr, 0.0), (0.0, 0.0, 1.0))
    return _mul(ry, _mul(rx, rz))


def v360_view(yaw: float, pitch: float, turn: Matrix = NO_TURN) -> tuple[float, float, float]:
    """FV1: (yaw, pitch, roll) to give ffmpeg's v360 (output=flat) so that its picture is the
    view looking at (yaw, pitch) on a sphere turned by `turn`. yaw and roll in [-180, 180)."""
    m = _mul(turn, turn_matrix(yaw, pitch, 0.0))
    p = math.degrees(math.asin(max(-1.0, min(1.0, -m[1][2]))))
    if abs(m[1][2]) > 1.0 - 1e-12:               # straight up or down: yaw and roll are one turn
        return arc(0.0, math.degrees(math.atan2(-m[2][0], m[0][0]))), p, 0.0
    return (arc(0.0, math.degrees(math.atan2(m[0][2], m[2][2]))), p,
            arc(0.0, math.degrees(math.atan2(m[1][0], m[1][1]))))


def angles_to_fisheye(yaw: float, pitch: float, w: float, h: float, fov: float,
                      turn: Matrix = NO_TURN) -> tuple[float, float]:
    """FE1, FE2: (yaw, pitch) -> its place (u, v) in the side-by-side fisheye picture of w x h
    (continuous: the centre of pixel i is at i + 0.5), on a sphere turned by `turn`."""
    x, y, z = to_vec(yaw, pitch)
    x, y, z = _apply(turn, (x, -y, z))
    ew = w / 2
    r = math.hypot(x, y)
    k = math.acos(max(0.0, min(1.0, abs(z)))) / math.pi / (fov / 180.0) / (r if r > 0 else 1.0)
    u = (k * x + 0.5) * (ew - 1)
    v = (k * y + 0.5) * (h - 1)
    u = u + math.ceil(ew) if z >= 0 else ew - 1 - u
    return u + 0.5, v + 0.5


def fisheye_to_angles(u: float, v: float, w: float, h: float, fov: float, turn: Matrix = NO_TURN) -> tuple[float, float]:
    """The direction a place in the side-by-side fisheye picture shows (the inverse of
    angles_to_fisheye, FE1). Places beyond 90 degrees off a lens's axis - the overlap, which
    angles_to_fisheye never points at - are answered as that lens sees them."""
    ew = w / 2
    front = u >= math.ceil(ew)                               # the right half of the picture
    i = (u - 0.5 - math.ceil(ew)) if front else (ew - 1 - (u - 0.5))
    nx, ny = i / (ew - 1) - 0.5, (v - 0.5) / (h - 1) - 0.5
    rho = math.hypot(nx, ny)
    theta = rho * (fov / 180.0) * math.pi
    s = math.sin(theta) / rho if rho > 0 else 0.0
    vec = (s * nx, s * ny, math.cos(theta) if front else -math.cos(theta))
    x, y, z = _apply(tuple(zip(*turn)), vec)                  # the turn undone (its transpose)
    return from_vec(x, -y, z)


def _lookup(vx, vy, vz, w: int, h: int, fov: float):
    """angles_to_fisheye for arrays of directions (ffmpeg's vectors), as cv2.remap wants them:
    pixel INDICES (the centre of pixel i is i), float32."""
    import numpy as np
    ew = w / 2
    r = np.hypot(vx, vy)
    k = np.arccos(np.clip(np.abs(vz), 0.0, 1.0)) / math.pi / (fov / 180.0) / np.where(r > 0, r, 1.0)
    u = (k * vx + 0.5) * (ew - 1)
    v = (k * vy + 0.5) * (h - 1)
    u = np.where(vz >= 0, u + math.ceil(ew), ew - 1 - u)
    return np.ascontiguousarray(u, dtype=np.float32), np.ascontiguousarray(v, dtype=np.float32)


def fisheye_maps(view: View, w: int, h: int, fov: float, turn: Matrix = NO_TURN):
    """FM1: the lookup tables for cv2.remap that cut `view` straight out of a side-by-side fisheye
    picture of w x h: (map_x, map_y) float32 arrays of shape (view.h, view.w) in pixel indices.
    Computed exactly at every pixel (the table jumps from one circle to the other at the seam,
    so nothing is filled in between nodes)."""
    import numpy as np
    x = ((np.arange(view.w) + 0.5 - view.w / 2) / view.f)[None, :] + np.zeros((view.h, 1))
    y = ((np.arange(view.h) + 0.5 - view.h / 2) / view.f)[:, None] + np.zeros((1, view.w))     # down
    m = np.array(_mul(turn, turn_matrix(view.yaw, view.pitch, 0.0)))
    n = np.sqrt(x * x + y * y + 1.0)
    vx, vy, vz = ((m[i, 0] * x + m[i, 1] * y + m[i, 2]) / n for i in range(3))
    return _lookup(vx, vy, vz, w, h, fov)


def band_maps(W: int, top: float, bottom: float, w: int, h: int, fov: float, turn: Matrix = NO_TURN):
    """cv2.remap tables for a strip of the 360 picture read straight from the fisheye picture:
    W columns round the full turn (column 0 at yaw -180, as in an equirect picture) and the rows
    of a W x W/2 picture from `top` to `bottom` (fractions of its height, 0 = straight up)."""
    import numpy as np
    H = W // 2
    rows = np.arange(int(top * H), int(bottom * H))
    yaw = np.radians(((np.arange(W) + 0.5) / W - 0.5) * 360.0)[None, :] + np.zeros((rows.size, 1))
    pit = np.radians(90.0 - (rows + 0.5) / H * 180.0)[:, None] + np.zeros((1, W))
    x, y, z = np.cos(pit) * np.sin(yaw), -np.sin(pit), np.cos(pit) * np.cos(yaw)
    m = np.array(turn)
    vx, vy, vz = (m[i, 0] * x + m[i, 1] * y + m[i, 2] * z for i in range(3))
    return _lookup(vx, vy, vz, w, h, fov)
