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
