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
