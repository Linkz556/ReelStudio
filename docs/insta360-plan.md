# Insta360 X-series (.insv / .lrv) intake and 360° speaker tracking: plan

Status: plan (written 2026-12-20), to be implemented on branch `worktree-insta360-intake`
(based on `feature/device-transfer`).

## Decisions (from the user, 2026-12-20)

| Question | Answer |
|---|---|
| Camera | Insta360 **X-series 360** (X3 / X4 / X5): `.insv` is dual-fisheye 360° footage |
| `.lrv` | **Proxy for analysis**: pair it with its `.insv`; analyse faces/voices on the small file, render from the full `.insv`. A lone `.lrv` is still accepted (low-quality warning) |
| Stitching | **ffmpeg `v360`, locally** (ffmpeg 8.0.1 on this machine has it). No Insta360 SDK, no manual Studio export |
| Audio | From the video file itself (camera mics). No external recorder |
| People | Often **more than 2 people** in shot, anywhere around the camera. The camera must follow whoever is TALKING, by voice (as since 2026-12-17), among N people |

## Facts the design rests on

- File naming (Insta360 manual): `[VID|LRV]_YYYYMMDD_HHMMSS_<lens><master|proxy>_<seq>.[insv|lrv]`.
  Lens digit 0 = rear lens, 1 = front/selfie lens; second digit 0 = master, 1 = proxy.
  e.g. `VID_20261220_143000_00_001.insv`, `LRV_20261220_143000_01_001.lrv`.
- **X4 / X4 Air / X5 / X6**: ONE `VID_..._00_...insv` holding BOTH lenses + one `LRV`.
  **X3**: TWO VID files (`_00_` and `_10_`), one per lens, + LRV.
- How the two lenses sit inside one file is **not documented**: either one stream with the
  two circles side by side (2:1), or two video streams. **Classify from `ffprobe`; do not assume.**
- `.lrv` is an ordinary H.264 MP4 at low resolution with the same timeline as the master (verify
  the duration; see I3).
- Renaming the files breaks pairing (and Insta360's own tools). **Keep the camera's names.**
- No real `.insv`/`.lrv` is on this machine yet. Everything must be testable on **synthetic**
  dual-fisheye files made with ffmpeg (see Tests), and the layout classifier must say clearly
  what it saw when it meets a layout it does not know.

## Where the current code stands

| Place | Today | Needs |
|---|---|---|
| `app/core.py:29` `VIDEO_EXT`, `app/transfer.py:20` | no `.insv` / `.lrv` | add both (keep the two sets equal: there is a test idea for that) |
| `server._inbox_videos` / `/api/run` / launcher `--process-inbox` | one file = one project | one **Insta360 group** (VID [+VID] [+LRV]) = one project; the group's other files are never queued on their own |
| `transfer.free_name` on upload | appends ` (2)` on a clash | must keep the Insta360 name parseable (insert the counter so it still pairs, or refuse with a clear message: pick one, document it) |
| `steps/ingest.py` | moves 1 file, transcodes to flat `normalized.mp4` | moves the whole group, stitches to **equirect** `normalized.mp4` (full-res) + `analysis.mp4` (from the LRV, low-res equirect), writes `projection: "equirect"` in `probe.json` and project state |
| `steps/reframe.py` `_detect` | YuNet on the flat frame | for equirect: YuNet on several **perspective views** around the sphere, faces as (yaw, pitch) |
| `speaker.link_tracks` | linear x distance | **wrap-aware** (yaw 359° and 1° are neighbours) |
| `speaker.match_voices` | brute-force `permutations`, explodes with 5+ faces | optimal assignment with `scipy.optimize.linear_sum_assignment` (scipy 1.17 is in `.venv`) |
| `speaker.camera_path` / `crop_at` | x, y in 0..1, linear | yaw on the **shortest arc**; never a 300° pan across 0°/360° |
| `reframe.run` render loop | crops a window | renders a **rectilinear 9:16 view** (yaw, pitch, fov) from the equirect with `cv2.remap` |
| `clips.make_child` (long-video split) | children cut from `normalized.mp4` | children inherit `projection: "equirect"` so their reframe is the 360 path too |

Everything after Reframe sees a normal 1080x1920 flat video and does not change.

## Design

### 1. `app/insta360.py`: pure: names, groups, layouts (no IO)

```
parse_name(name) -> InstaName | None
    kind VID|LRV, date, time, lens (0/1), proxy (0/1), seq (int), ext. None for anything else.
    Tolerates an upload counter (see U-rule chosen above).
group_files(names) -> list[Group]
    Group = key (date, time, seq) + masters (sorted by lens) + proxy (LRV or None).
classify_layout(streams) -> Layout
    from ffprobe stream dicts: "sbs" (one stream, w ≈ 2h), "two_streams" (two square-ish video
    streams), "two_files" (X3: one square stream per master file), or "unknown" -> clear error
    naming the sizes it saw.
```

Invariants (Hypothesis):
- **IN1** `parse_name(format_name(x)) == x` for every valid name; anything not matching the pattern gives `None` (never raises).
- **IN2** `group_files` puts every Insta360 name in exactly one group; non-Insta360 names in none.
- **IN3** a group's proxy is never a VID; a group with a VID never uses the LRV as its master.
- **IN4** grouping is order-independent (`group_files(shuffle(x))` gives the same groups).
- **IN5** `classify_layout` is total: any list of stream dicts gives a Layout or a `ValueError` with the sizes in the message.

### 2. Inbox, upload, queue

- `core.VIDEO_EXT` and `transfer.VIDEO_EXT` gain `.insv` and `.lrv`.
- New `core.inbox_entries()` (or in server): plain videos as today; Insta360 files collapse to
  one entry per group, named after the master (or the LRV for a proxy-only group). The GUI shows a
  small badge: `360° · VID+LRV`, `360° · 2 lenses+LRV`, `360° · LRV only (low quality)`.
- `Project.create` takes the entry; for a group it stores
  `insta360: {"masters": [...], "proxy": "...|null", "layout": null}` in project.json
  (`source_path` = first master, or the LRV when proxy-only).
- A group is only queued when it is complete enough: at least one master or one LRV, and (X3) both
  lens files if one `_10_` file is present. A half-uploaded file is already hidden (`.upload-*.part`).
- Upload endpoint: accepts `.insv` / `.lrv`, keeps the original name (see `free_name` row above).
  8K `.insv` files can be very large: keep the existing `transfer.max_upload_gb` setting, and
  mention it in the error.

### 3. Ingest for a group (`steps/ingest.py` + thin IO in `app/insta360_io.py`)

1. Move every file of the group into `source/` with the same `.part` crash-safety the step has today.
2. `ffprobe` the master(s) -> `classify_layout`. Log what it saw.
3. Build the dual-fisheye input:
   - `sbs`: use the stream as is.
   - `two_streams`: `[0:v:0][0:v:1]hstack`.
   - `two_files`: `[0:v][1:v]hstack` (X3).
   Lens order (which circle is "front") is a setting `insta360.swap_lenses` (default false),
   because we cannot verify it without a real file.
4. Stitch: `v360=input=dfisheye:output=equirect:ih_fov=F:iv_fov=F` with `F = insta360.fisheye_fov`
   (setting, default 193), plus `yaw/pitch/roll` offsets from settings (default 0). Output
   `normalized.mp4` at the master's native equirect size (2:1, e.g. 5760x2880 or 7680x3840; cap
   at `insta360.max_width`, default 7680), CFR `fps`, x264 CRF 16. **Full resolution matters**: a
   9:16 view of ~60° only uses 1/6 of the width.
5. Audio: X-series audio may be stereo or 4-channel (ambisonic). Pick by channel count: 4 ch ->
   take channel 0 (W, omnidirectional) duplicated to stereo; otherwise downmix to stereo 48 kHz as
   today. Log which.
6. `analysis.mp4`: the same stitch from the LRV (if present; otherwise a downscale of
   `normalized.mp4`) at 1920x960. Check its duration against the master (I3 below); if they differ
   by more than 0.5 s, align by audio cross-correlation, store `proxy_offset` in probe.json, and if
   that fails, fall back to a downscale of the master (log it, never fail the step).
7. `probe.json` gains `projection: "equirect"`, `layout`, `audio_channels_in`, `proxy_offset`.

Pure helpers + invariants:
- **I1** `stitch_filter(layout, fov, yaw, pitch, roll, swap)` returns a filter string; for every layout the
  output is labelled `[v]` and contains exactly one `v360`.
- **I2** `equirect_size(w_in, h_in, cap)` -> (W, H) with W = 2H, both even, W <= cap.
- **I3** `best_offset(a, b, max_lag)` (audio cross-correlation) recovers a known shift of a signal
  within 1 sample at 16 kHz, and returns 0 for identical signals.

### 4. Speaker tracking on the sphere (`app/sphere.py`, pure math)

Coordinates: yaw ∈ [0, 360) degrees (0 = equirect centre column, increasing right), pitch ∈
[-90, 90] (up positive). Equirect pixel (u, v) <-> (yaw, pitch) <-> unit vector.

Detection (`reframe._detect_360`, IO):
- Read `analysis.mp4` (fast), ~6 samples/s as today.
- For each sample render **K = 6 perspective views** (yaw 0, 60, ... 300; pitch -10; 90° hfov,
  640x640) with `cv2.remap` using maps precomputed ONCE per view (`sphere.view_maps`).
- YuNet in each view; each face centre -> (yaw, pitch) via the view's inverse projection; face size
  as angular width. Mouth/upper patches cut from the **perspective view** (undistorted), exactly
  like `_patch` today.
- Merge duplicates seen in two overlapping views: same person if angular distance < half the
  smaller face's angular width; keep the one nearer its view's centre (`sphere.merge_detections`).
- Emit samples in the same shape as today, with `x = yaw/360`, `y = (90 - pitch)/180`, plus
  `yaw`, `pitch`, `ang_w`, so `_follow_speaker` and the audit trail keep working.

Changes to `app/speaker.py` (all backwards compatible: flat footage behaves exactly as today):
- `link_tracks(frames, max_jump, wrap=False)`: when `wrap=True`, x distance is circular
  (`min(|dx|, 1-|dx|)`).
- `match_voices`: replace the permutation search with `linear_sum_assignment` on a
  (voices x (people + voices)) matrix: real pairs cost `-score` (only positive scores allowed),
  the extra "no face" columns cost 0. Keep MV1–MV5 and the deterministic tie-break.
- `camera_path(..., wrap=False)` and `crop_at(..., wrap=False)`: when `wrap`, smoothing and
  interpolation of x go the **shortest way around** and the result is taken mod 1.
- `voices.py`: no algorithm change; `MAX_SIM` 0.4 was measured on 2 people. Log the per-pair
  similarities when there are more than 2 voices so it can be re-checked on real group footage.
  Voices are computed from `normalized.mp4`'s audio (same as the analysis timeline after the
  offset).

Rendering (`reframe.run`, equirect branch):
- Source: `normalized.mp4` (full-res equirect). Per output frame: (yaw, pitch) from `crop_at(wrap=True)`,
  pitch from y, then `sphere.perspective_maps(yaw, pitch, vfov=V, out=(1080,1920))` -> `cv2.remap`
  (INTER_LINEAR, `BORDER_WRAP` horizontally). Default vertical FOV `insta360.view_vfov` = 80°
  (setting). Headroom: aim pitch so the face sits 36% down the frame (same `HEADROOM`).
- Speed: maps only depend on (yaw, pitch); cache the last map and reuse it when the camera moved
  less than 0.05°. Compute maps on the GPU with torch if available (`grid_sample`), else numpy.
- `crop_track.json` keeps x/y (editable as today) and adds `projection`, `yaw`, `pitch`, `vfov`
  per sample; `locked: true` is honoured exactly as today.

Invariants (`tests/test_sphere.py`, Hypothesis):
- **SP1** equirect pixel -> (yaw, pitch) -> pixel round trip within 1e-6 px (away from the poles).
- **SP2** the centre pixel of a perspective view at (yaw0, pitch0) maps to (yaw0, pitch0).
- **SP3** perspective -> sphere -> same perspective round trip within 1e-6 px for points inside the view.
- **SP4** `merge_detections` is idempotent, never merges two faces further apart than the threshold,
  and its output count is <= input count.
- **SP5** rotation invariance: adding the same yaw offset to every face (mod 360) gives the same
  person tracks (`link_tracks(wrap=True)`) and the same speaker choice, and a camera path shifted by
  that offset.
- **SP6** shortest arc: within one speaker, consecutive camera yaws differ by at most
  `|Δ| * smooth` along the short way, never > 180°.
- **MV-H** `match_voices` (Hungarian) equals the old brute-force answer on every random
  case with <= 4 voices and <= 5 people (keep the old implementation in the test as the oracle).

### 5. GUI

- Inbox list: the group badge (section 2). Upload picker accepts `.insv,.lrv`.
- Ingest step panel: layout seen, fisheye FOV used, audio channels, proxy offset, and a still of
  the equirect (`ctx.artifact`) so a wrong lens order / FOV is visible at a glance.
- Reframe panel: unchanged (people/voices/cuts are already in the audit trail), plus the number of
  people seen around the sphere.
- Settings: `insta360.{fisheye_fov, swap_lenses, yaw, pitch, roll, view_vfov, max_width}` with the
  defaults above (`config/settings.json`, documented in README).

### 6. Doctor / README

- `doctor.py`: check that `ffmpeg -filters` lists `v360`.
- README: "Insta360 footage": drop the `.insv` with its `.lrv` straight from the SD card, keep the names.

## Tests

1. Pure: `tests/test_insta360.py` (IN1–IN5, I1–I3), `tests/test_sphere.py` (SP1–SP6),
   `tests/test_speaker.py` additions (MV-H, wrap variants of link_tracks / camera_path / crop_at;
   all existing tests must still pass unchanged, which is the proof that flat footage is untouched).
2. Synthetic fixtures (`tests/fakes.py` or a script in `samples/`): from
   `samples/clip-ollama-vs-llamacpp.mp4` build an equirect frame with the talker placed at yaw 200°
   (crossing the seam is the hard case: also one at ~355°), convert with
   `v360=input=equirect:output=dfisheye` to (a) one side-by-side stream, (b) two streams in one
   file, (c) two files; name them `VID_20261220_120000_00_001.insv` (+ `_10_` for X3) and make a
   640-wide `LRV_..._01_001.lrv`. Assert: grouping, layout classification, ingest output is 2:1
   equirect, and the reframe camera yaw stays within ±15° of the talker.
3. Group / N-people: a synthetic 3-face scene is hard to fake convincingly; the property tests (MV-H,
   SP5) cover the logic. **Real-footage check is required before calling it done**: see Open items.
4. Full suite: `.venv/bin/python -m pytest -q` green; existing e2e (`test_pipeline_e2e.py`) unchanged.

## Order of work (each step its own commit)

1. `insta360.py` + tests (names, groups, layouts).
2. Extensions, inbox grouping, `/api/run`, launcher, upload naming + tests.
3. `sphere.py` + tests.
4. `speaker.py` changes (Hungarian, wrap) + tests.
5. Ingest group handling + stitching + LRV analysis proxy + audio, with the synthetic fixtures.
6. Reframe 360 branch (detection on views, render via remap) + synthetic e2e.
7. `clips.make_child` projection inheritance, settings, GUI badge/panels, doctor, README.

## Open items / risks

- **Needs a real sample**: one short X-series clip (`.insv` + `.lrv`, ~20 s, two or three people
  talking) dropped in the Inbox. It settles the layout, lens order, fisheye FOV and audio channels,
  and is the ground truth for tracking among 3+ people.
- Uncalibrated stitch: the seam may be faintly visible; it lands at yaw 90°/270° (the lens edges), so
  aim the camera's lenses at the people, not the seam.
- No stabilisation (gyro data in `.insv` is not read). Tripod / table mount assumed.
- `MAX_SIM` 0.4 was tuned on 2 voices; recheck it with real 3+ person audio.
- Two people talking over each other: the camera stays with the sentence's voice (as today);
  a two-shot view is a possible later feature.
