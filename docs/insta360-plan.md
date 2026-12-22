# Insta360 X-series (.insv / .lrv) intake and 360° speaker tracking: plan

Status: **implemented** on branch `worktree-insta360-intake` (2026-12-20), and checked against a
real card the same day; reworked on `worktree-insta360-lazy-stitch` (2026-12-21) so that nothing is stitched up front. Where the real files disagreed with this plan, the plan below was left
as written and the difference is listed in "What the real shoot changed".

**2026-12-21: the full stitch is gone.** Everything below that speaks of a stitched `normalized.mp4`
/ `analysis.mp4`, of `insta360.max_width` / `insta360.analysis`, or of the proxy as the place faces
are looked for describes the first version and is kept as history. What the code does now is the
section "Stitch only what becomes a reel" (after the results on the three excerpts).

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

## Facts measured on a real card (2026-12-20, shoot of 2026-12-14, handheld, three people)

| What | Measured |
|---|---|
| Masters | **two files** per recording: `VID_20261214_211526_00_079.insv` and `..._10_079.insv`, each ONE h264 stream of 2880x2880 (one fisheye circle filling the square), 30000/1001 fps, + stereo AAC 48 kHz in both. Layout `two_files`. |
| Proxy | `LRV_20261214_211526_11_079.lrv` (lens/proxy digits **11**, not 01): 1024x512, both circles **side by side**, `_00_` lens on the left. Layout `sbs`. Same length as the masters, offset 0. So: group by (date, time, seq), never by the lens digits. |
| Lens order | ffmpeg's `v360` puts the RIGHT circle (`_10_`) in the middle of the equirect picture (yaw 0) and the left one (`_00_`) at its edges (yaw 180); the masters stacked `_00_`,`_10_` and the proxy agree, so the default (`swap_lenses: false`) is right for both. |
| Fisheye angle | **195 degrees** across the 2880 square lines the seam up (mean grey-level step across the seam over six frames: 9.0 at 191, 6.0 at 193, 3.9 at 194.5-195, 6.0 at 196, 6.7 at 197). Default changed from 193 to 195. Things nearer than ~1 m to the seam (the hand) never line up: the lenses are 3 cm apart. |
| Sound | plain stereo, and the two channels are **identical** (dual mono): no direction can be read from it. The 4-channel branch is kept (it was cheap) but has not met a real file. |
| LRV without masters | `LRV_..._078.lrv`: the same 1024x512 side-by-side proxy; its two .insv were too big to download. A real "LRV only" 360 recording. |
| Single-lens recordings | `LRV_..._080 ... 083.lrv`: 640x360, flat 16:9, 15000/1001 fps. The same kind of name, NOT 360 footage. |
| Faces | camera held at chest height: faces sit 10-18 degrees above the horizon, 10 degrees wide across the room (53 px at the 1920 analysis size, 28 px on the 1024 proxy), 22 degrees for the person holding the camera. |

## What the real shoot changed

- `classify_layout` has a fourth answer, **`flat`** (one stream that is neither 2:1 nor square): a
  single-lens recording goes down the ordinary pipeline (no projection), with the low-quality
  warning when only its .lrv is there. The Inbox badge says `Insta360 · ...` instead of
  `360° · ...`, because the names do not tell whether a recording is 360.
- **Faces are not looked for on the real proxy.** 1024 pixels round the whole sphere is under 3
  pixels a degree. Setting `insta360.analysis`: `auto` (default) uses the .lrv only when it is at
  least 1920 wide as a 360 picture, otherwise a 1920x960 copy of the master that the stitch writes
  in the same pass (no extra decode); `proxy` / `master` force either.
- A face cut by the side of one of the six views was found twice (a half face, wrong centre and
  size) and became a second "person" that split the real person's track. Faces touching the side
  of a view are dropped (the next view has them whole); views are 640x800 at pitch 0 (51 degrees up
  and down) instead of 640x640 at pitch -10.
- Mouth patches on 360 footage: placed per person from the detector's mouth corners (the fixed
  "80% down the box" is beard and chin from a low camera), compared by pattern (brightness and
  contrast evened out: a dark beard in a dim room), and not measured at all while the face is in
  profile (the patch is half moving background). A face in profile is still in shot for cuts.
- Handheld: `link_tracks(wrap=True)` keeps every identity while the whole sphere turns slowly
  (property test, up to 18 degrees a second); the three real people are three tracks over the
  excerpt. A second excerpt showed what that misses - the hand swinging the camera 100 degrees
  in a second: see "Who is who" below.

## Result with mouths alone (40 s of shoot 079 from 2:00, WhisperX on CPU) - not good enough

Ingest, stitch, face tracking and the 9:16 render worked; **who is talking was only half right.**
The camera holder's voice was linked to his face; the presenter's voice went to the silent
bystander: the presenter talks facing the whiteboard, so his mouth is not seen moving, and the
one-face-per-voice match gave his voice to the remaining face.

## Body motion, confident links, wide shots (2026-12-21) - what replaced it

Decided by the user: (a) body / gesture motion as evidence for people whose mouth cannot be seen,
(c) a wide shot whenever the talker cannot be named with confidence; never show a person who is not
talking. 360 path only - flat footage is byte-identical (tests/test_reframe_flat_unchanged.py:
tracks, cuts and logs equal to what the code before any Insta360 work answered; the whole flat step
also gave the same crop_track.json and the same decoded video on two clips, old code against new).

| Piece | What it does | Where, invariants |
|---|---|---|
| Camera turning | how far the whole picture turned between two samples, from the horizon as a ring of 720 columns | `sphere.turn_between` TB1-TB3 |
| Who is who | a face keeps its id while it keeps its place in the picture (the holder) OR in the room (everybody else); fresh tracks first; distances even in yaw and pitch; "faces" under 4 degrees dropped | `speaker.link_tracks(also=)` LT6, `reframe.people_360` |
| Body activity | change of a 48x64 patch hung on the face (3 face widths wide, 0.6 face heights above the face centre to 4 below, never below pitch -55 = the grip), at the best of +-2 px offsets | `reframe.body_box` BB1, `patch_change` PC1-PC3 |
| Gates | nothing is measured in a sample where the camera turned > 3 degrees or the person moved > 3 degrees (in the room and in the picture) | `reframe._evidence_360` |
| Normalising | each person against their own silence, as for mouths, with a floor of 0.3 under the spread (two frozen people are both nobody) | `speaker.normalize_by_silence(floor=)` NS5 |
| Mix | per sentence: (0.25 x mouth + body) / 1.25 where the mouth was measurable for at least half the sentence, otherwise the body alone; people seen for under half a sentence are not weighed | `speaker.combine_evidence` CE1-CE4 |
| Confidence | a voice is linked to its best face only if that score is > 0 and leads the second best by 0.25 | `speaker.confident_links` WV1, WV2, WV4 |
| Wide shot | unlinked voice: its two likeliest faces; unknown voice (sentence >= 1 s) or a linked person out of sight: everybody seen. Centred on their circular mean, opened just far enough, capped at `insta360.wide_vfov` (110); if the cap cannot hold them the least likely is dropped, one person alone is shown at the cap | `sphere.wide_view` WV3, WV5, WV6, `wide_shots` WV7 |
| Track / render | every sample carries `vfov`; a wide sample has `speaker: null, wide: [people]`; position and field of view are interpolated inside a shot and cut where speaker or wide changes | `speaker.zoom_at` ZA1-ZA3, `reframe.shot_key` |

### How the constants were chosen (three excerpts, six voice-to-face links, hand-checked)

Truth from face close-ups of every sentence: 2:00 presenter + camera holder talk, bystander silent;
5:00 presenter, then the bystander walks to the whiteboard and takes over (camera swung through
100 degrees, people walking); 10:00 the presenter now HOLDS the camera, the former bystander
explains at the whiteboard in profile.

- Mouths alone: 1 of 6 links right. Body alone (no gates): 4 of 6. "Mouth where measurable, else
  body": 3 of 6 - a listener who laughs out-moves a talking mouth 35 pixels wide.
- Mouth weight, with both gates anywhere in 2-4 degrees (six settings): weight 0 and 0.25: 6 of 6
  in all six; 0.5 and 1.0: 5 of 6 in all six. Chosen 0.25 (the mouth stays the tie-breaker when
  bodies are still, as on a couch).
- Gates: without them, or at 5-6 degrees, one or two links went to a listener. Chosen 3 and 3.
- Margin: over the whole sweep with mouth weight <= 0.25, every WRONG best face led by at most
  0.23; with the chosen settings the six right ones lead by 0.51-1.02. Chosen 0.25.
- This is one shoot, one room, three men. The numbers are measured, not proven.
- How firm the links are: with sentence times instead of word times as the silence mask, or a
  wider pad, the 2:00 and 10:00 links do not change; at 5:00 the second speaker's link (+0.18)
  falls under 0 and his sentences go wide. Stitched at 2880 instead of 5760 wide, the presenter's
  lead at 2:00 shrinks from +0.68/+0.17 to +0.41/+0.31 - under the margin, so his sentences are
  shown wide, centred on him (tests/test_insta360_real.py runs exactly this). In no variant did a
  voice get the wrong face: when the evidence thins out, the answer becomes "wide", not "him".

### Result on the three excerpts (same settings; frames looked at at every cut and mid-shot)

| Excerpt | Voice -> face (score, next best) | Shots | Wrong |
|---|---|---|---|
| 2:00 | presenter +0.68 (bystander +0.17); holder +0.85 (-0.17) - both right | presenter / holder close on their sentences; one wide (6.8-10.8 s, unknown voice) on the holder at 110 | bystander never shown. The wide is on the holder alone: the three stand 70-90 degrees apart, no pair fits a 9:16 picture |
| 5:00 | presenter +1.36 (holder +0.35); bystander-turned-speaker +0.18 (-0.35) - both right | presenter close 1.5-8.0 and 11.7-17.5; second speaker close from 19.7; three wides | **0.0-1.3 s: wide on the holder while the presenter finishes a sentence** (voice unknown: the excerpt starts mid-sentence). 8.2-11.5 wide on the holder, probably the one talking (not certain). 17.7-19.5 wide on the man walking past the seam (he is the one talking; the stitch seam and the hand show) |
| 10:00 | presenter (now holding the camera) +0.55 (-0.01); explainer at the whiteboard, in profile, +0.53 (+0.01) - both right | holder close 0-1.8, explainer close 2.0-30.2 (found by body motion: his mouth was measurable in 3% of samples), holder close from 30.3 | none seen |

## Stitch only what becomes a reel (2026-12-21)

A real "Run all" on shoot 079 (12.4 minutes, two 2880x2880 lenses) showed what the first version
cost: Ingest stitched the whole recording to a 5760x2880 x264 video plus a 1920x960 copy - about
28 minutes at ~1870% CPU on 20 cores, ~9 GB of memory, heading for ~21 GB on disk - before
Transcribe could even start. A 9:16 view shows about a seventh of the sphere, and Find Clips keeps
a few minutes of a long recording. Decided by the user: skip the full stitch; pixels of the sphere
are computed after Find Clips, only for the time ranges that become reels.

### What each step does now (360 path only; flat footage byte-identical, golden tests unchanged)

| Step | 360 footage |
|---|---|
| Ingest | moves the group (crash-safe, as before), classifies the layout, writes `sound.m4a` (stereo AAC; all Transcribe and Find Clips need), ONE stitched still `equirect.jpg` (lens order / seam check) and `probe.json`: `projection: "dfisheye"`, `layout`, `lenses`, `fisheye`, `rate` (exact, e.g. `[30000, 1001]`), `frames`, `pieces` (`[[0, frames]]` = the whole recording), `duration`. No video is written. |
| Transcribe | reads `sound.m4a` (`media.sound_file`: `normalized.mp4` when there is one). |
| Find Clips | unchanged. A child (`clips.make_child`, also the hand-made ones from the GUI list) is NOT a video: the recording's files are hard-linked into its `source/` (same disk: no copy; when the disk cannot link, `insta360.dir` names the recording's folder instead) and `project.json` gets `insta360.pieces` - the clip's time ranges as frame ranges `[fs, fe)` on the camera's own grid (29.97, not 30). The transcript is re-timed with `remap_segments` as before, with the camera's rate. |
| Ingest of a child | nothing to move; cuts the clip's sound for its pieces (no picture decoded), one still, `probe.json` with the pieces. |
| Reframe | the only place pixels of the sphere are computed, for the clip's pieces only, read one piece at a time: (1) every 5th frame, each lens shrunk to 1440x1440 in ffmpeg right after decoding, piped as raw frames; the six face views, the per-face views, the body patches and the horizon ring are cut STRAIGHT out of the two fisheye pictures (`sphere.fisheye_maps`, no stitched picture in between); voices from the clip's `sound.m4a`; the tracker (body motion, confident links, wide shots) is untouched. (2) ffmpeg renders 1080x1920 from the same files in one resampling: accurate seek per piece -> `hstack` -> `fps` -> `v360=input=dfisheye:output=flat` (cubic) steered by a `sendcmd` script per piece (`view-NN.cmd`) -> raw frames piped into one x264 encoder with the sound. `crop_track.json` is as before (editable, lockable; `t` = seconds into the clip). |

A short recording that is not split is one clip = the whole recording (`pieces: [[0, frames]]`).

### The math (pure, property-tested)

| Piece | Where, invariants |
|---|---|
| Lens model = ffmpeg's `v360` `dfisheye` (equidistant; right circle forward, left backward and mirrored; hard seam at 90 degrees), checked against the filter itself to 0.1 px | `sphere.angles_to_fisheye` / `fisheye_to_angles` FE1, FE2; `tests/test_sphere_fisheye.py` |
| Direct view = old stitch-then-view: same fisheye pixel for every view pixel (pure: 0.001 px for any stitched size; with real ffmpeg + OpenCV doing the old way: 0.25 px, the old way's own interpolation error) | FE3, `fisheye_maps` FM1 |
| Stitch settings yaw / pitch / roll as one rotation, and the Euler angles `v360` must be told for a view on a turned sphere | `turn_matrix`, `v360_view` FV1 |
| Pieces: clip frame <-> master frame, clip time <-> master time (exact fractions), monotonic, round trip | `reel360.to_master` / `to_clip` / `master_time` / `clip_time` PT1-PT3 |
| Frame-exact reading: each seek holds exactly its piece's frames with half a frame to spare (on real 29.97 files: frame for frame equal to the whole file at `to_master`) | `reel360.seeks` PT4; `tests/test_insta360_real.py` |
| Samples per piece when each piece is read on its own; the pieces' shares of the reel's 30 fps frames (no gap, no drift against the sound) | `sample_phases` SM1, `out_plan` OP1 |
| View schedule: the view in force is within 0.05 degrees of the camera path at every frame and set exactly AT the frame of a cut; only changed options are sent; per-piece scripts replay to the whole | `held` CS1-CS2, `commands` CS3, `sendcmd` CS4, `piece_changes` CS5; frame-exact against real ffmpeg in `tests/test_sphere_fisheye.py` |

`v360` commands: `reset_rot=1` makes yaw / pitch / roll commands absolute (the default adds them up).
Each command makes v360 rebuild its table (~15 ms at 1080x1920, cubic), so only what changed is sent.

### ffmpeg or Python for the render - measured (10 s of shoot 079 at 2:00, 20 cores)

| | view stands still | view moves every frame |
|---|---|---|
| (a) ffmpeg: seek -> hstack -> v360 flat -> x264 | 4.9 s | 9.5 s (one option changes) / 13.1 s (two) |
| (b) Python: frames piped as yuv420p (25 MB each), `cv2.remap` with `fisheye_maps`, piped to x264 | 5.3 s | 34.7 s (31 s of it the exact lookup tables, 0.1 s each) |

Chosen: (a). (b) would need coarse, seam-aware tables to keep up, for no gain.

Decoding and encoding arguments are one helper each (`reel360.decode_args`, `encode_args`), and
both ask `app/gpu.py`: the camera's two lenses are decoded by the graphics card (NVDEC) and the
reel is encoded by it (NVENC) - see "GPU first" below. The projection (`v360`) stays on the CPU.

### Measured on shoot 079 (2026-12-21, REELSTUDIO_HOME in a scratch folder, CPU only - before "GPU first")

| | before (full stitch) | now |
|---|---|---|
| Ingest, 12.4 min recording: wall | ~28 min (seen in the real run); the stitch alone measured here at 1.98 s per second of footage = 24.5 min | **10.2 s** |
| ... CPU | ~1870% (measured here: 1659% average, 1948% peak) | 110% average, 185% peak |
| ... memory (process tree) | ~9 GB (measured here: 8.4 GB) | 0.6 GB |
| ... disk written | ~21 GB (measured here: 22.5 MB per second of footage = 16.7 GB without the small copy) | 18 MB (sound 17.8 MB, still 0.16 MB) |
| Transcribe (WhisperX on the GPU) / Find Clips (gemma-4, 10 sweeps) | same | 22 s / 126 s |
| Making 3 clips (48 / 58 / 71 s; 5 / 5 / 8 pieces) | cut + x264 at 5760x2880, ~1.5 GB each | < 1 s, 0 bytes (hard links) |
| Ingest of the 71 s clip | 145 s, 1544% CPU, 7.6 GB memory, 1.5 GB written | 3.1 s, 1.9 MB |
| Reframe of the 71 s clip (8 pieces): wall | 65.6 s | 64.6 s (faces 21 s, voices 5 s, render 37 s) |
| ... CPU / memory | 988% average, 1306% peak / 3.7 GB | 1254% average, 1796% peak / 4.2 GB |
| From "Run all" to the first reframed clip | ~28 min + 22 s + 126 s + clip cut + 145 s + 66 s = over 34 min | 10 s + 22 s + 126 s + 3 s + 65 s = **3.8 min** |

The old numbers for the clip were measured with the old code (7e02ff6) on the clip's own pieces
stitched the old way (140 s for 71 s of footage); the old clip cut (one more x264 pass at 5760x2880)
was not measured. Reading all 8 pieces in one ffmpeg (16 decoders open at once) took 87 s and
13.7 GB of memory - hence one piece at a time.

Quality, same clip, same camera path (the old code rendering the new `crop_track.json`, locked):
no shift between the pictures (0.02 px by phase correlation), brightness and contrast equal
(after `scale=out_range=tv`: the camera records full-range levels, and without that the reel came
out too contrasty), PSNR-Y 38.9 dB, SSIM-Y 0.976 - and the new picture is sharper (variance of the
Laplacian 2.2-2.3 times the old one's on four frames): one cubic resampling of the camera's
pixels instead of bilinear stitch -> x264 -> bilinear view.

### The tracker on the new path

- The three people of the 6 s excerpt are three steady tracks at yaw 45 / 128 / 201 (as before).
- 40 s from 2:00 (`tests/test_insta360_real.py`, the hand-checked voices): presenter +0.67
  (bystander +0.10), camera holder +0.77 (-0.10); one wide shot 6.8-10.8 s on the holder at 110
  degrees; the silent bystander never shown. The stitched version had +0.68 / +0.17 and +0.85 / -0.17
  and the same shots.
- The 71 s Find Clips clip ("Securing Your Home AI Network", 2:19-3:20 + 4:29-5:10 in 8 pieces):
  old and new code give the same track (cuts within 0.1 s, yaw within 1 degree). **Both are wrong
  for most of it:** the presenter talks at the whiteboard throughout, and the camera shows the
  silent bystander from 0-9.8 s and 11.5-68.2 s (the holder's two remarks are right). Seen in the
  samples: the presenter is one person id in the first piece and another from the second on (he
  moves between pieces; the bystander does not), and his voice scores +0.13 against the
  bystander's +1.25. Not caused by this rework and not fixed in it (the tracker was to stay as it
  is). Likely reasons, not yet tested: a clip cut down to one person's sentences has almost no
  silence to measure each person against (NS1-NS5 assume some) and no second voice to contrast
  with; and at every piece boundary the "sample right before" is seconds or minutes earlier
  (body change, camera turning and identity are all measured across the jump). The stronger fix is
  to link voices to faces on the RECORDING's timeline (which has silence and every voice) and
  hand each clip its links.

### What went with the stitch

- Settings `insta360.max_width` and `insta360.analysis` (ignored when present).
- The `.lrv` as the place faces are looked for, and with it the sound alignment of proxy and master
  (`best_offset` I3, `proxy_plan`, `analyse_on`): the proxy is moved along and only used when it
  is all there is. The real proxy (1024 wide) was never good enough to be used anyway.
- An old project (`projection: "equirect"`) says so when re-run from Reframe: re-run it from
  Ingest; an old clip of a stitched video must be made again from its recording.
- New to know: the `.insv` files must stay in the project until its reels are rendered (there is
  no stitched copy), stitch settings take effect on a re-run from Reframe, and a clip made by
  path reference (no hard links) needs its recording's project to stay where it is.

## GPU first (2026-12-21)

The user's rule: everything that can run on the graphics card does; when the card cannot, the CPU
does it and the step carries a visible warning; and ReelStudio is the background job - an
interactive use of the card (the local model answering somebody) always goes first. The four
rules, the settings and the priority drop-in are in the README ("GPU first"); the invariants
(EN, FB, VR, IW, HM) are in `app/gpu.py` and `app/llm.py`, tested in `tests/test_gpu.py`.

### What moved, on the 360 path

| Where | Before | Now |
|---|---|---|
| Ingest: the still of the first frame | CPU decode of both lenses | NVDEC |
| Reframe: ~6 frames a second of each piece, to look for faces | CPU decode (2 x 2880x2880 H.264) | NVDEC; the frames come back into memory for `v360` and the face finder |
| Reframe: faces on the six flat views of each sample | OpenCV YuNet on the CPU, one view after the other (24 ms a sample) | the same network run by PyTorch on the card, six views in one go (6 ms a sample); boxes within 0.2 px, the camera path within 0.04 deg, the same shots |
| Reframe: voices (pyannote embeddings) | GPU | GPU, with the CPU as a warned fallback |
| Reframe: the 9:16 view | CPU decode -> `v360` -> x264 fast CRF 17 | NVDEC -> `v360` (CPU) -> h264_nvenc p5 CQ 19 High |
| Render (melt) | x264 medium CRF 19 | h264_nvenc p5 CQ 21 High, the reframed video decoded by NVDEC (`MLT_AVFORMAT_HWACCEL=cuda`) |

Not moved: `v360` itself (no GPU version in ffmpeg; "kept on the card" variants with
`hwaccel_output_format cuda` + `hwdownload` ran out of the card's memory beside the model and gave
no speed), the lossless transparent overlay clips, sound.

### Choosing the NVENC settings (the lossless 9:16 view of a 61 s clip of shoot 079, and its reel)

| Reframe picture | time | file | SSIM | PSNR |
|---|---|---|---|---|
| x264 fast CRF 17 (before) | 11.9 s | 168 MB | 0.98680 | 46.20 |
| NVENC p5 CQ 17-20, as ffmpeg sets it up (Main, the card's 16 Mbit/s ceiling) | 4.8 s | 122 MB whatever the CQ | 0.9831-0.9832 | 45.77-45.82 |
| NVENC p5 High, ceiling lifted, CQ 18 | 6.1 s | 163 MB | 0.98696 | 47.25 |
| **NVENC p5 High, ceiling lifted, CQ 19** | 6.1 s | 143 MB | 0.98581 | 46.75 |
| NVENC p5 High, ceiling lifted, CQ 20 | 6.1 s | 127 MB | 0.98464 | 46.29 |
| ... CQ 20 with spatial AQ | 6.1 s | 140 MB | 0.98576 | 45.80 |
| ... CQ 20 at preset p7 | 8.6 s | 128 MB | 0.98464 | 46.29 |

| Reel picture (melt's output) | time | file | SSIM | PSNR |
|---|---|---|---|---|
| x264 medium CRF 19 (before) | 8.2 s | 64 MB | 0.99004 | 46.09 |
| **NVENC p5 High CQ 21** | 4.3 s | 71 MB | 0.99226 | 48.57 |
| NVENC p5 High CQ 22 | 4.3 s | 64 MB | 0.99147 | 48.00 |

Hence: High profile, the ceiling lifted (`-maxrate 100M`; without it the quality number did
nothing on a detailed picture), CQ = CRF + 2, preset p5, no spatial AQ (a bigger file with a
lower PSNR), not p7 (1.4 times the time for the same picture).

### Measured: CPU path against GPU path (one 61 s clip, 139.5-200.5 s of shoot 079, one piece; its 42 s reel)

| | CPU (`REELSTUDIO_GPU=off`) | GPU |
|---|---|---|
| Reframe, whole step: wall | 49.1 s | 42.2 s |
| ... CPU average / peak / CPU-seconds | 1533% / 1874% / 752 | 670% / 1267% / 283 |
| ... memory (process tree, peak) | 3.6 GB | 4.3 GB (PyTorch with CUDA) |
| ... card: load / decoder / encoder (average, peak) | 0 | 16%, 33% / 23%, 44% / 7%, 19% |
| Reframe, render alone (camera path locked): wall | 26.0 s | 22.7 s |
| ... CPU average / peak / CPU-seconds | 1656% / 1824% / 430 | 966% / 1294% / 219 |
| ... memory | 2.7 GB | 2.6 GB |
| ... card: decoder / encoder (average, peak) | 0 | 22%, 36% / 11%, 19% |
| ... picture against lossless: SSIM / PSNR / file | 0.98676 / 46.15 dB / 170 MB | 0.98579 / 46.74 dB / 145 MB |
| Render: wall | 16.9 s | 15.8 s |
| ... CPU average / peak / CPU-seconds | 1253% / 1731% / 212 | 272% / 602% / 43 |
| ... memory | 2.5 GB | 2.3 GB |
| ... card: decoder / encoder (average, peak) | 0 | 4%, 21% / 12%, 21% |
| ... picture against lossless: SSIM / PSNR / file | 0.99030 / 46.08 dB / 70 MB | 0.99196 / 48.24 dB / 75 MB |
| Both files | H.264 High, 1080x1920, yuv420p, 30 fps, faststart | the same |

Ingest of the whole 12.4 min recording: 9.5 s, 120% CPU, 0.8 GB. Transcribe: 16.2 s, 145% CPU,
4.4 GB, the card at 34% on average (WhisperX was on the card before, too). The whole clip, from
Ingest to "awaiting review" (all 15 steps, gemma-4 for the text and vision steps): 572 s, of
which Reframe 42 s and Render 17 s - the model steps are the rest.

What the numbers say: the wall time barely moves (the 360 projection is the slow part and it is
CPU work; in the render it is melt's compositing), but the CPU work halves in Reframe and falls
to a fifth in Render. A second run on a busier machine gave the same picture numbers and walls
a fifth longer on both sides.

### The card's memory (16 GB, gemma-4 loaded: about 1.5-1.6 GB free)

Per process, `nvidia-smi`: a program that touches the card 290 MB; a decoder for one 2880x2880
lens 596 MB with its program, both lenses in one ffmpeg 930 MB, with the encoder 988 MB; an
encoder for 1080x1920 404 MB, 4K 635 MB, 5760x2880 HEVC 949 MB; PyTorch with YuNet 400 MB looking
at one picture, 614 MB at six; melt with NVENC 404 MB, with NVDEC as well 1054 MB (it keeps
several decoders open). Opening an encoder needs about 550 MB more than it keeps (found by
filling the card to a chosen level). `gpu.vram_mb` adds these up, `gpu.make_room` compares with
what is free: a flat video's face search fits beside the model; a 360 Reframe (about 2.3 GB)
and the Render (about 1.5 GB) do not, so the model server is emptied for them - after waiting
for anybody it is answering - and `llamacpp.home_model` is loaded again right after the step
(4 s). Where the estimate is wrong the rule of the fallback holds: the CPU does it, with the
warning (seen once: melt's decoders with 1506 MB free).

## Where the current code stands (first version, history)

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

- **Voice -> face on real 360 footage**: right on the three excerpts checked (see above), on one
  shoot. Still open: a sentence in an unknown voice is shown wide on whoever moves most then, and
  when the people do not fit one picture that is one person - who can be a listener (seen once,
  1.3 s). A split picture (one half per candidate) would name nobody at any distance. An
  audio-visual active-speaker model on face crops from the full-size master remains the stronger
  tool; sound direction is not available (dual mono).
- A person who walks fast close to the camera gets a new id (seen once: one man, two tracks); a
  voice then finds whichever track was in sight for at least half of its sentences.
- Without voices (the voice model unavailable) 360 footage still follows mouths alone.
- Not seen on a real file: one .insv with both lenses (X4 / X5; `sbs` and `two_streams` are
  tested on synthetic files only), 4-channel sound, a proxy whose length differs from its master.
- ~~Stitching a 12 minute recording takes over 20 minutes~~ - gone: see "Stitch only what becomes
  a reel".
- **The talker on clips made of several pieces** (the usual Find Clips result): wrong on the one
  real clip checked, in the stitched version and now alike - see "The tracker on the new path".

- **Needs a real sample**: one short X-series clip (`.insv` + `.lrv`, ~20 s, two or three people
  talking) dropped in the Inbox. It settles the layout, lens order, fisheye FOV and audio channels,
  and is the ground truth for tracking among 3+ people.
- Uncalibrated stitch: the seam may be faintly visible; it lands at yaw 90°/270° (the lens edges), so
  aim the camera's lenses at the people, not the seam.
- No stabilisation (gyro data in `.insv` is not read). Tripod / table mount assumed.
- `MAX_SIM` 0.4 was tuned on 2 voices; recheck it with real 3+ person audio.
- Two people talking over each other: the camera stays with the sentence's voice (as today);
  a two-shot view is a possible later feature.
