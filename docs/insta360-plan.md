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

> Later the same day the rows "Gates" to "Confidence" of this table, and how the constants were
> chosen below, were replaced: who talks is now asked of the whole recording, each person scored
> against themselves. See "Recording-level links". Camera turning, who is who (now with tracks
> that end), the body patch, the wide shot and the track / render rows still stand.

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
| Reframe | the only place pixels of the sphere are computed: (1) every 5th frame, each lens shrunk to 1440x1440 in ffmpeg right after decoding, piped as raw frames; the six face views, the per-face views, the body patches and the horizon ring are cut STRAIGHT out of the two fisheye pictures (`sphere.fisheye_maps`, no stitched picture in between); of the whole RECORDING, once, by the first clip made from it, kept in the recording's `tracker360/`; voices from the recording's `sound.m4a`; who talks is decided there and handed to each clip (see "Recording-level links"). (2) ffmpeg renders 1080x1920 from the same files in one resampling: accurate seek per piece -> `hstack` -> `fps` -> `v360=input=dfisheye:output=flat` (cubic) steered by a `sendcmd` script per piece (`view-NN.cmd`) -> raw frames piped into one x264 encoder with the sound. `crop_track.json` is as before (editable, lockable; `t` = seconds into the clip). |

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

First version (same tracker as on the stitched video, fed from the fisheye pictures): the three
people of the 6 s excerpt were three steady tracks at yaw 45 / 128 / 201 and the 40 s excerpt
from 2:00 came out as before - but the real 71 s Find Clips clip ("Securing Your Home AI
Network", 2:19-3:20 + 4:29-5:10 in 8 pieces) showed the SILENT BYSTANDER from 0-9.8 s and
11.5-68.2 s while the presenter talked at the whiteboard. The stitched version did the same.
That is fixed by the next section; what the tracker does now:

- Faces, body patches, the horizon ring and the camera's turning are read as before, ~6 frames a
  second, straight from the two fisheye pictures - but of the whole RECORDING, once, as a stream:
  no picture is kept, only where each face is, who it is and how much its mouth and its body
  changed since the sample before (`reframe._Watch`, `_detect_360`).
- A clip never looks at pictures for the tracker any more. It is handed the recording's samples
  inside its pieces and the recording's answer for each of its sentences (`reframe.clip_of`), and
  frames every piece by itself (`reframe.follow_360`).

## Recording-level links (2026-12-21)

**The bug.** A reel is a handful of pieces of a long recording. The 71 s clip above is 15
sentences, 13 of them one man's, in 8 pieces from two minutes that lie a minute apart. Asked of
the clip, "whose voice is this?" has nothing to go by: no silence to measure anybody against
(the scores were normalised by silence), no second voice to contrast with, and at every piece
boundary the "sample right before" was seconds or minutes earlier - body change, camera turning
and identity were all measured across the jump.

**Measured before anything was built** (whole recording read once for research: 4,446 samples;
truth made by hand - who is the presenter / the bystander / the camera holder at every moment,
read off a yaw-over-time plot and checked on face crops; the three men swap roles twice in the
12 minutes; 127 of 206 sentences have a known voice, 565 s):

| Question | Answer |
|---|---|
| Is it only the piece boundaries? | No. The old rule on every continuous 40 s stretch of the recording (voices from the whole recording): 39 voice links right, **15 wrong**, 21 unlinked. The evidence itself was unreliable. |
| The old mouth measure (patch change minus 0.8 x upper-face change) | talking vs not talking, same person: 0.5 of the pairs in the right order - a coin. Taking the upper face's change off removes the signal with the noise. |
| A registered mouth measure (lay the two face pictures on each other first, mouth change as a RATIO of what is left in the upper face; frontal faces only) | 0.68-0.86 in the right order. In 0-316 s the presenter's voice against the three people: presenter +0.54, bystander +0.09, holder -0.62. |
| Body patch change | says something for the person at the whiteboard, little otherwise: true talkers scored -0.39 .. +0.42 against themselves, others -0.55 .. +0.18. |
| Comparing people with each other (the old VS3 / margin between the best two faces) | leaks with three people: whoever is busiest wins whatever the voice. Each person against THEMSELVES (this voice heard / not heard) does not. |
| Never-ending tracks over 12 minutes | 50 ids, several people in one id (they change places). Ending a track when the person is unseen for 6 samples (1 s): 173 tracks, 22 long ones, 15 faces of a second person in total. |
| Clothes, face recognition | all three wear the same dark shirt; there is no face-recognition model on the machine. Identity stays "who stands where while in sight". |

**What is built** (360 path only; flat footage byte-identical, golden tests unchanged):

| Piece | What it does | Where, invariants |
|---|---|---|
| Tracks that end | a face never continues a track unseen for more than 6 samples, and no track crosses a jump in the footage (a new piece) | `speaker.link_tracks(expire=, fresh=)` LT7, LT8; `speaker.Linker` (the same, one sample at a time) |
| Mouth | the face's own 96x96 picture (evened, blurred); mouth window by the detector's mouth corners; change of the mouth window at its best offset (+-2 px) divided by (change of the upper face at its best offset (+-4 px) + 1). Only when both samples are frontal (eyes >= 0.33 of the face width), the camera turned <= 3 degrees and the person moved <= 3 degrees | `reframe.face_boxes` FB1, `mouth_change` MC1-MC2, `_Watch` |
| Body | as before (`body_box`, `patch_change`), same gates | `reframe._Watch` |
| What is heard | per sample: the voice of the sentence it lies in, "unknown voice" (not used either way), or silence | `links360.sample_states` ST1-ST3 |
| Score | per (voice, track): (mean while the voice is heard - mean of the track's other measured samples) / spread of both. Needs 18 samples on either side and the voice's samples from 3 sentences (3+ samples each). Mouth score if there is one, else body score | `speaker.contrast_scores` CS1-CS4, `links360.links` |
| A sentence gets a face | the best-scoring person in the picture (seen in >= half of the sentence's samples) when: score >= 0.35; this voice is that person's own best; everybody else in the picture trails by >= 0.3 or - having no score for this voice - clearly answers to another. Somebody nothing is known about could be the one: no face | `speaker.sentence_links` SL1-SL5, `own_voices` |
| Otherwise wide | the people in the picture who may be the one, likeliest first, at most 3: not whose MOUTH answers to another voice, not whose mouth was watched and stayed still for this one (mouth score < 0.05); a body never rules anybody out. Nobody left: everybody in the picture | `speaker.wide_people` WP1-WP3, `links360.links` LK1-LK4, then `sphere.wide_view` as before |
| Kept in the recording | `tracker360/faces.json` (0.5 MB for 12 minutes) and `links.json` in the RECORDING's project folder, each with a fingerprint of what it was made from (files, pieces, settings, constants / samples, transcript, rule); a second reel of the same recording, and a hand-made clip, read them | `reframe.seen_360`, `answer_360`, `links360.keep / read_kept` |
| The clip | the recording's samples whose frame lies inside its pieces, on the clip's timeline, the first sample of each piece put at the piece's first frame; the recording's answer per sentence (`src_id`) | `links360.clip_samples` CL1-CL4, `reframe.clip_of` |
| Every piece by itself | who is shown, the camera path and the wide shots are worked out per piece; track samples carry `piece`, and the picture cuts wherever speaker, wide or piece changes. Before a piece's first usable sentence: the first talker if in sight, else wide | `reframe.follow_360` |
| Not a clip | a project with no recording behind it (or whose recording's project, transcript or sound is gone - the log says which) is its own recording: same code, its own pieces, kept in its Reframe folder | `reframe._recording_of` |

Invariants the task asked for, and where they are tested (Hypothesis, `tests/test_links360.py`,
`tests/test_speaker.py`): no id on both sides of a piece boundary and a piece tracked as if the
footage before it had never been (LT8); each piece of a clip gives the very same track alone as
inside the clip; a clip's samples and answers are a restriction of the recording's (CL1, SL4,
LK3); a clip that is the whole recording gets all of its samples in order; adding a piece - of
pure silence too - changes no answer and no sample of the other pieces.

### How the constants were chosen

Sentence-seconds over the 565 s with a known voice, against the hand truth; "wrong" = a face
that is not the talker's.

| Setting | right / wrong / wide |
|---|---|
| **track ends after 6 samples, score >= 0.35, margin 0.3, 18 samples, 3 sentences** (built) | **339 / 0 / 226** |
| the same, tracks ending after 12, 18, 60 samples | 0 wrong each |
| the same on every 40 / 80 / 160 s stretch taken as a recording of its own | 103 / 332 / 451 right, 0 wrong each |
| 2 sentences instead of 3 | 22 s wrong from 12 samples expiry on (the holder grins through two of the bystander's sentences) |
| score >= 0.25, margin 0.25 | 17 s wrong on two 40 s stretches |
| an unmeasured person in the picture does NOT block a link | wrong links whenever the presenter faces the board next to a busy listener |
| a very strong leader (>= 0.6) may ignore an unmeasured bystander | +26 s right at 6 samples expiry, but 24 s wrong at 18 and 60: not robust, left out |

The production code gives the same 338.9 / 0 / 225.9 s on the recording as the research code.
Wide shots, same recording: the talker is the first person of the shot in 211 s, the second in
7 s, not in it in 7.5 s (in 5 of those the talker's face was not found at all); 46 s are
sentences in an unknown voice (wide on whoever is there, or no cut when shorter than 1 s).

### Result on real clips (same settings for all; frames looked at at every cut and mid-shot)

Reframe run for real on each (REELSTUDIO_HOME in a scratch folder); who is shown per sentence
against the hand truth. A = the presenter of the first five minutes (curly hair, glasses), B =
the bystander (at the whiteboard from 9:30), C = the bearded man who holds the camera until 7:13.

| Clip | Pieces | Close-up of the talker | Close-up of somebody else | Wide with the talker | Wide without the talker | Voice unknown |
|---|---|---|---|---|---|---|
| "Securing Your Home AI Network" 71 s (the bug) | 8 | 65.7 s (A 13 sentences, C 2) | **0** (was 66 s) | 0 | 0 | 0.8 s (stays on A) |
| "Agentic AI and the File System" 58 s | 5 | 43.7 s | 0 | 12.5 s (C at the whiteboard, in profile) | 0 | 0 |
| "The AI Sandbox" 48 s | 5 | 22.2 s | 0 | 22.5 s (B draws on the whiteboard, back half turned) | 0 | 0 |
| excerpt 2:00-2:40 as a clip | 1 | 27.1 s | 0 | 3.4 s | 0 | 2.3 s |
| excerpt 5:00-5:40 as a clip | 1 | 13.5 s | 0 | 19.4 s (B walks over while talking) | 1.5 s (A's face not found; the holder is shown wide) | 1.1 s |
| excerpt 10:00-10:40 as a clip | 1 | 11.6 s | 0 | 15.6 s | 0 | 1.5 s |

The same three excerpts each as a recording of its OWN (what forty seconds dropped in the Inbox
alone get - far less to go by): 22.0 / 9.5 / 0 s close-up of the talker, 0 s of anybody else,
the rest wide. The old code had a face for every voice there ("six links right"); on the sliding
40 s stretches it also had 15 wrong ones. A short lone excerpt is now mostly wide by design.

### What it costs (shoot 079, 12.4 min, 20 cores, CPU decode)

The recording is read once, in the Reframe of the FIRST clip made from it (not in Ingest: a
recording nobody cuts a reel from costs nothing):

| | wall | CPU | peak memory |
|---|---|---|---|
| faces of the whole recording (4,446 samples) | 177 s | ~1,575% (2,450 s user + 420 s system) | 1.7 GB in ffmpeg (two 2880x2880 decoders), 0.2 GB in Python |
| ... the same with "GPU first" (NVDEC for both lenses, the face finder on the card; measured after the merge) | 90 s | the whole Reframe step that contained it: 659% on average, 837 CPU-seconds in 127 s | 4.3 GB (PyTorch with CUDA); the card's decoder at 58% on average, 92% peak |
| voices of the whole recording + scores + answers | 4.5 s | - | 1.8 GB (the voice model) |
| every later Reframe of a clip of that recording | 20-39 s for 40-71 s clips (the render; the tracker reads two small files) | | |

The full stitch that was removed took ~28 min at ~1,870% and 9 GB and wrote 21 GB; this is 3 min
and writes 0.5 MB. Nearly all of it is decoding the two 2880x2880 H.264 streams at 30 frames a
second to keep every 5th (measured apart: 16 s per minute of footage at 670%). It goes through
`reel360.lens_inputs` / `decode_args` like every other read, so decoding on the graphics card
(NVDEC) takes it over when those helpers are switched. Keyframes alone (one every 16 frames,
0.53 s; 49 s for the recording) are too far apart to see a mouth move.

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

With the tracker that asks the whole recording (above): the 71 s clip "Securing Your Home AI
Network" reframed on the card gives the same camera path as on the CPU - byte for byte with the
kept recording files (34.6 s), and with the recording-level pass done again on the card the same
five shots at the same times (0.0, 9.9, 11.3, 30.9, 68.5 s), view directions within 0.04 deg.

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

- **Voice -> face on real 360 footage**: on one shoot, no close-up of a non-talker in 565 s of
  sentences with a known voice, on six real clips or on any 40-160 s stretch (see "Recording-level
  links"). The price is wide shots: about 40% of those seconds - mostly the talker in profile at
  the whiteboard (no mouth to measure) or somebody unmeasured in the picture. Still open:
  (1) a talker whose face is not found at all (back to the camera) - the wide shot then shows
  whoever is in sight (7.5 s of 565; 1.5 s in one of the six clips). Remembering where a voice's
  face was last seen in the room would cover a turned head; not built. (2) A sentence in an
  unknown voice (46 s of the recording) is shown wide on whoever is there, or does not move the
  camera when shorter than 1 s - the close-up it stays on can then be a listener's (0.8-2.3 s per
  clip). (3) One shoot, three people, one room: the constants are not checked on a second one.
  An audio-visual active-speaker model on face crops from the full-size master remains the
  stronger tool; sound direction is not available (dual mono).
- A person who walks fast close to the camera gets a new id (seen once: one man, two tracks); a
  voice then finds whichever track was in sight for at least half of its sentences.
- Without voices (the voice model unavailable) every sentence of 360 footage is in an unknown
  voice: wide shots throughout, nobody singled out.
- The first Reframe of a recording reads all of it (3 min for 12 minutes on the CPU); two reels of
  one recording framed at the same moment: the second waits for the first's files.
- Not seen on a real file: one .insv with both lenses (X4 / X5; `sbs` and `two_streams` are
  tested on synthetic files only), 4-channel sound, a proxy whose length differs from its master.
- ~~Stitching a 12 minute recording takes over 20 minutes~~ - gone: see "Stitch only what becomes
  a reel".
- ~~The talker on clips made of several pieces~~ - fixed: see "Recording-level links".

- **Needs a real sample**: one short X-series clip (`.insv` + `.lrv`, ~20 s, two or three people
  talking) dropped in the Inbox. It settles the layout, lens order, fisheye FOV and audio channels,
  and is the ground truth for tracking among 3+ people.
- Uncalibrated stitch: the seam may be faintly visible; it lands at yaw 90°/270° (the lens edges), so
  aim the camera's lenses at the people, not the seam.
- No stabilisation (gyro data in `.insv` is not read). Tripod / table mount assumed.
- `MAX_SIM` 0.4 was tuned on 2 voices; recheck it with real 3+ person audio.
- Two people talking over each other: the camera stays with the sentence's voice (as today);
  a two-shot view is a possible later feature.
