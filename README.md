# ReelStudio

An agentic video editor for one-topic talking-head Instagram Reels. You record and approve;
everything in between runs locally and can be inspected and fixed.

```
Inbox/      drop raw footage here (any aspect ratio, one topic per video)
Projects/   one folder per video, renamed to <date>_<topic> after Clip & Cut:
            <slug>.kdenlive (editable) + steps/ (every decision)
Finished/   approved reels: <slug>.mp4 + caption.md, ready to post manually
```

## Requirements
- **Linux** (built and tested on Ubuntu + GNOME; macOS/Windows are not supported - the scripts use
  `setsid` and `xdg-open`, and the installer downloads CUDA builds).
- An **NVIDIA GPU with 16 GB VRAM** and a working driver (`nvidia-smi` must work), ~60 GB free disk.
- System packages: `git`, `curl`, `ffmpeg`, `fontconfig`, **Kdenlive**, `melt` (the final render)
  and **`frei0r-plugins`** (without it the render "succeeds" but the video is black behind the
  captions). On Ubuntu:
  `sudo apt install git curl ffmpeg fontconfig kdenlive melt frei0r-plugins`
  `melt` and `kdenlive` must be on your `PATH`: a Flatpak, Snap or AppImage Kdenlive does not
  provide them, so install the distro packages. (Python itself is not needed: the installer
  fetches its own 3.11 / 3.12 with `uv`.)
- A **llama.cpp `llama-server`** on 127.0.0.1:8080 (step 3 below) - or switch every LLM step to
  Claude (`claude -p`, needs Claude Code installed and logged in) in the GUI.

## Install (first time, in this order)
1. **Get the code**
   ```
   git clone https://github.com/Linkz556/ReelStudio.git ~/ReelStudio
   cd ~/ReelStudio
   ```
2. **Run the installer** - `./setup.sh` (30-60 min, ~20 GB of downloads; safe to re-run if it
   stops). It installs the Python env (uv), WhisperX, ComfyUI + FLUX.1-schnell, the voice model
   and headless Chromium. It must end with `==> done.` - if it stopped on an error, fix that
   error and run it again. **`./launch.sh` cannot work until setup has finished.**
   - Not everything is downloaded here: the Whisper model (~3 GB) and its alignment model are
     fetched the first time **Transcribe** runs, so that first run needs internet too.
   - **Do not move, rename or copy the ReelStudio folder after setup** (and do not copy it to
     another machine): the Python environments inside it contain absolute paths. If you have
     to, delete `.venv` and `vendor/ComfyUI/.venv` and run `./setup.sh` again.
3. **Start a llama.cpp server** (the LLM for planning, cutting and the overlay check):
   - Download a CUDA build of llama.cpp for Linux from
     <https://github.com/ggml-org/llama.cpp/releases> (`llama-bNNNN-bin-ubuntu-cuda-*-x64.tar.gz`)
     and unpack it, e.g. to `~/models/llama.cpp/current/`.
   - Download a vision-capable GGUF model **and its `mmproj` file** from Hugging Face. The
     default is Gemma 4 26B-A4B-it QAT (`gemma-4-26B-A4B-it-QAT-Q4_0.gguf` +
     `mmproj-gemma-4-26B-A4B-it-QAT-BF16.gguf`).
   - Create `~/models/llama.cpp/models.ini`. The section name (`[gemma-4]`) must match the
     model name in `config/settings.json` (`"llamacpp:gemma-4"`):
     ```ini
     version = 1
     [*]
     c = 65536
     flash-attn = on
     jinja = true

     [gemma-4]
     model = /home/YOU/models/gemma-4-26B-A4B-it-QAT-GGUF/gemma-4-26B-A4B-it-QAT-Q4_0.gguf
     mmproj = /home/YOU/models/gemma-4-26B-A4B-it-QAT-GGUF/mmproj-gemma-4-26B-A4B-it-QAT-BF16.gguf
     ```
   - Start it (keep this terminal open), and check that `curl 127.0.0.1:8080/health` answers:
     ```
     cd ~/models/llama.cpp/current
     LD_LIBRARY_PATH=$PWD ./llama-server --models-preset ~/models/llama.cpp/models.ini \
       --models-max 1 --host 127.0.0.1 --port 8080
     ```
   - Optional: to have it start on boot, make it a systemd service named `llama-server`
     (`/etc/systemd/system/llama-server.service` with that command as `ExecStart`, your user as
     `User`, then `sudo systemctl enable --now llama-server`).
   - No GPU for this? Skip it and, in the GUI, choose a Claude model for **Find Clips, Clip & Cut,
     Hooks, Overlay Plan and Post Caption**, and set **Overlay Check** to `none` (it only works
     with a local vision model) and **Overlays** to `none` (FLUX needs the GPU). Transcribe
     still runs WhisperX; without CUDA it falls back to the CPU, which is much slower.
   - `llama-server` must run in **router mode** (`--models-preset`, as above). A plain
     `llama-server -m model.gguf` is not enough: ReelStudio loads and unloads models through
     the router, and fails with an HTTP 404 on `/models/load` without it.
4. **Start ReelStudio** - `./launch.sh` opens http://127.0.0.1:8765 in your browser.
   Drop a video into `Inbox/` and press **RUN ALL** (or `./launch.sh --process-inbox`).
5. Optional: `./install_launcher.sh` adds a **ReelStudio** icon to the desktop and app grid.
   Optional: a free Pexels API key in `config/settings.json` (`keys.pexels`) for more photos.

## Run it (after install)
- **Desktop/app grid:** click **ReelStudio** (after `./install_launcher.sh`).
- **Terminal:** `./launch.sh` (GUI) · `./launch.sh --process-inbox` (queue Inbox too) · `./stop.sh`
- **Claude Code:** the `reel` skill (copy `skill/reel` to `~/.claude/skills/reel`).

## Troubleshooting
- **Where are the logs?** In the hidden folder `.reelstudio/` *inside the ReelStudio folder*
  (e.g. `~/ReelStudio/.reelstudio/server.log`). Hidden folders don't show in `ls` (use `ls -a`)
  or in Files (press Ctrl+H). `server.log` = the app, `comfyui.log` = image generation.
  Each step also writes `Projects/<video>/steps/NN_<step>/log.txt` (shown in the GUI's step card).
- **"ReelStudio is not installed yet" / `setsid: failed to execute .venv/bin/uvicorn`:**
  `./setup.sh` has not finished - run it again and read the first error it prints.
- **The desktop icon does nothing:** it runs without a terminal, so errors are invisible. Run
  `./launch.sh` in a terminal once to see the message.
- **"llama.cpp server is not answering at http://127.0.0.1:8080":** step 3 above isn't running.
- **A step used a different model than the one you configured:** when the `[section]` name in
  `models.ini` doesn't match the model name in `config/settings.json`, ReelStudio picks the
  closest-named model the router offers, without an error (the step's log shows which model
  ran). Rename one of them, then restart `llama-server`. "llama.cpp has no model '...'" only
  appears when the router lists no models at all.
- **The rendered reel is black behind the captions:** `frei0r-plugins` is missing
  (`sudo apt install frei0r-plugins`), then re-run *Render*.
- **`[Errno 2] No such file or directory: 'melt'` (or `'ffmpeg'`, `'ffprobe'`):** that system
  package is not installed or not on `PATH` - see Requirements.
- **`.venv/bin/uvicorn: cannot execute: required file not found`:** the folder was moved or
  copied after setup - delete `.venv` and `vendor/ComfyUI/.venv` and run `./setup.sh` again.
- **"ComfyUI not installed":** `./setup.sh` stopped before the ComfyUI part - re-run it.
- **Port 8765 already in use:** `./launch.sh` waits about a minute and then prints "address
  already in use" from the log. Change `server.port` in `config/settings.json`.
- **`git pull` refuses because `config/settings.json` changed:** the GUI saves your model and
  THINK choices into that tracked file. `git stash`, pull, then `git stash pop`.

## Pipeline (each step = one card in the GUI, with model picker + live log + re-run)
| # | Step | Model | Writes (in `steps/NN_name/`) |
|---|------|-------|------|
| 1 | Ingest | – | `normalized.mp4` (constant 30 fps), `probe.json` |
| 2 | Transcribe | WhisperX (selectable) | `transcript.json` (word timings), `transcript.txt` |
| 3 | Find Clips | LLM | only for inputs > 4 min: `split.json` — one child reel per topic (45-120 s raw, up to 8 auto-made, rest listed in the GUI) |
| 4 | Reframe 9:16 | YuNet faces + voice-matched speaker tracking | `crop_track.json` (editable), `reframed.mp4` |
| 5 | Clip & Cut | LLM | `cuts.json` — every cut with its reason |
| 6 | Hooks | LLM | `hooks.json` — 3-5 options for the spoken opening line, pick in GUI (no on-screen hook card) |
| 7 | Assemble | – | `timeline.json` (frame-accurate) |
| 8 | Overlay plan | LLM | `overlay_plan.json` (editable) — images, or **terminal** inserts that type real commands |
| 9 | Overlays | FLUX.1-schnell / web | `cand/` + `candidates.json` (2-3 candidates per window) |
| 10 | Overlay check | vision LLM (Gemma 4) | `assets/`, `overlays.json` (kept + dropped, with scores), `check.json` |
| 11 | Captions | – | `captions.ass` (word-synced, fixed position) |
| 12 | Motion Graphics | headless Chromium | `clips/NN.mov` per overlay + `clips/captions.mov` (animated, transparent), `motion.json` |
| 13 | Kdenlive | – | `<slug>.kdenlive` (animated overlays on V2/V3, captions on V4; still PNG / `.ass` fallback) |
| 14 | Render | melt | `render/<slug>.mp4` (rendered *from* the .kdenlive) |
| 15 | Post caption | LLM | `caption.md` |

**Overlay check:** first rewrites any window title that doesn't match the words spoken at
that moment, then the vision model looks at every candidate image and scores *title match*,
*speech match*, *quality* and *AI slop*. Failing windows get a fresh web search, then a new
FLUX prompt, and finally a **literal diagram** drawn from the spoken words (big number,
comparison, flow, list or quote card) — so abstract ideas like "26B parameters" still get
a clean, on-topic window instead of slop.

**Motion Graphics:** every overlay window animates in (pop / slide / wipe / poster glitch,
never the same twice in a row), its title types itself, the picture slowly pushes in, and it
exits on a quick scale-out. Full-screen cutaways zoom in with a flash and end on a hard cut.
Terminal inserts type their commands character by character with a blinking red `_`.
Captions slam in word by word (spoken word red), one group at a time, no bar behind them.
Each clip is a transparent QuickTime Animation `.mov`, so Kdenlive still has one movable clip
per overlay. How it works: `assets/motion/stage.html` holds one paused GSAP timeline; the step
seeks it to every frame time and screenshots it (technique ported from HyperFrames, Apache-2.0 —
see `assets/motion/NOTICE`). All timing lives in `app/motion_math.py`.

**Live view:** click any step card (or **LIVE ▸**) to watch it work: the current sub-task,
each prompt sent, the model's thinking and its reply streaming token by token, plus a
"waiting on <model>… Ns" heartbeat. Every call is saved in the step folder as
`model_io.jsonl`.

LLM choices: any model in your llama.cpp router (its `models.ini`, served by the
`llama-server` you started in Install step 3, port 8080), or Claude (sonnet/opus/haiku via `claude -p`). Old
`lmstudio:` names in settings/projects are mapped to the closest llama.cpp model automatically.

## Fixing mistakes
- **In Kdenlive:** "Open in Kdenlive" in the GUI → edit → render from Kdenlive, or save and
  re-run *Render* in ReelStudio (it renders the saved .kdenlive). Re-running any step
  **before** Render rebuilds the project and overwrites hand edits in Kdenlive.
- **Override the AI:** edit `cuts.json` (`force_keep`, `llm_removed`, set `"locked": true`),
  `crop_track.json` (`"locked": true`) or `overlay_plan.json`, then "Re-run from here" on
  the next step.

## Settings — `config/settings.json`
`target_seconds` (60), `cutting.max_pause`, filler list, overlay spacing (2-5 s), max
full-screen cutaways, `keys.pexels` (optional free key for more photos), `llamacpp.base_url`
(http://127.0.0.1:8080). The GUI writes your per-step model and THINK choices into this same
file (`steps`, `think`). To add a model: add a `[name]` section to models.ini (model + mmproj for vision)
and restart `llama-server`.
- `captions`: `y` (vertical centre, 1400 of 1920), `font_size`, `max_words` / `max_chars`
  per line. No bar or box behind the words (black outline only). Captions never move.
- `overlays.min_relevance` / `min_quality` (0-10): how strict the vision check is;
  `candidates_per_slot`: how many images it compares per window; `max_terminal` (2): terminal
  inserts per video.
- `motion`: `enabled` (animated clips on/off — off = still PNGs + `.ass` subtitles as before),
  `overlays`, `captions` (animate each part separately).
- `fps` (30), `server.port`, `comfyui.base_url` / `comfyui.autostart`, `split` (long videos:
  `min_seconds` before a video is split, `max_clips`, clip length `min_raw`-`max_raw`).
- `llamacpp.unload_before_gpu_steps` (free VRAM before WhisperX / FLUX),
  `llamacpp.desktop_reserve_mb` (1200: how much VRAM other programs may hold before a model is
  loaded; raise it if every load waits 90 s), `llamacpp.max_tokens`.

## Invariants & tests (math first)
All timing/geometry math lives in pure functions (`app/timing.py`, `app/motion_math.py`, `graphics.place`, `graphics._fit`),
each with its invariants written in the docstring, e.g. *E1: end_i <= start_(i+1) - one caption on
screen at a time*, *G2: if any position clears the face, the window clears the face*. Steps only call
these functions. `tests/test_invariants.py` checks every invariant against hundreds of random inputs
(Hypothesis), and `tests/test_motion.py` does the same for the motion invariants (frame grid FG, capture
boxes CB, enter/exit EN, one caption group at a time CG, terminal wrap TW / typing TS-TY). The other
files in `tests/` cover the speaker tracking, splitting, overlay rules, LLM helpers and the audit
trail the same way - no GPU, no network:
```
uv pip install --python .venv/bin/python -r requirements-dev.txt   # once
.venv/bin/python -m pytest
```
The tests do not need the full install (no torch, WhisperX or ComfyUI). On a machine without
`./setup.sh`, this is enough:
```
python3 -m venv .venv
.venv/bin/pip install fastapi "uvicorn[standard]" requests numpy opencv-python-headless pillow -r requirements-dev.txt
.venv/bin/python -m pytest
```
New features: write the invariant first, then the property test, then the code.

## Known limits (draft)
- Built for one machine: paths/models assume a local llama.cpp router, ComfyUI in `vendor/`
  (installed by `setup.sh`), Kdenlive/melt and an NVIDIA GPU.
- Two-person footage: the VOICE decides who is talking (`app/voices.py`: sentences grouped by
  speaker embedding, pyannote WeSpeaker, local), and each voice is linked to the face whose mouth
  moves most against its own motion during silences (`app/speaker.py`: voice_face_scores,
  match_voices). A nodding or laughing listener no longer steals the camera. An off-camera voice
  links to no face and never moves the camera. Without the voice model it falls back to mouth motion.
- 16 GB VRAM: the llama.cpp model is unloaded before WhisperX and FLUX steps (if other apps share the
  server, they reload their model on their next request); Qwen4 35B
  models (37-39 GB) run partly on CPU — slower.

## Licences of bundled third-party files
- Fonts: Anton and JetBrains Mono, SIL Open Font License 1.1 (`assets/fonts/OFL-*.txt`).
- `assets/motion`: technique ported from HyperFrames (Apache-2.0, `NOTICE`, `HYPERFRAMES-LICENSE.txt`);
  GSAP (`assets/motion/vendor/GSAP-LICENSE.txt`).
- `assets/models/yunet.onnx`: OpenCV Zoo YuNet face detector.
