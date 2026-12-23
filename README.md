# ReelStudio

An agentic video editor for one-topic talking-head Instagram Reels. You record and approve;
everything in between runs locally and can be inspected and fixed.

```
Inbox/      drop raw footage here (any aspect ratio, one topic per video)
Projects/   one folder per clip, renamed to <date>_<topic> once it is planned (steps/: every
            decision), and one per rendered plot beside it: <clip>-plot1/ with its
            <slug>.kdenlive (editable), render/ and steps/
Finished/   approved reels: <slug>.mp4 + caption.md, ready to post manually
```

## Which machines it runs on
| Machine | Status |
|---|---|
| **Ubuntu 22.04 / 24.04 + NVIDIA GPU with 16 GB VRAM** | The machine it is built on. Everything works. |
| **Other Linux (Fedora, Arch, ...) + NVIDIA GPU** | Same install; package names differ (`./setup.sh` and `./launch.sh --doctor` print the right command for `apt`, `dnf` or `pacman`). |
| **Smaller GPU, or no NVIDIA GPU at all** | Works with fewer local models - see [Without an NVIDIA GPU](#without-an-nvidia-gpu-or-with-less-than-16-gb). |
| **Windows** | Through **WSL2** (Ubuntu inside Windows) - see [Windows](#windows). |
| **macOS** | Experimental - see [macOS](#macos). The installer and the pipeline (with transcription and the LLM faked) are checked on a clean Mac on every push; real WhisperX / FLUX / LLM runs are not. |

Every push is tested automatically on Ubuntu 22.04 and 24.04, macOS and Windows (the `tests`
workflow under the repository's **Actions** tab), and the real installer is run on clean Ubuntu
and macOS machines (`fresh install`). Those machines have no GPU, so WhisperX quality, FLUX
images and the vision check are only ever tested on a real GPU machine.

## Requirements
- ~60 GB free disk for the full install (8 GB without FLUX images).
- System packages: `git`, `curl`, `ffmpeg`, `fontconfig`, **Kdenlive**, `melt` (the final render)
  and **`frei0r-plugins`** (without it melt cannot layer the overlays). On Ubuntu:
  `sudo apt install git curl ffmpeg fontconfig kdenlive melt frei0r-plugins`
  Fedora: `sudo dnf install git curl ffmpeg fontconfig kdenlive mlt frei0r-plugins` ·
  Arch: `sudo pacman -S git curl ffmpeg fontconfig kdenlive mlt frei0r-plugins`
  `melt` and `kdenlive` must be on your `PATH`: a Flatpak, Snap or AppImage Kdenlive does not
  provide them, so install the distro packages. (Python itself is not needed: the installer
  fetches its own 3.11 / 3.12 with `uv`.)
- For the default all-local setup: an **NVIDIA GPU with 16 GB VRAM** and a working driver
  (`nvidia-smi` must work), and a **llama.cpp `llama-server`** on 127.0.0.1:8080 (step 3 below).
  Without them: see the next section.

## Install (first time, in this order)
1. **Get the code**
   ```
   git clone https://github.com/Linkz556/ReelStudio.git ~/ReelStudio
   cd ~/ReelStudio
   ```
2. **Run the installer** - `./setup.sh` (30-60 min, ~20 GB of downloads with a GPU; safe to
   re-run - it skips what is there and repairs what a stopped run left half-done).
   It first checks the machine (missing tools, free disk, GPU) and then installs the Python env
   (uv), WhisperX, ComfyUI + FLUX.1-schnell, the voice model and headless Chromium. It picks the
   PyTorch build for your machine (CUDA 12.8 with an NVIDIA GPU, CPU builds without one) and
   skips ComfyUI + FLUX when there is no GPU to run them. It ends by running the **doctor**
   (below) and must print `==> done.` - if it stopped on an error, fix that error and run it again.
   - Not everything is downloaded here: the Whisper model (~3 GB) and its alignment model are
     fetched the first time **Transcribe** runs, so that first run needs internet too.
   - **Do not copy the ReelStudio folder to another computer** (clone and run `./setup.sh`
     there instead): the Python environments inside it are tied to the machine. If
     `./launch.sh` says the environment "does not run", delete `.venv` and
     `vendor/ComfyUI/.venv` and run `./setup.sh` again.
   - Options: `WITH_COMFYUI=1 ./setup.sh` (install FLUX even without an NVIDIA GPU),
     `WITH_COMFYUI=0` (never), `TORCH_INDEX=<url>` (another PyTorch build, e.g.
     `https://download.pytorch.org/whl/cu124` for an older driver), `SKIP_MODELS=1` (no weights).
3. **Start a llama.cpp server** (the LLM for planning, cutting and the overlay check):
   - Download a CUDA build of llama.cpp for Linux from
     <https://github.com/ggml-org/llama.cpp/releases> (`llama-bNNNN-bin-ubuntu-cuda-*-x64.tar.gz`)
     and unpack it, e.g. to `~/models/llama.cpp/current/`.
   - Download a vision-capable GGUF model **and its `mmproj` file** from Hugging Face. The
     default is Gemma 4 26B-A4B-it QAT (`gemma-4-26B-A4B-it-QAT-Q4_0.gguf` +
     `mmproj-gemma-4-26B-A4B-it-QAT-BF16.gguf`).
   - Create `~/models/llama.cpp/models.ini`. The section name (`[gemma-4]`) should match the
     model name ReelStudio asks for (`llamacpp:gemma-4`, see Settings):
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
   - Router mode (`--models-preset`) is recommended: it lets ReelStudio unload the LLM to free
     VRAM for WhisperX and FLUX. A plain `llama-server -m model.gguf` also works - its one model
     answers every step - but it keeps its VRAM, so on a 16 GB card the GPU steps may run out.
4. **Check the machine** - `./launch.sh --doctor` lists everything ReelStudio needs as OK / WARN /
   FAIL, with the command that fixes each problem. Fix the FAIL lines.
5. **Start ReelStudio** - `./launch.sh` opens http://127.0.0.1:8765 in your browser.
   Drop a video into `Inbox/` and press **RUN ALL** (or `./launch.sh --process-inbox`).
   Problems the doctor finds are also shown in a banner at the top of the page.
6. Optional: `./install_launcher.sh` adds a **ReelStudio** icon to the desktop and app grid (GNOME).
   Optional: a free Pexels API key (`{"keys": {"pexels": "..."}}` in `config/settings.local.json`).

## Without an NVIDIA GPU (or with less than 16 GB)
`./setup.sh` notices the missing GPU, installs CPU builds and skips ComfyUI + FLUX. Then, in the
GUI (each step card has a model picker):
- **Find Clips, Plot, Overlay Plan, Post Caption:** pick a Claude model (needs
  [Claude Code](https://claude.com/claude-code) installed and logged in: `claude` on your PATH) -
  or any llama.cpp model that fits your machine, including one on another computer
  (`{"llamacpp": {"base_url": "http://other-pc:8080"}}` in `config/settings.local.json`).
- **Overlay Check:** `none` (the vision check only works with a local llama.cpp vision model).
- **Overlays:** `none` (FLUX needs the GPU). Reels then use web photos, terminal inserts and diagrams.
- **Transcribe** still runs WhisperX; without CUDA it uses the CPU (much slower - pick
  `whisperx:small` or `medium`).

With an 8-12 GB card: use a smaller GGUF model in `models.ini`, and `whisperx:medium`.
Motion graphics, captions, reframing and the final render need no GPU: without one (or with
`gpu.video` / `gpu.faces` set to `"off"`) they run on the CPU as they always did - see
[GPU first](#gpu-first).

## Windows
Use **WSL2**: in PowerShell run `wsl --install`, restart, open **Ubuntu**, then follow *Install*
above inside it (WSL2 passes an NVIDIA GPU through; install the normal Windows NVIDIA driver).
Keep the ReelStudio folder inside the Linux home (`~/ReelStudio`), not under `/mnt/c`. Open
http://127.0.0.1:8765 in your Windows browser; your footage folders are reachable from Explorer
under `\\wsl$\Ubuntu\home\<you>\ReelStudio`. "Open folder" buttons show the path instead of
opening a window.
Native Windows (no WSL): the server and GUI start with `launch.bat` / `stop.bat` once a `.venv`
exists (`py -3.11 -m venv .venv` then `.venv\Scripts\pip install -r requirements.txt`), and
the tests pass there, but there is no Windows installer for WhisperX/ComfyUI/melt - not a
supported way to make reels.

## macOS
Experimental. `brew install git ffmpeg fontconfig && brew install --cask kdenlive`, then
`./setup.sh` (it installs the default PyTorch build, which uses Metal for ComfyUI; WhisperX runs
on the CPU), `./launch.sh --doctor`, `./launch.sh`. Use Claude or a llama.cpp server for the LLM
steps as in the section above.

Install **Kdenlive**, not Homebrew's `mlt`: the Homebrew build of melt has no frei0r and no
subtitle filter, so it cannot render a reel. ReelStudio uses the melt inside `Kdenlive.app`
automatically, and `./launch.sh --doctor` says which melt it found and whether it can render.

What is verified on every push, on a clean Mac: `./setup.sh`, the server, the GUI, the launcher,
and a complete reel from footage to rendered MP4 with real ffmpeg, Chromium and Kdenlive's melt
(transcription and the LLM are replaced by fakes there). Not yet verified on a Mac: WhisperX
transcription quality and speed, FLUX images, and a real LLM.

## Run it (after install)
- **Desktop/app grid:** click **ReelStudio** (after `./install_launcher.sh`).
- **Terminal:** `./launch.sh` (GUI) · `./launch.sh --process-inbox` (queue Inbox too) ·
  `./launch.sh --no-browser` · `./launch.sh --doctor` (check the machine) · `./stop.sh`
- **Claude Code:** the `reel` skill (copy `skill/reel` to `~/.claude/skills/reel`).
- **Another data folder:** `REELSTUDIO_HOME=/big/disk/reels ./launch.sh` keeps `Inbox/`,
  `Projects/`, `Finished/`, logs and your settings there instead of inside the code folder.

## Troubleshooting
**Start with `./launch.sh --doctor`** - it checks Python, the packages, settings, disk, the port,
ffmpeg, melt + frei0r, Kdenlive, fonts, Chromium, the GPU, WhisperX, ComfyUI's model files and
the llama.cpp server and models, and prints the fix for each problem.

- **Where are the logs?** In the hidden folder `.reelstudio/` *inside the ReelStudio folder*
  (e.g. `~/ReelStudio/.reelstudio/server.log`). Hidden folders don't show in `ls` (use `ls -a`)
  or in Files (press Ctrl+H). `server.log` = the app, `comfyui.log` = image generation,
  `installed-versions.txt` = exactly what `./setup.sh` installed (compare it with a machine
  that works). Each step also writes `Projects/<video>/steps/NN_<step>/log.txt` (shown in the
  GUI's step card).
- **"ReelStudio is not installed yet":** `./setup.sh` has not finished - run it again and read
  the first error it prints.
- **"The Python environment in .venv does not run":** the folder was copied from another
  computer - `rm -rf .venv vendor/ComfyUI/.venv && ./setup.sh`.
- **The desktop icon does nothing:** it runs without a terminal, so errors are invisible. Run
  `./launch.sh` in a terminal once to see the message.
- **"llama.cpp server is not answering at http://127.0.0.1:8080":** Install step 3 isn't
  running - or pick Claude models (see *Without an NVIDIA GPU*).
- **"llama.cpp has no model 'gemma-4' - the server offers: ...":** the `[section]` names in
  `models.ini` are different from the model the step asks for. Pick one of the offered models
  in the step's model picker, or rename the section and restart `llama-server`. (A *similar*
  name, e.g. `gemma-4-26b-qat` for `gemma-4`, is used automatically; the step log says so.)
- **"melt cannot render this project: it lacks frei0r.cairoblend":** install `frei0r-plugins`
  (the message prints the command), then **RE-RUN FROM HERE** on *Render*.
- **"melt / ffmpeg / ffprobe is not installed, or not on PATH":** install the package the
  message names. Flatpak/Snap/AppImage Kdenlive does not provide `melt`.
- **"motion graphics skipped - headless Chromium could not start":** the reel is still made,
  with still overlays and plain subtitles. To get the animations:
  `.venv/bin/python -m playwright install --with-deps chromium`.
- **"ComfyUI is not installed":** `./setup.sh` stopped before (or skipped) the ComfyUI part -
  re-run it, or set the **Overlays** model to `none`.
- **Started the wrong video, or one is taking too long?** Every project that is running or
  queued has a **STOP** button beside its status in the Projects list (and in its header). A
  queued one leaves the queue at once; a running one asks first (**STOP?**), then ends the step
  it is in - ffmpeg, melt and the model call included - and shows **STOPPED**, never an error.
  The queue goes on with the next video. **RESUME ▶** (or *RE-RUN FROM HERE* on any step) starts
  it again from that step; the raw footage is never touched by a stop. A step that is inside
  one long model call can take a moment to let go: it says **STOPPING…** until it has.
- **"Port 8765 is already in use":** put `{"server": {"port": 8766}}` in
  `config/settings.local.json`.
- **Every model load waits for "the GPU to free up":** other programs hold VRAM. ReelStudio
  stops waiting after a few seconds once nothing is being released; raise
  `llamacpp.desktop_reserve_mb` (default 1200) to skip the wait entirely.
- **`git pull` refuses because `config/settings.json` changed** (installs made before the
  settings were split): `git checkout config/settings.json`, pull, then set your models again
  in the GUI - they are now saved in `config/settings.local.json`, which git ignores.
- **Still stuck on a new machine?** Compare `.reelstudio/installed-versions.txt` with the one
  from a machine that works. To make every machine install exactly the versions that work for
  you: on the working machine run `uv pip freeze --python .venv/bin/python > constraints.txt`
  and commit that file - `./setup.sh` uses it when it is there.

## Pipeline (each step = one card in the GUI, with model picker + live log + re-run)
| # | Step | Model | Writes (in `steps/NN_name/`) |
|---|------|-------|------|
| 1 | Ingest | – | `normalized.mp4` (constant 30 fps), `probe.json` |
| 2 | Transcribe | WhisperX (selectable) | `transcript.json` (word timings), `transcript.txt` |
| 3 | Find Clips | LLM | `split.json` — every recording long enough for two clips (2 x `split.min_raw`) is searched for separate topics: one clip per topic (55-150 s raw, up to 8 made, the rest listed in the GUI); a recording about one thing is one clip. Also finds the speaker's call to action ("I post every day") |
| 4 | Reframe 9:16 | YuNet faces + voice-matched speaker tracking | `crop_track.json` (editable), `reframed.mp4` |
| 5 | Plot | LLM | `plots.json` — up to 3 plans for the clip: goal, hook, middle, ending, call to action; strong or weak ending. Strong ones are rendered; when all are weak, the best two (`plots.weak_render`) |
| 6 | Pace & Cut | – | `cuts.json` — the stretches one plot plays, every cut with its reason |
| 7 | Assemble | – | `timeline.json` (frame-accurate) |
| 8 | Overlay plan | LLM | `overlay_plan.json` (editable) — images, or **terminal** inserts that type real commands |
| 9 | Overlays | FLUX.1-schnell / web | `cand/` + `candidates.json` (2-3 candidates per window) |
| 10 | Overlay check | vision LLM (Gemma 4) | `assets/`, `overlays.json` (kept + dropped, with scores; window / split / full screen), `faces.json`, `check.json` |
| 11 | Captions | – | `captions.ass` (word-synced, fixed position) |
| 12 | Motion Graphics | headless Chromium | `clips/NN.mov` per overlay + `clips/captions.mov` (animated, transparent), `motion.json` |
| 13 | Kdenlive | – | `<slug>.kdenlive` (animated overlays on V2/V3, captions on V4; still PNG / `.ass` fallback; a split = V1 cut + Transform) |
| 14 | Render | melt | `render/<slug>.mp4` (rendered *from* the .kdenlive) |
| 15 | Post caption | LLM | `caption.md` |

**Recordings, clips and plots.** Steps 1-5 run once per *clip* (a recording about one topic is
its own clip; a long one is split into several). Step 5 plans the clip as up to three **plots**
- complete videos that differ noticeably - and steps 6-15 then run once per plot, each in its
own project `<clip>-plotN` that reads the clip's footage, transcript and framing instead of
copying them.
- A plot is **hook → middle → ending → call to action**. The hook is 2-5 seconds taken word for
  word from the recording; when it is a teaser of a later moment, that moment plays again in
  full in its place. The middle keeps the recorded order. The ending is the payoff; the call to
  action comes after it and only when you said one in the recording (it is never invented).
- A judge reads hook, middle and ending. A plot whose ending does not deliver what the hook
  raises is **held**: shown with the reason and a line you could record, but not rendered until
  you press **RENDER ANYWAY**. **PLAN NEW PLOTS** plans the clip again; the reels of the old
  plots move to `Projects/_old/` (nothing is deleted; refused while a plot is approved).
- **Pace:** a pause of up to `cutting.max_pause` (0.8 s) is left alone - no cut. A longer one is
  shortened to `cutting.pause_target` (0.6 s), `cutting.beat` (0.8 s) between hook, middle,
  ending and call to action. Fillers are removed; a cut never lands inside a word. Overlays
  are placed over cuts where they can be, and every join has a one-frame audio fade.
- In the GUI the left column lists the **recordings**; a recording opens its clips, a clip its
  plots with the player and the step cards of the plot you pick.
- **Reels made before plots existed** stay exactly as they are: opening one changes nothing on
  disk. Re-running one from *Overlay Plan* or later works in place. Re-running it from
  *Assemble* or earlier plans it again as a clip: its old cut, hooks and edit move to
  `steps/_old/`, the old render stays in `render/`.

**Overlay check:** first rewrites any window title that doesn't match the words spoken at
that moment, then the vision model looks at every candidate image and scores *title match*,
*speech match*, *quality* and *AI slop*. Failing windows get a fresh web search, then a new
FLUX prompt, and finally a **literal diagram** drawn from the spoken words (big number,
comparison, flow, list or quote card) — so abstract ideas like "26B parameters" still get
a clean, on-topic window instead of slop.

**Readable overlays** (the rules: `app/layout_rules.py`, `graphics.place`; the plan they come
from: `docs/overlay-readability-plan.md`). An overlay is never made small to dodge the face:
- A **window** is 594-918 px wide (55-85 % of the frame) and 360-640 px high. It may cover
  hair, forehead, neck or shoulders, **never the eyes or the mouth** (the zone from eyes to
  mouth, from the face landmarks, over the whole time the window is up).
- When no such window covers 15 % of the face or less, the screen is **split**: an opaque panel
  with the overlay fills the top 700 px and the speaker is moved **down** (not scaled) so eyes
  and mouth show below it. The captions sit right under the panel for those seconds; a split
  starts and ends between caption pages, so a caption never jumps while you read it. Right
  after a split, a window covering up to 30 % of the face is used instead, so splits and
  windows alternate. In Kdenlive the split is a cut on V1 with a *Transform* (`qtblend`) effect
  you can edit; the audio is untouched.
- **Text sizes:** diagram text at least 36 px, terminal text at least 32 px, titles at least
  28 px (two lines in a taller title bar when needed) - of the 1080 px wide frame. A diagram
  whose text does not fit a window at that size is shown in the split panel, then drawn for
  the **full screen** (text at least 48 px), and only then dropped - never drawn smaller.
- **A picture nobody can read small** (the vision check says it depends on small text or fine
  detail): shown full screen if it is good enough for that, else a full-screen diagram of the
  same idea, else another candidate that reads in a window, else dropped.
- **Pace** (`overlays.pace`): `focus` shows one overlay at a time, each at least 2.5 s; `fast`
  allows two windows at once (one above the other, both clear of eyes and mouth), each at least
  1.5 s; `auto` (default) lets the planning model pick per reel and says why in the log.
- Every decision is in the step log and `audit.jsonl` with its numbers (face box, zone, how
  much of the face a window would cover, what was tried); `overlays.json` records `mode`
  (window / split / full), `rect`, `dy` and the text sizes; `faces.json` the face over time.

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

## Post planner
**STUDIO** and **POST PLANNER** are separate tabs in the top bar (the planner's address is
`http://127.0.0.1:8765/#planner`). The planner shows December 2026 up to 90 days past today, one
block per month (SUN-SAT columns, one square per day); the window moves forward every day, so there
are always three months to plan into. Approving a reel puts it on the first free day
(`planner.per_day` reels a day at `planner.post_time`, in `config/settings.json`).

- **Move a reel:** drag it onto any day from today to the end of the window - or open it and set
  **Day** (that is the keyboard way).
- **Open a reel:** click it, or Tab to it and press Enter. It plays in a dialog where you pick its
  platforms (Instagram Reels, YouTube Shorts, X), day and time. Esc closes it.
- **Unapprove:** in that dialog, or in STUDIO's review panel. The reel leaves the calendar and
  `Finished/` and goes back to review; the edit in `Projects/` is kept. Refused once any platform
  has posted it.

When a reel's day and time arrive, the server sends it to each picked platform (`app/publish.py`,
checked every 30 s, and right after start-up for anything missed while ReelStudio was closed).
Until an account is connected the reel shows **WAITING** and nothing is sent - today no account
can be connected, so **nothing is ever posted**.

The schedule is `Finished/schedule.json`. It is the only record of what was already posted, so if
it is damaged (a bad hand edit, a power cut) ReelStudio does not replace it: the planner tab says
so, nothing is posted, and everything else keeps working. Fix the file, or delete it to start the
calendar again. Rules: `app/planner.py` (FS1, SY1-SY7, MO1-MO3, WI1-WI2, SE1, DU1-DU2, EN1, CF1).

## From your phone or another computer
ReelStudio runs on one computer; any device that can open its page can send it footage and take
finished reels away. (To open the page from other devices, see `server.host` / `server.allowed_hosts`
under Settings - or put it on a private network such as Tailscale, e.g.
`tailscale serve --bg --https=8765 http://127.0.0.1:8765` plus the machine's tailnet name in
`allowed_hosts`.)

- **Send a video in:** INBOX -> **UPLOAD VIDEO**. Pick one or more videos (on a phone: from the
  photo library or the camera). Each shows its progress and can be cancelled; when it has arrived
  completely it appears in the Inbox list, ready for RUN. A video is never half there: it is
  written under a hidden name and renamed at the end. A name that is already taken becomes
  `name (2)`. Limit: `transfer.max_upload_gb` in the settings (20 GB).
- **Take a reel out:** **DOWNLOAD** in the review panel (the current render) and in the post
  planner's reel dialog (the approved copy). The file is named after the reel's title. On an
  iPhone it lands in Files > Downloads; to put it in Photos, open it there and choose
  Share > Save Video.

Keep the page open while a video uploads - closing it cancels the upload (the browser asks first).

## Insta360 footage (360 cameras: X3 / X4 / X5)
Drop the camera's files into `Inbox/` straight from the SD card - the `.insv` file(s) **and** the
`.lrv` of the same recording - and **keep the camera's names** (`VID_20261214_211526_00_079.insv`,
`VID_..._10_079.insv`, `LRV_..._11_079.lrv`): the date, time and number in the name are what
pairs them. One recording is one line in the Inbox (`Insta360 · 2 lenses+LRV`) and one project.

- **What happens:** nothing is stitched up front (no Insta360 Studio export needed either).
  Ingest moves the files, takes the sound out for Transcribe and stitches ONE still picture of
  the two fisheye lenses, shown on the Ingest card - things should appear once and unbroken where
  the two lenses meet. That takes seconds, whatever the length of the recording. Reframe finds
  every face round the camera, follows whoever is **talking** by voice, and renders the 9:16
  reel in that direction straight from the two fisheye pictures; a change of speaker is a cut,
  never a pan across the room. Everything after that is the same as for any video.
- **Stitch only what becomes a reel:** a long recording is split into clips by Find Clips as
  usual, but a clip of 360 footage is not a video file: it is the camera's own files again (hard
  links in the clip's `source/` folder - no copy, no extra disk space) plus the list of pieces it
  is made of, exact to the camera's frame (`insta360.pieces` in `project.json`). Only Reframe
  computes pixels, and only for those pieces: about a second of work per second of reel, instead
  of two seconds per second of *recording* before anything else could start. Keep the `.insv`
  files in the project until its reels are done - there is no stitched copy to fall back on.
  The camera's files are decoded and the reel encoded by the graphics card - see
  [GPU first](#gpu-first).
- **Who is talking:** each voice is given the person who moves most while it is heard - hands,
  shoulders, a pen on a whiteboard, and the mouth where it can be seen - so someone who talks with
  their face turned away is still found. A voice gets a face only when one person clearly leads.
  Otherwise its sentences are shown **wide**: both likely people in one picture (up to
  `wide_vfov` degrees tall); if they stand too far apart for one picture, the likelier one at the
  widest setting. The Reframe log and `AUDIT.md` say for every wide shot why nobody was named,
  and `crop_track.json` (editable, `"wide": [people]`, `vfov` per sample) shows where they are.
- **Single-lens recordings** (an ordinary 16:9 picture under the same kind of name) are noticed
  and handled like any other video.
- **Only the `.lrv`?** It is accepted, but it is the camera's small preview copy: the reel will
  look soft. Add the `.insv` for full quality.
- **Uploading:** `.insv` / `.lrv` upload like any video but are never renamed; a name that is
  already in the Inbox is refused instead of becoming `name (2)`. An 8K `.insv` can be larger
  than `transfer.max_upload_gb` (20) - raise it, or copy the files into `Inbox/` directly.
- **Settings (`insta360`):** `fisheye_fov` (195: degrees each lens sees - nudge it by 1-2 if
  things at the seam show double or go missing), `swap_lenses`, `yaw` / `pitch` / `roll` (turn
  the sphere, e.g. for a camera mounted upside down: `roll` 180), `view_vfov` (80:
  degrees the reel shows from top to bottom - smaller = closer), `wide_vfov` (110: how far that
  may open for a wide shot; more shows mostly stretch and the hand on the camera). They are read
  when Reframe runs: change one and re-run from Reframe, nothing has to be ingested again.
  (`max_width` and `analysis` belonged to the stitched video and are ignored now; the `.lrv` is
  kept with the recording but only used when it is all there is.)
- **Good to know:** there is no stabilisation, so a tripod or a table gives a calmer reel than a
  hand. The stitch is not calibrated per camera: things closer than about a metre to the seam
  (the hand holding the camera) do not line up. Faces are found up to about 50 degrees above and
  below the horizon. Nothing is measured while the camera is swung round or a person walks, and a
  sentence in a voice heard too little to be known (a single remark) is shown wide on whoever
  moves most then - that can be a listener. People more than about 60 degrees apart do not fit one
  9:16 picture.

## GPU first
With an NVIDIA card, everything that can run on it does. Four rules (`app/gpu.py`, invariants
in its docstring, property tests in `tests/test_gpu.py`):

1. **Video is decoded and encoded by the card** (NVDEC / NVENC): Ingest's normalized copy, the
   frames Reframe and the overlay check look at, the 9:16 crop (flat and 360), the clips cut out
   of a long recording, and the final reel (melt). H.264 up to 4096 pixels, HEVC above; always
   `yuv420p` with the index at the front - what Instagram takes. The quality number is two above
   the x264 one it replaces (`-cq` = CRF + 2, preset p5, High profile, no bitrate ceiling).
2. **Models run on the card:** WhisperX and its alignment, the voice model (pyannote), the face
   finder (YuNet, run by PyTorch on the card - the same network, boxes within a fifth of a pixel
   of OpenCV's), the local LLM and the vision check (llama.cpp), FLUX (ComfyUI).
3. **When the card cannot, the CPU does the job and the step says so** - never silently, never a
   failed reel. The warning is in the step's log, in the audit trail (`audit.jsonl`, rule
   `gpu-first`) and stays on the step's card in the GUI as a line starting **WARNING:**, with the
   card's own reason (out of memory, no such encoder, ...). The same for a local model that
   llama.cpp placed mostly on the CPU, and for a ComfyUI that runs on the CPU.
4. **Interactive always wins.** ReelStudio is the background job on this machine. Before a step,
   before every model call and about once a second inside its long loops it looks at the model
   server (`/models`, `/slots`): while somebody else is being answered, or a model is being
   loaded for somebody, the step waits - its card shows *waiting - GPU in use by an interactive
   app*, the running ffmpeg / melt is put to sleep - and goes on once the server has been quiet
   for `gpu.quiet_seconds`. STOP works during the wait. ReelStudio only empties the model server
   when its work does not fit beside the loaded model (the card's free memory against a measured
   estimate), and when it switched or unloaded models it puts `llamacpp.home_model` back after
   the step - also after a failure or a stop.

Settings (`gpu` in `config/settings.json`): `video`, `faces`, `models` - each `"auto"` (the card
when `nvidia-smi` lists one; a machine without an NVIDIA card works on the CPU, without
warnings), `"off"` (CPU, no warning) or `"on"` (always try the card); `yield_to_interactive`
(true), `quiet_seconds` (2.0). `llamacpp.home_model` (`"gemma-4"`): the model other programs on this machine expect to
find loaded; `""` to leave the server as it is. `REELSTUDIO_GPU=off` in the environment switches
all three to the CPU for one run (the tests do this), `REELSTUDIO_YIELD=off` the waiting.
`./launch.sh --doctor` has a line for the card's video encoder and decoder.

**Not on the card, on purpose:** the animated overlay clips (lossless with transparency - the
card's encoders have no transparency and its decoder does not read that format), sound-only
ffmpeg runs, and the 360 projection itself (ffmpeg's `v360` filter; only the decoding before it
and the encoding after it moved, which is why a 360 Reframe still uses about half the CPU it did).

**Measured** on shoot 079 (RTX 5080 16 GB, 20 cores, 2026-12-21; one 61 s clip of 360 footage and
its 42 s reel; SSIM / PSNR against a lossless render of the same pictures):

| | CPU (`gpu.* = off`) | GPU (default) |
|---|---|---|
| Reframe, whole step: wall / CPU / memory | 49.1 s / 1533% (752 CPU-s) / 3.6 GB | **42.2 s / 670% (283 CPU-s)** / 4.3 GB |
| Reframe, the render alone (same camera path) | 26.0 s / 1656% (430 CPU-s) / 2.7 GB | **22.7 s / 966% (219 CPU-s)** / 2.6 GB |
| ... picture: SSIM / PSNR / file | 0.9868 / 46.15 dB / 170 MB (x264 fast, CRF 17) | 0.9858 / 46.74 dB / 145 MB (NVENC, CQ 19) |
| Render (melt): wall / CPU / memory | 16.9 s / 1253% (212 CPU-s) / 2.5 GB | **15.8 s / 272% (43 CPU-s)** / 2.3 GB |
| ... picture: SSIM / PSNR / file | 0.9903 / 46.08 dB / 70 MB (x264 medium, CRF 19) | 0.9920 / 48.24 dB / 75 MB (NVENC, CQ 21) |
| Card while it works: decoder / encoder / memory | - | 23% (peak 44%) / 7-12% (peak 21%) / 1.0-2.3 GB beside or instead of the model |

The camera path the two ways find is the same (same shots; view direction within 0.04°). Ingest
of the whole 12.4 min recording takes 9.5 s and Transcribe 16.2 s (WhisperX on the card, as
before). The time saved is modest; what changes is who does the work: a render now leaves 17 of
20 cores to whatever else is running.

### Running it at the lowest priority
`deploy/reelstudio.service.d/priority.conf` makes the systemd **user** service the last in line
for the CPU and the disk (`Nice=19`, `CPUWeight=idle`, `IOSchedulingClass=idle`): everything it
starts - ffmpeg, melt, WhisperX - inherits that. It is not installed for you:
```
mkdir -p ~/.config/systemd/user/reelstudio.service.d
cp deploy/reelstudio.service.d/priority.conf ~/.config/systemd/user/reelstudio.service.d/
systemctl --user daemon-reload && systemctl --user restart reelstudio
systemctl --user show reelstudio -p Nice -p CPUWeight -p IOSchedulingClass    # check
```
Undo: delete the copied file, then the same `daemon-reload` and `restart`. (The model server is
a separate program and keeps its own priority.)

## Fixing mistakes
- **In Kdenlive:** "Open in Kdenlive" in the GUI → edit → render from Kdenlive, or save and
  re-run *Render* in ReelStudio (it renders the saved .kdenlive). Re-running any step
  **before** Render rebuilds the project and overwrites hand edits in Kdenlive.
- **Override the AI:** edit a plot's `middle` / `ending` ids in the clip's `plots.json` and
  re-run its reel from *Pace & Cut*, or edit the reel's `cuts.json` (`force_keep`, `llm_removed`, set `"locked": true`),
  `crop_track.json` (`"locked": true`) or `overlay_plan.json`, then "Re-run from here" on
  the next step.

## Settings
`config/settings.json` holds the **defaults** and is never written by the app. Your own changes
- the model and THINK choices you make in the GUI, and anything you write by hand - go in
**`config/settings.local.json`** (created on first change, ignored by git), which only needs
the keys you change, e.g. `{"target_seconds": 45, "captions": {"y": 1300}}`. Delete it to go
back to the defaults.

`target_seconds` (60), `plots` (`max` 3 per clip, `min_seconds`-`max_seconds` 45-90, hook
`hook_min`-`hook_max` 2-5 s), `cutting.max_pause` / `pause_target` / `beat`, filler list, overlay spacing (2-5 s), max
full-screen cutaways, `keys.pexels` (optional free key for more photos), `llamacpp.base_url`
(http://127.0.0.1:8080). To add a model: add a `[name]` section to models.ini (model + mmproj for vision)
and restart `llama-server`.
- `captions`: `y` (vertical centre, 1400 of 1920), `font_size`, `max_words` / `max_chars`
  per line. No bar or box behind the words (black outline only). Captions stay at `y`, except during a split, when they sit just under the panel.
- `overlays.min_relevance` / `min_quality` (0-10): how strict the vision check is;
  `candidates_per_slot`: how many images it compares per window; `max_terminal` (2): terminal
  inserts per video; `max_fullscreen` (2): full screens per video, pictures and diagrams
  together; `pace`: `"auto"` (the model picks per reel), `"focus"` (one overlay at a time,
  at least 2.5 s each) or `"fast"` (up to two at once, at least 1.5 s each) - see
  *Readable overlays*.
- `motion`: `enabled` (animated clips on/off — off = still PNGs + `.ass` subtitles as before),
  `overlays`, `captions` (animate each part separately).
- `insta360`: see *Insta360 footage* above. `gpu` and `llamacpp.home_model`: see *GPU first*.
- `fps` (30), `server.port`, `comfyui.base_url` / `comfyui.autostart`, `split`
  (`max_clips`, clip length `min_raw`-`max_raw`; a recording under 2 x `min_raw` is one clip).
- `server.host` (127.0.0.1 = this computer only) and `server.allowed_hosts`. ReelStudio has no
  login, so it only answers its own page: requests from other websites, and requests that reach
  it under a host name it does not know, are refused. To use it from another device, set
  `server.host` to `0.0.0.0` and open it by IP address (`http://192.168.x.x:8765`); to open it by
  a name (`http://studio.lan:8765`), list the name: `"allowed_hosts": ["studio.lan"]`. Anyone on
  that network can then use it - only do this on a network you trust.
- `llamacpp.unload_before_gpu_steps` (free VRAM before WhisperX / FLUX),
  `llamacpp.desktop_reserve_mb` (1200: how much VRAM other programs may hold for the GPU to
  count as free), `llamacpp.min_gpu_share` (0.6: a model that got less of the GPU than this
  *while other programs were holding VRAM* is reloaded once), `llamacpp.max_tokens`.

## Tests
```
uv pip install --python .venv/bin/python -r requirements-dev.txt   # once
.venv/bin/python -m pytest                 # everything, about 3 minutes
.venv/bin/python -m pytest -m "not e2e and not browser"    # the fast part, under a minute
```
No GPU, no network and no full install are needed. On a machine without `./setup.sh`:
```
python3 -m venv .venv
.venv/bin/pip install -r requirements-core.txt -r requirements-dev.txt
.venv/bin/python -m playwright install chromium      # for the GUI and motion tests
.venv/bin/python -m pytest
```
The tests never touch your `Inbox/`, `Projects/`, `Finished/` or settings: they run on throwaway
folders. Parts that need a tool this machine lacks (melt, Chromium, bash) are skipped with the reason.

| File | What it proves |
|---|---|
| `test_invariants.py`, `test_motion.py`, `test_speaker.py`, `test_split.py`, `test_overlay_*.py`, `test_layout_rules.py`, `test_diagram_fit.py`, `test_sweeps.py`, `test_audit.py`, `test_llm.py` | The timing / geometry / text **math**: every invariant in the docstrings, against hundreds of random inputs (Hypothesis). |
| `test_plot.py`, `test_pace.py`, `test_plots_api.py` | **Plots and pacing**: every rule of a plot (hook lines, order, length, near duplicates, weak endings, the call to action) and of the cut (pauses kept, no cut inside a word, the teaser's words mapped twice) against random recordings; the Plot and Pace & Cut steps with a fake model; pick / render anyway / plan again through the API; and that looking at a reel made before plots existed changes no file. |
| `test_server_api.py` | Every HTTP call the browser makes, on the real server: missing folders, bad input, path traversal, no desktop, no GPU, a broken settings file. |
| `test_state_and_queue.py`, `test_settings.py` | Project files under concurrent writes; the job queue (one job at a time, no duplicates, renames); defaults + your local settings. |
| `test_stop.py`, `test_gui_stop.py` (`-m browser`) | The **STOP** button (`app/cancel.py`, invariants C1-C5 and ST1-ST6): a stopped job's programs are gone within seconds even when they ignore SIGTERM, the next job starts, nothing stopped ever runs, half-made outputs are dropped and raw footage is not; any mix of submit and stop against a model of the queue; and in the browser, a real hour-long ingest stopped by clicking. |
| `test_gpu.py`, `test_faces.py`, `test_gui_warnings.py` (`-m browser`) | **GPU first** (`app/gpu.py`, `app/faces.py`): which encoder and settings for which picture, the CPU fallback always ends in a result plus exactly one warning (and a stop is never swallowed), the memory estimate against the measured cases, "interactive wins" against a fake model server that is busy for somebody else (wait, sleep the running ffmpeg, go on, STOP during the wait), the home model put back after a step, a failure and a stop; YuNet by PyTorch against OpenCV's; the warning line on the step's card in the browser. All without a card. `REELSTUDIO_TEST_GPU=1 pytest tests/test_gpu_real.py` runs the same rules on the real card (NVDEC pixels equal to the CPU's, NVENC as close to the source as x264, HEVC above 4096, a forced encoder failure). |
| `test_llm_server.py` | The LLM layer against a fake llama.cpp server: no `nvidia-smi`, a plain server, other model names, a busy GPU, streaming. |
| `test_pipeline_e2e.py` (`-m e2e`) | **All 15 steps for real** - ffmpeg, OpenCV, headless Chromium, melt - on a generated clip; only WhisperX and the LLM are replaced by canned answers. Also: missing tools, no browser, corrupt footage. |
| `test_gui.py` (`-m browser`) | The GUI in headless Chromium: review, approve, reject, captions, settings, live errors, the setup banner. |
| `test_gui_interactions.py` (`-m browser`) | **Every interaction, including when things go wrong**: failed saves, Cancel, double clicks, a late answer for another project, server pushes while typing, hostile text in project files, hand-edited `cuts.json`, keyboard-only use, focus in the live dialog, contrast, 320 px width, no outside hosts. Written to `docs/testing/frontend-test-agent.md`. |
| `test_planner.py`, `test_planner_api.py` | The **post planner**: its scheduling rules against random schedules, then the routes on the real server - approve, move, platforms, posting when due (with a fake uploader; nothing is ever sent), unapprove; a damaged `schedule.json` is never overwritten and nothing is posted from it; bad requests and settings give a reason, not a 5xx. |
| `test_gui_planner.py` (`-m browser`) | The POST PLANNER tab in headless Chromium: the calendar, keyboard-only use, drag and drop, failed saves put the control back, hostile text, a calendar that cannot load, contrast, 320 px width, no outside hosts. |
| `test_transfer.py`, `test_gui_transfer.py` (`-m browser`) | **Videos in from another device, reels out**: upload names against random text (always one plain video file inside `Inbox/`), an upload arrives whole or not at all (cancelled, cut off, too big, disk full), never replaces a file, another site cannot upload; downloads carry the reel's title. In the browser: pick, progress, cancel, refusals, download from review and from the planner, 320 px. |
| `test_server_guard.py` | The server answers only its own page: other sites cannot press buttons or read the live stream, unknown host names are refused, hardening headers on every response, one video = one project. |
| `test_backend_robustness.py` | **The back end when its inputs are wrong**: every route fuzzed with malformed paths and bodies (no 5xx), a damaged `project.json` is never overwritten and never stops the server, a failed job always ends as "error" with the reason, an interrupted move of raw footage is finished on the next run, odd ffprobe / image-API answers, oversized downloads, one clip made once. Written to `docs/testing/backend-test-agent.md`. |
| `test_launcher.py`, `test_scripts.py` (`-m scripts`), `test_doctor.py` | Starting and stopping the server; `setup.sh` / `launch.sh` / `stop.sh` / `install_launcher.sh` in a sandbox with stub programs (re-runs, half-finished installs, failed downloads, paths with spaces); every doctor check. |

**What the tests cannot cover** (no GPU in CI; the suite itself runs with `REELSTUDIO_GPU=off`):
WhisperX transcription quality, FLUX image generation, the vision check, the card's video
encoder and decoder, and the VRAM hand-over between llama.cpp, WhisperX and ComfyUI. After
changing those, run `REELSTUDIO_TEST_GPU=1 pytest tests/test_gpu_real.py` and one real video
through on the GPU machine.

### Math first
All timing/geometry math lives in pure functions (`app/timing.py`, `app/motion_math.py`, `app/layout_rules.py`, `graphics.place`, `graphics._fit`),
each with its invariants written in the docstring, e.g. *E1: end_i <= start_(i+1) - one caption on
screen at a time*, *G2: a window never touches the zone from eyes to mouth - or there is no window (then the screen is split)*. Steps only call
these functions. New features: write the invariant first, then the property test, then the code.

## Known limits (draft)
- Built on one machine (Ubuntu, NVIDIA 16 GB). Other setups are covered by automatic tests
  without a GPU (see *Which machines it runs on*), not by real GPU runs.
- No pinned dependency versions yet: a fresh install gets today's WhisperX / PyTorch / ComfyUI.
  The weekly `fresh install` check catches breakage; commit a `constraints.txt` from a working
  machine to pin them (see Troubleshooting).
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
