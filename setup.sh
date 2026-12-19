#!/usr/bin/env bash
# ReelStudio installer for Linux and macOS (Windows: run it inside WSL2 - see README).
# Safe to re-run: it skips what is already there and repairs what was left half-done.
#
# Options (environment variables):
#   TORCH_INDEX=<url>|default   which PyTorch build to install. Chosen automatically:
#                               NVIDIA GPU -> CUDA 12.8 wheels, macOS -> default wheels (Metal),
#                               anything else -> CPU wheels
#   WITH_COMFYUI=1|0            install ComfyUI + FLUX.1-schnell (~20 GB). Default: only when an
#                               NVIDIA GPU (or a Mac) is present
#   SKIP_MODELS=1               install the programs but download no model weights (for testing)
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$PWD"
log()  { printf '\n\033[1;31m==>\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m  ! %s\033[0m\n' "$*"; }
die()  { printf '\n\033[1;31mERROR:\033[0m %s\n' "$*" >&2; exit 1; }
have() { command -v "$1" >/dev/null 2>&1; }

OS="$(uname -s)"
case "$OS" in
  Linux|Darwin) ;;
  *) die "setup.sh runs on Linux and macOS. On Windows, install WSL2 (wsl --install), open Ubuntu and run it there - see README, 'Windows'." ;;
esac

install_cmd() { # packages... -> the command for this machine's package manager
  if [ "$OS" = Darwin ]; then echo "brew install $*"
  elif have apt; then echo "sudo apt install $*"
  elif have dnf; then echo "sudo dnf install $*"
  elif have pacman; then echo "sudo pacman -S $*"
  else echo "install: $*"; fi
}

# ---------------------------------------------------------------- before downloading anything
log "checking this machine"
for t in git curl; do
  have "$t" || die "$t is not installed. Install it first:  $(install_cmd "$t")"
done
MISSING=""
have ffmpeg || MISSING="$MISSING ffmpeg"
have melt || { [ "$OS" = Darwin ] && [ -x /Applications/kdenlive.app/Contents/MacOS/melt ]; } || MISSING="$MISSING melt"
if [ -n "$MISSING" ]; then
  if [ "$OS" = Darwin ]; then HINT="brew install ffmpeg && brew install --cask kdenlive"
  else HINT="$(install_cmd ffmpeg fontconfig kdenlive melt frei0r-plugins)"; fi
  warn "not installed yet:$MISSING - ReelStudio needs them to make a reel. Install with:"
  warn "  $HINT"
fi

GPU=none
if have nvidia-smi && nvidia-smi >/dev/null 2>&1; then GPU=nvidia
elif [ "$OS" = Darwin ]; then GPU=apple; fi
case "$GPU" in
  nvidia) echo "NVIDIA GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -n 1)" ;;
  apple)  echo "macOS: PyTorch will use Metal where it can (experimental - see README)" ;;
  none)   warn "no NVIDIA GPU found: installing CPU builds. WhisperX will be slow, FLUX images are skipped."
          warn "Use Claude for the LLM steps (README, 'Without an NVIDIA GPU')." ;;
esac

if [ -z "${TORCH_INDEX:-}" ]; then
  case "$GPU" in
    nvidia) TORCH_INDEX="https://download.pytorch.org/whl/cu128" ;;  # RTX 50xx (sm_120) needs CUDA 12.8 builds
    apple)  TORCH_INDEX="default" ;;
    none)   TORCH_INDEX="https://download.pytorch.org/whl/cpu" ;;
  esac
fi
if [ -z "${WITH_COMFYUI:-}" ]; then
  if [ "$GPU" = none ]; then WITH_COMFYUI=0; else WITH_COMFYUI=1; fi
fi
SKIP_MODELS="${SKIP_MODELS:-0}"

NEED_GB=8
if [ "$WITH_COMFYUI" = 1 ] && [ "$SKIP_MODELS" != 1 ]; then NEED_GB=30; fi
FREE_GB=$(df -Pk "$ROOT" | awk 'NR==2 {print int($4/1048576)}')
if [ "${FREE_GB:-0}" -lt "$NEED_GB" ]; then
  die "only ${FREE_GB} GB free on this disk; the install needs about ${NEED_GB} GB. Free some space and run ./setup.sh again."
fi

fetch() { # url dest  (resumable, skips if present)
  if [ -s "$2" ]; then echo "have $(basename "$2")"; return 0; fi
  mkdir -p "$(dirname "$2")"
  local code
  code=$(curl -sS -L --retry 3 -C - -o "$2.part" -w '%{http_code}' "$1") || true
  case "$code" in
    2*) mv "$2.part" "$2" ;;
    416) [ -s "$2.part" ] || die "download failed (HTTP 416): $1"
         mv "$2.part" "$2" ;;      # "range not satisfiable": the .part was already complete
    *) die "download failed (HTTP ${code:-?}): $1
Run ./setup.sh again - downloads resume where they stopped." ;;
  esac
}

# the PyTorch index to add to every install (nothing for the default one)
INDEX_ARGS=()
if [ "$TORCH_INDEX" != default ]; then
  INDEX_ARGS=(--extra-index-url "$TORCH_INDEX" --index-strategy unsafe-best-match)
fi
# constraints.txt (optional, in the repo): the exact package versions of a machine that works
CONSTRAINTS=()
if [ -f constraints.txt ]; then
  echo "using the known-good package versions in constraints.txt"
  CONSTRAINTS=(-c constraints.txt)
fi

make_venv() { # dir python-version   (re-creates one that a stopped install left broken)
  if [ -e "$1" ] && ! "$1/bin/python" -c 'import sys' >/dev/null 2>&1; then
    warn "$1 is incomplete or was moved - creating it again"
    rm -rf "$1"
  fi
  [ -d "$1" ] || uv venv --python "$2" "$1"
}

clone() { # url dir   (re-clones one that a stopped install left broken)
  if [ -e "$2" ] && ! git -C "$2" rev-parse HEAD >/dev/null 2>&1; then
    warn "$2 is an incomplete download - fetching it again"
    rm -rf "$2"
  fi
  [ -d "$2" ] || git clone --depth 1 "$1" "$2"
}

install_torch() { # venv-python packages...
  local py="$1"; shift
  if [ "$TORCH_INDEX" = default ]; then uv pip install --python "$py" "$@"
  else uv pip install --python "$py" "$@" --index-url "$TORCH_INDEX"; fi
}

# ---------------------------------------------------------------- uv + app venv
export PATH="$HOME/.local/bin:$PATH"
if ! have uv; then
  log "installing uv (Python manager)"
  curl -LsSf https://astral.sh/uv/install.sh | sh || die "could not install uv - see https://docs.astral.sh/uv/ and run ./setup.sh again"
  have uv || die "uv was installed but is not on PATH - open a new terminal and run ./setup.sh again"
fi

log "app environment (.venv, Python 3.11)"
make_venv .venv 3.11
install_torch .venv/bin/python torch torchaudio ${CONSTRAINTS[@]+"${CONSTRAINTS[@]}"}
uv pip install --python .venv/bin/python -r requirements.txt \
  ${CONSTRAINTS[@]+"${CONSTRAINTS[@]}"} ${INDEX_ARGS[@]+"${INDEX_ARGS[@]}"}

# ---------------------------------------------------------------- assets
log "fonts + face model"
fetch "https://github.com/google/fonts/raw/main/ofl/anton/Anton-Regular.ttf" assets/fonts/Anton-Regular.ttf
fetch "https://github.com/google/fonts/raw/main/ofl/jetbrainsmono/JetBrainsMono%5Bwght%5D.ttf" assets/fonts/JetBrainsMono.ttf
fetch "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx" assets/models/yunet.onnx
if [ "$OS" = Darwin ]; then FONT_DIR="$HOME/Library/Fonts"; else FONT_DIR="$HOME/.local/share/fonts"; fi
mkdir -p "$FONT_DIR"
for f in assets/fonts/*.ttf; do
  [ -e "$FONT_DIR/$(basename "$f")" ] || cp "$f" "$FONT_DIR/"
done
if have fc-cache; then fc-cache -f >/dev/null 2>&1 || true        # libass/Kdenlive find them
else warn "fc-cache not found (package: fontconfig) - Kdenlive may not see the fonts until you log in again"; fi

if [ "$SKIP_MODELS" != 1 ]; then
  log "voice model (tells speakers apart for the 9:16 reframe, ~25 MB, open licence)"
  .venv/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('pyannote/wespeaker-voxceleb-resnet34-LM')" \
    || warn "voice model download failed - reframe will follow mouth motion only"
fi

# ---------------------------------------------------------------- ComfyUI + FLUX.1-schnell
if [ "$WITH_COMFYUI" = 1 ]; then
  log "ComfyUI (image generation)"
  C=vendor/ComfyUI
  mkdir -p vendor
  clone https://github.com/comfyanonymous/ComfyUI "$C"
  clone https://github.com/city96/ComfyUI-GGUF "$C/custom_nodes/ComfyUI-GGUF"
  make_venv "$C/.venv" 3.12
  install_torch "$C/.venv/bin/python" torch torchvision torchaudio
  uv pip install --python "$C/.venv/bin/python" -r "$C/requirements.txt" \
    -r "$C/custom_nodes/ComfyUI-GGUF/requirements.txt" ${INDEX_ARGS[@]+"${INDEX_ARGS[@]}"}

  if [ "$SKIP_MODELS" != 1 ]; then
    log "FLUX.1-schnell weights (~16 GB, resumable)"
    fetch https://huggingface.co/city96/FLUX.1-schnell-gguf/resolve/main/flux1-schnell-Q6_K.gguf "$C/models/unet/flux1-schnell-Q6_K.gguf"
    fetch https://huggingface.co/comfyanonymous/flux_text_encoders/resolve/main/t5xxl_fp8_e4m3fn.safetensors "$C/models/clip/t5xxl_fp8_e4m3fn.safetensors"
    fetch https://huggingface.co/comfyanonymous/flux_text_encoders/resolve/main/clip_l.safetensors "$C/models/clip/clip_l.safetensors"
    fetch https://huggingface.co/Comfy-Org/Lumina_Image_2.0_Repackaged/resolve/main/split_files/vae/ae.safetensors "$C/models/vae/ae.safetensors"
  fi
else
  log "skipping ComfyUI + FLUX (no NVIDIA GPU; WITH_COMFYUI=1 ./setup.sh installs it anyway)"
  echo "In the GUI, set the Overlays model to 'none' - reels then use web photos, terminals and diagrams."
fi

# ---------------------------------------------------------------- screenshots
log "headless Chromium (motion graphics, page screenshots)"
.venv/bin/python -m playwright install chromium \
  || warn "Chromium could not be installed - overlays and captions will not be animated (the reel is still made)"

chmod +x launch.sh stop.sh install_launcher.sh 2>/dev/null || true

# what got installed, for comparing a machine that works with one that does not
mkdir -p .reelstudio
{ echo "# installed by setup.sh on $(date '+%Y-%m-%d %H:%M') - $OS, GPU: $GPU, torch index: $TORCH_INDEX"
  uv pip freeze --python .venv/bin/python 2>/dev/null || true
  if [ -d vendor/ComfyUI/.git ]; then echo "# ComfyUI $(git -C vendor/ComfyUI rev-parse HEAD)"; fi
} > .reelstudio/installed-versions.txt || true

log "checking the install (./launch.sh --doctor shows this again any time)"
.venv/bin/python -m app.doctor || true

log "done. Next: fix any FAIL line above, start llama-server (README, Install step 3), then ./launch.sh"
