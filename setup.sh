#!/usr/bin/env bash
# ReelStudio installer: safe to re-run (skips what already exists).
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$PWD"
log() { printf '\n\033[1;31m==>\033[0m %s\n' "$*"; }
fetch() { # url dest  (resumable, skips if present)
  [ -s "$2" ] && { echo "have $(basename "$2")"; return; }
  mkdir -p "$(dirname "$2")"; curl -fL --retry 3 -C - -o "$2.part" "$1" && mv "$2.part" "$2"; }

# ---------------------------------------------------------------- uv + app venv
if ! command -v uv >/dev/null && [ ! -x "$HOME/.local/bin/uv" ]; then
  log "installing uv (Python manager)"; curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$PATH"

log "app environment (.venv, Python 3.11)"
[ -d .venv ] || uv venv --python 3.11 .venv
# RTX 50xx (Blackwell, sm_120) needs CUDA 12.8 builds of torch
uv pip install --python .venv torch torchaudio --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv -r requirements.txt \
  --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match

# ---------------------------------------------------------------- assets
log "fonts + face model"
fetch "https://github.com/google/fonts/raw/main/ofl/anton/Anton-Regular.ttf" assets/fonts/Anton-Regular.ttf
fetch "https://github.com/google/fonts/raw/main/ofl/jetbrainsmono/JetBrainsMono%5Bwght%5D.ttf" assets/fonts/JetBrainsMono.ttf
fetch "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx" assets/models/yunet.onnx
mkdir -p "$HOME/.local/share/fonts"
cp -n assets/fonts/*.ttf "$HOME/.local/share/fonts/" && fc-cache -f >/dev/null   # libass/Kdenlive find them
log "voice model (tells speakers apart for the 9:16 reframe, ~25 MB, open licence)"
.venv/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('pyannote/wespeaker-voxceleb-resnet34-LM')" \
  || echo "  voice model download failed - reframe will follow mouth motion only"

# ---------------------------------------------------------------- ComfyUI + FLUX.1-schnell
log "ComfyUI (image generation)"
C=vendor/ComfyUI
[ -d $C ] || git clone --depth 1 https://github.com/comfyanonymous/ComfyUI $C
[ -d $C/custom_nodes/ComfyUI-GGUF ] || git clone --depth 1 https://github.com/city96/ComfyUI-GGUF $C/custom_nodes/ComfyUI-GGUF
[ -d $C/.venv ] || uv venv --python 3.12 $C/.venv
uv pip install --python $C/.venv torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
uv pip install --python $C/.venv -r $C/requirements.txt -r $C/custom_nodes/ComfyUI-GGUF/requirements.txt \
  --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match

log "FLUX.1-schnell weights (~16 GB, resumable)"
fetch https://huggingface.co/city96/FLUX.1-schnell-gguf/resolve/main/flux1-schnell-Q6_K.gguf $C/models/unet/flux1-schnell-Q6_K.gguf
fetch https://huggingface.co/comfyanonymous/flux_text_encoders/resolve/main/t5xxl_fp8_e4m3fn.safetensors $C/models/clip/t5xxl_fp8_e4m3fn.safetensors
fetch https://huggingface.co/comfyanonymous/flux_text_encoders/resolve/main/clip_l.safetensors $C/models/clip/clip_l.safetensors
fetch https://huggingface.co/Comfy-Org/Lumina_Image_2.0_Repackaged/resolve/main/split_files/vae/ae.safetensors $C/models/vae/ae.safetensors

# ---------------------------------------------------------------- screenshots
log "headless Chromium for page screenshots"
.venv/bin/python -m playwright install chromium

chmod +x launch.sh install_launcher.sh 2>/dev/null || true
log "done. Next: ./install_launcher.sh  (adds ReelStudio to your desktop + app grid)"
