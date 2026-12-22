"""Minimal ComfyUI API client for FLUX.1-schnell (GGUF)."""
from __future__ import annotations

import io
import random
import subprocess
import time
import uuid

import requests
from PIL import Image

from . import procs
from .core import ROOT, STATE_DIR, load_settings

COMFY_DIR = ROOT / "vendor" / "ComfyUI"


def _base() -> str:
    return load_settings()["comfyui"]["base_url"].rstrip("/")


def alive() -> bool:
    try:
        return requests.get(f"{_base()}/system_stats", timeout=2).ok
    except Exception:
        return False


def _pid_file():
    return STATE_DIR / "comfyui.pid"


def cpu_device(stats) -> str | None:
    """Pure: what ComfyUI computes on when that is NOT a graphics card, from its GET
    /system_stats answer ({"devices": [{"name": "cuda:0 ...", "type": "cuda"}, ...]}); None when
    a card is among its devices - or when the answer does not say (then nothing is claimed).
    Invariant CD1 (tests/test_gpu.py): total; a name only when every listed device is a CPU."""
    devices = stats.get("devices") if isinstance(stats, dict) else None
    if not isinstance(devices, list) or not devices:
        return None
    kinds = [str(d.get("type", "")).lower() if isinstance(d, dict) else "" for d in devices]
    if any(k and k != "cpu" for k in kinds) or not all(kinds):
        return None
    first = devices[0]
    return str(first.get("name") or "cpu")


def warn_if_cpu(log=print) -> None:
    """ComfyUI falls back to the CPU by itself when it finds no usable card, and only says so
    in its own log. Here it is said where it is seen (app/gpu.py: never silent)."""
    from . import gpu
    try:
        name = cpu_device(requests.get(f"{_base()}/system_stats", timeout=5).json())
    except (requests.RequestException, ValueError):
        return
    if name:
        gpu.cpu_only("models", "images are generated", f"ComfyUI found no graphics card it can use (its device: {name}) "
                     f"- see {STATE_DIR / 'comfyui.log'}", log)


def ensure_running(log=print) -> None:
    """ComfyUI answering - started if need be - and a warning when it computes on the CPU."""
    _ensure_running(log)
    warn_if_cpu(log)


def _ensure_running(log=print) -> None:
    if alive():
        return
    if not load_settings()["comfyui"].get("autostart", True):
        raise RuntimeError(f"ComfyUI is not running at {_base()} and comfyui.autostart is off - start it "
                           "yourself, or set this step's model to 'none'")
    py = procs.venv_python(COMFY_DIR / ".venv")
    if not py.exists():
        raise RuntimeError("ComfyUI is not installed (image generation) - run ./setup.sh again, or set "
                           "the Overlays model to 'none' in the GUI to make reels without AI images")
    port = _base().rsplit(":", 1)[-1]
    log("starting ComfyUI…")
    proc = procs.spawn_detached([str(py), "main.py", "--listen", "127.0.0.1", "--port", port],
                                COMFY_DIR, STATE_DIR / "comfyui.log")
    procs.write_pid(_pid_file(), proc.pid)
    for _ in range(180):
        if alive():
            log("ComfyUI ready")
            return
        if proc.poll() is not None:           # it died: do not wait three minutes to say so
            break
        time.sleep(1)
    raise RuntimeError(f"ComfyUI did not start - see {STATE_DIR / 'comfyui.log'}")


def _our_pids(port: str) -> list[int]:
    """The ComfyUI we started (pid file), or - for one started by an older ReelStudio - the
    process running this checkout's ComfyUI on our port."""
    pid = procs.read_pid(_pid_file())
    if pid and procs.alive(pid):
        return [pid]
    if procs.WINDOWS:
        return []
    try:
        out = subprocess.run(["pgrep", "-f", f"ComfyUI/.venv/bin/python main.py.*--port {port}"],
                             capture_output=True, text=True).stdout.split()
    except OSError:
        return []
    return [int(x) for x in out if x.isdigit()]


def free(log=print, timeout: float = 30) -> None:
    """Give ALL of its VRAM back: ComfyUI's /free leaves the CUDA context and cache behind,
    which made llama.cpp load models half on the CPU. So we stop the process; it restarts
    by itself (ensure_running) the next time FLUX is needed."""
    try:
        requests.post(f"{_base()}/free", json={"unload_models": True, "free_memory": True}, timeout=10)
    except Exception:
        pass
    pids = _our_pids(_base().rsplit(":", 1)[-1])
    for pid in pids:
        procs.terminate(pid, timeout)
    _pid_file().unlink(missing_ok=True)
    if pids:
        log("ComfyUI stopped (VRAM fully released)")


def flux_workflow(prompt: str, w: int, h: int, seed: int) -> dict:
    return {
        "1": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": "flux1-schnell-Q6_K.gguf"}},
        "2": {"class_type": "DualCLIPLoader", "inputs": {
            "clip_name1": "t5xxl_fp8_e4m3fn.safetensors", "clip_name2": "clip_l.safetensors", "type": "flux"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": "ae.safetensors"}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["2", 0]}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": ["2", 0]}},
        "6": {"class_type": "EmptySD3LatentImage", "inputs": {"width": w, "height": h, "batch_size": 1}},
        "7": {"class_type": "KSampler", "inputs": {
            "model": ["1", 0], "positive": ["4", 0], "negative": ["5", 0], "latent_image": ["6", 0],
            "seed": seed, "steps": 4, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple",
            "denoise": 1.0}},
        "8": {"class_type": "VAEDecode", "inputs": {"samples": ["7", 0], "vae": ["3", 0]}},
        "9": {"class_type": "SaveImage", "inputs": {"images": ["8", 0], "filename_prefix": "reelstudio"}},
    }


def generate(prompt: str, w: int, h: int, seed: int | None = None, timeout: int = 300) -> Image.Image:
    seed = seed if seed is not None else random.randint(0, 2**31 - 1)
    wf = flux_workflow(prompt, w // 64 * 64, h // 64 * 64, seed)
    from . import audit
    audit.tool("comfyui-flux", [prompt], width=w // 64 * 64, height=h // 64 * 64, seed=seed,
               purpose="generate an AI image (prompt, size and seed reproduce it)")
    r = requests.post(f"{_base()}/prompt", json={"prompt": wf, "client_id": str(uuid.uuid4())}, timeout=30)
    if not r.ok:
        raise RuntimeError(f"ComfyUI rejected workflow: {r.text[:400]}")
    pid = r.json()["prompt_id"]
    t0 = time.time()
    while time.time() - t0 < timeout:
        hist = requests.get(f"{_base()}/history/{pid}", timeout=10).json()
        if pid in hist:
            entry = hist[pid]
            if entry.get("status", {}).get("status_str") == "error":
                raise RuntimeError(f"ComfyUI error: {entry['status']}")
            for node in entry.get("outputs", {}).values():
                for im in node.get("images", []):
                    data = requests.get(f"{_base()}/view", timeout=30, params={
                        "filename": im["filename"], "subfolder": im.get("subfolder", ""),
                        "type": im.get("type", "output")}).content
                    return Image.open(io.BytesIO(data)).convert("RGB")
        time.sleep(0.7)
    raise TimeoutError("ComfyUI generation timed out")
