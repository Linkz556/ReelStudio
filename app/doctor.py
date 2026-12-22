"""Check this machine: what ReelStudio needs, what is there, and how to fix what is not.

    ./launch.sh --doctor          (or:  .venv/bin/python -m app.doctor)

Every check answers OK, WARN (ReelStudio works, a feature is degraded) or FAIL (a step will
not run), and every WARN/FAIL comes with the command or setting that fixes it. The GUI shows
the FAILs in a banner (GET /api/doctor). Exit code: 1 when any check FAILs, else 0.
"""
from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

from . import core, tools

OK, WARN, FAIL = "ok", "warn", "fail"


@dataclass
class Check:
    name: str
    level: str
    detail: str
    fix: str = ""


def _has(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def _run(cmd: list[str], timeout: float = 20) -> tuple[int, str]:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, errors="replace")
        return p.returncode, p.stdout + p.stderr
    except (OSError, subprocess.SubprocessError) as e:
        return 127, str(e)


def _settings() -> dict | None:
    try:
        return core.load_settings()
    except core.SettingsError:
        return None


def _step_models(s: dict | None) -> dict:
    return (s or {}).get("steps", {})


# ------------------------------------------------------------------ the checks

def check_python() -> Check:
    v = sys.version_info
    if v < (3, 10):
        return Check("Python", FAIL, f"{v.major}.{v.minor} is too old (3.10 or newer is needed)",
                     "delete .venv and run ./setup.sh (it installs Python 3.11)")
    return Check("Python", OK, f"{v.major}.{v.minor}.{v.micro} at {sys.executable}")


def check_packages() -> Check:
    need = {"fastapi": "fastapi", "uvicorn": "uvicorn", "requests": "requests", "numpy": "numpy",
            "cv2": "opencv-python-headless", "PIL": "pillow"}
    lacking = [pkg for mod, pkg in need.items() if not _has(mod)]
    if lacking:
        return Check("Python packages", FAIL, "missing: " + ", ".join(lacking),
                     "run ./setup.sh again (it stops at the first error - read that error)")
    return Check("Python packages", OK, "fastapi, uvicorn, requests, numpy, opencv, pillow")


def check_settings() -> Check:
    try:
        s = core.load_settings()
    except core.SettingsError as e:
        return Check("Settings", FAIL, str(e), "fix or delete the file named above")
    lacking = [k for k in ("server", "steps", "fps", "target_seconds", "cutting", "captions",
                           "overlays", "style", "keys", "comfyui") if k not in s]
    if lacking:
        return Check("Settings", FAIL, f"config/settings.json lacks: {', '.join(lacking)}",
                     "restore it with `git checkout config/settings.json`")
    local = " + your settings.local.json" if core.LOCAL_CONFIG.exists() else ""
    return Check("Settings", OK, f"config/settings.json{local}")


def check_folders() -> Check:
    for d in (core.INBOX, core.PROJECTS, core.FINISHED, core.STATE_DIR):
        try:
            d.mkdir(parents=True, exist_ok=True)
            probe = d / ".write-test"
            probe.write_text("x")
            probe.unlink()
        except OSError as e:
            return Check("Data folders", FAIL, f"cannot write to {d}: {e}",
                         "fix the folder's permissions, or set REELSTUDIO_HOME to a folder you own")
    return Check("Data folders", OK, str(core.DATA))


def check_disk(min_gb: float = 10.0) -> Check:
    free = shutil.disk_usage(core.DATA).free / 1e9
    if free < min_gb:
        return Check("Disk space", WARN, f"only {free:.0f} GB free on the disk holding {core.DATA}",
                     "each reel needs 1-3 GB while it is being made; free some space")
    return Check("Disk space", OK, f"{free:.0f} GB free")


def check_port() -> Check:
    from . import launcher
    try:
        host, port, url = launcher.address()
    except Exception as e:
        return Check("Server port", FAIL, f"cannot read server.port: {e}", "see the Settings check")
    p = launcher.ping(url)
    if p is not None:
        if launcher._ours(p):
            return Check("Server port", OK, f"{port} (ReelStudio is running)")
        return Check("Server port", FAIL, f"{port} is used by another ReelStudio ({p.get('root')})",
                     f'stop it, or put {{"server": {{"port": {port + 1}}}}} in config/settings.local.json')
    if launcher.port_in_use("127.0.0.1", port):
        return Check("Server port", FAIL, f"{port} is used by another program",
                     f'put {{"server": {{"port": {port + 1}}}}} in config/settings.local.json')
    return Check("Server port", OK, f"{port} is free")


def check_ffmpeg() -> Check:
    lacking = [t for t in ("ffmpeg", "ffprobe") if not tools.find(t)]
    if lacking:
        return Check("ffmpeg", FAIL, f"{' and '.join(lacking)} not found on PATH", tools.install_hint("ffmpeg"))
    code, out = _run([tools.find("ffmpeg"), "-hide_banner", "-encoders"])
    lacking = [e for e in ("libx264", "aac", "qtrle") if f" {e} " not in out]
    if lacking:
        return Check("ffmpeg", FAIL, f"this ffmpeg build lacks the encoder(s): {', '.join(lacking)}",
                     "install your distribution's full ffmpeg package: " + tools.install_hint("ffmpeg"))
    code, out = _run([tools.find("ffmpeg"), "-hide_banner", "-filters"])
    if code == 0 and " v360 " not in out:           # only needed for Insta360 360 footage (.insv / .lrv)
        return Check("ffmpeg", WARN, "this ffmpeg build lacks the v360 filter: Insta360 360° footage cannot be read",
                     "ordinary videos work; for .insv files install ffmpeg 4.3 or newer: " + tools.install_hint("ffmpeg"))
    return Check("ffmpeg", OK, tools.find("ffmpeg"))


def check_melt() -> Check:
    melt = tools.find("melt")
    if not melt:
        return Check("melt (final render)", FAIL, tools.missing_message("melt"), tools.install_hint("melt"))
    lacking = tools.melt_missing_plugins(melt)
    if lacking:
        return Check("melt (final render)", FAIL,
                     f"{melt} lacks {', '.join(lacking)} - reels would render black behind the captions",
                     tools.install_hint("melt"))
    return Check("melt (final render)", OK, melt)


def check_kdenlive() -> Check:
    if tools.find("kdenlive"):
        return Check("Kdenlive", OK, tools.find("kdenlive"))
    return Check("Kdenlive", WARN, "not found - reels are still rendered, but OPEN IN KDENLIVE will not work",
                 tools.install_hint("kdenlive"))


def check_fonts() -> Check:
    lacking = [f for f in ("Anton-Regular.ttf", "JetBrainsMono.ttf") if not (core.FONTS / f).is_file()]
    if lacking:
        return Check("Fonts", FAIL, f"missing from assets/fonts: {', '.join(lacking)}",
                     "restore them with `git checkout assets/fonts`")
    fc = shutil.which("fc-list")
    if fc:
        code, out = _run([fc, ":", "family"])
        if code == 0 and "Anton" not in out:
            return Check("Fonts", WARN, "Anton is not installed for this user - subtitle-style captions "
                         "(motion graphics off) and Kdenlive would use another font",
                         "run ./setup.sh again (it copies the fonts to ~/.local/share/fonts)")
    return Check("Fonts", OK, "Anton, JetBrains Mono")


def check_chromium(launch: bool = True) -> Check:
    name = "Headless Chromium (motion graphics)"
    fix = f"{sys.executable} -m playwright install --with-deps chromium"
    if not _has("playwright"):
        return Check(name, WARN, "playwright is not installed - overlays and captions will not be animated", fix)
    if not launch:
        return Check(name, OK, "playwright installed (launch not tested)")
    code, out = _run([sys.executable, "-c",
                      "from playwright.sync_api import sync_playwright\n"
                      "with sync_playwright() as p: p.chromium.launch().close()"], timeout=60)
    if code != 0:
        last = (out.strip().splitlines() or ["unknown error"])[-1][:200]
        return Check(name, WARN, f"Chromium does not start ({last}) - overlays and captions will not be animated", fix)
    return Check(name, OK, "starts")


def check_gpu() -> Check:
    code, out = _run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"], 10)
    if code != 0 or not out.strip():
        return Check("GPU", WARN, "no NVIDIA GPU found (nvidia-smi missing or failing) - WhisperX runs on the "
                     "CPU (slow) and FLUX images are unavailable",
                     "without a GPU: set Overlays and Overlay Check to 'none' and use Claude for the LLM steps "
                     "(README, 'Without an NVIDIA GPU')")
    rows = [r.split(", ") for r in out.strip().splitlines()]
    try:
        name, mb = rows[0][0], int(float(rows[0][1]))
    except (IndexError, ValueError):
        return Check("GPU", WARN, f"could not read nvidia-smi output: {out.strip()[:80]}", "")
    more = f" (+{len(rows) - 1} more)" if len(rows) > 1 else ""
    if mb < 15000:
        return Check("GPU", WARN, f"{name}, {mb / 1024:.0f} GB{more} - less than the 16 GB the default models need",
                     "use a smaller llama.cpp model, a smaller WhisperX model (GUI), or Claude for LLM steps")
    return Check("GPU", OK, f"{name}, {mb / 1024:.0f} GB{more}")


def check_gpu_video() -> Check:
    """Can ffmpeg decode and encode on the graphics card (app/gpu.py: GPU first)? Looks only at
    what this ffmpeg was built with - the card itself is not touched."""
    name = "GPU video (NVDEC / NVENC)"
    ffmpeg = tools.find("ffmpeg")
    if not ffmpeg:
        return Check(name, WARN, "ffmpeg not found", "see the ffmpeg check")
    from . import gpu
    if not gpu.wanted("video"):
        return Check(name, OK, "switched off (settings gpu.video, or REELSTUDIO_GPU=off): video runs on the CPU")
    _, encoders = _run([ffmpeg, "-hide_banner", "-encoders"])
    _, accels = _run([ffmpeg, "-hide_banner", "-hwaccels"])
    lacking = [e for e in ("h264_nvenc", "hevc_nvenc") if f" {e} " not in encoders] + ([] if "cuda" in accels.split() else ["cuda (NVDEC)"])
    if lacking:
        return Check(name, WARN, f"this ffmpeg build lacks {', '.join(lacking)} - video is decoded and encoded on the "
                     "CPU (slower; every step that does so shows a warning)",
                     "install an ffmpeg built with NVIDIA support (Ubuntu's own ffmpeg package has it), or put "
                     '{"gpu": {"video": "off"}} in config/settings.local.json to stop the warnings')
    code, _ = _run(["nvidia-smi", "-L"], 10)
    if code != 0:
        return Check(name, WARN, "ffmpeg can use an NVIDIA card but none was found - video runs on the CPU, with a "
                     "warning on every step", 'put {"gpu": {"video": "off"}} in config/settings.local.json to stop the warnings')
    return Check(name, OK, "h264_nvenc, hevc_nvenc, cuda decoding")


def check_whisperx(s: dict | None, deep: bool = True) -> Check:
    name = "WhisperX (transcription)"
    lacking = [m for m in ("torch", "whisperx") if not _has(m)]
    if lacking:
        return Check(name, FAIL, f"not installed: {', '.join(lacking)} - Transcribe cannot run",
                     "run ./setup.sh again and read the first error it prints")
    if not deep:
        return Check(name, OK, "installed")
    code, out = _run([sys.executable, "-c",
                      "import torch, whisperx; print('RS-TORCH', torch.__version__, torch.cuda.is_available())"], 180)
    if code != 0:
        last = (out.strip().splitlines() or ["unknown error"])[-1][:200]
        return Check(name, FAIL, f"installed but does not import: {last}",
                     "delete .venv and run ./setup.sh (a half-finished install leaves broken packages)")
    marker = [line.split() for line in out.splitlines() if line.startswith("RS-TORCH")]
    version, cuda = (marker[-1][1], marker[-1][2]) if marker and len(marker[-1]) == 3 else ("?", "False")
    if cuda != "True":
        return Check(name, WARN, f"torch {version} cannot use the GPU - transcription runs on the CPU (slow)",
                     "update the NVIDIA driver, then delete .venv and run ./setup.sh")
    return Check(name, OK, f"torch {version}, CUDA available")


def check_comfyui(s: dict | None) -> Check:
    name = "ComfyUI + FLUX (AI images)"
    if _step_models(s).get("overlays", "none") == "none":
        return Check(name, OK, "not used (Overlays model is 'none')")
    from . import comfy, procs
    off = "or set the Overlays model to 'none' in the GUI"
    if not procs.venv_python(comfy.COMFY_DIR / ".venv").exists():
        return Check(name, FAIL, "vendor/ComfyUI is not installed", f"run ./setup.sh again, {off}")
    weights = {"models/unet/flux1-schnell-Q6_K.gguf": 9e9, "models/clip/t5xxl_fp8_e4m3fn.safetensors": 4e9,
               "models/clip/clip_l.safetensors": 2e8, "models/vae/ae.safetensors": 3e8}
    bad = [w for w, size in weights.items()
           if not (comfy.COMFY_DIR / w).is_file() or (comfy.COMFY_DIR / w).stat().st_size < size]
    if bad:
        return Check(name, FAIL, "missing or incomplete model files: " + ", ".join(Path(b).name for b in bad),
                     f"run ./setup.sh again (downloads resume), {off}")
    if not (comfy.COMFY_DIR / "custom_nodes" / "ComfyUI-GGUF").is_dir():
        return Check(name, FAIL, "the ComfyUI-GGUF node is missing", f"run ./setup.sh again, {off}")
    return Check(name, OK, "installed with all four model files")


def check_llm(s: dict | None) -> Check:
    name = "LLM (planning, cutting, captions)"
    from . import llm
    from .pipeline import STEPS
    models = _step_models(s)
    used = {n: models.get(n, "") for n, _t, kind in STEPS if kind in ("llm", "vision")}
    local = sorted({m.split(":", 1)[1] for m in used.values() if m.split(":")[0] in ("llamacpp", "lmstudio")})
    claude = any(m.startswith("claude:") for m in used.values())
    notes = []
    if claude and not shutil.which("claude"):
        return Check(name, FAIL, "a step uses Claude but the `claude` command is not installed",
                     "install Claude Code and log in, or pick a llama.cpp model for that step in the GUI")
    if claude:
        notes.append("Claude CLI found")
    if not local:
        return Check(name, OK, "; ".join(notes) or "no LLM step configured")
    base = llm._base()
    try:
        listing = llm._listing(timeout=3)
    except Exception:
        return Check(name, FAIL, f"llama.cpp server is not answering at {base}",
                     "start llama-server (README 'Install', step 3) - or pick Claude models for the LLM steps "
                     "and 'none' for Overlay Check")
    ids = [m.get("id", "") for m in listing.get("data", [])]
    if not llm.is_router(listing):
        return Check(name, WARN, f"{base} is a plain llama-server running {', '.join(ids) or 'one model'}: it "
                     "answers every step, but cannot free VRAM for WhisperX / FLUX",
                     "start it with --models-preset (README 'Install', step 3) if GPU steps run out of memory")
    lost = [m for m in local if llm.normalize_spec(f"llamacpp:{m}", ids).split(":", 1)[1] not in ids]
    if lost:
        return Check(name, FAIL, f"llama.cpp has no model named {', '.join(lost)} (it offers: {', '.join(ids) or 'none'})",
                     "pick one of the offered models for each step in the GUI, or rename the [section] in models.ini")
    renamed = [f"{m} -> {llm.normalize_spec('llamacpp:' + m, ids).split(':', 1)[1]}" for m in local if m not in ids]
    if renamed:
        return Check(name, WARN, "configured names are not on the server; the closest match is used: " + ", ".join(renamed),
                     "pick the exact model in the GUI to silence this")
    return Check(name, OK, f"llama.cpp router at {base} with {', '.join(local)}" + ("; " + notes[0] if notes else ""))


# ------------------------------------------------------------------ run + report

def run_checks(quick: bool = False) -> list[Check]:
    """quick=True skips the slow ones (importing torch, launching Chromium): for the GUI banner."""
    s = _settings()
    checks: list[Callable[[], Check]] = [
        check_python, check_packages, check_settings, check_folders, check_disk, check_port,
        check_ffmpeg, check_melt, check_kdenlive, check_fonts,
        lambda: check_chromium(launch=not quick), check_gpu, check_gpu_video,
        lambda: check_whisperx(s, deep=not quick), lambda: check_comfyui(s), lambda: check_llm(s),
    ]
    out = []
    for fn in checks:
        try:
            out.append(fn())
        except Exception as e:                       # a check must never take the doctor down
            out.append(Check(getattr(fn, "__name__", "check").replace("check_", ""), WARN,
                             f"could not be checked: {e.__class__.__name__}: {e}"))
    return out


def report(checks: list[Check]) -> str:
    mark = {OK: " OK ", WARN: "WARN", FAIL: "FAIL"}
    lines = []
    for c in checks:
        lines.append(f"[{mark[c.level]}] {c.name}: {c.detail}")
        if c.fix and c.level != OK:
            lines.append(f"         fix: {c.fix}")
    fails = sum(c.level == FAIL for c in checks)
    warns = sum(c.level == WARN for c in checks)
    lines.append("")
    lines.append("All good - ReelStudio is ready." if not fails and not warns else
                 f"{fails} problem(s) that stop a step, {warns} warning(s). Fix the FAIL lines first.")
    return "\n".join(lines)


def as_json(checks: list[Check]) -> dict:
    return {"ok": not any(c.level == FAIL for c in checks), "checks": [asdict(c) for c in checks]}


def main() -> int:
    quick = "--quick" in sys.argv
    checks = run_checks(quick)
    if "--json" in sys.argv:
        import json
        print(json.dumps(as_json(checks), indent=2))
    else:
        if os.name == "nt":
            try:
                sys.stdout.reconfigure(encoding="utf-8")
            except Exception:
                pass
        print(f"ReelStudio doctor - {core.ROOT}\n")
        print(report(checks))
    return 1 if any(c.level == FAIL for c in checks) else 0


if __name__ == "__main__":
    raise SystemExit(main())
