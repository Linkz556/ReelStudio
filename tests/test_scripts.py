"""setup.sh / launch.sh / stop.sh / install_launcher.sh run for real in a sandbox: a copy of the
repo in a folder with spaces, a throwaway HOME, and a PATH that holds only stub programs
(uv, curl, git, nvidia-smi ...) that record how they were called. No network, no downloads."""
from __future__ import annotations

import os
import re
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest

ANSI = re.compile(r"\x1b\[[0-9;]*m")
REPO = Path(__file__).resolve().parent.parent
SCRIPTS = ["setup.sh", "launch.sh", "stop.sh", "install_launcher.sh"]
pytestmark = [pytest.mark.scripts,
              pytest.mark.skipif(os.name == "nt" or shutil.which("bash") is None, reason="needs bash")]

COREUTILS = ["bash", "sh", "env", "dirname", "basename", "uname", "df", "awk", "mkdir", "cp", "mv", "rm",
             "date", "head", "chmod", "cat", "ln", "tr", "sed", "grep", "sleep", "touch", "ls"]

STUBS = {
    "uv": r'''#!/usr/bin/env bash
echo "uv $*" >> "$STUB_LOG"
if [ "$1" = venv ]; then
  dir="${@: -1}"; mkdir -p "$dir/bin"
  printf '#!/bin/sh\necho "python $*" >> "%s"\ncase "$*" in *"-m playwright"*|*huggingface_hub*) exit ${STUB_PY_CODE:-0};; esac\nexec "%s" "$@"\n' "$STUB_LOG" "$REAL_PYTHON" > "$dir/bin/python"
  chmod +x "$dir/bin/python"
fi
exit 0
''',
    "curl": r'''#!/usr/bin/env bash
echo "curl $*" >> "$STUB_LOG"
out=""; prev=""
for a in "$@"; do [ "$prev" = "-o" ] && out="$a"; prev="$a"; done
code="${STUB_CURL_CODE:-200}"
if [ "$code" = 416 ] && [ ! -s "$out" ]; then code=200; fi     # 416 only for a complete .part
if [ -n "$out" ] && [ "$code" = 200 ]; then echo "downloaded" > "$out"; fi
printf '%s' "$code"
[ "$code" = 200 ] || [ "$code" = 416 ] || exit 22
''',
    "git": r'''#!/usr/bin/env bash
echo "git $*" >> "$STUB_LOG"
if [ "$1" = clone ]; then
  dir="${@: -1}"; mkdir -p "$dir/.git"; echo ref > "$dir/.git/HEAD"; echo "# reqs" > "$dir/requirements.txt"; exit 0
fi
if [ "$1" = "-C" ] && [ "$3" = rev-parse ]; then [ -f "$2/.git/HEAD" ] && echo abc123 && exit 0; exit 128; fi
exit 0
''',
    "nvidia-smi": '#!/usr/bin/env bash\necho "NVIDIA GeForce RTX 5080, 16303 MiB"\n',
    "fc-cache": '#!/usr/bin/env bash\necho "fc-cache $*" >> "$STUB_LOG"\n',
}


class Sandbox:
    def __init__(self, tmp: Path, gpu: bool = False, tools=("uv", "curl", "git", "fc-cache"), system="Linux"):
        self.root = tmp / "dir with spaces" / "Reel Studio"
        self.home = tmp / "home dir"
        self.bin = tmp / "bin"
        self.log = tmp / "calls.log"
        self.root.mkdir(parents=True)
        self.home.mkdir()
        self.bin.mkdir()
        self.log.write_text("")
        for name in ["app", "assets", "config", "requirements.txt", *SCRIPTS]:
            src = REPO / name
            (shutil.copytree(src, self.root / name, ignore=shutil.ignore_patterns("__pycache__"))
             if src.is_dir() else shutil.copy2(src, self.root / name))
        for tool in COREUTILS:
            real = shutil.which(tool, path="/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin") or shutil.which(tool)
            if real:
                (self.bin / tool).symlink_to(real)
        for name in [*tools, *(["nvidia-smi"] if gpu else [])]:
            self.stub(name, STUBS[name])
        # the same answers on every machine that runs these tests (a Mac would say Darwin)
        self.stub("uname", f'#!/usr/bin/env bash\necho {system}\n')
        # ... and whatever disk the test folder is on (a 16 GB RAM disk for /tmp is "too full" for
        # the 30 GB GPU install): 500 GB free, unless a test says otherwise
        self.stub("df", '#!/usr/bin/env bash\necho "Filesystem 1024-blocks Used Available Capacity Mounted on"\n'
                        'echo "/dev/x 1048576000 524288000 524288000 50% /"\n')

    def stub(self, name: str, text: str) -> None:
        p = self.bin / name
        p.unlink(missing_ok=True)
        p.write_text(text)
        p.chmod(p.stat().st_mode | stat.S_IXUSR)

    def run(self, script: str, *args, **env):
        full = {"PATH": str(self.bin), "HOME": str(self.home), "STUB_LOG": str(self.log),
                "REAL_PYTHON": sys.executable, "REELSTUDIO_HOME": str(self.root), "PYTHONUTF8": "1",
                "LANG": "C.UTF-8", **{k: str(v) for k, v in env.items()}}
        r = subprocess.run(["bash", str(self.root / script), *args], env=full, cwd=self.home,
                           capture_output=True, text=True, timeout=300)
        r.stdout, r.stderr = ANSI.sub("", r.stdout), ANSI.sub("", r.stderr)      # colours off
        return r

    def calls(self, prefix: str = "") -> list[str]:
        return [line for line in self.log.read_text().splitlines() if line.startswith(prefix)]


@pytest.fixture
def box(tmp_path):
    return Sandbox(tmp_path)


@pytest.fixture
def gpu_box(tmp_path):
    return Sandbox(tmp_path, gpu=True)


# ------------------------------------------------------------------ static checks

@pytest.mark.parametrize("script", SCRIPTS)
def test_script_parses(script):
    assert subprocess.run(["bash", "-n", str(REPO / script)], capture_output=True).returncode == 0


def test_scripts_pass_shellcheck():
    exe = shutil.which("shellcheck") or str(Path(sys.executable).parent / "shellcheck")
    if not Path(exe).exists():
        pytest.skip("shellcheck not installed (pip install shellcheck-py)")
    r = subprocess.run([exe, *[str(REPO / s) for s in SCRIPTS]], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout


@pytest.mark.parametrize("script", [*SCRIPTS, "app/launcher.py"])
def test_scripts_have_unix_line_endings(script):
    assert b"\r\n" not in (REPO / script).read_bytes(), "CRLF breaks bash scripts under WSL / Git Bash"


def test_gitattributes_pins_line_endings():
    text = (REPO / ".gitattributes").read_text()
    assert "*.sh text eol=lf" in text and "*.bat text eol=crlf" in text
    assert b"\r\n" in (REPO / "launch.bat").read_bytes()


# ------------------------------------------------------------------ setup.sh

def test_setup_without_gpu_installs_cpu_builds_and_skips_flux(box):
    r = box.run("setup.sh")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "no NVIDIA GPU found" in r.stdout and "skipping ComfyUI" in r.stdout and "==> done." in r.stdout
    uv = box.calls("uv ")
    assert any("venv --python 3.11 .venv" in c for c in uv)
    assert any("torch torchaudio" in c and "whl/cpu" in c for c in uv)
    assert not any("cu128" in c for c in uv) and not box.calls("git clone")
    assert not (box.root / "vendor").exists()
    assert not any("flux" in c.lower() for c in box.calls("curl "))
    assert "ReelStudio doctor" in r.stdout                          # the install is checked at the end


def test_setup_with_nvidia_gpu_installs_cuda_builds_comfyui_and_flux(gpu_box):
    r = gpu_box.run("setup.sh")
    assert r.returncode == 0, r.stdout + r.stderr
    uv = gpu_box.calls("uv ")
    assert any("torch torchaudio" in c and "whl/cu128" in c for c in uv)
    assert any("venv --python 3.12 vendor/ComfyUI/.venv" in c for c in uv)
    clones = gpu_box.calls("git clone")
    assert len(clones) == 2 and "ComfyUI-GGUF" in clones[1]
    c = gpu_box.root / "vendor" / "ComfyUI"
    for w in ("models/unet/flux1-schnell-Q6_K.gguf", "models/clip/t5xxl_fp8_e4m3fn.safetensors",
              "models/clip/clip_l.safetensors", "models/vae/ae.safetensors"):
        assert (c / w).is_file(), w
    assert any("-m playwright install chromium" in x for x in gpu_box.calls("python "))
    versions = (gpu_box.root / ".reelstudio" / "installed-versions.txt").read_text()
    assert "GPU: nvidia" in versions and "ComfyUI abc123" in versions
    assert (gpu_box.home / ".local" / "share" / "fonts" / "Anton-Regular.ttf").is_file()


def test_setup_rerun_downloads_and_clones_nothing_twice(gpu_box):
    assert gpu_box.run("setup.sh").returncode == 0
    gpu_box.log.write_text("")
    r = gpu_box.run("setup.sh")
    assert r.returncode == 0, r.stdout + r.stderr
    assert gpu_box.calls("curl ") == [] and gpu_box.calls("git clone") == []
    assert not any(c.startswith("uv venv") for c in gpu_box.calls("uv "))
    assert "have flux1-schnell-Q6_K.gguf" in r.stdout


def test_setup_repairs_a_half_made_venv_and_a_half_made_clone(gpu_box):
    (gpu_box.root / ".venv").mkdir()                                 # stopped before python was installed
    (gpu_box.root / "vendor" / "ComfyUI").mkdir(parents=True)        # stopped during git clone
    (gpu_box.root / "vendor" / "ComfyUI" / "junk").write_text("x")
    r = gpu_box.run("setup.sh")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "incomplete or was moved" in r.stdout and "incomplete download" in r.stdout
    assert (gpu_box.root / ".venv" / "bin" / "python").exists()
    assert (gpu_box.root / "vendor" / "ComfyUI" / ".git" / "HEAD").exists()
    assert not (gpu_box.root / "vendor" / "ComfyUI" / "junk").exists()


def test_setup_accepts_a_download_that_was_already_complete(gpu_box):
    """curl -C - on a finished .part answers 416 forever; that used to block every re-run."""
    part = gpu_box.root / "vendor/ComfyUI/models/vae/ae.safetensors.part"
    part.parent.mkdir(parents=True)
    (gpu_box.root / "vendor/ComfyUI/.git").mkdir()
    (gpu_box.root / "vendor/ComfyUI/.git/HEAD").write_text("ref")
    (gpu_box.root / "vendor/ComfyUI/requirements.txt").write_text("")
    part.write_text("all the bytes")
    r = gpu_box.run("setup.sh", STUB_CURL_CODE=416)
    assert r.returncode == 0, r.stdout + r.stderr
    assert part.with_suffix("").read_text() == "all the bytes" and not part.exists()


def test_setup_stops_with_a_clear_message_when_a_download_fails(gpu_box):
    r = gpu_box.run("setup.sh", STUB_CURL_CODE=404)
    assert r.returncode != 0
    assert "download failed (HTTP 404)" in r.stderr and "Run ./setup.sh again" in r.stderr
    assert "==> done." not in r.stdout


@pytest.mark.parametrize("tool", ["git", "curl"])
def test_setup_names_a_missing_tool_before_downloading_anything(tmp_path, tool):
    box = Sandbox(tmp_path, tools=[t for t in ("uv", "curl", "git", "fc-cache") if t != tool])
    r = box.run("setup.sh")
    assert r.returncode != 0 and f"{tool} is not installed" in r.stderr and "install" in r.stderr
    assert box.calls("uv ") == [] and not (box.root / ".venv").exists()


def test_setup_without_fontconfig_continues(tmp_path):
    box = Sandbox(tmp_path, tools=("uv", "curl", "git"))
    r = box.run("setup.sh")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "fc-cache not found" in r.stdout and "==> done." in r.stdout


def test_setup_warns_about_missing_ffmpeg_and_melt_with_the_install_command(box):
    r = box.run("setup.sh")
    assert "not installed yet: ffmpeg melt" in r.stdout and "frei0r-plugins" in r.stdout


def test_setup_refuses_a_disk_that_is_too_full(gpu_box):
    gpu_box.stub("df", '#!/usr/bin/env bash\necho "Filesystem 1024-blocks Used Available Capacity Mounted on"\n'
                       'echo "/dev/x 100 50 5242880 50% /"\n')               # 5 GB free
    r = gpu_box.run("setup.sh")
    assert r.returncode != 0 and "only 5 GB free" in r.stderr and gpu_box.calls("uv ") == []


def test_setup_options_override_the_automatic_choices(box):
    r = box.run("setup.sh", TORCH_INDEX="https://example.test/whl/custom", WITH_COMFYUI=1, SKIP_MODELS=1)
    assert r.returncode == 0, r.stdout + r.stderr
    assert any("example.test/whl/custom" in c for c in box.calls("uv "))
    assert len(box.calls("git clone")) == 2
    assert not any("flux" in c.lower() or "huggingface" in c for c in box.calls("curl "))
    assert not any("huggingface_hub" in c for c in box.calls("python "))


def test_setup_uses_constraints_txt_when_the_repo_has_one(box):
    (box.root / "constraints.txt").write_text("numpy==2.1.0\n")
    r = box.run("setup.sh")
    assert r.returncode == 0 and "known-good package versions" in r.stdout
    assert any("-r requirements.txt -c constraints.txt" in c for c in box.calls("uv "))


def test_setup_survives_a_chromium_install_failure(box):
    r = box.run("setup.sh", STUB_PY_CODE=1)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "Chromium could not be installed" in r.stdout and "==> done." in r.stdout


def test_setup_on_macos_uses_default_pytorch_and_the_mac_font_folder(tmp_path):
    box = Sandbox(tmp_path, system="Darwin")
    r = box.run("setup.sh", SKIP_MODELS=1)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "macOS" in r.stdout and "brew install" in r.stdout
    uv = box.calls("uv ")
    assert any("torch torchaudio" in c for c in uv) and not any("download.pytorch.org" in c for c in uv)
    assert len(box.calls("git clone")) == 2                          # ComfyUI is installed on a Mac
    assert (box.home / "Library" / "Fonts" / "Anton-Regular.ttf").is_file()


def test_setup_refuses_to_run_outside_linux_and_macos(box):
    box.stub("uname", '#!/usr/bin/env bash\necho MINGW64_NT-10.0\n')
    r = box.run("setup.sh")
    assert r.returncode != 0 and "WSL2" in r.stderr


# ------------------------------------------------------------------ launch.sh / stop.sh

def test_launch_before_setup_says_to_run_setup(box):
    r = box.run("launch.sh")
    assert r.returncode == 1 and "not installed yet" in r.stdout and "./setup.sh" in r.stdout
    assert str(box.root) in r.stdout


def test_launch_with_a_moved_environment_explains_the_fix(box):
    (box.root / ".venv" / "bin").mkdir(parents=True)
    (box.root / ".venv" / "bin" / "python").symlink_to("/nowhere/python3.11")     # as after copying the folder
    r = box.run("launch.sh")
    assert r.returncode == 1 and "moved or copied" in r.stdout and "rm -rf .venv" in r.stdout


def _fake_venv(box):
    (box.root / ".venv" / "bin").mkdir(parents=True)
    py = box.root / ".venv" / "bin" / "python"
    py.write_text(f'#!/bin/sh\n[ "$1" = "-c" ] && exit 0\necho "python $*" >> "{box.log}"\n')
    py.chmod(0o755)


def test_launch_passes_its_options_to_the_launcher(box):
    _fake_venv(box)
    assert box.run("launch.sh", "--no-browser", "--process-inbox").returncode == 0
    assert box.calls("python ") == ["python -m app.launcher start --no-browser --process-inbox"]


def test_launch_doctor_runs_the_doctor(box):
    _fake_venv(box)
    assert box.run("launch.sh", "--doctor").returncode == 0
    assert box.calls("python ") == ["python -m app.doctor"]


def test_stop_before_setup_is_harmless_and_after_setup_calls_the_launcher(box):
    r = box.run("stop.sh")
    assert r.returncode == 0 and "nothing to stop" in r.stdout
    _fake_venv(box)
    assert box.run("stop.sh").returncode == 0
    assert box.calls("python ") == ["python -m app.launcher stop"]


def test_real_launch_and_stop_from_a_folder_with_spaces(box):
    """The real thing: launch.sh starts the real server from the sandbox copy, stop.sh stops it."""
    import json
    import socket
    import urllib.request
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    (box.root / "config" / "settings.local.json").write_text(
        json.dumps({"server": {"port": port}, "llamacpp": {"base_url": "http://127.0.0.1:9"}}))
    (box.root / ".venv" / "bin").mkdir(parents=True)
    py = box.root / ".venv" / "bin" / "python"
    py.write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
    py.chmod(0o755)
    try:
        r = box.run("launch.sh", "--no-browser")
        assert r.returncode == 0, r.stdout + r.stderr
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/ping", timeout=3) as resp:
            assert Path(json.loads(resp.read())["root"]) == box.root.resolve()
        assert (box.root / ".reelstudio" / "server.log").exists()
    finally:
        r = box.run("stop.sh")
    assert "ReelStudio stopped" in r.stdout


# ------------------------------------------------------------------ install_launcher.sh

def test_install_launcher_writes_a_desktop_entry_that_survives_spaces(box):
    (box.home / "Desktop").mkdir()
    r = box.run("install_launcher.sh")
    assert r.returncode == 0, r.stdout + r.stderr
    entry = (box.home / ".local/share/applications/reelstudio.desktop").read_text()
    assert f'Exec="{box.root}/launch.sh"' in entry and f"Icon={box.root}/app/static/icon.svg" in entry
    desk = box.home / "Desktop" / "ReelStudio.desktop"
    assert desk.read_text() == entry and os.access(desk, os.X_OK)
