"""The preflight check: every missing piece is reported with a way to fix it, and a check that
blows up never takes the others down."""
from __future__ import annotations

import json
import subprocess
import sys

import pytest

from app import core, doctor, tools
from app.doctor import FAIL, OK, WARN


def by_name(checks):
    return {c.name: c for c in checks}


def test_every_problem_comes_with_a_fix(workspace):
    for c in doctor.run_checks(quick=True):
        assert c.level in (OK, WARN, FAIL) and c.name and c.detail
        if c.level == FAIL:
            assert c.fix, f"{c.name} fails without saying how to fix it"


def test_report_and_exit_code(workspace, monkeypatch, capsys):
    monkeypatch.setattr(doctor, "run_checks", lambda quick=False: [
        doctor.Check("A", OK, "fine"), doctor.Check("B", WARN, "meh", "do x"), doctor.Check("C", FAIL, "broken", "do y")])
    monkeypatch.setattr(sys, "argv", ["doctor"])
    assert doctor.main() == 1
    out = capsys.readouterr().out
    assert "[FAIL] C: broken" in out and "fix: do y" in out and "[WARN] B" in out and "fix: do x" in out
    assert "1 problem(s)" in out
    monkeypatch.setattr(doctor, "run_checks", lambda quick=False: [doctor.Check("A", OK, "fine")])
    assert doctor.main() == 0 and "All good" in capsys.readouterr().out


def test_json_output_is_machine_readable(workspace, monkeypatch, capsys):
    monkeypatch.setattr(doctor, "run_checks", lambda quick=False: [doctor.Check("C", FAIL, "broken", "do y")])
    monkeypatch.setattr(sys, "argv", ["doctor", "--json"])
    assert doctor.main() == 1
    d = json.loads(capsys.readouterr().out)
    assert d == {"ok": False, "checks": [{"name": "C", "level": "fail", "detail": "broken", "fix": "do y"}]}


def test_a_crashing_check_becomes_a_warning(workspace, monkeypatch):
    def boom():
        raise ZeroDivisionError("oops")
    monkeypatch.setattr(doctor, "check_ffmpeg", boom)
    checks = doctor.run_checks(quick=True)
    crashed = [c for c in checks if "could not be checked" in c.detail]
    assert len(crashed) == 1 and crashed[0].level == WARN and len(checks) == 16


@pytest.mark.parametrize("tool,check", [("ffmpeg", doctor.check_ffmpeg), ("ffprobe", doctor.check_ffmpeg),
                                        ("melt", doctor.check_melt)])
def test_missing_required_tool_fails_with_the_install_command(monkeypatch, tool, check):
    real = tools.find
    monkeypatch.setattr(tools, "find", lambda name: None if name == tool else real(name))
    c = check()
    assert c.level == FAIL and "install" in c.fix


def test_whisperx_check_reads_the_marker_line_among_library_noise(workspace, monkeypatch):
    monkeypatch.setattr(doctor, "_has", lambda m: True)
    monkeypatch.setattr(doctor, "_run", lambda cmd, timeout=20: (0, "UserWarning: something\nRS-TORCH 2.8.0 False\nbye\n"))
    c = doctor.check_whisperx({})
    assert c.level == WARN and "torch 2.8.0" in c.detail
    monkeypatch.setattr(doctor, "_run", lambda cmd, timeout=20: (0, "RS-TORCH 2.8.0+cu128 True\n"))
    assert doctor.check_whisperx({}).level == OK


def test_missing_kdenlive_is_only_a_warning(monkeypatch):
    monkeypatch.setattr(tools, "find", lambda name: None)
    assert doctor.check_kdenlive().level == WARN


def test_melt_without_frei0r_fails_and_says_black_video(monkeypatch):
    monkeypatch.setattr(tools, "find", lambda name: "/usr/bin/melt")
    monkeypatch.setattr(tools, "melt_missing_plugins", lambda melt: ["frei0r.cairoblend (frei0r-plugins)"])
    c = doctor.check_melt()
    assert c.level == FAIL and "black" in c.detail and "frei0r" in c.detail


def test_melt_plugin_query_reads_real_melt_output(monkeypatch):
    def run(cmd, **k):
        text = "---\ntransitions:\n  - mix\n  - luma\n...\n" if cmd[2] == "transitions" else "---\nfilters:\n  - avfilter.subtitles\n"
        return subprocess.CompletedProcess(cmd, 0, text, "")
    monkeypatch.setattr(tools.subprocess, "run", run)
    assert tools.melt_missing_plugins("melt") == ["frei0r.cairoblend (frei0r-plugins)"]


def test_ffmpeg_without_a_needed_encoder_fails(monkeypatch):
    monkeypatch.setattr(tools, "find", lambda name: "/usr/bin/" + name)
    monkeypatch.setattr(doctor, "_run", lambda cmd, timeout=20: (0, " V..... libx264 \n A..... aac \n"))
    c = doctor.check_ffmpeg()
    assert c.level == FAIL and "qtrle" in c.detail


def test_no_nvidia_gpu_is_a_warning_with_the_no_gpu_recipe(monkeypatch):
    monkeypatch.setattr(doctor, "_run", lambda cmd, timeout=20: (127, "not found"))
    c = doctor.check_gpu()
    assert c.level == WARN and "none" in c.fix and "Claude" in c.fix


@pytest.mark.parametrize("out,level,word", [
    ("NVIDIA GeForce RTX 5080, 16303\n", OK, "16 GB"),
    ("NVIDIA GeForce RTX 3060, 12288\n", WARN, "12 GB"),
    ("NVIDIA RTX A6000, 49140\nNVIDIA RTX A6000, 49140\n", OK, "+1 more"),
    ("garbage\n", WARN, "could not read"),
])
def test_gpu_sizes_and_multiple_gpus(monkeypatch, out, level, word):
    monkeypatch.setattr(doctor, "_run", lambda cmd, timeout=20: (0, out))
    c = doctor.check_gpu()
    assert c.level == level and word in c.detail


def test_broken_settings_fail_and_name_the_file(workspace):
    workspace.local.write_text("{ broken")
    c = doctor.check_settings()
    assert c.level == FAIL and str(workspace.local) in c.detail
    assert len(doctor.run_checks(quick=True)) == 16          # the other checks still run


def test_port_taken_by_another_program_fails(workspace):
    import socket
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen(1)
        core.save_settings({**core.load_settings(), "server": {"host": "127.0.0.1", "port": s.getsockname()[1]}})
        c = doctor.check_port()
    assert c.level == FAIL and "another program" in c.detail and "settings.local.json" in c.fix


def test_whisperx_not_installed_fails(workspace, monkeypatch):
    monkeypatch.setattr(doctor, "_has", lambda m: m not in ("torch", "whisperx"))
    c = doctor.check_whisperx(core.load_settings())
    assert c.level == FAIL and "setup.sh" in c.fix


def test_comfyui_is_not_required_when_overlays_are_off(workspace):
    s = core.load_settings()
    assert doctor.check_comfyui(s).level == FAIL             # default: FLUX wanted, not installed here
    s["steps"]["overlays"] = "none"
    assert doctor.check_comfyui(s).level == OK


def test_llm_check_covers_down_plain_router_and_missing_model(workspace):
    from tests.fakes import fake_llama

    def check(url):
        s = core.load_settings()
        s["llamacpp"]["base_url"] = url
        core.save_settings(s)
        return doctor.check_llm(core.load_settings())
    c = check("http://127.0.0.1:9")
    assert c.level == FAIL and "not answering" in c.detail and "Claude" in c.fix
    with fake_llama(models=("gemma-4",)) as f:
        assert check(f.url).level == OK
    with fake_llama(models=("gemma-4.gguf",), router=False) as f:
        c = check(f.url)
        assert c.level == WARN and "plain llama-server" in c.detail
    with fake_llama(models=("qwen3-coder",)) as f:
        c = check(f.url)
        assert c.level == FAIL and "gemma-4" in c.detail and "qwen3-coder" in c.detail
    with fake_llama(models=("gemma-4-26b-qat",)) as f:
        c = check(f.url)
        assert c.level == WARN and "gemma-4 -> gemma-4-26b-qat" in c.detail


def test_llm_check_passes_with_claude_only_and_no_server(workspace, monkeypatch):
    s = core.load_settings()
    for step in ("split", "cut", "hooks", "overlay_plan", "post_caption"):
        s["steps"][step] = "claude:sonnet"
    s["steps"]["overlay_check"] = "none"
    monkeypatch.setattr(doctor.shutil, "which", lambda n: "/usr/bin/claude" if n == "claude" else None)
    assert doctor.check_llm(s).level == OK
    monkeypatch.setattr(doctor.shutil, "which", lambda n: None)
    c = doctor.check_llm(s)
    assert c.level == FAIL and "claude" in c.detail


def test_api_doctor_reports_checks_without_the_port_check(client):
    d = client.get("/api/doctor").json()
    names = [c["name"] for c in d["checks"]]
    assert "ffmpeg" in names and "Server port" not in names and isinstance(d["ok"], bool)


def test_a_melt_that_can_render_wins_over_one_that_cannot(monkeypatch):
    """macOS: Homebrew's mlt is on PATH but has no frei0r; the melt inside Kdenlive.app has."""
    monkeypatch.setattr(tools, "candidates", lambda name: ["/opt/homebrew/bin/melt", "/Applications/kdenlive.app/Contents/MacOS/melt"])
    monkeypatch.setattr(tools, "melt_missing_plugins", lambda m: ["frei0r.cairoblend"] if "homebrew" in m else [])
    assert tools.find("melt") == "/Applications/kdenlive.app/Contents/MacOS/melt"
    monkeypatch.setattr(tools, "melt_missing_plugins", lambda m: ["frei0r.cairoblend"])
    assert tools.find("melt") == "/opt/homebrew/bin/melt"            # none works: report the first
    monkeypatch.setattr(tools, "candidates", lambda name: [])
    assert tools.find("melt") is None


def test_install_hint_is_for_this_machines_package_manager(monkeypatch):
    monkeypatch.setattr(tools, "package_manager", lambda: "dnf")
    assert tools.install_hint("melt") == "sudo dnf install mlt frei0r-plugins"
    monkeypatch.setattr(tools, "package_manager", lambda: "brew")
    assert tools.install_hint("ffmpeg") == "brew install ffmpeg"
    monkeypatch.setattr(tools, "package_manager", lambda: None)
    assert "apt" in tools.install_hint("ffmpeg") and "brew" in tools.install_hint("ffmpeg")


def test_explain_only_translates_known_tools():
    assert "melt is not installed" in tools.explain(FileNotFoundError(2, "No such file", "melt"))
    assert "ffmpeg is not installed" in tools.explain(FileNotFoundError(2, "No such file", "C:\\x\\ffmpeg.exe".replace("\\", "/")))
    assert tools.explain(FileNotFoundError(2, "No such file", "/data/video.mp4")) is None
    assert tools.explain(ValueError("x")) is None


def test_gpu_video_check_reads_what_ffmpeg_was_built_with(monkeypatch):
    monkeypatch.setattr(tools, "find", lambda name: "/usr/bin/" + name)
    monkeypatch.setenv("REELSTUDIO_GPU", "on")
    built = {"-encoders": " V....D h264_nvenc   NVIDIA NVENC H.264 encoder\n V....D hevc_nvenc   NVIDIA NVENC hevc encoder\n",
             "-hwaccels": "Hardware acceleration methods:\nvdpau\ncuda\nvaapi\n", "-L": "GPU 0: NVIDIA GeForce RTX 5080\n"}
    monkeypatch.setattr(doctor, "_run", lambda cmd, timeout=20: (0, built[cmd[-1]]))
    assert doctor.check_gpu_video().level == doctor.OK
    monkeypatch.setattr(doctor, "_run", lambda cmd, timeout=20: (127, "") if cmd[0] == "nvidia-smi" else (0, built[cmd[-1]]))
    c = doctor.check_gpu_video()
    assert c.level == doctor.WARN and "none was found" in c.detail and c.fix
    built["-encoders"] = " V....D libx264 \n"
    built["-hwaccels"] = "Hardware acceleration methods:\nvaapi\n"
    c = doctor.check_gpu_video()
    assert c.level == doctor.WARN and "h264_nvenc, hevc_nvenc, cuda (NVDEC)" in c.detail and "on the CPU" in c.detail
    monkeypatch.setenv("REELSTUDIO_GPU", "off")
    c = doctor.check_gpu_video()
    assert c.level == doctor.OK and "switched off" in c.detail


def test_ffmpeg_without_v360_is_a_warning_about_insta360_footage(monkeypatch):
    monkeypatch.setattr(tools, "find", lambda name: "/usr/bin/" + name)
    enc = " V..... libx264 \n A..... aac \n V..... qtrle \n"
    monkeypatch.setattr(doctor, "_run", lambda cmd, timeout=20: (0, enc if "-encoders" in cmd else " .. scale  V->V \n"))
    c = doctor.check_ffmpeg()
    assert c.level == doctor.WARN and "v360" in c.detail and "Insta360" in c.detail
    monkeypatch.setattr(doctor, "_run", lambda cmd, timeout=20: (0, enc if "-encoders" in cmd else " .S v360   V->V  Convert\n"))
    assert doctor.check_ffmpeg().level == doctor.OK
