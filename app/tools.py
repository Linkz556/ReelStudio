"""Finding the external programs ReelStudio drives (ffmpeg, melt, Kdenlive, ...) and saying
exactly what to install when one is missing - on any OS, wherever the package put it."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

# name -> (other names it is installed under, where apps put it outside PATH, how to install)
TOOLS: dict[str, dict] = {
    "ffmpeg": {"install": {"apt": "ffmpeg", "dnf": "ffmpeg", "pacman": "ffmpeg", "brew": "ffmpeg",
                           "winget": "Gyan.FFmpeg"}},
    "ffprobe": {"install": {"apt": "ffmpeg", "dnf": "ffmpeg", "pacman": "ffmpeg", "brew": "ffmpeg",
                            "winget": "Gyan.FFmpeg"}},
    "melt": {"names": ["melt", "melt-7", "mlt-melt"],
             "paths": ["/Applications/kdenlive.app/Contents/MacOS/melt",
                       r"C:\Program Files\kdenlive\bin\melt.exe"],
             "install": {"apt": "melt frei0r-plugins", "dnf": "mlt frei0r-plugins", "pacman": "mlt frei0r-plugins",
                         "brew": "--cask kdenlive", "winget": "KDE.Kdenlive"}},
    "kdenlive": {"paths": ["/Applications/kdenlive.app/Contents/MacOS/kdenlive",
                           r"C:\Program Files\kdenlive\bin\kdenlive.exe"],
                 "install": {"apt": "kdenlive", "dnf": "kdenlive", "pacman": "kdenlive",
                             "brew": "--cask kdenlive", "winget": "KDE.Kdenlive"}},
    "git": {"install": {"apt": "git", "dnf": "git", "pacman": "git", "brew": "git", "winget": "Git.Git"}},
    "curl": {"install": {"apt": "curl", "dnf": "curl", "pacman": "curl", "brew": "curl"}},
    "fc-cache": {"install": {"apt": "fontconfig", "dnf": "fontconfig", "pacman": "fontconfig",
                             "brew": "fontconfig"}},
    "nvidia-smi": {"install": {}},
}


class MissingTool(RuntimeError):
    """An external program is not installed; the message says how to install it."""


def candidates(name: str) -> list[str]:
    """Every install of `name` on this machine: on PATH under any of its names, then app bundles."""
    spec = TOOLS.get(name, {})
    hits = [shutil.which(n) for n in spec.get("names", [name])]
    hits += [p for p in spec.get("paths", []) if Path(p).is_file()]
    return list(dict.fromkeys(h for h in hits if h))


def find(name: str) -> str | None:
    """Full path of `name`, looking at its other names and at app bundles outside PATH.
    For melt, an install that has the plug-ins the render needs wins over one that lacks them
    (Homebrew's `mlt` has no frei0r / avfilter modules; the melt inside Kdenlive.app does)."""
    found = candidates(name)
    if name == "melt" and len(found) > 1:
        for m in found:
            if not melt_missing_plugins(m):
                return m
    return found[0] if found else None


def package_manager() -> str | None:
    if sys.platform == "darwin":
        return "brew"
    if os.name == "nt":
        return "winget"
    for pm in ("apt", "dnf", "pacman"):
        if shutil.which(pm):
            return pm
    return None


def install_hint(name: str) -> str:
    """One line the user can paste, for this machine's package manager."""
    pkgs = TOOLS.get(name, {}).get("install", {})
    pm = package_manager()
    cmd = {"apt": "sudo apt install {}", "dnf": "sudo dnf install {}", "pacman": "sudo pacman -S {}",
           "brew": "brew install {}", "winget": "winget install {}"}
    if pm in pkgs:
        return cmd[pm].format(pkgs[pm])
    if pkgs:
        return " / ".join(cmd[k].format(v) for k, v in pkgs.items())
    return f"install {name}"


def missing_message(name: str) -> str:
    extra = ""
    if name == "melt" and sys.platform == "darwin":
        extra = " (Homebrew's mlt cannot render reels - install Kdenlive, ReelStudio uses the melt inside it)"
    elif name in ("melt", "kdenlive") and sys.platform.startswith("linux"):
        extra = " (a Flatpak, Snap or AppImage Kdenlive does not put it on PATH - use the distro package)"
    return f"{name} is not installed, or not on PATH{extra}. Install it with:  {install_hint(name)}"


def need(name: str) -> str:
    """Path of `name`, or MissingTool with the install command."""
    hit = find(name)
    if not hit:
        raise MissingTool(missing_message(name))
    return hit


def explain(exc: BaseException) -> str | None:
    """A friendly message for 'program not found' errors raised by subprocess, else None.
    (`[Errno 2] No such file or directory: 'melt'` told nobody what to do.)"""
    if isinstance(exc, MissingTool):
        return str(exc)
    if isinstance(exc, FileNotFoundError) and exc.filename:
        name = Path(str(exc.filename)).name
        name = name[:-4] if name.lower().endswith(".exe") else name
        if name in TOOLS:
            return missing_message(name)
    return None


SPLIT_PLUGIN = ("filters", "qtblend", "MLT's qt module")     # the Transform effect a split layout uses


def melt_missing_plugins(melt: str, extra: tuple = ()) -> list[str]:
    """MLT plug-ins the generated Kdenlive project needs that this melt does not have.
    Without frei0r.cairoblend melt still exits 0 - and writes a black video with only the
    captions on it - so this must be checked before rendering, not after. `extra` = further
    (query, service, what) a particular project needs (SPLIT_PLUGIN when it has a split)."""
    missing = []
    for query, service, what in (("transitions", "frei0r.cairoblend", "frei0r-plugins"),
                                 ("filters", "avfilter.subtitles", "MLT's avfilter module"), *extra):
        try:
            out = subprocess.run([melt, "-query", query], capture_output=True, text=True,
                                 timeout=60, errors="replace")
        except (OSError, subprocess.SubprocessError):
            return []                       # cannot tell: let the render itself report
        if service not in out.stdout + out.stderr:
            missing.append(f"{service} ({what})")
    return missing
