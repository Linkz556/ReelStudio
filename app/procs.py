"""Starting, finding and stopping background programs (the server, ComfyUI) the same way on
Linux, macOS and Windows - by process id kept in a pid file, never by `pkill -f <pattern>`
(which also killed look-alike processes of another checkout or another user's session)."""
from __future__ import annotations

import os
import signal
import subprocess
import time
from pathlib import Path

WINDOWS = os.name == "nt"


def venv_python(venv: Path) -> Path:
    """The interpreter inside a virtual environment, wherever this OS puts it."""
    return venv / ("Scripts/python.exe" if WINDOWS else "bin/python")


def spawn_detached(cmd: list[str], cwd: Path, log_path: Path, env: dict | None = None) -> subprocess.Popen:
    """Start `cmd` so it outlives this process and the terminal; output appended to log_path."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log = open(log_path, "a", encoding="utf-8")
    kw: dict = {}
    if WINDOWS:
        kw["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS
    else:
        kw["start_new_session"] = True
    from . import cancel
    try:
        with cancel.untracked():            # it outlives the job that happened to need it first
            return subprocess.Popen(cmd, cwd=str(cwd), stdin=subprocess.DEVNULL, stdout=log,
                                    stderr=subprocess.STDOUT, env=env, **kw)
    finally:
        log.close()


def alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if WINDOWS:
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH", "/FO", "CSV"],
                             capture_output=True, text=True, errors="replace").stdout
        return f'"{pid}"' in out
    try:                                    # our own child that has exited: collect it, it is gone
        if os.waitpid(pid, os.WNOHANG)[0] == pid:
            return False
    except (ChildProcessError, OSError):
        pass                                # not our child: ask the system
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:                                    # a zombie still answers kill(0)
        stat = Path(f"/proc/{pid}/stat").read_text()
        return stat.rsplit(")", 1)[1].split()[0] != "Z"
    except (OSError, IndexError):
        return True


def terminate(pid: int, timeout: float = 10.0) -> bool:
    """Ask `pid` (and, where the OS allows, its children) to exit; force it after `timeout`.
    Returns True when it is gone."""
    if not alive(pid):
        return True
    if WINDOWS:
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True)
    else:
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            return True
    t0 = time.time()
    while alive(pid) and time.time() - t0 < timeout:
        time.sleep(0.1)
    if alive(pid) and not WINDOWS:
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        t0 = time.time()
        while alive(pid) and time.time() - t0 < 5:
            time.sleep(0.1)
    return not alive(pid)


def read_pid(path: Path) -> int | None:
    try:
        return int(path.read_text().strip())
    except (OSError, ValueError):
        return None


def write_pid(path: Path, pid: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(str(pid))
