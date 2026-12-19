"""Start / stop ReelStudio on Linux, macOS and Windows.

    python -m app.launcher start [--no-browser] [--process-inbox]
    python -m app.launcher stop
    python -m app.launcher status

launch.sh / stop.sh (and launch.bat / stop.bat on Windows) are thin wrappers around this.
Only the standard library is imported here, so a broken install can still explain itself.

What `start` guarantees (tests/test_launcher.py):
  S1  it fails within seconds, with the reason, when the port is taken by another program
      or the server process dies - it never waits a minute and then says "failed"
  S2  it never reports another checkout's server as "running"
  S3  running it twice starts one server
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from . import procs
from .core import DATA, ROOT, STATE_DIR, SettingsError, load_settings

LOG = STATE_DIR / "server.log"
PID = STATE_DIR / "server.pid"


def _http(url: str, data: dict | None = None, timeout: float = 2.0):
    req = urllib.request.Request(url, data=None if data is None else json.dumps(data).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode() or "null")


def ping(url: str) -> dict | None:
    """The server's identity, or None when nothing (or something else) answers there."""
    try:
        p = _http(f"{url}/api/ping")
        return p if isinstance(p, dict) and p.get("ok") else None
    except (OSError, ValueError, urllib.error.URLError):
        return None


def port_in_use(host: str, port: int) -> bool:
    """True when another program is listening there. Tested by binding, the way the server
    itself will (a connect() test missed listeners on macOS)."""
    import errno
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if os.name == "nt":
                s.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            else:
                s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            s.bind((host, port))
        return False
    except OSError as e:                 # anything else (a host name that does not resolve,
        return e.errno in (errno.EADDRINUSE, errno.EACCES, 10048, 10013)   # ...): the server will say so


def _same(a: str | None, b: Path) -> bool:
    try:
        return a is not None and Path(a).resolve() == b.resolve()
    except OSError:
        return False


def _ours(p: dict | None) -> bool:
    """Is the answering server this checkout? (Servers older than this check carry no root.)"""
    return p is not None and ("root" not in p or (_same(p.get("root"), ROOT) and _same(p.get("data"), DATA)))


def log_tail(n: int = 25) -> str:
    try:
        return "\n".join(LOG.read_text(encoding="utf-8", errors="replace").splitlines()[-n:])
    except OSError:
        return "(no log yet)"


def missing_packages() -> list[str]:
    import importlib.util
    return [m for m in ("fastapi", "uvicorn") if importlib.util.find_spec(m) is None]


class LaunchError(RuntimeError):
    pass


def address() -> tuple[str, int, str]:
    s = load_settings().get("server", {})
    host, port = str(s.get("host", "127.0.0.1")), int(s.get("port", 8765))
    return host, port, f"http://{'127.0.0.1' if host in ('0.0.0.0', '::') else host}:{port}"


def start(wait: float = 60.0, say=print) -> str:
    """Make sure the server runs; returns its URL. Raises LaunchError with the reason."""
    host, port, url = address()
    p = ping(url)
    if p is not None:
        if _ours(p):
            return url                                                          # S3
        raise LaunchError(f"Port {port} is already used by another ReelStudio ({p.get('root')}).\n"       # S2
                          f"Stop that one, or give this one its own port: put "
                          f'{{"server": {{"port": {port + 1}}}}} in {DATA / "config" / "settings.local.json"}')
    if port_in_use("127.0.0.1" if host in ("0.0.0.0", "::") else host, port):  # S1
        raise LaunchError(f"Port {port} is already in use by another program.\n"
                          f"Give ReelStudio another port: put "
                          f'{{"server": {{"port": {port + 1}}}}} in {DATA / "config" / "settings.local.json"}')
    lacking = missing_packages()
    if lacking:
        raise LaunchError(f"ReelStudio is not installed yet ({', '.join(lacking)} missing from "
                          f"{sys.executable}).\nRun the installer first:  ./setup.sh")
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(f"\n==== starting ReelStudio {time.strftime('%Y-%m-%d %H:%M:%S')} ({ROOT}) ====\n")
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONUNBUFFERED": "1"}
    proc = procs.spawn_detached([sys.executable, "-m", "uvicorn", "app.server:app",
                                 "--host", host, "--port", str(port)], ROOT, LOG, env)
    procs.write_pid(PID, proc.pid)
    t0 = time.time()
    while time.time() - t0 < wait:
        if _ours(ping(url)):
            return url
        if proc.poll() is not None:                                            # S1
            PID.unlink(missing_ok=True)
            raise LaunchError(f"ReelStudio stopped while starting (exit code {proc.returncode}). "
                              f"Last lines of {LOG}:\n----\n{log_tail()}\n----")
        time.sleep(0.2)
    raise LaunchError(f"ReelStudio did not answer at {url} within {wait:.0f}s. "
                      f"Last lines of {LOG}:\n----\n{log_tail()}\n----")


def stop(say=print) -> None:
    """Stop this checkout's server and the ComfyUI it started (by pid, never by name)."""
    try:
        _, _, url = address()
    except SettingsError:
        url = None
    pids = []
    p = ping(url) if url else None
    if p is not None and _ours(p) and p.get("pid"):
        pids.append(int(p["pid"]))
    saved = procs.read_pid(PID)
    if saved and saved not in pids and procs.alive(saved):
        pids.append(saved)
    for pid in pids:
        procs.terminate(pid)
    PID.unlink(missing_ok=True)
    say("ReelStudio stopped" if pids else "ReelStudio was not running")
    comfy = procs.read_pid(STATE_DIR / "comfyui.pid")
    if comfy and procs.alive(comfy):
        procs.terminate(comfy, 30)
        say("ComfyUI stopped")
    else:
        say("ComfyUI was not running")
    (STATE_DIR / "comfyui.pid").unlink(missing_ok=True)


def open_browser(url: str) -> None:
    import webbrowser
    try:
        webbrowser.open(url)
    except Exception:
        pass


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="reelstudio", description="Start or stop ReelStudio")
    ap.add_argument("command", nargs="?", default="start", choices=["start", "stop", "status"])
    ap.add_argument("--no-browser", action="store_true", help="do not open the browser")
    ap.add_argument("--process-inbox", action="store_true", help="queue every video in Inbox/")
    args = ap.parse_args(argv)
    try:
        if args.command == "stop":
            stop()
            return 0
        if args.command == "status":
            _, _, url = address()
            p = ping(url)
            print(f"ReelStudio running at {url}" if _ours(p) else "ReelStudio is not running")
            return 0 if _ours(p) else 3
        url = start()
        if args.process_inbox:
            r = _http(f"{url}/api/run", {}, timeout=30)
            started = r.get("started", [])
            print(f"queued {len(started)} video(s) from Inbox/" + (": " + ", ".join(started) if started else ""))
        if not args.no_browser:
            open_browser(url)
        print(f"ReelStudio running at {url}")
        return 0
    except (LaunchError, SettingsError) as e:
        print(e, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
