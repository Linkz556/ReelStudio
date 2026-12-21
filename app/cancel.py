"""Stopping a job: a flag the job's own thread checks, plus the end of every program it started.

A job runs on ONE thread (the JobQueue worker). While it runs, that thread carries a CancelToken
(`bind`). Stopping is two things at once:

  cooperative   every ctx.log / ctx.status / ctx.progress / ctx.artifact / model token and every
                step boundary calls `check()`, which raises `Stopped` once the token is cancelled
  processes     every program the job's thread starts (ffmpeg, melt, `claude -p`, the ffmpeg that
                WhisperX loads sound with, the motion-graphics browser ...) is remembered on the
                token and ended on cancel: SIGTERM, then SIGKILL after GRACE seconds - it and the
                processes it started

How the programs are found: `install()` puts a subclass of subprocess.Popen in its place. It
behaves exactly like Popen and only ADDS the bookkeeping, and only on a thread that carries a
token - every other thread (the web server, the GPU meter, tests) gets the unchanged behaviour.
So a step, or a library a step uses, cannot start a program the stop button does not know about.
Programs that must outlive a job (ComfyUI, started on demand) are started inside `untracked()`.

What stopping cannot interrupt: work inside this process that never calls back (one WhisperX
`transcribe`, one face-detection batch, the wait for a model to send its first byte). Such a
call runs to its end and the job stops at the very next check - until then the project shows
"stopping", never "stopped" (ST1).

Invariants (tests/test_stop.py):
  C1  check() raises Stopped exactly when the calling thread's token is cancelled; a thread with
      no token never raises (a helper thread, a request handler)
  C2  cancel() is idempotent, and safe from any thread
  C3  (= ST4) GRACE + 2 seconds after cancel() every tracked process has exited, however it
      treats SIGTERM
  C4  after cancel() the job's thread cannot start another program: Popen raises Stopped
  C5  a thread with no token, and anything inside untracked(), is never tracked and never killed
"""
from __future__ import annotations

import os
import signal
import subprocess
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Iterator

GRACE = 3.0                 # seconds between "please exit" (SIGTERM) and SIGKILL
NOTE = "stopped by you"
WINDOWS = os.name == "nt"


class Stopped(BaseException):
    """The user stopped this job. Not an Exception on purpose: steps wrap optional work in
    `except Exception` ("never fail the step over the proxy") and a stop must pass through."""

    def __init__(self, msg: str = NOTE) -> None:
        super().__init__(msg)


def _descendants(pid: int) -> list[int]:
    """Every process below `pid` (Linux: read from /proc; elsewhere none - the program itself is
    still ended, and on Windows taskkill /T takes the tree)."""
    kids: dict[int, list[int]] = {}
    try:
        for d in Path("/proc").iterdir():
            if d.name.isdigit():
                try:
                    stat = (d / "stat").read_text()
                    kids.setdefault(int(stat.rsplit(")", 1)[1].split()[1]), []).append(int(d.name))
                except (OSError, ValueError, IndexError):
                    continue
    except OSError:
        return []
    out, todo = [], [pid]
    while todo:
        for k in kids.get(todo.pop(), []):
            out.append(k)
            todo.append(k)
    return out


def _signal_pid(pid: int, sig: int) -> None:
    try:
        os.kill(pid, sig)
    except (ProcessLookupError, PermissionError, OSError):
        pass


class CancelToken:
    """The stop flag of one job and the programs that job started."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._event = threading.Event()
        self._procs: list[subprocess.Popen] = []
        self._below: list[int] = []                   # pids under the tracked programs, seen at cancel
        self._closers: list[Callable[[], None]] = []
        self.previous: str | None = None              # the project's status when stop was pressed

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()

    def check(self) -> None:
        if self._event.is_set():
            raise Stopped()

    # -- programs --------------------------------------------------------
    def track(self, proc: subprocess.Popen) -> None:
        with self._lock:
            self._procs = [p for p in self._procs if p.poll() is None] + [proc]
            late = self._event.is_set()
        if late:                                      # started in the instant of the stop (C4)
            self._end(proc, force=True)

    def on_stop(self, fn: Callable[[], None]) -> Callable[[], None]:
        """Call `fn` when the job is stopped (e.g. shut a socket a blocked read waits on).
        Returns the function that takes it off the list again."""
        with self._lock:
            self._closers.append(fn)
            late = self._event.is_set()
        if late:
            _quiet(fn)

        def undo() -> None:
            with self._lock:
                if fn in self._closers:
                    self._closers.remove(fn)
        return undo

    def _end(self, proc: subprocess.Popen, force: bool) -> None:
        if proc.poll() is not None:
            return
        if WINDOWS:
            _RealPopen(["taskkill", "/PID", str(proc.pid), "/T", "/F"], stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL).wait()
            return
        sig = signal.SIGKILL if force else signal.SIGTERM
        below = _descendants(proc.pid)
        with self._lock:
            self._below += [p for p in below if p not in self._below]
        try:
            proc.send_signal(sig)                     # Popen checks it has not been reaped: never a recycled pid
        except (ProcessLookupError, OSError):
            pass
        for pid in below:
            _signal_pid(pid, sig)

    def cancel(self, grace: float = GRACE) -> None:
        """Set the flag and end every tracked program (C2, C3). Returns at once; a helper thread
        sends SIGKILL to whatever is still there after `grace` seconds."""
        with self._lock:
            if self._event.is_set():
                return
            self._event.set()
            procs, closers = list(self._procs), list(self._closers)
        for fn in closers:
            _quiet(fn)
        for p in procs:
            self._end(p, force=False)
        threading.Thread(target=self._reap, args=(grace,), daemon=True).start()

    def _reap(self, grace: float) -> None:
        t0 = time.time()
        while time.time() - t0 < grace and not self.exited(0):
            time.sleep(0.05)
        with self._lock:
            procs, below = list(self._procs), list(self._below)
        for p in procs:
            self._end(p, force=True)
        if not WINDOWS:
            for pid in below:
                if _started_before(pid, t0):
                    _signal_pid(pid, signal.SIGKILL)

    def exited(self, timeout: float = GRACE + 2) -> bool:
        """True once every tracked program has exited; waits up to `timeout` seconds for it."""
        t0 = time.time()
        while True:
            with self._lock:
                procs = list(self._procs)
            if all(p.poll() is not None for p in procs):
                return True
            if time.time() - t0 >= timeout:
                return False
            time.sleep(0.05)

    def pids(self) -> list[int]:
        with self._lock:
            return [p.pid for p in self._procs]


def _started_before(pid: int, t: float) -> bool:
    """Is `pid` still the process seen before time `t` (not a new one that got the number)?"""
    try:
        return Path(f"/proc/{pid}").stat().st_ctime <= t
    except OSError:
        return False


def _quiet(fn: Callable[[], None]) -> None:
    try:
        fn()
    except Exception:
        pass


# --------------------------------------------------------------------------- the job's thread

_tls = threading.local()


def current() -> CancelToken | None:
    """The token of the job this thread is running, or None."""
    return getattr(_tls, "token", None)


@contextmanager
def bind(token: CancelToken) -> Iterator[CancelToken]:
    """Run the body as the job `token` belongs to (the JobQueue worker does this)."""
    before = current()
    _tls.token = token
    try:
        yield token
    finally:
        _tls.token = before


@contextmanager
def untracked() -> Iterator[None]:
    """Programs started in the body outlive the job (C5): a service another job will use."""
    _tls.untracked = getattr(_tls, "untracked", 0) + 1
    try:
        yield
    finally:
        _tls.untracked -= 1


def stopped() -> bool:
    """Has the job on this thread been stopped? (False on a thread with no job.)"""
    t = current()
    return t is not None and t.cancelled


def check() -> None:
    """Raise Stopped when the job on this thread has been stopped (C1)."""
    t = current()
    if t is not None:
        t.check()


def on_stop(fn: Callable[[], None]) -> Callable[[], None]:
    """token.on_stop for the job on this thread; a no-op (and a no-op undo) without one."""
    t = current()
    return t.on_stop(fn) if t is not None else (lambda: None)


# --------------------------------------------------------------------------- every program a job starts

_RealPopen = subprocess.Popen


class TrackedPopen(_RealPopen):
    """subprocess.Popen, plus: on a job's thread the new program is put on the job's token."""

    def __init__(self, *args, **kwargs) -> None:
        token = None if getattr(_tls, "untracked", 0) else current()
        if token is not None:
            token.check()                             # C4
        super().__init__(*args, **kwargs)
        if token is not None:
            token.track(self)


def install() -> None:
    """Make subprocess.Popen the tracking one (once; a test's own stand-in is left alone)."""
    if subprocess.Popen is _RealPopen:
        subprocess.Popen = TrackedPopen               # type: ignore[misc]
