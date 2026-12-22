"""Model routing: every LLM step calls chat(model_spec, ...).

model_spec formats
  llamacpp:<model id from the llama.cpp router>   e.g. llamacpp:gemma-4
  claude:<sonnet|opus|haiku>                     -> runs `claude -p` (your Claude Code subscription)
  lmstudio:<old LM Studio id>                    -> legacy; mapped to the closest llama.cpp model

Backend: a llama.cpp router server (`llama-server` with a models.ini of presets, API on
127.0.0.1:8080 - set llamacpp.base_url in config/settings.json). It keeps one model loaded at a
time; the server may be shared with other local apps - unloading here frees VRAM, and they
reload their model on their next request.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import threading
import time
from typing import Callable

import requests

from .core import load_settings

CLAUDE_CHOICES = ["claude:sonnet", "claude:opus", "claude:haiku"]
WHISPER_CHOICES = ["whisperx:large-v3", "whisperx:medium", "whisperx:small"]
IMAGE_CHOICES = ["comfyui:flux-schnell", "none"]
LOCAL = "llamacpp"


# --------------------------------------------------------------------------- pure helpers

def _tokens(model_id: str) -> set[str]:
    return {t for t in re.split(r"[^a-z0-9]+", model_id.lower().replace(".", "")) if t}


def normalize_spec(spec: str, ids: list[str]) -> str:
    """Map any model spec onto one this machine can run.
    Invariants (tests/test_llm.py):
      N1  'lmstudio:*' becomes 'llamacpp:*'; other providers are untouched
      N2  'llamacpp:<id>' with id in ids is returned unchanged
      N3  a llamacpp result names an id in ids, or the requested model unchanged when no id
          shares a single name token with it (never an unrelated model: the step then fails
          with "no model 'x' - the server offers ..." instead of silently running another)
      N4  idempotent: normalize_spec(normalize_spec(s)) == normalize_spec(s)
    Matching: most shared name tokens, ties broken by fewest extra tokens
    ("qwen/qwen4-35b-a3b" -> "qwen4-35b", not "qwen4-35b-uncensored")."""
    provider, _, model = spec.partition(":")
    if provider not in (LOCAL, "lmstudio"):
        return spec
    if not ids or model in ids:
        return f"{LOCAL}:{model}"
    want = _tokens(model)
    best = max(ids, key=lambda i: (len(want & _tokens(i)), -len(_tokens(i) - want), -len(i)))
    if not want & _tokens(best):
        return f"{LOCAL}:{model}"
    return f"{LOCAL}:{best}"


def loaded_models(listing: dict) -> list[str]:
    """Ids the router reports as loaded or loading (GET /models payload)."""
    return [m["id"] for m in listing.get("data", [])
            if (m.get("status") or {}).get("value") in ("loaded", "loading")]


class ModelLoop(ValueError):
    """The model got stuck repeating itself or ran out of its token budget."""


def loop_detected(text: str, min_period: int = 4, max_period: int = 200, min_span: int = 400) -> bool:
    """True when the end of `text` is one chunk repeated over and over (a runaway generation).
    Invariants (tests/test_llm.py):
      L1  any chunk of length min_period..max_period repeated to cover >= min_span chars at the
          end is detected, whatever came before it
      L2  text with no repeated substring of length min_period is never flagged
      L3  text shorter than min_span is never flagged
    """
    n = len(text)
    if n < min_span:
        return False
    tail = text[-min_span:]
    for p in range(min_period, max_period + 1):
        if all(tail[i] == tail[i - p] for i in range(p, min_span)):
            return True
    return False


def parse_gpu_mb(csv: str) -> tuple[int, int]:
    """'used, total' MiB from `nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits`."""
    used, total = (int(float(x)) for x in csv.strip().splitlines()[0].split(","))
    return used, total


def vram_ready(used_mb: int, total_mb: int, reserve_mb: int = 1200) -> bool:
    """Free to load a local model: nothing but the desktop (<= reserve_mb) is using the GPU.
    Invariant V1: monotone - if ready at `used`, ready at every smaller `used`."""
    return used_mb <= min(reserve_mb, total_mb)


def placement_ok(model_mb: int, total_mb: int, min_share: float = 0.6) -> bool:
    """A freshly loaded model got a fair share of the GPU (not shoved onto the CPU).
    Invariant V2: monotone in model_mb."""
    return model_mb >= total_mb * min_share


def should_reload(was_free: bool, used_mb: int, total_mb: int, min_share: float = 0.6) -> bool:
    """Reload a freshly loaded model once? Only when it probably landed on the CPU because
    something else held the GPU - not merely because the model is small or the card is big.
    Invariants (tests/test_llm.py):
      V3  never when the GPU was free before the load and still has >= 10% of its memory free
          (a small model on a big card is fine as it is)
      V4  never when placement_ok (the model did get its share)"""
    if placement_ok(used_mb, total_mb, min_share):
        return False
    crowded_now = total_mb - used_mb < 0.1 * total_mb
    return (not was_free) or crowded_now


def should_restore(home: str | None, offered: list[str], live: list[str], ours: str | None, emptied: bool,
                   next_model: str | None = None) -> bool:
    """Put the model the interactive apps use (`home`) back on the card? Only to undo what
    ReelStudio itself did to the model server.
    Invariants (tests/test_gpu.py):
      HM1  never when there is no home model, the server does not offer it, or it is loaded
      HM2  never over a model somebody else chose: when a model is loaded that ReelStudio did
           not load itself, it stays
      HM3  yes when ReelStudio emptied the server (unload_all) and it is still empty, or the
           only model loaded is one ReelStudio loaded for a step ...
      HM4  ... except when ReelStudio's very next step runs another local model (next_model):
           that step loads its model at once, and loading `home` in between would only cost time"""
    if not home or home not in offered or home in live:
        return False
    if next_model and next_model != home:
        return False
    if live:
        return ours is not None and all(m == ours for m in live)
    return emptied or ours is not None


def is_router(listing: dict) -> bool:
    """A llama.cpp *router* (`--models-preset`) reports a load status per model; a plain
    `llama-server -m model.gguf` lists its one model with no status and cannot load/unload."""
    return any("status" in m for m in listing.get("data", []))


def token_budget(think: bool, vision: bool = False) -> int:
    """Finite max_tokens for every local call (llama.cpp's default is unlimited)."""
    b = {"think": 8192, "no_think": 2048, "vision": 768, **load_settings().get("llamacpp", {}).get("max_tokens", {})}
    return int(b["vision"] if vision else b["think"] if think else b["no_think"])


# --------------------------------------------------------------------------- llama.cpp server

def _base() -> str:
    cfg = load_settings().get("llamacpp", {})
    return cfg.get("base_url", "http://127.0.0.1:8080").rstrip("/").removesuffix("/v1")


def _listing(timeout: float = 3) -> dict:
    r = requests.get(f"{_base()}/models", timeout=timeout)
    r.raise_for_status()
    return r.json()


def ensure_server(log: Callable[[str], None] = print) -> None:
    """We never start llama.cpp ourselves; we only check that it is answering."""
    try:
        requests.get(f"{_base()}/health", timeout=3).raise_for_status()
    except Exception:
        msg = (f"llama.cpp server is not answering at {_base()} - start llama-server (README "
               "'Install', step 3), or pick a Claude model for this step")
        log(msg)
        raise RuntimeError(msg)


def local_models() -> list[str]:
    try:
        return [f"{LOCAL}:{m['id']}" for m in _listing().get("data", []) if "embed" not in m["id"].lower()]
    except Exception:
        return []


def _status(model: str, timeout: float = 3) -> str:
    for m in _listing(timeout).get("data", []):
        if m["id"] == model:
            return (m.get("status") or {}).get("value", "unknown")
    return "missing"


def _gpu() -> tuple[int, int] | None:
    """(used, total) MiB of the first NVIDIA GPU, or None when there is no nvidia-smi (AMD /
    Intel / Apple GPU, CPU-only, llama.cpp on another machine). None switches the VRAM
    hand-over logic off; the model call itself does not need it."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total",
                              "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=5)
        return parse_gpu_mb(out.stdout) if out.returncode == 0 else None
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


def _wait_for_vram(log, timeout: float = 90, settle: float = 5.0, poll: float = 1.0) -> bool:
    """Wait until ComfyUI/WhisperX have let go of the GPU. Returns True when the GPU is free
    (<= desktop_reserve_mb in use). Gives up early once usage has stopped falling for `settle`
    seconds: then nothing is being released (a browser or game simply holds that memory) and
    waiting the full timeout before every load would only make each step slower."""
    reserve = int(load_settings().get("llamacpp", {}).get("desktop_reserve_mb", 1200))
    t0 = time.time()
    lowest, since = None, t0
    while True:
        g = _gpu()
        if g is None:
            return True
        used, total = g
        if vram_ready(used, total, reserve):
            return True
        now = time.time()
        if lowest is None or used < lowest - 50:
            lowest, since = used, now
        if now - since >= settle or now - t0 >= timeout:
            log(f"note: {used / 1024:.1f} GB of VRAM is in use by other programs - loading anyway "
                "(the model may run partly on the CPU)")
            return False
        _emit("status", f"waiting for the GPU to free up ({used / 1024:.1f} GB in use)… {now - t0:.0f}s")
        time.sleep(poll)


def _load_and_wait(model: str, log, timeout: float) -> None:
    t0 = time.time()
    if _status(model, timeout=15) != "loading":
        requests.post(f"{_base()}/models/load", json={"model": model}, timeout=60).raise_for_status()
    while time.time() - t0 < timeout:
        try:
            st = _status(model, timeout=15)
        except requests.RequestException:   # a router busy loading weights can answer slowly:
            st = "loading"                  # that is not a failure, keep waiting
        if st == "loaded":
            log(f"{model} ready after {time.time() - t0:.0f}s")
            return
        if st in ("failed", "error"):
            break
        _emit("status", f"loading {model}… {time.time() - t0:.0f}s")
        time.sleep(1)
    raise RuntimeError(f"llama.cpp could not load '{model}' (status {_status(model)}) - check the llama-server output "
                       "(`journalctl -u llama-server` if it runs as a service, else its terminal)")


def ensure_loaded(model: str, log: Callable[[str], None] = print, timeout: float = 900) -> None:
    """Load `model` in the router (it evicts any other model, --models-max 1) and wait until ready.
    Loads only onto a free GPU, and reloads once if the model still ended up mostly on the CPU.
    A plain (non-router) llama-server already has its one model loaded: nothing to do."""
    listing = _listing()
    ids = [m["id"] for m in listing.get("data", [])]
    if not is_router(listing):
        if ids and model not in ids:
            log(f"note: this llama-server runs a single model ({', '.join(ids)}) - using it instead of '{model}'")
        return
    st = _status(model)
    if st == "loaded":
        return
    if st == "missing":
        offers = ", ".join(ids) or "no models at all"
        raise RuntimeError(f"llama.cpp has no model '{model}' - the server offers: {offers}. Pick one of "
                           "those for this step in the GUI, or add a [" + model + "] section to models.ini "
                           "and restart llama-server")
    share = float(load_settings().get("llamacpp", {}).get("min_gpu_share", 0.6))
    for attempt in range(2):
        unload_all(log, force=True)            # also evicts a model another app loaded meanwhile
        was_free = _wait_for_vram(log)
        log(f"loading {model} in llama.cpp…")
        _load_and_wait(model, log, timeout)
        _did["ours"], _did["emptied"] = model, False
        g = _gpu()
        if g is None or not should_reload(was_free, g[0], g[1], share):
            return
        if attempt == 1:                       # GPU first, never silently second-best (app/gpu.py)
            from . import gpu
            gpu.warn(f"{model} runs partly on the CPU because other programs hold the graphics card's memory "
                     f"({g[0] / 1024:.1f} of {g[1] / 1024:.0f} GB in use after loading)", log, kind="models")
        log(f"{model} landed mostly on the CPU ({g[0] / 1024:.1f} of {g[1] / 1024:.0f} GB on GPU)"
            + (" - reloading once" if attempt == 0 else " - continuing (slower)"))


def available_models() -> dict:
    llms = local_models()
    return {
        "llm": llms + (CLAUDE_CHOICES if shutil.which("claude") else []),
        "transcribe": WHISPER_CHOICES,
        "image": IMAGE_CHOICES,
        "vision": llms + ["none"],          # every model in models.ini has an mmproj
        "local_online": bool(llms),
        "claude_cli": bool(shutil.which("claude")),
    }


def unload_all(log: Callable[[str], None] = print, force: bool = False) -> bool:
    """Free VRAM before GPU-heavy steps (WhisperX, ComfyUI, video work that does not fit beside
    a loaded model). True when it unloaded something."""
    if not force and not load_settings().get("llamacpp", {}).get("unload_before_gpu_steps", True):
        return False
    try:
        listing = _listing()
        if not is_router(listing):
            if listing.get("data"):
                log("llama.cpp: a plain llama-server cannot unload its model - if the next GPU step "
                    "runs out of memory, start it in router mode (README 'Install', step 3)")
            return False
        live = loaded_models(listing)
        if live:
            from . import gpu
            gpu.wait_for_interactive(log)      # never take a model away from under a running answer
            _did["emptied"] = True
        for m in live:
            requests.post(f"{_base()}/models/unload", json={"model": m}, timeout=60)
        t0 = time.time()
        while live and loaded_models(_listing()) and time.time() - t0 < 60:
            time.sleep(0.5)
        if live:
            log(f"llama.cpp: unloaded {', '.join(live)} to free VRAM (other apps reload on their next request)")
        return bool(live)
    except Exception as e:  # server down - nothing is using VRAM anyway
        log(f"llama.cpp unload skipped ({e.__class__.__name__})")
        return False


# --------------------------------------------------------------------------- sharing the server with interactive apps
#
# The same llama.cpp server answers the glasses and the assistant (app/gpu.py, rule 3). Who is
# being answered right now is in GET /slots (per model, on a router): one entry per slot with
# "is_processing". ReelStudio's own requests are counted here (_mine) and taken off.

_did = {"ours": None, "emptied": False}       # what ReelStudio last did to the server (for should_restore)
_mine = 0
_mine_lock = threading.Lock()


class _Own:
    """Marks one request of our own as in flight (`with _Own():`)."""

    def __enter__(self) -> None:
        global _mine
        with _mine_lock:
            _mine += 1

    def __exit__(self, *exc) -> None:
        global _mine
        with _mine_lock:
            _mine -= 1


def interactive_busy() -> bool:
    """Is the model server answering somebody else right now? False when it cannot be asked
    (not running, no /slots): then nobody is using the card through it. Only LOADED models are
    asked about - a question about another model would make the router load it."""
    from . import gpu
    try:
        listing = _listing(timeout=2)
        if is_router(listing):
            states = {m["id"]: (m.get("status") or {}).get("value") for m in listing.get("data", [])}
            if "loading" in states.values():          # somebody asked for a model (our own loads never
                return True                           # look here: they wait for the load themselves)
            ids = [i for i, st in states.items() if st == "loaded"]
            urls = [(f"{_base()}/slots", {"model": i}) for i in ids]
        else:
            urls = [(f"{_base()}/slots", None)]
        processing: list[dict] = []
        for url, params in urls:
            r = requests.get(url, params=params, timeout=2)
            if r.ok and isinstance(r.json(), list):
                processing += r.json()
        return gpu.others_busy(processing, _mine)                                    # IW0
    except (requests.RequestException, ValueError, KeyError, TypeError):
        return False


def changed_server() -> bool:
    """Has ReelStudio emptied the model server or loaded a model on it since the last restore_home?"""
    return _did["ours"] is not None or bool(_did["emptied"])


def home_model() -> str | None:
    """The model interactive apps expect to find loaded (settings llamacpp.home_model)."""
    return (load_settings().get("llamacpp", {}).get("home_model") or "").strip() or None


def restore_home(log: Callable[[str], None] = print, next_model: str | None = None) -> bool:
    """Put the interactive apps' model back when ReelStudio emptied the server for a GPU step
    (WhisperX, ComfyUI, video) or switched it to another model and is done (should_restore,
    HM1-HM4). next_model: the local model ReelStudio's next step runs, if it runs one.
    Returns whether it loaded it. Never raises over a server that is down or busy."""
    home = home_model()
    if not home or (_did["ours"] is None and not _did["emptied"]):
        return False
    try:
        listing = _listing()
        if not is_router(listing):
            return False
        offered = [m["id"] for m in listing.get("data", [])]
        live = loaded_models(listing)
        from . import gpu
        if home in live:
            # somebody asked for it while ReelStudio's GPU work held the card's memory: it may have
            # been put mostly on the CPU - then it is loaded once more, now that there is room
            g = _gpu() if _did["emptied"] and live == [home] else None
            share = float(load_settings().get("llamacpp", {}).get("min_gpu_share", 0.6))
            _did["ours"], _did["emptied"] = None, False
            if g is None or not should_reload(False, g[0], g[1], share):
                return False
            gpu.wait_for_interactive(log)
            log(f"{home} was loaded while the graphics card was busy and sits mostly on the CPU - loading it again")
            requests.post(f"{_base()}/models/unload", json={"model": home}, timeout=60)
            t0 = time.time()
            while loaded_models(_listing()) and time.time() - t0 < 60:
                time.sleep(0.5)
            _load_and_wait(home, log, 900)
            return True
        if not should_restore(home, offered, live, _did["ours"], _did["emptied"], next_model):
            return False
        gpu.wait_for_interactive(log)
        _wait_for_vram(log)
        log(f"putting {home} back on the model server (other apps use it)…")
        _load_and_wait(home, log, 900)
        _did["ours"], _did["emptied"] = None, False
        return True
    except (requests.RequestException, RuntimeError, ValueError, KeyError) as e:
        log(f"could not put {home} back on the model server ({e.__class__.__name__}) - it loads on its next request")
        return False


def resolve(spec: str) -> str:
    """normalize_spec against what the router offers right now."""
    if spec.partition(":")[0] not in (LOCAL, "lmstudio"):
        return spec
    try:
        listing = _listing()
    except Exception:
        return normalize_spec(spec, [])
    ids = [m["id"] for m in listing.get("data", []) if "embed" not in m["id"].lower()]
    if len(ids) == 1 and not is_router(listing):
        return f"{LOCAL}:{ids[0]}"             # a plain server answers as its one model
    return normalize_spec(spec, ids)


# --------------------------------------------------------------------------- live I/O
# The pipeline installs a per-thread "sink" so every model call streams to the GUI:
# sink(kind, payload) with kinds: call_start, status, think, output, call_end.
import threading

_tls = threading.local()


def set_sink(fn) -> None:
    _tls.sink = fn


def set_think(allowed: bool) -> None:
    """Per-step switch from the GUI: when False, every call in this step skips hidden thinking."""
    _tls.think = allowed


def _emit(kind: str, payload) -> None:
    fn = getattr(_tls, "sink", None)
    if fn:
        try:
            fn(kind, payload)
        except Exception:
            pass


class _Heartbeat:
    """Emits 'waiting on <model>… Ns' every few seconds until the first token arrives."""

    def __init__(self, label: str) -> None:
        self.label, self.t0, self.first = label, time.time(), threading.Event()
        self.sink = getattr(_tls, "sink", None)
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self) -> None:
        while not self.first.wait(5):
            if self.sink:
                self.sink("status", f"waiting on {self.label}… {time.time() - self.t0:.0f}s")

    def got_token(self) -> None:
        if not self.first.is_set():
            self.first.set()
            _emit("status", f"{self.label} answering (first token after {time.time() - self.t0:.1f}s)")

    def stop(self) -> None:
        self.first.set()


# --------------------------------------------------------------------------- chat

def _strip_think(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()


def _partial_tag(text: str, tag: str) -> int:
    """Length of the longest end of `text` that is the start of `tag` (0 if none) - the part
    to hold back until the next chunk shows whether the tag completes.
    Invariant T1 (tests/test_llm.py): the answer is the same however the stream is chunked."""
    for n in range(min(len(tag) - 1, len(text)), 0, -1):
        if text.endswith(tag[:n]):
            return n
    return 0


def _stream_local(payload: dict, label: str) -> str:
    """POST a streaming chat completion; forward thinking + answer tokens to the sink.
    A stopped job (app/cancel.py) ends the call: the connection is shut from the stopping
    thread, so a read that waits for the next token returns at once, and llama.cpp stops
    generating when its client is gone. Only the wait for the response to BEGIN cannot be cut
    short; the job then stops at the first byte."""
    from . import cancel
    hb = _Heartbeat(label)
    undo = lambda: None
    out, in_think, carry = [], False, ""
    recent, since_check, finish = "", 0, None
    payload = {"max_tokens": token_budget(True), **payload}
    try:
        with _Own(), requests.post(f"{_base()}/v1/chat/completions", json={**payload, "stream": True},
                                   stream=True, timeout=(10, 900)) as r:
            r.raise_for_status()
            undo = cancel.on_stop(lambda: _hang_up(r))
            for raw_b in r.iter_lines():          # bytes: decode UTF-8 ourselves (no charset header)
                raw = raw_b.decode("utf-8", errors="replace") if raw_b else ""
                if not raw or not raw.startswith("data:"):
                    continue
                data = raw[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    choice = json.loads(data)["choices"][0]
                    delta = choice.get("delta", {})
                    finish = choice.get("finish_reason") or finish
                except (json.JSONDecodeError, KeyError, IndexError):
                    continue
                piece = (delta.get("reasoning_content") or delta.get("reasoning") or "") + (delta.get("content") or "")
                recent = (recent + piece)[-2000:]
                since_check += len(piece)
                if since_check >= 200:                       # runaway guard (invariants L1-L3)
                    since_check = 0
                    if loop_detected(recent):
                        _emit("status", f"{label} got stuck repeating itself - stopped")
                        raise ModelLoop(f"{label} got stuck repeating itself")
                reasoning = delta.get("reasoning_content") or delta.get("reasoning")
                if reasoning:
                    hb.got_token()
                    _emit("think", reasoning)
                text = delta.get("content")
                if not text:
                    continue
                hb.got_token()
                # Qwen-style inline <think> ... </think>; a tag may arrive split over two chunks
                text, carry = carry + text, ""
                while text:
                    tag = "</think>" if in_think else "<think>"
                    at = text.find(tag)
                    if at == -1:
                        keep = _partial_tag(text, tag)
                        text, carry = text[:len(text) - keep], text[len(text) - keep:]
                        if text:
                            (_emit("think", text) if in_think else (out.append(text), _emit("output", text)))
                        break
                    if at:
                        (_emit("think", text[:at]) if in_think else (out.append(text[:at]), _emit("output", text[:at])))
                    text, in_think = text[at + len(tag):], not in_think
            if carry and not in_think:
                out.append(carry)
                _emit("output", carry)
    except requests.RequestException:
        cancel.check()                    # the broken read is our own hang-up
        raise
    finally:
        undo()
        hb.stop()
    cancel.check()                        # a stream cut by a stop is not an answer
    if finish == "length":
        raise ModelLoop(f"{label} hit its {payload['max_tokens']}-token budget before finishing")
    return _strip_think("".join(out))


def _hang_up(r) -> None:
    """Shut the socket under a streaming response so a blocked read in another thread returns."""
    import socket
    sock = getattr(getattr(r.raw, "connection", None), "sock", None) or getattr(getattr(r.raw, "_connection", None), "sock", None)
    if sock is not None:
        sock.shutdown(socket.SHUT_RDWR)


NO_THINK = {"reasoning_effort": "none", "chat_template_kwargs": {"enable_thinking": False}}   # Gemma uses the first, Qwen templates the second


def _chat_local(model: str, system: str, user: str, temperature: float,
                think: bool = True) -> str:
    return _stream_local({
        "model": model,
        "temperature": temperature,
        "max_tokens": token_budget(think),
        **({} if think else NO_THINK),   # skip hidden "thinking"
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": user}],
    }, model)


def _chat_claude(model: str, system: str, user: str) -> str:
    exe = shutil.which("claude")
    if not exe:
        raise RuntimeError("`claude` CLI not found on PATH")
    prompt = f"{system}\n\n---\n\n{user}"
    hb = _Heartbeat(f"claude {model}")
    try:
        p = subprocess.run([exe, "-p", "--model", model, "--output-format", "text"],
                           input=prompt, capture_output=True, text=True, timeout=900)
    finally:
        hb.stop()
    if p.returncode != 0:
        raise RuntimeError(f"claude -p failed: {p.stderr.strip()[:500]}")
    _emit("output", p.stdout)
    return p.stdout.strip()


def chat(spec: str, system: str, user: str, temperature: float = 0.4,
         log: Callable[[str], None] = print, think: bool = True) -> str:
    asked, spec = spec, resolve(spec)         # legacy lmstudio:* ids -> llama.cpp ids
    provider, _, model = spec.partition(":")
    if spec != asked and asked.partition(":")[0] == LOCAL:
        log(f"note: '{asked}' is not on the llama.cpp server - using the closest match '{spec}'")
    think = think and getattr(_tls, "think", True)
    log(f"→ {spec}: prompt {len(system) + len(user):,} chars{'' if think else ' (no thinking)'}")
    if provider == LOCAL:
        ensure_server(log)
        ensure_loaded(model, log)
        from . import gpu
        gpu.wait_for_interactive(log)          # our question waits while somebody else is being answered
    _emit("call_start", {"model": spec, "prompt": f"{system}\n\n---\n\n{user}", "think": think})
    t0 = time.time()
    try:
        if provider == LOCAL:
            out = _chat_local(model, system, user, temperature, think)
        elif provider == "claude":
            out = _chat_claude(model, system, user)
        else:
            raise ValueError(f"unknown model provider in '{spec}'")
    except Exception as e:
        _emit("call_end", {"error": str(e), "seconds": time.time() - t0})
        raise
    _emit("call_end", {"seconds": time.time() - t0})
    log(f"← {spec}: {len(out):,} chars in {time.time() - t0:.1f}s")
    return out


def extract_json(text: str):
    """Pull the first JSON object/array out of a model reply (handles ``` fences)."""
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.S)
    if fence:
        text = fence.group(1)
    for opener, closer in (("{", "}"), ("[", "]")):
        start = text.find(opener)
        end = text.rfind(closer)
        if start != -1 and end > start:
            try:
                return json.loads(text[start:end + 1])
            except json.JSONDecodeError:
                continue
    raise ValueError("model reply contained no valid JSON")


def chat_json(spec: str, system: str, user: str, log: Callable[[str], None] = print,
              retries: int = 2, think: bool = True):
    """chat() that insists on JSON, re-asking with the parse error if needed."""
    msg = user
    for attempt in range(retries + 1):
        try:
            reply = chat(spec, system + "\nReply with ONLY valid JSON, no prose.", msg, log=log, think=think,
                         temperature=0.4 + 0.2 * attempt)
            return extract_json(reply)
        except ValueError as e:                       # bad JSON, a loop, or out of budget
            log(f"JSON parse failed (attempt {attempt + 1}): {e}")
            msg = user + f"\n\nYour previous reply was not valid JSON ({e}). Reply with JSON only."
            if think and "budget" in str(e) and attempt == retries - 1:
                think = False                         # thinking ran away twice: answer directly
                log("thinking used up the budget twice - last try without thinking")
    raise RuntimeError("model never returned valid JSON")


# --------------------------------------------------------------------------- vision

def vision_json(spec: str, prompt: str, image_path, log: Callable[[str], None] = print,
                max_side: int = 640):
    """Ask a vision model (llama.cpp model with an mmproj) about one image; returns parsed JSON."""
    import base64
    import io

    from PIL import Image

    spec = resolve(spec)
    provider, _, model = spec.partition(":")
    if provider != LOCAL:
        raise ValueError(f"vision check needs a local llama.cpp vision model, got '{spec}'")
    ensure_server(log)
    ensure_loaded(model, log)
    from . import gpu
    gpu.wait_for_interactive(log)
    img = Image.open(image_path).convert("RGB")
    img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=85)
    url = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
    for attempt in range(2):
        _emit("call_start", {"model": spec, "prompt": prompt, "image": str(image_path), "think": False})
        t0 = time.time()
        try:
            text = _stream_local({
                "model": model, "temperature": 0.3 * attempt, **NO_THINK,
                "max_tokens": token_budget(False, vision=True),
                "messages": [{"role": "user", "content": [
                    {"type": "text", "text": prompt + "\nReply with ONLY valid JSON."},
                    {"type": "image_url", "image_url": {"url": url}}]}]}, model)
        except ModelLoop as e:
            _emit("call_end", {"error": str(e), "seconds": time.time() - t0})
            log(f"vision attempt {attempt + 1}: {e} - retrying")
            continue
        except Exception as e:
            _emit("call_end", {"error": str(e), "seconds": time.time() - t0})
            raise
        _emit("call_end", {"seconds": time.time() - t0})
        try:
            return extract_json(text)
        except ValueError as e:
            log(f"vision JSON parse failed (attempt {attempt + 1}): {e}")
    raise RuntimeError("vision model never returned valid JSON")
