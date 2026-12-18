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
      N3  when ids is non-empty, a llamacpp result always names an id in ids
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
    """The llama.cpp router runs as a system service; we only check it's answering."""
    try:
        requests.get(f"{_base()}/health", timeout=3).raise_for_status()
    except Exception:
        msg = (f"llama.cpp server is not answering at {_base()} - start llama-server "
               "(`sudo systemctl start llama-server` if you set it up as a service; see README "
               "'Install', step 3)")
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


def _gpu() -> tuple[int, int]:
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, timeout=5).stdout
    return parse_gpu_mb(out)


def _wait_for_vram(log, timeout: float = 90) -> None:
    """Block until ComfyUI/WhisperX have really let go of the GPU (invariant: load only on a free GPU)."""
    reserve = int(load_settings().get("llamacpp", {}).get("desktop_reserve_mb", 1200))
    t0 = time.time()
    while time.time() - t0 < timeout:
        used, total = _gpu()
        if vram_ready(used, total, reserve):
            return
        _emit("status", f"waiting for the GPU to free up ({used / 1024:.1f} GB in use)… {time.time() - t0:.0f}s")
        time.sleep(1)
    used, total = _gpu()
    log(f"warning: {used / 1024:.1f} GB of VRAM still in use by something else - the model may load partly on CPU")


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
    Loads only onto a free GPU, and reloads once if the model still ended up mostly on the CPU."""
    st = _status(model)
    if st == "loaded":
        return
    if st == "missing":
        raise RuntimeError(f"llama.cpp has no model '{model}' - add it to models.ini")
    for attempt in range(2):
        unload_all(log, force=True)            # also evicts a model another app loaded meanwhile
        _wait_for_vram(log)
        log(f"loading {model} in llama.cpp…")
        _load_and_wait(model, log, timeout)
        used, total = _gpu()
        if placement_ok(used, total):
            return
        log(f"{model} landed mostly on the CPU ({used / 1024:.1f} of {total / 1024:.0f} GB on GPU)"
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


def unload_all(log: Callable[[str], None] = print, force: bool = False) -> None:
    """Free VRAM before GPU-heavy steps (WhisperX, ComfyUI)."""
    if not force and not load_settings().get("llamacpp", {}).get("unload_before_gpu_steps", True):
        return
    try:
        live = loaded_models(_listing())
        for m in live:
            requests.post(f"{_base()}/models/unload", json={"model": m}, timeout=60)
        t0 = time.time()
        while live and loaded_models(_listing()) and time.time() - t0 < 60:
            time.sleep(0.5)
        if live:
            log(f"llama.cpp: unloaded {', '.join(live)} to free VRAM (other apps reload on their next request)")
    except Exception as e:  # server down - nothing is using VRAM anyway
        log(f"llama.cpp unload skipped ({e.__class__.__name__})")


def resolve(spec: str) -> str:
    """normalize_spec against what the router offers right now."""
    if spec.partition(":")[0] not in (LOCAL, "lmstudio"):
        return spec
    return normalize_spec(spec, [m.split(":", 1)[1] for m in local_models()])


# --------------------------------------------------------------------------- live I/O
# The pipeline installs a per-thread "sink" so every model call streams to the GUI:
# sink(kind, payload) with kinds: call_start, status, think, output, call_end.
import threading
import time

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


def _stream_local(payload: dict, label: str) -> str:
    """POST a streaming chat completion; forward thinking + answer tokens to the sink."""
    hb = _Heartbeat(label)
    out, in_think = [], False
    recent, since_check, finish = "", 0, None
    payload = {"max_tokens": token_budget(True), **payload}
    try:
        with requests.post(f"{_base()}/v1/chat/completions", json={**payload, "stream": True},
                           stream=True, timeout=(10, 900)) as r:
            r.raise_for_status()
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
                # Qwen-style inline <think> ... </think>
                while text:
                    if in_think:
                        end = text.find("</think>")
                        if end == -1:
                            _emit("think", text)
                            text = ""
                        else:
                            _emit("think", text[:end])
                            text, in_think = text[end + 8:], False
                    else:
                        st = text.find("<think>")
                        if st == -1:
                            out.append(text)
                            _emit("output", text)
                            text = ""
                        else:
                            if st:
                                out.append(text[:st])
                                _emit("output", text[:st])
                            text, in_think = text[st + 7:], True
    finally:
        hb.stop()
    if finish == "length":
        raise ModelLoop(f"{label} hit its {payload['max_tokens']}-token budget before finishing")
    return _strip_think("".join(out))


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
    spec = resolve(spec)                      # legacy lmstudio:* ids -> llama.cpp ids
    provider, _, model = spec.partition(":")
    think = think and getattr(_tls, "think", True)
    log(f"→ {spec}: prompt {len(system) + len(user):,} chars{'' if think else ' (no thinking)'}")
    if provider == LOCAL:
        ensure_server(log)
        ensure_loaded(model, log)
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
