"""app/llm.py against a fake llama.cpp server: the paths that differ from machine to machine
(no nvidia-smi, a plain server instead of a router, other model names, a busy GPU)."""
from __future__ import annotations

import subprocess
import time

import pytest

from app import core, llm
from tests.fakes import fake_llama


@pytest.fixture
def server(workspace, monkeypatch):
    """Returns start(**kw) -> FakeLlama, with settings pointed at it and sleeps removed."""
    stack = []

    def start(**kw):
        cm = fake_llama(**kw)
        fake = cm.__enter__()
        stack.append(cm)
        core.save_settings({**core.load_settings(),
                            "llamacpp": {**core.load_settings()["llamacpp"], "base_url": fake.url}})
        return fake
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    yield start
    for cm in stack:
        cm.__exit__(None, None, None)


@pytest.fixture
def gpu(monkeypatch):
    """Set gpu.value to (used, total), a list of them (one per call), or None for 'no nvidia-smi'."""
    class G:
        value = None
        calls = 0
    real = subprocess.run

    def run(cmd, *a, **k):
        if cmd and cmd[0] == "nvidia-smi":
            G.calls += 1
            v = G.value
            if isinstance(v, list):
                v = v.pop(0) if len(v) > 1 else v[0]
            if v is None:
                raise FileNotFoundError(2, "No such file or directory: 'nvidia-smi'")
            return subprocess.CompletedProcess(cmd, 0, f"{v[0]}, {v[1]}\n", "")
        return real(cmd, *a, **k)
    monkeypatch.setattr(llm.subprocess, "run", run)
    return G


def logs():
    out = []
    return out, out.append


# ------------------------------------------------------------------ no NVIDIA GPU

def test_chat_works_without_nvidia_smi(server, gpu):
    fake = server()
    gpu.value = None
    out, log = logs()
    assert llm.chat_json("llamacpp:gemma-4", "sys", "user", log=log) == {"ok": True}
    assert fake.loads == ["gemma-4"]


def test_nvidia_smi_that_errors_is_treated_as_no_gpu(server, monkeypatch):
    server()
    monkeypatch.setattr(llm.subprocess, "run",
                        lambda cmd, *a, **k: subprocess.CompletedProcess(cmd, 9, "", "NVIDIA-SMI has failed"))
    assert llm._gpu() is None
    assert llm.chat("llamacpp:gemma-4", "s", "u", log=lambda m: None) == '{"ok": true}'


# ------------------------------------------------------------------ plain llama-server

def test_plain_server_just_works_and_is_never_asked_to_load(server, gpu):
    fake = server(models=("gemma-4-26B-Q4_0.gguf",), router=False)
    out, log = logs()
    assert llm.chat_json("llamacpp:gemma-4", "sys", "user", log=log) == {"ok": True}
    assert fake.loads == [] and fake.unloads == []
    assert not any(path.startswith("/models/") for path, _ in fake.requests)


def test_plain_server_with_another_model_says_which_one_answers(server, gpu):
    server(models=("qwen3-coder.gguf",), router=False)
    out, log = logs()
    llm.chat("llamacpp:gemma-4", "s", "u", log=log)
    assert any("qwen3-coder.gguf" in m and "gemma-4" in m for m in out)


def test_unload_before_gpu_steps_on_a_plain_server_explains_itself(server):
    fake = server(models=("m.gguf",), router=False)
    out, log = logs()
    llm.unload_all(log)
    assert fake.unloads == [] and any("router mode" in m for m in out)


# ------------------------------------------------------------------ model names

def test_missing_model_error_lists_what_the_server_offers(server, gpu):
    server(models=("qwen3-coder", "nomic"))
    with pytest.raises(RuntimeError) as e:
        llm.chat("llamacpp:gemma-4", "s", "u", log=lambda m: None)
    msg = str(e.value)
    assert "no model 'gemma-4'" in msg and "qwen3-coder" in msg and "models.ini" in msg


def test_close_name_is_used_and_the_substitution_is_logged(server, gpu):
    fake = server(models=("gemma-4-26b-qat", "qwen4-35b"))
    out, log = logs()
    llm.chat("llamacpp:gemma-4", "s", "u", log=log)
    assert fake.loads == ["gemma-4-26b-qat"]
    assert any("closest match" in m and "gemma-4-26b-qat" in m for m in out)


def test_models_endpoint_lists_router_models_without_embedders(server):
    server(models=("gemma-4", "nomic-embed-text"))
    m = llm.available_models()
    assert m["llm"][0] == "llamacpp:gemma-4" and not any("embed" in x for x in m["llm"])
    assert m["local_online"] is True and "none" in m["vision"]


# ------------------------------------------------------------------ server down

def test_server_down_error_names_the_address_and_the_way_out(workspace, monkeypatch):
    core.save_settings({**core.load_settings(), "llamacpp": {"base_url": "http://127.0.0.1:9"}})
    with pytest.raises(RuntimeError) as e:
        llm.chat("llamacpp:gemma-4", "s", "u", log=lambda m: None)
    assert "http://127.0.0.1:9" in str(e.value) and "Claude" in str(e.value)
    assert llm.available_models()["local_online"] is False
    llm.unload_all(lambda m: None)                      # must not raise


def test_base_url_with_v1_suffix_or_trailing_slash_is_accepted(server, gpu):
    fake = server()
    core.save_settings({**core.load_settings(), "llamacpp": {"base_url": fake.url + "/v1/"}})
    assert llm.chat("llamacpp:gemma-4", "s", "u", log=lambda m: None) == '{"ok": true}'


# ------------------------------------------------------------------ VRAM hand-over

def test_small_model_on_a_free_gpu_is_loaded_once(server, gpu):
    fake = server()
    gpu.value = [(300, 16000), (900, 16000)]            # free before, 0.9 GB after the load
    out, log = logs()
    llm.ensure_loaded("gemma-4", log)
    assert fake.loads == ["gemma-4"] and not any("CPU" in m for m in out)


def test_model_squeezed_out_by_another_program_is_reloaded_once(server, gpu, monkeypatch):
    fake = server()
    gpu.value = [(4000, 16000)]             # 4 GB held by something else, before and after
    clock = [0.0]
    monkeypatch.setattr(llm.time, "time", lambda: clock[0])
    monkeypatch.setattr(llm.time, "sleep", lambda s: clock.__setitem__(0, clock[0] + s))
    out, log = logs()
    llm.ensure_loaded("gemma-4", log)
    assert fake.loads == ["gemma-4", "gemma-4"] and any("continuing (slower)" in m for m in out)


def test_a_busy_desktop_does_not_stall_every_load_for_90s(server, gpu, monkeypatch):
    """4 GB held by a browser never drops: stop waiting once it is clearly not being released."""
    server()
    gpu.value = [(4000, 16000)]
    clock = [1000.0]
    monkeypatch.setattr(llm.time, "time", lambda: clock[0])
    monkeypatch.setattr(llm.time, "sleep", lambda s: clock.__setitem__(0, clock[0] + s))
    out, log = logs()
    assert llm._wait_for_vram(log) is False
    assert clock[0] - 1000.0 <= 6 and any("other programs" in m for m in out)


def test_vram_that_is_still_falling_is_waited_for(server, gpu, monkeypatch):
    server()
    gpu.value = [(12000, 16000), (9000, 16000), (5000, 16000), (2000, 16000), (700, 16000)]
    clock = [0.0]
    monkeypatch.setattr(llm.time, "time", lambda: clock[0])
    monkeypatch.setattr(llm.time, "sleep", lambda s: clock.__setitem__(0, clock[0] + s))
    assert llm._wait_for_vram(lambda m: None) is True


def test_failed_load_points_at_the_server_output(server, gpu):
    fake = server()
    fake.fail_load.add("gemma-4")
    with pytest.raises(RuntimeError, match="could not load 'gemma-4'"):
        llm.ensure_loaded("gemma-4", lambda m: None, timeout=5)


# ------------------------------------------------------------------ streaming

def test_reasoning_and_inline_think_tags_are_kept_out_of_the_answer(server, gpu):
    server(reply='<think>hmm, let me see</think>{"a": 1}', reasoning="hidden reasoning")
    seen = []
    llm.set_sink(lambda kind, payload: seen.append((kind, payload)))
    try:
        out = llm.chat("llamacpp:gemma-4", "s", "u", log=lambda m: None)
    finally:
        llm.set_sink(None)
    assert out == '{"a": 1}'
    think = "".join(p for k, p in seen if k == "think")
    assert "hidden reasoning" in think and "let me see" in think
    assert [k for k, _ in seen][0] == "call_start" and [k for k, _ in seen][-1] == "call_end"


def test_running_out_of_tokens_is_reported_as_a_budget_problem(server, gpu):
    server(reply='{"a": ', finish="length")
    with pytest.raises(llm.ModelLoop, match="budget"):
        llm.chat("llamacpp:gemma-4", "s", "u", log=lambda m: None)


def test_chat_json_retries_then_gives_up_clearly(server, gpu):
    fake = server(reply="I cannot answer in JSON, sorry")
    out, log = logs()
    with pytest.raises(RuntimeError, match="never returned valid JSON"):
        llm.chat_json("llamacpp:gemma-4", "s", "u", log=log, retries=2)
    assert sum(1 for path, _ in fake.requests if path == "/v1/chat/completions") == 3


def test_no_think_is_sent_when_thinking_is_off(server, gpu):
    fake = server()
    llm.chat("llamacpp:gemma-4", "s", "u", log=lambda m: None, think=False)
    body = [b for path, b in fake.requests if path == "/v1/chat/completions"][-1]
    assert body["reasoning_effort"] == "none" and body["max_tokens"] > 0 and body["stream"] is True


# ------------------------------------------------------------------ other providers

def test_vision_refuses_a_non_local_model_with_a_clear_message(workspace):
    with pytest.raises(ValueError, match="local llama.cpp vision model"):
        llm.vision_json("claude:sonnet", "what is this", "x.png")


def test_claude_without_the_cli_says_so(workspace, monkeypatch):
    monkeypatch.setattr(llm.shutil, "which", lambda name: None)
    with pytest.raises(RuntimeError, match="claude"):
        llm.chat("claude:sonnet", "s", "u", log=lambda m: None)
    assert llm.available_models()["claude_cli"] is False


def test_unknown_provider_is_rejected(workspace):
    with pytest.raises(ValueError, match="unknown model provider"):
        llm.chat("openai:gpt", "s", "u", log=lambda m: None)


@pytest.mark.parametrize("size", [1, 2, 3, 5, 7, 8, 11, 1000])
def test_T1_answer_is_the_same_however_the_stream_is_chunked(server, gpu, size):
    fake = server(reply='pre <think>a < b, so </thin not yet</think>{"a": "<b>"} <thi')
    fake.chunks = lambda: [fake.reply[i:i + size] for i in range(0, len(fake.reply), size)]
    seen = []
    llm.set_sink(lambda kind, payload: seen.append((kind, payload)))
    try:
        out = llm.chat("llamacpp:gemma-4", "s", "u", log=lambda m: None)
    finally:
        llm.set_sink(None)
    assert out == 'pre {"a": "<b>"} <thi'
    assert "".join(p for k, p in seen if k == "think") == "a < b, so </thin not yet"
