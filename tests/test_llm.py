"""Invariants for the llama.cpp model routing in app/llm.py (pure parts only)."""
from hypothesis import given, strategies as st

from app.llm import _tokens, loaded_models, normalize_spec

IDS = ["gemma-4", "qwen3.8-27b-abliterated", "qwen4-35b", "qwen4-35b-uncensored"]
name = st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789-./_", min_size=1, max_size=30)
ids_st = st.lists(name, min_size=1, max_size=6, unique=True)
provider = st.sampled_from(["llamacpp", "lmstudio", "claude", "whisperx", "comfyui"])


@given(provider, name, ids_st)
def test_normalize_N1_to_N4(p, model, ids):
    spec = f"{p}:{model}"
    out = normalize_spec(spec, ids)
    if p in ("claude", "whisperx", "comfyui"):
        assert out == spec                                           # N1 others untouched
    else:
        assert out.startswith("llamacpp:")                           # N1
        got = out.split(":", 1)[1]
        assert got in ids or got == model                            # N3
        if got not in ids:                                           # ...only with nothing in common
            assert not any(_tokens(model) & _tokens(i) for i in ids)
        if p == "llamacpp" and model in ids:
            assert out == spec                                       # N2
    assert normalize_spec(out, ids) == out                           # N4


@given(st.sampled_from(["llamacpp", "lmstudio"]), name)
def test_normalize_without_server_keeps_id(p, model):
    assert normalize_spec(f"{p}:{model}", []) == f"llamacpp:{model}"


def test_legacy_lmstudio_ids_map_to_the_right_llamacpp_models():
    cases = {
        "lmstudio:google/gemma-4-26b-a4b-qat": "llamacpp:gemma-4",
        "lmstudio:qwen/qwen4-35b-a3b": "llamacpp:qwen4-35b",
        "lmstudio:qwen4-35b-a3b-uncensored": "llamacpp:qwen4-35b-uncensored",
        "lmstudio:huihui-qwen3.8-27b-abliterated": "llamacpp:qwen3.8-27b-abliterated",
        "llamacpp:gemma-4": "llamacpp:gemma-4",
    }
    for old, new in cases.items():
        assert normalize_spec(old, IDS) == new, old


@given(st.lists(st.tuples(name, st.sampled_from(["loaded", "loading", "unloaded", "failed"])), max_size=6))
def test_loaded_models_only_reports_live_ones(rows):
    listing = {"data": [{"id": i, "status": {"value": v}} for i, v in rows]}
    assert loaded_models(listing) == [i for i, v in rows if v in ("loaded", "loading")]


# --------------------------------------------------------------------------- runaway guard
from app.llm import loop_detected  # noqa: E402

alnum = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 .,:{}\"'"


@given(st.text(alphabet=alnum, max_size=600), st.text(alphabet=alnum, min_size=4, max_size=200))
def test_loop_L1_repeated_chunk_is_caught(prefix, chunk):
    reps = 400 // len(chunk) + 2
    assert loop_detected(prefix + chunk * reps)


@given(st.lists(st.sampled_from(list(alnum)), unique=True, max_size=len(alnum)).map("".join))
def test_loop_L2_L3_no_repetition_never_flagged(text):
    # all characters distinct -> no repeated substring at all (and shorter than 400 -> L3 too)
    assert not loop_detected(text)


def test_loop_real_text_is_not_flagged():
    reply = ('{"description": "A high-resolution photograph of a green printed circuit board with '
             'integrated circuits, capacitors and a large chip labeled Slot 6.", "title_match": 8, '
             '"speech_match": 2, "quality": 9, "slop": false, "reason": "The image shows actual hardware '
             'components, which relates to GPU memory, but it is a generic circuit board and does not '
             'specifically illustrate memory or the concept of speed vs capacity mentioned in the speech."}')
    assert not loop_detected(reply * 1)


def test_loop_real_runaway_json_is_flagged():
    runaway = '{"subject": "pixel art", "objects": [' + '"green pixel", ' * 60
    assert loop_detected(runaway)


# --------------------------------------------------------------------------- VRAM rules
from app.llm import parse_gpu_mb, placement_ok, vram_ready  # noqa: E402


@given(st.integers(0, 24000), st.integers(0, 24000), st.integers(8000, 48000), st.integers(0, 3000))
def test_vram_V1_ready_is_monotone(a, b, total, reserve):
    lo, hi = sorted((a, b))
    if vram_ready(hi, total, reserve):
        assert vram_ready(lo, total, reserve)


@given(st.integers(0, 24000), st.integers(0, 24000), st.integers(8000, 48000))
def test_vram_V2_placement_is_monotone(a, b, total):
    lo, hi = sorted((a, b))
    if placement_ok(lo, total):
        assert placement_ok(hi, total)


def test_vram_real_cases():
    assert parse_gpu_mb("5526, 16303\n") == (5526, 16303)
    assert vram_ready(319, 16303)                 # idle desktop
    assert not vram_ready(5526, 16303)            # ComfyUI + half-loaded model
    assert placement_ok(15085, 16303)             # the good load this morning
    assert not placement_ok(4720, 16303)          # the slow, mostly-on-CPU load


# --------------------------------------------------------------------------- other machines
from app.llm import is_router, parse_gpu_mb, placement_ok, should_reload, vram_ready  # noqa: E402


def test_an_unrelated_model_is_never_substituted():
    assert normalize_spec("llamacpp:gemma-4", ["qwen3-coder", "nomic"]) == "llamacpp:gemma-4"
    assert normalize_spec("llamacpp:gemma-4", ["gemma-3-12b", "nomic"]) == "llamacpp:gemma-3-12b"


@given(st.booleans(), st.integers(0, 48000), st.integers(2000, 48000))
def test_reload_V3_V4(was_free, used, total):
    used = min(used, total)
    r = should_reload(was_free, used, total)
    if placement_ok(used, total):
        assert not r                                                 # V4
    if was_free and total - used >= 0.1 * total:
        assert not r                                                 # V3


def test_small_model_or_big_card_is_not_reloaded():
    assert not should_reload(True, 900, 16000)        # 1 GB model, free 16 GB card
    assert not should_reload(True, 9000, 32000)       # 9 GB model, 32 GB card
    assert should_reload(False, 3000, 16000)          # GPU was busy at load: worth one retry
    assert not should_reload(False, 14000, 16000)     # ...but not when it got its share anyway


@given(st.integers(0, 48000), st.integers(0, 48000), st.integers(1000, 48000))
def test_vram_V1_monotone(a, b, total):
    lo, hi = sorted((a, b))
    if vram_ready(hi, total):
        assert vram_ready(lo, total)


def test_gpu_csv_parsing_takes_the_first_gpu_of_several():
    assert parse_gpu_mb("812, 16303\n") == (812, 16303)
    assert parse_gpu_mb("812, 16303\n10, 24564\n") == (812, 16303)
    assert parse_gpu_mb(" 5.0, 8192 ") == (5, 8192)


def test_router_is_told_apart_from_a_plain_server():
    assert is_router({"data": [{"id": "gemma-4", "status": {"value": "unloaded"}}]})
    assert not is_router({"data": [{"id": "gemma-4-Q4_0.gguf"}]})
    assert not is_router({"data": []}) and not is_router({})
