"""Layered settings: tracked defaults + the user's untracked overlay (invariants M1-M3)."""
from __future__ import annotations

import copy
import json

import pytest
from hypothesis import given, settings, strategies as st

from app import core
from app.core import SettingsError, deep_diff, deep_merge

leaf = st.one_of(st.integers(-5, 5), st.booleans(), st.text(max_size=4), st.none(),
                 st.lists(st.integers(0, 3), max_size=3))
tree = st.recursive(st.dictionaries(st.sampled_from("abcd"), leaf, max_size=4),
                    lambda kids: st.dictionaries(st.sampled_from("abcd"), st.one_of(leaf, kids), max_size=4),
                    max_leaves=12)


@given(tree)
def test_M1_empty_overlay_changes_nothing(base):
    assert deep_merge(base, {}) == base


@given(tree, tree)
@settings(max_examples=300)
def test_M2_diff_then_merge_round_trips(base, over):
    x = deep_merge(base, over)                 # any settings reachable from the defaults
    assert deep_merge(base, deep_diff(base, x)) == x


@given(tree, tree)
def test_M3_arguments_are_not_modified(base, over):
    b, o = copy.deepcopy(base), copy.deepcopy(over)
    out = deep_merge(base, over)
    deep_diff(base, out)
    assert base == b and over == o
    for k, v in out.items():                    # and the result shares no dict with its inputs
        if isinstance(v, dict):
            assert v is not base.get(k) and v is not over.get(k)


@given(tree)
def test_diff_of_identical_settings_is_empty(base):
    assert deep_diff(base, copy.deepcopy(base)) == {}


def test_defaults_file_is_complete_and_well_typed():
    """Every key the code reads without a fallback must exist in the shipped defaults."""
    s = core._read_settings_file(core.ROOT / "config" / "settings.json")
    from app.pipeline import STEPS
    assert isinstance(s["server"]["port"], int) and isinstance(s["fps"], int)
    assert isinstance(s["target_seconds"], (int, float))
    for name, _title, kind in STEPS:
        if kind:
            assert isinstance(s["steps"][name], str), name
    for section in ("cutting", "captions", "overlays", "style", "keys", "comfyui", "llamacpp",
                    "motion", "split", "think"):
        assert isinstance(s[section], dict), section
    assert s["keys"]["pexels"] == "", "a real API key must never be committed"


def test_new_defaults_reach_a_user_with_local_changes(workspace):
    core.save_settings({**core.load_settings(), "target_seconds": 45})
    d = json.loads(workspace.config.read_text())
    d["brand_new"] = {"option": 1}
    d["fps"] = 60
    workspace.config.write_text(json.dumps(d))
    s = core.load_settings()
    assert s["brand_new"] == {"option": 1} and s["fps"] == 60 and s["target_seconds"] == 45


def test_local_overlay_may_be_hand_written_and_partial(workspace):
    workspace.local.write_text('{"captions": {"y": 1200}, "server": {"port": 9000}}')
    s = core.load_settings()
    assert s["captions"]["y"] == 1200 and s["captions"]["font_size"] == 112 and s["server"]["port"] == 9000


@pytest.mark.parametrize("text", ["{", "[1, 2]", '"text"', ""])
def test_unusable_local_file_raises_a_fixable_error(workspace, text):
    workspace.local.write_text(text)
    with pytest.raises(SettingsError) as e:
        core.load_settings()
    assert str(workspace.local) in str(e.value)


def test_missing_defaults_file_raises_a_fixable_error(workspace):
    workspace.config.unlink()
    with pytest.raises(SettingsError, match="git checkout"):
        core.load_settings()


def test_data_root_follows_REELSTUDIO_HOME(tmp_path):
    """A fresh interpreter with REELSTUDIO_HOME set keeps all data out of the checkout."""
    import os
    import subprocess
    import sys
    home = tmp_path / "my data"                         # a path with a space, on purpose
    code = ("from app import core; print(core.INBOX); print(core.LOCAL_CONFIG); "
            "core.save_settings({**core.load_settings(), 'fps': 25}); print(core.load_settings()['fps'])")
    out = subprocess.run([sys.executable, "-c", code], cwd=core.ROOT, text=True, capture_output=True,
                         env={**os.environ, "REELSTUDIO_HOME": str(home), "PYTHONUTF8": "1"}, check=True).stdout.split("\n")
    assert out[0] == str((home / "Inbox").resolve()) and out[2] == "25"
    assert (home / "config" / "settings.local.json").exists() and (home / "Projects").is_dir()
