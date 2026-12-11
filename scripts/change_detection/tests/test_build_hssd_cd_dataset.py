"""Unit tests for build_hssd_cd_dataset.py helpers (no habitat-sim)."""

import inspect
import sys

from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from build_hssd_cd_dataset import (  # noqa: E402
    config_cache_name,
    env_dir_for,
    load_pipeline_config,
    plan_cache_name,
    resolve_split,
    trajectory_cache_name,
)


def test_resolve_split_train():
    splits = {"train": ["102343992"], "val": ["102344022"]}
    assert resolve_split("102343992", splits) == "train"


def test_resolve_split_val_maps_to_test():
    splits = {"train": ["102343992"], "val": ["102344022"]}
    assert resolve_split("102344022", splits) == "test"


def test_resolve_split_unknown_scene_falls_back_to_train():
    splits = {"train": ["102343992"], "val": ["102344022"]}
    assert resolve_split("999999999", splits) == "train"


def test_resolve_split_missing_keys_falls_back_to_train():
    assert resolve_split("102343992", {}) == "train"


def test_env_dir_for_train_not_prefixed():
    hssd_cd_root = Path("/hssd_cd")
    assert env_dir_for(hssd_cd_root, "train", "102343992") == hssd_cd_root / "train" / "102343992"


def test_env_dir_for_test_uses_scene_id():
    hssd_cd_root = Path("/hssd_cd")
    assert env_dir_for(hssd_cd_root, "test", "102343992") == hssd_cd_root / "test" / "102343992"


def test_load_pipeline_config_defaults():
    config = load_pipeline_config(None)
    assert config["plan_name"] == "default"
    assert config["camera"]["eye_height_m"] == 1.5
    assert config["coverage_plan"]["spacing_m"] == 1.5
    assert config["trajectory"]["fps"] == 30.0
    assert config["dataset"]["overlay"] is True


def test_load_pipeline_config_partial_override_deep_merges(tmp_path):
    override_path = tmp_path / "override.yaml"
    override_path.write_text("plan_name: coarse\ncoverage_plan:\n  spacing_m: 4.0\n")
    config = load_pipeline_config(override_path)
    assert config["plan_name"] == "coarse"
    assert config["coverage_plan"]["spacing_m"] == 4.0
    # Untouched keys/sections still fall back to the defaults.
    assert config["coverage_plan"]["yaw_count"] == 8
    assert config["camera"]["eye_height_m"] == 1.5


def test_load_pipeline_config_unknown_key_raises(tmp_path):
    override_path = tmp_path / "override.yaml"
    override_path.write_text("coverage_plan:\n  spacnig_m: 4.0\n")  # typo
    with pytest.raises(ValueError):
        load_pipeline_config(override_path)


def test_load_pipeline_config_unknown_section_raises(tmp_path):
    override_path = tmp_path / "override.yaml"
    override_path.write_text("coverge_plan:\n  spacing_m: 4.0\n")  # typo
    with pytest.raises(ValueError):
        load_pipeline_config(override_path)


def test_plan_cache_name_default_is_bare():
    assert plan_cache_name("default") == "coverage_plan.json"


def test_plan_cache_name_named():
    assert plan_cache_name("coarse") == "coverage_plan_coarse.json"


def test_trajectory_cache_name_default_is_bare():
    assert trajectory_cache_name("default") == "planned_coverage_trajectory.json"


def test_trajectory_cache_name_named():
    assert trajectory_cache_name("coarse") == "coarse_trajectory.json"


def test_config_cache_name_default_is_bare():
    assert config_cache_name("default") == "config.yaml"


def test_config_cache_name_named():
    assert config_cache_name("coarse") == "coarse_config.yaml"


if __name__ == "__main__":
    import inspect

    module = sys.modules[__name__]
    failures = []
    for name, fn in inspect.getmembers(module, inspect.isfunction):
        if name.startswith("test_"):
            try:
                fn()
                print(f"PASS: {name}")
            except AssertionError as e:
                failures.append(name)
                print(f"FAIL: {name}: {e}")
    if failures:
        print(f"\n{len(failures)} test(s) failed: {failures}")
        sys.exit(1)
    print("\nAll tests passed.")
