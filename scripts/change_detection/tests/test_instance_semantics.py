"""Unit tests for instance_semantics.py file handling (no habitat-sim)."""

import json
import sys
import tempfile

from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from instance_semantics import (  # noqa: E402
    build_empty_objects_scene,
    load_kept_stable_ids,
    parse_state_handle,
)


def test_parse_state_handle():
    assert parse_state_handle("102343992__state_00") == ("102343992", "state_00")
    assert parse_state_handle("108736611_177263226__state_03") == (
        "108736611_177263226",
        "state_03",
    )


def test_parse_state_handle_rejects_missing_separator():
    try:
        parse_state_handle("not_a_handle")
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_load_kept_stable_ids():
    with tempfile.TemporaryDirectory() as tmp:
        meta_dir = Path(tmp)
        scene_meta_dir = meta_dir / "999"
        scene_meta_dir.mkdir()
        (scene_meta_dir / "state_00.objects_meta.json").write_text(
            json.dumps(
                [
                    {"stable_id": 2, "template_name": "a"},
                    {"stable_id": 5, "template_name": "b"},
                ]
            )
        )

        kept = load_kept_stable_ids(meta_dir, "999__state_00")

        assert kept == {2, 5}


def _make_fake_scene_json() -> dict:
    return {
        "stage_instance": {"template_name": "stages/999"},
        "translation_origin": "asset_local",
        "object_instances": [
            {
                "template_name": "chair_hash",
                "translation": [1.0, 0.0, 0.0],
                "rotation": [1.0, 0.0, 0.0, 0.0],
                "non_uniform_scale": [1.0, 1.0, 1.0],
                "motion_type": "STATIC",
            },
            {
                "template_name": "chair_hash",
                "translation": [2.0, 0.0, 0.0],
                "rotation": [1.0, 0.0, 0.0, 0.0],
                "non_uniform_scale": [1.6, 1.7, 0.8],
                "motion_type": "STATIC",
            },
        ],
    }


def test_build_empty_objects_scene_preserves_other_fields():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        scenes_cd_dir = tmp_path / "scenes-cd"
        scenes_cd_dir.mkdir()
        scene_json = _make_fake_scene_json()
        (scenes_cd_dir / "999__state_00.scene_instance.json").write_text(
            json.dumps(scene_json)
        )
        cache_dir = tmp_path / "scenes-cd-empty-objects"

        empty_path = build_empty_objects_scene(
            scenes_cd_dir, "999__state_00", cache_dir
        )

        assert empty_path == cache_dir / "999__state_00.scene_instance.json"
        empty = json.loads(empty_path.read_text())
        assert empty["object_instances"] == []
        assert empty["stage_instance"] == scene_json["stage_instance"]
        assert empty["translation_origin"] == scene_json["translation_origin"]


def test_build_empty_objects_scene_is_cached():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        scenes_cd_dir = tmp_path / "scenes-cd"
        scenes_cd_dir.mkdir()
        (scenes_cd_dir / "999__state_00.scene_instance.json").write_text(
            json.dumps(_make_fake_scene_json())
        )
        cache_dir = tmp_path / "scenes-cd-empty-objects"

        first = build_empty_objects_scene(scenes_cd_dir, "999__state_00", cache_dir)
        mtime_first = first.stat().st_mtime_ns

        second = build_empty_objects_scene(scenes_cd_dir, "999__state_00", cache_dir)

        assert second == first
        assert second.stat().st_mtime_ns == mtime_first  # not rewritten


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
