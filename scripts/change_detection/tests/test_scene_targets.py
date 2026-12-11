"""Unit tests for scene_targets.py -- pure Python, no habitat-sim needed."""

import sys

from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scene_targets import extract_scene_targets  # noqa: E402


def make_synthetic_scene(num_objects: int = 5) -> dict:
    return {
        "stage_instance": {"template_name": "synthetic_stage"},
        "translation_origin": "COM",
        "object_instances": [
            {
                "template_name": f"object_{i}",
                "translation": [float(i), 0.5, float(i) * 2],
                "rotation": [1.0, 0.0, 0.0, 0.0],
                "non_uniform_scale": [1.0, 1.0, 1.0],
                "motion_type": "STATIC",
            }
            for i in range(num_objects)
        ],
    }


def test_extract_scene_targets_stable_id_matches_original_index():
    scene = make_synthetic_scene(5)
    targets = extract_scene_targets(scene)

    assert [t.stable_id for t in targets] == [0, 1, 2, 3, 4]
    for t in targets:
        assert t.template_name == f"object_{t.stable_id}"


def test_extract_scene_targets_position_matches_translation():
    scene = make_synthetic_scene(3)
    targets = extract_scene_targets(scene)

    for t in targets:
        expected = tuple(scene["object_instances"][t.stable_id]["translation"])
        assert t.position == expected


def test_extract_scene_targets_includes_everything_when_opening_ids_is_none():
    scene = make_synthetic_scene(4)
    scene["object_instances"][1]["template_name"] = "204-0"  # opening/door

    targets = extract_scene_targets(scene, opening_ids=None)

    assert len(targets) == 4
    assert any(t.stable_id == 1 for t in targets)


def test_extract_scene_targets_excludes_openings_when_given():
    scene = make_synthetic_scene(4)
    scene["object_instances"][1]["template_name"] = "204-0"  # opening/door
    scene["object_instances"][3]["template_name"] = "204-0_part_1"  # decomposed suffix

    targets = extract_scene_targets(scene, opening_ids={"204-0"})

    stable_ids = {t.stable_id for t in targets}
    assert stable_ids == {0, 2}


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
