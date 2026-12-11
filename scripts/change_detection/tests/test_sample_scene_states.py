"""Unit tests for sample_scene_states.py, using a small synthetic scene fixture."""

import csv
import json
import random
import sys
import tempfile

from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sample_scene_states import (  # noqa: E402
    SampleConfig,
    build_objects_meta,
    build_state_scene_instance,
    generate_states_for_scene,
    jaccard_distance,
    load_opening_template_ids,
    load_stair_template_ids,
    matches_template_id,
    process_scene,
    sample_kept_indices,
    state_handle,
    write_cd_dataset_config,
)


def make_synthetic_scene(num_objects: int = 20) -> dict:
    return {
        "stage_instance": {"template_name": "synthetic_stage"},
        "translation_origin": "COM",
        "object_instances": [
            {
                "template_name": f"object_{i}",
                "translation": [float(i), 0.0, 0.0],
                "rotation": [1.0, 0.0, 0.0, 0.0],
                "non_uniform_scale": [1.0, 1.0, 1.0],
                "motion_type": "STATIC",
            }
            for i in range(num_objects)
        ],
    }


def test_jaccard_distance_basic():
    assert jaccard_distance(set(), set()) == 0.0
    assert jaccard_distance({1, 2, 3}, {1, 2, 3}) == 0.0
    assert jaccard_distance({1, 2}, {3, 4}) == 1.0
    assert jaccard_distance({1, 2, 3}, {2, 3, 4}) == 0.5


def test_sample_kept_indices_respects_keep_ratio_bounds():
    rng = random.Random(0)
    all_indices = list(range(1000))

    kept_full = sample_kept_indices(all_indices, keep_ratio=1.0, rng=rng)
    assert kept_full == set(all_indices)

    kept_none = sample_kept_indices(all_indices, keep_ratio=0.0, rng=rng)
    assert kept_none == set()


def test_generate_states_are_subsets_and_sufficiently_different():
    scene = make_synthetic_scene(num_objects=50)
    config = SampleConfig(
        num_states=3, keep_ratio=0.7, min_pairwise_diff=0.15, max_resample_attempts=50
    )
    rng = random.Random(42)

    states = generate_states_for_scene(scene["object_instances"], config, rng)

    assert len(states) == config.num_states

    all_indices = set(range(len(scene["object_instances"])))
    for state in states:
        assert state.issubset(all_indices)

    for i in range(len(states)):
        for j in range(i + 1, len(states)):
            assert (
                jaccard_distance(states[i], states[j]) >= config.min_pairwise_diff
            )


def test_generate_states_raises_when_diversity_unattainable():
    # A single-object scene can never produce two "sufficiently different" states
    # under a nonzero min_pairwise_diff and full keep_ratio.
    scene = make_synthetic_scene(num_objects=1)
    config = SampleConfig(
        num_states=2, keep_ratio=1.0, min_pairwise_diff=0.5, max_resample_attempts=5
    )
    rng = random.Random(0)

    try:
        generate_states_for_scene(scene["object_instances"], config, rng)
        assert False, "expected RuntimeError"
    except RuntimeError:
        pass


def test_build_state_scene_instance_preserves_stage_and_schema():
    scene = make_synthetic_scene(num_objects=10)
    kept_indices = {0, 2, 4, 6}

    state_scene = build_state_scene_instance(scene, kept_indices)

    assert state_scene["stage_instance"] == scene["stage_instance"]
    assert state_scene["translation_origin"] == scene["translation_origin"]
    assert len(state_scene["object_instances"]) == len(kept_indices)
    # Order preserved by original index, and content matches the source objects.
    expected = [scene["object_instances"][idx] for idx in sorted(kept_indices)]
    assert state_scene["object_instances"] == expected


def test_build_objects_meta_stable_ids_match_original_indices():
    scene = make_synthetic_scene(num_objects=10)
    kept_indices = {1, 3, 5}

    meta = build_objects_meta(scene, kept_indices)

    assert [m["stable_id"] for m in meta] == sorted(kept_indices)
    for m in meta:
        assert m["template_name"] == scene["object_instances"][m["stable_id"]][
            "template_name"
        ]


def test_generate_states_never_includes_excluded_indices():
    scene = make_synthetic_scene(num_objects=50)
    config = SampleConfig(
        num_states=3, keep_ratio=0.9, min_pairwise_diff=0.05, max_resample_attempts=50
    )
    rng = random.Random(7)
    excluded = {0, 1, 2, 3, 4}

    states = generate_states_for_scene(
        scene["object_instances"], config, rng, excluded_indices=excluded
    )

    for state in states:
        assert state.isdisjoint(excluded)


def test_generate_states_always_includes_always_keep_indices():
    scene = make_synthetic_scene(num_objects=50)
    config = SampleConfig(
        num_states=3, keep_ratio=0.1, min_pairwise_diff=0.05, max_resample_attempts=50
    )
    rng = random.Random(11)
    excluded = {0, 1}
    always_keep = {2, 3, 4}

    states = generate_states_for_scene(
        scene["object_instances"],
        config,
        rng,
        excluded_indices=excluded,
        always_keep_indices=always_keep,
    )

    for state in states:
        assert always_keep.issubset(state)
        assert state.isdisjoint(excluded)


def test_matches_template_id_handles_hash_id_and_part_suffix_and_numeric_catalog():
    ids = {"door_hash_abc", "204-0", "3753-1"}

    assert matches_template_id("door_hash_abc", ids)
    assert matches_template_id("door_hash_abc_part_1", ids)  # decomposed suffix
    assert matches_template_id("204-0", ids)  # openings-catalog numeric id
    assert not matches_template_id("some_chair_hash", ids)


def test_load_opening_template_ids_combines_both_sources():
    with tempfile.TemporaryDirectory() as tmp:
        data_root = Path(tmp)
        (data_root / "metadata").mkdir()
        (data_root / "metadata" / "objects.json").write_text(
            json.dumps(
                {
                    "door_hash_1": {"type": "door"},
                    "window_hash_1": {"type": "window"},
                    "furniture_hash_1": {"type": "furniture"},
                }
            )
        )
        openings_dir = data_root / "objects" / "openings"
        openings_dir.mkdir(parents=True)
        (openings_dir / "204-0.object_config.json").write_text("{}")
        (openings_dir / "3753-1.object_config.json").write_text("{}")

        ids = load_opening_template_ids(data_root)

        assert "door_hash_1" in ids
        assert "204-0" in ids
        assert "3753-1" in ids
        # Windows tagged only in objects.json are not included.
        assert "window_hash_1" not in ids
        assert "furniture_hash_1" not in ids


def test_load_stair_template_ids_matches_wnsynsetkey_and_name():
    with tempfile.TemporaryDirectory() as tmp:
        data_root = Path(tmp)
        semantics_dir = data_root / "semantics"
        semantics_dir.mkdir()
        with (semantics_dir / "objects.csv").open("w", newline="") as f:
            writer = csv.DictWriter(
                f, fieldnames=["id", "name", "wnsynsetkey"]
            )
            writer.writeheader()
            writer.writerow(
                {"id": "stair_by_synset", "name": "Steps", "wnsynsetkey": "stairs.n.01"}
            )
            writer.writerow(
                {
                    "id": "stair_by_name",
                    "name": "Folding Stairs",
                    "wnsynsetkey": "",
                }
            )
            writer.writerow(
                {"id": "chair_hash", "name": "Office Chair", "wnsynsetkey": "chair.n.01"}
            )

        ids = load_stair_template_ids(data_root)

        assert "stair_by_synset" in ids
        assert "stair_by_name" in ids
        assert "chair_hash" not in ids


def test_process_scene_keeps_stairs_in_every_state_when_enabled():
    scene = make_synthetic_scene(num_objects=10)
    scene["object_instances"][0]["template_name"] = "stair_hash"
    config = SampleConfig(
        num_states=3, keep_ratio=0.1, min_pairwise_diff=0.05, max_resample_attempts=50
    )

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        scene_path = tmp_path / "999.scene_instance.json"
        scene_path.write_text(json.dumps(scene))
        output_dir = tmp_path / "scenes-cd"
        meta_dir = tmp_path / "scenes-cd-meta"

        process_scene(
            scene_path,
            output_dir,
            meta_dir,
            config,
            seed=0,
            stair_ids={"stair_hash"},
            physics_aware=False,
        )

        manifest = json.loads((meta_dir / "999" / "manifest.json").read_text())
        assert manifest["keep_stairs"] is True
        assert manifest["num_stairs_kept"] == 1

        for state_num in range(config.num_states):
            state_scene = json.loads(
                (output_dir / f"999__state_{state_num:02d}.scene_instance.json")
                .read_text()
            )
            templates = {o["template_name"] for o in state_scene["object_instances"]}
            assert "stair_hash" in templates


def test_process_scene_excludes_openings_from_every_state_when_enabled():
    scene = make_synthetic_scene(num_objects=10)
    scene["object_instances"][0]["template_name"] = "204-0"  # opening/door
    scene["object_instances"][1]["template_name"] = "204-0"  # opening/door
    config = SampleConfig(
        num_states=2, keep_ratio=0.95, min_pairwise_diff=0.05, max_resample_attempts=50
    )

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        scene_path = tmp_path / "999.scene_instance.json"
        scene_path.write_text(json.dumps(scene))
        output_dir = tmp_path / "scenes-cd"
        meta_dir = tmp_path / "scenes-cd-meta"

        process_scene(
            scene_path,
            output_dir,
            meta_dir,
            config,
            seed=0,
            opening_ids={"204-0"},
            physics_aware=False,
        )

        manifest = json.loads(
            (meta_dir / "999" / "manifest.json").read_text()
        )
        assert manifest["remove_openings"] is True
        assert manifest["num_openings_removed"] == 2

        for state_num in range(config.num_states):
            state_scene = json.loads(
                (output_dir / f"999__state_{state_num:02d}.scene_instance.json")
                .read_text()
            )
            templates = {
                o["template_name"] for o in state_scene["object_instances"]
            }
            assert "204-0" not in templates


def test_process_scene_does_not_exclude_openings_by_default():
    # opening_ids=None (the default) must NOT exclude anything, even if a
    # template happens to look like an opening id.
    scene = make_synthetic_scene(num_objects=10)
    scene["object_instances"][0]["template_name"] = "204-0"  # opening/door
    config = SampleConfig(
        num_states=2, keep_ratio=0.95, min_pairwise_diff=0.05, max_resample_attempts=50
    )

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        scene_path = tmp_path / "999.scene_instance.json"
        scene_path.write_text(json.dumps(scene))
        output_dir = tmp_path / "scenes-cd"
        meta_dir = tmp_path / "scenes-cd-meta"

        process_scene(scene_path, output_dir, meta_dir, config, seed=0, physics_aware=False)

        manifest = json.loads((meta_dir / "999" / "manifest.json").read_text())
        assert manifest["remove_openings"] is False
        assert manifest["num_openings_removed"] == 0
        # Without keep_opening_ids either, openings are ordinary sampled
        # objects -- not force-kept.
        assert manifest["keep_openings"] is False


def test_process_scene_force_keeps_openings_when_enabled():
    # A low keep_ratio would normally drop the door most of the time; with
    # keep_opening_ids set it must appear in every generated state regardless.
    scene = make_synthetic_scene(num_objects=20)
    scene["object_instances"][0]["template_name"] = "204-0"  # opening/door
    config = SampleConfig(
        num_states=3, keep_ratio=0.1, min_pairwise_diff=0.05, max_resample_attempts=50
    )

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        scene_path = tmp_path / "999.scene_instance.json"
        scene_path.write_text(json.dumps(scene))
        output_dir = tmp_path / "scenes-cd"
        meta_dir = tmp_path / "scenes-cd-meta"

        process_scene(
            scene_path,
            output_dir,
            meta_dir,
            config,
            seed=0,
            keep_opening_ids={"204-0"},
            physics_aware=False,
        )

        manifest = json.loads((meta_dir / "999" / "manifest.json").read_text())
        assert manifest["keep_openings"] is True
        assert manifest["num_openings_kept"] == 1

        for state_num in range(config.num_states):
            state_scene = json.loads(
                (output_dir / f"999__state_{state_num:02d}.scene_instance.json")
                .read_text()
            )
            templates = {o["template_name"] for o in state_scene["object_instances"]}
            assert "204-0" in templates


def test_process_scene_remove_openings_takes_precedence_over_keep_openings():
    scene = make_synthetic_scene(num_objects=10)
    scene["object_instances"][0]["template_name"] = "204-0"  # opening/door
    config = SampleConfig(
        num_states=2, keep_ratio=0.5, min_pairwise_diff=0.05, max_resample_attempts=50
    )

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        scene_path = tmp_path / "999.scene_instance.json"
        scene_path.write_text(json.dumps(scene))
        output_dir = tmp_path / "scenes-cd"
        meta_dir = tmp_path / "scenes-cd-meta"

        process_scene(
            scene_path,
            output_dir,
            meta_dir,
            config,
            seed=0,
            opening_ids={"204-0"},
            keep_opening_ids={"204-0"},
            physics_aware=False,
        )

        for state_num in range(config.num_states):
            state_scene = json.loads(
                (output_dir / f"999__state_{state_num:02d}.scene_instance.json")
                .read_text()
            )
            templates = {o["template_name"] for o in state_scene["object_instances"]}
            assert "204-0" not in templates


def test_state_handle_format():
    assert state_handle("102343992", 0) == "102343992__state_00"
    assert state_handle("102343992", 12) == "102343992__state_12"


def test_process_scene_writes_flat_scene_files_and_separate_meta():
    scene = make_synthetic_scene(num_objects=20)
    config = SampleConfig(
        num_states=2, keep_ratio=0.7, min_pairwise_diff=0.15, max_resample_attempts=50
    )

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        scene_path = tmp_path / "999.scene_instance.json"
        scene_path.write_text(json.dumps(scene))

        output_dir = tmp_path / "scenes-cd"
        meta_dir = tmp_path / "scenes-cd-meta"

        process_scene(scene_path, output_dir, meta_dir, config, seed=0, physics_aware=False)

        # Flat scene files only, no other .json files mixed in.
        scene_files = sorted(output_dir.glob("*.json"))
        assert len(scene_files) == config.num_states
        for f in scene_files:
            assert f.name.endswith(".scene_instance.json")
            assert f.name.startswith("999__state_")

        # Metadata lives entirely under meta_dir, not output_dir.
        scene_meta_dir = meta_dir / "999"
        assert (scene_meta_dir / "manifest.json").exists()
        for state_num in range(config.num_states):
            assert (
                scene_meta_dir / f"state_{state_num:02d}.objects_meta.json"
            ).exists()

        manifest = json.loads((scene_meta_dir / "manifest.json").read_text())
        assert manifest["scene_id"] == "999"
        assert len(manifest["states"]) == config.num_states
        for state_entry in manifest["states"]:
            assert state_entry["handle"].startswith("999__state_")


def test_write_cd_dataset_config_mirrors_base_and_points_at_scenes_cd():
    with tempfile.TemporaryDirectory() as tmp:
        data_root = Path(tmp)
        base_config = {
            "stages": {"paths": {".json": ["stages"]}},
            "objects": {"paths": {".json": ["objects/*"]}},
            "scene_instances": {
                "default_attributes": {
                    "default_lighting": "",
                    "semantic_scene_instance": "hssd_ssd_map",
                },
                "paths": {".json": ["scenes"]},
            },
            "semantic_scene_descriptor_instances": {
                "hssd_ssd_map": "semantics/hssd-hab_semantic_lexicon.json"
            },
        }
        (data_root / "hssd-hab.scene_dataset_config.json").write_text(
            json.dumps(base_config)
        )
        scenes_cd_dir = data_root / "scenes-cd"
        scenes_cd_dir.mkdir()

        cd_config_path = write_cd_dataset_config(data_root, scenes_cd_dir)

        assert cd_config_path == data_root / "hssd-hab-cd.scene_dataset_config.json"
        cd_config = json.loads(cd_config_path.read_text())
        assert cd_config["stages"] == base_config["stages"]
        assert cd_config["objects"] == base_config["objects"]
        assert cd_config["scene_instances"]["paths"] == {".json": ["scenes-cd"]}
        assert (
            cd_config["scene_instances"]["default_attributes"]
            == base_config["scene_instances"]["default_attributes"]
        )
        assert (
            cd_config["semantic_scene_descriptor_instances"]
            == base_config["semantic_scene_descriptor_instances"]
        )

        # Idempotent: second call must not overwrite / error.
        second_call_path = write_cd_dataset_config(data_root, scenes_cd_dir)
        assert second_call_path == cd_config_path


UNIT_BB = ([-0.5, -0.5, -0.5], [0.5, 0.5, 0.5])


def test_process_scene_raises_when_bbox_cache_incomplete():
    # A missing bbox must raise, not silently drop support constraints.
    scene = make_synthetic_scene(num_objects=5)
    config = SampleConfig(num_states=2, keep_ratio=0.7, min_pairwise_diff=0.1)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        scene_path = tmp_path / "999.scene_instance.json"
        scene_path.write_text(json.dumps(scene))
        output_dir = tmp_path / "scenes-cd"
        meta_dir = tmp_path / "scenes-cd-meta"

        raised = False
        try:
            process_scene(
                scene_path,
                output_dir,
                meta_dir,
                config,
                seed=0,
                physics_aware=True,
                bbox_cache={},  # nothing cached -- exactly the 102344022 case
            )
        except RuntimeError:
            raised = True
        assert raised, "expected RuntimeError when bbox cache is incomplete"


def test_process_scene_allow_missing_bbox_writes_degraded_manifest():
    scene = make_synthetic_scene(num_objects=5)
    config = SampleConfig(num_states=2, keep_ratio=0.7, min_pairwise_diff=0.1)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        scene_path = tmp_path / "999.scene_instance.json"
        scene_path.write_text(json.dumps(scene))
        output_dir = tmp_path / "scenes-cd"
        meta_dir = tmp_path / "scenes-cd-meta"

        process_scene(
            scene_path,
            output_dir,
            meta_dir,
            config,
            seed=0,
            physics_aware=True,
            bbox_cache={},
            allow_missing_bbox=True,
        )

        manifest = json.loads((meta_dir / "999" / "manifest.json").read_text())
        assert manifest["physics_aware"] == "degraded"


def test_process_scene_unresolvable_templates_do_not_trip_strict_check():
    scene = make_synthetic_scene(num_objects=3)
    config = SampleConfig(num_states=2, keep_ratio=0.7, min_pairwise_diff=0.1)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        scene_path = tmp_path / "999.scene_instance.json"
        scene_path.write_text(json.dumps(scene))
        output_dir = tmp_path / "scenes-cd"
        meta_dir = tmp_path / "scenes-cd-meta"

        # All 3 templates "missing" from the cache, but declared unresolvable
        # -- must proceed normally (physics_aware stays True, not degraded).
        all_templates = {o["template_name"] for o in scene["object_instances"]}
        process_scene(
            scene_path,
            output_dir,
            meta_dir,
            config,
            seed=0,
            physics_aware=True,
            bbox_cache={},
            unresolvable_templates=all_templates,
        )

        manifest = json.loads((meta_dir / "999" / "manifest.json").read_text())
        assert manifest["physics_aware"] is True


def test_select_exact_handle_prefers_exact_over_substring_match():
    from object_bboxes import select_exact_handle

    handles = [
        "/data/objects/x_part_1.object_config.json",
        "/data/objects/x_part_10.object_config.json",
        "/data/objects/x_part_11.object_config.json",
    ]
    assert select_exact_handle(handles, "x_part_1") == (
        "/data/objects/x_part_1.object_config.json"
    )
    assert select_exact_handle(handles, "x_part_10") == (
        "/data/objects/x_part_10.object_config.json"
    )
    assert select_exact_handle(handles, "x_part_99") is None


if __name__ == "__main__":
    # Allow running without pytest installed in the target env.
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
