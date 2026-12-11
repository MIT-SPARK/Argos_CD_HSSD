"""Unit tests for indoor_regions.py -- pure Python, no habitat-sim needed."""

import sys

from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from indoor_regions import (  # noqa: E402
    classify_point,
    derive_pathfinder_seed,
    is_core_living,
    is_indoor,
    region_contains,
    scene_id_from_handle,
)


def make_square_region(
    label: str, x0=0.0, z0=0.0, x1=4.0, z1=4.0, floor_height=0.0, extrusion_height=2.5
) -> dict:
    return {
        "name": label,
        "label": label,
        "poly_loop": [[x0, floor_height, z0], [x1, floor_height, z0], [x1, floor_height, z1], [x0, floor_height, z1]],
        "floor_height": floor_height,
        "extrusion_height": extrusion_height,
        "min_bounds": [x0, floor_height, z0],
        "max_bounds": [x1, floor_height + extrusion_height, z1],
    }


def test_scene_id_from_handle_strips_state_suffix():
    assert scene_id_from_handle("102343992__state_00") == "102343992"
    assert scene_id_from_handle("102343992") == "102343992"


def test_region_contains_inside_and_outside_polygon():
    region = make_square_region("bedroom")
    assert region_contains((2.0, 0.2, 2.0), region)
    assert not region_contains((10.0, 0.2, 10.0), region)


def test_region_contains_respects_height_band():
    region = make_square_region("bedroom", floor_height=5.0, extrusion_height=2.5)
    assert region_contains((2.0, 5.2, 2.0), region)  # within floor..floor+extrusion
    assert not region_contains((2.0, 0.2, 2.0), region)  # a different floor entirely
    assert not region_contains((2.0, 9.0, 2.0), region)  # above the ceiling


def test_region_contains_height_tolerance_allows_slightly_below_floor():
    region = make_square_region("bedroom", floor_height=1.0)
    # Navmesh points can sit a bit below the annotated floor height.
    assert region_contains((2.0, 0.7, 2.0), region)
    assert not region_contains((2.0, 0.2, 2.0), region)


def test_classify_point_returns_all_overlapping_labels():
    regions = [
        make_square_region("bedroom", 0, 0, 4, 4),
        make_square_region("hallway", 2, 2, 6, 6),  # overlaps the bedroom corner
    ]
    labels = classify_point((3.0, 0.2, 3.0), regions)
    assert labels == {"bedroom", "hallway"}
    assert classify_point((10.0, 0.2, 10.0), regions) == set()


def test_is_indoor_excludes_outdoor_labels():
    regions = [make_square_region("outdoor", 0, 0, 4, 4)]
    assert not is_indoor((2.0, 0.2, 2.0), regions)

    regions = [make_square_region("bedroom", 0, 0, 4, 4)]
    assert is_indoor((2.0, 0.2, 2.0), regions)


def test_is_indoor_no_regions_falls_back_to_true():
    assert is_indoor((0.0, 0.0, 0.0), [])


def test_is_indoor_point_outside_any_region_is_not_indoor():
    regions = [make_square_region("bedroom", 0, 0, 4, 4)]
    assert not is_indoor((100.0, 0.2, 100.0), regions)


def test_is_core_living_whitelist():
    regions = [make_square_region("garage", 0, 0, 4, 4)]
    assert not is_core_living((2.0, 0.2, 2.0), regions)

    regions = [make_square_region("bedroom", 0, 0, 4, 4)]
    assert is_core_living((2.0, 0.2, 2.0), regions)


def test_derive_pathfinder_seed_is_pure_and_deterministic():
    assert derive_pathfinder_seed(0, "pick_indoor_island") == derive_pathfinder_seed(
        0, "pick_indoor_island"
    )
    assert derive_pathfinder_seed(1, "pick_indoor_island") == derive_pathfinder_seed(
        1, "pick_indoor_island"
    )


def test_derive_pathfinder_seed_decorrelates_tags():
    # Different tags must give different seeds.
    a = derive_pathfinder_seed(0, "pick_indoor_island")
    b = derive_pathfinder_seed(0, "sample_indoor_start_point")
    assert a != b


def test_derive_pathfinder_seed_decorrelates_adjacent_base_seeds():
    # Adjacent base seeds must not give adjacent pathfinder seeds.
    seeds = [derive_pathfinder_seed(i, "pick_indoor_island") for i in range(5)]
    diffs = [abs(seeds[i + 1] - seeds[i]) for i in range(len(seeds) - 1)]
    assert all(d > 1 for d in diffs)


def test_derive_pathfinder_seed_stays_in_uint32_range():
    for seed in (0, 1, -1, 2**31, 2**32 - 1):
        derived = derive_pathfinder_seed(seed, "pick_indoor_island")
        assert 0 <= derived <= 0xFFFFFFFF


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
