"""Unit tests for support_graph.py, using synthetic instance dicts (no habitat_sim)."""

import math
import random
import sys

from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sample_scene_states import (  # noqa: E402
    SampleConfig,
    generate_states_for_scene,
    sample_kept_indices_dag,
)
from support_graph import (  # noqa: E402
    build_support_graph,
    world_aabb,
)


def make_instance(x=0.0, y=0.0, z=0.0, template="t", scale=(1.0, 1.0, 1.0), rot=(1.0, 0.0, 0.0, 0.0)):
    return {
        "template_name": template,
        "translation": [x, y, z],
        "rotation": list(rot),
        "non_uniform_scale": list(scale),
        "motion_type": "STATIC",
    }


UNIT_BB = ([-0.5, -0.5, -0.5], [0.5, 0.5, 0.5])  # 1x1x1 box centered at origin


def test_world_aabb_translation_and_scale():
    inst = make_instance(x=2.0, y=3.0, z=-1.0, scale=(2.0, 1.0, 4.0))
    bmin, bmax = world_aabb(inst, UNIT_BB)
    assert bmin == [1.0, 2.5, -3.0]
    assert bmax == [3.0, 3.5, 1.0]


def test_world_aabb_rotation_inflates_box():
    # 90 deg rotation about Y: quaternion (w, x, y, z) = (cos45, 0, sin45, 0)
    c = math.cos(math.pi / 4)
    s = math.sin(math.pi / 4)
    inst = make_instance(scale=(2.0, 1.0, 1.0), rot=(c, 0.0, s, 0.0))
    bmin, bmax = world_aabb(inst, UNIT_BB)
    # A 2x1x1 box rotated 90 deg about Y should now span 1 in X, 1 in Y, 2 in Z.
    assert abs((bmax[0] - bmin[0]) - 1.0) < 1e-6
    assert abs((bmax[2] - bmin[2]) - 2.0) < 1e-6


def test_book_on_table_on_floor_chain():
    # floor-level table (1x1x1 box at y in [0,1]), book on top (0.2 tall box
    # resting at y in [1, 1.2]).
    instances = [
        make_instance(x=0.0, y=0.5, z=0.0, template="table"),  # bbox y:[0,1]
        make_instance(x=0.0, y=1.1, z=0.0, template="book", scale=(0.3, 0.2, 0.3)),
    ]
    bbox_cache = {"table": UNIT_BB, "book": UNIT_BB}
    graph = build_support_graph(instances, bbox_cache)
    assert graph.parent(0) is None
    assert graph.parent(1) == 0
    assert graph.roots() == [0]
    assert not graph.has_cycle()
    assert graph.subtree(0) == {0, 1}


def test_out_of_tolerance_gap_not_parented():
    instances = [
        make_instance(x=0.0, y=0.5, z=0.0, template="table"),  # top at y=1.0
        # 0.2m gap above table top -- outside default 0.05m tolerance.
        make_instance(x=0.0, y=1.3, z=0.0, template="book", scale=(0.3, 0.2, 0.3)),
    ]
    bbox_cache = {"table": UNIT_BB, "book": UNIT_BB}
    graph = build_support_graph(instances, bbox_cache)
    assert graph.parent(1) is None


def test_low_xy_overlap_not_parented():
    instances = [
        make_instance(x=0.0, y=0.5, z=0.0, template="table"),  # footprint [-0.5,0.5]^2
        # book mostly off the edge in X: only ~10% overlap.
        make_instance(x=0.9, y=1.1, z=0.0, template="book", scale=(0.2, 0.2, 0.2)),
    ]
    bbox_cache = {"table": UNIT_BB, "book": UNIT_BB}
    graph = build_support_graph(instances, bbox_cache, min_xy_overlap_ratio=0.5)
    assert graph.parent(1) is None


def test_high_xy_overlap_parented():
    instances = [
        make_instance(x=0.0, y=0.5, z=0.0, template="table"),
        make_instance(x=0.05, y=1.1, z=0.0, template="book", scale=(0.2, 0.2, 0.2)),
    ]
    bbox_cache = {"table": UNIT_BB, "book": UNIT_BB}
    graph = build_support_graph(instances, bbox_cache, min_xy_overlap_ratio=0.5)
    assert graph.parent(1) == 0


def test_containment_fallback_picks_smallest_containing():
    # Containment: an object inside a wardrobe and a larger box; the smaller container wins.
    instances = [
        make_instance(x=0.0, y=1.0, z=0.0, template="wardrobe", scale=(1.0, 2.0, 1.0)),  # y:[0,2]
        make_instance(x=0.0, y=5.0, z=0.0, template="room", scale=(10.0, 10.0, 10.0)),  # y:[0,10]
        # item at y in [0.9, 1.1], inside both, but not touching either's top.
        make_instance(x=0.0, y=1.0, z=0.0, template="item", scale=(0.2, 0.2, 0.2)),
    ]
    bbox_cache = {"wardrobe": UNIT_BB, "room": UNIT_BB, "item": UNIT_BB}
    graph = build_support_graph(instances, bbox_cache)
    assert graph.parent(2) == 0  # the smaller wardrobe, not the room


def test_elevated_overlap_fallback_parents_pillow_on_tall_backed_sofa():
    # Pillow on a sofa seat whose bbox top is the backrest: only pass 3 finds the sofa.
    instances = [
        make_instance(x=0.0, y=0.425, z=0.0, template="sofa", scale=(2.0, 0.85, 1.0)),  # y:[0,0.85]
        make_instance(x=0.0, y=0.71, z=0.0, template="pillow", scale=(0.4, 0.44, 0.4)),  # y:[0.49,0.93]
    ]
    bbox_cache = {"sofa": UNIT_BB, "pillow": UNIT_BB}
    graph = build_support_graph(instances, bbox_cache)
    assert graph.parent(1) == 0


def test_elevated_overlap_fallback_rejects_floor_standing_object():
    # A floor lamp beside the sofa overlaps it but is not elevated enough: no parent.
    instances = [
        make_instance(x=0.0, y=0.425, z=0.0, template="sofa", scale=(2.0, 0.85, 1.0)),  # y:[0,0.85]
        make_instance(x=0.0, y=0.80, z=0.0, template="lamp", scale=(0.3, 1.4, 0.3)),  # y:[0.10,1.50]
    ]
    bbox_cache = {"sofa": UNIT_BB, "lamp": UNIT_BB}
    graph = build_support_graph(instances, bbox_cache)
    assert graph.parent(1) is None


def test_missing_bbox_treated_as_root():
    instances = [
        make_instance(x=0.0, y=0.5, z=0.0, template="table"),
        make_instance(x=0.0, y=1.1, z=0.0, template="unknown_template"),
    ]
    bbox_cache = {"table": UNIT_BB}
    graph = build_support_graph(instances, bbox_cache)
    assert graph.parent(1) is None
    assert 1 in graph.roots()


def test_no_cycles_by_construction():
    # A stack of 5 boxes, each resting exactly on the previous.
    instances = [
        make_instance(x=0.0, y=0.5 + i, z=0.0, template=f"box{i}") for i in range(5)
    ]
    bbox_cache = {f"box{i}": UNIT_BB for i in range(5)}
    graph = build_support_graph(instances, bbox_cache)
    assert not graph.has_cycle()
    for i in range(1, 5):
        assert graph.parent(i) == i - 1


def test_dag_sampling_invariant_parent_removed_implies_child_removed():
    # Random stack topology: N objects, each i>0 resting on a random earlier one.
    instances = [make_instance(x=0.0, y=0.5, z=0.0, template="t0")]
    bbox_cache = {"t0": UNIT_BB}
    parent_of_expected = {}
    rng_setup = random.Random(42)
    for i in range(1, 12):
        p = rng_setup.randrange(i)
        parent_of_expected[i] = p
        instances.append(
            make_instance(
                x=0.0,
                y=0.5 + 0.001 * i,  # tiny offset, distinct heights, all within tol
                z=0.0,
                template=f"t{i}",
                scale=(0.5, 0.5, 0.5),
            )
        )
        bbox_cache[f"t{i}"] = UNIT_BB

    graph = build_support_graph(instances, bbox_cache, stack_y_tolerance_m=1.0)
    assert not graph.has_cycle()

    free_indices = list(range(len(instances)))
    rng = random.Random(123)
    for _ in range(200):
        kept = sample_kept_indices_dag(free_indices, graph, keep_ratio=0.6, rng=rng)
        for idx in kept:
            parent = graph.parent(idx)
            if parent is not None:
                assert parent in kept, f"child {idx} kept without parent {parent}"


def test_ancestor_closure_keeps_force_kept_child_parented():
    instances = [
        make_instance(x=0.0, y=0.5, z=0.0, template="table"),
        make_instance(x=0.0, y=1.1, z=0.0, template="stair", scale=(0.3, 0.2, 0.3)),
    ]
    bbox_cache = {"table": UNIT_BB, "stair": UNIT_BB}
    graph = build_support_graph(instances, bbox_cache)
    assert graph.parent(1) == 0

    always_keep = {1} | graph.ancestors(1)
    assert always_keep == {0, 1}

    config = SampleConfig(num_states=3, keep_ratio=0.1, min_pairwise_diff=0.0)
    rng = random.Random(7)
    states = generate_states_for_scene(
        instances,
        config,
        rng,
        excluded_indices=set(),
        always_keep_indices=always_keep,
        support_graph=graph,
    )
    for state in states:
        assert always_keep <= state


def test_no_physics_aware_still_works_without_support_graph():
    instances = [make_instance(x=float(i)) for i in range(10)]
    config = SampleConfig(num_states=3, keep_ratio=0.5, min_pairwise_diff=0.1)
    rng = random.Random(0)
    states = generate_states_for_scene(instances, config, rng, support_graph=None)
    assert len(states) == 3
    for state in states:
        assert state <= set(range(10))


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
