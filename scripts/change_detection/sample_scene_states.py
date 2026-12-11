"""Step 1: sample N object-subset "states" of each HSSD scene.

Each state keeps a random subset of the original objects; states are resampled until they
differ pairwise (Jaccard distance). An object's identity across states is its index in the
original `object_instances` (`stable_id`), recorded in each state's `objects_meta.json`.

- `--physics-aware` (default): removing an object also removes everything resting on it, using
  the support DAG from support_graph.py (needs the object_bboxes.py cache).
- Doors and windows are kept by default: with an object-aware navmesh, closed doors keep the
  house interior a separate island from the yard. `--remove-openings` drops all of them (HSSD
  does not tag doors and windows apart).
- Small connector stairs are kept by default (`--keep-stairs`); removing them can disconnect
  split-level floors.

Usage:
    python sample_scene_states.py --scene-id 102343992 --num-states 3
    python sample_scene_states.py --split train --num-states 3
    python sample_scene_states.py --all --num-states 3
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import random
import re

from dataclasses import dataclass
from pathlib import Path

import yaml

from object_bboxes import (
    build_bbox_cache,
    collect_template_names,
    default_cache_path,
    load_bbox_cache,
    load_unresolvable_templates,
    save_bbox_cache,
)
from support_graph import SupportGraph, build_support_graph

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# Scene splits of Argos-CD-HSSD (`val` is written as `test`); every script's --split reads it.
SCENE_CD_SPLITS_PATH = Path(__file__).resolve().parent / "configs" / "scene_cd_splits.yaml"
DEFAULT_DATA_ROOT = (
    Path(__file__).resolve().parents[2] / "data" / "scene_datasets" / "hssd-hab"
)

_PART_SUFFIX_RE = re.compile(r"_part_\d+$")


@dataclass
class SampleConfig:
    num_states: int = 3
    keep_ratio: float = 0.75
    min_pairwise_diff: float = 0.15
    max_resample_attempts: int = 20


def load_opening_template_ids(data_root: Path) -> set[str]:
    """Template names of doors and windows.

    Union of metadata/objects.json entries typed "door" and every template in `objects/openings/`
    (which holds both doors and windows, untagged).
    """
    objects_json_path = data_root / "metadata" / "objects.json"
    objects_meta = json.loads(objects_json_path.read_text())
    door_hash_ids = {
        obj_id for obj_id, info in objects_meta.items() if info.get("type") == "door"
    }

    openings_dir = data_root / "objects" / "openings"
    opening_ids = {
        p.name.removesuffix(".object_config.json")
        for p in openings_dir.glob("*.object_config.json")
    }

    return door_hash_ids | opening_ids


def load_stair_template_ids(data_root: Path) -> set[str]:
    """Template ids of stairs: objects.csv rows whose `wnsynsetkey` or `name` contains "stair"."""
    objects_csv_path = data_root / "semantics" / "objects.csv"
    with objects_csv_path.open() as f:
        rows = list(csv.DictReader(f))

    return {
        row["id"]
        for row in rows
        if "stair" in (row.get("wnsynsetkey") or "").lower()
        or "stair" in (row.get("name") or "").lower()
    }


def matches_template_id(template_name: str, template_ids: set[str]) -> bool:
    """Whether a template name, with or without its `_part_N` suffix, is in `ids`."""
    base_name = _PART_SUFFIX_RE.sub("", template_name)
    return template_name in template_ids or base_name in template_ids


def jaccard_distance(a: set[int], b: set[int]) -> float:
    """Jaccard distance between two kept-object-index sets (1 = fully disjoint)."""
    union = a | b
    if not union:
        return 0.0
    return 1.0 - len(a & b) / len(union)


def sample_kept_indices(
    all_indices: list[int], keep_ratio: float, rng: random.Random
) -> set[int]:
    """Randomly keep each object independently with probability `keep_ratio`."""
    return {idx for idx in all_indices if rng.random() < keep_ratio}


def sample_kept_indices_dag(
    free_indices: list[int],
    support_graph: SupportGraph,
    keep_ratio: float,
    rng: random.Random,
    excluded_indices: set[int] | None = None,
    always_keep_indices: set[int] | None = None,
) -> set[int]:
    """Like `sample_kept_indices`, but an object is kept only if its support parent is kept.

    Every free node rolls Bernoulli(keep_ratio) independently, so a removal propagates to the whole
    subtree. Excluded indices are always absent; always-keep indices are kept if their parent is
    (the caller closes them over ancestors).

    Args:
        free_indices: Indices to sample (disjoint from the other two sets).
        support_graph: The scene's support DAG over all indices.
        keep_ratio: Keep probability per node.
        rng: Seeded `random.Random`.
        excluded_indices: Always absent.
        always_keep_indices: Always present, subject to their parent.

    Returns:
        Kept indices among `free_indices`.
    """
    excluded_indices = excluded_indices or set()
    always_keep_indices = always_keep_indices or set()
    free_set = set(free_indices)
    kept: set[int] = set()

    def visit(idx: int, parent_present: bool) -> None:
        if not parent_present or idx in excluded_indices:
            present = False
        elif idx in always_keep_indices:
            present = True
        elif idx in free_set:
            present = rng.random() < keep_ratio
            if present:
                kept.add(idx)
        else:
            # Not in any bucket (should not happen): treat as absent.
            present = False

        for child in sorted(support_graph.children(idx)):
            visit(child, present)

    for root in sorted(support_graph.roots()):
        visit(root, parent_present=True)

    return kept & free_set


def generate_states_for_scene(
    object_instances: list[dict],
    config: SampleConfig,
    rng: random.Random,
    excluded_indices: set[int] | None = None,
    always_keep_indices: set[int] | None = None,
    support_graph: SupportGraph | None = None,
) -> list[set[int]]:
    """Sample `config.num_states` kept-index sets that differ pairwise.

    Args:
        object_instances: The scene's object instances.
        config: Sampling parameters.
        rng: Seeded `random.Random`.
        excluded_indices: Absent from every state (e.g. `--remove-openings`).
        always_keep_indices: Present in every state (doors, stairs); closed over support ancestors.
        support_graph: If given, sample with `sample_kept_indices_dag`; else flat Bernoulli.

    Raises:
        RuntimeError: If no sufficiently different state is found within `max_resample_attempts`.
    """
    excluded_indices = excluded_indices or set()
    always_keep_indices = always_keep_indices or set()
    # Only free indices are sampled, and diversity is measured on them alone.
    free_indices = [
        idx
        for idx in range(len(object_instances))
        if idx not in excluded_indices and idx not in always_keep_indices
    ]
    free_candidates: list[set[int]] = []  # for diversity comparison only
    states: list[set[int]] = []  # full kept sets (free_candidate | always_keep)

    for state_num in range(config.num_states):
        for attempt in range(config.max_resample_attempts):
            if support_graph is not None:
                candidate = sample_kept_indices_dag(
                    free_indices,
                    support_graph,
                    config.keep_ratio,
                    rng,
                    excluded_indices=excluded_indices,
                    always_keep_indices=always_keep_indices,
                )
            else:
                candidate = sample_kept_indices(free_indices, config.keep_ratio, rng)
            if all(
                jaccard_distance(candidate, existing) >= config.min_pairwise_diff
                for existing in free_candidates
            ):
                free_candidates.append(candidate)
                states.append(candidate | always_keep_indices)
                break
        else:
            raise RuntimeError(
                f"Could not sample a sufficiently different state "
                f"{state_num} after {config.max_resample_attempts} attempts "
                f"(keep_ratio={config.keep_ratio}, "
                f"min_pairwise_diff={config.min_pairwise_diff}, "
                f"num_objects={len(free_indices)})"
            )

    return states


def build_state_scene_instance(scene_json: dict, kept_indices: set[int]) -> dict:
    """Build a valid habitat-sim scene_instance dict containing only kept objects."""
    kept_sorted = sorted(kept_indices)
    return {
        "stage_instance": scene_json["stage_instance"],
        "translation_origin": scene_json["translation_origin"],
        "object_instances": [
            scene_json["object_instances"][idx] for idx in kept_sorted
        ],
    }


def build_objects_meta(scene_json: dict, kept_indices: set[int]) -> list[dict]:
    """Build the stable-id sidecar metadata for a state, in output list order."""
    kept_sorted = sorted(kept_indices)
    return [
        {
            "stable_id": idx,
            "template_name": scene_json["object_instances"][idx]["template_name"],
        }
        for idx in kept_sorted
    ]


def state_handle(scene_id: str, state_num: int) -> str:
    """Flat dataset-visible handle for a state, e.g. '102343992__state_00'."""
    return f"{scene_id}__state_{state_num:02d}"


def process_scene(
    scene_path: Path,
    output_dir: Path,
    meta_dir: Path,
    config: SampleConfig,
    seed: int,
    opening_ids: set[str] | None = None,
    keep_opening_ids: set[str] | None = None,
    stair_ids: set[str] | None = None,
    physics_aware: bool = True,
    bbox_cache: dict[str, tuple[list[float], list[float]]] | None = None,
    unresolvable_templates: set[str] | None = None,
    allow_missing_bbox: bool = False,
    stack_y_tolerance_m: float = 0.05,
    min_xy_overlap_ratio: float = 0.5,
    min_elevated_overlap_ratio: float = 0.9,
    min_elevation_m: float = 0.15,
    dump_support_tree: bool = False,
) -> None:
    """Sample and write all states of one scene.

    `output_dir` gets only `<handle>.scene_instance.json` files (habitat-sim parses every .json
    there); `objects_meta.json` and `manifest.json` go to `meta_dir/<scene_id>/`.

    Args:
        opening_ids: Door/window templates to remove from every state (`--remove-openings`).
        keep_opening_ids: Door/window templates to keep in every state (default); a dropped door
            would merge the indoor and outdoor navmesh.
        stair_ids: Stair templates to keep in every state (`--keep-stairs`).
        physics_aware: Enforce the support DAG; needs `bbox_cache`.
        bbox_cache: `{template_name: (min_xyz, max_xyz)}` from `object_bboxes.load_bbox_cache`.
        unresolvable_templates: Templates accepted as having no bbox.
        allow_missing_bbox: With physics_aware, accept other missing bboxes and record
            `physics_aware="degraded"`; otherwise raise rather than silently leaving objects
            unsupported.
        stack_y_tolerance_m, min_xy_overlap_ratio, min_elevated_overlap_ratio, min_elevation_m:
            See `support_graph.build_support_graph`.
        dump_support_tree: Also write `support_tree.txt`.
    """
    scene_id = scene_path.stem.removesuffix(".scene_instance")
    scene_json = json.loads(scene_path.read_text())
    object_instances = scene_json["object_instances"]

    excluded_indices = set()
    if opening_ids is not None:
        excluded_indices = {
            idx
            for idx, obj in enumerate(object_instances)
            if matches_template_id(obj["template_name"], opening_ids)
        }

    kept_opening_indices = set()
    if keep_opening_ids is not None:
        kept_opening_indices = {
            idx
            for idx, obj in enumerate(object_instances)
            if matches_template_id(obj["template_name"], keep_opening_ids)
        }

    kept_stair_indices = set()
    if stair_ids is not None:
        kept_stair_indices = {
            idx
            for idx, obj in enumerate(object_instances)
            if matches_template_id(obj["template_name"], stair_ids)
        }

    # --remove-openings takes precedence in the (impossible) overlap case.
    kept_opening_indices -= excluded_indices
    kept_stair_indices -= excluded_indices
    always_keep_indices = kept_opening_indices | kept_stair_indices

    output_dir.mkdir(parents=True, exist_ok=True)
    scene_meta_dir = meta_dir / scene_id
    scene_meta_dir.mkdir(parents=True, exist_ok=True)

    support_graph = None
    num_support_edges = 0
    num_objects_missing_bbox = 0
    effective_physics_aware: bool | str = physics_aware
    if physics_aware:
        if bbox_cache is None:
            raise ValueError("physics_aware=True requires a bbox_cache")
        unresolvable_templates = unresolvable_templates or set()

        missing_names = {
            obj["template_name"]
            for obj in object_instances
            if obj["template_name"] not in bbox_cache
        }
        num_objects_missing_bbox = sum(
            1 for obj in object_instances if obj["template_name"] in missing_names
        )
        unexpected_missing = missing_names - unresolvable_templates
        if unexpected_missing and not allow_missing_bbox:
            raise RuntimeError(
                f"Scene {scene_id}: physics_aware=True but bbox_cache is "
                f"missing {len(unexpected_missing)} template(s) not in the "
                f"known-unresolvable set (e.g. {sorted(unexpected_missing)[:5]}). "
                "This is exactly the silent-degradation failure mode that "
                "caused floating objects in scene 102344022 -- refusing to "
                "produce a mislabeled physics_aware=true dataset. Build the "
                "missing bboxes first (object_bboxes.py, hssd conda env) or "
                "pass --allow-missing-bbox to explicitly accept a degraded run."
            )
        if unexpected_missing:  # implies allow_missing_bbox
            effective_physics_aware = "degraded"
            logger.warning(
                f"Scene {scene_id}: {len(unexpected_missing)} object template(s) "
                "missing from bbox cache (--allow-missing-bbox set); those "
                "objects are treated as parentless roots and the manifest "
                "will record physics_aware='degraded', not true."
            )

        support_graph = build_support_graph(
            object_instances,
            bbox_cache,
            stack_y_tolerance_m=stack_y_tolerance_m,
            min_xy_overlap_ratio=min_xy_overlap_ratio,
            min_elevated_overlap_ratio=min_elevated_overlap_ratio,
            min_elevation_m=min_elevation_m,
        )
        num_support_edges = sum(
            1 for p in support_graph.parent_of.values() if p is not None
        )
        # Force-keep the support ancestors of force-kept objects too.
        for idx in list(always_keep_indices):
            always_keep_indices |= support_graph.ancestors(idx)
        always_keep_indices -= excluded_indices

        if dump_support_tree:
            labels = {
                idx: obj["template_name"] for idx, obj in enumerate(object_instances)
            }
            tree_path = scene_meta_dir / "support_tree.txt"
            tree_path.write_text(support_graph.dump_support_tree(labels))

    rng = random.Random(f"{seed}:{scene_id}")

    try:
        states = generate_states_for_scene(
            object_instances,
            config,
            rng,
            excluded_indices=excluded_indices,
            always_keep_indices=always_keep_indices,
            support_graph=support_graph,
        )
    except RuntimeError as e:
        logger.warning(f"Skipping scene {scene_id}: {e}")
        return

    manifest_states = []
    for state_num, kept_indices in enumerate(states):
        handle = state_handle(scene_id, state_num)

        state_scene = build_state_scene_instance(scene_json, kept_indices)
        state_scene_path = output_dir / f"{handle}.scene_instance.json"
        state_scene_path.write_text(json.dumps(state_scene, indent=2))

        objects_meta = build_objects_meta(scene_json, kept_indices)
        meta_path = scene_meta_dir / f"state_{state_num:02d}.objects_meta.json"
        meta_path.write_text(json.dumps(objects_meta, indent=2))

        manifest_states.append(
            {
                "name": f"state_{state_num:02d}",
                "handle": handle,
                "num_objects_kept": len(kept_indices),
            }
        )

    manifest = {
        "scene_id": scene_id,
        "source_scene_path": f"{scene_path.parent.name}/{scene_path.name}",
        "num_states": config.num_states,
        "num_objects_total": len(object_instances),
        "keep_ratio": config.keep_ratio,
        "min_pairwise_diff": config.min_pairwise_diff,
        "seed": seed,
        "remove_openings": opening_ids is not None,
        "num_openings_removed": len(excluded_indices),
        "keep_openings": keep_opening_ids is not None,
        "num_openings_kept": len(kept_opening_indices),
        "keep_stairs": stair_ids is not None,
        "num_stairs_kept": len(kept_stair_indices),
        "physics_aware": effective_physics_aware,
        "stack_y_tolerance_m": stack_y_tolerance_m if physics_aware else None,
        "min_xy_overlap_ratio": min_xy_overlap_ratio if physics_aware else None,
        "min_elevated_overlap_ratio": (
            min_elevated_overlap_ratio if physics_aware else None
        ),
        "min_elevation_m": min_elevation_m if physics_aware else None,
        "num_support_edges": num_support_edges,
        "num_roots": (
            len(support_graph.roots()) if support_graph is not None else None
        ),
        "num_objects_missing_bbox": num_objects_missing_bbox,
        "states": manifest_states,
    }
    (scene_meta_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))

    logger.info(
        f"Wrote {config.num_states} states for scene {scene_id} "
        f"({len(object_instances)} objects total) -> {output_dir} "
        f"(metadata -> {scene_meta_dir})"
    )


def write_cd_dataset_config(data_root: Path, scenes_cd_dir: Path) -> Path:
    """Write `hssd-hab-cd.scene_dataset_config.json` if missing: HSSD's config with
    `scene_instances.paths` pointing at the generated states (`scenes_cd_dir`, under `data_root`).
    """
    cd_config_path = data_root / "hssd-hab-cd.scene_dataset_config.json"
    if cd_config_path.exists():
        return cd_config_path

    scenes_cd_rel = str(scenes_cd_dir.resolve().relative_to(data_root.resolve()))

    base_config_path = data_root / "hssd-hab.scene_dataset_config.json"
    base_config = json.loads(base_config_path.read_text())

    cd_config = {
        "stages": base_config["stages"],
        "objects": base_config["objects"],
        "scene_instances": {
            "default_attributes": base_config["scene_instances"][
                "default_attributes"
            ],
            "paths": {".json": [scenes_cd_rel]},
        },
        "semantic_scene_descriptor_instances": base_config[
            "semantic_scene_descriptor_instances"
        ],
    }
    cd_config_path.write_text(json.dumps(cd_config, indent=4))
    logger.info(f"Wrote new dataset config: {cd_config_path}")
    return cd_config_path


def resolve_scene_ids(
    data_root: Path,
    scene_ids: list[str] | None,
    split: str | None,
    all_scenes: bool,
) -> list[str]:
    """Resolve the --scene-id / --split / --all args into a concrete scene id list."""
    if sum([bool(scene_ids), bool(split), all_scenes]) != 1:
        raise ValueError("Specify exactly one of --scene-id, --split, or --all")

    if scene_ids:
        return scene_ids

    if split:
        splits_path = SCENE_CD_SPLITS_PATH
        splits = yaml.safe_load(splits_path.read_text())
        if split not in splits:
            raise ValueError(
                f"Split '{split}' not found in {splits_path} "
                f"(available: {list(splits.keys())})"
            )
        return splits[split]

    # --all: every scene under data/scenes.
    scenes_dir = data_root / "scenes"
    return sorted(
        p.stem.removesuffix(".scene_instance")
        for p in scenes_dir.glob("*.scene_instance.json")
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    scope = parser.add_mutually_exclusive_group(required=True)
    scope.add_argument(
        "--scene-id", action="append", help="HSSD scene id (repeatable)."
    )
    scope.add_argument("--split", help="Scene split (train or val) from configs/scene_cd_splits.yaml.")
    scope.add_argument(
        "--all", action="store_true", help="Process every scene under data/scenes."
    )
    parser.add_argument("--num-states", type=int, default=3)
    parser.add_argument("--keep-ratio", type=float, default=0.75)
    parser.add_argument("--min-pairwise-diff", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-resample-attempts", type=int, default=20)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=DEFAULT_DATA_ROOT,
        help="HSSD data root containing scenes/.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Flat output dir for generated scene files (default: "
        "<data-root>/scenes-cd). Must contain ONLY *.scene_instance.json files "
        "since it gets registered in hssd-hab-cd.scene_dataset_config.json.",
    )
    parser.add_argument(
        "--meta-dir",
        type=Path,
        default=None,
        help="Output root for per-scene bookkeeping (objects_meta.json, "
        "manifest.json), NOT registered with habitat-sim (default: "
        "<data-root>/scenes-cd-meta).",
    )
    parser.add_argument(
        "--remove-openings",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Exclude doors (and, since HSSD doesn't distinguish them in its "
        "objects/openings/ catalog, windows too) from every generated state. "
        "Off by default: doors are what keeps the house's interior a separate "
        "navmesh island from the yard/driveway outside under an object-aware "
        "navmesh (see the module docstring). Use --remove-openings only as an "
        "escape hatch if a downstream need calls for pruning them anyway.",
    )
    parser.add_argument(
        "--keep-openings",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Force-include doors/windows (identified the same way as "
        "--remove-openings) in every generated state, regardless of sampling. "
        "On by default: without this, doors are ordinary objects subject to "
        "random keep_ratio sampling, so any given state can still randomly "
        "drop a door and merge that state's indoor/outdoor navmesh islands -- "
        "exactly the problem keeping doors was meant to solve (see the module "
        "docstring). Ignored if --remove-openings is also set. Use "
        "--no-keep-openings to disable.",
    )
    parser.add_argument(
        "--keep-stairs",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Force-include small connector stairs (identified via "
        "semantics/objects.csv) in every generated state, regardless of "
        "sampling. On by default: removing one can disconnect the navmesh "
        "between split-level floors. Use --no-keep-stairs to disable.",
    )
    parser.add_argument(
        "--physics-aware",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Build a support DAG (see support_graph.py) from an object bbox "
        "cache and enforce that removing an object also removes everything "
        "resting on it, so no state leaves floating objects. On by default. "
        "Use --no-physics-aware to revert to plain independent-Bernoulli "
        "sampling with no such guarantee.",
    )
    parser.add_argument(
        "--stack-y-tolerance-m",
        type=float,
        default=0.05,
        help="Support-graph: max gap between a candidate parent's top and a "
        "child's bottom to still count as 'resting on'.",
    )
    parser.add_argument(
        "--min-xy-overlap-ratio",
        type=float,
        default=0.5,
        help="Support-graph: min fraction of a child's XZ footprint that "
        "must be covered by a candidate parent's footprint.",
    )
    parser.add_argument(
        "--min-elevated-overlap-ratio",
        type=float,
        default=0.9,
        help="Support-graph pass 3 (elevated-overlap fallback): min XY "
        "overlap fraction, stricter than --min-xy-overlap-ratio since this "
        "pass doesn't check the child's top at all -- covers e.g. a pillow "
        "resting on a sectional sofa's built-in seat cushions, where the "
        "sofa's own bbox top is set by its backrest, not the seat.",
    )
    parser.add_argument(
        "--min-elevation-m",
        type=float,
        default=0.15,
        help="Support-graph pass 3: how far above a candidate's own bottom "
        "a child's bottom must sit to qualify -- excludes floor-standing "
        "objects that merely share a footprint with nearby furniture.",
    )
    parser.add_argument(
        "--bbox-cache",
        type=Path,
        default=None,
        help="Object bbox cache path (default: "
        "<data-root>/scenes-cd-meta/object_bboxes.json), see object_bboxes.py. "
        "Only used when --physics-aware.",
    )
    parser.add_argument(
        "--dump-support-tree",
        action="store_true",
        help="Write a human-readable support tree to "
        "<meta-dir>/<scene_id>/support_tree.txt for each scene.",
    )
    parser.add_argument(
        "--allow-missing-bbox",
        action="store_true",
        help="If --physics-aware and the bbox cache is missing entries not "
        "covered by the known-unresolvable set, proceed anyway with a "
        "degraded (partial) support graph instead of aborting. The manifest "
        "then records physics_aware='degraded', not true. Off by default -- "
        "see process_scene's docstring for why (scene 102344022 regression).",
    )
    parser.add_argument(
        "--no-auto-build-bbox-cache",
        dest="auto_build_bbox_cache",
        action="store_false",
        default=True,
        help="Don't attempt to auto-build missing bbox cache entries "
        "in-process (requires habitat_sim, i.e. the hssd conda env); just "
        "abort with instructions to run object_bboxes.py separately.",
    )
    args = parser.parse_args()

    output_dir = args.output_dir or (args.data_root / "scenes-cd")
    meta_dir = args.meta_dir or (args.data_root / "scenes-cd-meta")
    config = SampleConfig(
        num_states=args.num_states,
        keep_ratio=args.keep_ratio,
        min_pairwise_diff=args.min_pairwise_diff,
        max_resample_attempts=args.max_resample_attempts,
    )

    opening_ids = (
        load_opening_template_ids(args.data_root) if args.remove_openings else None
    )
    if args.remove_openings:
        logger.info(
            f"--remove-openings enabled: {len(opening_ids)} door/opening "
            "template ids will be excluded from every generated state."
        )

    keep_opening_ids = (
        load_opening_template_ids(args.data_root) if args.keep_openings else None
    )
    if args.keep_openings:
        logger.info(
            f"--keep-openings enabled: {len(keep_opening_ids)} door/opening "
            "template ids will be force-included in every generated state "
            "(unless also excluded via --remove-openings)."
        )

    stair_ids = load_stair_template_ids(args.data_root) if args.keep_stairs else None
    if args.keep_stairs:
        logger.info(
            f"--keep-stairs enabled: {len(stair_ids)} stair template ids will be "
            "force-included in every generated state."
        )

    scene_ids = resolve_scene_ids(args.data_root, args.scene_id, args.split, args.all)
    logger.info(f"Processing {len(scene_ids)} scene(s) -> {output_dir}")

    scenes_dir = args.data_root / "scenes"
    scene_paths = []
    for scene_id in scene_ids:
        scene_path = scenes_dir / f"{scene_id}.scene_instance.json"
        if not scene_path.exists():
            logger.warning(f"Scene file not found, skipping: {scene_path}")
            continue
        scene_paths.append(scene_path)

    bbox_cache = None
    unresolvable_templates: set[str] = set()
    if args.physics_aware:
        bbox_cache_path = args.bbox_cache or default_cache_path(args.data_root)
        bbox_cache = load_bbox_cache(bbox_cache_path)
        unresolvable_templates = load_unresolvable_templates(bbox_cache_path)

        needed = collect_template_names(scene_paths)
        missing = needed - set(bbox_cache) - unresolvable_templates
        if missing:
            if args.auto_build_bbox_cache:
                logger.info(
                    f"--physics-aware: {len(missing)} template(s) missing from "
                    f"bbox cache ({bbox_cache_path}), auto-building..."
                )
                try:
                    bbox_cache, newly_unresolvable = build_bbox_cache(
                        args.data_root, needed, existing_cache=bbox_cache
                    )
                except ImportError as e:
                    raise SystemExit(
                        "--physics-aware requires habitat_sim to auto-build "
                        f"missing bbox cache entries, but it isn't importable ({e}). "
                        "Run this in the hssd conda env instead, e.g.: "
                        f"conda run -n hssd python object_bboxes.py --all "
                        f"--data-root {args.data_root}"
                    ) from e
                unresolvable_templates |= newly_unresolvable
                save_bbox_cache(
                    bbox_cache_path, bbox_cache, unresolvable=unresolvable_templates
                )
                still_missing = needed - set(bbox_cache) - unresolvable_templates
                if still_missing and not args.allow_missing_bbox:
                    raise SystemExit(
                        f"--physics-aware: {len(still_missing)} template(s) still "
                        "unresolved after auto-build (not a known-unresolvable "
                        f"template either), e.g. {sorted(still_missing)[:5]}. "
                        "Pass --allow-missing-bbox to proceed with a degraded "
                        "support graph anyway."
                    )
            elif not args.allow_missing_bbox:
                raise SystemExit(
                    f"--physics-aware: {len(missing)} template(s) missing from "
                    f"bbox cache ({bbox_cache_path}) and --no-auto-build-bbox-cache "
                    "is set. Build them first, e.g.: "
                    f"conda run -n hssd python object_bboxes.py --all "
                    f"--data-root {args.data_root}"
                )
        logger.info(
            f"--physics-aware enabled: {len(bbox_cache)} cached bboxes, "
            f"{len(unresolvable_templates)} known-unresolvable template(s)."
        )

    for scene_path in scene_paths:
        process_scene(
            scene_path,
            output_dir,
            meta_dir,
            config,
            args.seed,
            opening_ids=opening_ids,
            keep_opening_ids=keep_opening_ids,
            stair_ids=stair_ids,
            physics_aware=args.physics_aware,
            bbox_cache=bbox_cache if args.physics_aware else None,
            unresolvable_templates=unresolvable_templates,
            allow_missing_bbox=args.allow_missing_bbox,
            stack_y_tolerance_m=args.stack_y_tolerance_m,
            min_xy_overlap_ratio=args.min_xy_overlap_ratio,
            min_elevated_overlap_ratio=args.min_elevated_overlap_ratio,
            min_elevation_m=args.min_elevation_m,
            dump_support_tree=args.dump_support_tree,
        )

    write_cd_dataset_config(args.data_root, output_dir)


if __name__ == "__main__":
    main()
