"""Single-trajectory build: coverage plan -> trajectory -> change masks for every state pair.

Simpler than the release pipeline (generate_trajectories.py + render_all_hssd_states.py, one
trajectory per state): one trajectory per scene, shared by all states. Also holds the shared
config loading and output-layout helpers.

Usage:
    python build_hssd_cd_dataset.py --scene-id 102343992
    python build_hssd_cd_dataset.py --split train
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
from tqdm import tqdm
from pathlib import Path

from sample_scene_states import SCENE_CD_SPLITS_PATH  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

DEFAULT_DATA_ROOT = Path(__file__).resolve().parents[2] / "data/scene_datasets/hssd-hab"
DEFAULT_HSSD_CD_ROOT = Path(__file__).resolve().parents[2] / "data/HSSD_CD"
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "configs" / "hssd_cd_default.yaml"


def _deep_merge(base: dict, override: dict, *, path: str = "") -> dict:
    """`override` merged into `base` recursively; unknown keys raise (catches typos)."""
    result = dict(base)
    for key, value in override.items():
        full_key = f"{path}.{key}" if path else key
        if key not in base:
            raise ValueError(
                f"Unknown config key '{full_key}' -- not present in the "
                f"default config (check for a typo)."
            )
        if isinstance(value, dict) and isinstance(base[key], dict):
            result[key] = _deep_merge(base[key], value, path=full_key)
        else:
            result[key] = value
    return result


def load_pipeline_config(path: Path | None) -> dict:
    """`configs/hssd_cd_default.yaml` deep-merged with the (possibly partial) YAML at `path`."""
    import yaml

    defaults = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text())
    if path is None:
        return defaults

    override = yaml.safe_load(Path(path).read_text()) or {}
    return _deep_merge(defaults, override)


def plan_cache_name(plan_name: str) -> str:
    """Plan cache file name; plan_name "default" keeps the bare `coverage_plan.json`."""
    return "coverage_plan.json" if plan_name == "default" else f"coverage_plan_{plan_name}.json"


def trajectory_cache_name(plan_name: str) -> str:
    """Trajectory cache filename for a given `plan_name` -- see
    `plan_cache_name`."""
    return (
        "planned_coverage_trajectory.json"
        if plan_name == "default"
        else f"{plan_name}_trajectory.json"
    )


def config_cache_name(plan_name: str) -> str:
    """Filename for the resolved-config provenance sidecar written next to
    a plan_name's trajectory."""
    return (
        "config.yaml" if plan_name == "default" else f"{plan_name}_config.yaml"
    )


def resolve_split(scene_id: str, splits: dict[str, list[str]]) -> str:
    """Output split of a scene: `train` -> train, `val` -> test, neither -> train."""
    if scene_id in splits.get("train", []):
        return "train"
    if scene_id in splits.get("val", []):
        return "test"
    return "train"


def env_dir_for(hssd_cd_root: Path, split: str, scene_id: str) -> Path:
    """Scene output folder: `<hssd_cd_root>/<split>/<scene_id>`."""
    return hssd_cd_root / split / scene_id


def build_hssd_cd_for_scene(
    data_root: Path,
    hssd_cd_root: Path,
    scene_id: str,
    splits: dict[str, list[str]],
    config: dict,
    overlay: bool | None = None,
) -> None:
    """Build one scene with a single shared trajectory.

    Args:
        config: Pipeline config from `load_pipeline_config`.
        overlay: Overrides `config["dataset"]["overlay"]` when given.
    """
    import yaml

    from coverage_planner import build_coverage_plan
    from render_change_masks import render_change_masks_for_pair
    from trajectories import make_planned_coverage_trajectory

    meta_dir = data_root / "scenes-cd-meta" / scene_id
    manifest_path = meta_dir / "manifest.json"
    if not manifest_path.exists():
        logger.warning(f"No manifest for scene {scene_id} at {manifest_path} -- skipping.")
        return
    manifest = json.loads(manifest_path.read_text())
    state_handles = [s["handle"] for s in manifest["states"]]
    if len(state_handles) < 2:
        logger.warning(
            f"Scene {scene_id} has only {len(state_handles)} state(s) -- "
            "need at least 2 to form a pair, skipping."
        )
        return

    plan_name = config["plan_name"]
    cam = config["camera"]
    planning_resolution = tuple(cam["planning_resolution"])
    render_resolution = tuple(cam["render_resolution"])

    plan = build_coverage_plan(
        data_root,
        scene_id,
        cache_path=meta_dir / plan_cache_name(plan_name),
        eye_height_m=cam["eye_height_m"],
        resolution=planning_resolution,
        hfov_degrees=cam["hfov_degrees"],
        # Seeded for a reproducible plan (see build_coverage_plan).
        seed=config.get("seed_base", 0),
        **config["coverage_plan"],
    )
    trajectory = make_planned_coverage_trajectory(
        plan,
        plan.route_polylines,
        eye_height_m=cam["eye_height_m"],
        resolution=render_resolution,
        hfov_degrees=cam["hfov_degrees"],
        **config["trajectory"],
    )
    trajectory_path = meta_dir / trajectory_cache_name(plan_name)
    trajectory.save(trajectory_path)
    (meta_dir / config_cache_name(plan_name)).write_text(yaml.safe_dump(config, sort_keys=False))
    logger.info(
        f"Scene {scene_id}: trajectory ({len(trajectory.frames)} frames) -> {trajectory_path}"
    )

    resolved_overlay = config["dataset"]["overlay"] if overlay is None else overlay

    split = resolve_split(scene_id, splits)
    if scene_id not in splits.get("train", []) and scene_id not in splits.get("val", []):
        logger.warning(
            f"Scene {scene_id} not found in scene_cd_splits.yaml's train or val "
            f"lists -- defaulting to '{split}'."
        )
    env_dir = env_dir_for(hssd_cd_root, split, scene_id)

    num_states = len(state_handles)
    for a, b in itertools.combinations(range(num_states), 2):
        logger.info(f"Scene {scene_id}: rendering pair (state_{a:02d}, state_{b:02d})")
        render_change_masks_for_pair(
            data_root,
            data_root / "scenes-cd",
            data_root / "scenes-cd-meta",
            state_handles[a],
            trajectory_path,
            state_handles[b],
            trajectory_path,
            env_dir,
            overlay=resolved_overlay,
        )

    logger.info(f"Scene {scene_id}: wrote HSSD_CD environment -> {env_dir}")


def main() -> None:
    import yaml

    parser = argparse.ArgumentParser(description=__doc__)
    scope = parser.add_mutually_exclusive_group(required=True)
    scope.add_argument("--scene-id", action="append", help="HSSD scene id (repeatable).")
    scope.add_argument("--split", help="Scene split (train or val) from configs/scene_cd_splits.yaml.")
    scope.add_argument(
        "--all", action="store_true", help="Process every scene with generated states."
    )
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument(
        "--hssd-cd-root",
        type=Path,
        default=DEFAULT_HSSD_CD_ROOT,
        help="Output root of the generated dataset (default: <repo>/data/HSSD_CD).",
    )
    parser.add_argument(
        "--overlay",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="See render_change_masks.py --overlay. Overrides the config "
        "file's dataset.overlay when explicitly passed.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Pipeline config YAML (see configs/hssd_cd_default.yaml for "
        "every available key). Defaults to the checked-in defaults file, "
        "which reproduces the original hardcoded behavior exactly.",
    )
    args = parser.parse_args()

    config = load_pipeline_config(args.config)
    splits = yaml.safe_load(SCENE_CD_SPLITS_PATH.read_text())

    if args.scene_id:
        scene_ids = args.scene_id
    elif args.split:
        if args.split not in splits:
            raise ValueError(
                f"Split '{args.split}' not found in scene_cd_splits.yaml "
                f"(available: {list(splits.keys())})"
            )
        scene_ids = splits[args.split]
    else:
        meta_root = args.data_root / "scenes-cd-meta"
        scene_ids = sorted(p.name for p in meta_root.iterdir() if p.is_dir())

    logger.info(f"Processing {len(scene_ids)} scene(s) -> {args.hssd_cd_root}")
    for scene_id in tqdm(scene_ids):
        build_hssd_cd_for_scene(
            args.data_root,
            args.hssd_cd_root,
            scene_id,
            splits,
            config,
            overlay=args.overlay,
        )


if __name__ == "__main__":
    main()
