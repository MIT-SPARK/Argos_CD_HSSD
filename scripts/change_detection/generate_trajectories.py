"""Step 2: generate the coverage trajectories of every scene, before rendering.

Builds `--num-trajectories` independently seeded routes per scene (default: one per state;
trajectory i uses seed `seed_base + i`) and, by default, the view-match caches between them.
Outputs, in `<data_root>/scenes-cd-meta/<scene_id>/`:
    coverage_plan_<plan_name>_NN.json, <plan_name>_trajectory_NN.json,
    view_match_<plan_name>_IIJJ.npz, config.yaml

Usage:
    python generate_trajectories.py --scene-id 102343992
    python generate_trajectories.py --split train --jobs 4
    python generate_trajectories.py --all --overwrite-plan
    # Re-assemble trajectories from cached plans after editing the `trajectory` config:
    python generate_trajectories.py --scene-id 102343992 --overwrite-trajectory
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime
from pathlib import Path
from tqdm import tqdm

from build_hssd_cd_dataset import (
    DEFAULT_CONFIG_PATH,
    DEFAULT_DATA_ROOT,
    SCENE_CD_SPLITS_PATH,
    config_cache_name,
    load_pipeline_config,
)
from parallel_scenes import run_scenes_parallel

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def plan_cache_name_i(plan_name: str, i: int) -> str:
    """Coverage-plan cache filename for trajectory index `i` of `plan_name`."""
    return f"coverage_plan_{plan_name}_{i:02d}.json"


def trajectory_cache_name_i(plan_name: str, i: int) -> str:
    """Trajectory cache filename for trajectory index `i` of `plan_name`."""
    return f"{plan_name}_trajectory_{i:02d}.json"


def generate_trajectories_for_scene(
    data_root: Path,
    scene_id: str,
    config: dict,
    num_trajectories: int | None,
    overwrite_plan: bool,
    overwrite_trajectory: bool,
    seed_base: int,
    view_match: bool | None = None,
    overwrite_view_match: bool = False,
    output_dir_name = "scenes-cd-meta", 
    process_index: int = 0,
) -> None:
    import yaml

    from coverage_planner import build_coverage_plan
    from trajectories import make_planned_coverage_trajectory

    meta_dir = data_root / output_dir_name / scene_id
    manifest_path = meta_dir / "manifest.json"
    if not manifest_path.exists():
        logger.warning(f"No manifest for scene {scene_id} at {manifest_path} -- skipping.")
        return
    manifest = json.loads(manifest_path.read_text())
    num_states = len(manifest["states"])
    n = num_trajectories or num_states

    plan_name = config["plan_name"]
    cam = config["camera"]
    planning_resolution = tuple(cam["planning_resolution"])
    render_resolution = tuple(cam["render_resolution"])

    # The scene's tqdm line (parallel_scenes.py); leave=False frees it when done.
    pbar = tqdm(
        total=n,
        desc=f"Scene {scene_id}: generating trajectories",
        unit="traj",
        position=process_index,
        leave=False,
    )
    try:
        any_trajectory_rebuilt = False
        for i in range(n):
            trajectory_path = meta_dir / trajectory_cache_name_i(plan_name, i)
            plan_path = meta_dir / plan_cache_name_i(plan_name, i)

            # A new plan invalidates its trajectory.
            rebuild_trajectory = overwrite_trajectory or overwrite_plan

            if trajectory_path.exists() and not rebuild_trajectory:
                logger.info(f"Scene {scene_id} traj {i:02d}: exists, skipping -> {trajectory_path}")
                pbar.update(1)
                continue

            any_trajectory_rebuilt = True
            if overwrite_plan and plan_path.exists():
                plan_path.unlink()
            if rebuild_trajectory and trajectory_path.exists():
                trajectory_path.unlink()

            pbar.set_postfix_str("building coverage plan")
            seed = seed_base + i
            plan = build_coverage_plan(
                data_root,
                scene_id,
                cache_path=plan_path,
                eye_height_m=cam["eye_height_m"],
                resolution=planning_resolution,
                hfov_degrees=cam["hfov_degrees"],
                seed=seed,
                **config["coverage_plan"],
            )
            pbar.set_postfix_str("building coverage trajectory")
            trajectory = make_planned_coverage_trajectory(
                plan,
                plan.route_polylines,
                eye_height_m=cam["eye_height_m"],
                resolution=render_resolution,
                hfov_degrees=cam["hfov_degrees"],
                **config["trajectory"],
            )
            trajectory.save(trajectory_path)
            logger.info(
                f"Scene {scene_id} traj {i:02d} (seed={seed}): "
                f"{len(trajectory.frames)} frames -> {trajectory_path}"
            )

            pbar.update(1)
    finally:
        pbar.close()

    if any_trajectory_rebuilt:
        (meta_dir / config_cache_name(plan_name)).write_text(
            yaml.safe_dump(config, sort_keys=False)
        )
    else:
        # Nothing rebuilt: keep the old config.yaml so it still describes what's on disk.
        logger.info(
            f"Scene {scene_id}: no trajectories rebuilt, leaving existing "
            f"{config_cache_name(plan_name)} untouched."
        )

    # A rebuilt trajectory invalidates its view-match caches.
    view_match_enabled = config["view_match"]["enabled"] if view_match is None else view_match
    if view_match_enabled:
        from view_matching import build_view_match_caches_for_scene

        build_view_match_caches_for_scene(
            data_root,
            scene_id,
            config,
            overwrite=overwrite_view_match or any_trajectory_rebuilt,
            # The island choice is per scene, so it uses seed_base itself.
            seed=seed_base,
        )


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
    parser.add_argument("--output-dir-name", type=str, default="scenes-cd-meta", help="Output directory name for scene metadata.")
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Pipeline config YAML (see configs/hssd_cd_default.yaml).",
    )
    parser.add_argument(
        "--num-trajectories",
        type=int,
        default=None,
        help="Distinct trajectories to generate per scene. Default: number of "
        "generated states for that scene (one trajectory per state index).",
    )
    parser.add_argument(
        "--overwrite-plan",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Regenerate (and replace) cached coverage plans -- the slow "
        "step (visibility matrix + set cover + routing). Implies "
        "--overwrite-trajectory, since a trajectory built from a stale plan "
        "would be inconsistent with it.",
    )
    parser.add_argument(
        "--overwrite-trajectory",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Regenerate (and replace) trajectories, re-assembling from the "
        "EXISTING cached plan when --overwrite-plan isn't also given -- "
        "fast, use this after changing only the config's `trajectory` "
        "section (walk_step_m, fps, etc.), not the coverage-plan geometry.",
    )
    parser.add_argument(
        "--seed-base",
        type=int,
        default=None,
        help="Trajectory index i uses seed (seed_base + i). Default: the "
        "pipeline config's `seed_base` (see configs/hssd_cd_default.yaml), "
        "itself 0 unless overridden.",
    )
    parser.add_argument(
        "--view-match",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Build the pairwise view-match index cache (view_matching.py) "
        "after trajectories are generated. Default: use the config file's "
        "view_match.enabled.",
    )
    parser.add_argument(
        "--jobs",
        "-j",
        type=int,
        default=1,
        help="Number of scenes to process concurrently, each in its own "
        "subprocess (same crash-isolation mechanism as the sequential "
        "default of 1 -- a scene that triggers a native crash, e.g. a "
        "habitat-sim/Magnum C++ abort, only takes down its own subprocess). "
        "Each concurrent worker builds its own habitat-sim GPU/EGL context, "
        "so raising this may increase GPU memory contention.",
    )
    parser.add_argument(
        "--overwrite-view-match",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Rebuild view-match caches even if already present on disk. "
        "Implied automatically whenever any trajectory in the scene was "
        "itself rebuilt this run, since a cache built from a stale "
        "trajectory would be inconsistent with it.",
    )
    args = parser.parse_args()

    config = load_pipeline_config(args.config)
    seed_base = args.seed_base if args.seed_base is not None else config.get("seed_base", 0)
    # Record the seed actually used (--seed-base may override the config).
    config["seed_base"] = seed_base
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

    logs_dir = args.data_root / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    error_log_path = logs_dir / f"generate_trajectories_errors_{timestamp}.log"

    logger.info(f"Generating trajectories for {len(scene_ids)} scene(s)")

    def args_for_scene(scene_id: str) -> tuple:
        return (
            args.data_root,
            scene_id,
            config,
            args.num_trajectories,
            args.overwrite_plan,
            args.overwrite_trajectory,
            seed_base,
            args.view_match,
            args.overwrite_view_match,
            args.output_dir_name,
        )

    failed_scenes = run_scenes_parallel(
        scene_ids,
        generate_trajectories_for_scene,
        args_for_scene,
        args.jobs,
        error_log_path,
        logger,
        desc="Generating trajectories",
    )

    if failed_scenes:
        logger.error(
            f"{len(failed_scenes)}/{len(scene_ids)} scene(s) failed: "
            + ", ".join(s for s, _ in failed_scenes)
        )
        logger.error(f"Failed scene list at {error_log_path}")
    else:
        logger.info("All scenes completed without error.")


if __name__ == "__main__":
    main()
