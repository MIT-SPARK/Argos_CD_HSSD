"""Step 3: render every scene's state pairs along the trajectories from generate_trajectories.py.

A render spec `(state_i, state_j, traj_i, traj_j)` renders state i along trajectory i and state j
along trajectory j. The default is `(a, b, a, b)` for every pair of states (one trajectory per
state, as in the release); `--spec-config` gives another list (see
configs/render_specs_shared_trajectory.yaml). A spec whose trajectories differ from its states
writes to `<name>__tIIJJ/`.

The resolved config is saved to `<hssd_cd_root>/render_config.yaml`. On a re-run with the same
config, complete specs are skipped and interrupted ones re-rendered; if the config differs, the
script asks once (or aborts without a TTY) unless `--overwrite` / `--no-overwrite` is given.

Usage:
    python render_all_hssd_states.py --split train --jobs 3
    python render_all_hssd_states.py --scene-id 102343992 --overwrite
    python render_all_hssd_states.py --all \
        --spec-config configs/render_specs_shared_trajectory.yaml
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

from build_hssd_cd_dataset import (
    DEFAULT_CONFIG_PATH,
    DEFAULT_DATA_ROOT,
    DEFAULT_HSSD_CD_ROOT,
    SCENE_CD_SPLITS_PATH,
    env_dir_for,
    load_pipeline_config,
    resolve_split,
)
from generate_trajectories import trajectory_cache_name_i
from parallel_scenes import run_scenes_parallel

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

RENDER_CONFIG_NAME = "render_config.yaml"


def load_render_specs(path: Path | None) -> list[tuple[int, int, int, int]] | None:
    """`--spec-config`'s `specs` as int 4-tuples, or None for the default per-scene specs."""
    if path is None:
        return None
    import yaml

    data = yaml.safe_load(Path(path).read_text())
    specs = data.get("specs") if isinstance(data, dict) else None
    if not isinstance(specs, list):
        raise ValueError(f"{path}: expected a top-level 'specs' list, got {data!r}")

    result = []
    for entry in specs:
        if not (isinstance(entry, (list, tuple)) and len(entry) == 4 and all(
            isinstance(x, int) for x in entry
        )):
            raise ValueError(
                f"{path}: each spec entry must be [state_i, state_j, traj_i, traj_j] "
                f"(4 ints), got {entry!r}"
            )
        result.append(tuple(entry))
    return result


def discover_trajectories(meta_dir: Path, plan_name: str) -> list[Path]:
    """Indexed trajectory paths present on disk for a scene, in index order
    (00, 01, ...), stopping at the first missing index."""
    paths = []
    i = 0
    while True:
        p = meta_dir / trajectory_cache_name_i(plan_name, i)
        if not p.exists():
            break
        paths.append(p)
        i += 1
    return paths


def render_config_snapshot(
    config: dict, specs: list[tuple[int, int, int, int]] | None, overlay: bool
) -> dict:
    """Everything that determines the rendered data, saved as `render_config.yaml`."""
    return {
        "pipeline": config,
        "specs": [list(s) for s in specs] if specs is not None else None,
        "overlay": overlay,
    }


def diff_configs(stored, current, path: str = "") -> list[str]:
    """One line per differing leaf (or one-sided key) between two config values."""
    lines: list[str] = []
    if isinstance(stored, dict) and isinstance(current, dict):
        for key in sorted(set(stored) | set(current)):
            sub_path = f"{path}.{key}" if path else key
            if key not in stored:
                lines.append(f"+ {sub_path} (only in current): {current[key]!r}")
            elif key not in current:
                lines.append(f"- {sub_path} (only in stored): {stored[key]!r}")
            else:
                lines.extend(diff_configs(stored[key], current[key], sub_path))
    elif stored != current:
        lines.append(f"{path}: stored={stored!r} current={current!r}")
    return lines


def prompt_overwrite(path: Path, differences: list[str]) -> bool:
    """Ask (y/N) whether to re-render after a config change; abort without a TTY."""
    message = (
        f"{path}: stored render_config.yaml differs from the current config:\n"
        + "\n".join(f"  {line}" for line in differences)
    )
    if not sys.stdin.isatty():
        raise SystemExit(
            f"{message}\n"
            "Not running interactively -- pass --overwrite to re-render or "
            "--no-overwrite to keep the existing data."
        )
    print(message)
    answer = input("Re-render? [y/N] ").strip().lower()
    return answer in ("y", "yes")


def resolve_render_mode(hssd_cd_root: Path, snapshot: dict, overwrite: bool | None) -> str:
    """Decide once per run how to treat existing data in `hssd_cd_root`.

    Returns "force_render", "respect_completeness" (skip complete specs) or "skip_all".
    """
    import yaml

    if overwrite is True:
        return "force_render"

    config_path = hssd_cd_root / RENDER_CONFIG_NAME
    if config_path.exists():
        stored = yaml.safe_load(config_path.read_text())
        differences = diff_configs(stored, snapshot)
    elif hssd_cd_root.exists() and any(hssd_cd_root.iterdir()):
        # Data without a stored config cannot be verified: treat it as a mismatch.
        differences = [
            "(no stored render_config.yaml -- existing data predates config tracking)"
        ]
    else:
        # hssd_cd_root doesn't exist yet, or exists but is empty -- nothing
        # to protect, proceed silently.
        differences = []

    if not differences:
        return "respect_completeness"

    if overwrite is False:
        logger.info(
            f"{hssd_cd_root}: config differs from stored ({len(differences)} "
            f"difference(s)) but --no-overwrite given -- keeping existing data."
        )
        return "skip_all"

    if not prompt_overwrite(hssd_cd_root, differences):
        logger.info(f"{hssd_cd_root}: keeping existing data.")
        return "skip_all"
    return "force_render"


def _traj_frame_count(path: Path, cache: dict[Path, int]) -> int:
    if path not in cache:
        cache[path] = len(json.loads(Path(path).read_text())["frames"])
    return cache[path]


def expected_outputs(
    env_dir: Path,
    i: int,
    j: int,
    frames_i: int,
    frames_j: int,
    overlay: bool,
) -> dict[Path, int | None]:
    """Expected outputs of pair (i, j): path -> jpg count for `*_frames/` dirs, None for mp4s."""
    expected: dict[Path, int | None] = {
        env_dir / f"scene{i}.mp4": None,
        env_dir / f"scene{i}_frames": frames_i,
        env_dir / f"scene{j}.mp4": None,
        env_dir / f"scene{j}_frames": frames_j,
        env_dir / f"change_mask_scene{i}_to_scene{j}.mp4": None,
        env_dir / f"change_mask_scene{i}_to_scene{j}_frames": frames_j,
        env_dir / f"change_mask_scene{j}_to_scene{i}.mp4": None,
        env_dir / f"change_mask_scene{j}_to_scene{i}_frames": frames_i,
    }
    if overlay:
        expected[env_dir / f"change_mask_scene{i}_to_scene{j}_overlay.mp4"] = None
        expected[env_dir / f"change_mask_scene{j}_to_scene{i}_overlay.mp4"] = None
    return expected


def spec_is_complete(
    env_dir: Path,
    i: int,
    j: int,
    ti: int,
    tj: int,
    trajectory_paths: list[Path],
    overlay: bool,
    frame_count_cache: dict[Path, int],
) -> tuple[bool, str]:
    """(complete, reason): whether a spec's outputs and manifest entry all exist."""
    manifest_path = env_dir / "manifest.json"
    if not manifest_path.exists():
        return False, "no manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if f"{i}_vs_{j}" not in manifest.get("pairs", {}):
        return False, f"manifest.json missing pairs['{i}_vs_{j}']"

    frames_i = _traj_frame_count(trajectory_paths[ti], frame_count_cache)
    frames_j = _traj_frame_count(trajectory_paths[tj], frame_count_cache)

    for path, required_count in expected_outputs(env_dir, i, j, frames_i, frames_j, overlay).items():
        if not path.exists():
            return False, f"missing {path.name}"
        if required_count is not None:
            actual = len(list(path.glob("*.jpg")))
            if actual != required_count:
                return False, f"{path.name} has {actual} frames, expected {required_count}"
    return True, "complete"


def render_specs_for_scene(
    data_root: Path,
    hssd_cd_root: Path,
    scene_id: str,
    splits: dict[str, list[str]],
    config: dict,
    specs: list[tuple[int, int, int, int]] | None,
    overlay: bool | None,
    mode: str = "respect_completeness",
    process_index: int = 0,
) -> None:
    """Render one scene's specs; `process_index` is its tqdm line (parallel_scenes.py)."""
    from render_change_masks import render_change_masks_for_pair

    meta_dir = data_root / "scenes-cd-meta" / scene_id
    manifest_path = meta_dir / "manifest.json"
    if not manifest_path.exists():
        logger.warning(f"No manifest for scene {scene_id} at {manifest_path} -- skipping.")
        return
    manifest = json.loads(manifest_path.read_text())
    state_handles = [s["handle"] for s in manifest["states"]]
    num_states = len(state_handles)
    if num_states < 2:
        logger.warning(
            f"Scene {scene_id} has only {num_states} state(s) -- "
            "need at least 2 to form a pair, skipping."
        )
        return

    plan_name = config["plan_name"]
    trajectory_paths = discover_trajectories(meta_dir, plan_name)
    if not trajectory_paths:
        logger.warning(
            f"Scene {scene_id}: no generated trajectories found under {meta_dir} -- "
            f"run generate_trajectories.py --scene-id {scene_id} first. Skipping."
        )
        return

    if specs is None:
        if len(trajectory_paths) < num_states:
            logger.warning(
                f"Scene {scene_id}: only {len(trajectory_paths)} trajectory(ies) on "
                f"disk but {num_states} states -- run "
                f"`generate_trajectories.py --scene-id {scene_id} "
                f"--num-trajectories {num_states}` first. Skipping."
            )
            return
        scene_specs = [(a, b, a, b) for a, b in itertools.combinations(range(num_states), 2)]
    else:
        scene_specs = specs
        max_state = max((max(i, j) for i, j, _, _ in scene_specs), default=-1)
        max_traj = max((max(ti, tj) for _, _, ti, tj in scene_specs), default=-1)
        if max_state >= num_states:
            raise ValueError(
                f"Scene {scene_id}: spec references state index {max_state} but "
                f"only {num_states} states exist."
            )
        if max_traj >= len(trajectory_paths):
            raise ValueError(
                f"Scene {scene_id}: spec references trajectory index {max_traj} but "
                f"only {len(trajectory_paths)} trajectories exist on disk -- run "
                f"generate_trajectories.py with --num-trajectories "
                f"{max_traj + 1} first."
            )

    resolved_overlay = config["dataset"]["overlay"] if overlay is None else overlay

    split = resolve_split(scene_id, splits)
    if scene_id not in splits.get("train", []) and scene_id not in splits.get("val", []):
        logger.warning(
            f"Scene {scene_id} not found in scene_cd_splits.yaml's train or val "
            f"lists -- defaulting to '{split}'."
        )
    base_env_dir = env_dir_for(hssd_cd_root, split, scene_id)

    if mode == "skip_all":
        logger.info(f"Scene {scene_id}: skipping (dataset-wide keep-existing decision).")
        return

    frame_count_cache: dict[Path, int] = {}
    rendered_count = 0
    skipped_count = 0

    for i, j, ti, tj in scene_specs:
        if ti == i and tj == j:
            env_dir = base_env_dir
        else:
            env_dir = base_env_dir.parent / f"{base_env_dir.name}__t{ti:02d}{tj:02d}"

        if mode == "respect_completeness":
            complete, reason = spec_is_complete(
                env_dir, i, j, ti, tj, trajectory_paths, resolved_overlay, frame_count_cache
            )
            if complete:
                logger.info(
                    f"Scene {scene_id}: (state_{i:02d}, state_{j:02d}) via "
                    f"(traj_{ti:02d}, traj_{tj:02d}) already complete -> {env_dir}, skipping."
                )
                skipped_count += 1
                continue
            logger.info(
                f"Scene {scene_id}: (state_{i:02d}, state_{j:02d}) incomplete "
                f"({reason}) -- will render."
            )

        logger.info(
            f"Scene {scene_id}: rendering (state_{i:02d}, state_{j:02d}) "
            f"via (traj_{ti:02d}, traj_{tj:02d}) -> {env_dir}"
        )
        render_change_masks_for_pair(
            data_root,
            data_root / "scenes-cd",
            data_root / "scenes-cd-meta",
            state_handles[i],
            trajectory_paths[ti],
            state_handles[j],
            trajectory_paths[tj],
            env_dir,
            overlay=resolved_overlay,
            process_index=process_index,
        )
        rendered_count += 1

    logger.info(
        f"Scene {scene_id}: done ({rendered_count} rendered, {skipped_count} skipped)."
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
    parser.add_argument("--hssd-cd-root", type=Path, default=DEFAULT_HSSD_CD_ROOT)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument(
        "--overlay",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Overrides the config file's dataset.overlay when explicitly passed.",
    )
    parser.add_argument(
        "--spec-config",
        type=Path,
        default=None,
        help="YAML file with a top-level 'specs' list of "
        "[state_i, state_j, traj_i, traj_j] entries (see "
        "configs/render_specs_shared_trajectory.yaml). Default: one "
        "trajectory per state, every unordered state pair.",
    )
    parser.add_argument(
        "--jobs",
        "-j",
        type=int,
        default=1,
        help="Number of scenes to render concurrently, each in its own "
        "subprocess (same crash-isolation mechanism as the sequential "
        "default of 1 -- a scene that triggers a native crash, e.g. a "
        "habitat-sim/Magnum C++ abort, only takes down its own subprocess, "
        "instead of the whole run). Each concurrent worker builds its own "
        "habitat-sim GPU context; this step renders full RGB+semantic sides "
        "per spec, so it's much heavier per-worker than "
        "generate_trajectories.py -- raise cautiously and watch GPU memory.",
    )
    parser.add_argument(
        "--overwrite",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Force re-render every instance in every scene (--overwrite) "
        "or force keep existing data (--no-overwrite) instead of prompting "
        "when the dataset's stored render_config.yaml differs from the "
        "current config. This decision is made ONCE for the whole run. "
        "Default: when the config matches (or there's nothing to protect "
        "yet), skip already-complete instances; prompt once (or abort, off "
        "a TTY) when it differs.",
    )
    args = parser.parse_args()

    config = load_pipeline_config(args.config)
    splits = yaml.safe_load(SCENE_CD_SPLITS_PATH.read_text())
    specs = load_render_specs(args.spec_config)
    resolved_overlay = config["dataset"]["overlay"] if args.overlay is None else args.overlay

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

    snapshot = render_config_snapshot(config, specs, resolved_overlay)
    mode = resolve_render_mode(args.hssd_cd_root, snapshot, args.overwrite)
    if mode != "skip_all":
        args.hssd_cd_root.mkdir(parents=True, exist_ok=True)
        (args.hssd_cd_root / RENDER_CONFIG_NAME).write_text(
            yaml.safe_dump(snapshot, sort_keys=False)
        )

    logs_dir = args.hssd_cd_root / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    error_log_path = logs_dir / f"render_errors_{timestamp}.log"

    logger.info(f"Rendering {len(scene_ids)} scene(s) -> {args.hssd_cd_root} (mode={mode})")

    def args_for_scene(scene_id: str) -> tuple:
        return (
            args.data_root,
            args.hssd_cd_root,
            scene_id,
            splits,
            config,
            specs,
            args.overlay,
            mode,
        )

    failed_scenes = run_scenes_parallel(
        scene_ids,
        render_specs_for_scene,
        args_for_scene,
        args.jobs,
        error_log_path,
        logger,
        desc="Rendering",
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
