"""Render two states of a scene and their change masks into a VSCD-style scene folder.

Which objects changed is decided from `objects_meta.json` before rendering: objects present in
one state but not the other get `CHANGE_SEMANTIC_ID`, so each side's mask is simply
`semantic == CHANGE_SEMANTIC_ID`. The two sides never read each other's frames, so the states
may use different trajectories and frame counts.

Outputs in `env_dir` (I, A, B are state indices):
    sceneI.mp4, sceneI_frames/sceneI_%04d.jpg
    change_mask_sceneA_to_sceneB.mp4 (+ _frames/)   mask aligned to state B
    change_mask_sceneB_to_sceneA.mp4 (+ _frames/)   mask aligned to state A
    change_mask_scene*_overlay.mp4                  for inspection only

Usage:
    python render_change_masks.py \
        --scene-handle-a 102343992__state_00 --trajectory-a traj.json \
        --scene-handle-b 102343992__state_01 --trajectory-b traj.json \
        --env-dir data/HSSD_CD/train/102343992
"""

from __future__ import annotations

import argparse
import json
import logging

from pathlib import Path

import numpy as np
import quaternion  # noqa: F401  (registers np.quaternion, needed by AgentState.rotation)

from instance_semantics import (
    CHANGE_SEMANTIC_ID,
    add_instance_semantic_objects,
    build_empty_objects_scene,
    load_kept_stable_ids,
    parse_state_handle,
)
from navmesh_config import recompute_pipeline_navmesh

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

DEFAULT_DATA_ROOT = Path(__file__).resolve().parents[2] / "data/scene_datasets/hssd-hab"

OVERLAY_ALPHA = 0.5
OVERLAY_COLOR = np.array([255, 0, 0], dtype=np.float32)  # red


def build_empty_objects_sim(
    dataset_config: Path,
    empty_scene_path: Path,
    resolution: tuple[int, int],
    hfov_degrees: float,
):
    """Simulator with RGB and semantic sensors for an empty-objects scene file.

    Kept objects are added afterwards (`add_instance_semantic_objects`); the caller then
    recomputes the navmesh for consistency with the other sims.
    """
    import habitat_sim
    from habitat_sim.utils.settings import default_sim_settings, make_cfg

    settings = default_sim_settings.copy()
    settings["scene_dataset_config_file"] = str(dataset_config)
    settings["scene"] = str(empty_scene_path)
    settings["width"] = resolution[0]
    settings["height"] = resolution[1]
    settings["hfov"] = hfov_degrees
    settings["color_sensor"] = True
    settings["semantic_sensor"] = True
    settings["sensor_height"] = 0.0  # agent pose == camera pose; see render_trajectory.py

    cfg = make_cfg(settings)
    return habitat_sim.Simulator(cfg)


def render_rgb_and_mask(
    sim,
    trajectory,
    rgb_dir: Path,
    mask_dir: Path,
    desc: str = "rendering",
    process_index: int = 0,
) -> None:
    """Replay `trajectory`, writing each frame's RGB PNG and 0/255 change-mask PNG.

    `process_index` is the tqdm line (see parallel_scenes.py).
    """
    import habitat_sim
    from PIL import Image
    from tqdm import tqdm

    rgb_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    agent = sim.get_agent(0)
    for i, frame in enumerate(
        tqdm(
            trajectory.frames,
            desc=desc,
            unit="frame",
            position=process_index,
            leave=False,
        )
    ):
        state = habitat_sim.AgentState()
        state.position = np.array(frame.position, dtype=np.float32)
        w, x, y, z = frame.rotation_wxyz
        state.rotation = np.quaternion(w, x, y, z)
        agent.set_state(state)

        obs = sim.get_sensor_observations()
        Image.fromarray(obs["color_sensor"], mode="RGBA").save(rgb_dir / f"{i:05d}.png")

        mask = obs["semantic_sensor"] == CHANGE_SEMANTIC_ID
        Image.fromarray((mask * 255).astype(np.uint8), mode="L").save(
            mask_dir / f"{i:05d}.png"
        )


def write_plain_video(png_dir: Path, output_dir: Path, name: str, fps: float) -> None:
    """RGB PNG sequence -> a plain mp4 (no overlay/blend) -- VSCD's `sceneN.mp4`."""
    from habitat.utils.visualizations.utils import images_to_video
    from PIL import Image

    frames = [np.array(Image.open(p).convert("RGB")) for p in sorted(png_dir.glob("*.png"))]
    images_to_video(frames, str(output_dir), name, fps=int(round(fps)))


def write_mask_video(mask_png_dir: Path, output_dir: Path, name: str, fps: float) -> None:
    """Mask PNG sequence -> mp4 (channel replicated to RGB)."""
    from habitat.utils.visualizations.utils import images_to_video
    from PIL import Image

    frames = []
    for p in sorted(mask_png_dir.glob("*.png")):
        mask = np.array(Image.open(p))
        frames.append(np.stack([mask, mask, mask], axis=-1))
    images_to_video(frames, str(output_dir), name, fps=int(round(fps)))


def write_overlay_video(
    rgb_dir: Path, mask_dir: Path, output_dir: Path, name: str, fps: float
) -> None:
    """RGB + a fixed-alpha red tint over changed pixels, as an mp4."""
    from habitat.utils.visualizations.utils import images_to_video
    from PIL import Image

    rgb_paths = sorted(rgb_dir.glob("*.png"))
    mask_paths = sorted(mask_dir.glob("*.png"))
    n = min(len(rgb_paths), len(mask_paths))

    frames = []
    for i in range(n):
        rgb = np.array(Image.open(rgb_paths[i]).convert("RGB"), dtype=np.float32)
        mask = np.array(Image.open(mask_paths[i])) > 0
        overlay = rgb.copy()
        overlay[mask] = rgb[mask] * (1 - OVERLAY_ALPHA) + OVERLAY_COLOR * OVERLAY_ALPHA
        frames.append(overlay.astype(np.uint8))

    images_to_video(frames, str(output_dir), name, fps=int(round(fps)))


def write_jpeg_frames(png_dir: Path, frames_dir: Path, name_prefix: str) -> None:
    """Re-save a PNG sequence as `<frames_dir>/<name_prefix>_%04d.jpg`, as in VSCD."""
    from PIL import Image

    frames_dir.mkdir(parents=True, exist_ok=True)
    for i, p in enumerate(sorted(png_dir.glob("*.png"))):
        Image.open(p).convert("RGB").save(
            frames_dir / f"{name_prefix}_{i:04d}.jpg", quality=95
        )


def render_change_masks_for_pair(
    data_root: Path,
    scenes_cd_dir: Path,
    meta_dir: Path,
    scene_handle_a: str,
    trajectory_path_a: Path,
    scene_handle_b: str,
    trajectory_path_b: Path,
    env_dir: Path,
    overlay: bool = True,
    process_index: int = 0,
) -> None:
    """Render both states of a pair and write the VSCD-named outputs into `env_dir`."""
    import shutil

    from trajectories import Trajectory

    scene_id_a, state_name_a = parse_state_handle(scene_handle_a)
    scene_id_b, state_name_b = parse_state_handle(scene_handle_b)
    if scene_id_a != scene_id_b:
        logger.warning(
            f"scene_handle_a ({scene_handle_a}) and scene_handle_b "
            f"({scene_handle_b}) come from different original scenes "
            f"({scene_id_a} vs {scene_id_b}) -- stable_ids aren't comparable "
            "across unrelated scenes, so the resulting masks won't mean "
            "anything. This tool is meant for two states of the SAME scene."
        )
    idx_a = int(state_name_a.removeprefix("state_"))
    idx_b = int(state_name_b.removeprefix("state_"))

    dataset_config = data_root / "hssd-hab-cd.scene_dataset_config.json"
    empty_objects_cache_dir = data_root / "scenes-cd-empty-objects"

    kept_a = load_kept_stable_ids(meta_dir, scene_handle_a)
    kept_b = load_kept_stable_ids(meta_dir, scene_handle_b)

    trajectory_a = Trajectory.load(trajectory_path_a)
    trajectory_b = Trajectory.load(trajectory_path_b)

    env_dir.mkdir(parents=True, exist_ok=True)
    work_dir = env_dir / "_render_tmp" / f"{idx_a}_vs_{idx_b}"
    side_a_dir = work_dir / f"scene{idx_a}"
    side_b_dir = work_dir / f"scene{idx_b}"

    # An object is a change visible from side X if X has it and the other side does not.
    changed_for_a = kept_a - kept_b
    changed_for_b = kept_b - kept_a

    for handle, trajectory, side_dir, changed in [
        (scene_handle_a, trajectory_a, side_a_dir, changed_for_a),
        (scene_handle_b, trajectory_b, side_b_dir, changed_for_b),
    ]:
        scene_path = scenes_cd_dir / f"{handle}.scene_instance.json"
        scene_json = json.loads(scene_path.read_text())

        scene_id, state_name = parse_state_handle(handle)
        meta_path = meta_dir / scene_id / f"{state_name}.objects_meta.json"
        meta_entries = json.loads(meta_path.read_text())

        empty_scene_path = build_empty_objects_scene(
            scenes_cd_dir, handle, empty_objects_cache_dir
        )
        sim = build_empty_objects_sim(
            dataset_config, empty_scene_path, trajectory.resolution, trajectory.hfov_degrees
        )
        try:
            add_instance_semantic_objects(
                sim,
                scene_json["object_instances"],
                meta_entries,
                semantic_id_overrides={sid: CHANGE_SEMANTIC_ID for sid in changed},
            )
            # Recompute the navmesh after adding objects (see navmesh_config.py).
            recompute_pipeline_navmesh(sim)
            render_rgb_and_mask(
                sim,
                trajectory,
                side_dir / "rgb",
                side_dir / "mask",
                desc=handle,
                process_index=process_index,
            )
        finally:
            sim.close()
        logger.info(f"Rendered {handle} ({len(trajectory.frames)} frames)")

    # RGB is named by state index, so re-rendering a state in another pair overwrites it.
    for idx, side_dir, trajectory in [
        (idx_a, side_a_dir, trajectory_a),
        (idx_b, side_b_dir, trajectory_b),
    ]:
        write_plain_video(side_dir / "rgb", env_dir, f"scene{idx}", trajectory.fps)
        write_jpeg_frames(side_dir / "rgb", env_dir / f"scene{idx}_frames", f"scene{idx}")

    # Side B's mask is VSCD's sceneA_to_sceneB; side A's is sceneB_to_sceneA.
    name_a_to_b = f"scene{idx_a}_to_scene{idx_b}"
    name_b_to_a = f"scene{idx_b}_to_scene{idx_a}"
    write_mask_video(side_b_dir / "mask", env_dir, f"change_mask_{name_a_to_b}", trajectory_b.fps)
    write_jpeg_frames(
        side_b_dir / "mask", env_dir / f"change_mask_{name_a_to_b}_frames", f"change_mask_{name_a_to_b}"
    )
    write_mask_video(side_a_dir / "mask", env_dir, f"change_mask_{name_b_to_a}", trajectory_a.fps)
    write_jpeg_frames(
        side_a_dir / "mask", env_dir / f"change_mask_{name_b_to_a}_frames", f"change_mask_{name_b_to_a}"
    )
    logger.info(f"Wrote change_mask_{name_a_to_b}.mp4, change_mask_{name_b_to_a}.mp4 -> {env_dir}")

    if overlay:
        write_overlay_video(
            side_b_dir / "rgb", side_b_dir / "mask", env_dir, f"change_mask_{name_a_to_b}_overlay",
            trajectory_b.fps,
        )
        write_overlay_video(
            side_a_dir / "rgb", side_a_dir / "mask", env_dir, f"change_mask_{name_b_to_a}_overlay",
            trajectory_a.fps,
        )
        logger.info(f"Wrote {name_a_to_b}_overlay.mp4, {name_b_to_a}_overlay.mp4 -> {env_dir}")

    shutil.rmtree(work_dir)
    try:
        work_dir.parent.rmdir()  # remove the shared _render_tmp/ once it's empty
    except OSError:
        pass  # not empty yet -- another pair's subdir still in progress/present

    manifest_path = env_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"pairs": {}}
    manifest["pairs"][f"{idx_a}_vs_{idx_b}"] = {
        "scene_handle_a": scene_handle_a,
        "scene_handle_b": scene_handle_b,
        # Relative to the dataset root: scenes-cd-meta/<scene_id>/<trajectory>.json.
        "trajectory_a": "/".join(Path(trajectory_path_a).parts[-3:]),
        "trajectory_b": "/".join(Path(trajectory_path_b).parts[-3:]),
        "change_semantic_id": CHANGE_SEMANTIC_ID,
        "num_kept_a": len(kept_a),
        "num_kept_b": len(kept_b),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument(
        "--scenes-cd-dir",
        type=Path,
        default=None,
        help="Default: <data-root>/scenes-cd (sample_scene_states.py's output).",
    )
    parser.add_argument(
        "--meta-dir",
        type=Path,
        default=None,
        help="Default: <data-root>/scenes-cd-meta (sample_scene_states.py's output).",
    )
    parser.add_argument("--scene-handle-a", required=True, help="e.g. 102343992__state_00")
    parser.add_argument("--trajectory-a", type=Path, required=True)
    parser.add_argument("--scene-handle-b", required=True, help="e.g. 102343992__state_01")
    parser.add_argument("--trajectory-b", type=Path, required=True)
    parser.add_argument(
        "--env-dir",
        type=Path,
        required=True,
        help="VSCD-shaped output folder, e.g. <hssd_cd_root>/train/102343992 -- "
        "outputs land directly here (see module docstring), not in a "
        "separate staging directory.",
    )
    parser.add_argument(
        "--overlay",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Also write an RGB+mask overlay video per direction (extra, not "
        "part of VSCD's schema) (--no-overlay to skip).",
    )
    args = parser.parse_args()

    scenes_cd_dir = args.scenes_cd_dir or (args.data_root / "scenes-cd")
    meta_dir = args.meta_dir or (args.data_root / "scenes-cd-meta")

    render_change_masks_for_pair(
        args.data_root,
        scenes_cd_dir,
        meta_dir,
        args.scene_handle_a,
        args.trajectory_a,
        args.scene_handle_b,
        args.trajectory_b,
        args.env_dir,
        overlay=args.overlay,
    )


if __name__ == "__main__":
    main()
