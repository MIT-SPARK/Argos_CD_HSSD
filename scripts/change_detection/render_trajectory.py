"""Render RGB frames along a trajectory for one scene state.

Usage:
    python render_trajectory.py --scene-handle 102343992__state_00 --dummy-forward
    python render_trajectory.py --scene-handle 102343992__state_00 --coverage
    python render_trajectory.py --scene-handle 102343992__state_00 --trajectory path/to/trajectory.json
"""

from __future__ import annotations

import argparse
import json
import logging

from pathlib import Path

import numpy as np
import quaternion  # noqa: F401  (registers np.quaternion, needed by AgentState.rotation)

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

DEFAULT_DATA_ROOT = Path(__file__).resolve().parents[2] / "data/scene_datasets/hssd-hab"


def build_sim(dataset_config: Path, scene_handle: str, resolution, hfov_degrees):
    """Simulator from `make_cfg`, with `sensor_height = 0` so a `CameraFrame` is the camera pose.

    The navmesh is recomputed for the pipeline agent with static objects included, so closed doors
    separate the house from the yard and small stairs are walkable (see navmesh_config.py).
    """
    import habitat_sim
    from habitat_sim.utils.settings import default_sim_settings, make_cfg

    from navmesh_config import recompute_pipeline_navmesh

    settings = default_sim_settings.copy()
    settings["scene_dataset_config_file"] = str(dataset_config)
    settings["scene"] = scene_handle
    settings["width"] = resolution[0]
    settings["height"] = resolution[1]
    settings["hfov"] = hfov_degrees
    settings["color_sensor"] = True
    settings["sensor_height"] = 0.0
    settings["default_agent_navmesh"] = True
    settings["navmesh_include_static_objects"] = True

    cfg = make_cfg(settings)
    sim = habitat_sim.Simulator(cfg)
    recompute_pipeline_navmesh(sim)
    return sim


def quat_to_rotation_matrix(w: float, x: float, y: float, z: float) -> np.ndarray:
    """Scalar-first quaternion -> 3x3 rotation matrix."""
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def build_intrinsics_matrix(width: int, height: int, hfov_degrees: float) -> np.ndarray:
    """Pinhole intrinsics (K) for a habitat CameraSensorSpec with the given hfov."""
    hfov_rad = np.deg2rad(hfov_degrees)
    fx = (width / 2.0) / np.tan(hfov_rad / 2.0)
    fy = fx  # Square pixels; habitat CameraSensorSpec doesn't set vfov separately.
    cx = width / 2.0
    cy = height / 2.0
    return np.array(
        [
            [fx, 0.0, cx],
            [0.0, fy, cy],
            [0.0, 0.0, 1.0],
        ]
    )


def render_trajectory(sim, trajectory, output_dir: Path) -> None:
    """Render each frame of `trajectory` and write rgb/, trajectory.json,
    poses.json, and rgb.mp4."""
    import habitat_sim

    rgb_dir = output_dir / "rgb"
    rgb_dir.mkdir(parents=True, exist_ok=True)

    agent = sim.get_agent(0)
    poses = []
    rgb_frames = []

    for i, frame in enumerate(trajectory.frames):
        state = habitat_sim.AgentState()
        state.position = np.array(frame.position, dtype=np.float32)
        w, x, y, z = frame.rotation_wxyz
        state.rotation = np.quaternion(w, x, y, z)
        agent.set_state(state)

        obs = sim.get_sensor_observations()
        rgb = obs["color_sensor"]

        from PIL import Image

        Image.fromarray(rgb, mode="RGBA").save(rgb_dir / f"{i:05d}.png")
        rgb_frames.append(rgb[:, :, :3])  # Drop alpha for video encoding.

        rot_matrix = quat_to_rotation_matrix(w, x, y, z)
        cam_to_world = np.eye(4)
        cam_to_world[:3, :3] = rot_matrix
        cam_to_world[:3, 3] = frame.position
        poses.append(
            {
                "frame_index": i,
                "file": f"rgb/{i:05d}.png",
                "camera_to_world": cam_to_world.tolist(),
            }
        )

    trajectory.save(output_dir / "trajectory.json")

    intrinsics = build_intrinsics_matrix(
        trajectory.resolution[0], trajectory.resolution[1], trajectory.hfov_degrees
    )
    poses_out = {
        "convention": (
            "habitat-sim: Y-up world frame, camera looks down its local -Z axis "
            "at identity rotation, X is right. camera_to_world is a 4x4 matrix "
            "mapping camera-frame points to world-frame points. This is the "
            "camera's true world pose (position at eye height, rotation may "
            "include pitch, not just yaw) -- the color sensor has zero local "
            "offset from the agent body (sensor_height=0), so agent pose and "
            "camera pose are exactly the same thing."
        ),
        "intrinsics": intrinsics.tolist(),
        "resolution": list(trajectory.resolution),
        "frames": poses,
    }
    (output_dir / "poses.json").write_text(json.dumps(poses_out, indent=2))

    from habitat.utils.visualizations.utils import images_to_video

    images_to_video(rgb_frames, str(output_dir), "rgb", fps=int(round(trajectory.fps)))

    logger.info(
        f"Rendered {len(trajectory.frames)} frames -> {output_dir} "
        f"(rgb/, trajectory.json, poses.json, rgb.mp4)"
    )


def main() -> None:
    from indoor_regions import load_regions, scene_id_from_handle
    from trajectories import Trajectory, make_coverage_trajectory, make_forward_trajectory

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-config",
        type=Path,
        default=DEFAULT_DATA_ROOT / "hssd-hab-cd.scene_dataset_config.json",
    )
    parser.add_argument(
        "--scene-handle",
        required=True,
        help="e.g. 102343992__state_00 (a handle registered via "
        "hssd-hab-cd.scene_dataset_config.json).",
    )
    parser.add_argument("--output-dir", type=Path, default=None)

    traj_source = parser.add_mutually_exclusive_group(required=True)
    traj_source.add_argument(
        "--trajectory", type=Path, help="Path to an existing trajectory.json."
    )
    traj_source.add_argument(
        "--dummy-forward",
        action="store_true",
        help="Generate a throwaway 'walk forward from a random navigable point' "
        "trajectory to smoke-test the renderer.",
    )
    traj_source.add_argument(
        "--coverage",
        action="store_true",
        help="Generate a full-coverage trajectory over the scene's largest "
        "connected navigable area (grid waypoints, greedy-ordered, walked via "
        "real navmesh paths, with a look-around pan at each waypoint).",
    )
    traj_source.add_argument(
        "--planned-coverage",
        action="store_true",
        help="Render the target-driven coverage plan (Steps 1-4: set cover + "
        "floor tiebreak + free-start/end TSP routing), assembled into a "
        "Trajectory with FPS-like adaptive frame density (see "
        "coverage_exploration.md's Step 5 design). Computes/caches the plan "
        "via coverage_planner.build_coverage_plan (against the ORIGINAL "
        "scene, derived from --scene-handle) if not already cached.",
    )

    parser.add_argument("--duration-s", type=float, default=3.0)
    parser.add_argument("--fps", type=float, default=15.0)
    parser.add_argument("--resolution", type=int, nargs=2, default=[256, 256])
    parser.add_argument("--hfov-degrees", type=float, default=90.0)
    parser.add_argument("--seed", type=int, default=0)

    parser.add_argument(
        "--waypoint-spacing-m",
        type=float,
        default=3.0,
        help="[--coverage] Grid spacing for waypoint sampling.",
    )
    parser.add_argument(
        "--max-waypoints",
        type=int,
        default=150,
        help="[--coverage] Cap on waypoint count (random subsample if exceeded).",
    )
    parser.add_argument(
        "--walk-step-m",
        type=float,
        default=0.25,
        help="[--coverage] Arc-length spacing between consecutive walking frames.",
    )
    parser.add_argument(
        "--look-around-steps",
        type=int,
        default=8,
        help="[--coverage] Frames in the 360-degree pan performed at each waypoint.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=5000,
        help="[--coverage] Hard cap on total frames (truncates with a warning).",
    )

    parser.add_argument(
        "--rotation-step-deg",
        type=float,
        default=3.0,
        help="[--planned-coverage] Target angular spacing (degrees) between "
        "frames while turning -- whichever of this or --walk-step-m needs "
        "more frames for a given segment wins (see compute_segment_frame_count).",
    )
    parser.add_argument(
        "--dwell-frames",
        type=int,
        default=3,
        help="[--planned-coverage] Minimum consecutive frames held at each "
        "planned viewpoint's exact pose (padded by duplicating it).",
    )
    parser.add_argument(
        "--target-fraction",
        type=float,
        default=0.98,
        help="[--planned-coverage] Floor-coverage target for the plan's Step "
        "3 tiebreak, if the plan isn't already cached.",
    )
    parser.add_argument(
        "--plan-max-extra",
        type=int,
        default=200,
        help="[--planned-coverage] Cap on extra floor-tiebreak viewpoints, if "
        "the plan isn't already cached.",
    )
    args = parser.parse_args()

    if args.dummy_forward:
        trajectory_name = "dummy_forward"
    elif args.coverage:
        trajectory_name = "coverage"
    elif args.planned_coverage:
        trajectory_name = "planned_coverage"
    else:
        trajectory_name = args.trajectory.stem
    output_dir = args.output_dir or (
        DEFAULT_DATA_ROOT / "renders-cd" / args.scene_handle / trajectory_name
    )

    # Use the dataset config's folder as the data root (it may not be the default).
    data_root = args.dataset_config.resolve().parent
    regions = load_regions(data_root, scene_id_from_handle(args.scene_handle))

    sim = build_sim(
        args.dataset_config,
        args.scene_handle,
        tuple(args.resolution),
        args.hfov_degrees,
    )
    try:
        if args.dummy_forward:
            trajectory = make_forward_trajectory(
                sim,
                duration_s=args.duration_s,
                fps=args.fps,
                resolution=tuple(args.resolution),
                hfov_degrees=args.hfov_degrees,
                regions=regions,
            )
        elif args.coverage:
            trajectory = make_coverage_trajectory(
                sim,
                waypoint_spacing_m=args.waypoint_spacing_m,
                max_waypoints=args.max_waypoints,
                walk_step_m=args.walk_step_m,
                look_around_steps=args.look_around_steps,
                max_frames=args.max_frames,
                resolution=tuple(args.resolution),
                hfov_degrees=args.hfov_degrees,
                fps=args.fps,
                seed=args.seed,
                regions=regions,
            )
        elif args.planned_coverage:
            from coverage_planner import build_coverage_plan
            from trajectories import make_planned_coverage_trajectory

            scene_id = scene_id_from_handle(args.scene_handle)
            coverage_plan = build_coverage_plan(
                data_root,
                scene_id,
                target_fraction=args.target_fraction,
                max_extra=args.plan_max_extra,
            )
            trajectory = make_planned_coverage_trajectory(
                coverage_plan,
                coverage_plan.route_polylines,
                walk_step_m=args.walk_step_m,
                rotation_step_deg=args.rotation_step_deg,
                dwell_frames=args.dwell_frames,
                resolution=tuple(args.resolution),
                hfov_degrees=args.hfov_degrees,
                fps=args.fps,
            )
        else:
            trajectory = Trajectory.load(args.trajectory)

        render_trajectory(sim, trajectory, output_dir)
    finally:
        sim.close()


if __name__ == "__main__":
    main()
