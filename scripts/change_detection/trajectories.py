"""Camera trajectories (`Trajectory`, `CameraFrame`) and the generators that build them.

A `CameraFrame` is the camera's world pose: position at eye height, rotation including pitch.
Navmesh points are at floor level, so generators add `eye_height_m` when recording a frame.
habitat-sim is Y-up, the identity camera looks down -Z, and `rotation_wxyz` is scalar-first.
"""

from __future__ import annotations

import json
import logging
import math
import random

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import quaternion  # noqa: F401  (registers np.quaternion; used by make_planned_coverage_trajectory)

logger = logging.getLogger(__name__)

DEFAULT_EYE_HEIGHT_M = 1.5


@dataclass
class CameraFrame:
    position: tuple[float, float, float]
    rotation_wxyz: tuple[float, float, float, float]


@dataclass
class Trajectory:
    fps: float
    resolution: tuple[int, int]  # (width, height)
    hfov_degrees: float
    frames: list[CameraFrame]

    def to_dict(self) -> dict:
        return {
            "fps": self.fps,
            "resolution": list(self.resolution),
            "hfov_degrees": self.hfov_degrees,
            "frames": [asdict(f) for f in self.frames],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Trajectory":
        return cls(
            fps=d["fps"],
            resolution=tuple(d["resolution"]),
            hfov_degrees=d["hfov_degrees"],
            frames=[
                CameraFrame(
                    position=tuple(f["position"]),
                    rotation_wxyz=tuple(f["rotation_wxyz"]),
                )
                for f in d["frames"]
            ],
        )

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, path: Path) -> "Trajectory":
        return cls.from_dict(json.loads(Path(path).read_text()))


def make_forward_trajectory(
    sim,
    duration_s: float,
    fps: float,
    resolution: tuple[int, int],
    hfov_degrees: float,
    eye_height_m: float = DEFAULT_EYE_HEIGHT_M,
    regions: list[dict] | None = None,
) -> Trajectory:
    """Smoke-test trajectory: start at an indoor point and step "move_forward" each frame.

    Args:
        sim: A Simulator with a navmesh and a "move_forward" action.
        duration_s: Walk duration.
        fps: Frames (and steps) per second.
        resolution: (width, height), recorded in the trajectory.
        hfov_degrees: Horizontal FOV, recorded in the trajectory.
        eye_height_m: Camera height above the floor.
        regions: The scene's `region_annotations`, to start indoors; None/[] for anywhere.

    Returns:
        A Trajectory with one CameraFrame per action step.

    Raises:
        RuntimeError: If the scene has no loaded navmesh (can't pick a start point).
    """
    if not sim.pathfinder.is_loaded:
        raise RuntimeError(
            "Scene has no loaded navmesh -- cannot pick a navigable start point. "
            "Check that the dataset config's default_agent_navmesh setting is on "
            "(the default in habitat_sim.utils.settings.default_sim_settings)."
        )

    import habitat_sim

    from indoor_regions import pick_indoor_island, sample_indoor_start_point

    pf = sim.pathfinder
    regions = regions or []
    island = pick_indoor_island(pf, regions)
    start_point = sample_indoor_start_point(pf, regions, island)

    agent = sim.get_agent(0)
    start_state = habitat_sim.AgentState()
    start_state.position = start_point
    agent.set_state(start_state)

    num_steps = max(1, round(duration_s * fps))
    frames = []
    for _ in range(num_steps):
        sim.step("move_forward")
        state = agent.get_state()
        rot = state.rotation  # numpy quaternion-like: .w, .x, .y, .z
        frames.append(
            CameraFrame(
                position=(
                    float(state.position[0]),
                    float(state.position[1]) + eye_height_m,
                    float(state.position[2]),
                ),
                rotation_wxyz=(
                    float(rot.w),
                    float(rot.x),
                    float(rot.y),
                    float(rot.z),
                ),
            )
        )

    return Trajectory(
        fps=fps,
        resolution=resolution,
        hfov_degrees=hfov_degrees,
        frames=frames,
    )


def greedy_nearest_neighbor_tour(points: list[tuple[float, float, float]]) -> list[int]:
    """Visiting order from index 0, always jumping to the nearest unvisited point (Euclidean)."""
    if not points:
        return []

    pts = np.asarray(points, dtype=np.float64)
    remaining = list(range(1, len(pts)))
    order = [0]

    while remaining:
        last = pts[order[-1]]
        dists = np.linalg.norm(pts[remaining] - last, axis=1)
        nearest_pos = int(np.argmin(dists))
        order.append(remaining.pop(nearest_pos))

    return order


def resample_polyline(
    points: list[tuple[float, float, float]], step: float
) -> list[tuple[float, float, float]]:
    """Points every `step` of arc length along `points`, starting at the first vertex.

    The last vertex is only included if it falls on a step boundary.
    """
    if len(points) < 2:
        return [tuple(p) for p in points]

    pts = np.asarray(points, dtype=np.float64)
    segment_lengths = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cumulative = np.concatenate([[0.0], np.cumsum(segment_lengths)])
    total_length = cumulative[-1]

    if total_length == 0.0:
        return [tuple(pts[0])]

    sample_arc_lengths = np.arange(0.0, total_length, step)
    # For each target arc length, find which segment it falls in and lerp.
    segment_idx = np.searchsorted(cumulative, sample_arc_lengths, side="right") - 1
    segment_idx = np.clip(segment_idx, 0, len(segment_lengths) - 1)

    resampled = []
    for arc_len, seg_i in zip(sample_arc_lengths, segment_idx):
        seg_start_arc = cumulative[seg_i]
        seg_len = segment_lengths[seg_i]
        t = 0.0 if seg_len == 0.0 else (arc_len - seg_start_arc) / seg_len
        point = pts[seg_i] + t * (pts[seg_i + 1] - pts[seg_i])
        resampled.append(tuple(point))

    return resampled


def resample_polyline_by_count(
    points: list[tuple[float, float, float]], n: int
) -> list[tuple[float, float, float]]:
    """Exactly `n` points evenly spaced in arc length, including both endpoints (n >= 2)."""
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")

    pts = np.asarray(points, dtype=np.float64)
    if len(pts) == 1 or n == 1:
        return [tuple(pts[0])] * n

    segment_lengths = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cumulative = np.concatenate([[0.0], np.cumsum(segment_lengths)])
    total_length = cumulative[-1]

    if total_length == 0.0:
        return [tuple(pts[0])] * n

    sample_arc_lengths = np.linspace(0.0, total_length, n)
    segment_idx = np.searchsorted(cumulative, sample_arc_lengths, side="right") - 1
    segment_idx = np.clip(segment_idx, 0, len(segment_lengths) - 1)

    resampled = []
    for arc_len, seg_i in zip(sample_arc_lengths, segment_idx):
        seg_start_arc = cumulative[seg_i]
        seg_len = segment_lengths[seg_i]
        t = 0.0 if seg_len == 0.0 else (arc_len - seg_start_arc) / seg_len
        point = pts[seg_i] + t * (pts[seg_i + 1] - pts[seg_i])
        resampled.append(tuple(point))

    resampled[-1] = tuple(pts[-1])  # avoid float round-off missing the exact endpoint
    return resampled


def compute_segment_frame_count(
    linear_delta_m: float,
    angular_delta_deg: float,
    walk_step_m: float,
    rotation_step_deg: float,
) -> int:
    """Frames for one segment: `max(1, ceil(dist / walk_step), ceil(angle / rotation_step))`.

    `angular_delta_deg` is the full quaternion angle between start and end orientation.
    """
    linear_steps = math.ceil(linear_delta_m / walk_step_m) if linear_delta_m > 0 else 0
    angular_steps = (
        math.ceil(angular_delta_deg / rotation_step_deg) if angular_delta_deg > 0 else 0
    )
    return max(1, linear_steps, angular_steps)


def make_planned_coverage_trajectory(
    coverage_plan,
    route_polylines: list[np.ndarray],
    walk_step_m: float = 0.25,
    rotation_step_deg: float = 3.0,
    dwell_frames: int = 3,
    eye_height_m: float = DEFAULT_EYE_HEIGHT_M,
    resolution: tuple[int, int] = (256, 256),
    hfov_degrees: float = 90.0,
    fps: float = 15.0,
    face_forward_before_move: bool = False,
) -> Trajectory:
    """Turn a routed coverage plan into frames.

    Position follows each segment's navmesh polyline; rotation slerps between the stops'
    orientations; the frame count per segment comes from `compute_segment_frame_count`.

    Args:
        coverage_plan: A `coverage_planner.CoveragePlan`; `.route` holds eye-height stops with
            `position`, `yaw_rad`, `pitch_rad`.
        route_polylines: Floor-level navmesh path per consecutive stop pair.
        walk_step_m: Arc length between frames while walking.
        rotation_step_deg: Angle between frames while turning.
        dwell_frames: Frames held at each stop, including the first.
        face_forward_before_move: Turn in place to the travel direction (yaw only) before
            each walk.
        eye_height_m: Camera height above the floor.
        resolution, hfov_degrees, fps: Recorded in the trajectory.

    Returns:
        The assembled Trajectory.

    Raises:
        ValueError: If `len(route_polylines) != len(coverage_plan.route) - 1`.
    """
    route = coverage_plan.route
    if len(route_polylines) != len(route) - 1:
        raise ValueError(
            f"route_polylines has {len(route_polylines)} segments, expected "
            f"{len(route) - 1} for a {len(route)}-stop route."
        )

    def stop_quaternion(stop: dict):
        # Same composition as visibility.yaw_pitch_to_rotation_wxyz (pitch about X, then yaw).
        half_pitch = stop["pitch_rad"] / 2.0
        cp, sp = math.cos(half_pitch), math.sin(half_pitch)
        cy, sy = math.cos(stop["yaw_rad"] / 2.0), math.sin(stop["yaw_rad"] / 2.0)
        return np.quaternion(cy * cp, cy * sp, sy * cp, -sy * sp)

    def frame_at(position_floor, q) -> CameraFrame:
        return CameraFrame(
            position=(
                float(position_floor[0]),
                float(position_floor[1]) + eye_height_m,
                float(position_floor[2]),
            ),
            rotation_wxyz=(float(q.w), float(q.x), float(q.y), float(q.z)),
        )

    frames: list[CameraFrame] = []

    def dwell(position_floor, q) -> None:
        target = dwell_frames
        held = 0
        # Count trailing frames already at this pose (e.g. the arrival frame).
        for f in reversed(frames):
            if f.position == frame_at(position_floor, q).position and f.rotation_wxyz == frame_at(
                position_floor, q
            ).rotation_wxyz:
                held += 1
            else:
                break
        for _ in range(max(0, target - held)):
            frames.append(frame_at(position_floor, q))

    first_q = stop_quaternion(route[0])
    dwell(
        (route[0]["position"][0], route[0]["position"][1] - eye_height_m, route[0]["position"][2]),
        first_q,
    )

    for k in range(len(route) - 1):
        start_stop, end_stop = route[k], route[k + 1]
        polyline = route_polylines[k]
        linear_delta_m = float(
            np.linalg.norm(np.diff(np.asarray(polyline, dtype=np.float64), axis=0), axis=1).sum()
        )
        q_start = stop_quaternion(start_stop)
        q_end = stop_quaternion(end_stop)

        q_walk_start = q_start
        if face_forward_before_move:
            polyline_arr = np.asarray(polyline, dtype=np.float64)
            dx = float(polyline_arr[-1][0] - polyline_arr[0][0])
            dz = float(polyline_arr[-1][2] - polyline_arr[0][2])
            if dx != 0.0 or dz != 0.0:
                q_facing = stop_quaternion(
                    {"yaw_rad": yaw_facing(dx, dz), "pitch_rad": start_stop["pitch_rad"]}
                )
                turn_deg = math.degrees(quaternion.rotation_intrinsic_distance(q_start, q_facing))
                n_turn_steps = compute_segment_frame_count(0.0, turn_deg, walk_step_m, rotation_step_deg)
                start_floor_pos = (
                    start_stop["position"][0],
                    start_stop["position"][1] - eye_height_m,
                    start_stop["position"][2],
                )
                for i in range(1, n_turn_steps + 1):
                    t = i / n_turn_steps
                    q = quaternion.slerp_evaluate(q_start, q_facing, t)
                    frames.append(frame_at(start_floor_pos, q))
                q_walk_start = q_facing

        angular_delta_deg = math.degrees(quaternion.rotation_intrinsic_distance(q_walk_start, q_end))

        n_steps = compute_segment_frame_count(
            linear_delta_m, angular_delta_deg, walk_step_m, rotation_step_deg
        )
        positions = resample_polyline_by_count(polyline, n_steps + 1)

        for i in range(1, n_steps + 1):
            t = i / n_steps
            q = quaternion.slerp_evaluate(q_walk_start, q_end, t)
            frames.append(frame_at(positions[i], q))

        dwell(
            (end_stop["position"][0], end_stop["position"][1] - eye_height_m, end_stop["position"][2]),
            q_end,
        )

    return Trajectory(fps=fps, resolution=resolution, hfov_degrees=hfov_degrees, frames=frames)


def yaw_to_rotation_wxyz(yaw_radians: float) -> tuple[float, float, float, float]:
    """Quaternion (w, x, y, z) for a yaw about +Y; the camera faces (-sin(yaw), 0, -cos(yaw))."""
    half = yaw_radians / 2.0
    return (math.cos(half), 0.0, math.sin(half), 0.0)


def yaw_facing(dx: float, dz: float) -> float:
    """Yaw (radians) so the habitat camera faces direction (dx, 0, dz)."""
    return math.atan2(-dx, -dz)


def make_coverage_trajectory(
    sim,
    waypoint_spacing_m: float = 3.0,
    max_waypoints: int = 150,
    walk_step_m: float = 0.25,
    look_around_steps: int = 8,
    max_frames: int = 5000,
    resolution: tuple[int, int] = (256, 256),
    hfov_degrees: float = 90.0,
    fps: float = 5.0,
    seed: int = 0,
    eye_height_m: float = DEFAULT_EYE_HEIGHT_M,
    regions: list[dict] | None = None,
) -> Trajectory:
    """Simple coverage trajectory (superseded by the coverage planner).

    Grid waypoints on the indoor island, visited in greedy nearest-neighbor order along navmesh
    paths, with a 360-degree pan at each waypoint.

    Args:
        sim: A Simulator with a loaded navmesh.
        waypoint_spacing_m: Waypoint grid spacing.
        max_waypoints: Waypoints kept (random subsample).
        walk_step_m: Arc length between walking frames.
        look_around_steps: Frames per 360-degree pan.
        max_frames: Frame cap; longer trajectories are truncated.
        resolution: (width, height), recorded in the trajectory.
        hfov_degrees: Horizontal FOV, recorded in the trajectory.
        fps: Playback rate, recorded in the trajectory.
        seed: Seed for subsampling and the start point.
        eye_height_m: Camera height above the floor.
        regions: The scene's `region_annotations`, to stay indoors; None/[] for the largest island.

    Returns:
        A Trajectory covering the scene's indoor navigable area.

    Raises:
        RuntimeError: If the scene has no loaded navmesh, or no waypoints could
            be sampled on the target island.
    """
    pf = sim.pathfinder
    if not pf.is_loaded:
        raise RuntimeError("Scene has no loaded navmesh -- cannot plan a route.")

    from indoor_regions import pick_indoor_island, sample_indoor_start_point
    from visibility import sample_indoor_grid_points

    regions = regions or []
    target_island = pick_indoor_island(pf, regions)

    waypoints = sample_indoor_grid_points(
        pf, regions, spacing_m=waypoint_spacing_m, island_index=target_island
    )

    if not waypoints:
        raise RuntimeError(
            f"No indoor waypoints found on target island (index {target_island}, "
            f"area {pf.island_area(target_island):.2f}) at spacing "
            f"{waypoint_spacing_m}m."
        )

    if len(waypoints) > max_waypoints:
        rng = random.Random(seed)
        waypoints = rng.sample(waypoints, max_waypoints)

    # Start the tour in a living space rather than at an arbitrary waypoint.
    start_point = sample_indoor_start_point(
        pf, regions, target_island, rng=random.Random(seed)
    )
    waypoints = [start_point] + [w for w in waypoints if w != start_point]

    order = greedy_nearest_neighbor_tour(waypoints)
    tour = [waypoints[i] for i in order]

    # Concatenate the real navmesh path between each consecutive waypoint pair.
    full_polyline: list[tuple[float, float, float]] = [tour[0]]
    for start, end in zip(tour[:-1], tour[1:]):
        path = _find_path_points(sim, start, end)
        full_polyline.extend(path[1:] if path else [end])

    walked_points = resample_polyline(full_polyline, walk_step_m)

    # Where along the walk each waypoint's pan goes.
    waypoint_indices_in_walk = _nearest_indices(walked_points, tour)

    frames: list[CameraFrame] = []
    look_around_positions = set(waypoint_indices_in_walk)

    for i, pos in enumerate(walked_points):
        if i + 1 < len(walked_points):
            nxt = walked_points[i + 1]
            dx, dz = nxt[0] - pos[0], nxt[2] - pos[2]
        elif i > 0:
            prev = walked_points[i - 1]
            dx, dz = pos[0] - prev[0], pos[2] - prev[2]
        else:
            dx, dz = 0.0, -1.0

        yaw = yaw_facing(dx, dz) if (dx, dz) != (0.0, 0.0) else 0.0
        eye_pos = (pos[0], pos[1] + eye_height_m, pos[2])

        frames.append(
            CameraFrame(position=eye_pos, rotation_wxyz=yaw_to_rotation_wxyz(yaw))
        )

        if i in look_around_positions:
            for step_idx in range(1, look_around_steps):
                pan_yaw = yaw + 2 * math.pi * step_idx / look_around_steps
                frames.append(
                    CameraFrame(
                        position=eye_pos, rotation_wxyz=yaw_to_rotation_wxyz(pan_yaw)
                    )
                )

        if len(frames) >= max_frames:
            break

    if len(frames) > max_frames:
        logger.warning(
            f"Coverage trajectory truncated at --max-frames={max_frames} "
            f"(would have been {len(frames)} frames)."
        )
        frames = frames[:max_frames]

    return Trajectory(
        fps=fps, resolution=resolution, hfov_degrees=hfov_degrees, frames=frames
    )


def _find_path_points(sim, start, end) -> list[tuple[float, float, float]]:
    """Real navmesh-constrained polyline between two points, via ShortestPath."""
    import habitat_sim

    path = habitat_sim.ShortestPath()
    path.requested_start = np.array(start, dtype=np.float32)
    path.requested_end = np.array(end, dtype=np.float32)
    if sim.pathfinder.find_path(path) and len(path.points) > 0:
        return [tuple(float(v) for v in p) for p in path.points]
    return [start, end]


def _nearest_indices(
    haystack: list[tuple[float, float, float]], needles: list[tuple[float, float, float]]
) -> list[int]:
    """For each point in `needles`, the index of its closest point in `haystack`."""
    haystack_arr = np.asarray(haystack, dtype=np.float64)
    indices = []
    for needle in needles:
        dists = np.linalg.norm(haystack_arr - np.asarray(needle), axis=1)
        indices.append(int(np.argmin(dists)))
    return indices


