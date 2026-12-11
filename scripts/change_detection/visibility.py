"""Candidate viewpoints and their object visibility, for coverage planning.

Visibility is rendered, not ray-cast: every object carries a per-instance semantic id
(instance_semantics.py), so one semantic render per viewpoint lists every visible object with
correct occlusion.
"""

from __future__ import annotations

import logging
import math

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import quaternion  # noqa: F401  (registers np.quaternion, needed by AgentState.rotation)

from indoor_regions import is_indoor, pick_indoor_island
from instance_semantics import INSTANCE_ID_OFFSET, build_empty_objects_original_scene

logger = logging.getLogger(__name__)

DEFAULT_EYE_HEIGHT_M = 1.5
DEFAULT_PITCH_DEGREES = (-20.0, 0.0, 20.0)
DEFAULT_MIN_VISIBLE_PIXELS = 50


@dataclass
class CandidateViewpoint:
    index: int
    position: tuple[float, float, float]  # at eye height, for rendering
    # Navmesh point the candidate was built from, for routing. Snapping `position` instead
    # often lands on another floor or room.
    floor_position: tuple[float, float, float]
    yaw_rad: float
    pitch_rad: float


def look_direction(yaw_rad: float, pitch_rad: float) -> tuple[float, float, float]:
    """Unit look vector; yaw 0 looks down -Z, positive pitch looks up."""
    return (
        -math.sin(yaw_rad) * math.cos(pitch_rad),
        math.sin(pitch_rad),
        -math.cos(yaw_rad) * math.cos(pitch_rad),
    )


def yaw_pitch_to_rotation_wxyz(
    yaw_rad: float, pitch_rad: float
) -> tuple[float, float, float, float]:
    """Quaternion (w, x, y, z) = q_yaw * q_pitch; rotates (0, 0, -1) onto `look_direction`."""
    half_yaw = yaw_rad / 2.0
    half_pitch = pitch_rad / 2.0
    cy, sy = math.cos(half_yaw), math.sin(half_yaw)
    cp, sp = math.cos(half_pitch), math.sin(half_pitch)
    return (cy * cp, cy * sp, sy * cp, -sy * sp)


def yaw_pitch_grid(
    yaw_count: int = 8, pitch_degrees: tuple[float, ...] = DEFAULT_PITCH_DEGREES
) -> list[tuple[float, float]]:
    """All (yaw_rad, pitch_rad) pairs: `yaw_count` even yaws times `pitch_degrees`."""
    yaws = [2 * math.pi * i / yaw_count for i in range(yaw_count)]
    pitches = [math.radians(p) for p in pitch_degrees]
    return [(yaw, pitch) for yaw in yaws for pitch in pitches]


DEFAULT_MIN_CLEARANCE_M = 0.3
DEFAULT_JITTER_SAMPLES = 8
DEFAULT_PUSH_AWAY_ATTEMPTS = 4
DEFAULT_HEIGHT_BAND_SIZE_M = 0.2


def island_height_bands(
    pf, island_index: int, height_band_size: float = DEFAULT_HEIGHT_BAND_SIZE_M
) -> list[float]:
    """Floor heights (world y, banded) of an island, from its navmesh vertices.

    Navmesh queries only search a few meters vertically, so split-level islands must be queried
    at each of their floor heights.
    """
    vertices = pf.build_navmesh_vertices(island_index=island_index)
    ys = np.array([v[1] for v in vertices], dtype=np.float64)
    return sorted({round(float(y) / height_band_size) * height_band_size for y in ys})


def _snap_candidate(pf, x: float, y: float, z: float, island_index: int, regions: list[dict]):
    """Snap (x, y, z) onto the island; return (point, clearance), or None if off-island or outdoor.

    Clearance is the distance to the navmesh boundary, which already includes the agent radius.
    """
    snapped = pf.snap_point(np.array([x, y, z], dtype=np.float32), island_index=island_index)
    if snapped is None or np.any(np.isnan(snapped)):
        return None
    if not (pf.is_navigable(snapped) and pf.get_island(snapped) == island_index):
        return None
    point = tuple(float(v) for v in snapped)
    if not is_indoor(point, regions):
        return None
    clearance = float(pf.distance_to_closest_obstacle(np.array(point, dtype=np.float32)))
    return point, clearance


def sample_indoor_grid_points(
    pf,
    regions: list[dict],
    spacing_m: float = 3.0,
    island_index: int | None = None,
    min_clearance_m: float = DEFAULT_MIN_CLEARANCE_M,
    jitter_samples: int = DEFAULT_JITTER_SAMPLES,
    push_away_attempts: int = DEFAULT_PUSH_AWAY_ATTEMPTS,
    height_band_size: float = DEFAULT_HEIGHT_BAND_SIZE_M,
    rng: np.random.Generator | int | None = None,
) -> list[tuple[float, float, float]]:
    """Grid-sample indoor navigable points on an island, kept away from walls and furniture.

    Per grid cell and floor height: snap the corner plus random offsets and keep the point with
    the most clearance; if it is still below `min_clearance_m`, push it away from the nearest
    obstacle and re-snap. Narrow cells keep their best point rather than being dropped.

    Args:
        pf: A loaded habitat_sim PathFinder.
        regions: The scene's `region_annotations`; [] disables indoor filtering.
        spacing_m: Grid spacing.
        island_index: Island to sample on; None picks it with `pick_indoor_island`.
        min_clearance_m: Target clearance (not a hard limit).
        jitter_samples: Offsets tried per cell, including the corner.
        push_away_attempts: Push-and-resnap iterations.
        height_band_size: See `island_height_bands`.
        rng: Seed or Generator for the offsets; None for fresh entropy.

    Returns:
        Sorted points, at most one per (cell, floor height).

    Raises:
        RuntimeError: If the pathfinder has no loaded navmesh.
    """
    if not pf.is_loaded:
        raise RuntimeError("Scene has no loaded navmesh -- cannot sample points.")

    if island_index is None:
        island_index = pick_indoor_island(pf, regions)

    rng = np.random.default_rng(rng)

    lo, hi = pf.get_bounds()
    xs = np.arange(lo[0], hi[0], spacing_m)
    zs = np.arange(lo[2], hi[2], spacing_m)
    query_heights = island_height_bands(pf, island_index, height_band_size)

    points = set()
    half = spacing_m / 2.0
    for x in xs:
        for z in zs:
            offsets = [(0.0, 0.0)] + [
                (rng.uniform(-half, half), rng.uniform(-half, half))
                for _ in range(max(0, jitter_samples - 1))
            ]

            for query_y in query_heights:
                best_point = None
                best_clearance = -1.0
                for dx, dz in offsets:
                    result = _snap_candidate(pf, x + dx, query_y, z + dz, island_index, regions)
                    if result is None:
                        continue
                    point, clearance = result
                    if clearance > best_clearance:
                        best_point, best_clearance = point, clearance

                if best_point is None:
                    continue  # no offset at this band snapped onto the island

                # Push away from the nearest obstacle while too close, keeping the best point.
                attempt_point = best_point
                for _ in range(push_away_attempts):
                    if best_clearance >= min_clearance_m:
                        break
                    hit = pf.closest_obstacle_surface_point(
                        np.array(attempt_point, dtype=np.float32)
                    )
                    if hit is None or math.isinf(hit.hit_dist):
                        break  # no obstacle found within max_search_radius
                    normal = np.array(
                        [hit.hit_normal[0], hit.hit_normal[1], hit.hit_normal[2]],
                        dtype=np.float64,
                    )
                    normal_xz = np.array([normal[0], normal[2]])
                    norm = np.linalg.norm(normal_xz)
                    if norm < 1e-6:
                        break  # normal has no horizontal component to push along
                    normal_xz /= norm
                    push_m = min_clearance_m - best_clearance
                    nudged_x = attempt_point[0] + normal_xz[0] * push_m
                    nudged_z = attempt_point[2] + normal_xz[1] * push_m
                    result = _snap_candidate(
                        pf, nudged_x, query_y, nudged_z, island_index, regions
                    )
                    if result is None:
                        break
                    point, clearance = result
                    attempt_point = point
                    if clearance > best_clearance:
                        best_point, best_clearance = point, clearance

                points.add(best_point)

    # Sorted for a reproducible candidate order (set order is not guaranteed).
    return sorted(points)


def generate_candidate_viewpoints(
    pf,
    regions: list[dict],
    spacing_m: float = 3.0,
    yaw_count: int = 8,
    pitch_degrees: tuple[float, ...] = DEFAULT_PITCH_DEGREES,
    eye_height_m: float = DEFAULT_EYE_HEIGHT_M,
    island_index: int | None = None,
    min_clearance_m: float = DEFAULT_MIN_CLEARANCE_M,
    jitter_samples: int = DEFAULT_JITTER_SAMPLES,
    push_away_attempts: int = DEFAULT_PUSH_AWAY_ATTEMPTS,
    height_band_size: float = DEFAULT_HEIGHT_BAND_SIZE_M,
    rng: np.random.Generator | int | None = None,
) -> list[CandidateViewpoint]:
    """Candidate viewpoints: indoor grid points times (yaw, pitch) orientations.

    Args:
        pf: A loaded habitat_sim PathFinder.
        regions: The scene's `region_annotations`.
        spacing_m: Grid spacing.
        yaw_count: Yaws per grid point.
        pitch_degrees: Pitches per grid point.
        eye_height_m: Camera height above the floor.
        island_index: Island to sample on; None picks it with `pick_indoor_island`.
        min_clearance_m, jitter_samples, push_away_attempts, height_band_size, rng: See
            `sample_indoor_grid_points`.

    Returns:
        Sequentially indexed candidates.

    Raises:
        RuntimeError: If the pathfinder has no loaded navmesh.
    """
    grid_points = sample_indoor_grid_points(
        pf,
        regions,
        spacing_m,
        island_index,
        min_clearance_m=min_clearance_m,
        jitter_samples=jitter_samples,
        push_away_attempts=push_away_attempts,
        height_band_size=height_band_size,
        rng=rng,
    )
    orientations = yaw_pitch_grid(yaw_count, pitch_degrees)

    candidates = []
    index = 0
    for x, y, z in grid_points:
        floor_point = (x, y, z)
        eye_point = (x, y + eye_height_m, z)
        for yaw_rad, pitch_rad in orientations:
            candidates.append(
                CandidateViewpoint(
                    index=index,
                    position=eye_point,
                    floor_position=floor_point,
                    yaw_rad=yaw_rad,
                    pitch_rad=pitch_rad,
                )
            )
            index += 1

    return candidates


def build_visibility_sim(
    data_root: Path,
    scene_id: str,
    resolution: tuple[int, int] = (256, 256),
    hfov_degrees: float = 90.0,
    cache_dir: Path | None = None,
):
    """Simulator of the original scene with per-instance semantic ids, for visibility tests.

    The scene loads with no objects, every object is added back at runtime, and the navmesh is
    then recomputed; otherwise doors are missing and indoor and outdoor islands merge.

    Args:
        data_root: HSSD data root.
        scene_id: Original scene id (not a state handle).
        resolution: (width, height) of the sensors.
        hfov_degrees: Horizontal FOV.
        cache_dir: Empty-objects scene cache; defaults to `scenes-cd-empty-objects/`.
    """
    import habitat_sim
    from habitat_sim.utils.settings import default_sim_settings, make_cfg

    from instance_semantics import add_instance_semantic_objects
    from scene_targets import extract_scene_targets, load_original_scene_json

    cache_dir = cache_dir or (data_root / "scenes-cd-empty-objects")
    empty_scene_path = build_empty_objects_original_scene(data_root, scene_id, cache_dir)

    settings = default_sim_settings.copy()
    settings["scene_dataset_config_file"] = str(
        data_root / "hssd-hab.scene_dataset_config.json"
    )
    settings["scene"] = str(empty_scene_path)
    settings["width"] = resolution[0]
    settings["height"] = resolution[1]
    settings["hfov"] = hfov_degrees
    settings["color_sensor"] = True
    settings["semantic_sensor"] = True
    settings["sensor_height"] = 0.0
    settings["default_agent_navmesh"] = True
    settings["navmesh_include_static_objects"] = True

    cfg = make_cfg(settings)
    sim = habitat_sim.Simulator(cfg)

    scene_json = load_original_scene_json(data_root, scene_id)
    targets = extract_scene_targets(scene_json)  # no opening filter: full occluder set
    meta_entries = [{"stable_id": t.stable_id} for t in targets]
    add_instance_semantic_objects(sim, scene_json["object_instances"], meta_entries)

    from navmesh_config import recompute_pipeline_navmesh

    recompute_pipeline_navmesh(sim)

    return sim


def decode_visible_stable_ids(
    semantic_image: np.ndarray, min_pixels: int = DEFAULT_MIN_VISIBLE_PIXELS
) -> dict[int, int]:
    """`{stable_id: pixel_count}` of objects covering at least `min_pixels` in a semantic frame."""
    ids, counts = np.unique(semantic_image, return_counts=True)
    visible = {}
    for instance_id, count in zip(ids, counts):
        if instance_id < INSTANCE_ID_OFFSET:
            continue
        if count < min_pixels:
            continue
        visible[int(instance_id) - INSTANCE_ID_OFFSET] = int(count)
    return visible


def compute_visibility_matrix(
    sim,
    candidates: list[CandidateViewpoint],
    target_stable_ids: list[int],
    min_pixels: int = DEFAULT_MIN_VISIBLE_PIXELS,
) -> tuple[np.ndarray, list[int]]:
    """Viewpoint-by-target visibility, one semantic render per candidate.

    Args:
        sim: A sim from `build_visibility_sim`.
        candidates: Candidate viewpoints.
        target_stable_ids: Objects to test (doors/windows still occlude but are not targets).
        min_pixels: See `decode_visible_stable_ids`.

    Returns:
        (matrix, unobservable_stable_ids): bool (num_candidates, num_targets), and the targets no
        candidate sees.
    """
    import habitat_sim

    stable_id_to_column = {sid: j for j, sid in enumerate(target_stable_ids)}
    matrix = np.zeros((len(candidates), len(target_stable_ids)), dtype=bool)

    agent = sim.get_agent(0)
    for i, c in enumerate(candidates):
        state = habitat_sim.AgentState()
        state.position = np.array(c.position, dtype=np.float32)
        w, x, y, z = yaw_pitch_to_rotation_wxyz(c.yaw_rad, c.pitch_rad)
        state.rotation = np.quaternion(w, x, y, z)
        agent.set_state(state)

        obs = sim.get_sensor_observations()
        visible = decode_visible_stable_ids(obs["semantic_sensor"], min_pixels)
        for stable_id in visible:
            j = stable_id_to_column.get(stable_id)
            if j is not None:
                matrix[i, j] = True

    unobservable_stable_ids = [
        sid for j, sid in enumerate(target_stable_ids) if not matrix[:, j].any()
    ]
    if unobservable_stable_ids:
        logger.warning(
            f"{len(unobservable_stable_ids)}/{len(target_stable_ids)} targets "
            f"are unobservable from every candidate viewpoint: "
            f"{unobservable_stable_ids}"
        )

    return matrix, unobservable_stable_ids


def compute_indoor_topdown_grid(
    pf,
    island_index: int,
    height: float,
    meters_per_pixel: float = 0.05,
    eps: float = 0.5,
) -> np.ndarray:
    """Top-down bool grid of `island_index` at one height slice (`get_topdown_island_view`).

    Warns when the grid area differs from the island area by over 25% (split-level island);
    see `compute_indoor_topdown_grid_multi`.
    """
    island_view = pf.get_topdown_island_view(meters_per_pixel, height, eps)
    mask = island_view == island_index

    cell_area = meters_per_pixel * meters_per_pixel
    grid_area = float(mask.sum()) * cell_area
    true_area = pf.island_area(island_index)
    if true_area > 0 and abs(grid_area - true_area) / true_area > 0.25:
        logger.warning(
            f"Indoor topdown grid area ({grid_area:.1f}) diverges from "
            f"island_area ({true_area:.1f}) by more than 25% at height="
            f"{height:.2f} -- island {island_index} may be split-level and "
            "need more than one height slice."
        )

    return mask


def compute_indoor_topdown_grid_multi(
    pf,
    island_index: int,
    meters_per_pixel: float = 0.05,
    eps: float = 0.3,
    height_band_size: float = 0.2,
) -> np.ndarray:
    """Top-down bool grid of `island_index`, unioned over all its floor heights.

    A single slice misses much of a split-level island (41% of the area on scene 102343992).
    """
    heights = island_height_bands(pf, island_index, height_band_size)

    mask = None
    for height in heights:
        island_view = pf.get_topdown_island_view(meters_per_pixel, height, eps)
        slice_mask = island_view == island_index
        mask = slice_mask if mask is None else (mask | slice_mask)

    if mask is None:
        mask = np.zeros((0, 0), dtype=bool)

    cell_area = meters_per_pixel * meters_per_pixel
    grid_area = float(mask.sum()) * cell_area
    true_area = pf.island_area(island_index)
    if true_area > 0 and abs(grid_area - true_area) / true_area > 0.25:
        logger.warning(
            f"Multi-slice indoor topdown grid area ({grid_area:.1f}) still "
            f"diverges from island_area ({true_area:.1f}) by more than 25% "
            f"across {len(heights)} height band(s) -- island {island_index} "
            "may need finer height_band_size or larger eps."
        )

    return mask
