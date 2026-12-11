"""Top-k frame matches between two trajectories of a scene (`view_match_*.npz`).

Trajectories of different visits differ, so for each frame of one we store the frames of the
other that see the same floor area. Each frame's footprint is its fog-of-war reveal on the
original scene's floor grid; overlap per frame pair:
    coverage = |a & b| / |a|,   iou = |a & b| / |a | b|
The default ranking blends coverage with pose similarity. Footprints are sparse rows, so all
pairs are scored with one sparse matmul.
"""

from __future__ import annotations

import logging

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import quaternion  # noqa: F401  (registers np.quaternion, needed below)

logger = logging.getLogger(__name__)

DEFAULT_K = 5
DEFAULT_METERS_PER_PIXEL = 0.05
DEFAULT_MAX_LINE_LEN_PX = 200.0  # ~10m at 0.05 m/px -- see module docstring

# Default idx_i_to_j/idx_j_to_i blend (see compute_view_match): weight on the
# frustum-overlap (coverage) term vs. the pose-similarity term.
DEFAULT_COMBINE_ALPHA = 0.7
# Pose-similarity falloff scales (see pose_similarity_matrix) -- how quickly
# similarity decays with position distance / yaw difference.
DEFAULT_POSE_DIST_SCALE_M = 2.0
DEFAULT_POSE_ANGLE_SCALE_DEG = 60.0


def frame_yaw_rad(frame) -> float:
    """Yaw of a `CameraFrame`, from its rotated forward vector (works for any quaternion)."""
    from trajectories import yaw_facing

    w, x, y, z = frame.rotation_wxyz
    q = np.quaternion(w, x, y, z)
    fwd = quaternion.rotate_vectors(q, np.array([0.0, 0.0, -1.0]))
    return yaw_facing(float(fwd[0]), float(fwd[2]))


def frame_positions_and_yaws(trajectory) -> tuple[np.ndarray, np.ndarray]:
    """`(positions (n, 3), yaws (n,))` of a trajectory's frames, float32."""
    positions = np.array(
        [frame.position for frame in trajectory.frames], dtype=np.float32
    ).reshape(-1, 3)
    yaws = np.array(
        [frame_yaw_rad(frame) for frame in trajectory.frames], dtype=np.float32
    )
    return positions, yaws


def pose_similarity_matrix(
    positions_i: np.ndarray,
    yaws_i: np.ndarray,
    positions_j: np.ndarray,
    yaws_j: np.ndarray,
    dist_scale_m: float,
    angle_scale_rad: float,
) -> np.ndarray:
    """`(n_i, n_j)` pose similarity in (0, 1]: Gaussian falloff in distance and yaw difference.

    Always positive, so it still ranks frames whose footprint overlap is zero everywhere.

    Args:
        positions_i, positions_j: `(n, 3)` world positions.
        yaws_i, yaws_j: `(n,)` yaws in radians.
        dist_scale_m: Distance falloff scale.
        angle_scale_rad: Yaw falloff scale.
    """
    delta = positions_i[:, None, :] - positions_j[None, :, :]
    dist = np.linalg.norm(delta, axis=-1)

    ang_delta = yaws_i[:, None] - yaws_j[None, :]
    # Wrap to [0, pi] -- yaw difference has no sign relevance here, just
    # "how far apart are these two facing directions."
    ang = np.abs(np.arctan2(np.sin(ang_delta), np.cos(ang_delta)))

    return np.exp(-dist / dist_scale_m) * np.exp(-ang / angle_scale_rad)


def compute_frame_footprints(
    trajectory,
    indoor_grid: np.ndarray,
    lo_xz: tuple[float, float],
    meters_per_pixel: float = DEFAULT_METERS_PER_PIXEL,
    max_line_len_px: float = DEFAULT_MAX_LINE_LEN_PX,
    hfov_degrees: float | None = None,
):
    """Each frame's fog-of-war footprint, as one sparse binary row.

    Args:
        trajectory: A `trajectories.Trajectory`.
        indoor_grid: Indoor floor grid; use the same grid for every trajectory being matched.
        lo_xz: `(lo_x, lo_z)` from `pf.get_bounds()`.
        meters_per_pixel: Resolution of `indoor_grid`.
        max_line_len_px: Ray length in pixels (also sets the ray density); the default (~10 m) is
            longer than habitat's 5 m because HSSD rooms often are.
        hfov_degrees: Reveal FOV; None uses the trajectory's own.

    Returns:
        csr_matrix `(num_frames, indoor_grid.size)` of uint8, rows flattened as `row * width + col`.
    """
    from coverage_debug import world_xz_to_pixel
    from coverage_planner import yaw_to_fog_angle
    from habitat.utils.visualizations.fog_of_war import reveal_fog_of_war

    if hfov_degrees is None:
        hfov_degrees = trajectory.hfov_degrees

    grid_u8 = indoor_grid.astype(np.uint8)
    zero_mask = np.zeros_like(grid_u8)
    n_cells = indoor_grid.size

    indptr = [0]
    indices_parts: list[np.ndarray] = []
    for frame in trajectory.frames:
        row, col = world_xz_to_pixel(frame.position[0], frame.position[2], lo_xz, meters_per_pixel)
        point = np.array([row, col], dtype=np.int64)
        angle = yaw_to_fog_angle(frame_yaw_rad(frame))
        revealed = reveal_fog_of_war(
            grid_u8, zero_mask, point, angle, fov=hfov_degrees, max_line_len=max_line_len_px
        )
        nz = np.flatnonzero(revealed)
        indices_parts.append(nz)
        indptr.append(indptr[-1] + len(nz))

    indices = (
        np.concatenate(indices_parts) if indices_parts else np.array([], dtype=np.int64)
    )
    data = np.ones(len(indices), dtype=np.uint8)

    from scipy import sparse

    return sparse.csr_matrix(
        (data, indices, np.array(indptr)), shape=(len(trajectory.frames), n_cells)
    )


def _topk_per_row(scores: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Top-`k` (index, score) per row, descending; padded with (-1, 0.0) past the column count."""
    n, m = scores.shape
    k_eff = min(k, m)

    if k_eff == 0:
        return (
            np.full((n, k), -1, dtype=np.int32),
            np.zeros((n, k), dtype=np.float32),
        )

    part = np.argpartition(-scores, kth=k_eff - 1, axis=1)[:, :k_eff]
    row_idx = np.arange(n)[:, None]
    part_scores = scores[row_idx, part]
    order = np.argsort(-part_scores, axis=1, kind="stable")
    idx_sorted = part[row_idx, order].astype(np.int32)
    score_sorted = part_scores[row_idx, order].astype(np.float32)

    if k_eff < k:
        pad_idx = np.full((n, k - k_eff), -1, dtype=np.int32)
        pad_score = np.zeros((n, k - k_eff), dtype=np.float32)
        idx_sorted = np.concatenate([idx_sorted, pad_idx], axis=1)
        score_sorted = np.concatenate([score_sorted, pad_score], axis=1)

    return idx_sorted, score_sorted


@dataclass
class ViewMatchCache:
    """Top-k frame matches between two trajectories, both directions.

    Arrays are `(n_query_frames, k)`, best match first. `idx_i_to_j` / `idx_j_to_i` hold the
    default combined ranking (coverage blended with pose similarity), defined for every frame.
    The `_coverage` / `_iou` arrays are frustum-only and padded with (-1, 0.0) when a query frame
    has an empty footprint or the other trajectory has fewer than `k` frames.
    """

    scene_id: str
    plan_name: str
    traj_i: int
    traj_j: int
    k: int
    meters_per_pixel: float
    max_line_len_px: float
    combine_alpha: float
    pose_dist_scale_m: float
    pose_angle_scale_deg: float
    n_frames_i: int
    n_frames_j: int
    area_i: np.ndarray  # (n_frames_i,) float32 -- |footprint| per frame of trajectory i
    area_j: np.ndarray  # (n_frames_j,) float32
    # Query = trajectory i, reference = trajectory j:
    idx_i_to_j_coverage: np.ndarray
    score_i_to_j_coverage: np.ndarray
    idx_i_to_j_iou: np.ndarray
    score_i_to_j_iou: np.ndarray
    idx_i_to_j: np.ndarray  # combined coverage+pose -- see class docstring
    score_i_to_j: np.ndarray
    # Query = trajectory j, reference = trajectory i:
    idx_j_to_i_coverage: np.ndarray
    score_j_to_i_coverage: np.ndarray
    idx_j_to_i_iou: np.ndarray
    score_j_to_i_iou: np.ndarray
    idx_j_to_i: np.ndarray
    score_j_to_i: np.ndarray

    _ARRAY_FIELDS = (
        "area_i",
        "area_j",
        "idx_i_to_j_coverage",
        "score_i_to_j_coverage",
        "idx_i_to_j_iou",
        "score_i_to_j_iou",
        "idx_i_to_j",
        "score_i_to_j",
        "idx_j_to_i_coverage",
        "score_j_to_i_coverage",
        "idx_j_to_i_iou",
        "score_j_to_i_iou",
        "idx_j_to_i",
        "score_j_to_i",
    )
    _SCALAR_FIELDS = (
        "scene_id",
        "plan_name",
        "traj_i",
        "traj_j",
        "k",
        "meters_per_pixel",
        "max_line_len_px",
        "combine_alpha",
        "pose_dist_scale_m",
        "pose_angle_scale_deg",
        "n_frames_i",
        "n_frames_j",
    )

    def save(self, path: Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        payload = {name: getattr(self, name) for name in self._ARRAY_FIELDS}
        payload.update({name: np.asarray(getattr(self, name)) for name in self._SCALAR_FIELDS})
        np.savez_compressed(path, **payload)

    @classmethod
    def load(cls, path: Path) -> "ViewMatchCache":
        with np.load(path) as data:
            kwargs = {name: data[name][()] for name in cls._SCALAR_FIELDS}
            kwargs["scene_id"] = str(kwargs["scene_id"])
            kwargs["plan_name"] = str(kwargs["plan_name"])
            kwargs["traj_i"] = int(kwargs["traj_i"])
            kwargs["traj_j"] = int(kwargs["traj_j"])
            kwargs["k"] = int(kwargs["k"])
            kwargs["meters_per_pixel"] = float(kwargs["meters_per_pixel"])
            kwargs["max_line_len_px"] = float(kwargs["max_line_len_px"])
            kwargs["combine_alpha"] = float(kwargs["combine_alpha"])
            kwargs["pose_dist_scale_m"] = float(kwargs["pose_dist_scale_m"])
            kwargs["pose_angle_scale_deg"] = float(kwargs["pose_angle_scale_deg"])
            kwargs["n_frames_i"] = int(kwargs["n_frames_i"])
            kwargs["n_frames_j"] = int(kwargs["n_frames_j"])
            for name in cls._ARRAY_FIELDS:
                kwargs[name] = data[name]
        return cls(**kwargs)

    def top_matches(
        self, query_frame_index: int, direction: str, metric: str
    ) -> list[tuple[int, float]]:
        """Ranked `[(reference_frame_index, score), ...]` for one query frame.

        Args:
            direction: `"i_to_j"` or `"j_to_i"`.
            metric: `"combined"` (default ranking), `"coverage"` or `"iou"`.
        """
        if direction not in ("i_to_j", "j_to_i"):
            raise ValueError(f"direction must be 'i_to_j' or 'j_to_i', got {direction!r}")
        if metric not in ("coverage", "iou", "combined"):
            raise ValueError(f"metric must be 'coverage', 'iou', or 'combined', got {metric!r}")

        # The combined ranking is stored unsuffixed (idx_i_to_j) as the default.
        suffix = "" if metric == "combined" else f"_{metric}"
        idx = getattr(self, f"idx_{direction}{suffix}")[query_frame_index]
        score = getattr(self, f"score_{direction}{suffix}")[query_frame_index]
        return [(int(i), float(s)) for i, s in zip(idx, score) if i >= 0]


def compute_view_match(
    footprints_i,
    footprints_j,
    positions_i: np.ndarray,
    yaws_i: np.ndarray,
    positions_j: np.ndarray,
    yaws_j: np.ndarray,
    scene_id: str,
    plan_name: str,
    traj_i: int,
    traj_j: int,
    k: int = DEFAULT_K,
    meters_per_pixel: float = DEFAULT_METERS_PER_PIXEL,
    max_line_len_px: float = DEFAULT_MAX_LINE_LEN_PX,
    combine_alpha: float = DEFAULT_COMBINE_ALPHA,
    pose_dist_scale_m: float = DEFAULT_POSE_DIST_SCALE_M,
    pose_angle_scale_deg: float = DEFAULT_POSE_ANGLE_SCALE_DEG,
) -> ViewMatchCache:
    """Score all frame pairs of two trajectories and keep the top-k per direction and metric.

    Args:
        footprints_i, footprints_j: `compute_frame_footprints` outputs (same grid).
        positions_i, yaws_i, positions_j, yaws_j: `frame_positions_and_yaws` outputs.
        scene_id, plan_name, traj_i, traj_j: Stored in the cache.
        k, meters_per_pixel, max_line_len_px: Stored in the cache.
        combine_alpha: Combined score = alpha * coverage + (1 - alpha) * pose similarity.
        pose_dist_scale_m, pose_angle_scale_deg: See `pose_similarity_matrix`.
    """
    # Footprints are uint8; compute in float32 so counts above 255 do not wrap.
    fi = footprints_i.astype(np.float32)
    fj = footprints_j.astype(np.float32)
    intersections = np.asarray((fi @ fj.T).todense(), dtype=np.float32)
    area_i = np.asarray(fi.sum(axis=1), dtype=np.float32).reshape(-1)
    area_j = np.asarray(fj.sum(axis=1), dtype=np.float32).reshape(-1)

    union = area_i[:, None] + area_j[None, :] - intersections

    coverage_i_to_j = np.divide(
        intersections, area_i[:, None], out=np.zeros_like(intersections), where=area_i[:, None] > 0
    )
    coverage_j_to_i = np.divide(
        intersections.T, area_j[:, None], out=np.zeros_like(intersections.T), where=area_j[:, None] > 0
    )
    iou = np.divide(intersections, union, out=np.zeros_like(intersections), where=union > 0)

    idx_i_to_j_cov, score_i_to_j_cov = _topk_per_row(coverage_i_to_j, k)
    idx_i_to_j_iou, score_i_to_j_iou = _topk_per_row(iou, k)
    idx_j_to_i_cov, score_j_to_i_cov = _topk_per_row(coverage_j_to_i, k)
    idx_j_to_i_iou, score_j_to_i_iou = _topk_per_row(iou.T, k)

    # Frames with an empty footprint get (-1, 0.0) in the coverage/iou diagnostics.
    for idx_arr, score_arr, zero_area_mask in (
        (idx_i_to_j_cov, score_i_to_j_cov, area_i == 0),
        (idx_i_to_j_iou, score_i_to_j_iou, area_i == 0),
        (idx_j_to_i_cov, score_j_to_i_cov, area_j == 0),
        (idx_j_to_i_iou, score_j_to_i_iou, area_j == 0),
    ):
        idx_arr[zero_area_mask] = -1
        score_arr[zero_area_mask] = 0.0

    # Combined ranking; with zero coverage everywhere it falls back to pose similarity.
    pose_angle_scale_rad = np.radians(pose_angle_scale_deg)
    pose_i_to_j = pose_similarity_matrix(
        positions_i, yaws_i, positions_j, yaws_j, pose_dist_scale_m, pose_angle_scale_rad
    )
    combined_i_to_j = combine_alpha * coverage_i_to_j + (1.0 - combine_alpha) * pose_i_to_j
    combined_j_to_i = combine_alpha * coverage_j_to_i + (1.0 - combine_alpha) * pose_i_to_j.T

    idx_i_to_j, score_i_to_j = _topk_per_row(combined_i_to_j, k)
    idx_j_to_i, score_j_to_i = _topk_per_row(combined_j_to_i, k)

    return ViewMatchCache(
        scene_id=scene_id,
        plan_name=plan_name,
        traj_i=traj_i,
        traj_j=traj_j,
        k=k,
        meters_per_pixel=meters_per_pixel,
        max_line_len_px=max_line_len_px,
        combine_alpha=combine_alpha,
        pose_dist_scale_m=pose_dist_scale_m,
        pose_angle_scale_deg=pose_angle_scale_deg,
        n_frames_i=footprints_i.shape[0],
        n_frames_j=footprints_j.shape[0],
        area_i=area_i,
        area_j=area_j,
        idx_i_to_j_coverage=idx_i_to_j_cov,
        score_i_to_j_coverage=score_i_to_j_cov,
        idx_i_to_j_iou=idx_i_to_j_iou,
        score_i_to_j_iou=score_i_to_j_iou,
        idx_i_to_j=idx_i_to_j,
        score_i_to_j=score_i_to_j,
        idx_j_to_i_coverage=idx_j_to_i_cov,
        score_j_to_i_coverage=score_j_to_i_cov,
        idx_j_to_i_iou=idx_j_to_i_iou,
        score_j_to_i_iou=score_j_to_i_iou,
        idx_j_to_i=idx_j_to_i,
        score_j_to_i=score_j_to_i,
    )


def view_match_cache_name(plan_name: str, i: int, j: int) -> str:
    """Cache file name for trajectory pair (i, j)."""
    lo, hi = (i, j) if i <= j else (j, i)
    return f"view_match_{plan_name}_{lo:02d}{hi:02d}.npz"


def build_view_match_caches_for_scene(
    data_root: Path,
    scene_id: str,
    config: dict,
    overwrite: bool = False,
    seed: int | None = 0,
) -> None:
    """Build the view-match cache for every pair of a scene's trajectories (skips existing ones).

    The visibility sim, floor grid and each trajectory's footprints are computed once per scene.

    Args:
        data_root: HSSD data root.
        scene_id: Original scene id.
        config: Resolved pipeline config (`plan_name`, `camera`, `view_match`).
        overwrite: Rebuild existing caches.
        seed: Seed for the island choice, which the floor grid depends on; None is unseeded.
    """
    from render_all_hssd_states import discover_trajectories
    from trajectories import Trajectory

    meta_dir = data_root / "scenes-cd-meta" / scene_id
    plan_name = config["plan_name"]
    trajectory_paths = discover_trajectories(meta_dir, plan_name)
    if len(trajectory_paths) < 2:
        logger.warning(
            f"Scene {scene_id}: only {len(trajectory_paths)} trajectory(ies) on disk -- "
            "need at least 2 to build a view-match cache, skipping."
        )
        return

    vm_cfg = config["view_match"]
    k = vm_cfg["k"]
    meters_per_pixel = vm_cfg["meters_per_pixel"]
    max_line_len_px = vm_cfg["max_line_len_px"]
    combine_alpha = vm_cfg.get("combine_alpha", DEFAULT_COMBINE_ALPHA)
    pose_dist_scale_m = vm_cfg.get("pose_dist_scale_m", DEFAULT_POSE_DIST_SCALE_M)
    pose_angle_scale_deg = vm_cfg.get("pose_angle_scale_deg", DEFAULT_POSE_ANGLE_SCALE_DEG)

    pair_indices = [
        (i, j) for i in range(len(trajectory_paths)) for j in range(i + 1, len(trajectory_paths))
    ]
    pending_pairs = [
        (i, j)
        for i, j in pair_indices
        if overwrite or not (meta_dir / view_match_cache_name(plan_name, i, j)).exists()
    ]
    if not pending_pairs:
        logger.info(f"Scene {scene_id}: all view-match caches already present, skipping.")
        return

    from indoor_regions import load_regions, pick_indoor_island
    from visibility import build_visibility_sim, compute_indoor_topdown_grid_multi

    cam = config["camera"]
    sim = build_visibility_sim(
        data_root,
        scene_id,
        resolution=tuple(cam["planning_resolution"]),
        hfov_degrees=cam["hfov_degrees"],
    )
    try:
        pf = sim.pathfinder
        regions = load_regions(data_root, scene_id)
        island = pick_indoor_island(pf, regions, rng=seed)
        indoor_grid = compute_indoor_topdown_grid_multi(
            pf, island, meters_per_pixel=meters_per_pixel
        )
        lo, _hi = pf.get_bounds()
        lo_xz = (float(lo[0]), float(lo[2]))

        # Only compute footprints for trajectories actually needed by a
        # pending pair, once each, even if that's fewer than all on disk.
        needed = sorted({idx for pair in pending_pairs for idx in pair})
        footprints = {}
        poses = {}
        for idx in needed:
            trajectory = Trajectory.load(trajectory_paths[idx])
            footprints[idx] = compute_frame_footprints(
                trajectory,
                indoor_grid,
                lo_xz,
                meters_per_pixel=meters_per_pixel,
                max_line_len_px=max_line_len_px,
            )
            poses[idx] = frame_positions_and_yaws(trajectory)
            logger.info(
                f"Scene {scene_id} traj {idx:02d}: computed footprints for "
                f"{len(trajectory.frames)} frames."
            )
    finally:
        sim.close()

    for i, j in pending_pairs:
        positions_i, yaws_i = poses[i]
        positions_j, yaws_j = poses[j]
        cache = compute_view_match(
            footprints[i],
            footprints[j],
            positions_i,
            yaws_i,
            positions_j,
            yaws_j,
            scene_id=scene_id,
            plan_name=plan_name,
            traj_i=i,
            traj_j=j,
            k=k,
            meters_per_pixel=meters_per_pixel,
            max_line_len_px=max_line_len_px,
            combine_alpha=combine_alpha,
            pose_dist_scale_m=pose_dist_scale_m,
            pose_angle_scale_deg=pose_angle_scale_deg,
        )
        cache_path = meta_dir / view_match_cache_name(plan_name, i, j)
        cache.save(cache_path)
        logger.info(f"Scene {scene_id}: wrote view-match cache -> {cache_path}")
