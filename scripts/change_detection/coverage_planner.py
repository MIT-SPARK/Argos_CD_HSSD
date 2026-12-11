"""Coverage-plan viewpoint selection and the full planning pipeline (`build_coverage_plan`).

Pick a small set of viewpoints that sees every observable object (set cover, CP-SAT or greedy),
add viewpoints that reveal the most new floor area (habitat-lab fog of war), then route them
(coverage_routing.py). ortools needs numpy>=2 on paper; numpy 1.26 works, so leave it as is.
"""

from __future__ import annotations

import json
import logging
import math

from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


def greedy_set_cover(matrix: np.ndarray) -> list[int]:
    """Greedy set cover over a (num_candidates, num_targets) bool matrix.

    Every column must be covered by some row (drop unobservable targets first), else ValueError.
    """
    if matrix.size == 0:
        return []

    uncovered = np.ones(matrix.shape[1], dtype=bool)
    if not matrix[:, uncovered].any(axis=0).all():
        empty_columns = np.where(~matrix.any(axis=0))[0]
        raise ValueError(
            f"matrix has {len(empty_columns)} column(s) with no covering "
            f"candidate at all (indices {empty_columns.tolist()}); drop "
            "unobservable targets before calling greedy_set_cover."
        )

    selected: list[int] = []
    while uncovered.any():
        gains = matrix[:, uncovered].sum(axis=1)
        best = int(np.argmax(gains))
        if gains[best] == 0:
            break
        selected.append(best)
        uncovered &= ~matrix[best]

    return selected


def exact_set_cover_ortools(
    matrix: np.ndarray,
    time_limit_s: float = 10.0,
    seed: int | None = None,
    num_workers: int = 8,
) -> list[int] | None:
    """Minimum set cover with ortools CP-SAT.

    Args:
        matrix: (num_candidates, num_targets) bool matrix; every column must be coverable.
        time_limit_s: Search budget: deterministic time when seeded, wall-clock otherwise.
        seed: Makes the solve reproducible (seeded, interleaved search, deterministic time).
            The default parallel CP-SAT returns a different cover on every run.
        num_workers: CP-SAT workers when seeded.

    Returns:
        Selected row indices, or None if ortools is missing or nothing was found in time.
    """
    try:
        from ortools.sat.python import cp_model
    except ImportError:
        logger.info("ortools not importable -- falling back to greedy_set_cover.")
        return None

    if matrix.size == 0:
        return []

    num_candidates, num_targets = matrix.shape
    model = cp_model.CpModel()
    x = [model.NewBoolVar(f"x{i}") for i in range(num_candidates)]

    for j in range(num_targets):
        covering = [x[i] for i in range(num_candidates) if matrix[i, j]]
        if not covering:
            raise ValueError(
                f"target column {j} has no covering candidate -- drop "
                "unobservable targets before calling exact_set_cover_ortools."
            )
        model.Add(sum(covering) >= 1)

    model.Minimize(sum(x))

    solver = cp_model.CpSolver()
    if seed is not None:
        solver.parameters.num_workers = num_workers
        solver.parameters.interleave_search = True
        solver.parameters.random_seed = seed & 0x7FFFFFFF
        solver.parameters.max_deterministic_time = time_limit_s
    else:
        solver.parameters.max_time_in_seconds = time_limit_s
    status = solver.Solve(model)

    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        logger.warning(
            f"ortools set cover did not find OPTIMAL/FEASIBLE within "
            f"{time_limit_s}s (status={solver.StatusName(status)}) -- "
            "falling back to greedy_set_cover."
        )
        return None

    return [i for i in range(num_candidates) if solver.Value(x[i])]


def select_covering_viewpoints(
    matrix: np.ndarray,
    use_ortools: bool = True,
    time_limit_s: float = 10.0,
    seed: int | None = None,
) -> list[int]:
    """Set cover over observable targets: CP-SAT if requested and available, else greedy."""
    if use_ortools:
        result = exact_set_cover_ortools(matrix, time_limit_s, seed=seed)
        if result is not None:
            return result

    return greedy_set_cover(matrix)


def yaw_to_fog_angle(yaw_rad: float) -> float:
    """Our yaw -> `reveal_fog_of_war`'s (row, col) angle.

    Yaw 0 faces (dx, dz) = (0, -1), i.e. (drow, dcol) = (-cos(yaw), -sin(yaw)), which is the
    fog-of-war angle yaw + pi.
    """
    return yaw_rad + math.pi

def reveal_fog_of_war_for_candidate(
    c,  # visibility.CandidateViewpoint
    indoor_grid: np.ndarray,
    mask: np.ndarray,
    lo_xz: tuple[float, float],
    meters_per_pixel: float,
    hfov_degrees: float = 90.0
):
    """Reveal one candidate's view cone on the fog-of-war `mask`."""
    from coverage_debug import world_xz_to_pixel
    from habitat.utils.visualizations.fog_of_war import reveal_fog_of_war
    
    row, col = world_xz_to_pixel(c.position[0], c.position[2], lo_xz, meters_per_pixel)
    # reveal_fog_of_war's numba code needs an int point.
    point = np.array([row, col], dtype=np.int64)
    angle = yaw_to_fog_angle(c.yaw_rad)
    return reveal_fog_of_war(
        indoor_grid.astype(np.uint8), mask, point, angle, fov=hfov_degrees
    )

def augment_for_floor_coverage(
    candidates,
    all_indices: list[int],
    selected_indices: list[int],
    indoor_grid: np.ndarray,
    lo_xz: tuple[float, float],
    meters_per_pixel: float,
    hfov_degrees: float = 90.0,
    target_fraction: float = 0.98,
    max_extra: int | None = None,
) -> tuple[list[int], np.ndarray]:
    """Greedily (lazy greedy) add the candidates that reveal the most new floor area.

    Args:
        candidates: Candidate viewpoints (`visibility.CandidateViewpoint`).
        all_indices: Candidates that may be added.
        selected_indices: Already selected (e.g. by set cover); they seed the fog mask.
        indoor_grid: Navigable indoor cells (`visibility.compute_indoor_topdown_grid`).
        lo_xz: `(lo_x, lo_z)` from `pf.get_bounds()`.
        meters_per_pixel: Resolution of `indoor_grid`.
        hfov_degrees: Field of view of the reveal.
        target_fraction: Stop once this fraction of indoor cells is revealed; a shortfall is logged.
        max_extra: Maximum number of added candidates (None for no limit).

    Returns:
        (selected_indices + added indices in pick order, final bool fog mask).
    """
    from coverage_debug import world_xz_to_pixel
    from habitat.utils.visualizations.fog_of_war import reveal_fog_of_war
    from habitat.utils.visualizations import maps

    total_navigable = int(indoor_grid.sum())
    # reveal_fog_of_war stops at cells equal to MAP_INVALID_POINT, i.e. our False cells.
    assert maps.MAP_INVALID_POINT == 0

    fog_mask = np.zeros(indoor_grid.shape, dtype=np.uint8)
    already = set(selected_indices)

    import heapq

    # Pixel position and fog angle of every candidate.
    candidate_data = {}
    for idx in list(all_indices) + list(selected_indices):
        if idx not in candidate_data:
            c = candidates[idx]
            row, col = world_xz_to_pixel(c.position[0], c.position[2], lo_xz, meters_per_pixel)
            point = np.array([row, col], dtype=np.int64)
            angle = yaw_to_fog_angle(c.yaw_rad)
            candidate_data[idx] = (point, angle)

    def reveal_for(idx: int, mask: np.ndarray) -> np.ndarray:
        point, angle = candidate_data[idx]
        return reveal_fog_of_war(
            indoor_grid.astype(np.uint8), mask, point, angle, fov=hfov_degrees
        )

    for idx in selected_indices:
        fog_mask = reveal_for(idx, fog_mask)

    # Max-heap (negated) of each candidate's gain; gains only shrink, so stale ones are upper bounds.
    heap = []
    current_sum = int(fog_mask.sum())

    for idx in all_indices:
        if idx in already:
            continue
        cand_mask = reveal_for(idx, fog_mask)
        gain = int(cand_mask.sum()) - current_sum
        if gain > 0:
            heapq.heappush(heap, (-gain, idx, cand_mask))

    augmented = list(selected_indices)
    stop_reason = "reached_target"

    while heap:
        achieved = current_sum / total_navigable if total_navigable > 0 else 1.0
        if achieved >= target_fraction:
            break
        if max_extra is not None and len(augmented) - len(selected_indices) >= max_extra:
            stop_reason = "hit max_extra"
            break

        neg_gain, idx, best_mask = heapq.heappop(heap)
        
        # Re-evaluate the top candidate; keep it if it still beats the next stale gain.
        cand_mask = reveal_for(idx, fog_mask)
        actual_gain = int(cand_mask.sum()) - current_sum

        if not heap or actual_gain >= -heap[0][0]:
            if actual_gain > 0:
                augmented.append(idx)
                fog_mask = cand_mask
                current_sum += actual_gain
        else:
            heapq.heappush(heap, (-actual_gain, idx, cand_mask))
    else:
        stop_reason = "ran out of useful candidates"

    achieved = fog_mask.astype(bool).sum() / total_navigable if total_navigable > 0 else 1.0
    if achieved < target_fraction:
        logger.warning(
            f"augment_for_floor_coverage fell short of target_fraction="
            f"{target_fraction:.2%}: reached {achieved:.2%} using "
            f"{len(augmented)} viewpoints ({stop_reason})."
        )

    return augmented, fog_mask.astype(bool)


@dataclass
class CoveragePlan:
    """A scene's routed coverage plan, saved as JSON.

    `route`: ordered stops `{"position": [x, y, z] (eye height), "yaw_rad", "pitch_rad"}`.
    `route_polylines`: floor-level navmesh path between each pair of consecutive stops.
    """

    scene_id: str
    route: list[dict] = field(default_factory=list)
    route_polylines: list[list[list[float]]] = field(default_factory=list)
    unobservable_stable_ids: list[int] = field(default_factory=list)
    floor_coverage_fraction: float = 0.0
    num_candidates: int = 0
    num_targets: int = 0
    # Seed the plan was built with; None in plans saved before seeding was recorded.
    seed: int | None = None

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "CoveragePlan":
        return cls(**d)

    def save(self, path: Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, path: Path) -> "CoveragePlan":
        return cls.from_dict(json.loads(Path(path).read_text()))


def build_coverage_plan(
    data_root: Path,
    scene_id: str,
    cache_path: Path | None = None,
    spacing_m: float = 3.0,
    yaw_count: int = 8,
    pitch_degrees: tuple[float, ...] = (-20.0, 0.0, 20.0),
    eye_height_m: float = 1.5,
    resolution: tuple[int, int] = (256, 256),
    hfov_degrees: float = 90.0,
    min_pixels: int = 50,
    target_fraction: float = 0.98,
    max_extra: int | None = 200,
    meters_per_pixel: float = 0.05,
    use_ortools_set_cover: bool = True,
    use_ortools_routing: bool = False,
    seed: int | None = 0,
) -> CoveragePlan:
    """Build a scene's coverage plan, or load it from `cache_path`.

    Candidates and targets -> visibility matrix -> set cover -> floor-coverage additions -> route.

    Args:
        data_root: HSSD data root.
        scene_id: Original scene id (e.g. '102343992').
        cache_path: Plan file; defaults to `scenes-cd-meta/<scene_id>/coverage_plan.json`.
        spacing_m, yaw_count, pitch_degrees, eye_height_m: See
            `visibility.generate_candidate_viewpoints`.
        resolution, hfov_degrees: Camera used to judge visibility and floor coverage (the
            rendered resolution is set separately).
        min_pixels: See `visibility.compute_visibility_matrix`.
        target_fraction, max_extra: See `augment_for_floor_coverage`.
        meters_per_pixel: Resolution of the floor grid and the fog of war.
        use_ortools_set_cover: See `select_covering_viewpoints`.
        use_ortools_routing: See `coverage_routing.solve_open_path_tsp`.
        seed: Seeds every random step (viewpoint jitter, island and start point, CP-SAT);
            None runs unseeded.
    """
    cache_path = cache_path or (
        data_root / "scenes-cd-meta" / scene_id / "coverage_plan.json"
    )
    if cache_path.exists():
        logger.info(f"Loading cached coverage plan: {cache_path}")
        return CoveragePlan.load(cache_path)

    from indoor_regions import load_regions, pick_indoor_island, sample_indoor_start_point
    from sample_scene_states import load_opening_template_ids
    from scene_targets import extract_scene_targets, load_original_scene_json
    from visibility import (
        build_visibility_sim,
        compute_indoor_topdown_grid_multi,
        compute_visibility_matrix,
        generate_candidate_viewpoints,
    )
    from coverage_routing import plan_coverage_route

    scene_json = load_original_scene_json(data_root, scene_id)
    opening_ids = load_opening_template_ids(data_root)
    targets = extract_scene_targets(scene_json, opening_ids=opening_ids)
    target_stable_ids = [t.stable_id for t in targets]

    sim = build_visibility_sim(
        data_root, scene_id, resolution=resolution, hfov_degrees=hfov_degrees
    )
    try:
        pf = sim.pathfinder
        if seed is not None:
            # Hash the seed: adjacent pf.seed values give identical first draws.
            pf.seed((seed * 2654435761 + 1) & 0xFFFFFFFF)
        regions = load_regions(data_root, scene_id)
        island = pick_indoor_island(pf, regions, rng=seed)
        candidates = generate_candidate_viewpoints(
            pf,
            regions,
            spacing_m=spacing_m,
            yaw_count=yaw_count,
            pitch_degrees=pitch_degrees,
            eye_height_m=eye_height_m,
            island_index=island,
            rng=seed,
        )

        matrix, unobservable_stable_ids = compute_visibility_matrix(
            sim, candidates, target_stable_ids, min_pixels=min_pixels
        )
        observable_mask = np.array(
            [sid not in unobservable_stable_ids for sid in target_stable_ids]
        )
        obs_matrix = matrix[:, observable_mask]

        selected = select_covering_viewpoints(
            obs_matrix, use_ortools=use_ortools_set_cover, seed=seed
        )

        indoor_grid = compute_indoor_topdown_grid_multi(
            pf, island, meters_per_pixel=meters_per_pixel
        )
        lo, _hi = pf.get_bounds()
        lo_xz = (float(lo[0]), float(lo[2]))

        augmented, _fog_mask = augment_for_floor_coverage(
            candidates,
            list(range(len(candidates))),
            selected,
            indoor_grid,
            lo_xz,
            meters_per_pixel=meters_per_pixel,
            hfov_degrees=hfov_degrees,
            target_fraction=target_fraction,
            max_extra=max_extra,
        )
        floor_coverage_fraction = float(_fog_mask.sum()) / float(indoor_grid.sum())

        start_index = None
        if seed is not None:
            # Start near a seeded indoor point; a free start always picks the same extremity.
            start_point = sample_indoor_start_point(pf, regions, island, rng=seed)
            start_index = min(
                range(len(augmented)),
                key=lambda k: np.linalg.norm(
                    np.asarray(candidates[augmented[k]].floor_position)
                    - np.asarray(start_point)
                ),
            )
            logger.info(
                f"Seed {seed}: forcing route start near {start_point} "
                f"-> viewpoint {augmented[start_index]} "
                f"({candidates[augmented[start_index]].floor_position})"
            )

        ordered_indices, route_polylines = plan_coverage_route(
            pf, candidates, augmented, use_ortools=use_ortools_routing, start_index=start_index
        )

        route = [
            {
                "position": list(candidates[i].position),
                "yaw_rad": candidates[i].yaw_rad,
                "pitch_rad": candidates[i].pitch_rad,
            }
            for i in ordered_indices
        ]

        plan = CoveragePlan(
            scene_id=scene_id,
            route=route,
            route_polylines=[np.asarray(p).tolist() for p in route_polylines],
            unobservable_stable_ids=unobservable_stable_ids,
            floor_coverage_fraction=floor_coverage_fraction,
            num_candidates=len(candidates),
            num_targets=len(target_stable_ids),
            seed=seed,
        )
    finally:
        sim.close()

    plan.save(cache_path)
    logger.info(f"Wrote coverage plan ({len(plan.route)} viewpoints) -> {cache_path}")
    return plan
