"""Order the selected viewpoints into a walkable route (open-path TSP on geodesic distances).

Free start and end use the dummy-node reduction: add a node at distance 0 from every viewpoint,
solve a closed tour, and cut it at the dummy. Solvers: elkai (default), ortools routing, or a
greedy + 2-opt fallback when neither is installed.
"""

from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger(__name__)


def compute_geodesic_distance_matrix(
    pf, positions: list[tuple[float, float, float]]
) -> tuple[np.ndarray, dict[tuple[int, int], np.ndarray]]:
    """Pairwise navmesh walking distances between `positions`.

    Args:
        pf: A loaded habitat_sim PathFinder.
        positions: Floor-level points (`CandidateViewpoint.floor_position`). Eye-height points
            snap to the wrong floor or room most of the time.

    Returns:
        (distance_matrix, polylines): a symmetric (n, n) array, and `{(i, j): path points}` for
        every i < j.
    """
    import habitat_sim

    n = len(positions)
    snapped = [
        np.array(pf.snap_point(np.array(p, dtype=np.float32)), dtype=np.float32)
        for p in positions
    ]
    matrix = np.zeros((n, n), dtype=np.float64)
    polylines: dict[tuple[int, int], np.ndarray] = {}

    for i in range(n):
        for j in range(i + 1, n):
            path = habitat_sim.ShortestPath()
            path.requested_start = snapped[i]
            path.requested_end = snapped[j]
            found = pf.find_path(path)
            points = (
                np.array([list(p) for p in path.points], dtype=np.float64)
                if found and len(path.points) > 0
                else np.array([snapped[i], snapped[j]], dtype=np.float64)
            )
            distance = float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())

            matrix[i, j] = matrix[j, i] = distance
            polylines[(i, j)] = points

    return matrix, polylines


def _extract_open_path_from_dummy_tour(tour: list[int], dummy_id: int) -> list[int]:
    """Cut a closed tour (trailing repeat optional) at `dummy_id`; return the real nodes in order."""
    if len(tour) > 1 and tour[0] == tour[-1]:
        tour = tour[:-1]

    dummy_pos = tour.index(dummy_id)
    rotated = tour[dummy_pos + 1 :] + tour[:dummy_pos]
    return rotated


def _tour_length(tour: list[int], distance_matrix: np.ndarray) -> float:
    return float(sum(distance_matrix[tour[i], tour[i + 1]] for i in range(len(tour) - 1)))


def _greedy_open_path_from_start(start: int, distance_matrix: np.ndarray) -> list[int]:
    """Greedy nearest-neighbor open path over `distance_matrix` from `start`."""
    n = distance_matrix.shape[0]
    remaining = set(range(n)) - {start}
    tour = [start]
    while remaining:
        last = tour[-1]
        nxt = min(remaining, key=lambda j: distance_matrix[last, j])
        tour.append(nxt)
        remaining.discard(nxt)
    return tour


def _two_opt(tour: list[int], distance_matrix: np.ndarray, max_passes: int = 50) -> list[int]:
    """2-opt improvement of an open path; the first node never moves."""
    tour = list(tour)
    n = len(tour)
    improved = True
    passes = 0
    while improved and passes < max_passes:
        improved = False
        passes += 1
        for i in range(n - 1):
            for j in range(i + 2, n):
                a, b = tour[i], tour[i + 1]
                c, d = tour[j], tour[(j + 1) if j + 1 < n else j]
                if j + 1 >= n:
                    continue
                before = distance_matrix[a, b] + distance_matrix[c, d]
                after = distance_matrix[a, c] + distance_matrix[b, d]
                if after < before - 1e-9:
                    tour[i + 1 : j + 1] = reversed(tour[i + 1 : j + 1])
                    improved = True
    return tour


def _greedy_fallback_open_path_tsp(
    distance_matrix: np.ndarray, start_index: int | None = None
) -> list[int]:
    """Best greedy path over all starts (or `start_index`), then 2-opt."""
    n = distance_matrix.shape[0]
    if n <= 1:
        return list(range(n))

    starts = [start_index] if start_index is not None else range(n)
    best_tour = None
    best_length = float("inf")
    for start in starts:
        tour = _greedy_open_path_from_start(start, distance_matrix)
        length = _tour_length(tour, distance_matrix)
        if length < best_length:
            best_length = length
            best_tour = tour

    return _two_opt(best_tour, distance_matrix)


def solve_open_path_tsp(
    distance_matrix: np.ndarray,
    use_ortools: bool = False,
    use_elkai: bool = True,
    start_index: int | None = None,
) -> list[int]:
    """Open-path TSP over `distance_matrix` with free endpoints (dummy-node reduction).

    Args:
        distance_matrix: (n, n) distances.
        use_ortools: Try ortools routing first, if installed.
        use_elkai: Try elkai, if installed.
        start_index: Force this node to be the first stop; the dummy then has a zero-cost edge
            only to it.

    Returns:
        A visiting order (permutation of range(n)).
    """
    n = distance_matrix.shape[0]
    if n <= 2:
        return list(range(n))
    if start_index is not None and not (0 <= start_index < n):
        raise ValueError(f"start_index {start_index} out of range for n={n}")

    dummy_id = n
    augmented = np.zeros((n + 1, n + 1), dtype=np.float64)
    augmented[:n, :n] = distance_matrix
    if start_index is not None:
        # Larger than any route length difference, so only start_index joins the dummy for free.
        big_m = float(distance_matrix.sum()) + 1.0
        augmented[dummy_id, :n] = big_m
        augmented[:n, dummy_id] = big_m
        augmented[dummy_id, start_index] = 0.0
        augmented[start_index, dummy_id] = 0.0

    def _orient(path: list[int]) -> list[int]:
        if start_index is None:
            return path
        if path[-1] == start_index:
            path = path[::-1]
        assert path[0] == start_index, (
            f"forced start_index {start_index} did not end up as a path "
            f"endpoint -- got {path}"
        )
        return path

    if use_ortools:
        try:
            tour = _solve_closed_tour_ortools(augmented)
            return _orient(_extract_open_path_from_dummy_tour(tour, dummy_id))
        except ImportError:
            logger.info("ortools not importable -- trying elkai next.")

    if use_elkai:
        try:
            import elkai

            tour = elkai.DistanceMatrix(augmented.tolist()).solve_tsp()
            return _orient(_extract_open_path_from_dummy_tour(tour, dummy_id))
        except ImportError:
            logger.info("elkai not importable -- falling back to greedy + 2-opt.")

    return _greedy_fallback_open_path_tsp(distance_matrix, start_index=start_index)


def _solve_closed_tour_ortools(distance_matrix: np.ndarray) -> list[int]:
    """Closed-tour TSP via ortools routing (depot 0)."""
    from ortools.constraint_solver import pywrapcp, routing_enums_pb2

    n = distance_matrix.shape[0]
    scale = 1000  # ortools routing wants integer costs; sub-mm precision.
    int_matrix = (distance_matrix * scale).astype(np.int64)

    manager = pywrapcp.RoutingIndexManager(n, 1, 0)
    routing = pywrapcp.RoutingModel(manager)

    def distance_callback(from_index, to_index):
        from_node = manager.IndexToNode(from_index)
        to_node = manager.IndexToNode(to_index)
        return int(int_matrix[from_node, to_node])

    transit_callback_index = routing.RegisterTransitCallback(distance_callback)
    routing.SetArcCostEvaluatorOfAllVehicles(transit_callback_index)

    search_parameters = pywrapcp.DefaultRoutingSearchParameters()
    search_parameters.first_solution_strategy = (
        routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    )
    solution = routing.SolveWithParameters(search_parameters)
    if solution is None:
        raise RuntimeError("ortools routing found no solution.")

    tour = []
    index = routing.Start(0)
    while not routing.IsEnd(index):
        tour.append(manager.IndexToNode(index))
        index = solution.Value(routing.NextVar(index))
    tour.append(manager.IndexToNode(index))  # closes back to the depot
    return tour


def plan_coverage_route(
    pf,
    candidates,
    selected_indices: list[int],
    use_ortools: bool = False,
    start_index: int | None = None,
) -> tuple[list[int], list[np.ndarray]]:
    """Order `selected_indices` into the shortest walkable route.

    Args:
        pf: A loaded habitat_sim PathFinder.
        candidates: Candidate viewpoints (`visibility.CandidateViewpoint`).
        selected_indices: Candidates to route.
        use_ortools: See `solve_open_path_tsp`.
        start_index: Index into `selected_indices` forced to be the first stop.

    Returns:
        (ordered_candidate_indices, route_polylines): the reordered candidates, and one
        start-to-end navmesh path per consecutive pair.
    """
    # Floor-level points: eye-height points snap to the wrong island.
    positions = [candidates[i].floor_position for i in selected_indices]
    distance_matrix, polylines = compute_geodesic_distance_matrix(pf, positions)
    order = solve_open_path_tsp(
        distance_matrix, use_ortools=use_ortools, start_index=start_index
    )
    ordered_candidate_indices = [selected_indices[i] for i in order]

    route_polylines = []
    for a, b in zip(order[:-1], order[1:]):
        points = polylines[(min(a, b), max(a, b))]
        route_polylines.append(points if a < b else points[::-1])

    return ordered_candidate_indices, route_polylines
