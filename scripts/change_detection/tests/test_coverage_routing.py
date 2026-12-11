"""Unit tests for coverage_routing.py TSP solvers (no habitat-sim)."""

import sys

from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from coverage_routing import (  # noqa: E402
    _extract_open_path_from_dummy_tour,
    _greedy_fallback_open_path_tsp,
    _tour_length,
    _two_opt,
    solve_open_path_tsp,
)


def test_extract_open_path_dummy_in_middle():
    # Non-repeating cycle form, dummy (id 4) between city 3 and city 0.
    tour = [0, 1, 2, 3, 4]
    assert _extract_open_path_from_dummy_tour(tour, dummy_id=4) == [0, 1, 2, 3]


def test_extract_open_path_dummy_at_end_with_repeat():
    # Repeating-first-node form, as returned by elkai.DistanceMatrix.solve_tsp().
    tour = [0, 1, 2, 3, 4, 0]
    assert _extract_open_path_from_dummy_tour(tour, dummy_id=4) == [0, 1, 2, 3]


def test_extract_open_path_dummy_at_start():
    tour = [4, 2, 0, 1, 3]
    assert _extract_open_path_from_dummy_tour(tour, dummy_id=4) == [2, 0, 1, 3]


def make_line_distance_matrix(coords: list[float]) -> np.ndarray:
    n = len(coords)
    m = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            m[i, j] = abs(coords[i] - coords[j])
    return m


def test_solve_open_path_tsp_line_graph_dependency_free():
    # Points at 0, 10, 20, 30, but shuffled input order -- optimal open path
    # visits them in spatial order (either direction), total cost 30.
    coords = [20.0, 0.0, 30.0, 10.0]  # indices: 0->20, 1->0, 2->30, 3->10
    matrix = make_line_distance_matrix(coords)

    order = solve_open_path_tsp(matrix, use_ortools=False, use_elkai=False)
    assert sorted(order) == [0, 1, 2, 3]
    cost = _tour_length(order, matrix)
    assert abs(cost - 30.0) < 1e-6


def test_solve_open_path_tsp_agrees_with_elkai_if_available():
    coords = [20.0, 0.0, 30.0, 10.0]
    matrix = make_line_distance_matrix(coords)

    try:
        import elkai  # noqa: F401
    except ImportError:
        print("SKIP: elkai not importable in this environment")
        return

    order = solve_open_path_tsp(matrix, use_ortools=False, use_elkai=True)
    cost = _tour_length(order, matrix)
    assert abs(cost - 30.0) < 1e-6


def test_two_opt_uncrosses_a_crossed_tour():
    # 4 points on a line 0,10,20,30 (indices 0,1,2,3); a deliberately
    # crossed tour order [0, 2, 1, 3] has cost |0-20|+|20-10|+|10-30| = 50,
    # worse than the optimal uncrossed 0,1,2,3 = 30.
    coords = [0.0, 10.0, 20.0, 30.0]
    matrix = make_line_distance_matrix(coords)
    crossed = [0, 2, 1, 3]
    assert _tour_length(crossed, matrix) == 50.0

    improved = _two_opt(crossed, matrix)
    assert _tour_length(improved, matrix) <= 30.0 + 1e-9


def test_greedy_fallback_open_path_tsp_finds_optimal_on_line():
    coords = [20.0, 0.0, 30.0, 10.0]
    matrix = make_line_distance_matrix(coords)
    order = _greedy_fallback_open_path_tsp(matrix)
    assert abs(_tour_length(order, matrix) - 30.0) < 1e-9


def test_solve_open_path_tsp_trivial_sizes():
    assert solve_open_path_tsp(np.zeros((0, 0)), use_elkai=False) == []
    assert solve_open_path_tsp(np.zeros((1, 1)), use_elkai=False) == [0]
    assert sorted(solve_open_path_tsp(np.array([[0, 5], [5, 0]]), use_elkai=False)) == [0, 1]


if __name__ == "__main__":
    import inspect

    module = sys.modules[__name__]
    failures = []
    for name, fn in inspect.getmembers(module, inspect.isfunction):
        if name.startswith("test_"):
            try:
                fn()
                print(f"PASS: {name}")
            except AssertionError as e:
                failures.append(name)
                print(f"FAIL: {name}: {e}")
    if failures:
        print(f"\n{len(failures)} test(s) failed: {failures}")
        sys.exit(1)
    print("\nAll tests passed.")
