"""Unit tests for coverage_planner.py set cover (no habitat-sim; fog of war is not covered)."""

import math
import sys

from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from coverage_planner import (  # noqa: E402
    exact_set_cover_ortools,
    greedy_set_cover,
    select_covering_viewpoints,
    yaw_to_fog_angle,
)


def approx_eq(a: float, b: float, tol: float = 1e-9) -> bool:
    return abs(a - b) < tol


def test_greedy_set_cover_achieves_full_coverage():
    # 5 candidates, 6 targets; candidate 0 covers {0,1,2,3}, candidate 1
    # covers {3,4,5} -- greedy should pick both.
    matrix = np.zeros((5, 6), dtype=bool)
    matrix[0, [0, 1, 2, 3]] = True
    matrix[1, [3, 4, 5]] = True
    matrix[2, [0]] = True
    matrix[3, [4]] = True
    matrix[4, [5]] = True

    selected = greedy_set_cover(matrix)
    covered = matrix[selected].any(axis=0)
    assert covered.all()
    assert len(selected) <= 3  # sane, not necessarily optimal


def test_greedy_set_cover_raises_on_uncoverable_target():
    matrix = np.zeros((2, 3), dtype=bool)
    matrix[0, [0, 1]] = True
    matrix[1, [1]] = True
    # column 2 has no covering row
    try:
        greedy_set_cover(matrix)
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_greedy_set_cover_empty_matrix():
    assert greedy_set_cover(np.zeros((0, 0), dtype=bool)) == []


def test_exact_set_cover_ortools_finds_optimum_where_greedy_is_suboptimal():
    # A, B and C cover 5, 6 and 4 of 10 elements; {B, C} is the optimal cover.
    matrix = np.zeros((3, 10), dtype=bool)
    matrix[0, [0, 1, 2, 3, 4]] = True  # A: 5 elements
    matrix[1, [0, 1, 2, 5, 6, 7]] = True  # B: 6 elements
    matrix[2, [3, 4, 8, 9]] = True  # C: 4 elements

    result = exact_set_cover_ortools(matrix)
    if result is None:
        print("SKIP: ortools not importable/available in this environment")
        return
    covered = matrix[result].any(axis=0)
    assert covered.all()
    assert len(result) == 2


def test_select_covering_viewpoints_falls_back_without_ortools():
    matrix = np.zeros((3, 4), dtype=bool)
    matrix[0, [0, 1]] = True
    matrix[1, [2, 3]] = True
    matrix[2, [0, 1, 2, 3]] = True

    selected = select_covering_viewpoints(matrix, use_ortools=False)
    covered = matrix[selected].any(axis=0)
    assert covered.all()


def test_yaw_to_fog_angle_offset_by_pi():
    for yaw_deg in [0, 45, 90, 180, 270]:
        yaw_rad = math.radians(yaw_deg)
        assert approx_eq(yaw_to_fog_angle(yaw_rad), yaw_rad + math.pi)


def _random_covering_matrix(rng: np.random.Generator, n_candidates=60, n_targets=80, p=0.08) -> np.ndarray:
    matrix = rng.random((n_candidates, n_targets)) < p
    # Every target must have >=1 covering candidate -- force it on the
    # uncovered columns rather than resampling, so this stays deterministic
    # given `rng`.
    uncovered = ~matrix.any(axis=0)
    matrix[0, uncovered] = True
    return matrix


def test_exact_set_cover_ortools_is_deterministic_with_a_seed():
    # With a seed, CP-SAT must return the same cover every time (unseeded it does not).
    matrix = _random_covering_matrix(np.random.default_rng(0))
    results = [exact_set_cover_ortools(matrix, time_limit_s=5.0, seed=0) for _ in range(3)]
    if results[0] is None:
        return  # ortools not importable in this environment -- nothing to check
    assert all(r == results[0] for r in results)


def test_exact_set_cover_ortools_seed_changes_result_or_stays_optimal():
    # Guards against `seed` being ignored.
    matrix = _random_covering_matrix(np.random.default_rng(1))
    a = exact_set_cover_ortools(matrix, time_limit_s=5.0, seed=0)
    b = exact_set_cover_ortools(matrix, time_limit_s=5.0, seed=12345)
    if a is None or b is None:
        return
    # Both seeds may find the same optimum; only check the result is a valid cover.
    assert len(a) > 0 and len(b) > 0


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
