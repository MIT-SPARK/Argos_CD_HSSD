"""Unit tests for view_matching.py scoring (no habitat-sim; footprints are not covered)."""

import math
import sys
import tempfile

from pathlib import Path

import numpy as np
import quaternion  # noqa: F401  (registers np.quaternion)
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from trajectories import CameraFrame, yaw_facing, yaw_to_rotation_wxyz  # noqa: E402
from view_matching import (  # noqa: E402
    ViewMatchCache,
    _topk_per_row,
    compute_view_match,
    frame_yaw_rad,
    pose_similarity_matrix,
    view_match_cache_name,
)


def approx_eq(a: float, b: float, tol: float = 1e-5) -> bool:
    return abs(a - b) < tol


def _poses(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Placeholder poses (origin, yaw 0) for tests that only check coverage/iou."""
    return np.zeros((n, 3), dtype=np.float32), np.zeros(n, dtype=np.float32)


# --- frame_yaw_rad -----------------------------------------------------


def test_frame_yaw_rad_matches_yaw_to_rotation_wxyz_pure_yaw():
    for yaw_deg in [0.0, 37.0, 90.0, 180.0, -60.0]:
        yaw_rad = math.radians(yaw_deg)
        frame = CameraFrame(position=(0, 0, 0), rotation_wxyz=yaw_to_rotation_wxyz(yaw_rad))
        recovered = frame_yaw_rad(frame)
        # normalize both to compare across the +/- pi wraparound
        assert approx_eq(math.atan2(math.sin(recovered), math.cos(recovered)),
                          math.atan2(math.sin(yaw_rad), math.cos(yaw_rad)))


def test_frame_yaw_rad_matches_closed_form_with_pitch():
    # Yaw recovery must also work for a pitched frame.
    yaw_rad = math.radians(25.0)
    pitch_rad = math.radians(-15.0)
    half_yaw, half_pitch = yaw_rad / 2.0, pitch_rad / 2.0
    cy, sy = math.cos(half_yaw), math.sin(half_yaw)
    cp, sp = math.cos(half_pitch), math.sin(half_pitch)
    rotation_wxyz = (cy * cp, cy * sp, sy * cp, -sy * sp)

    frame = CameraFrame(position=(0, 0, 0), rotation_wxyz=rotation_wxyz)
    recovered = frame_yaw_rad(frame)
    assert approx_eq(recovered, yaw_rad, tol=1e-6)


# --- pose_similarity_matrix ------------------------------------------------


def test_pose_similarity_identical_pose_scores_one():
    pos = np.array([[1.0, 0.0, 2.0]], dtype=np.float32)
    yaw = np.array([0.5], dtype=np.float32)
    m = pose_similarity_matrix(pos, yaw, pos, yaw, dist_scale_m=2.0, angle_scale_rad=1.0)
    assert approx_eq(m[0, 0], 1.0)


def test_pose_similarity_decays_with_distance():
    pos_i = np.array([[0.0, 0.0, 0.0]], dtype=np.float32)
    pos_j = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [10.0, 0.0, 0.0]], dtype=np.float32)
    yaw_i = np.zeros(1, dtype=np.float32)
    yaw_j = np.zeros(3, dtype=np.float32)
    m = pose_similarity_matrix(pos_i, yaw_i, pos_j, yaw_j, dist_scale_m=2.0, angle_scale_rad=1.0)
    assert m[0, 0] > m[0, 1] > m[0, 2]
    assert m[0, 2] > 0.0  # never hits exactly zero -- always rankable


def test_pose_similarity_decays_with_angle_and_wraps():
    pos = np.zeros((1, 3), dtype=np.float32)
    yaw_i = np.array([0.0], dtype=np.float32)
    # 0, +90deg, 180deg, -90deg (== +270, should score the same as +90)
    yaw_j = np.array([0.0, math.pi / 2, math.pi, -math.pi / 2], dtype=np.float32)
    m = pose_similarity_matrix(pos, yaw_i, pos, yaw_j, dist_scale_m=2.0, angle_scale_rad=1.0)
    assert approx_eq(m[0, 0], 1.0)
    assert m[0, 1] > m[0, 2]  # 90deg apart beats 180deg apart
    assert approx_eq(m[0, 1], m[0, 3])  # +90 and -90 are equally "different"


# --- _topk_per_row -------------------------------------------------------


def test_topk_per_row_descending_order():
    scores = np.array([[0.1, 0.9, 0.3, 0.5]], dtype=np.float32)
    idx, score = _topk_per_row(scores, k=3)
    assert list(idx[0]) == [1, 3, 2]
    assert np.allclose(score[0], [0.9, 0.5, 0.3], atol=1e-6)


def test_topk_per_row_pads_when_k_exceeds_columns():
    scores = np.array([[0.5, 0.2]], dtype=np.float32)
    idx, score = _topk_per_row(scores, k=5)
    assert list(idx[0]) == [0, 1, -1, -1, -1]
    assert np.allclose(score[0], [0.5, 0.2, 0.0, 0.0, 0.0], atol=1e-6)


def test_topk_per_row_zero_columns():
    scores = np.zeros((2, 0), dtype=np.float32)
    idx, score = _topk_per_row(scores, k=3)
    assert (idx == -1).all()
    assert (score == 0.0).all()


# --- compute_view_match ---------------------------------------------------


def _footprints(rows: list[list[int]], n_cells: int) -> sparse.csr_matrix:
    data = np.zeros((len(rows), n_cells), dtype=np.uint8)
    for r, cols in enumerate(rows):
        data[r, cols] = 1
    return sparse.csr_matrix(data)


def test_compute_view_match_identical_footprint_scores_one():
    # frame 0 of A and frame 2 of B see the exact same cells.
    fa = _footprints([[0, 1, 2, 3, 4], [5, 6, 7]], n_cells=10)
    fb = _footprints([[0, 1, 2], [3, 4, 5, 6, 7, 8, 9], [0, 1, 2, 3, 4]], n_cells=10)

    cache = compute_view_match(fa, fb, *_poses(fa.shape[0]), *_poses(fb.shape[0]), scene_id="s", plan_name="default", traj_i=0, traj_j=1, k=3)

    top = cache.top_matches(0, "i_to_j", "coverage")
    assert top[0] == (2, 1.0)
    top_iou = cache.top_matches(0, "i_to_j", "iou")
    assert top_iou[0] == (2, 1.0)


def test_compute_view_match_coverage_vs_iou_can_disagree():
    # B0 sees exactly A's cells, B1 a superset: coverage ties, IoU prefers B0.
    fa = _footprints([[0, 1, 2]], n_cells=10)
    fb = _footprints([[0, 1, 2], list(range(10))], n_cells=10)

    cache = compute_view_match(fa, fb, *_poses(fa.shape[0]), *_poses(fb.shape[0]), scene_id="s", plan_name="default", traj_i=0, traj_j=1, k=2)

    cov = dict(cache.top_matches(0, "i_to_j", "coverage"))
    iou = dict(cache.top_matches(0, "i_to_j", "iou"))
    assert approx_eq(cov[0], 1.0) and approx_eq(cov[1], 1.0)
    assert approx_eq(iou[0], 1.0)
    assert iou[1] < iou[0]  # IoU penalizes the oversized match B misses coverage doesn't


def test_compute_view_match_degenerate_empty_footprint_yields_no_matches():
    # Raw frustum-only metrics (coverage/iou) still report "no match" for a
    # frame with an empty footprint -- unchanged behavior.
    fa = _footprints([[0, 1, 2], []], n_cells=10)  # frame 1 sees nothing
    fb = _footprints([[0, 1, 2]], n_cells=10)

    cache = compute_view_match(fa, fb, *_poses(fa.shape[0]), *_poses(fb.shape[0]), scene_id="s", plan_name="default", traj_i=0, traj_j=1, k=3)

    assert cache.top_matches(1, "i_to_j", "coverage") == []
    assert cache.top_matches(1, "i_to_j", "iou") == []
    assert cache.area_i[1] == 0.0


def test_compute_view_match_combined_falls_back_to_pose_on_degenerate_footprint():
    # With an empty footprint the combined metric still ranks by pose similarity.
    fa = _footprints([[0, 1, 2], []], n_cells=10)  # frame 1 sees nothing
    fb = _footprints([[0, 1, 2], [3, 4]], n_cells=10)

    # Frame 1 of A sits exactly at B's frame 0's pose, and far from frame 1's.
    positions_a = np.array([[0, 0, 0], [10, 0, 10]], dtype=np.float32)
    yaws_a = np.zeros(2, dtype=np.float32)
    positions_b = np.array([[10, 0, 10], [50, 0, 50]], dtype=np.float32)
    yaws_b = np.zeros(2, dtype=np.float32)

    cache = compute_view_match(
        fa, fb, positions_a, yaws_a, positions_b, yaws_b,
        scene_id="s", plan_name="default", traj_i=0, traj_j=1, k=2,
    )

    combined = cache.top_matches(1, "i_to_j", "combined")
    assert combined != []
    assert combined[0][0] == 0  # the pose-nearest reference frame wins
    assert combined[0][1] > 0.0


def test_compute_view_match_handles_large_footprints_no_overflow():
    # Counts above 255 must not wrap (footprints are uint8).
    n_cells = 2000
    fa = _footprints([list(range(1000))], n_cells=n_cells)
    fb = _footprints([list(range(1000))], n_cells=n_cells)  # identical, large

    cache = compute_view_match(fa, fb, *_poses(fa.shape[0]), *_poses(fb.shape[0]), scene_id="s", plan_name="default", traj_i=0, traj_j=1, k=1)

    assert cache.area_i[0] == 1000.0
    assert cache.area_j[0] == 1000.0
    top = cache.top_matches(0, "i_to_j", "coverage")
    assert top == [(0, 1.0)]


def test_compute_view_match_j_to_i_direction_uses_area_j_normalization():
    # B sees a subset of A: coverage j_to_i is 1, i_to_j is below 1.
    fa = _footprints([[0, 1, 2, 3, 4]], n_cells=10)
    fb = _footprints([[0, 1, 2]], n_cells=10)

    cache = compute_view_match(fa, fb, *_poses(fa.shape[0]), *_poses(fb.shape[0]), scene_id="s", plan_name="default", traj_i=0, traj_j=1, k=1)

    assert approx_eq(cache.top_matches(0, "i_to_j", "coverage")[0][1], 0.6)  # 3/5
    assert approx_eq(cache.top_matches(0, "j_to_i", "coverage")[0][1], 1.0)  # 3/3


# --- ViewMatchCache save/load round-trip ---------------------------------


def test_view_match_cache_save_load_round_trip():
    fa = _footprints([[0, 1, 2], [3, 4]], n_cells=10)
    fb = _footprints([[0, 1], [2, 3, 4], [5, 6]], n_cells=10)
    cache = compute_view_match(
        fa, fb, *_poses(fa.shape[0]), *_poses(fb.shape[0]),
        scene_id="102343992", plan_name="default", traj_i=0, traj_j=1, k=2
    )

    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "view_match_default_0001.npz"
        cache.save(path)
        assert path.exists()
        loaded = ViewMatchCache.load(path)

    assert loaded.scene_id == "102343992"
    assert loaded.plan_name == "default"
    assert loaded.traj_i == 0 and loaded.traj_j == 1
    assert loaded.k == 2
    assert loaded.n_frames_i == 2 and loaded.n_frames_j == 3
    assert loaded.combine_alpha == cache.combine_alpha
    assert loaded.pose_dist_scale_m == cache.pose_dist_scale_m
    assert loaded.pose_angle_scale_deg == cache.pose_angle_scale_deg
    assert np.array_equal(loaded.area_i, cache.area_i)
    assert np.array_equal(loaded.idx_i_to_j_coverage, cache.idx_i_to_j_coverage)
    assert np.array_equal(loaded.idx_i_to_j, cache.idx_i_to_j)
    assert loaded.top_matches(0, "i_to_j", "coverage") == cache.top_matches(0, "i_to_j", "coverage")
    assert loaded.top_matches(0, "i_to_j", "combined") == cache.top_matches(0, "i_to_j", "combined")


def test_view_match_cache_save_creates_parent_dirs():
    fa = _footprints([[0, 1]], n_cells=5)
    fb = _footprints([[0, 1]], n_cells=5)
    cache = compute_view_match(fa, fb, *_poses(fa.shape[0]), *_poses(fb.shape[0]), scene_id="s", plan_name="default", traj_i=0, traj_j=1, k=1)

    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "nested" / "dir" / "cache.npz"
        cache.save(path)
        assert path.exists()


def test_top_matches_invalid_direction_raises():
    fa = _footprints([[0, 1]], n_cells=5)
    fb = _footprints([[0, 1]], n_cells=5)
    cache = compute_view_match(fa, fb, *_poses(fa.shape[0]), *_poses(fb.shape[0]), scene_id="s", plan_name="default", traj_i=0, traj_j=1, k=1)
    try:
        cache.top_matches(0, "sideways", "coverage")
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_top_matches_invalid_metric_raises():
    fa = _footprints([[0, 1]], n_cells=5)
    fb = _footprints([[0, 1]], n_cells=5)
    cache = compute_view_match(fa, fb, *_poses(fa.shape[0]), *_poses(fb.shape[0]), scene_id="s", plan_name="default", traj_i=0, traj_j=1, k=1)
    try:
        cache.top_matches(0, "i_to_j", "cosine")
        assert False, "expected ValueError"
    except ValueError:
        pass


# --- view_match_cache_name -------------------------------------------------


def test_view_match_cache_name_orders_indices():
    assert view_match_cache_name("default", 0, 1) == "view_match_default_0001.npz"
    assert view_match_cache_name("default", 1, 0) == "view_match_default_0001.npz"


def test_view_match_cache_name_named_plan():
    assert view_match_cache_name("coarse", 2, 0) == "view_match_coarse_0002.npz"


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
