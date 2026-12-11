"""Unit tests for trajectories.py (pure-Python parts only; no habitat-sim needed)."""

import json
import math
import sys
import tempfile

from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from trajectories import (  # noqa: E402
    CameraFrame,
    Trajectory,
    compute_segment_frame_count,
    greedy_nearest_neighbor_tour,
    resample_polyline,
    resample_polyline_by_count,
    yaw_facing,
    yaw_to_rotation_wxyz,
)


def make_sample_trajectory() -> Trajectory:
    return Trajectory(
        fps=5.0,
        resolution=(256, 256),
        hfov_degrees=90.0,
        frames=[
            CameraFrame(position=(0.0, 0.6, 0.0), rotation_wxyz=(1.0, 0.0, 0.0, 0.0)),
            CameraFrame(
                position=(0.25, 0.6, 0.0), rotation_wxyz=(1.0, 0.0, 0.0, 0.0)
            ),
        ],
    )


def test_to_dict_and_from_dict_round_trip():
    traj = make_sample_trajectory()
    d = traj.to_dict()
    restored = Trajectory.from_dict(d)

    assert restored.fps == traj.fps
    assert restored.resolution == traj.resolution
    assert restored.hfov_degrees == traj.hfov_degrees
    assert len(restored.frames) == len(traj.frames)
    for a, b in zip(restored.frames, traj.frames):
        assert a.position == b.position
        assert a.rotation_wxyz == b.rotation_wxyz


def test_save_and_load_json_round_trip():
    traj = make_sample_trajectory()

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "trajectory.json"
        traj.save(path)

        assert path.exists()
        raw = json.loads(path.read_text())
        assert raw["fps"] == 5.0
        assert raw["resolution"] == [256, 256]
        assert len(raw["frames"]) == 2

        restored = Trajectory.load(path)
        assert restored == traj


def test_greedy_nearest_neighbor_tour_visits_all_points_nearest_first():
    # Greedy order on a line from 0: 0 -> 10 -> 11 -> 12.
    points = [(0.0, 0.0, 0.0), (10.0, 0.0, 0.0), (11.0, 0.0, 0.0), (12.0, 0.0, 0.0)]

    order = greedy_nearest_neighbor_tour(points)

    assert sorted(order) == [0, 1, 2, 3]  # visits every point exactly once
    assert order == [0, 1, 2, 3]


def test_greedy_nearest_neighbor_tour_empty():
    assert greedy_nearest_neighbor_tour([]) == []


def test_resample_polyline_fixed_spacing_on_straight_segment():
    points = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)]

    resampled = resample_polyline(points, step=0.25)

    assert resampled[0] == (0.0, 0.0, 0.0)
    xs = [p[0] for p in resampled]
    assert xs == sorted(xs)
    for a, b in zip(xs[:-1], xs[1:]):
        assert abs((b - a) - 0.25) < 1e-9
    assert xs[-1] <= 1.0 + 1e-9


def test_resample_polyline_across_multiple_segments_is_continuous():
    points = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 0.0, 1.0)]

    resampled = resample_polyline(points, step=0.3)

    # Consecutive points are at most `step` apart and stay within the path bounds.
    for a, b in zip(resampled[:-1], resampled[1:]):
        assert math.dist(a, b) <= 0.3 + 1e-9

    # Total arc length covered should be close to the full path length (2.0),
    # i.e. samples actually progress all the way to the second segment.
    assert resampled[-1][2] > 0.5  # made real progress along the bent segment


def test_resample_polyline_short_input_passthrough():
    assert resample_polyline([], step=0.25) == []
    assert resample_polyline([(1.0, 2.0, 3.0)], step=0.25) == [(1.0, 2.0, 3.0)]


def test_yaw_facing_matches_yaw_to_rotation_wxyz_direction():
    # Rotating (0, 0, -1) by the yaw quaternion must give back the direction.
    directions = [(0.0, -1.0), (1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (1.0, -1.0)]

    for dx, dz in directions:
        norm = math.hypot(dx, dz)
        dx_n, dz_n = dx / norm, dz / norm

        yaw = yaw_facing(dx, dz)
        w, x, y, z = yaw_to_rotation_wxyz(yaw)

        # Quaternion-rotate (0, 0, -1) by (w, x, y, z).
        fx, fy, fz = 0.0, 0.0, -1.0
        # v' = v + 2*w*(q_v x v) + 2*(q_v x (q_v x v)), q_v = (x, y, z)
        qv = (x, y, z)
        cross1 = (
            qv[1] * fz - qv[2] * fy,
            qv[2] * fx - qv[0] * fz,
            qv[0] * fy - qv[1] * fx,
        )
        cross2 = (
            qv[1] * cross1[2] - qv[2] * cross1[1],
            qv[2] * cross1[0] - qv[0] * cross1[2],
            qv[0] * cross1[1] - qv[1] * cross1[0],
        )
        result = (
            fx + 2 * w * cross1[0] + 2 * cross2[0],
            fy + 2 * w * cross1[1] + 2 * cross2[1],
            fz + 2 * w * cross1[2] + 2 * cross2[2],
        )

        assert abs(result[0] - dx_n) < 1e-9, (dx, dz, result)
        assert abs(result[2] - dz_n) < 1e-9, (dx, dz, result)


def test_resample_polyline_by_count_exact_count_and_endpoints():
    points = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 0.0, 1.0)]

    for n in [1, 2, 3, 5, 10]:
        resampled = resample_polyline_by_count(points, n)
        assert len(resampled) == n
        if n >= 2:
            assert resampled[0] == points[0]
            assert resampled[-1] == points[-1]


def test_resample_polyline_by_count_even_arc_length_spacing():
    points = [(0.0, 0.0, 0.0), (10.0, 0.0, 0.0)]  # straight line, length 10
    resampled = resample_polyline_by_count(points, 5)

    dists = [math.dist(a, b) for a, b in zip(resampled[:-1], resampled[1:])]
    for d in dists:
        assert abs(d - dists[0]) < 1e-9  # evenly spaced on a straight line


def test_resample_polyline_by_count_single_point_repeats():
    assert resample_polyline_by_count([(1.0, 2.0, 3.0)], 4) == [(1.0, 2.0, 3.0)] * 4


def test_resample_polyline_by_count_zero_length_polyline_repeats_point():
    points = [(1.0, 1.0, 1.0), (1.0, 1.0, 1.0)]  # degenerate, no movement
    assert resample_polyline_by_count(points, 3) == [(1.0, 1.0, 1.0)] * 3


def test_resample_polyline_by_count_rejects_non_positive_n():
    try:
        resample_polyline_by_count([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)], 0)
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_compute_segment_frame_count_pure_walk():
    # 2m walk, no rotation, walk_step_m=0.25 -> 8 steps needed.
    n = compute_segment_frame_count(
        linear_delta_m=2.0, angular_delta_deg=0.0, walk_step_m=0.25, rotation_step_deg=3.0
    )
    assert n == 8


def test_compute_segment_frame_count_pure_rotation():
    # Same position (linear_delta=0), 90 degree turn, rotation_step_deg=3 -> 30 steps.
    n = compute_segment_frame_count(
        linear_delta_m=0.0, angular_delta_deg=90.0, walk_step_m=0.25, rotation_step_deg=3.0
    )
    assert n == 30


def test_compute_segment_frame_count_whichever_axis_dominates():
    # Long walk (needs 40 steps) but tiny turn (needs 1 step) -- walk dominates.
    n = compute_segment_frame_count(
        linear_delta_m=10.0, angular_delta_deg=2.0, walk_step_m=0.25, rotation_step_deg=3.0
    )
    assert n == 40

    # Tiny walk (needs 1 step) but huge turn (needs 60 steps) -- rotation dominates.
    n = compute_segment_frame_count(
        linear_delta_m=0.1, angular_delta_deg=180.0, walk_step_m=0.25, rotation_step_deg=3.0
    )
    assert n == 60


def test_compute_segment_frame_count_never_zero():
    # Two stops at (nearly) identical position AND orientation still get 1 frame.
    n = compute_segment_frame_count(
        linear_delta_m=0.0, angular_delta_deg=0.0, walk_step_m=0.25, rotation_step_deg=3.0
    )
    assert n == 1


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
