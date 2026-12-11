"""Unit tests for visibility.py look_direction and yaw_pitch_grid (no habitat-sim)."""

import math
import sys

from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from visibility import (  # noqa: E402
    CandidateViewpoint,
    island_height_bands,
    look_direction,
    yaw_pitch_grid,
    yaw_pitch_to_rotation_wxyz,
)


def approx_eq(a: float, b: float, tol: float = 1e-9) -> bool:
    return abs(a - b) < tol


def rotate_vector_by_quaternion_wxyz(
    q: tuple[float, float, float, float], v: tuple[float, float, float]
) -> tuple[float, float, float]:
    """v' = q * v * q^-1, via the standard quaternion-vector sandwich product
    (v treated as a pure quaternion (0, vx, vy, vz)). Self-contained (no
    shared helper) so this test doesn't depend on render_trajectory.py's
    quat_to_rotation_matrix staying import-safe."""
    w, x, y, z = q
    vx, vy, vz = v
    # q * (0, v)
    tw = -x * vx - y * vy - z * vz
    tx = w * vx + y * vz - z * vy
    ty = w * vy - x * vz + z * vx
    tz = w * vz + x * vy - y * vx
    # (q * v) * q^-1, q^-1 = (w, -x, -y, -z) for a unit quaternion
    rx = tw * -x + tx * w + ty * -z - tz * -y
    ry = tw * -y - tx * -z + ty * w + tz * -x
    rz = tw * -z + tx * -y - ty * -x + tz * w
    return (rx, ry, rz)


def test_look_direction_identity_faces_negative_z():
    dx, dy, dz = look_direction(0.0, 0.0)
    assert approx_eq(dx, 0.0)
    assert approx_eq(dy, 0.0)
    assert approx_eq(dz, -1.0)


def test_look_direction_yaw_quarter_turn_faces_negative_x():
    # yaw = pi/2 rotates counterclockwise viewed from above (matches
    # trajectories.py's yaw_to_rotation_wxyz/yaw_facing convention).
    dx, dy, dz = look_direction(math.pi / 2, 0.0)
    assert approx_eq(dx, -1.0)
    assert approx_eq(dy, 0.0)
    assert approx_eq(dz, 0.0, tol=1e-9)


def test_look_direction_positive_pitch_tilts_upward():
    dx, dy, dz = look_direction(0.0, math.radians(30))
    assert dy > 0.0
    assert approx_eq(dy, math.sin(math.radians(30)))


def test_look_direction_negative_pitch_tilts_downward():
    dx, dy, dz = look_direction(0.0, math.radians(-30))
    assert dy < 0.0


def test_look_direction_is_unit_length():
    for yaw_deg in [0, 37, 90, 180, 271]:
        for pitch_deg in [-45, -10, 0, 10, 45]:
            dx, dy, dz = look_direction(math.radians(yaw_deg), math.radians(pitch_deg))
            norm = math.sqrt(dx * dx + dy * dy + dz * dz)
            assert approx_eq(norm, 1.0, tol=1e-6)


def test_yaw_pitch_grid_count_and_spacing():
    grid = yaw_pitch_grid(yaw_count=8, pitch_degrees=(-20.0, 0.0, 20.0))
    assert len(grid) == 8 * 3

    yaws = sorted({yaw for yaw, _ in grid})
    assert len(yaws) == 8
    expected_step = 2 * math.pi / 8
    for a, b in zip(yaws, yaws[1:]):
        assert approx_eq(b - a, expected_step, tol=1e-9)

    pitches = sorted({pitch for _, pitch in grid})
    assert len(pitches) == 3
    assert approx_eq(pitches[0], math.radians(-20.0))
    assert approx_eq(pitches[1], 0.0)
    assert approx_eq(pitches[2], math.radians(20.0))


def test_yaw_pitch_grid_default_matches_old_look_around_steps():
    grid = yaw_pitch_grid()
    assert len({yaw for yaw, _ in grid}) == 8


def test_yaw_pitch_to_rotation_wxyz_matches_look_direction():
    for yaw_deg in [0, 37, 90, 145, 200, 271, 333]:
        for pitch_deg in [-20, -10, 0, 10, 20]:
            yaw_rad = math.radians(yaw_deg)
            pitch_rad = math.radians(pitch_deg)
            q = yaw_pitch_to_rotation_wxyz(yaw_rad, pitch_rad)
            rotated = rotate_vector_by_quaternion_wxyz(q, (0.0, 0.0, -1.0))
            expected = look_direction(yaw_rad, pitch_rad)
            for a, b in zip(rotated, expected):
                assert approx_eq(a, b, tol=1e-9), (yaw_deg, pitch_deg, rotated, expected)


def test_candidate_viewpoint_position_is_floor_position_plus_eye_height():
    # Pins the dataclass's contract: .position and .floor_position must be
    # independently, exactly settable (never one derived from the other by
    # guessing an eye_height_m elsewhere -- see coverage_routing.py's
    # docstrings for why that's unsafe: snapping an eye-height point onto
    # the navmesh picks the wrong island 28/40 times on scene 102343992).
    floor = (3.0, 0.5, -7.0)
    eye_height_m = 1.5
    eye = (floor[0], floor[1] + eye_height_m, floor[2])
    c = CandidateViewpoint(index=0, position=eye, floor_position=floor, yaw_rad=0.0, pitch_rad=0.0)

    assert c.floor_position == floor
    assert c.position == eye
    assert approx_eq(c.position[1] - c.floor_position[1], eye_height_m)
    assert c.position[0] == c.floor_position[0]
    assert c.position[2] == c.floor_position[2]


class _FakePathFinder:
    """Minimal stand-in for habitat_sim.PathFinder's one method
    island_height_bands needs, so the height-band derivation can be tested
    without a real sim/navmesh."""

    def __init__(self, vertex_ys):
        self._vertex_ys = vertex_ys

    def build_navmesh_vertices(self, island_index):
        del island_index
        return [(0.0, y, 0.0) for y in self._vertex_ys]


def test_island_height_bands_recovers_multiple_well_separated_bands():
    # A split-level island (small connector stairs, e.g. scene 102343992)
    # has vertices clustered at two floor heights far apart -- the bands
    # returned must include both, not just one representative height. This
    # is the mechanism that fixes candidate-viewpoint generation snapping
    # zero points on scenes where a single fixed query height (formerly the
    # navmesh's global bounds minimum) misses the island's actual floor(s)
    # entirely (Recast's findNearestPoly vertical search is only +/-4m).
    ys = [0.05, 0.06, 0.07, 0.08] + [3.05, 3.06, 3.07]
    fake_pf = _FakePathFinder(ys)

    bands = island_height_bands(fake_pf, island_index=0, height_band_size=0.2)

    assert len(bands) == 2
    low, high = bands
    assert 0.0 <= low <= 0.2
    assert 2.9 <= high <= 3.2


def test_island_height_bands_single_band_when_vertices_are_close():
    ys = [0.02, 0.05, 0.08, 0.09]
    fake_pf = _FakePathFinder(ys)

    bands = island_height_bands(fake_pf, island_index=0, height_band_size=0.2)

    assert len(bands) == 1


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
