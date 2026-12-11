"""Unit tests for coverage_debug.py coordinate and color helpers (no habitat-sim)."""

import sys

from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from coverage_debug import progress_color, world_xz_to_pixel  # noqa: E402


def test_world_xz_to_pixel_matches_manual_formula():
    lo_xz = (-20.5, -19.9)
    mpp = 0.05
    x, z = 3.4558, -10.909
    row, col = world_xz_to_pixel(x, z, lo_xz, mpp)
    assert row == int((z - lo_xz[1]) / mpp)
    assert col == int((x - lo_xz[0]) / mpp)


def test_world_xz_to_pixel_origin_maps_to_zero():
    lo_xz = (-5.0, -3.0)
    row, col = world_xz_to_pixel(-5.0, -3.0, lo_xz, 0.1)
    assert (row, col) == (0, 0)


def test_progress_color_matches_matplotlib_plasma_endpoints():
    import matplotlib

    for t in [0.0, 0.5, 1.0]:
        r, g, b, _a = matplotlib.colormaps["plasma"](t)
        expected = (int(round(r * 255)), int(round(g * 255)), int(round(b * 255)))
        assert progress_color(t) == expected


def test_progress_color_clamps_out_of_range():
    assert progress_color(-1.0) == progress_color(0.0)
    assert progress_color(2.0) == progress_color(1.0)


def test_progress_color_start_and_end_are_distinct():
    assert progress_color(0.0) != progress_color(1.0)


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
