"""Unit tests for visibility.decode_visible_stable_ids (no habitat-sim)."""

import sys

from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from instance_semantics import INSTANCE_ID_OFFSET  # noqa: E402
from visibility import decode_visible_stable_ids  # noqa: E402


def make_semantic_image(regions: list[tuple[int, int]], shape=(100, 100)) -> np.ndarray:
    """Build a synthetic semantic image with `count` pixels set to `value`
    for each (value, count) in `regions` (rest filled with 0, a stand-in
    "background/category-level" id below INSTANCE_ID_OFFSET)."""
    img = np.zeros(shape, dtype=np.int32)
    flat = img.reshape(-1)
    offset = 0
    for value, count in regions:
        flat[offset : offset + count] = value
        offset += count
    assert offset <= flat.size, "test regions don't fit in the image"
    return flat.reshape(shape)


def test_decode_visible_stable_ids_basic():
    img = make_semantic_image(
        [
            (INSTANCE_ID_OFFSET + 5, 200),
            (INSTANCE_ID_OFFSET + 12, 80),
        ]
    )
    visible = decode_visible_stable_ids(img, min_pixels=50)
    assert visible == {5: 200, 12: 80}


def test_decode_visible_stable_ids_ignores_non_instance_ids():
    img = make_semantic_image(
        [
            (3, 500),  # category-level id, below INSTANCE_ID_OFFSET
            (INSTANCE_ID_OFFSET + 7, 100),
        ]
    )
    visible = decode_visible_stable_ids(img, min_pixels=50)
    assert visible == {7: 100}
    assert 3 not in visible


def test_decode_visible_stable_ids_respects_min_pixels_threshold():
    img = make_semantic_image(
        [
            (INSTANCE_ID_OFFSET + 1, 49),  # just below threshold
            (INSTANCE_ID_OFFSET + 2, 50),  # exactly at threshold
            (INSTANCE_ID_OFFSET + 3, 51),  # just above threshold
        ]
    )
    visible = decode_visible_stable_ids(img, min_pixels=50)
    assert 1 not in visible
    assert visible[2] == 50
    assert visible[3] == 51


def test_decode_visible_stable_ids_empty_when_nothing_visible():
    img = make_semantic_image([(0, 10000)])
    assert decode_visible_stable_ids(img, min_pixels=50) == {}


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
