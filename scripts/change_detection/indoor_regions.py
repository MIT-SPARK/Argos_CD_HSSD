"""Indoor/outdoor classification from HSSD's `region_annotations` polygons.

habitat-sim does not load HSSD regions into `sim.semantic_scene`, so points are tested against
the raw `semantics/scenes/<id>.semantic_config.json`. Used to keep spawn points and trajectories
inside the house: the largest navmesh island is often the yard.
"""

from __future__ import annotations

import json
import random

from pathlib import Path

# Region labels that are NOT indoors. Doors/hallways/entryways etc. are treated
# as indoors even though they lead outside eventually.
OUTDOOR_LABELS = {
    "outdoor",
    "porch/terrace/deck/driveway",
    "balcony",
}

# Whitelist for where a trajectory/capture session should *start*. The agent is
# free to walk into a garage/bathroom/closet/etc. during a session -- it just
# shouldn't spawn there or outdoors.
CORE_LIVING_LABELS = {
    "bedroom",
    "living room",
    "kitchen",
    "dining room",
    "dining booth",
    "hallway",
    "familyroom",
    "lounge",
    "office",
    "entryway/foyer/lobby",
    "tv",
    "rec/game",
    "library",
    "classroom",
    "meetingroom/conferenceroom",
    "other room",
}

_HEIGHT_TOLERANCE_M = 0.5


def derive_pathfinder_seed(seed: int, tag: str) -> int:
    """Deterministic `pf.seed(...)` value from a base seed and a tag.

    `PathFinder.seed(0)` and `seed(1)` give the same first draw, so seeds are hashed apart; the tag
    (via `zlib.crc32`, stable across processes) decorrelates different callers.
    """
    import zlib

    tag_hash = zlib.crc32(tag.encode("utf-8"))
    mixed = (seed * 2654435761 + tag_hash) & 0xFFFFFFFF
    return (mixed * 2654435761 + 1) & 0xFFFFFFFF


def scene_id_from_handle(scene_handle: str) -> str:
    """Scene id from a state handle ("102343992__state_00" -> "102343992")."""
    return scene_handle.split("__")[0]


def load_regions(data_root: Path, scene_id: str) -> list[dict]:
    """Load `region_annotations` for a scene, or `[]` if none are on disk."""
    semantic_config_path = (
        data_root / "semantics" / "scenes" / f"{scene_id}.semantic_config.json"
    )
    if not semantic_config_path.exists():
        return []
    return json.loads(semantic_config_path.read_text()).get("region_annotations", [])


def region_contains(
    point: tuple[float, float, float], region: dict, height_tolerance_m: float = _HEIGHT_TOLERANCE_M
) -> bool:
    """Whether world point (x, y, z) is inside a region: height band, then point-in-polygon on (x, z)."""
    x, y, z = point
    if not (
        region["floor_height"] - height_tolerance_m
        <= y
        <= region["floor_height"] + region["extrusion_height"]
    ):
        return False

    poly = region["poly_loop"]
    inside = False
    n = len(poly)
    for i in range(n):
        x1, _, z1 = poly[i]
        x2, _, z2 = poly[(i + 1) % n]
        if (z1 > z) != (z2 > z):
            x_intersect = (x2 - x1) * (z - z1) / (z2 - z1) + x1
            if x < x_intersect:
                inside = not inside
    return inside


def classify_point(point: tuple[float, float, float], regions: list[dict]) -> set[str]:
    """Labels of every region containing `point`."""
    return {r["label"] for r in regions if region_contains(point, r)}


def is_indoor(point: tuple[float, float, float], regions: list[dict]) -> bool:
    """True if `point` is in a non-outdoor region, or if the scene has no regions."""
    if not regions:
        return True
    labels = classify_point(point, regions)
    return bool(labels) and not labels.issubset(OUTDOOR_LABELS)


def is_core_living(point: tuple[float, float, float], regions: list[dict]) -> bool:
    """True if `point` is inside at least one CORE_LIVING_LABELS region."""
    return bool(classify_point(point, regions) & CORE_LIVING_LABELS)


def pick_indoor_island(
    pathfinder,
    regions: list[dict],
    samples: int = 200,
    rng: int | None = None,
) -> int:
    """Pick the island maximizing `area * indoor_fraction` (sampled with `samples` points).

    Falls back to the largest island if `regions` is empty or no island is indoors.

    Args:
        pathfinder: A loaded habitat_sim PathFinder.
        regions: The scene's `region_annotations` (`load_regions`).
        samples: Points sampled per island.
        rng: Seeds the pathfinder RNG (see `derive_pathfinder_seed`); None leaves it as is.

    Returns:
        Island index for the trajectory.

    Raises:
        RuntimeError: If the pathfinder has no islands at all.
    """
    if rng is not None:
        pathfinder.seed(derive_pathfinder_seed(rng, "pick_indoor_island"))
    num_islands = pathfinder.num_islands
    if num_islands <= 0:
        raise RuntimeError("Navmesh has no islands.")

    if not regions:
        return max(range(num_islands), key=pathfinder.island_area)

    best_island = None
    best_score = -1.0
    for island in range(num_islands):
        area = pathfinder.island_area(island)
        indoor_hits = 0
        for _ in range(samples):
            point = pathfinder.get_random_navigable_point(island_index=island)
            if is_indoor(tuple(float(v) for v in point), regions):
                indoor_hits += 1
        score = area * (indoor_hits / samples)
        if score > best_score:
            best_score = score
            best_island = island

    if best_score <= 0.0:
        return max(range(num_islands), key=pathfinder.island_area)

    return best_island


def sample_indoor_start_point(
    pathfinder,
    regions: list[dict],
    island_index: int,
    rng: int | None = None,
    attempts: int = 500,
) -> tuple[float, float, float]:
    """Rejection-sample a start point on `island_index`.

    Prefers a `CORE_LIVING_LABELS` room, then any indoor region, then any point on the island.

    Args:
        pathfinder: A loaded habitat_sim PathFinder.
        regions: The scene's `region_annotations`; if empty, the first sample is returned.
        island_index: Island to sample on.
        rng: Seeds the pathfinder RNG (see `derive_pathfinder_seed`); None leaves it as is.
        attempts: Number of samples drawn.

    Returns:
        A navigable (x, y, z) point on `island_index`.
    """
    if rng is not None:
        pathfinder.seed(derive_pathfinder_seed(rng, "sample_indoor_start_point"))

    if not regions:
        point = pathfinder.get_random_navigable_point(island_index=island_index)
        return tuple(float(v) for v in point)

    fallback_indoor = None
    fallback_any = None
    for _ in range(attempts):
        point = pathfinder.get_random_navigable_point(island_index=island_index)
        point = tuple(float(v) for v in point)
        if fallback_any is None:
            fallback_any = point
        if is_core_living(point, regions):
            return point
        if fallback_indoor is None and is_indoor(point, regions):
            fallback_indoor = point

    if fallback_indoor is not None:
        return fallback_indoor
    return fallback_any
