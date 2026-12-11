"""Per-instance semantic ids, so the semantic sensor can tell identical objects apart.

HSSD semantic ids are per template, a `semantic_id` in `scene_instance.json` is ignored, and
bulk-loaded objects cannot be edited at runtime. So we load the scene with `object_instances`
emptied, then add each kept object at runtime from a cloned template with its scale and
`semantic_id = INSTANCE_ID_OFFSET + stable_id` set (scale is read-only after instantiation).
"""

from __future__ import annotations

import json
import logging

from pathlib import Path

logger = logging.getLogger(__name__)

INSTANCE_ID_OFFSET = 100000

# semantic_id for "changed" objects (render_change_masks.py), above both category and instance ids.
CHANGE_SEMANTIC_ID = 1_000_000

DEFAULT_EMPTY_OBJECTS_DIR_NAME = "scenes-cd-empty-objects"


def parse_state_handle(handle: str) -> tuple[str, str]:
    """'102343992__state_00' -> ('102343992', 'state_00')."""
    scene_id, sep, state_name = handle.partition("__")
    if not sep:
        raise ValueError(f"Not a valid state handle (missing '__'): {handle}")
    return scene_id, state_name


def load_kept_stable_ids(meta_dir: Path, handle: str) -> set[int]:
    """Stable ids kept in a state, from its `objects_meta.json`."""
    scene_id, state_name = parse_state_handle(handle)
    meta_path = meta_dir / scene_id / f"{state_name}.objects_meta.json"
    meta = json.loads(meta_path.read_text())
    return {entry["stable_id"] for entry in meta}


def _empty_object_instances(scene_json: dict) -> dict:
    """Copy of `scene_json` with `object_instances` emptied; stage and lighting are kept."""
    empty = dict(scene_json)
    empty["object_instances"] = []
    return empty


def build_empty_objects_scene(
    scenes_cd_dir: Path,
    handle: str,
    cache_dir: Path,
) -> Path:
    """Write (or reuse) a state's scene_instance.json with no objects.

    Args:
        scenes_cd_dir: Directory of `<handle>.scene_instance.json` state files.
        handle: State handle, e.g. '102343992__state_00'.
        cache_dir: Where to write the emptied copy.

    Returns:
        Path of the copy, to load directly via `sim_cfg.scene_id`.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    cached_path = cache_dir / f"{handle}.scene_instance.json"
    if cached_path.exists():
        return cached_path

    scene_path = scenes_cd_dir / f"{handle}.scene_instance.json"
    scene_json = json.loads(scene_path.read_text())

    cached_path.write_text(json.dumps(_empty_object_instances(scene_json), indent=2))
    logger.info(f"Built empty-objects scene: {cached_path}")
    return cached_path


def build_empty_objects_original_scene(
    data_root: Path,
    scene_id: str,
    cache_dir: Path,
) -> Path:
    """Write (or reuse) an empty-objects copy of the original scene, for visibility planning.

    Args:
        data_root: HSSD data root containing `scenes/<scene_id>.scene_instance.json`.
        scene_id: Bare original scene id (e.g. '102343992').
        cache_dir: Where to write the emptied copy.

    Returns:
        Path to the emptied scene_instance.json.
    """
    from scene_targets import load_original_scene_json

    cache_dir.mkdir(parents=True, exist_ok=True)
    cached_path = cache_dir / f"{scene_id}__original.scene_instance.json"
    if cached_path.exists():
        return cached_path

    scene_json = load_original_scene_json(data_root, scene_id)
    cached_path.write_text(json.dumps(_empty_object_instances(scene_json), indent=2))
    logger.info(f"Built empty-objects original scene: {cached_path}")
    return cached_path


def add_instance_semantic_objects(
    sim,
    object_instances: list[dict],
    meta_entries: list[dict],
    semantic_id_overrides: dict[int, int] | None = None,
) -> None:
    """Add every kept object to `sim` at runtime with a per-instance semantic_id.

    Args:
        sim: A Simulator built from an empty-objects scene (`build_empty_objects_scene`).
        object_instances: The state's real `object_instances` (from `scenes-cd/`).
        meta_entries: The state's `objects_meta.json` entries, in the same order.
        semantic_id_overrides: `{stable_id: semantic_id}` replacing the default
            `INSTANCE_ID_OFFSET + stable_id`; render_change_masks.py uses it to mark changed
            objects with `CHANGE_SEMANTIC_ID`.

    Raises:
        ValueError: If object_instances and meta_entries have different
            lengths, or a referenced template can't be found.
    """
    import time

    import habitat_sim
    import magnum as mn
    import numpy as np

    if len(object_instances) != len(meta_entries):
        raise ValueError(
            f"object_instances ({len(object_instances)}) and meta_entries "
            f"({len(meta_entries)}) must correspond 1:1, in order."
        )

    otm = sim.get_object_template_manager()
    rom = sim.get_rigid_object_manager()
    semantic_id_overrides = semantic_id_overrides or {}

    start_time = time.time()
    for obj, meta_entry in zip(object_instances, meta_entries):
        stable_id = meta_entry["stable_id"]
        template_name = obj["template_name"]

        candidates = otm.get_template_handles(template_name)
        if not candidates:
            raise ValueError(
                f"Could not find a registered template for '{template_name}' "
                f"(stable_id {stable_id}); get_template_handles returned no candidates."
            )
        expected_name = f"{template_name}.object_config.json"
        exact = [h for h in candidates if Path(h).name == expected_name]
        # A few bare numeric template names (e.g. "3759") have no exact match; take the first
        # candidate, as habitat-sim's own scene loader does.
        base_handle = exact[0] if exact else candidates[0]

        attrs = otm.get_template_by_handle(base_handle)
        attrs.scale = mn.Vector3(*obj["non_uniform_scale"])
        attrs.semantic_id = semantic_id_overrides.get(stable_id, INSTANCE_ID_OFFSET + stable_id)
        # Place objects at the asset origin like scene loading does; the default COM-based
        # placement misplaces most HSSD objects.
        attrs.compute_COM_from_shape = False
        new_template_id = otm.register_template(attrs, f"instance_{stable_id}")

        managed_obj = rom.add_object_by_template_id(new_template_id)
        managed_obj.translation = np.array(obj["translation"], dtype=np.float32)
        w, x, y, z = obj["rotation"]
        managed_obj.rotation = mn.Quaternion(mn.Vector3(x, y, z), w)
        managed_obj.motion_type = habitat_sim.physics.MotionType.STATIC

    logger.info(
        f"Added {len(object_instances)} instance-semantic objects in "
        f"{time.time() - start_time:.1f}s"
    )
