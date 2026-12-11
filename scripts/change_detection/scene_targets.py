"""Per-object target points that a coverage trajectory must observe.

Targets come from the original scene, never a sampled state: every state is a subset of it, so
one plan covers all states. Each object is one point, its world-space `translation`.
"""

from __future__ import annotations

import json
import sys

from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from indoor_regions import scene_id_from_handle  # noqa: E402
from sample_scene_states import matches_template_id  # noqa: E402


@dataclass
class SceneTarget:
    stable_id: int
    template_name: str
    position: tuple[float, float, float]


def load_original_scene_json(data_root: Path, scene_handle_or_id: str) -> dict:
    """Load the original scene JSON from a scene id or a state handle ("<id>__state_NN")."""
    scene_id = scene_id_from_handle(scene_handle_or_id)
    scene_path = data_root / "scenes" / f"{scene_id}.scene_instance.json"
    return json.loads(scene_path.read_text())


def extract_scene_targets(
    scene_json: dict, opening_ids: set[str] | None = None
) -> list[SceneTarget]:
    """Build the target list from a scene's `object_instances`.

    Args:
        scene_json: A loaded scene_instance.json dict (see
            `load_original_scene_json`).
        opening_ids: Door/window template ids to exclude; `None` keeps everything.

    Returns:
        One SceneTarget per kept object; `stable_id` is its index in `object_instances`, the
        same id `sample_scene_states.py` uses.
    """
    targets = []
    for idx, obj in enumerate(scene_json["object_instances"]):
        template_name = obj["template_name"]
        if opening_ids is not None and matches_template_id(template_name, opening_ids):
            continue
        targets.append(
            SceneTarget(
                stable_id=idx,
                template_name=template_name,
                position=tuple(float(v) for v in obj["translation"]),
            )
        )
    return targets
