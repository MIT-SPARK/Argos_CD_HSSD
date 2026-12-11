"""Cache of asset-local AABBs for HSSD object templates (`scenes-cd-meta/object_bboxes.json`).

HSSD ships no per-template bounding box, so `support_graph.py` gets them by instantiating each
template once in habitat-sim (with `compute_COM_from_shape = False`, so the box is in the frame
scene placement uses). Building is incremental, and only `build_bbox_cache` needs habitat_sim.

Notes:
- `get_template_handles` matches substrings, so `select_exact_handle` requires the exact
  `<name>.object_config.json`.
- Templates with no config ("3759", "3760", "5804") are stored under `__unresolvable__`.
- Some templates crash habitat-sim natively, so `main()` measures batches in subprocesses,
  bisecting failed batches; templates that crash alone go under `__crashed__`.

Usage:
    python object_bboxes.py --scene-id 102343992
    python object_bboxes.py --split train
    python object_bboxes.py --all
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
import tempfile

from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

DEFAULT_DATA_ROOT = (
    Path(__file__).resolve().parents[2] / "data" / "scene_datasets" / "hssd-hab"
)

_UNRESOLVABLE_KEY = "__unresolvable__"
_CRASHED_KEY = "__crashed__"
_WORKER_FLAG = "--_worker"


def default_cache_path(data_root: Path) -> Path:
    return data_root / "scenes-cd-meta" / "object_bboxes.json"


_META_KEYS = (_UNRESOLVABLE_KEY, _CRASHED_KEY)


def load_bbox_cache(path: Path) -> dict[str, tuple[list[float], list[float]]]:
    """Load the {template_name: (min_xyz, max_xyz)} bbox cache, or {} if absent."""
    if not path.exists():
        return {}
    raw = json.loads(path.read_text())
    return {
        name: (entry["min"], entry["max"])
        for name, entry in raw.items()
        if name not in _META_KEYS
    }


def load_unresolvable_templates(path: Path) -> set[str]:
    """Templates that cannot be measured: `__unresolvable__` plus `__crashed__`."""
    if not path.exists():
        return set()
    raw = json.loads(path.read_text())
    return set(raw.get(_UNRESOLVABLE_KEY, [])) | set(raw.get(_CRASHED_KEY, []))


def load_crashed_templates(path: Path) -> set[str]:
    """Load the set of template names known to crash the renderer when measured."""
    if not path.exists():
        return set()
    raw = json.loads(path.read_text())
    return set(raw.get(_CRASHED_KEY, []))


def save_bbox_cache(
    path: Path,
    cache: dict[str, tuple[list[float], list[float]]],
    unresolvable: set[str] | None = None,
    crashed: set[str] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    serializable = {
        name: {"min": list(bmin), "max": list(bmax)}
        for name, (bmin, bmax) in cache.items()
    }
    if unresolvable:
        serializable[_UNRESOLVABLE_KEY] = sorted(unresolvable)
    if crashed:
        serializable[_CRASHED_KEY] = sorted(crashed)
    path.write_text(json.dumps(serializable, indent=2, sort_keys=True))


def collect_template_names(scene_paths: list[Path]) -> set[str]:
    """Every distinct `template_name` used across a set of scene_instance.json files."""
    names: set[str] = set()
    for scene_path in scene_paths:
        scene_json = json.loads(scene_path.read_text())
        for obj in scene_json["object_instances"]:
            names.add(obj["template_name"])
    return names


def select_exact_handle(handles: list[str], name: str) -> str | None:
    """The handle whose basename is exactly `<name>.object_config.json`, or None."""
    target = f"{name}.object_config.json"
    for handle in handles:
        if Path(handle).name == target:
            return handle
    return None


def build_bbox_cache(
    data_root: Path,
    template_names: set[str],
    existing_cache: dict[str, tuple[list[float], list[float]]] | None = None,
) -> tuple[dict[str, tuple[list[float], list[float]]], set[str]]:
    """Measure local AABBs for templates missing from `existing_cache` (needs habitat_sim).

    Args:
        data_root: HSSD data root.
        template_names: Template names to make sure are cached.
        existing_cache: Entries already measured.

    Returns:
        (cache, unresolvable): the merged `{name: (min_xyz, max_xyz)}` and the names with no exact
        config.
    """
    import habitat_sim
    from habitat_sim.utils.settings import default_sim_settings, make_cfg

    cache = dict(existing_cache or {})
    missing = sorted(name for name in template_names if name not in cache)
    unresolvable: set[str] = set()
    if not missing:
        logger.info("All %d requested templates already cached.", len(template_names))
        return cache, unresolvable

    logger.info("Measuring %d uncached template(s)...", len(missing))

    settings = dict(default_sim_settings)
    settings["scene"] = "NONE"
    settings["scene_dataset_config_file"] = str(
        data_root / "hssd-hab.scene_dataset_config.json"
    )
    sim = habitat_sim.Simulator(make_cfg(settings))
    try:
        otm = sim.get_object_template_manager()
        rom = sim.get_rigid_object_manager()

        for name in missing:
            candidates = otm.get_template_handles(name)
            handle = select_exact_handle(candidates, name)
            if handle is None:
                logger.warning(
                    "No exact template match for %r (%d substring candidate(s)), "
                    "treating as unresolvable.",
                    name,
                    len(candidates),
                )
                unresolvable.add(name)
                continue

            attrs = otm.get_template_by_handle(handle)
            attrs.compute_COM_from_shape = False
            clone_handle = f"{handle}__bbox_probe"
            otm.register_template(attrs, clone_handle)

            obj = rom.add_object_by_template_handle(clone_handle)
            bb = obj.root_scene_node.cumulative_bb
            cache[name] = (list(bb.min), list(bb.max))
            rom.remove_object_by_id(obj.object_id)

    finally:
        sim.close()

    return cache, unresolvable


def _run_worker(data_root: Path, in_path: Path, out_path: Path) -> None:
    """Subprocess entry point (`--_worker`): measure one batch and write the results JSON.

    The output file only exists if the worker finished, so a crash is detected by its absence.
    """
    template_names = set(json.loads(in_path.read_text()))
    cache, unresolvable = build_bbox_cache(data_root, template_names, existing_cache={})
    out_path.write_text(
        json.dumps(
            {
                "cache": {k: {"min": v[0], "max": v[1]} for k, v in cache.items()},
                "unresolvable": sorted(unresolvable),
            }
        )
    )


def _measure_batch_isolated(
    data_root: Path, batch: set[str], timeout_s: float = 120.0
) -> tuple[dict[str, tuple[list[float], list[float]]], set[str], set[str]]:
    """Measure a batch in a subprocess; on a crash or timeout, bisect and retry each half.

    Returns:
        (cache, unresolvable, crashed), where `crashed` holds templates that fail even alone.
    """
    with tempfile.TemporaryDirectory() as tmp:
        in_path = Path(tmp) / "in.json"
        out_path = Path(tmp) / "out.json"
        in_path.write_text(json.dumps(sorted(batch)))

        try:
            proc = subprocess.run(
                [sys.executable, __file__, _WORKER_FLAG, str(data_root), str(in_path), str(out_path)],
                timeout=timeout_s,
                capture_output=True,
            )
        except subprocess.TimeoutExpired:
            proc = None

        if proc is not None and proc.returncode == 0 and out_path.exists():
            result = json.loads(out_path.read_text())
            cache = {k: (v["min"], v["max"]) for k, v in result["cache"].items()}
            return cache, set(result["unresolvable"]), set()

    # Crashed or timed out.
    if len(batch) == 1:
        (name,) = batch
        logger.warning(
            "Template %r crashed the renderer in isolation, marking as "
            "__crashed__ and skipping.",
            name,
        )
        return {}, set(), {name}

    ordered = sorted(batch)
    mid = len(ordered) // 2
    left, right = set(ordered[:mid]), set(ordered[mid:])
    logger.warning(
        "Batch of %d crashed/timed out, bisecting into %d + %d and retrying...",
        len(batch),
        len(left),
        len(right),
    )
    cache_l, unresolvable_l, crashed_l = _measure_batch_isolated(
        data_root, left, timeout_s=timeout_s
    )
    cache_r, unresolvable_r, crashed_r = _measure_batch_isolated(
        data_root, right, timeout_s=timeout_s
    )
    return (
        {**cache_l, **cache_r},
        unresolvable_l | unresolvable_r,
        crashed_l | crashed_r,
    )


def main() -> None:
    from sample_scene_states import resolve_scene_ids  # local import, no habitat_sim

    parser = argparse.ArgumentParser(description=__doc__)
    scope = parser.add_mutually_exclusive_group(required=True)
    scope.add_argument(
        "--scene-id", action="append", help="HSSD scene id (repeatable)."
    )
    scope.add_argument("--split", help="Scene split (train or val) from configs/scene_cd_splits.yaml.")
    scope.add_argument(
        "--all", action="store_true", help="Process every scene under data/scenes."
    )
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument(
        "--cache-path",
        type=Path,
        default=None,
        help="Cache file location (default: <data-root>/scenes-cd-meta/object_bboxes.json).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=200,
        help="Measure templates in batches of this size, each in its own "
        "crash-isolated subprocess, saving the cache to disk after each "
        "batch. A crash (e.g. a native core dump from a bad asset -- has "
        "happened in practice) triggers bisection of just that batch to "
        "isolate and skip the individual crashing template(s) -- see "
        "--no-isolate-crashes to disable this and fail the batch instead.",
    )
    parser.add_argument(
        "--no-isolate-crashes",
        dest="isolate_crashes",
        action="store_false",
        default=True,
        help="Run each batch in-process instead of in a subprocess. Faster "
        "(no subprocess/dataset-reload overhead per batch) but a crash then "
        "kills the whole run with no progress saved for that batch, and "
        "no automatic skip-and-continue.",
    )
    parser.add_argument(
        "--batch-timeout-s",
        type=float,
        default=120.0,
        help="Per-subprocess timeout when --isolate-crashes (default); a "
        "hang (not just a crash) is treated the same as a crash and bisected.",
    )
    args = parser.parse_args()

    cache_path = args.cache_path or default_cache_path(args.data_root)

    scene_ids = resolve_scene_ids(args.data_root, args.scene_id, args.split, args.all)
    scenes_dir = args.data_root / "scenes"
    scene_paths = [
        scenes_dir / f"{scene_id}.scene_instance.json" for scene_id in scene_ids
    ]
    scene_paths = [p for p in scene_paths if p.exists()]

    template_names = collect_template_names(scene_paths)
    logger.info(
        "%d scene(s) -> %d distinct template names.",
        len(scene_paths),
        len(template_names),
    )

    cache = load_bbox_cache(cache_path)
    crashed = load_crashed_templates(cache_path)
    unresolvable = load_unresolvable_templates(cache_path) - crashed  # no-config only
    todo = sorted(template_names - set(cache) - unresolvable - crashed)
    logger.info(
        "%d template(s) already resolved (%d unresolvable, %d crashed), "
        "%d to measure in batches of %d.",
        len(template_names) - len(todo),
        len(unresolvable),
        len(crashed),
        len(todo),
        args.batch_size,
    )

    for start in range(0, len(todo), args.batch_size):
        batch = set(todo[start : start + args.batch_size])
        logger.info(
            "Batch %d-%d/%d...",
            start,
            min(start + args.batch_size, len(todo)),
            len(todo),
        )
        if args.isolate_crashes:
            batch_cache, batch_unresolvable, batch_crashed = _measure_batch_isolated(
                args.data_root, batch, timeout_s=args.batch_timeout_s
            )
            cache.update(batch_cache)
            crashed |= batch_crashed
        else:
            cache, batch_unresolvable = build_bbox_cache(
                args.data_root, batch, existing_cache=cache
            )
        unresolvable |= batch_unresolvable
        save_bbox_cache(cache_path, cache, unresolvable=unresolvable, crashed=crashed)

    logger.info(
        "Wrote %d cached bboxes (%d unresolvable, %d crashed) -> %s",
        len(cache),
        len(unresolvable),
        len(crashed),
        cache_path,
    )


if __name__ == "__main__":
    if _WORKER_FLAG in sys.argv:
        # Internal subprocess mode used by `_measure_batch_isolated`.
        _idx = sys.argv.index(_WORKER_FLAG)
        _run_worker(
            Path(sys.argv[_idx + 1]), Path(sys.argv[_idx + 2]), Path(sys.argv[_idx + 3])
        )
    else:
        main()
