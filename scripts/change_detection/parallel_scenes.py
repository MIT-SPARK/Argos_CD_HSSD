"""Run a per-scene worker over many scenes, up to `jobs` at a time.

Each scene runs in its own `spawn`ed process, so a native habitat-sim crash (some HSSD scenes
abort in Magnum) only loses that scene. `multiprocessing.Pool` is avoided because one dead worker
breaks the whole pool. `worker_fn` must accept a `process_index` keyword (its tqdm line).
"""

from __future__ import annotations

import logging
import multiprocessing
import signal
import time
import traceback
from pathlib import Path
from typing import Any, Callable

from tqdm import tqdm


def _worker_entrypoint(
    worker_fn: Callable[..., None],
    error_queue: multiprocessing.Queue,
    args: tuple[Any, ...],
    slot: int,
) -> None:
    """Child-process entry point; sends a Python traceback to the parent before re-raising."""
    try:
        worker_fn(*args, process_index=slot)
    except Exception:
        error_queue.put(traceback.format_exc())
        raise


def _harvest_process(
    proc: multiprocessing.Process,
    error_queue: multiprocessing.Queue,
) -> str | None:
    """Reap a finished process; return its error string, or None on success."""
    # Drain the queue before join() so a pending traceback can't block the child's exit.
    tb_text = None
    while proc.is_alive() or not error_queue.empty():
        try:
            tb_text = error_queue.get(timeout=0.2)
            break
        except Exception:
            pass
    proc.join()

    if proc.exitcode == 0:
        return None
    if proc.exitcode is not None and proc.exitcode < 0:
        sig = signal.Signals(-proc.exitcode)
        return f"crashed with signal {sig.name} ({-proc.exitcode})"
    if tb_text:
        return tb_text
    return f"exited with code {proc.exitcode} (no traceback captured -- see logs above)"


def run_scenes_parallel(
    scene_ids: list[str],
    worker_fn: Callable[..., None],
    args_for_scene: Callable[[str], tuple[Any, ...]],
    jobs: int,
    error_log_path: Path,
    logger: logging.Logger,
    desc: str | None = None,
) -> list[tuple[str, str]]:
    """Run `worker_fn(*args_for_scene(scene_id), process_index=slot)` for every scene.

    Returns `[(scene_id, error), ...]`; each failure is also appended to `error_log_path` as it
    happens.
    """
    mp_ctx = multiprocessing.get_context("spawn")
    failed_scenes: list[tuple[str, str]] = []
    num_slots = max(1, jobs)

    pending = list(scene_ids)
    running: dict[multiprocessing.Process, tuple[str, multiprocessing.Queue, int]] = {}
    # One terminal line per running scene; the overall bar sits below them.
    free_slots = set(range(num_slots))
    pbar = tqdm(total=len(scene_ids), desc=desc, position=num_slots)
    try:
        while pending or running:
            while pending and len(running) < num_slots:
                scene_id = pending.pop(0)
                slot = min(free_slots)
                free_slots.discard(slot)
                logger.info(f"Scene {scene_id}: starting.")
                error_queue: multiprocessing.Queue = mp_ctx.Queue()
                proc = mp_ctx.Process(
                    target=_worker_entrypoint,
                    args=(worker_fn, error_queue, args_for_scene(scene_id), slot),
                )
                proc.start()
                running[proc] = (scene_id, error_queue, slot)

            finished = [p for p in running if p.exitcode is not None]
            if not finished:
                time.sleep(0.2)
                continue

            for proc in finished:
                scene_id, error_queue, slot = running.pop(proc)
                free_slots.add(slot)
                error = _harvest_process(proc, error_queue)
                pbar.update(1)
                if error is not None:
                    logger.error(f"Scene {scene_id}: {error}, skipping.")
                    failed_scenes.append((scene_id, error))
                    with error_log_path.open("a") as f:
                        f.write(f"{scene_id}\t{error}\n")
    finally:
        pbar.close()

    return failed_scenes
