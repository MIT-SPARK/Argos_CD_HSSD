"""Coverage-planning walkthrough, one `# %%` cell per step (jupytext percent format).

Run the cells in order in the `hssd` env (or `python notebook_coverage_plan.py`). Images are
written to `<repo>/coverage_plan_debug/`.
"""

# %%
# %load_ext autoreload
# %autoreload 2
from __future__ import annotations

import json
import logging
import sys
import time

from pathlib import Path

import numpy as np

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

_SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPT_DIR))

REPO_ROOT = _SCRIPT_DIR.parents[1]
DATA_ROOT = REPO_ROOT / "data/scene_datasets/hssd-hab"
OUT_DIR = REPO_ROOT / "coverage_plan_debug"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SCENE_ID = "103997478_171030528" # "103997478_171030528" #"102343992" # 103997478_171030528

# Planning parameters (the release values are in configs/hssd_cd_default.yaml).
SPACING_M = 1.5
YAW_COUNT = 8
PITCH_DEGREES = (-20.0, 0.0, 20.0)
EYE_HEIGHT_M = 1.5
MIN_PIXELS = 50
TARGET_FRACTION = 0.9
MAX_EXTRA = 200
METERS_PER_PIXEL = 0.05
USE_ORTOOLS_SET_COVER = True
USE_ORTOOLS_ROUTING = False

# Step 5 params.
PAIR_STATE_INDICES = (0, 1)  # default: state_00 vs state_01
WALK_STEP_M = 0.15  # for trajectory assembly (smaller = smoother, but more frames)
ROTATION_STEP_DEGREES = 10.0  # for trajectory assembly (smaller = smoother, but more frames)
RESOLUTION = (256, 256)  # for trajectory assembly  
FPS = 30.0  # for trajectory assembly
FACE_FORWARD_BEFORE_MOVE = True  # for trajectory assembly

# %%
# ---------------------------------------------------------------------------
# Step 1: targets + candidate viewpoints.
# ---------------------------------------------------------------------------
from indoor_regions import load_regions, pick_indoor_island
from sample_scene_states import load_opening_template_ids
from scene_targets import extract_scene_targets, load_original_scene_json
from visibility import (
    build_visibility_sim,
    compute_indoor_topdown_grid_multi,
    compute_visibility_matrix,
    generate_candidate_viewpoints,
)
from coverage_planner import (
    CoveragePlan,
    augment_for_floor_coverage,
    select_covering_viewpoints,
)
from coverage_routing import plan_coverage_route
from coverage_debug import save_coverage_debug_image

scene_json = load_original_scene_json(DATA_ROOT, SCENE_ID)
opening_ids = load_opening_template_ids(DATA_ROOT)
targets = extract_scene_targets(scene_json, opening_ids=opening_ids)
target_stable_ids = [t.stable_id for t in targets]

print(
    f"Step 1: {len(scene_json['object_instances'])} object_instances -> "
    f"{len(targets)} non-opening targets"
)

sim = build_visibility_sim(DATA_ROOT, SCENE_ID, resolution=(256, 256), hfov_degrees=90.0)
pf = sim.pathfinder
regions = load_regions(DATA_ROOT, SCENE_ID)
island = pick_indoor_island(pf, regions)

candidates = generate_candidate_viewpoints(
    pf,
    regions,
    spacing_m=SPACING_M,
    yaw_count=YAW_COUNT,
    pitch_degrees=PITCH_DEGREES,
    eye_height_m=EYE_HEIGHT_M,
    island_index=island,
)

indoor_grid = compute_indoor_topdown_grid_multi(pf, island, meters_per_pixel=METERS_PER_PIXEL)
lo, _hi = pf.get_bounds()
lo_xz = (float(lo[0]), float(lo[2]))

num_floor_points = len({c.floor_position for c in candidates})
grid_area = float(indoor_grid.sum()) * METERS_PER_PIXEL * METERS_PER_PIXEL
print(
    f"Step 1: island {island}, island_area={pf.island_area(island):.1f} vs "
    f"indoor_grid area={grid_area:.1f}"
)
print(
    f"Step 1: {num_floor_points} floor points x {YAW_COUNT} yaws x "
    f"{len(PITCH_DEGREES)} pitches -> {len(candidates)} candidate viewpoints"
)

save_coverage_debug_image(
    OUT_DIR / "step1_candidates.png",
    indoor_grid,
    lo_xz,
    METERS_PER_PIXEL,
    candidates,
    draw_all_facing=True,
)
print(f"Step 1: saved -> {OUT_DIR / 'step1_candidates.png'}")


# %%
# ---------------------------------------------------------------------------
# Step 2: visibility matrix.
# ---------------------------------------------------------------------------
t0 = time.time()
matrix, unobservable_stable_ids = compute_visibility_matrix(
    sim, candidates, target_stable_ids, min_pixels=MIN_PIXELS
)
elapsed = time.time() - t0

observable_mask = np.array([sid not in unobservable_stable_ids for sid in target_stable_ids])
obs_matrix = matrix[:, observable_mask]

views_per_target = matrix.sum(axis=0)
targets_per_candidate = matrix.sum(axis=1)

print(f"Step 2: matrix shape={matrix.shape} in {elapsed:.1f}s")
print(
    f"Step 2: {int(observable_mask.sum())}/{len(target_stable_ids)} observable, "
    f"{len(unobservable_stable_ids)} unobservable"
)
print(
    "Step 2: views-per-target min/median/max="
    f"{views_per_target.min()}/{int(np.median(views_per_target))}/{views_per_target.max()}, "
    f"{int((views_per_target == 0).sum())} with 0 views"
)
print(
    "Step 2: targets-per-candidate min/median/max="
    f"{targets_per_candidate.min()}/{int(np.median(targets_per_candidate))}/{targets_per_candidate.max()}, "
    f"{int((targets_per_candidate == 0).sum())} candidates with 0 targets"
)

if unobservable_stable_ids:
    unobservable_names = {
        t.stable_id: t.template_name for t in targets if t.stable_id in unobservable_stable_ids
    }
    preview = list(unobservable_names.items())[:20]
    print(f"Step 2: unobservable targets (first {len(preview)} of {len(unobservable_names)}):")
    for sid, name in preview:
        print(f"    stable_id={sid} template={name}")

target_positions = [t.position for t in targets]
target_observable = [sid not in unobservable_stable_ids for sid in target_stable_ids]

save_coverage_debug_image(
    OUT_DIR / "step2_targets.png",
    indoor_grid,
    lo_xz,
    METERS_PER_PIXEL,
    candidates,
    draw_all_facing=True,
    target_positions=target_positions,
    target_observable=target_observable,
)
print(f"Step 2: saved -> {OUT_DIR / 'step2_targets.png'}")


# %%
# ---------------------------------------------------------------------------
# Step 3: set cover + floor-coverage augmentation.
# ---------------------------------------------------------------------------
start = time.time()
selected = select_covering_viewpoints(obs_matrix, use_ortools=USE_ORTOOLS_SET_COVER)
elapsed = time.time() - start
print(f"Step 3: set cover selected {len(selected)} viewpoints in {elapsed:.1f}s")

start = time.time()
augmented, fog_mask = augment_for_floor_coverage(
    candidates,
    list(range(len(candidates))),
    selected,
    indoor_grid,
    lo_xz,
    meters_per_pixel=METERS_PER_PIXEL,
    target_fraction=TARGET_FRACTION,
    max_extra=MAX_EXTRA,
)
elapsed = time.time() - start
print(f"Step 3: augmented with {len(augmented) - len(selected)} extra viewpoints in {elapsed:.1f}s")

final_selected = augmented  # or augmented
# To view only the set-cover selection, use
# `coverage_planner.reveal_fog_of_war_for_candidate` on each `selected` viewpoint instead.

floor_coverage_fraction = float(fog_mask.sum()) / float(indoor_grid.sum())
covered_observable = int(obs_matrix[final_selected].any(axis=0).sum())
print(f"Step 3: set cover -> {len(selected)} viewpoints")
print(f"Step 3: augmented -> {len(augmented)} viewpoints")
print(f"Step 3: floor coverage = {floor_coverage_fraction:.2%}")
print(f"Step 3: covers {covered_observable}/{obs_matrix.shape[1]} observable targets")

save_coverage_debug_image(
    OUT_DIR / "step3_selected.png",
    indoor_grid,
    lo_xz,
    METERS_PER_PIXEL,
    candidates,
    selected_indices=final_selected,
    fog_mask=fog_mask,
)
print(f"Step 3: saved -> {OUT_DIR / 'step3_selected.png'}")


# %%
# ---------------------------------------------------------------------------
# Step 4: routing (TSP) + CoveragePlan assembly.
# ---------------------------------------------------------------------------
t0 = time.time()
route, route_polylines = plan_coverage_route(
    pf, candidates, final_selected, use_ortools=USE_ORTOOLS_ROUTING
)
routing_elapsed = time.time() - t0

total_path_length = sum(
    float(np.linalg.norm(np.diff(np.asarray(seg), axis=0), axis=1).sum())
    for seg in route_polylines
)
print(f"Step 4: routed {len(route)} stops in {routing_elapsed:.1f}s")
print(f"Step 4: total path length = {total_path_length:.1f}m")

save_coverage_debug_image(
    OUT_DIR / "step4_routed.png",
    indoor_grid,
    lo_xz,
    METERS_PER_PIXEL,
    candidates,
    fog_mask=fog_mask,
    route=route,
    route_polylines=route_polylines,
)
print(f"Step 4: saved -> {OUT_DIR / 'step4_routed.png'}")

route_dicts = [
    {
        "position": list(candidates[i].position),
        "yaw_rad": candidates[i].yaw_rad,
        "pitch_rad": candidates[i].pitch_rad,
    }
    for i in route
]
plan = CoveragePlan(
    scene_id=SCENE_ID,
    route=route_dicts,
    route_polylines=[np.asarray(p).tolist() for p in route_polylines],
    unobservable_stable_ids=unobservable_stable_ids,
    floor_coverage_fraction=floor_coverage_fraction,
    num_candidates=len(candidates),
    num_targets=len(target_stable_ids),
)
plan.save(OUT_DIR / "coverage_plan.json")
print(f"Step 4: saved CoveragePlan -> {OUT_DIR / 'coverage_plan.json'}")

sim.close()


# %%
# ---------------------------------------------------------------------------
# Step 5: trajectory assembly + a change-mask overlay mp4 for one state pair.
# ---------------------------------------------------------------------------
from trajectories import make_planned_coverage_trajectory
from instance_semantics import (
    CHANGE_SEMANTIC_ID,
    add_instance_semantic_objects,
    build_empty_objects_scene,
    load_kept_stable_ids,
    parse_state_handle,
)
from render_change_masks import (
    build_empty_objects_sim,
    render_rgb_and_mask,
    write_overlay_video,
)

trajectory = make_planned_coverage_trajectory(plan, plan.route_polylines, walk_step_m=WALK_STEP_M, rotation_step_deg=ROTATION_STEP_DEGREES, resolution=RESOLUTION, fps=FPS, face_forward_before_move=FACE_FORWARD_BEFORE_MOVE)
trajectory_path = OUT_DIR / "planned_coverage_trajectory.json"
trajectory.save(trajectory_path)
implied_duration_s = len(trajectory.frames) / trajectory.fps
print(
    f"Step 5: trajectory has {len(trajectory.frames)} frames "
    f"(~{implied_duration_s:.1f}s at {trajectory.fps} fps) -> {trajectory_path}"
)

meta_dir = DATA_ROOT / "scenes-cd-meta"
manifest_path = meta_dir / SCENE_ID / "manifest.json"
if not manifest_path.exists():
    print(f"Step 5: no manifest at {manifest_path} -- skipping overlay render.")
else:
    manifest = json.loads(manifest_path.read_text())
    state_handles = [s["handle"] for s in manifest["states"]]
    idx_a, idx_b = PAIR_STATE_INDICES
    if len(state_handles) <= max(idx_a, idx_b):
        print(
            f"Step 5: scene {SCENE_ID} only has {len(state_handles)} state(s) -- "
            f"need at least {max(idx_a, idx_b) + 1} for pair {PAIR_STATE_INDICES}, skipping."
        )
    else:
        handle_a, handle_b = state_handles[idx_a], state_handles[idx_b]
        scenes_cd_dir = DATA_ROOT / "scenes-cd"
        empty_objects_cache_dir = DATA_ROOT / "scenes-cd-empty-objects"
        dataset_config = DATA_ROOT / "hssd-hab-cd.scene_dataset_config.json"

        kept_a = load_kept_stable_ids(meta_dir, handle_a)
        kept_b = load_kept_stable_ids(meta_dir, handle_b)
        changed_for_a = kept_a - kept_b
        changed_for_b = kept_b - kept_a

        step5_dir = OUT_DIR / "step5"
        for handle, changed in [(handle_a, changed_for_a), (handle_b, changed_for_b)]:
            scene_path = scenes_cd_dir / f"{handle}.scene_instance.json"
            state_scene_json = json.loads(scene_path.read_text())
            scene_id, state_name = parse_state_handle(handle)
            meta_path = meta_dir / scene_id / f"{state_name}.objects_meta.json"
            meta_entries = json.loads(meta_path.read_text())

            empty_scene_path = build_empty_objects_scene(
                scenes_cd_dir, handle, empty_objects_cache_dir
            )
            side_sim = build_empty_objects_sim(
                dataset_config, empty_scene_path, trajectory.resolution, trajectory.hfov_degrees
            )
            try:
                add_instance_semantic_objects(
                    side_sim,
                    state_scene_json["object_instances"],
                    meta_entries,
                    semantic_id_overrides={sid: CHANGE_SEMANTIC_ID for sid in changed},
                )
                render_rgb_and_mask(
                    side_sim,
                    trajectory,
                    step5_dir / handle / "rgb",
                    step5_dir / handle / "mask",
                    desc=handle,
                )
            finally:
                side_sim.close()
            print(f"Step 5: rendered {handle} ({len(trajectory.frames)} frames)")

            write_overlay_video(
                step5_dir / handle / "rgb",
                step5_dir / handle / "mask",
                OUT_DIR,
                f"step5_overlay_{handle}",
                trajectory.fps,
            )
            print(f"Step 5: saved -> {OUT_DIR / f'step5_overlay_{handle}.mp4'}")

# %%
