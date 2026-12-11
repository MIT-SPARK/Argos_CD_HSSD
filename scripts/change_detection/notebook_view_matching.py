"""View-matching walkthrough, one `# %%` cell per step (jupytext percent format).

Needs at least two trajectories from `generate_trajectories.py --scene-id <SCENE_ID>`; the RGB
cell also needs the scene rendered by `render_all_hssd_states.py`. Run the cells in order in the
`hssd` env; images go to `<repo>/coverage_plan_debug/view_matching/`.
"""

# %%
# %load_ext autoreload
# %autoreload 2
from __future__ import annotations

import json
import sys
import time

from pathlib import Path

import numpy as np

import logging
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

_SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPT_DIR))

REPO_ROOT = _SCRIPT_DIR.parents[1]
DATA_ROOT = REPO_ROOT / "data/scene_datasets/hssd-hab"
HSSD_CD_ROOT = Path.home() / "Data" / "HSSD_CD"
OUT_DIR = REPO_ROOT / "coverage_plan_debug" / "view_matching"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SCENE_ID = "103997478_171030528"
PLAN_NAME = "default"
TRAJ_I, TRAJ_J = 0, 1  # which two trajectory indices to compare

METERS_PER_PIXEL = 0.05
MAX_LINE_LEN_PX = 200.0  # ~10m -- see view_matching.py's module docstring
K = 5

# Query frame indices to inspect closely in Steps 4-6 (chosen after Step 1
# prints frame counts -- these are safe small defaults, override as needed).
SAMPLE_QUERY_FRAMES = [0, 100, 300]


# %%
# ---------------------------------------------------------------------------
# Step 1: load the scene + two trajectories, build the sim/island/grid once.
# ---------------------------------------------------------------------------
from indoor_regions import load_regions, pick_indoor_island
from visibility import build_visibility_sim, compute_indoor_topdown_grid_multi
from trajectories import Trajectory
from render_all_hssd_states import discover_trajectories

meta_dir = DATA_ROOT / "scenes-cd-meta" / SCENE_ID
trajectory_paths = discover_trajectories(meta_dir, PLAN_NAME)
print(f"Step 1: {len(trajectory_paths)} trajectory(ies) on disk for scene {SCENE_ID}: "
      f"{[p.name for p in trajectory_paths]}")
if len(trajectory_paths) <= max(TRAJ_I, TRAJ_J):
    raise RuntimeError(
        f"Need trajectory indices {TRAJ_I} and {TRAJ_J}, only "
        f"{len(trajectory_paths)} on disk -- run generate_trajectories.py first."
    )

trajectory_a = Trajectory.load(trajectory_paths[TRAJ_I])
trajectory_b = Trajectory.load(trajectory_paths[TRAJ_J])
print(f"Step 1: trajectory {TRAJ_I}: {len(trajectory_a.frames)} frames, "
      f"trajectory {TRAJ_J}: {len(trajectory_b.frames)} frames")

t0 = time.time()
sim = build_visibility_sim(DATA_ROOT, SCENE_ID, resolution=(256, 256), hfov_degrees=90.0)
pf = sim.pathfinder
regions = load_regions(DATA_ROOT, SCENE_ID)
island = pick_indoor_island(pf, regions)
indoor_grid = compute_indoor_topdown_grid_multi(pf, island, meters_per_pixel=METERS_PER_PIXEL)
lo, _hi = pf.get_bounds()
lo_xz = (float(lo[0]), float(lo[2]))
print(f"Step 1: sim + indoor grid built in {time.time() - t0:.1f}s, "
      f"island {island} area={pf.island_area(island):.1f}, grid shape={indoor_grid.shape}")


# %%
# ---------------------------------------------------------------------------
# Step 2: compute per-frame fog-of-war footprints for both trajectories.
# ---------------------------------------------------------------------------
from view_matching import compute_frame_footprints
from coverage_debug import save_coverage_debug_image

t0 = time.time()
footprints_a = compute_frame_footprints(
    trajectory_a, indoor_grid, lo_xz,
    meters_per_pixel=METERS_PER_PIXEL, max_line_len_px=MAX_LINE_LEN_PX,
)
footprints_b = compute_frame_footprints(
    trajectory_b, indoor_grid, lo_xz,
    meters_per_pixel=METERS_PER_PIXEL, max_line_len_px=MAX_LINE_LEN_PX,
)
elapsed = time.time() - t0

areas_a = np.asarray(footprints_a.sum(axis=1)).reshape(-1)
areas_b = np.asarray(footprints_b.sum(axis=1)).reshape(-1)
cells_area_m2 = METERS_PER_PIXEL * METERS_PER_PIXEL
print(f"Step 2: footprints for {len(trajectory_a.frames)} + {len(trajectory_b.frames)} "
      f"frames in {elapsed:.1f}s")
print(f"Step 2: trajectory {TRAJ_I} footprint area (m^2): "
      f"min={areas_a.min()*cells_area_m2:.2f} median={np.median(areas_a)*cells_area_m2:.2f} "
      f"max={areas_a.max()*cells_area_m2:.2f}")
print(f"Step 2: trajectory {TRAJ_J} footprint area (m^2): "
      f"min={areas_b.min()*cells_area_m2:.2f} median={np.median(areas_b)*cells_area_m2:.2f} "
      f"max={areas_b.max()*cells_area_m2:.2f}")
print(f"Step 2: {int((areas_a == 0).sum())}/{len(areas_a)} trajectory-{TRAJ_I} frames with "
      f"zero-area footprint, {int((areas_b == 0).sum())}/{len(areas_b)} for trajectory-{TRAJ_J}")


class _ViewpointProxy:
    """Wraps a `CameraFrame` so the top-down renderer can draw it."""

    def __init__(self, index: int, frame) -> None:
        from view_matching import frame_yaw_rad

        self.index = index
        self.position = frame.position
        self.yaw_rad = frame_yaw_rad(frame)


# Show a couple of individual footprints on the floor plan, for a sanity look.
for i in [0, len(trajectory_a.frames) // 2]:
    mask = np.asarray(footprints_a[i].todense()).reshape(indoor_grid.shape).astype(bool)
    save_coverage_debug_image(
        OUT_DIR / f"step2_footprint_traj{TRAJ_I:02d}_frame{i:04d}.png",
        indoor_grid, lo_xz, METERS_PER_PIXEL,
        candidates=[_ViewpointProxy(0, trajectory_a.frames[i])],
        selected_indices=[0],
        fog_mask=mask,
    )
print(f"Step 2: saved sample footprint images -> {OUT_DIR}")


# %%
# ---------------------------------------------------------------------------
# Step 3: score every frame pair (one sparse matmul) and reduce to top-k.
# ---------------------------------------------------------------------------
from view_matching import compute_view_match, frame_positions_and_yaws

positions_a, yaws_a = frame_positions_and_yaws(trajectory_a)
positions_b, yaws_b = frame_positions_and_yaws(trajectory_b)

t0 = time.time()
cache = compute_view_match(
    footprints_a, footprints_b,
    positions_a, yaws_a, positions_b, yaws_b,
    scene_id=SCENE_ID, plan_name=PLAN_NAME, traj_i=TRAJ_I, traj_j=TRAJ_J,
    k=K, meters_per_pixel=METERS_PER_PIXEL, max_line_len_px=MAX_LINE_LEN_PX,
)
elapsed = time.time() - t0
print(f"Step 3: scored {len(trajectory_a.frames)} x {len(trajectory_b.frames)} frame pairs "
      f"in {elapsed:.2f}s")

best_cov = cache.score_i_to_j_coverage[:, 0]
best_iou = cache.score_i_to_j_iou[:, 0]
print(f"Step 3: best-match coverage score: min={best_cov.min():.2f} "
      f"median={np.median(best_cov):.2f} max={best_cov.max():.2f}")
print(f"Step 3: best-match IoU score:      min={best_iou.min():.2f} "
      f"median={np.median(best_iou):.2f} max={best_iou.max():.2f}")

cache_path = meta_dir / f"view_match_{PLAN_NAME}_{TRAJ_I:02d}{TRAJ_J:02d}.npz"
cache.save(cache_path)
print(f"Step 3: saved -> {cache_path}")


# %%
# ---------------------------------------------------------------------------
# Step 4: topdown validation -- query footprint vs its top-k matches.
# ---------------------------------------------------------------------------
for q in SAMPLE_QUERY_FRAMES:
    if q >= len(trajectory_a.frames):
        continue
    mask_query = np.asarray(footprints_a[q].todense()).reshape(indoor_grid.shape).astype(bool)

    matches = cache.top_matches(q, "i_to_j", "coverage")
    print(f"Step 4: query frame {q} (traj {TRAJ_I}) top-{len(matches)} matches "
          f"(traj {TRAJ_J}, coverage): {matches}")

    for rank, (ref_idx, score) in enumerate(matches):
        mask_ref = np.asarray(footprints_b[ref_idx].todense()).reshape(indoor_grid.shape).astype(bool)
        save_coverage_debug_image(
            OUT_DIR / f"step4_query{q:04d}_rank{rank}_ref{ref_idx:04d}.png",
            indoor_grid, lo_xz, METERS_PER_PIXEL,
            candidates=[
                _ViewpointProxy(0, trajectory_a.frames[q]),
                _ViewpointProxy(1, trajectory_b.frames[ref_idx]),
            ],
            selected_indices=[0, 1],
            fog_mask=mask_query & mask_ref,  # intersection -- what's shared
        )
print(f"Step 4: saved topdown match images -> {OUT_DIR}")


# %%
# ---------------------------------------------------------------------------
# Step 5: RGB check of the matches (needs render_all_hssd_states.py output; with the default
# specs, trajectory i is "scene{i}").
# ---------------------------------------------------------------------------
from PIL import Image

manifest_candidates = list((HSSD_CD_ROOT).glob(f"*/*{SCENE_ID}*/manifest.json"))
if not manifest_candidates:
    print(
        f"Step 5: no rendered output found for scene {SCENE_ID} under {HSSD_CD_ROOT} -- "
        "run render_all_hssd_states.py first to see RGB frame pairs. Skipping."
    )
else:
    env_dir = manifest_candidates[0].parent
    frames_dir_a = env_dir / f"scene{TRAJ_I}_frames"
    frames_dir_b = env_dir / f"scene{TRAJ_J}_frames"
    if not (frames_dir_a.exists() and frames_dir_b.exists()):
        print(
            f"Step 5: {env_dir} exists but is missing scene{TRAJ_I}_frames/"
            f"scene{TRAJ_J}_frames (this scene's default render spec may not "
            f"pair trajectories {TRAJ_I}/{TRAJ_J} directly with matching state "
            "indices) -- skipping."
        )
    else:
        for q in SAMPLE_QUERY_FRAMES:
            if q >= len(trajectory_a.frames):
                continue
            query_path = frames_dir_a / f"scene{TRAJ_I}_{q:04d}.jpg"
            matches = cache.top_matches(q, "i_to_j", "coverage")
            imgs = []
            if query_path.exists():
                imgs.append(("query", Image.open(query_path)))
            for rank, (ref_idx, score) in enumerate(matches):
                ref_path = frames_dir_b / f"scene{TRAJ_J}_{ref_idx:04d}.jpg"
                if ref_path.exists():
                    imgs.append((f"match{rank} ({score:.2f})", Image.open(ref_path)))
            if len(imgs) < 2:
                continue
            w, h = imgs[0][1].size
            canvas = Image.new("RGB", (w * len(imgs), h))
            for i, (_label, im) in enumerate(imgs):
                canvas.paste(im.resize((w, h)), (i * w, 0))
            canvas.save(OUT_DIR / f"step5_rgb_query{q:04d}.png")
            print(f"Step 5: query {q} -> {[label for label, _ in imgs]} -> "
                  f"{OUT_DIR / f'step5_rgb_query{q:04d}.png'}")


# %%
# ---------------------------------------------------------------------------
# Step 6: metric comparison -- where do coverage-of-A and IoU disagree?
# ---------------------------------------------------------------------------
disagreements = []
for q in range(len(trajectory_a.frames)):
    cov_top = cache.idx_i_to_j_coverage[q, 0]
    iou_top = cache.idx_i_to_j_iou[q, 0]
    if cov_top != iou_top and cov_top >= 0 and iou_top >= 0:
        disagreements.append(q)

print(f"Step 6: {len(disagreements)}/{len(trajectory_a.frames)} query frames "
      f"({100*len(disagreements)/max(len(trajectory_a.frames),1):.1f}%) have a "
      "different top-1 match under coverage-of-A vs IoU.")

for q in disagreements[:5]:
    cov_matches = cache.top_matches(q, "i_to_j", "coverage")
    iou_matches = cache.top_matches(q, "i_to_j", "iou")
    print(f"  query {q}: coverage top -> {cov_matches[0]}, iou top -> {iou_matches[0]} "
          f"(query area={cache.area_i[q]:.0f} cells)")
