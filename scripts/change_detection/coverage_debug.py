"""Top-down floor-plan images of viewpoints, routes and fog-of-war coverage."""

from __future__ import annotations

import math

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def world_xz_to_pixel(
    x: float, z: float, lo_xz: tuple[float, float], meters_per_pixel: float
) -> tuple[int, int]:
    """World (x, z) -> (row, col) in `pf.get_topdown_island_view`'s grid (row = z, col = x)."""
    lo_x, lo_z = lo_xz
    row = int((z - lo_z) / meters_per_pixel)
    col = int((x - lo_x) / meters_per_pixel)
    return row, col


def progress_color(t: float) -> tuple[int, int, int]:
    """RGB of matplotlib's `plasma` colormap at `t` in [0, 1]."""
    import matplotlib

    r, g, b, _a = matplotlib.colormaps["plasma"](float(np.clip(t, 0.0, 1.0)))
    return (int(round(r * 255)), int(round(g * 255)), int(round(b * 255)))


def render_coverage_debug_image(
    indoor_grid: np.ndarray,
    lo_xz: tuple[float, float],
    meters_per_pixel: float,
    candidates,
    selected_indices=(),
    fog_mask: np.ndarray | None = None,
    route: list[int] | None = None,
    route_polylines: list[np.ndarray] | None = None,
    marker_radius_px: int = 3,
    facing_line_len_px: int = 10,
    path_width_px: int = 3,
    draw_all_facing: bool = False,
    target_positions=None,
    target_observable=None,
) -> Image.Image:
    """Draw the indoor floor plan with candidates, selection, fog of war and the route.

    Args:
        indoor_grid: bool array (True = navigable indoor cell), from
            `visibility.compute_indoor_topdown_grid`.
        lo_xz: `(bounds_lo_x, bounds_lo_z)` from `pf.get_bounds()`.
        meters_per_pixel: Must match what `indoor_grid` was built with.
        candidates: Candidate viewpoints (`visibility.CandidateViewpoint`).
        selected_indices: Candidates drawn as red markers (when not in `route`).
        fog_mask: Revealed cells (same shape as `indoor_grid`), drawn as a green overlay.
        route: Ordered candidate indices, colored start to end with `progress_color`.
        route_polylines: Navmesh paths between consecutive route stops (len(route) - 1).
        marker_radius_px: Viewpoint dot radius.
        facing_line_len_px: Length of the facing-direction line.
        path_width_px: Route line width.
        draw_all_facing: Also draw a facing line for every unselected candidate.
        target_positions: World (x, y, z) object points to draw.
        target_observable: Per target, green if True, red if False; None draws all orange.

    Returns:
        An RGB image indexed like `indoor_grid` (row 0 at the top).
    """
    from coverage_planner import yaw_to_fog_angle

    h, w = indoor_grid.shape
    # Light gray = indoor-navigable, dark gray = everything else.
    base = np.where(indoor_grid, 210, 40).astype(np.uint8)
    rgb = np.stack([base, base, base], axis=-1)

    if fog_mask is not None:
        green = np.array([60, 180, 80], dtype=np.float32)
        alpha = 0.45
        mask = fog_mask.astype(bool)
        rgb = rgb.astype(np.float32)
        rgb[mask] = rgb[mask] * (1 - alpha) + green * alpha
        rgb = rgb.astype(np.uint8)

    img = Image.fromarray(rgb, mode="RGB")
    draw = ImageDraw.Draw(img)

    route = list(route) if route is not None else []
    routed_set = set(route)
    selected_set = set(selected_indices) | routed_set

    def draw_facing_line(row: int, col: int, yaw_rad: float, color, length_px: int) -> None:
        angle = yaw_to_fog_angle(yaw_rad)
        end_row = row + length_px * math.cos(angle)
        end_col = col + length_px * math.sin(angle)
        draw.line([col, row, end_col, end_row], fill=color, width=1)

    for c in candidates:
        row, col = world_xz_to_pixel(c.position[0], c.position[2], lo_xz, meters_per_pixel)
        if not (0 <= row < h and 0 <= col < w):
            continue
        if c.index in selected_set:
            continue
        draw.ellipse(
            [col - 1, row - 1, col + 1, row + 1], fill=(120, 120, 200)
        )
        if draw_all_facing:
            draw_facing_line(row, col, c.yaw_rad, (150, 150, 200), facing_line_len_px)

    # Routed path segments, drawn before the markers so markers sit on top.
    if route_polylines:
        num_segments = len(route_polylines)
        for seg_idx, points in enumerate(route_polylines):
            t = seg_idx / max(num_segments - 1, 1)
            color = progress_color(t)
            pixel_points = [
                world_xz_to_pixel(p[0], p[2], lo_xz, meters_per_pixel)[::-1]  # (col, row) for PIL
                for p in points
            ]
            if len(pixel_points) >= 2:
                draw.line(pixel_points, fill=color, width=path_width_px)

    for idx in selected_indices:
        if idx in routed_set:
            continue  # styled below, in route order/color instead
        c = candidates[idx]
        row, col = world_xz_to_pixel(c.position[0], c.position[2], lo_xz, meters_per_pixel)
        if not (0 <= row < h and 0 <= col < w):
            continue
        r = marker_radius_px
        draw.ellipse([col - r, row - r, col + r, row + r], fill=(220, 30, 30))

        angle = yaw_to_fog_angle(c.yaw_rad)
        end_row = row + facing_line_len_px * math.cos(angle)
        end_col = col + facing_line_len_px * math.sin(angle)
        draw.line([col, row, end_col, end_row], fill=(240, 220, 20), width=2)

    for i, idx in enumerate(route):
        c = candidates[idx]
        row, col = world_xz_to_pixel(c.position[0], c.position[2], lo_xz, meters_per_pixel)
        if not (0 <= row < h and 0 <= col < w):
            continue
        t = i / max(len(route) - 1, 1)
        color = progress_color(t)
        r = marker_radius_px
        draw.ellipse([col - r, row - r, col + r, row + r], fill=color)

        angle = yaw_to_fog_angle(c.yaw_rad)
        end_row = row + facing_line_len_px * math.cos(angle)
        end_col = col + facing_line_len_px * math.sin(angle)
        draw.line([col, row, end_col, end_row], fill=(240, 220, 20), width=2)

    if target_positions is not None:
        observable = (
            list(target_observable) if target_observable is not None else [None] * len(target_positions)
        )
        for pos, obs in zip(target_positions, observable):
            row, col = world_xz_to_pixel(pos[0], pos[2], lo_xz, meters_per_pixel)
            if not (0 <= row < h and 0 <= col < w):
                continue
            if obs is None:
                color = (255, 165, 0)  # neutral orange
            elif obs:
                color = (40, 200, 40)  # observable -- green
            else:
                color = (220, 30, 30)  # unobservable -- red
            draw.ellipse([col - 2, row - 2, col + 2, row + 2], fill=color)

    return img


def save_coverage_debug_image(path: Path, *args, **kwargs) -> None:
    """`render_coverage_debug_image(*args, **kwargs)` then save to `path`."""
    img = render_coverage_debug_image(*args, **kwargs)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    img.save(path)
