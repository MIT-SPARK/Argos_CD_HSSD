"""Infer a "what rests on what" DAG from object AABBs, for physics-aware state sampling.

Ported from the SceneSmith-CD pipeline (`scene_inventory._assign_parents`); HSSD is Y-up and has
no furniture/manipuland split, so any object can be a parent. A child's parent is found by:
1. Top surface: a parent top within `stack_y_tolerance_m` of the child's bottom, covering at
   least `min_xy_overlap_ratio` of its footprint (highest such top wins).
2. Containment: a parent whose vertical span contains the child (e.g. a bookcase shelf);
   smallest footprint wins.
3. Elevated overlap: near-total footprint overlap with a parent spanning only the child's
   bottom, the child at least `min_elevation_m` above the parent's base (a pillow on a sofa
   whose bbox top is its backrest).
Objects without a cached bbox (object_bboxes.py) are parentless roots.
"""

from __future__ import annotations

import math

from dataclasses import dataclass, field

_FLOOR_EPS_M = 0.05


def _quat_to_rotmat(rotation: list[float]) -> list[list[float]]:
    """wxyz quaternion (HSSD's object_instances rotation field) -> 3x3 rotation matrix."""
    w, x, y, z = rotation
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n > 0:
        w, x, y, z = w / n, x / n, y / n, z / n
    return [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]


def world_aabb(
    instance: dict, local_bb: tuple[list[float], list[float]]
) -> tuple[list[float], list[float]]:
    """World AABB of an instance: scale, rotate and translate the 8 local corners, then re-enclose."""
    lmin, lmax = local_bb
    sx, sy, sz = instance.get("non_uniform_scale", [1.0, 1.0, 1.0])
    tx, ty, tz = instance["translation"]
    rot = _quat_to_rotmat(instance["rotation"])

    corners = []
    for cx in (lmin[0], lmax[0]):
        for cy in (lmin[1], lmax[1]):
            for cz in (lmin[2], lmax[2]):
                sxp, syp, szp = cx * sx, cy * sy, cz * sz
                wx = rot[0][0] * sxp + rot[0][1] * syp + rot[0][2] * szp + tx
                wy = rot[1][0] * sxp + rot[1][1] * syp + rot[1][2] * szp + ty
                wz = rot[2][0] * sxp + rot[2][1] * syp + rot[2][2] * szp + tz
                corners.append((wx, wy, wz))

    xs = [c[0] for c in corners]
    ys = [c[1] for c in corners]
    zs = [c[2] for c in corners]
    return [min(xs), min(ys), min(zs)], [max(xs), max(ys), max(zs)]


def _xy_overlap_ratio(o_bb, c_bb) -> float:
    """Fraction of O's XZ footprint area covered by intersection with C's."""
    (omin, omax), (cmin, cmax) = o_bb, c_bb
    ix = max(0.0, min(omax[0], cmax[0]) - max(omin[0], cmin[0]))
    iz = max(0.0, min(omax[2], cmax[2]) - max(omin[2], cmin[2]))
    inter = ix * iz
    o_area = (omax[0] - omin[0]) * (omax[2] - omin[2])
    if o_area <= 0:
        return 0.0
    return inter / o_area


def _xy_area(bb) -> float:
    bmin, bmax = bb
    return (bmax[0] - bmin[0]) * (bmax[2] - bmin[2])


@dataclass
class SupportGraph:
    """Support DAG: `parent_of[i]` is the index O rests on, or None if a root."""

    parent_of: dict[int, int | None] = field(default_factory=dict)
    children_of: dict[int, list[int]] = field(default_factory=dict)

    def parent(self, idx: int) -> int | None:
        return self.parent_of.get(idx)

    def children(self, idx: int) -> list[int]:
        return self.children_of.get(idx, [])

    def roots(self) -> list[int]:
        return [idx for idx, p in self.parent_of.items() if p is None]

    def ancestors(self, idx: int) -> set[int]:
        """All strict ancestors of idx (idx's parent, grandparent, ...)."""
        out = set()
        cur = self.parent(idx)
        while cur is not None:
            if cur in out:
                raise RuntimeError(f"Cycle detected in support graph at {cur}")
            out.add(cur)
            cur = self.parent(cur)
        return out

    def subtree(self, idx: int) -> set[int]:
        """idx plus every descendant."""
        out = {idx}
        stack = list(self.children(idx))
        while stack:
            node = stack.pop()
            out.add(node)
            stack.extend(self.children(node))
        return out

    def has_cycle(self) -> bool:
        for idx in self.parent_of:
            try:
                self.ancestors(idx)
            except RuntimeError:
                return True
        return False

    def dump_support_tree(self, labels: dict[int, str] | None = None) -> str:
        """Human-readable indented tree, for debugging (--dump-support-tree)."""
        labels = labels or {}

        def label(idx: int) -> str:
            return f"{idx}:{labels.get(idx, '?')}"

        lines: list[str] = []

        def visit(idx: int, depth: int) -> None:
            lines.append("  " * depth + label(idx))
            for child in sorted(self.children(idx)):
                visit(child, depth + 1)

        for root in sorted(self.roots()):
            visit(root, 0)
        return "\n".join(lines)


def build_support_graph(
    object_instances: list[dict],
    bbox_cache: dict[str, tuple[list[float], list[float]]],
    stack_y_tolerance_m: float = 0.05,
    min_xy_overlap_ratio: float = 0.5,
    min_elevated_overlap_ratio: float = 0.9,
    min_elevation_m: float = 0.15,
) -> SupportGraph:
    """Support DAG over `object_instances` (node i = instance index = stable_id).

    Args:
        object_instances: The scene's object instances.
        bbox_cache: `{template_name: (min_xyz, max_xyz)}` local AABBs; missing ones become roots.
        stack_y_tolerance_m: Max gap between a parent's top and a child's bottom.
        min_xy_overlap_ratio: Footprint overlap for passes 1 and 2.
        min_elevated_overlap_ratio: Footprint overlap for pass 3.
        min_elevation_m: Pass 3 only: child bottom above the parent's bottom.
    """
    n = len(object_instances)
    world_bbs: list[tuple[list[float], list[float]] | None] = [None] * n
    for idx, inst in enumerate(object_instances):
        local_bb = bbox_cache.get(inst["template_name"])
        if local_bb is None:
            continue
        world_bbs[idx] = world_aabb(inst, local_bb)

    valid_indices = [i for i in range(n) if world_bbs[i] is not None]
    if valid_indices:
        floor_y = min(world_bbs[i][0][1] for i in valid_indices)
    else:
        floor_y = 0.0

    graph = SupportGraph()
    for idx in range(n):
        graph.parent_of[idx] = None
        graph.children_of[idx] = []

    # Pass 1: top-surface support.
    for idx in valid_indices:
        obj_bb = world_bbs[idx]
        obj_min_y = obj_bb[0][1]

        best_c: int | None = None
        best_top_y = -math.inf
        for c_idx in valid_indices:
            if c_idx == idx:
                continue
            c_bb = world_bbs[c_idx]
            c_top_y = c_bb[1][1]
            if c_bb[0][1] >= obj_min_y:
                continue  # C's bottom not below O's bottom -- cycle prevention,
                # mirrors SceneSmith's strict partial order on bottom-Y
            if c_top_y >= obj_min_y + stack_y_tolerance_m:
                continue  # not below O
            if c_top_y < obj_min_y - stack_y_tolerance_m:
                continue  # too far below, not adjacent
            if _xy_overlap_ratio(obj_bb, c_bb) < min_xy_overlap_ratio:
                continue
            if c_top_y > best_top_y:
                best_top_y = c_top_y
                best_c = c_idx

        if best_c is not None:
            graph.parent_of[idx] = best_c
            graph.children_of[best_c].append(idx)

    # Pass 2: containment fallback, only for still-unparented, non-floor objects.
    for idx in valid_indices:
        if graph.parent_of[idx] is not None:
            continue
        obj_bb = world_bbs[idx]
        obj_min_y, obj_max_y = obj_bb[0][1], obj_bb[1][1]
        if obj_min_y <= floor_y + _FLOOR_EPS_M:
            continue  # floor-level: legitimately a root

        # Cycle prevention: a candidate that is already a descendant of idx
        # (from pass 1) can't also become its ancestor.
        descendants = graph.subtree(idx)

        best_c: int | None = None
        best_area = math.inf
        for c_idx in valid_indices:
            if c_idx == idx or c_idx in descendants:
                continue
            c_bb = world_bbs[c_idx]
            c_min_y, c_max_y = c_bb[0][1], c_bb[1][1]
            if not (
                c_min_y <= obj_min_y
                and obj_max_y <= c_max_y + stack_y_tolerance_m
            ):
                continue
            if _xy_overlap_ratio(obj_bb, c_bb) < min_xy_overlap_ratio:
                continue
            area = _xy_area(c_bb)
            if area < best_area:
                best_area = area
                best_c = c_idx

        if best_c is not None:
            graph.parent_of[idx] = best_c
            graph.children_of[best_c].append(idx)

    # Pass 3: elevated overlap, for still-unparented objects off the floor (see module docstring).
    for idx in valid_indices:
        if graph.parent_of[idx] is not None:
            continue
        obj_bb = world_bbs[idx]
        obj_min_y = obj_bb[0][1]
        if obj_min_y <= floor_y + _FLOOR_EPS_M:
            continue  # floor-level: legitimately a root

        descendants = graph.subtree(idx)

        best_c: int | None = None
        best_area = math.inf
        for c_idx in valid_indices:
            if c_idx == idx or c_idx in descendants:
                continue
            c_bb = world_bbs[c_idx]
            c_min_y, c_max_y = c_bb[0][1], c_bb[1][1]
            if not (c_min_y - stack_y_tolerance_m <= obj_min_y <= c_max_y + stack_y_tolerance_m):
                continue
            if obj_min_y < c_min_y + min_elevation_m:
                continue  # not meaningfully elevated above candidate's own base
            if _xy_overlap_ratio(obj_bb, c_bb) < min_elevated_overlap_ratio:
                continue
            area = _xy_area(c_bb)
            if area < best_area:
                best_area = area
                best_c = c_idx

        if best_c is not None:
            graph.parent_of[idx] = best_c
            graph.children_of[best_c].append(idx)

    if graph.has_cycle():
        raise RuntimeError("Support graph construction produced a cycle (bug).")

    return graph
