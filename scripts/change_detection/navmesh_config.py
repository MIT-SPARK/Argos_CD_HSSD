"""Navmesh agent settings shared by every habitat_sim in this pipeline.

`make_cfg` ties the navmesh agent height to `sensor_height`, which our sims set to 0 so a
`CameraFrame` is the true camera pose. A zero-height agent can walk under tables, so the navmesh
is recomputed with a 1.5 m tall, 0.175 m radius agent (habitat-lab's PointNav standard).
"""

from __future__ import annotations

NAVMESH_AGENT_HEIGHT_M = 1.5
"""Must equal `trajectories.DEFAULT_EYE_HEIGHT_M` (not imported, to keep this module light)."""

NAVMESH_AGENT_RADIUS_M = 0.175


def make_navmesh_settings(
    agent_height_m: float = NAVMESH_AGENT_HEIGHT_M,
    agent_radius_m: float = NAVMESH_AGENT_RADIUS_M,
    include_static_objects: bool = True,
):
    """`habitat_sim.NavMeshSettings` defaults with this pipeline's agent size."""
    import habitat_sim

    navmesh_settings = habitat_sim.NavMeshSettings()
    navmesh_settings.set_defaults()
    navmesh_settings.agent_height = agent_height_m
    navmesh_settings.agent_radius = agent_radius_m
    navmesh_settings.include_static_objects = include_static_objects
    return navmesh_settings


def recompute_pipeline_navmesh(
    sim,
    agent_height_m: float = NAVMESH_AGENT_HEIGHT_M,
    agent_radius_m: float = NAVMESH_AGENT_RADIUS_M,
    include_static_objects: bool = True,
) -> None:
    """Recompute `sim`'s navmesh with this pipeline's agent.

    Call it after adding runtime objects: the navmesh built at construction only sees what was
    in the scene then.
    """
    navmesh_settings = make_navmesh_settings(
        agent_height_m=agent_height_m,
        agent_radius_m=agent_radius_m,
        include_static_objects=include_static_objects,
    )
    sim.recompute_navmesh(sim.pathfinder, navmesh_settings)
