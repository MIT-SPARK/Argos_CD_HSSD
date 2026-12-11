"""Record a trajectory by driving the camera by hand (needs a display).

Extends habitat-sim's `examples/viewer.py` (expects a habitat-sim clone at `<repo>/habitat-sim`).
The agent spawns in a living room of the indoor island and walks on the navmesh; press R to
start and stop recording the camera pose at `--record-fps`, saved as a Trajectory JSON. Replay
it with `render_trajectory.py --trajectory`.

Usage:
    python capture_trajectory_interactive.py --scene-handle 102343992__state_00 \
        --output captured_trajectory.json
"""

from __future__ import annotations

import argparse
import sys
import time

from pathlib import Path
from typing import Any, Dict

_VIEWER_DIR = Path(__file__).resolve().parents[2] / "habitat-sim" / "examples"
sys.path.insert(0, str(_VIEWER_DIR))

from viewer import HabitatSimInteractiveViewer  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from indoor_regions import (  # noqa: E402
    classify_point,
    load_regions,
    pick_indoor_island,
    sample_indoor_start_point,
    scene_id_from_handle,
)
from trajectories import CameraFrame, DEFAULT_EYE_HEIGHT_M, Trajectory  # noqa: E402

DEFAULT_DATA_ROOT = Path(__file__).resolve().parents[2] / "data/scene_datasets/hssd-hab"


class TrajectoryCapturingViewer(HabitatSimInteractiveViewer):
    """habitat-sim viewer with an indoor spawn point and pose recording."""

    def __init__(
        self,
        sim_settings: Dict[str, Any],
        output_path: Path,
        record_fps: float,
        data_root: Path,
        scene_handle: str,
    ) -> None:
        super().__init__(sim_settings)

        import habitat_sim

        from navmesh_config import recompute_pipeline_navmesh

        # Same navmesh as render_trajectory.py (navmesh_config.py).
        recompute_pipeline_navmesh(self.sim)

        pf = self.sim.pathfinder
        if not pf.is_loaded:
            raise RuntimeError("Scene has no loaded navmesh -- cannot spawn agent.")

        regions = load_regions(data_root, scene_id_from_handle(scene_handle))
        target_island = pick_indoor_island(pf, regions)
        spawn_point = sample_indoor_start_point(pf, regions, target_island)

        start_state = habitat_sim.AgentState()
        start_state.position = spawn_point
        self.default_agent.set_state(start_state)
        print(
            f"[capture] Spawned on indoor island (index {target_island}, "
            f"area {pf.island_area(target_island):.2f}) at floor level"
            + (
                f", region(s): {sorted(classify_point(spawn_point, regions))}"
                if regions
                else " (no region annotations found for this scene -- fell back "
                "to largest island, no indoor guarantee)"
            )
            + ". Press 'R' to start/stop recording."
        )

        self.record_fps = record_fps
        self.output_path = output_path
        self.recording = False
        self.recorded_frames: list[CameraFrame] = []
        self._record_accum_time = 0.0
        self._last_frame_time = time.time()

    def _current_camera_frame(self) -> CameraFrame:
        """The color sensor's world pose; the agent state alone would miss mouse-look pitch."""
        import magnum as mn

        node = self.render_camera.render_camera.node
        transform = node.absolute_transformation()
        translation = transform.translation
        quat = mn.Quaternion.from_matrix(transform.rotation())
        return CameraFrame(
            position=(float(translation.x), float(translation.y), float(translation.z)),
            rotation_wxyz=(
                float(quat.scalar),
                float(quat.vector.x),
                float(quat.vector.y),
                float(quat.vector.z),
            ),
        )

    def _save_recording(self) -> None:
        if not self.recorded_frames:
            print("[capture] No frames recorded, nothing saved.")
            return
        trajectory = Trajectory(
            fps=self.record_fps,
            resolution=(self.sim_settings["width"], self.sim_settings["height"]),
            hfov_degrees=self.sim_settings["hfov"],
            frames=self.recorded_frames,
        )
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        trajectory.save(self.output_path)
        print(
            f"[capture] Saved {len(self.recorded_frames)} frames -> {self.output_path}"
        )

    def key_press_event(self, event) -> None:
        from magnum.platform.glfw import Application

        pressed = Application.KeyEvent.Key
        if event.key == pressed.R:
            if not self.recording:
                self.recorded_frames = []
                self._record_accum_time = 0.0
                self._last_frame_time = time.time()
                self.recording = True
                print("[capture] Recording started.")
            else:
                self.recording = False
                print(f"[capture] Recording stopped ({len(self.recorded_frames)} frames).")
                self._save_recording()
            event.accepted = True
            return

        super().key_press_event(event)

    def draw_event(self, *args, **kwargs) -> None:
        super().draw_event(*args, **kwargs)

        if not self.recording:
            return

        now = time.time()
        self._record_accum_time += now - self._last_frame_time
        self._last_frame_time = now

        interval = 1.0 / self.record_fps
        while self._record_accum_time >= interval:
            self.recorded_frames.append(self._current_camera_frame())
            self._record_accum_time -= interval

    def exit_event(self, event) -> None:
        if self.recording:
            self.recording = False
            print(
                f"[capture] Exiting while recording -- saving "
                f"{len(self.recorded_frames)} frames captured so far."
            )
            self._save_recording()
        super().exit_event(event)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-config",
        type=Path,
        default=DEFAULT_DATA_ROOT / "hssd-hab-cd.scene_dataset_config.json",
    )
    parser.add_argument(
        "--scene-handle",
        required=True,
        help="e.g. 102343992__state_00 (a handle registered via "
        "hssd-hab-cd.scene_dataset_config.json).",
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="Path to save the captured trajectory.json."
    )
    parser.add_argument("--record-fps", type=float, default=5.0)
    parser.add_argument("--width", type=int, default=800, help="Window (and sensor) width.")
    parser.add_argument("--height", type=int, default=600, help="Window (and sensor) height.")
    parser.add_argument("--hfov-degrees", type=float, default=90.0)
    parser.add_argument("--disable-physics", action="store_true")
    parser.add_argument("--use-default-lighting", action="store_true")
    parser.add_argument("--hbao", action="store_true")
    args = parser.parse_args()

    from habitat_sim.utils.settings import default_sim_settings

    sim_settings: Dict[str, Any] = default_sim_settings.copy()
    sim_settings["scene"] = args.scene_handle
    sim_settings["scene_dataset_config_file"] = str(args.dataset_config)
    sim_settings["enable_physics"] = not args.disable_physics
    sim_settings["use_default_lighting"] = args.use_default_lighting
    sim_settings["enable_batch_renderer"] = False
    sim_settings["num_environments"] = 1
    sim_settings["composite_files"] = None
    sim_settings["window_width"] = args.width
    sim_settings["window_height"] = args.height
    sim_settings["hfov"] = args.hfov_degrees
    sim_settings["enable_hbao"] = args.hbao
    # Differences from viewer.py: an object-aware navmesh, and the sensor at eye height above the
    # floor-level agent (replay uses sensor_height=0 instead).
    sim_settings["default_agent_navmesh"] = True
    sim_settings["navmesh_include_static_objects"] = True
    sim_settings["sensor_height"] = DEFAULT_EYE_HEIGHT_M

    TrajectoryCapturingViewer(
        sim_settings,
        args.output,
        args.record_fps,
        data_root=args.dataset_config.resolve().parent,
        scene_handle=args.scene_handle,
    ).exec()


if __name__ == "__main__":
    main()
