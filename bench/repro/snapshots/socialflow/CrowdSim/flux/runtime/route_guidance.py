"""Client-side safe A* waypoint guidance for PPO collection."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
import torch

from CrowdSim.scene_setup import resolve_repo_path
from CrowdSim.utils.config_loader import load_config
from CrowdSim.utils.map_metadata import load_occupancy_map_metadata
from CrowdSim.world.planning import Path_Planner


MODE_VALUES = (-2, -1, 0, 1, 2)
MODE_NAMES = ("far_right", "right", "center", "left", "far_left")


class RouteGuidance:
    """Replace PPO goal features with a sparse, collision-free waypoint."""

    def __init__(
        self,
        config: dict,
        num_robots: int,
        *,
        repeats_per_mode: int = 1,
        random_modes: bool = True,
    ) -> None:
        scene = config["scene"]
        if not isinstance(scene, dict):
            scene_path = (
                Path(__file__).resolve().parents[2]
                / "config" / "scenes" / f"{scene}.yaml"
            )
            scene = load_config(scene_path)
        metadata = load_occupancy_map_metadata(
            resolve_repo_path(scene["scene_map"])
        )
        grid = np.asarray(
            Image.open(metadata.image_path).convert("L"), dtype=np.uint8
        )
        self.obstacle_map = (grid < metadata.free_threshold).astype(np.uint8)
        self.height, self.width = self.obstacle_map.shape
        self.resolution = float(metadata.resolution)
        self.origin = tuple(float(value) for value in metadata.origin_xy)

        path_config = config["navigation"]["path"]
        guidance_config = config.get("route_guidance", {})
        self.static_clearance = float(
            guidance_config.get("static_clearance_m", 0.8)
        )
        self.planner = Path_Planner(
            self.obstacle_map,
            self.resolution,
            step_size_m=float(path_config.get("planning_step_size", 0.5)),
            clearance_m=max(
                float(path_config.get("planning_clearance", 0.0)),
                self.static_clearance,
            ),
            verbose=False,
        )
        self.num_robots = int(num_robots)
        self.lateral_offset = float(
            guidance_config.get("lateral_offset_m", 1.5)
        )
        self.spacing = float(guidance_config.get("waypoint_spacing_m", 2.0))
        self.tolerance = float(
            guidance_config.get("waypoint_tolerance_m", 1.0)
        )
        self.goal_scale = float(
            config["navigation"].get("rl", {}).get(
                "goal_observation_max_distance", 10.0
            )
        )
        self.random_modes = bool(random_modes)
        self.repeats_per_mode = max(1, int(repeats_per_mode))
        self.rng = np.random.default_rng(int(path_config.get("seed", 7)) + 83_917)
        self.saved_counts = np.zeros(self.num_robots, dtype=np.int64)
        self.modes = np.full(self.num_robots, MODE_VALUES[0], dtype=np.int64)
        if self.random_modes:
            self.modes = self.rng.choice(MODE_VALUES, self.num_robots)
        self.episode_ids = np.full(self.num_robots, -1, dtype=np.int64)
        self.paths: list[np.ndarray | None] = [None] * self.num_robots
        self.indices = np.zeros(self.num_robots, dtype=np.int64)

    def transform(self, observations: torch.Tensor, message: dict) -> torch.Tensor:
        self._update_routes(message)
        result = observations.clone()
        positions = np.asarray(message["robot_xy"], dtype=np.float32)
        yaws = np.asarray(message["robot_yaw"], dtype=np.float32)
        for robot_id, path in enumerate(self.paths):
            if path is None:
                continue
            while (
                self.indices[robot_id] < len(path) - 1
                and np.linalg.norm(
                    path[self.indices[robot_id]] - positions[robot_id]
                ) < self.tolerance
            ):
                self.indices[robot_id] += 1
            delta = path[self.indices[robot_id]] - positions[robot_id]
            relative_angle = np.arctan2(delta[1], delta[0]) - yaws[robot_id]
            relative_angle = np.arctan2(
                np.sin(relative_angle), np.cos(relative_angle)
            )
            result[robot_id, 0] = float(np.linalg.norm(delta)) / self.goal_scale
            result[robot_id, 1] = float(np.sin(relative_angle))
            result[robot_id, 2] = float(np.cos(relative_angle))
        return result

    def on_episode_saved(self, robot_id: int) -> None:
        self.saved_counts[robot_id] += 1

    def metadata(self) -> dict:
        return {
            "modes": list(MODE_NAMES),
            "mode_values": list(MODE_VALUES),
            "assignment": (
                "random_per_episode" if self.random_modes
                else "balanced_by_saved_episode"
            ),
            "lateral_offset_m": self.lateral_offset,
            "static_clearance_m": self.static_clearance,
            "waypoint_spacing_m": self.spacing,
            "waypoint_tolerance_m": self.tolerance,
            "episodes_per_robot_mode": self.repeats_per_mode,
            "final_goal_preserved": True,
        }

    def _update_routes(self, message: dict) -> None:
        episode_ids = np.asarray(message["episode_id"], dtype=np.int64)
        starts = np.asarray(message["robot_xy"], dtype=np.float32)
        goals = np.asarray(message["goal_xy"], dtype=np.float32)
        supplied_paths = message.get("navigation_path")
        for robot_id in range(self.num_robots):
            if (
                episode_ids[robot_id] == self.episode_ids[robot_id]
                and self.paths[robot_id] is not None
            ):
                continue
            if self.random_modes and self.episode_ids[robot_id] >= 0:
                alternatives = [
                    mode for mode in MODE_VALUES
                    if mode != int(self.modes[robot_id])
                ]
                self.modes[robot_id] = int(self.rng.choice(alternatives))
            elif not self.random_modes:
                mode_index = min(
                    int(self.saved_counts[robot_id]) // self.repeats_per_mode,
                    len(MODE_VALUES) - 1,
                )
                self.modes[robot_id] = MODE_VALUES[mode_index]
            authoritative = (
                supplied_paths[robot_id] if supplied_paths is not None else None
            )
            self.paths[robot_id] = self._plan(
                starts[robot_id],
                goals[robot_id],
                int(self.modes[robot_id]),
                authoritative,
            )
            self.indices[robot_id] = 0
            self.episode_ids[robot_id] = episode_ids[robot_id]

    def _plan(
        self,
        start: np.ndarray,
        goal: np.ndarray,
        mode: int,
        authoritative_path,
    ) -> np.ndarray:
        start_pixel = self._world_to_pixel(start)
        goal_pixel = self._world_to_pixel(goal)
        if authoritative_path is not None and len(authoritative_path) >= 2:
            best = np.asarray(authoritative_path, dtype=np.float32)
        else:
            path = self.planner.get_astar_path(start_pixel, goal_pixel)
            if path is None:
                raise RuntimeError("No safe A* path for environment route")
            best = self._pixels_to_world(path)

        direction = goal - start
        lateral = np.asarray([-direction[1], direction[0]], dtype=np.float32)
        lateral /= max(float(np.linalg.norm(lateral)), 1.0e-6)
        for fraction in (0.35, 0.5, 0.65):
            for scale in (1.0, 0.75, 1.25, 0.5, 1.5):
                via = (
                    start + fraction * direction
                    + mode * self.lateral_offset * scale * lateral
                )
                first = self.planner.get_astar_path(
                    start_pixel, self._world_to_pixel(via)
                )
                second = self.planner.get_astar_path(
                    self._world_to_pixel(via), goal_pixel
                )
                if first is not None and second is not None:
                    best = np.vstack(
                        (self._pixels_to_world(first)[:-1], self._pixels_to_world(second))
                    )
                    break
            else:
                continue
            break
        return self._sparse(best)

    def _world_to_pixel(self, xy: np.ndarray) -> np.ndarray:
        x = round((float(xy[0]) - self.origin[0]) / self.resolution)
        y = round(
            (self.height - 1) - (float(xy[1]) - self.origin[1]) / self.resolution
        )
        return np.asarray(
            [np.clip(y, 0, self.height - 1), np.clip(x, 0, self.width - 1)],
            dtype=np.int64,
        )

    def _pixels_to_world(self, pixels) -> np.ndarray:
        return np.asarray(
            [
                [
                    self.origin[0] + float(pixel[1]) * self.resolution,
                    self.origin[1]
                    + (self.height - 1 - float(pixel[0])) * self.resolution,
                ]
                for pixel in pixels
            ],
            dtype=np.float32,
        )

    def _sparse(self, path: np.ndarray) -> np.ndarray:
        keep = [0]
        distance = 0.0
        for index in range(1, len(path)):
            distance += float(np.linalg.norm(path[index] - path[index - 1]))
            if distance >= self.spacing or index == len(path) - 1:
                keep.append(index)
                distance = 0.0
        return np.asarray(path, dtype=np.float32)[keep]


__all__ = ["MODE_NAMES", "MODE_VALUES", "RouteGuidance"]
