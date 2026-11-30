"""Closed-loop navigation metrics shared by FLUX evaluation runtimes."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from CrowdSim.flux.rewards.static_obstacle_reward import (
    build_static_clearance_map,
    sample_static_trajectory_clearance,
)


class ClosedLoopMetrics:
    """Track completed robot episodes without owning simulator lifecycle."""

    def __init__(self, navigation_manager: Any, simulation_dt: float) -> None:
        self.navigation = navigation_manager
        self.dt = float(simulation_dt)
        self.num_robots = int(navigation_manager.config.num_robots)
        self.robot_offset = int(navigation_manager.config.num_humanoids)
        obstacle_map = navigation_manager.obstacle_map
        self.static_clearance_map = (
            build_static_clearance_map(
                obstacle_map,
                map_resolution=float(navigation_manager.config.map_resolution),
                agent_radius=float(navigation_manager.config.agent_radius),
            )
            if obstacle_map is not None
            else None
        )
        self.episodes: list[dict[str, Any]] = []
        self.incomplete_episodes = 0
        self._reset_active(range(self.num_robots))

    def start_batch(self, positions: np.ndarray) -> None:
        """Discard old results and start a new evaluation batch."""
        self.episodes.clear()
        self.incomplete_episodes = 0
        self.restart_episodes(range(self.num_robots), positions)

    def restart_episodes(
        self,
        robot_ids: Sequence[int],
        positions: np.ndarray,
        *,
        count_incomplete: bool = False,
    ) -> None:
        """Start fresh episodes while preserving earlier batch results."""
        ids = np.asarray(robot_ids, dtype=np.int64)
        if ids.size == 0:
            return
        if count_incomplete:
            self.incomplete_episodes += int((self.steps[ids] > 0).sum())
        self._reset_active(ids)
        self._capture_tasks(ids)
        robot_xy = self._robot_positions(positions)
        self.previous_xy[ids] = robot_xy[ids]

    def observe(self, positions: np.ndarray) -> None:
        robot_xy = self._robot_positions(positions)
        self.path_length += np.linalg.norm(robot_xy - self.previous_xy, axis=1)
        self.previous_xy = robot_xy.copy()
        self.steps += 1

        if self.robot_offset:
            human_xy = np.asarray(
                positions[: self.robot_offset, :2], dtype=np.float64
            )
            distances = np.linalg.norm(
                robot_xy[:, None, :] - human_xy[None, :, :], axis=2
            )
            self.min_pedestrian_clearance = np.minimum(
                self.min_pedestrian_clearance, distances.min(axis=1)
            )

        if self.static_clearance_map is not None:
            clearance = sample_static_trajectory_clearance(
                robot_xy[:, None, None, :],
                self.static_clearance_map,
                map_origin_xy=tuple(self.navigation.config.map_origin_xy),
                map_resolution=float(self.navigation.config.map_resolution),
            )[:, 0]
            self.min_static_clearance = np.minimum(
                self.min_static_clearance, clearance
            )

    def finish(self, done_mask: np.ndarray, info: Mapping[str, Any]) -> None:
        """Record completed episodes. Call ``restart_episodes`` after reset."""
        done_ids = np.flatnonzero(np.asarray(done_mask, dtype=bool))
        for robot_id in done_ids:
            reached = _item_bool(info["reached"], robot_id)
            collision = _item_bool(info["collision"], robot_id)
            timeout = _item_bool(info["timeout"], robot_id)
            stuck = _item_bool(info["stuck"], robot_id)
            success = reached and not (collision or timeout or stuck)
            shortest = float(self.shortest_path[robot_id])
            actual = float(self.path_length[robot_id])
            spl = float(success) * shortest / max(shortest, actual, 1.0e-9)
            self.episodes.append(
                {
                    "robot_id": int(robot_id),
                    "success": success,
                    "reached": reached,
                    "collision": collision,
                    "timeout": timeout,
                    "stuck": stuck,
                    "start_xy": self.start_xy[robot_id].tolist(),
                    "goal_xy": self.goal_xy[robot_id].tolist(),
                    "steps": int(self.steps[robot_id]),
                    "time_s": float(self.steps[robot_id] * self.dt),
                    "path_length_m": actual,
                    "shortest_path_m": shortest,
                    "spl": spl,
                    "min_pedestrian_clearance_m": _finite_or_none(
                        self.min_pedestrian_clearance[robot_id]
                    ),
                    "min_static_clearance_m": _finite_or_none(
                        self.min_static_clearance[robot_id]
                    ),
                    "final_distance_to_goal_m": _item_float(
                        info["distance_to_goal"], robot_id
                    ),
                }
            )

    def summary(self, seed: int) -> dict[str, Any]:
        count = len(self.episodes)

        def rate(key: str) -> float:
            return sum(bool(item[key]) for item in self.episodes) / max(count, 1)

        def mean(key: str) -> float | None:
            values = [
                float(item[key])
                for item in self.episodes
                if item[key] is not None and np.isfinite(item[key])
            ]
            return float(np.mean(values)) if values else None

        return {
            "seed": int(seed),
            "episodes": count,
            "incomplete_episodes": (
                self.incomplete_episodes + int((self.steps > 0).sum())
            ),
            "success_rate": rate("success"),
            "reached_rate": rate("reached"),
            "collision_rate": rate("collision"),
            "timeout_rate": rate("timeout"),
            "stuck_rate": rate("stuck"),
            "spl": mean("spl"),
            "mean_time_s": mean("time_s"),
            "mean_path_length_m": mean("path_length_m"),
            "mean_min_pedestrian_clearance_m": mean(
                "min_pedestrian_clearance_m"
            ),
            "mean_min_static_clearance_m": mean("min_static_clearance_m"),
            "mean_final_distance_to_goal_m": mean(
                "final_distance_to_goal_m"
            ),
            "episode_records": list(self.episodes),
        }

    def progress(self, target_episodes: int) -> dict[str, int]:
        """Return compact counters suitable for an IPC progress event."""
        return {
            "episodes": len(self.episodes),
            "target_episodes": int(target_episodes),
            "successes": sum(bool(item["success"]) for item in self.episodes),
            "collisions": sum(bool(item["collision"]) for item in self.episodes),
            "timeouts": sum(bool(item["timeout"]) for item in self.episodes),
            "stuck": sum(bool(item["stuck"]) for item in self.episodes),
        }

    def _robot_positions(self, positions: np.ndarray) -> np.ndarray:
        return np.asarray(
            positions[
                self.robot_offset : self.robot_offset + self.num_robots, :2
            ],
            dtype=np.float64,
        )

    def _reset_active(self, robot_ids: Sequence[int]) -> None:
        if not hasattr(self, "steps"):
            self.steps = np.zeros(self.num_robots, dtype=np.int64)
            self.path_length = np.zeros(self.num_robots, dtype=np.float64)
            self.min_pedestrian_clearance = np.full(self.num_robots, np.inf)
            self.min_static_clearance = np.full(self.num_robots, np.inf)
            self.previous_xy = np.zeros((self.num_robots, 2), dtype=np.float64)
            self.shortest_path = np.zeros(self.num_robots, dtype=np.float64)
            self.start_xy = np.zeros((self.num_robots, 2), dtype=np.float64)
            self.goal_xy = np.zeros((self.num_robots, 2), dtype=np.float64)
        ids = np.asarray(robot_ids, dtype=np.int64)
        self.steps[ids] = 0
        self.path_length[ids] = 0.0
        self.min_pedestrian_clearance[ids] = np.inf
        self.min_static_clearance[ids] = np.inf

    def _capture_tasks(self, robot_ids: Sequence[int]) -> None:
        for robot_id in robot_ids:
            agent_id = self.robot_offset + int(robot_id)
            path = np.asarray(
                self.navigation.paths_xy[agent_id], dtype=np.float64
            )
            self.shortest_path[robot_id] = (
                float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
                if len(path) > 1
                else 0.0
            )
            self.start_xy[robot_id] = self.navigation.starts_xy[agent_id]
            self.goal_xy[robot_id] = self.navigation.goals_xy[agent_id]


def _item_bool(values: Any, index: int) -> bool:
    return bool(_item_float(values, index))


def _item_float(values: Any, index: int) -> float:
    value = values[index]
    return float(value.item() if hasattr(value, "item") else value)


def _finite_or_none(value: float) -> float | None:
    return float(value) if np.isfinite(value) else None


__all__ = ["ClosedLoopMetrics"]
