"""Episode assembly for PPO data collected through the environment protocol."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from CrowdSim.tools import panel_render


class PPOEpisodeBuffer:
    """Own per-robot live episodes and apply collection filtering once."""

    def __init__(
        self,
        num_robots: int,
        *,
        min_episode_len: int,
        only_success: bool,
    ) -> None:
        self.live: list[list[dict[str, Any]]] = [
            [] for _ in range(int(num_robots))
        ]
        self.min_episode_len = int(min_episode_len)
        self.only_success = bool(only_success)
        self.completed: list[dict[str, Any]] = []
        self.total_episodes = 0
        self.total_goals = 0
        self.discarded = 0

    def finish_terminals(
        self,
        done: np.ndarray,
        reached: np.ndarray,
        *,
        route_guidance=None,
    ) -> list[tuple[int, dict[str, Any]]]:
        """Close old episodes before the caller appends the post-reset frame."""
        saved: list[tuple[int, dict[str, Any]]] = []
        for robot_id in np.flatnonzero(done):
            success = bool(reached[robot_id])
            self.total_episodes += 1
            self.total_goals += int(success)
            episode = self._build(self.live[robot_id])
            if episode is None or (self.only_success and not success):
                self.discarded += 1
            else:
                self.completed.append(episode)
                saved.append((int(robot_id), episode))
                if route_guidance is not None:
                    route_guidance.on_episode_saved(int(robot_id))
            self.live[robot_id] = []
        return saved

    def append(
        self,
        message: dict,
        *,
        observations: torch.Tensor,
        neighbors: torch.Tensor,
        neighbor_mask: torch.Tensor,
        depth: torch.Tensor | None,
        map_patch: torch.Tensor | None,
        rgb: torch.Tensor | None,
        actions: torch.Tensor,
        route_guidance=None,
    ) -> None:
        for robot_id, live_episode in enumerate(self.live):
            world = {
                "robot_xy": np.asarray(message["robot_xy"][robot_id]).copy(),
                "yaw": np.float32(message["robot_yaw"][robot_id]),
                "goal_xy": np.asarray(message["goal_xy"][robot_id]).copy(),
                "hum_xys": np.asarray(message["humanoid_xy"]).copy(),
                "all_robot_xys": np.asarray(message["robot_xy"]).copy(),
                "all_robot_yaws": np.asarray(message["robot_yaw"]).copy(),
                "focal_idx": robot_id,
            }
            item: dict[str, Any] = {
                "obs": observations[robot_id].cpu(),
                "neighbors": neighbors[robot_id].cpu(),
                "neighbor_mask": neighbor_mask[robot_id].cpu(),
                "depth": (
                    None
                    if depth is None
                    else depth[robot_id].to(device="cpu", dtype=torch.float16)
                ),
                "map": None if map_patch is None else map_patch[robot_id].cpu(),
                "rgb": None if rgb is None else rgb[robot_id].cpu(),
                "action": actions[robot_id].cpu(),
                "world": world,
            }
            if route_guidance is not None:
                item["route_mode"] = torch.tensor(
                    int(route_guidance.modes[robot_id]), dtype=torch.int8
                )
                item["route_robot_id"] = torch.tensor(
                    robot_id, dtype=torch.int16
                )
                path = route_guidance.paths[robot_id]
                if path is not None:
                    world["route_sparse_path"] = path.copy()
                    world["route_sparse_target"] = path[
                        route_guidance.indices[robot_id]
                    ].copy()
            live_episode.append(item)

    def finish_tails(self) -> None:
        """Keep sufficiently long non-success-filtered finite-run tails."""
        for robot_id, live_episode in enumerate(self.live):
            if not live_episode:
                continue
            episode = None if self.only_success else self._build(live_episode)
            if episode is None:
                self.discarded += 1
            else:
                self.completed.append(episode)
            self.live[robot_id] = []

    def _build(self, steps: list[dict[str, Any]]) -> dict[str, Any] | None:
        if len(steps) < self.min_episode_len:
            return None

        def optional_stack(key: str):
            return (
                torch.stack([step[key] for step in steps])
                if steps[0][key] is not None
                else None
            )

        episode = {
            "obs": torch.stack([step["obs"] for step in steps]),
            "neighbors": torch.stack([step["neighbors"] for step in steps]),
            "neighbor_mask": torch.stack(
                [step["neighbor_mask"] for step in steps]
            ),
            "depth": optional_stack("depth"),
            "map": optional_stack("map"),
            "rgb": optional_stack("rgb"),
            "action": torch.stack([step["action"] for step in steps]),
            "world": panel_render.stack_world(steps),
        }
        if "route_mode" in steps[0]:
            episode["route_mode"] = torch.stack(
                [step["route_mode"] for step in steps]
            )
            episode["route_robot_id"] = steps[0]["route_robot_id"]
        return episode


__all__ = ["PPOEpisodeBuffer"]
