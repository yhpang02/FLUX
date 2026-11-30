"""Small Torch-only multimodal VO policy for privileged data collection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
import torch


MODE_NAMES = ("straight", "left", "right", "yield")


def rollout_unicycle(
    start_xy: torch.Tensor,
    start_yaw: torch.Tensor,
    linear_velocity: torch.Tensor,
    angular_velocity: torch.Tensor,
    *,
    horizon: int,
    dt: float,
) -> torch.Tensor:
    """Roll out constant ``(v,w)`` candidates as ``[B,K,H,3]`` world poses."""
    if start_xy.ndim != 2 or start_xy.shape[1] != 2:
        raise ValueError("start_xy must be [B,2]")
    if linear_velocity.shape != angular_velocity.shape:
        raise ValueError("linear/angular candidate shapes must match")
    if linear_velocity.ndim != 2 or linear_velocity.shape[0] != len(start_xy):
        raise ValueError("candidate velocities must be [B,K]")
    times = torch.arange(
        1, int(horizon) + 1, device=start_xy.device, dtype=start_xy.dtype
    ) * float(dt)
    yaw = start_yaw[:, None, None] + angular_velocity[:, :, None] * times
    previous_yaw = torch.cat((
        start_yaw[:, None, None].expand(-1, linear_velocity.shape[1], 1),
        yaw[:, :, :-1],
    ), dim=2)
    dx = linear_velocity[:, :, None] * previous_yaw.cos() * float(dt)
    dy = linear_velocity[:, :, None] * previous_yaw.sin() * float(dt)
    xy = start_xy[:, None, None] + torch.stack((dx, dy), dim=-1).cumsum(dim=2)
    return torch.cat((xy, yaw[..., None]), dim=-1)


@dataclass(frozen=True)
class VOConfig:
    horizon: int = 8
    trajectory_dt: float = 0.16
    interaction_distance: float = 3.0
    mode_trigger_distance: float = 2.0
    collision_distance: float = 0.8
    action_smoothing: float = 0.2
    waypoint_lookahead: int = 0
    heading_gain: float = 1.0
    mode_hold_steps: int = 25

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any] | None) -> "VOConfig":
        values = dict(values or {})
        unknown = sorted(set(values) - set(cls.__dataclass_fields__))
        if unknown:
            raise ValueError(f"Unknown VO policy fields: {unknown}")
        result = cls(**values)
        if result.horizon <= 0 or result.trajectory_dt <= 0:
            raise ValueError("VO horizon and trajectory_dt must be positive")
        if result.waypoint_lookahead < 0:
            raise ValueError("VO waypoint_lookahead cannot be negative")
        if not 0.0 < result.collision_distance <= result.mode_trigger_distance:
            raise ValueError(
                "VO collision_distance must be positive and no greater than "
                "mode_trigger_distance"
            )
        if result.mode_trigger_distance > result.interaction_distance:
            raise ValueError(
                "VO mode_trigger_distance cannot exceed interaction_distance"
            )
        if result.heading_gain <= 0.0:
            raise ValueError("VO heading_gain must be positive")
        if result.mode_hold_steps <= 0:
            raise ValueError("VO mode_hold_steps must be positive")
        if not 0.0 <= result.action_smoothing < 1.0:
            raise ValueError("VO action_smoothing must be in [0,1)")
        return result


class VOMultimodalPolicy:
    """Select balanced straight/left/right/yield primitives for each robot."""

    def __init__(self, config: Mapping[str, Any] | None = None, *, device: str = "cuda"):
        self.config = VOConfig.from_mapping(config)
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.nav_manager = None
        self.episode_ids: np.ndarray | None = None
        self.previous_actions: torch.Tensor | None = None
        self.step_ids: np.ndarray | None = None

    def initialize(self, nav_manager) -> None:
        self.nav_manager = nav_manager
        count = int(nav_manager.config.num_robots)
        self.episode_ids = np.zeros(count, dtype=np.int64)
        self.step_ids = np.zeros(count, dtype=np.int64)
        self.previous_actions = torch.zeros(count, 2, device=self.device)
        self.max_linear = float(nav_manager.config.rl_max_linear_velocity)
        self.max_angular = float(nav_manager.config.rl_max_angular_velocity)
        self.robot_offset = int(nav_manager.config.num_humanoids)
        self.robot_radius = float(nav_manager.config.agent_radius)
        # The A* planner map is already inflated by planning_clearance, so a
        # center-point lookup also respects the robot footprint and margin.
        task = getattr(nav_manager, "task", None)
        planner = getattr(task, "planner", None)
        static_map = getattr(planner, "map_dialate", None)
        if static_map is None:
            static_map = nav_manager.obstacle_map
        self.obstacle_map = torch.as_tensor(
            np.asarray(static_map, dtype=np.uint8),
            device=self.device,
            dtype=torch.bool,
        )
        self.map_origin = tuple(float(x) for x in nav_manager.config.map_origin_xy)
        self.map_resolution = float(nav_manager.config.map_resolution)

    def reset(self, robot_ids: np.ndarray) -> None:
        if self.episode_ids is None or self.previous_actions is None:
            return
        ids = np.asarray(robot_ids, dtype=np.int64)
        self.episode_ids[ids] += 1
        if self.step_ids is not None:
            self.step_ids[ids] = 0
        self.previous_actions[torch.as_tensor(ids, device=self.device)] = 0.0

    def _candidate_controls(
        self, batch: int, base_angular: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Eight variants per semantic mode. Values below are fractions of the
        # physical velocity limits, not normalized drive actions.
        straight_v = torch.linspace(0.55, 1.00, 8, device=self.device)
        straight_w = torch.linspace(-0.10, 0.10, 8, device=self.device)
        turn_v = torch.linspace(0.40, 0.82, 8, device=self.device)
        turn_w = torch.linspace(0.25, 0.90, 8, device=self.device)
        yield_v = torch.linspace(0.00, 0.42, 8, device=self.device)
        yield_w = torch.linspace(-0.12, 0.12, 8, device=self.device)
        linear = torch.cat((straight_v, turn_v, turn_v, yield_v)).mul(
            self.max_linear
        )
        angular_offsets = torch.cat((straight_w, turn_w, -turn_w, yield_w)).mul(
            self.max_angular
        )
        if base_angular is None:
            base_angular = torch.zeros(batch, device=self.device)
        if base_angular.shape != (batch,):
            raise ValueError("base_angular must be [B]")
        angular = base_angular[:, None] + angular_offsets[None]
        modes = torch.arange(4, device=self.device).repeat_interleave(8)
        return (
            linear.clamp(0.0, self.max_linear).expand(batch, -1),
            angular.clamp(-self.max_angular, self.max_angular),
            modes,
        )

    def _static_collision(self, trajectories: torch.Tensor) -> torch.Tensor:
        x, y = trajectories[..., 0], trajectories[..., 1]
        px = torch.round((x - self.map_origin[0]) / self.map_resolution).long()
        py = torch.round(
            (self.obstacle_map.shape[0] - 1)
            - (y - self.map_origin[1]) / self.map_resolution
        ).long()
        outside = (
            (px < 0) | (px >= self.obstacle_map.shape[1])
            | (py < 0) | (py >= self.obstacle_map.shape[0])
        )
        px = px.clamp(0, self.obstacle_map.shape[1] - 1)
        py = py.clamp(0, self.obstacle_map.shape[0] - 1)
        occupied = self.obstacle_map[py, px]
        return (outside | occupied).any(dim=2)

    def act(self, *, positions, velocities, robot_yaws, goals, nav_manager):
        if self.episode_ids is None or self.previous_actions is None:
            raise RuntimeError("initialize() must be called before act()")
        positions = torch.as_tensor(positions, device=self.device, dtype=torch.float32)
        velocities = torch.as_tensor(velocities, device=self.device, dtype=torch.float32)
        yaws = torch.as_tensor(robot_yaws, device=self.device, dtype=torch.float32)
        robot_xy = positions[self.robot_offset:]
        batch = len(robot_xy)

        # Track a look-ahead A* waypoint. Multimodal turns are offsets around
        # this nominal steering command, so a completed avoidance manoeuvre
        # naturally converges back to the route instead of holding world w=0.
        waypoint_values = []
        for rid in range(batch):
            agent_id = self.robot_offset + rid
            path = nav_manager.paths_xy[agent_id]
            waypoint_id = min(
                int(nav_manager.waypoint_ids[agent_id])
                + self.config.waypoint_lookahead,
                len(path) - 1,
            )
            waypoint_values.append(path[waypoint_id])
        waypoint = torch.as_tensor(
            np.stack(waypoint_values), device=self.device, dtype=torch.float32
        )
        target_yaw = torch.atan2(
            waypoint[:, 1] - robot_xy[:, 1], waypoint[:, 0] - robot_xy[:, 0]
        )
        yaw_error = torch.atan2((target_yaw - yaws).sin(), (target_yaw - yaws).cos())
        base_angular = (self.config.heading_gain * yaw_error).clamp(
            -self.max_angular, self.max_angular
        )
        linear, angular, candidate_modes = self._candidate_controls(
            batch, base_angular
        )
        # A forward-only Carter must turn in place when the route lies to the
        # side or behind it. Without this gate, large randomized spawn heading
        # offsets make every primitive drive into nearby agents while turning.
        heading_speed_scale = yaw_error.cos().clamp(0.0, 1.0)
        waypoint_distance = (waypoint - robot_xy).norm(dim=1)
        horizon_distance = max(
            self.max_linear * self.config.horizon * self.config.trajectory_dt,
            1.0e-6,
        )
        distance_speed_scale = (waypoint_distance / horizon_distance).clamp(
            0.0, 1.0
        )
        linear = linear * (heading_speed_scale * distance_speed_scale)[:, None]
        # Apply actuator smoothing before rollout so collision checking sees
        # exactly the command that will be executed, including handover lag.
        alpha = self.config.action_smoothing
        previous_linear = self.previous_actions[:, 0] * self.max_linear
        previous_angular = self.previous_actions[:, 1] * self.max_angular
        linear = alpha * previous_linear[:, None] + (1.0 - alpha) * linear
        angular = alpha * previous_angular[:, None] + (1.0 - alpha) * angular
        trajectories = rollout_unicycle(
            robot_xy, yaws, linear, angular,
            horizon=self.config.horizon, dt=self.config.trajectory_dt,
        )

        # Score against every moving agent. The focal robot is masked out.
        times = torch.arange(
            1, self.config.horizon + 1,
            device=self.device, dtype=torch.float32,
        ) * self.config.trajectory_dt
        agent_future = positions[None, :, None, :] + velocities[None, :, None, :] * times[None, None, :, None]
        distance = (
            trajectories[:, :, None, :, :2] - agent_future[:, None]
        ).norm(dim=-1)
        robot_ids = self.robot_offset + torch.arange(batch, device=self.device)
        distance[torch.arange(batch, device=self.device), :, robot_ids, :] = float("inf")
        min_clearance = distance.amin(dim=(2, 3))
        if self.robot_offset > 0:
            pedestrian_clearance = distance[:, :, :self.robot_offset].amin(
                dim=(2, 3)
            )
        else:
            pedestrian_clearance = torch.full_like(min_clearance, float("inf"))

        start_distance = (waypoint - robot_xy).norm(dim=1, keepdim=True)
        final_distance = (waypoint[:, None] - trajectories[:, :, -1, :2]).norm(dim=2)
        progress = start_distance - final_distance
        final_heading_error = torch.atan2(
            (target_yaw[:, None] - trajectories[:, :, -1, 2]).sin(),
            (target_yaw[:, None] - trajectories[:, :, -1, 2]).cos(),
        ).abs()
        static_collision = self._static_collision(trajectories)
        dynamic_collision = min_clearance < self.config.collision_distance
        unsafe = dynamic_collision | static_collision
        score = (
            4.0 * progress
            + 1.5 * min_clearance.clamp(max=self.config.interaction_distance)
            - final_heading_error
            - 0.15 * angular.abs()
            - 100.0 * dynamic_collision.float()
            - 100.0 * static_collision.float()
        )

        if self.step_ids is None:
            raise RuntimeError("VO step state is not initialized")
        phase = self.step_ids // self.config.mode_hold_steps
        assigned = torch.as_tensor(
            (np.arange(batch) + self.episode_ids + phase) % len(MODE_NAMES),
            device=self.device,
        )
        straight = candidate_modes == 0
        straight_clearance = pedestrian_clearance[:, straight].amin(dim=1)
        interaction = straight_clearance < self.config.mode_trigger_distance
        desired = torch.where(interaction, assigned, torch.zeros_like(assigned))
        mode_mask = candidate_modes[None] == desired[:, None]
        selected_score = score.masked_fill(~mode_mask, float("-inf"))
        selected = selected_score.argmax(dim=1)
        selected_invalid = unsafe[
            torch.arange(batch, device=self.device), selected
        ]
        if bool(selected_invalid.any()):
            fallback = score.argmax(dim=1)
            selected = torch.where(selected_invalid, fallback, selected)
            desired = torch.where(selected_invalid, candidate_modes[fallback], desired)

        rows = torch.arange(batch, device=self.device)
        physical = torch.stack((linear[rows, selected], angular[rows, selected]), dim=1)
        no_feasible_candidate = unsafe.all(dim=1)
        physical[no_feasible_candidate] = 0.0
        desired = torch.where(
            no_feasible_candidate,
            torch.full_like(desired, MODE_NAMES.index("yield")),
            desired,
        )
        normalized = torch.stack((
            physical[:, 0] / max(self.max_linear, 1.0e-6),
            physical[:, 1] / max(self.max_angular, 1.0e-6),
        ), dim=1)
        self.previous_actions.copy_(normalized)
        self.step_ids += 1
        return normalized, desired.detach().cpu().numpy().astype(np.int8)


__all__ = ["MODE_NAMES", "VOConfig", "VOMultimodalPolicy", "rollout_unicycle"]
