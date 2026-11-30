"""Isaac-independent candidate selection, transforms, clock, and MPC wrapper."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


class FixedPeriodControlClock:
    def __init__(self, period: float, simulation_dt: float) -> None:
        self.period = float(period)
        self.simulation_dt = float(simulation_dt)
        if self.period <= 0.0 or self.simulation_dt <= 0.0:
            raise ValueError("control period and simulation_dt must be positive")
        self.remaining = 0.0

    def step(self, *, force: bool = False) -> bool:
        due = force or self.remaining <= 1e-9
        if force:
            self.remaining = self.period
        elif due:
            self.remaining += self.period
        self.remaining -= self.simulation_dt
        return due


def robot_trajectories_to_world(
    trajectories: np.ndarray,
    robot_xy: np.ndarray,
    robot_yaw: np.ndarray,
) -> np.ndarray:
    """Transform ``[B,...,H,2]`` forward/left points into world XY."""
    value = np.asarray(trajectories, dtype=np.float64)
    xy = np.asarray(robot_xy, dtype=np.float64)
    yaw = np.asarray(robot_yaw, dtype=np.float64)
    if value.shape[0] != len(xy) or value.shape[0] != len(yaw) or value.shape[-1] != 2:
        raise ValueError("Trajectory batch, robot poses, and yaw must agree")
    c, s = np.cos(yaw), np.sin(yaw)
    rotation = np.stack((np.stack((c, -s), -1), np.stack((s, c), -1)), -2)
    return np.einsum("bij,b...hj->b...hi", rotation, value) + xy.reshape(
        (len(xy),) + (1,) * (value.ndim - 2) + (2,)
    )


def world_goals_to_robot_frame(
    robot_xy: np.ndarray, robot_yaw: np.ndarray, goal_xy: np.ndarray
) -> torch.Tensor:
    delta = np.asarray(goal_xy) - np.asarray(robot_xy)
    c, s = np.cos(robot_yaw), np.sin(robot_yaw)
    return torch.from_numpy(np.stack((c * delta[:, 0] + s * delta[:, 1], -s * delta[:, 0] + c * delta[:, 1]), axis=-1).astype(np.float32))


def clear_reset_actions(actions: torch.Tensor, reset_mask: np.ndarray | torch.Tensor) -> torch.Tensor:
    mask = torch.as_tensor(reset_mask, dtype=torch.bool, device=actions.device)
    result = actions.clone()
    result[mask] = 0.0
    return result


def trajectory_turn_metrics(
    trajectories: torch.Tensor, *, trajectory_dt: float
) -> dict[str, torch.Tensor]:
    """Measure how much selected robot-local trajectories actually turn."""
    if trajectories.ndim != 3 or trajectories.shape[-1] != 2:
        raise ValueError("Trajectories must be [B,H,2]")
    origin = torch.zeros_like(trajectories[:, :1])
    increments = torch.diff(torch.cat((origin, trajectories), dim=1), dim=1)
    headings = torch.atan2(increments[..., 1], increments[..., 0])
    heading_delta = torch.atan2(
        torch.sin(headings[:, 1:] - headings[:, :-1]),
        torch.cos(headings[:, 1:] - headings[:, :-1]),
    )
    initial_omega = 2.0 * headings[:, :1] / trajectory_dt
    angular_velocity = torch.cat((initial_omega, heading_delta / trajectory_dt), dim=1)
    near_count = min(3, trajectories.shape[1])
    return {
        "near_abs_lateral_m": trajectories[:, :near_count, 1].abs().mean(dim=1),
        "final_abs_lateral_m": trajectories[:, -1, 1].abs(),
        "mean_abs_omega": angular_velocity.abs().mean(dim=1),
        "max_abs_omega": angular_velocity.abs().amax(dim=1),
    }


def score_trajectories(
    trajectories: torch.Tensor,
    point_goal: torch.Tensor,
    neighbors: torch.Tensor,
    neighbor_mask: torch.Tensor,
    *,
    trajectory_dt: float,
    neighbor_radius: float,
    max_linear_velocity: float,
    safety_distance: float,
    collision_distance: float,
    progress_weight: float,
    safety_weight: float,
    smoothness_weight: float,
    feasibility_weight: float,
    collision_penalty: float,
    geometry_bev: torch.Tensor | None = None,
    bev_x_range: tuple[float, float] | None = None,
    bev_y_range: tuple[float, float] | None = None,
    static_safety_distance: float = 0.6,
    static_collision_distance: float = 0.35,
    static_safety_weight: float = 4.0,
    static_collision_penalty: float = 100.0,
    static_samples_per_segment: int = 4,
) -> torch.Tensor:
    """Score geometry, dynamic safety, smoothness, and trackability."""
    goal_distance = torch.linalg.vector_norm(
        trajectories - point_goal[:, None, None, :], dim=-1
    )[..., -1]
    progress = point_goal.norm(dim=-1)[:, None] - goal_distance
    origin = torch.zeros_like(trajectories[..., :1, :])
    increments = torch.diff(torch.cat((origin, trajectories), dim=-2), dim=-2)
    speed = increments.norm(dim=-1) / trajectory_dt
    excess_speed = torch.relu(speed - max_linear_velocity).mean(dim=-1)
    backward_motion = torch.relu(-increments[..., 0]).mean(dim=-1) / trajectory_dt
    acceleration = torch.diff(increments, dim=-2)
    smoothness = acceleration.norm(dim=-1).mean(dim=-1)

    distance = neighbors[..., 0].clamp(0.0, 1.0) * neighbor_radius
    neighbor_xy = torch.stack(
        (distance * neighbors[..., 2], distance * neighbors[..., 1]), dim=-1
    )
    neighbor_velocity = neighbors[..., 3:5] * max_linear_velocity
    times = torch.arange(
        1, trajectories.shape[-2] + 1,
        device=trajectories.device, dtype=trajectories.dtype,
    ) * trajectory_dt
    predicted_neighbors = neighbor_xy[:, :, None] + neighbor_velocity[:, :, None] * times[None, None, :, None]
    separation = trajectories[:, :, None] - predicted_neighbors[:, None]
    distances = separation.norm(dim=-1).masked_fill(
        ~neighbor_mask[:, None, :, None], float("inf")
    )
    minimum = distances.amin(dim=(2, 3))
    proximity = torch.relu(safety_distance - minimum)
    collision = minimum < collision_distance
    score = (
        progress_weight * progress
        - safety_weight * proximity
        - smoothness_weight * smoothness
        - feasibility_weight * (excess_speed + backward_motion)
        - collision_penalty * collision.to(trajectories.dtype)
    )
    if geometry_bev is None:
        return score
    if bev_x_range is None or bev_y_range is None:
        raise ValueError("BEV x/y ranges are required with geometry_bev")
    if geometry_bev.ndim != 4 or geometry_bev.shape[0] != trajectories.shape[0]:
        raise ValueError("geometry_bev must be [B,C,H,W] and match trajectory batch")
    if min(static_safety_distance, static_collision_distance) < 0.0:
        raise ValueError("static obstacle distances must be non-negative")
    if static_safety_distance < static_collision_distance:
        raise ValueError("static_safety_distance must be >= static_collision_distance")
    if static_samples_per_segment <= 0:
        raise ValueError("static_samples_per_segment must be positive")

    occupied = geometry_bev[:, :1].to(trajectories.dtype).clamp(0.0, 1.0)
    height, width = occupied.shape[-2:]
    x_resolution = (bev_x_range[1] - bev_x_range[0]) / height
    y_resolution = (bev_y_range[1] - bev_y_range[0]) / width

    def dilate(radius: float) -> torch.Tensor:
        row_radius = int(np.ceil(radius / x_resolution))
        col_radius = int(np.ceil(radius / y_resolution))
        return F.max_pool2d(
            occupied,
            kernel_size=(2 * row_radius + 1, 2 * col_radius + 1),
            stride=1,
            padding=(row_radius, col_radius),
        )

    origin = torch.zeros_like(trajectories[..., :1, :])
    segment_start = torch.cat((origin, trajectories[..., :-1, :]), dim=-2)
    fractions = torch.linspace(
        1.0 / static_samples_per_segment,
        1.0,
        static_samples_per_segment,
        device=trajectories.device,
        dtype=trajectories.dtype,
    )
    dense = segment_start[..., None, :] + (
        trajectories - segment_start
    )[..., None, :] * fractions[:, None]
    dense = dense.flatten(-3, -2)
    grid_x = 2.0 * (dense[..., 1] - bev_y_range[0]) / (
        bev_y_range[1] - bev_y_range[0]
    ) - 1.0
    grid_y = 1.0 - 2.0 * (dense[..., 0] - bev_x_range[0]) / (
        bev_x_range[1] - bev_x_range[0]
    )
    grid = torch.stack((grid_x, grid_y), dim=-1)

    def sample(cost_map: torch.Tensor) -> torch.Tensor:
        batch, candidates_count, samples, _ = grid.shape
        values = F.grid_sample(
            cost_map,
            grid.reshape(batch, candidates_count * samples, 1, 2),
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        )
        return values.reshape(batch, candidates_count, samples).amax(dim=-1)

    static_proximity = sample(dilate(static_safety_distance))
    static_collision = sample(dilate(static_collision_distance)) > 0.5
    return (
        score
        - static_safety_weight * static_proximity
        - static_collision_penalty * static_collision.to(score.dtype)
    )


class BEVCFMMPC:
    """Batched MPC tracker for BEV-CFM world-frame trajectories."""

    def __init__(
        self,
        *,
        horizon: int,
        max_linear_velocity: float,
        max_angular_velocity: float,
        control_index: int,
        action_linear_scale: float,
        action_angular_scale: float,
        prediction_dt: float,
        position_weight: float,
        heading_weight: float,
        terminal_position_weight: float,
        terminal_heading_weight: float,
        linear_control_weight: float,
        angular_control_weight: float,
        linear_delta_weight: float,
        angular_delta_weight: float,
        solver_max_iterations: int,
        solver_acceptable_tolerance: float,
        solver_acceptable_objective_change: float,
        mpc_factory=None,
    ) -> None:
        self.horizon = int(horizon)
        self.max_linear_velocity = float(max_linear_velocity)
        self.max_angular_velocity = float(max_angular_velocity)
        self.control_index = int(control_index)
        self.action_linear_scale = float(action_linear_scale)
        self.action_angular_scale = float(action_angular_scale)
        self.controller_kwargs = {
            "prediction_dt": float(prediction_dt),
            "position_weight": float(position_weight),
            "heading_weight": float(heading_weight),
            "terminal_position_weight": float(terminal_position_weight),
            "terminal_heading_weight": float(terminal_heading_weight),
            "linear_control_weight": float(linear_control_weight),
            "angular_control_weight": float(angular_control_weight),
            "linear_delta_weight": float(linear_delta_weight),
            "angular_delta_weight": float(angular_delta_weight),
            "solver_max_iterations": int(solver_max_iterations),
            "solver_acceptable_tolerance": float(solver_acceptable_tolerance),
            "solver_acceptable_objective_change": float(solver_acceptable_objective_change),
        }
        if min(
            self.horizon, self.max_linear_velocity, self.max_angular_velocity,
            self.action_linear_scale, self.action_angular_scale,
        ) <= 0:
            raise ValueError("MPC horizon and velocity scales must be positive")
        if mpc_factory is None:
            try:
                from CrowdSim.mpc.trajectory_tracking import (
                    TrajectoryTrendMPCController,
                )
            except ModuleNotFoundError as error:
                if error.name == "casadi":
                    raise ModuleNotFoundError(
                        "BEV-CFM MPC requires CasADi and SciPy: "
                        "python -m pip install casadi scipy"
                    ) from error
                raise
            mpc_factory = TrajectoryTrendMPCController
        self.mpc_factory = mpc_factory
        self.controllers = []

    def set_trajectories(self, trajectories_world: np.ndarray) -> None:
        value = np.asarray(trajectories_world, dtype=np.float64)
        if value.ndim != 3 or value.shape[-1] != 2:
            raise ValueError("World trajectories must be [B,H,2]")
        self.controllers = [
            self.mpc_factory(
                trajectory,
                N=self.horizon,
                v_max=self.max_linear_velocity,
                w_max=self.max_angular_velocity,
                **self.controller_kwargs,
            )
            for trajectory in value
        ]

    def __call__(
        self, robot_xy: np.ndarray, robot_yaw: np.ndarray, *, device: torch.device
    ) -> torch.Tensor:
        if len(self.controllers) != len(robot_xy):
            raise RuntimeError("MPC trajectories have not been initialized")
        commands = []
        for controller, xy, yaw in zip(self.controllers, robot_xy, robot_yaw):
            controls, _ = controller.solve(np.asarray([xy[0], xy[1], yaw], dtype=np.float64))
            index = min(max(self.control_index, 0), len(controls) - 1)
            commands.append((controls[index, 0], controls[index, 1]))
        output = torch.as_tensor(commands, dtype=torch.float32, device=device)
        output[:, 0] /= self.action_linear_scale
        output[:, 1] /= self.action_angular_scale
        return output
