"""Isaac-independent runtime components used by online NavDP evaluation."""

from __future__ import annotations

from collections import deque
from functools import partial

import numpy as np
import torch

from CrowdSim.navdp.navdp_policy import IMAGE_SIZE, MEMORY_SIZE


class FixedPeriodControlClock:
    """Schedule a control tick on a faster fixed-step simulation clock.

    Non-integral ratios are represented without drift.  For example, a
    0.15-second controller on a 30 Hz simulator naturally alternates four and
    five simulation steps between control ticks.
    """

    def __init__(self, period: float, simulation_dt: float) -> None:
        self.period = float(period)
        self.simulation_dt = float(simulation_dt)
        if self.period <= 0.0 or self.simulation_dt <= 0.0:
            raise ValueError("control period and simulation dt must be positive")
        self.remaining = 0.0

    def step(self, *, force: bool = False) -> bool:
        due = force or self.remaining <= 1.0e-9
        if force:
            self.remaining = self.period
        elif due:
            # Preserve a small negative overshoot so the long-term frequency
            # remains exact when period / simulation_dt is not an integer.
            self.remaining += self.period
        self.remaining -= self.simulation_dt
        return due


class RGBHistory:
    """Independent, zero-padded RGB memories for parallel robot episodes."""

    def __init__(self, num_robots: int) -> None:
        self.histories = [deque(maxlen=MEMORY_SIZE) for _ in range(num_robots)]

    def reset(self, reset_mask: np.ndarray | torch.Tensor) -> None:
        mask = (
            reset_mask.detach().cpu().numpy().astype(bool)
            if isinstance(reset_mask, torch.Tensor)
            else np.asarray(reset_mask, dtype=bool)
        )
        if mask.shape != (len(self.histories),):
            raise ValueError(
                f"reset mask must be [{len(self.histories)}], got {mask.shape}"
            )
        for robot_id in np.flatnonzero(mask):
            self.histories[int(robot_id)].clear()

    def push(self, rgb: torch.Tensor) -> torch.Tensor:
        if rgb.ndim != 4 or tuple(rgb.shape[1:]) != (3, IMAGE_SIZE, IMAGE_SIZE):
            raise ValueError(
                f"RGB must be [B,3,{IMAGE_SIZE},{IMAGE_SIZE}], got {tuple(rgb.shape)}"
            )
        if rgb.dtype != torch.uint8:
            raise TypeError(f"RGB must be uint8, got {rgb.dtype}")
        if len(rgb) != len(self.histories):
            raise ValueError("RGB batch size does not match the robot count")
        batches = []
        for robot_id, frame in enumerate(rgb):
            history = self.histories[robot_id]
            history.append(frame.detach().clone())
            padding = [torch.zeros_like(frame) for _ in range(MEMORY_SIZE - len(history))]
            batches.append(torch.stack(padding + list(history)))
        return torch.stack(batches)


class OfficialNavDPMPC:
    """Batch wrapper around the shared full-trajectory trend MPC."""

    def __init__(
        self,
        *,
        controller_type: str = "trajectory_trend",
        horizon: int,
        max_linear_velocity: float,
        max_angular_velocity: float,
        control_index: int,
        action_linear_scale: float | None = None,
        action_angular_scale: float | None = None,
        prediction_dt: float = 0.1,
        trajectory_dt: float | None = None,
        position_weight: float = 10.0,
        heading_weight: float = 2.0,
        terminal_position_weight: float = 20.0,
        terminal_heading_weight: float = 4.0,
        linear_control_weight: float = 0.02,
        angular_control_weight: float = 0.05,
        linear_delta_weight: float = 0.05,
        angular_delta_weight: float = 0.1,
        desired_velocity: float = 0.5,
        reference_gap: int = 3,
        interpolation_ratio: int = 50,
        solver_max_iterations: int = 100,
        solver_acceptable_tolerance: float = 1e-8,
        solver_acceptable_objective_change: float = 1e-6,
        mpc_factory=None,
    ) -> None:
        self.controller_type = str(controller_type).lower()
        if self.controller_type not in {"official_navdp", "trajectory_trend"}:
            raise ValueError(
                "controller type must be official_navdp or trajectory_trend"
            )
        self.horizon = int(horizon)
        self.max_linear_velocity = float(max_linear_velocity)
        self.max_angular_velocity = float(max_angular_velocity)
        self.control_index = int(control_index)
        self.action_linear_scale = float(
            max_linear_velocity if action_linear_scale is None else action_linear_scale
        )
        self.action_angular_scale = float(
            max_angular_velocity if action_angular_scale is None else action_angular_scale
        )
        self.prediction_dt = float(prediction_dt)
        self.trajectory_dt = float(
            prediction_dt if trajectory_dt is None else trajectory_dt
        )
        self.position_weight = float(position_weight)
        self.heading_weight = float(heading_weight)
        self.terminal_position_weight = float(terminal_position_weight)
        self.terminal_heading_weight = float(terminal_heading_weight)
        self.linear_control_weight = float(linear_control_weight)
        self.angular_control_weight = float(angular_control_weight)
        self.linear_delta_weight = float(linear_delta_weight)
        self.angular_delta_weight = float(angular_delta_weight)
        self.desired_velocity = float(desired_velocity)
        self.reference_gap = int(reference_gap)
        self.interpolation_ratio = int(interpolation_ratio)
        self.solver_max_iterations = int(solver_max_iterations)
        self.solver_acceptable_tolerance = float(solver_acceptable_tolerance)
        self.solver_acceptable_objective_change = float(
            solver_acceptable_objective_change
        )
        if self.controller_type == "official_navdp":
            # These are constants in NavDP/utils_tasks/tracking_utils.py and
            # eval_pointgoal_wheeled.py. Keeping the preset closed prevents an
            # "official" run from silently using trajectory-trend parameters.
            self.horizon = 15
            self.control_index = 1
            self.position_weight = 10.0
            self.heading_weight = 0.0
            self.linear_control_weight = 0.02
            self.angular_control_weight = 0.15
            self.desired_velocity = 0.5
            self.reference_gap = 3
            self.interpolation_ratio = 50
        if self.max_linear_velocity <= 0.0 or self.max_angular_velocity <= 0.0:
            raise ValueError("Controller velocity limits must be positive")
        if self.action_linear_scale <= 0.0 or self.action_angular_scale <= 0.0:
            raise ValueError("Action velocity scales must be positive")
        if self.prediction_dt <= 0.0:
            raise ValueError("MPC prediction dt must be positive")
        if self.trajectory_dt <= 0.0:
            raise ValueError("Trajectory dt must be positive")
        if min(
            self.position_weight,
            self.heading_weight,
            self.terminal_position_weight,
            self.terminal_heading_weight,
        ) < 0.0:
            raise ValueError("MPC state weights must be non-negative")
        if min(
            self.linear_control_weight,
            self.angular_control_weight,
            self.linear_delta_weight,
            self.angular_delta_weight,
        ) < 0.0:
            raise ValueError("MPC control weights must be non-negative")
        if (
            self.solver_max_iterations <= 0
            or self.solver_acceptable_tolerance <= 0.0
            or self.solver_acceptable_objective_change <= 0.0
        ):
            raise ValueError("MPC solver parameters must be positive")
        self.mpc_factory = mpc_factory or self._load_mpc()
        self.controllers = []
        self.last_predicted_world_camera_states: np.ndarray | None = None

    def _load_mpc(self):
        from CrowdSim.mpc.trajectory_tracking import (
            OfficialNavDPMPCController,
            TrajectoryTrendMPCController,
        )
        common = {
            "prediction_dt": self.prediction_dt,
            "position_weight": self.position_weight,
            "heading_weight": self.heading_weight,
            "linear_control_weight": self.linear_control_weight,
            "angular_control_weight": self.angular_control_weight,
            "solver_max_iterations": self.solver_max_iterations,
            "solver_acceptable_tolerance": self.solver_acceptable_tolerance,
            "solver_acceptable_objective_change": (
                self.solver_acceptable_objective_change
            ),
        }
        if self.controller_type == "official_navdp":
            return partial(
                OfficialNavDPMPCController,
                desired_v=self.desired_velocity,
                ref_gap=self.reference_gap,
                interpolation_ratio=self.interpolation_ratio,
                **common,
            )
        return partial(
            TrajectoryTrendMPCController,
            terminal_position_weight=self.terminal_position_weight,
            terminal_heading_weight=self.terminal_heading_weight,
            linear_delta_weight=self.linear_delta_weight,
            angular_delta_weight=self.angular_delta_weight,
            **common,
        )

    def set_reference_world_camera_trajectories(
        self, world_camera_trajectories: np.ndarray
    ) -> None:
        value = np.asarray(world_camera_trajectories, dtype=np.float64)
        if value.ndim != 3 or value.shape[-1] != 2:
            raise ValueError("world_camera_trajectories must be [B,H,2]")
        if (
            self.controller_type == "trajectory_trend"
            and abs(self.trajectory_dt - self.prediction_dt) > 1.0e-9
        ):
            duration = value.shape[1] * self.trajectory_dt
            count = int(round(duration / self.prediction_dt))
            source_time = (
                np.arange(1, value.shape[1] + 1, dtype=np.float64)
                * self.trajectory_dt
            )
            target_time = (
                np.arange(1, count + 1, dtype=np.float64) * self.prediction_dt
            )
            value = np.stack([
                np.column_stack((
                    np.interp(target_time, source_time, trajectory[:, 0]),
                    np.interp(target_time, source_time, trajectory[:, 1]),
                ))
                for trajectory in value
            ])
        self.controllers = [
            self.mpc_factory(
                reference_world_camera_trajectory,
                N=self.horizon,
                v_max=self.max_linear_velocity,
                w_max=self.max_angular_velocity,
            )
            for reference_world_camera_trajectory in value
        ]
        self.last_predicted_world_camera_states = None

    def inherit_warm_start(self, previous: "OfficialNavDPMPC") -> None:
        """Carry solver initialization across a trajectory handover."""
        if (
            not isinstance(previous, OfficialNavDPMPC)
            or previous.controller_type != self.controller_type
            or len(previous.controllers) != len(self.controllers)
        ):
            return
        for current, old in zip(self.controllers, previous.controllers):
            if self.controller_type == "official_navdp":
                if old.last_opt_u_controls is not None:
                    current.last_opt_u_controls = np.asarray(
                        old.last_opt_u_controls
                    ).copy()
                if old.last_opt_x_states is not None:
                    current.last_opt_x_states = np.asarray(
                        old.last_opt_x_states
                    ).copy()
            else:
                if old.last_controls is not None:
                    current.last_controls = np.asarray(old.last_controls).copy()
                if old.last_states is not None:
                    current.last_states = np.asarray(old.last_states).copy()

    def __call__(
        self,
        world_camera_position_xy: np.ndarray,
        world_camera_yaw: np.ndarray,
        *,
        device: torch.device,
    ) -> torch.Tensor:
        if len(self.controllers) != len(world_camera_position_xy):
            raise RuntimeError("MPC trajectories have not been initialized")
        camera_control_commands = []
        predicted_world_camera_states = []
        self.last_predicted_world_camera_states = None
        for (
            controller,
            world_camera_position_xy_value,
            world_camera_yaw_value,
        ) in zip(
            self.controllers,
            np.asarray(world_camera_position_xy),
            np.asarray(world_camera_yaw),
        ):
            camera_controls, predicted_world_camera_state = controller.solve(
                np.asarray(
                    [
                        world_camera_position_xy_value[0],
                        world_camera_position_xy_value[1],
                        world_camera_yaw_value,
                    ],
                    dtype=np.float64,
                )
            )
            index = min(
                max(self.control_index, 0), len(camera_controls) - 1
            )
            # Official NavDP executes opt_u_controls[1].
            camera_control_commands.append(
                [
                    float(camera_controls[index, 0]),
                    float(camera_controls[index, 1]),
                ]
            )
            predicted_world_camera_states.append(
                np.asarray(predicted_world_camera_state, dtype=np.float64)
            )
        self.last_predicted_world_camera_states = np.asarray(
            predicted_world_camera_states
        )
        command = torch.as_tensor(
            camera_control_commands, dtype=torch.float32, device=device
        )
        command[:, 0] /= self.action_linear_scale
        command[:, 1] /= self.action_angular_scale
        return command


def camera_local_trajectories_to_world(
    camera_local_trajectories: np.ndarray,
    world_camera_position: np.ndarray,
    rotation_camera_to_world: np.ndarray,
) -> np.ndarray:
    """Official NavDP camera-to-world point transform, batched."""
    camera_local_trajectories = np.asarray(camera_local_trajectories)
    world_camera_trajectories = []
    for batch_id, camera_local_trajectory in enumerate(
        camera_local_trajectories
    ):
        world_camera_points = []
        for camera_local_point in camera_local_trajectory:
            camera_local_point_xyz = np.asarray(
                [camera_local_point[0], camera_local_point[1], 0.0]
            )
            world_camera_point = (
                world_camera_position[batch_id]
                + rotation_camera_to_world[batch_id] @ camera_local_point_xyz
            )
            world_camera_points.append(world_camera_point[:2])
        world_camera_trajectories.append(np.asarray(world_camera_points))
    return np.asarray(world_camera_trajectories)


def camera_pose_from_robot(
    world_robot_xy: np.ndarray,
    world_robot_yaw: np.ndarray,
    robot_local_camera_mount_position: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reconstruct the live ROS camera pose from robot pose and mount offset.

    Isaac Camera RGB buffers update for the kinematically moved robot, but its
    cached ``data.pos_w`` may retain the spawn pose.  The camera is rigidly
    mounted with ROS axes (+X forward, +Y left), so the live planar transform
    is exactly the robot yaw transform plus the configured mount translation.
    """
    world_robot_xy = np.asarray(world_robot_xy, dtype=np.float64)
    world_robot_yaw = np.asarray(world_robot_yaw, dtype=np.float64)
    robot_local_camera_mount_position = np.asarray(
        robot_local_camera_mount_position, dtype=np.float64
    )
    if (
        world_robot_xy.ndim != 2
        or world_robot_xy.shape[1] != 2
        or world_robot_yaw.shape != (len(world_robot_xy),)
    ):
        raise ValueError("world_robot_xy/world_robot_yaw must be [B,2] and [B]")
    if robot_local_camera_mount_position.shape != (3,):
        raise ValueError("camera mount position must be [3]")
    cosine, sine = np.cos(world_robot_yaw), np.sin(world_robot_yaw)
    rotation_camera_to_world = np.zeros(
        (len(world_robot_yaw), 3, 3), dtype=np.float64
    )
    rotation_camera_to_world[:, 0, 0] = cosine
    rotation_camera_to_world[:, 0, 1] = -sine
    rotation_camera_to_world[:, 1, 0] = sine
    rotation_camera_to_world[:, 1, 1] = cosine
    rotation_camera_to_world[:, 2, 2] = 1.0
    world_camera_position = np.zeros(
        (len(world_robot_yaw), 3), dtype=np.float64
    )
    world_camera_position[:, :2] = world_robot_xy + np.stack(
        (
            cosine * robot_local_camera_mount_position[0]
            - sine * robot_local_camera_mount_position[1],
            sine * robot_local_camera_mount_position[0]
            + cosine * robot_local_camera_mount_position[1],
        ),
        axis=-1,
    )
    world_camera_position[:, 2] = robot_local_camera_mount_position[2]
    return world_camera_position, rotation_camera_to_world, world_robot_yaw


def official_stop_trajectory(
    camera_local_selected_trajectory: torch.Tensor,
    scores: torch.Tensor,
    threshold: float,
) -> torch.Tensor:
    """Match ``NavDP_Policy_Agent.step_pointgoal`` stop postprocessing."""
    if scores.max() < threshold:
        camera_local_selected_trajectory = camera_local_selected_trajectory.clone()
        camera_local_selected_trajectory[:, :, 0] = 0.0
        camera_local_selected_trajectory[:, :, 1] = torch.sign(
            camera_local_selected_trajectory[:, :, 1].mean()
        )
    return camera_local_selected_trajectory


def world_goals_to_camera_frame(
    world_camera_position_xy: np.ndarray,
    world_camera_yaw: np.ndarray,
    world_goal_xy: np.ndarray,
) -> torch.Tensor:
    """Convert world XY goals to clipped camera ROS forward/left coordinates."""
    delta_world = np.asarray(world_goal_xy) - np.asarray(world_camera_position_xy)
    cosine, sine = np.cos(world_camera_yaw), np.sin(world_camera_yaw)
    camera_forward = cosine * delta_world[:, 0] + sine * delta_world[:, 1]
    camera_left = -sine * delta_world[:, 0] + cosine * delta_world[:, 1]
    camera_point_goal = np.stack(
        (camera_forward, camera_left, np.zeros_like(camera_forward)), axis=-1
    )
    camera_point_goal[:, 0] = np.clip(camera_point_goal[:, 0], 0.0, 10.0)
    camera_point_goal[:, 1] = np.clip(camera_point_goal[:, 1], -10.0, 10.0)
    return torch.from_numpy(camera_point_goal.astype(np.float32, copy=False))


def clear_reset_actions(
    actions: torch.Tensor, reset_mask: np.ndarray | torch.Tensor
) -> torch.Tensor:
    """Return normal tensor actions with completed robots set to zero.

    NavDP actions are produced under ``torch.inference_mode``.  Such tensors
    cannot be modified in-place after leaving that context, so reset handling
    is deliberately functional.
    """
    mask = torch.as_tensor(reset_mask, dtype=torch.bool, device=actions.device)
    if mask.shape != (actions.shape[0],):
        raise ValueError(
            f"reset mask must be [{actions.shape[0]}], got {tuple(mask.shape)}"
        )
    return torch.where(mask[:, None], torch.zeros_like(actions), actions)
