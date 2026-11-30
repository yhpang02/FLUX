# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0

"""Track FLUX local waypoint trajectories with CrowdSim's unicycle robot."""

from __future__ import annotations

import importlib
import numpy as np
from pathlib import Path
import sys
import torch


class FluxTrajectoryController:
    def __init__(
        self,
        *,
        lookahead_index: int = 3,
        linear_gain: float = 1.0,
        angular_gain: float = 1.5,
        max_linear_velocity: float = 1.0,
        max_angular_velocity: float = 1.0,
    ) -> None:
        self.lookahead_index = int(lookahead_index)
        self.linear_gain = float(linear_gain)
        self.angular_gain = float(angular_gain)
        self.max_linear_velocity = float(max_linear_velocity)
        self.max_angular_velocity = float(max_angular_velocity)

    def __call__(self, camera_local_selected_trajectory: torch.Tensor) -> torch.Tensor:
        if (
            camera_local_selected_trajectory.ndim != 3
            or camera_local_selected_trajectory.shape[-1] < 2
        ):
            raise ValueError(
                "Expected selected camera-local FLUX trajectories [B,H,3], got "
                f"{camera_local_selected_trajectory.shape}"
            )
        index = min(
            max(self.lookahead_index, 0),
            camera_local_selected_trajectory.shape[1] - 1,
        )
        camera_local_lookahead_point = camera_local_selected_trajectory[
            :, index, :2
        ]
        camera_local_distance = torch.linalg.vector_norm(
            camera_local_lookahead_point, dim=-1
        )
        camera_local_heading = torch.atan2(
            camera_local_lookahead_point[:, 1],
            camera_local_lookahead_point[:, 0],
        )
        linear = (self.linear_gain * camera_local_distance).clamp(
            0.0, self.max_linear_velocity
        )
        # Reduce forward speed for targets behind or far to the side.
        linear = linear * torch.cos(camera_local_heading).clamp(0.0, 1.0)
        angular = (self.angular_gain * camera_local_heading).clamp(
            -self.max_angular_velocity, self.max_angular_velocity
        )
        return torch.stack(
            (
                linear / max(self.max_linear_velocity, 1.0e-6),
                angular / max(self.max_angular_velocity, 1.0e-6),
            ),
            dim=-1,
        )


class OfficialFluxMPCController:
    """Track the full FLUX path with the official CasADi MPC controller."""

    def __init__(
        self,
        flux_root: str | Path,
        *,
        horizon: int = 15,
        desired_velocity: float = 0.5,
        max_linear_velocity: float = 0.5,
        max_angular_velocity: float = 0.6,
        reference_gap: int = 3,
        control_index: int = 1,
        fallback_controller: FluxTrajectoryController | None = None,
        mpc_factory=None,
    ) -> None:
        self.horizon = int(horizon)
        self.desired_velocity = float(desired_velocity)
        self.max_linear_velocity = float(max_linear_velocity)
        self.max_angular_velocity = float(max_angular_velocity)
        self.reference_gap = int(reference_gap)
        self.control_index = int(control_index)
        self.fallback_controller = fallback_controller
        self._warned_fallback = False
        self._mpc_factory = mpc_factory or self._load_official_mpc(flux_root)
        self.last_predicted_world_camera_states: np.ndarray | None = None

    @staticmethod
    def _load_official_mpc(flux_root: str | Path):
        flux_root = Path(flux_root).expanduser().resolve()
        tracking_file = flux_root / "utils_tasks" / "tracking_utils.py"
        if not tracking_file.is_file():
            raise FileNotFoundError(f"Official FLUX MPC not found: {tracking_file}")
        root_str = str(flux_root)
        if root_str not in sys.path:
            sys.path.insert(0, root_str)
        try:
            module = importlib.import_module("utils_tasks.tracking_utils")
        except ModuleNotFoundError as exc:
            if exc.name == "casadi":
                raise ModuleNotFoundError(
                    "Official FLUX MPC requires CasADi. Install it in the IsaacLab "
                    "environment with: python -m pip install casadi scipy"
                ) from exc
            raise
        return module.MPC_Controller

    def __call__(
        self,
        camera_local_selected_trajectory: torch.Tensor,
        reference_world_camera_position_xy: np.ndarray,
        reference_world_camera_yaw: np.ndarray,
        current_world_camera_position_xy: np.ndarray | None = None,
        current_world_camera_yaw: np.ndarray | None = None,
    ) -> torch.Tensor:
        if camera_local_selected_trajectory.ndim != 3 or camera_local_selected_trajectory.shape[-1] < 2:
            raise ValueError(
                "Expected selected camera-local FLUX trajectories [B,H,3], got "
                f"{camera_local_selected_trajectory.shape}"
            )
        camera_local_selected_trajectory_numpy = (
            camera_local_selected_trajectory.detach().cpu().numpy()
        )
        reference_world_camera_position_xy = np.asarray(
            reference_world_camera_position_xy
        )
        reference_world_camera_yaw = np.asarray(reference_world_camera_yaw)
        current_world_camera_position_xy = np.asarray(
            reference_world_camera_position_xy
            if current_world_camera_position_xy is None
            else current_world_camera_position_xy
        )
        current_world_camera_yaw = np.asarray(
            reference_world_camera_yaw
            if current_world_camera_yaw is None else current_world_camera_yaw
        )
        camera_control_commands: list[list[float]] = []
        predicted_world_camera_states: list[np.ndarray] = []
        self.last_predicted_world_camera_states = None
        try:
            for robot_id in range(camera_local_selected_trajectory_numpy.shape[0]):
                reference_world_camera_trajectory = camera_local_trajectories_to_world(
                    camera_local_selected_trajectory_numpy[robot_id],
                    reference_world_camera_position_xy[robot_id],
                    float(reference_world_camera_yaw[robot_id]),
                )
                mpc = self._mpc_factory(
                    reference_world_camera_trajectory,
                    N=self.horizon,
                    desired_v=self.desired_velocity,
                    v_max=self.max_linear_velocity,
                    w_max=self.max_angular_velocity,
                    ref_gap=self.reference_gap,
                )
                camera_controls, predicted_world_camera_state = mpc.solve(
                    np.array(
                        [
                            current_world_camera_position_xy[robot_id, 0],
                            current_world_camera_position_xy[robot_id, 1],
                            current_world_camera_yaw[robot_id],
                        ],
                        dtype=np.float64,
                    )
                )
                index = min(
                    max(self.control_index, 0), len(camera_controls) - 1
                )
                camera_control_commands.append(
                    [
                        float(camera_controls[index, 0]),
                        float(camera_controls[index, 1]),
                    ]
                )
                predicted_world_camera_states.append(
                    np.asarray(predicted_world_camera_state, dtype=np.float64)
                )
        except Exception as exc:
            if self.fallback_controller is None:
                raise RuntimeError(f"Official FLUX MPC solve failed: {exc}") from exc
            if not self._warned_fallback:
                print(f"[FLUX] WARNING: MPC solve failed; using lookahead fallback: {exc}")
                self._warned_fallback = True
            return self.fallback_controller(camera_local_selected_trajectory)

        self.last_predicted_world_camera_states = np.asarray(
            predicted_world_camera_states
        )
        command = torch.as_tensor(
            camera_control_commands,
            dtype=camera_local_selected_trajectory.dtype,
            device=camera_local_selected_trajectory.device,
        )
        command[:, 0] = command[:, 0].clamp(0.0, self.max_linear_velocity)
        command[:, 1] = command[:, 1].clamp(
            -self.max_angular_velocity, self.max_angular_velocity
        )
        command[:, 0] /= max(self.max_linear_velocity, 1.0e-6)
        command[:, 1] /= max(self.max_angular_velocity, 1.0e-6)
        return command


def camera_local_trajectories_to_world(
    camera_local_trajectories: np.ndarray,
    world_camera_position_xy: np.ndarray,
    world_camera_yaw: float,
) -> np.ndarray:
    """Transform camera-local FLUX waypoints into world XY coordinates."""
    camera_local_xy = np.asarray(camera_local_trajectories)[..., :2]
    cosine, sine = np.cos(world_camera_yaw), np.sin(world_camera_yaw)
    world_camera_trajectories = np.empty_like(camera_local_xy, dtype=np.float32)
    world_camera_trajectories[..., 0] = (
        world_camera_position_xy[0]
        + cosine * camera_local_xy[..., 0]
        - sine * camera_local_xy[..., 1]
    )
    world_camera_trajectories[..., 1] = (
        world_camera_position_xy[1]
        + sine * camera_local_xy[..., 0]
        + cosine * camera_local_xy[..., 1]
    )
    return world_camera_trajectories
