# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0

"""Run FLUX in CrowdSim, monolithically or as two asynchronous nodes.

Async deployment keeps Isaac alive while the navigation process may restart::

    # Terminal 1 / simulator GPU
    python CrowdSim/flux/run_flux_environment.py

    # Terminal 2 / inference GPU
    python CrowdSim/flux/run_flux_navigation.py \
        --env-config CrowdSim/config/eval/flux_policy.yaml --flux-ckpt CKPT

The environment owns physics, sensors, resets, safety watchdog and rendering.
The navigation node owns FLUX inference and trajectory control. Prefer the two
dedicated entry points above for asynchronous operation; ``--node`` remains
available here for backwards compatibility and development.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import random
import threading
import time
from collections import deque
from datetime import datetime
from multiprocessing.connection import Client, Listener
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

ASYNC_PROTOCOL_VERSION = 2

import torch  # noqa: E402

from CrowdSim.flux.models.policy_adapter import (  # noqa: E402
    FluxPolicyAdapter,
    load_flux_policy,
    world_goals_to_camera_frame,
)
from CrowdSim.flux.models.trajectory_controller import (  # noqa: E402
    FluxTrajectoryController,
    camera_local_trajectories_to_world,
)
from CrowdSim.navdp.navdp_runtime import (  # noqa: E402
    FixedPeriodControlClock,
    OfficialNavDPMPC,
    camera_pose_from_robot,
)
from CrowdSim.flux.runtime.protocol import (  # noqa: E402
    apply_episode_scoped_action,
    clear_reset_robot_rows,
    matching_episode_mask,
    validate_observation,
)
from CrowdSim.flux.runtime.topdown_video import (  # noqa: E402
    TopDownRgbVideoRecorder,
    set_follow_camera_pose,
)
from CrowdSim.utils.config_loader import cfg_path, load_config  # noqa: E402
def _load_environment_components() -> None:
    """Load Isaac-dependent components only in environment-owning processes."""
    global TrajectoryRecorder, make_canvas, render_gif, build_env
    global build_static_clearance_map, sample_static_trajectory_clearance
    from CrowdSim.flow.run_flow_policy import TrajectoryRecorder, make_canvas, render_gif
    from CrowdSim.world.builder import build_env
    from CrowdSim.flux.rewards.static_obstacle_reward import (
        build_static_clearance_map,
        sample_static_trajectory_clearance,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run official FLUX directly inside CrowdSim and render its candidates.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--env-config", default="CrowdSim/config/eval/flux_policy.yaml")
    parser.add_argument("--flux-ckpt", default=None)
    parser.add_argument(
        "--selection-mode",
        choices=("rule", "reward_model", "rule_reward_model"),
        default=None,
    )
    parser.add_argument("--reward-checkpoint", default=None)
    parser.add_argument("--flux-root", default=None)
    parser.add_argument("--normalization-config", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--num-envs", type=int, default=None)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument(
        "--eval-runs", type=int, default=1,
        help="Number of finite --steps trials before the environment stays idle.",
    )
    parser.add_argument("--sample-num", type=int, default=None)
    parser.add_argument("--cfm-steps", type=int, default=None)
    parser.add_argument("--headless", action="store_true", default=None)
    parser.add_argument("--no-headless", dest="headless", action="store_false", default=None)
    parser.add_argument("--gif-out", default=None)
    parser.add_argument(
        "--topdown-video-out",
        default=None,
        help=(
            "Record an RGB-only fixed top-down MP4. Pass the same path to the "
            "environment and navigation processes."
        ),
    )
    parser.add_argument("--ipc-host", default="127.0.0.1")
    parser.add_argument("--ipc-port", type=int, default=29571)
    parser.add_argument(
        "--realtime-factor", type=float, default=1.0,
        help="Environment simulation-time / wall-time ratio; <=0 disables pacing.",
    )
    parser.add_argument(
        "--eval-seed", type=int, default=None,
        help="Override all evaluation RNGs; use the same value for every checkpoint.",
    )
    parser.add_argument(
        "--metrics-out", default=None,
        help="Write closed-loop episode metrics as JSON (environment node).",
    )
    parser.add_argument(
        "--target-episodes", type=int, default=0,
        help="Finish a closed-loop batch after this many completed robot episodes.",
    )
    parser.add_argument(
        "--exit-on-complete", action="store_true",
        help="Exit instead of keeping the environment/navigation process idle.",
    )
    return parser.parse_args()


def _value(cli_value, section: dict, key: str, fallback):
    return cli_value if cli_value is not None else section.get(key, fallback)


def _load_optional_reward_scorer(
    model_cfg: dict,
    *,
    flux_root: Path,
    device: str,
    cfm_steps: int,
    normalization_config: str | Path | None,
):
    selection_mode = str(model_cfg.get("selection_mode", "rule")).lower()
    supported_modes = {"rule", "reward_model", "rule_reward_model"}
    if selection_mode not in supported_modes:
        raise ValueError(
            f"model.selection_mode must be one of {sorted(supported_modes)}"
        )
    if selection_mode == "rule":
        return None
    reward_checkpoint = model_cfg.get("reward_checkpoint")
    if not reward_checkpoint:
        raise ValueError(
            f"model.selection_mode={selection_mode!r} requires "
            "model.reward_checkpoint"
        )
    from CrowdSim.fluxpref.reward_model import (
        load_goal_conditioned_reward_model,
    )
    from CrowdSim.fluxpref.labeling import TEACHER_SCHEMA

    scorer, payload = load_goal_conditioned_reward_model(
        cfg_path(reward_checkpoint, PROJECT_ROOT),
        flux_root=cfg_path(flux_root, PROJECT_ROOT),
        device=device,
        integration_steps=cfm_steps,
        normalization_config=(
            cfg_path(normalization_config, PROJECT_ROOT)
            if normalization_config else None
        ),
        expected_teacher_schema=TEACHER_SCHEMA,
    )
    print(
        "[FLUX] Loaded goal-conditioned reward scorer: "
        f"{reward_checkpoint} (epoch={payload.get('epoch')})"
    )
    return scorer


class _LatestMessageChannel:
    """Reconnectable duplex IPC channel that retains only the newest message."""

    def __init__(self, address: tuple[str, int], *, server: bool) -> None:
        if address[0] not in {"127.0.0.1", "localhost"}:
            raise ValueError(
                "The pickle-based FLUX IPC channel is restricted to localhost"
            )
        self.address = address
        self.server = bool(server)
        self._connection = None
        self._connection_lock = threading.Lock()
        self._send_lock = threading.Lock()
        self._outgoing = None
        self._outgoing_lock = threading.Lock()
        self._outgoing_event = threading.Event()
        self._latest = None
        self._latest_lock = threading.Lock()
        self._closed = threading.Event()
        self._thread = threading.Thread(target=self._connect_loop, daemon=True)
        self._thread.start()
        self._sender_thread = threading.Thread(target=self._send_loop, daemon=True)
        self._sender_thread.start()

    @property
    def connected(self) -> bool:
        with self._connection_lock:
            return self._connection is not None

    def pop_latest(self):
        with self._latest_lock:
            value = self._latest
            self._latest = None
        return value

    def send(self, message: dict) -> bool:
        with self._outgoing_lock:
            self._outgoing = message
        self._outgoing_event.set()
        with self._connection_lock:
            return self._connection is not None

    def close(self) -> None:
        self._closed.set()
        self._outgoing_event.set()
        with self._connection_lock:
            connection = self._connection
            self._connection = None
        if connection is not None:
            self._close_connection(connection)

    def _close_connection(self, connection) -> None:
        """Serialize close against send so its file handle cannot disappear."""
        try:
            with self._send_lock:
                connection.close()
        except (OSError, TypeError, ValueError):
            # multiprocessing.connection raises TypeError when another thread
            # has already replaced its OS handle with None.
            pass

    def _drop(self, connection) -> None:
        with self._connection_lock:
            was_current = self._connection is connection
            if self._connection is connection:
                self._connection = None
        self._close_connection(connection)
        if was_current and not self._closed.is_set():
            if self.server:
                print(
                    "[FLUX IPC] Navigation node disconnected; "
                    "environment is holding the last valid action"
                )
            else:
                print("[FLUX IPC] Environment connection lost; reconnecting")

    def _receive_loop(self, connection) -> None:
        try:
            while not self._closed.is_set():
                message = connection.recv()
                with self._latest_lock:
                    self._latest = message
        except (EOFError, OSError, ConnectionResetError, TypeError, ValueError):
            pass
        finally:
            self._drop(connection)

    def _send_loop(self) -> None:
        while not self._closed.is_set():
            self._outgoing_event.wait(0.1)
            self._outgoing_event.clear()
            with self._connection_lock:
                connection = self._connection
            if connection is None:
                continue
            with self._outgoing_lock:
                message = self._outgoing
                self._outgoing = None
            if message is None:
                continue
            try:
                with self._send_lock:
                    connection.send(message)
            except (BrokenPipeError, EOFError, OSError, TypeError, ValueError):
                # Preserve this message unless a newer one already replaced it.
                with self._outgoing_lock:
                    if self._outgoing is None:
                        self._outgoing = message
                self._drop(connection)

    def _connect_loop(self) -> None:
        if self.server:
            listener = Listener(
                self.address, family="AF_INET", authkey=b"crowdsim-flux-local-v1"
            )
            print(f"[FLUX IPC] Environment listening on {self.address[0]}:{self.address[1]}")
            try:
                while not self._closed.is_set():
                    connection = listener.accept()
                    with self._connection_lock:
                        previous = self._connection
                        self._connection = connection
                    self._outgoing_event.set()
                    if previous is not None:
                        self._close_connection(previous)
                    print("[FLUX IPC] Navigation node connected")
                    threading.Thread(
                        target=self._receive_loop, args=(connection,), daemon=True
                    ).start()
            finally:
                listener.close()
            return

        announced = False
        while not self._closed.is_set():
            try:
                connection = Client(
                    self.address, family="AF_INET",
                    authkey=b"crowdsim-flux-local-v1",
                )
            except (ConnectionRefusedError, OSError):
                if not announced:
                    print(
                        f"[FLUX IPC] Waiting for environment at "
                        f"{self.address[0]}:{self.address[1]}"
                    )
                    announced = True
                self._closed.wait(0.5)
                continue
            announced = False
            with self._connection_lock:
                self._connection = connection
            self._outgoing_event.set()
            print("[FLUX IPC] Connected to environment")
            self._receive_loop(connection)


def _build_trajectory_controller(control_cfg: dict, rl_cfg: dict):
    fallback = FluxTrajectoryController(
        lookahead_index=int(control_cfg.get("lookahead_index", 3)),
        linear_gain=float(control_cfg.get("linear_gain", 1.0)),
        angular_gain=float(control_cfg.get("angular_gain", 1.5)),
        max_linear_velocity=float(rl_cfg.get("max_linear_velocity", 1.0)),
        max_angular_velocity=float(rl_cfg.get("max_angular_velocity", 1.0)),
    )
    requested = str(control_cfg.get("type", "trajectory_trend")).lower()
    controller_type = "trajectory_trend" if requested == "mpc" else requested
    if controller_type == "lookahead":
        return controller_type, fallback
    if controller_type not in {"official_navdp", "trajectory_trend"}:
        raise ValueError(
            f"Unknown controller.type={requested!r}; expected official_navdp, "
            "trajectory_trend, mpc, or lookahead"
        )
    controller = OfficialNavDPMPC(
        controller_type=controller_type,
        horizon=int(control_cfg["horizon"]),
        max_linear_velocity=float(control_cfg.get(
            "max_linear_velocity", rl_cfg.get("max_linear_velocity", 1.0)
        )),
        max_angular_velocity=float(control_cfg.get(
            "max_angular_velocity", rl_cfg.get("max_angular_velocity", 1.0)
        )),
        action_linear_scale=float(rl_cfg["max_linear_velocity"]),
        action_angular_scale=float(rl_cfg["max_angular_velocity"]),
        control_index=int(control_cfg["control_index"]),
        prediction_dt=float(control_cfg["prediction_dt"]),
        trajectory_dt=float(control_cfg.get("trajectory_dt", 0.16)),
        position_weight=float(control_cfg["position_weight"]),
        heading_weight=float(control_cfg["heading_weight"]),
        terminal_position_weight=float(control_cfg["terminal_position_weight"]),
        terminal_heading_weight=float(control_cfg["terminal_heading_weight"]),
        linear_control_weight=float(control_cfg["linear_control_weight"]),
        angular_control_weight=float(control_cfg["angular_control_weight"]),
        linear_delta_weight=float(control_cfg["linear_delta_weight"]),
        angular_delta_weight=float(control_cfg["angular_delta_weight"]),
        solver_max_iterations=int(control_cfg["solver_max_iterations"]),
        solver_acceptable_tolerance=float(control_cfg["solver_acceptable_tolerance"]),
        solver_acceptable_objective_change=float(
            control_cfg["solver_acceptable_objective_change"]
        ),
    )
    return controller_type, controller


class _AsyncFluxPlanner:
    """Run expensive FLUX inference off the 10 Hz controller thread."""

    def __init__(
        self, adapter: FluxPolicyAdapter, control_cfg: dict, rl_cfg: dict,
        num_robots: int,
    ) -> None:
        self.adapter = adapter
        self.control_cfg = control_cfg
        self.rl_cfg = rl_cfg
        self.num_robots = int(num_robots)
        self._request = None
        self._request_lock = threading.Lock()
        self._result = None
        self._result_lock = threading.Lock()
        self._event = threading.Event()
        self._closed = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def submit(self, request: dict) -> None:
        with self._request_lock:
            self._request = request
        self._event.set()

    def pop_result(self):
        with self._result_lock:
            result = self._result
            self._result = None
        return result

    def close(self) -> None:
        self._closed.set()
        self._event.set()

    def _loop(self) -> None:
        while not self._closed.is_set():
            self._event.wait(0.1)
            self._event.clear()
            with self._request_lock:
                request = self._request
                self._request = None
            if request is None:
                continue
            try:
                camera_rgb_history = np.asarray(request["camera_rgb_history"])
                if (
                    camera_rgb_history.ndim != 5
                    or camera_rgb_history.shape[0] != self.num_robots
                ):
                    raise ValueError(
                        "camera_rgb_history must be [R,T,C,H,W], got "
                        f"{camera_rgb_history.shape}"
                    )
                # The environment owns the exact 10 Hz history. Reconstructing
                # it for each planning request makes inference independent of
                # planner latency and dropped intermediate IPC messages.
                self.adapter.reset()
                for history_index in range(camera_rgb_history.shape[1]):
                    self.adapter.observe_rgb(
                        camera_rgb_history[:, history_index]
                    )
                (
                    camera_local_selected_trajectory,
                    camera_local_candidate_trajectories,
                ) = self.adapter.act(
                    camera_rgb_history[:, -1],
                    request["camera_depth"],
                    request["camera_point_goal"],
                    update_history=False,
                )
                world_camera_position_xy = np.asarray(
                    request["world_camera_position_xy"], dtype=np.float64
                )
                world_camera_yaw = np.asarray(
                    request["world_camera_yaw"], dtype=np.float64
                )
                camera_local_candidate_trajectories_numpy = (
                    camera_local_candidate_trajectories.detach().cpu().numpy()
                )
                world_camera_trajectories = np.asarray([
                    camera_local_trajectories_to_world(
                        camera_local_candidate_trajectories_numpy[i],
                        world_camera_position_xy[i],
                        float(world_camera_yaw[i])
                    )
                    for i in range(self.num_robots)
                ])
                camera_local_selected_trajectory_numpy = (
                    camera_local_selected_trajectory.detach().cpu().numpy()
                )
                reference_world_camera_trajectories = np.stack([
                    camera_local_trajectories_to_world(
                        camera_local_selected_trajectory_numpy[i],
                        world_camera_position_xy[i],
                        float(world_camera_yaw[i])
                    )
                    for i in range(self.num_robots)
                ])
                controller_type, controller = _build_trajectory_controller(
                    self.control_cfg, self.rl_cfg
                )
                if controller_type in {"official_navdp", "trajectory_trend"}:
                    controller.set_reference_world_camera_trajectories(
                        reference_world_camera_trajectories
                    )
                result = {
                    "episode_generation": request["episode_generation"],
                    "episode_id": np.asarray(
                        request["episode_id"], dtype=np.int64
                    ).copy(),
                    "planning_id": request["planning_id"],
                    "controller_type": controller_type,
                    "controller": controller,
                    "camera_local_selected_trajectory": (
                        camera_local_selected_trajectory
                    ),
                    "selected_indices": (
                        self.adapter.last_selection_indices.detach().cpu().numpy()
                    ),
                    "world_camera_trajectories": world_camera_trajectories,
                }
            except Exception as error:  # noqa: BLE001
                result = {
                    "episode_generation": request.get("episode_generation"),
                    "planning_id": request.get("planning_id"),
                    "error": repr(error),
                }
            with self._result_lock:
                self._result = result


class _AsyncMPCWorker:
    """Solve MPC at its own cadence without blocking observation IPC."""

    def __init__(
        self, control_period: float, device: torch.device,
        linear_scale: float, angular_scale: float,
        max_linear_acceleration: float, max_angular_acceleration: float,
    ) -> None:
        self.control_period = float(control_period)
        if self.control_period <= 0.0:
            raise ValueError("controller.control_period must be positive")
        self.device = device
        self.action_scale = np.asarray(
            [linear_scale, angular_scale], dtype=np.float64
        )
        self.max_acceleration = np.asarray(
            [max_linear_acceleration, max_angular_acceleration],
            dtype=np.float64,
        )
        if np.any(self.action_scale <= 0.0):
            raise ValueError("MPC action scales must be positive")
        if np.any(self.max_acceleration <= 0.0):
            raise ValueError("MPC acceleration limits must be positive")
        self._state = None
        self._state_lock = threading.Lock()
        self._plan = None
        self._plan_version = 0
        self._plan_lock = threading.Lock()
        self._result = None
        self._result_lock = threading.Lock()
        self._closed = threading.Event()
        self._previous_physical_action = None
        self._previous_action_at = None
        self._previous_action_generation = None
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def update_state(
        self, sequence_id: int, episode_generation: int,
        episode_id: np.ndarray, world_camera_position_xy: np.ndarray,
        world_camera_yaw: np.ndarray,
    ) -> None:
        with self._state_lock:
            self._state = {
                "sequence_id": int(sequence_id),
                "episode_generation": int(episode_generation),
                "episode_id": np.asarray(episode_id, dtype=np.int64).copy(),
                "world_camera_position_xy": np.asarray(
                    world_camera_position_xy, dtype=np.float64
                ).copy(),
                "world_camera_yaw": np.asarray(
                    world_camera_yaw, dtype=np.float64
                ).copy(),
            }

    def update_plan(self, plan: dict) -> None:
        with self._plan_lock:
            self._plan = plan
            self._plan_version += 1

    def reset(self) -> None:
        with self._state_lock:
            self._state = None
        with self._plan_lock:
            self._plan = None
            self._plan_version += 1
        with self._result_lock:
            self._result = None
        self._previous_physical_action = None
        self._previous_action_at = None
        self._previous_action_generation = None

    def pop_result(self):
        with self._result_lock:
            result = self._result
            self._result = None
        return result

    def close(self) -> None:
        self._closed.set()

    def _loop(self) -> None:
        next_tick = time.monotonic()
        solved_sequence = -1
        solved_plan_version = -1
        active_plan = None
        while not self._closed.is_set():
            wait_time = max(0.0, next_tick - time.monotonic())
            if self._closed.wait(wait_time):
                break
            now = time.monotonic()
            next_tick += self.control_period
            if now - next_tick >= self.control_period:
                skipped = int((now - next_tick) // self.control_period) + 1
                next_tick += skipped * self.control_period
            with self._state_lock:
                state = self._state
            with self._plan_lock:
                plan = self._plan
                plan_version = self._plan_version
            if state is None or plan is None:
                continue
            if (
                state["sequence_id"] <= solved_sequence
                and plan_version == solved_plan_version
            ):
                continue
            if int(plan["episode_generation"]) != int(
                state["episode_generation"]
            ):
                continue
            if plan_version != solved_plan_version:
                if (
                    active_plan is not None
                    and int(active_plan["episode_generation"])
                    == int(plan["episode_generation"])
                    and hasattr(plan["controller"], "inherit_warm_start")
                ):
                    plan["controller"].inherit_warm_start(
                        active_plan["controller"]
                    )
                active_plan = plan
            started = time.monotonic()
            try:
                controller = plan["controller"]
                if plan["controller_type"] in {
                    "official_navdp", "trajectory_trend"
                }:
                    action = controller(
                        state["world_camera_position_xy"],
                        state["world_camera_yaw"],
                        device=self.device,
                    )
                else:
                    action = controller(plan["camera_local_selected_trajectory"])
                elapsed = time.monotonic() - started
                raw_action = action.detach().cpu().numpy().astype(
                    np.float64, copy=False
                )
                raw_physical = raw_action * self.action_scale[None]
                published_at = time.monotonic()
                if self._previous_action_generation != state["episode_generation"]:
                    self._previous_physical_action = None
                    self._previous_action_at = None
                limit_dt = (
                    self.control_period
                    if self._previous_action_at is None
                    else max(published_at - self._previous_action_at, 1e-6)
                )
                previous = (
                    np.zeros_like(raw_physical)
                    if self._previous_physical_action is None
                    else self._previous_physical_action
                )
                max_delta = self.max_acceleration * limit_dt
                physical_action = previous + np.clip(
                    raw_physical - previous, -max_delta, max_delta
                )
                limited_action = physical_action / self.action_scale[None]
                matching_rows = matching_episode_mask(
                    active_plan["episode_id"], state["episode_id"]
                )
                limited_action[~matching_rows] = 0.0
                self._previous_physical_action = physical_action.copy()
                self._previous_physical_action[~matching_rows] = 0.0
                self._previous_action_at = published_at
                self._previous_action_generation = state["episode_generation"]
                world_camera_trajectories = np.asarray(
                    plan["world_camera_trajectories"]
                ).copy()
                world_camera_trajectories[~matching_rows] = np.nan
                selected_indices = np.asarray(plan["selected_indices"]).copy()
                selected_indices[~matching_rows] = -1
                result = {
                    "episode_generation": state["episode_generation"],
                    "episode_id": np.asarray(
                        active_plan["episode_id"], dtype=np.int64
                    ).copy(),
                    "source_sequence_id": state["sequence_id"],
                    "planning_id": plan["planning_id"],
                    "action": limited_action.astype(np.float32),
                    "raw_action": raw_action.astype(np.float32),
                    "world_camera_trajectories": world_camera_trajectories,
                    "selected_indices": selected_indices,
                    "solve_time": elapsed,
                    "overrun": elapsed > self.control_period,
                }
            except Exception as error:  # noqa: BLE001
                result = {"error": repr(error)}
            solved_sequence = state["sequence_id"]
            solved_plan_version = plan_version
            with self._result_lock:
                self._result = result


def _render_headless_camera(env) -> None:
    """Advance RTX rendering before reading an Isaac camera in headless mode."""
    simulator = getattr(env, "simulator", None)
    if simulator is None or not getattr(simulator, "headless", False):
        return
    simulation_context = getattr(simulator, "_sim", None)
    if simulation_context is not None:
        simulation_context.render()


def _rgb_image(value: torch.Tensor | np.ndarray) -> Image.Image:
    """Convert one CrowdSim RGB observation to a display-ready PIL image."""
    array = value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else np.asarray(value)
    if array.ndim != 3:
        raise ValueError(f"Expected one RGB image with 3 dimensions, got {array.shape}")
    if array.shape[0] in (3, 4):
        array = np.moveaxis(array[:3], 0, -1)
    elif array.shape[-1] in (3, 4):
        array = array[..., :3]
    else:
        raise ValueError(f"Cannot identify RGB channels in {array.shape}")
    if np.issubdtype(array.dtype, np.floating) and float(array.max(initial=0.0)) <= 1.0:
        array = array * 255.0
    return Image.fromarray(np.clip(array, 0, 255).astype(np.uint8), mode="RGB")


def _read_raw_camera_rgb(camera_sensor, num_robots: int) -> torch.Tensor | None:
    """Read native-resolution RGB without model-input letterboxing."""
    if camera_sensor is None:
        return None
    raw = camera_sensor.data.output.get("rgb")
    if raw is None or raw.ndim != 4 or raw.shape[0] < num_robots:
        return None
    rgb = raw[:num_robots, ..., :3]
    if rgb.dtype != torch.uint8:
        rgb = (rgb.clamp(0.0, 1.0) * 255.0).round().to(torch.uint8)
    return rgb.permute(0, 3, 1, 2).contiguous()


def _raw_camera_intrinsics(camera_sensor) -> np.ndarray | None:
    if camera_sensor is None:
        return None
    matrices = camera_sensor.data.intrinsic_matrices
    if matrices is None:
        return None
    if isinstance(matrices, torch.Tensor):
        matrices = matrices.detach().cpu().numpy()
    value = np.asarray(matrices, dtype=np.float64)
    if value.ndim == 2:
        value = value[None]
    if value.ndim != 3 or value.shape[1:] != (3, 3):
        raise ValueError(f"Camera intrinsics must be [B,3,3], got {value.shape}")
    return value.copy()


def _world_to_camera_local(
    world_camera_trajectories: np.ndarray,
    world_camera_position_xy: np.ndarray,
    world_camera_yaw: float,
) -> np.ndarray:
    world_camera_delta = np.asarray(
        world_camera_trajectories, dtype=np.float32
    ) - np.asarray(world_camera_position_xy, dtype=np.float32)
    cosine, sine = np.cos(world_camera_yaw), np.sin(world_camera_yaw)
    camera_local_forward = (
        cosine * world_camera_delta[..., 0]
        + sine * world_camera_delta[..., 1]
    )
    camera_local_left = (
        -sine * world_camera_delta[..., 0]
        + cosine * world_camera_delta[..., 1]
    )
    return np.stack((camera_local_forward, camera_local_left), axis=-1)


def _project_ground_trajectory(
    camera_local_xy: np.ndarray,
    image_size: tuple[int, int],
    horizontal_fov: float,
    camera_height: float,
    intrinsic: np.ndarray | None = None,
) -> list[tuple[int, int] | None]:
    """Project forward/left ground points into a ROS forward-facing camera."""
    width, height = image_size
    if intrinsic is None:
        focal_x = focal_y = (width / 2.0) / np.tan(
            np.deg2rad(horizontal_fov) / 2.0
        )
        center_x, center_y = width / 2.0, height / 2.0
    else:
        matrix = np.asarray(intrinsic, dtype=np.float64)
        if matrix.shape != (3, 3):
            raise ValueError(f"Camera intrinsic must be [3,3], got {matrix.shape}")
        focal_x, focal_y = float(matrix[0, 0]), float(matrix[1, 1])
        center_x, center_y = float(matrix[0, 2]), float(matrix[1, 2])
    points: list[tuple[int, int] | None] = []
    for camera_forward, camera_left in np.asarray(camera_local_xy):
        if camera_forward <= 0.05:
            points.append(None)
            continue
        u = center_x - focal_x * float(camera_left) / float(camera_forward)
        v = center_y + focal_y * float(camera_height) / float(camera_forward)
        if 0.0 <= u < width and 0.0 <= v < height:
            points.append((int(round(u)), int(round(v))))
        else:
            points.append(None)
    return points


def _draw_projected_trajectories(
    rgb: torch.Tensor | np.ndarray,
    world_camera_trajectories: np.ndarray,
    selected_index: int,
    world_camera_position_xy: np.ndarray,
    world_camera_yaw: float,
    horizontal_fov: float,
    camera_height: float,
    robot_id: int,
    intrinsic: np.ndarray | None = None,
) -> Image.Image:
    image = _rgb_image(rgb).convert("RGBA")
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay, "RGBA")
    palette = (
        (30, 210, 255, 150), (60, 230, 130, 150),
        (210, 100, 255, 150), (255, 100, 100, 150),
    )
    for index, world_camera_trajectory in enumerate(
        np.asarray(world_camera_trajectories)
    ):
        camera_local_trajectory = _world_to_camera_local(
            world_camera_trajectory,
            world_camera_position_xy,
            world_camera_yaw,
        )
        projected_image_points = _project_ground_trajectory(
            camera_local_trajectory,
            image.size,
            horizontal_fov,
            camera_height,
            intrinsic,
        )
        selected = index == int(selected_index)
        color = (255, 220, 20, 245) if selected else palette[index % len(palette)]
        width = 5 if selected else 2
        # Split at points outside the view instead of connecting across the image.
        segment: list[tuple[int, int]] = []
        for image_point in projected_image_points:
            if image_point is None:
                if len(segment) >= 2:
                    draw.line(segment, fill=color, width=width, joint="curve")
                segment = []
            else:
                segment.append(image_point)
        if len(segment) >= 2:
            draw.line(segment, fill=color, width=width, joint="curve")
        for image_point in projected_image_points[::3]:
            if image_point is not None:
                radius = 3 if selected else 1
                draw.ellipse(
                    (
                        image_point[0] - radius,
                        image_point[1] - radius,
                        image_point[0] + radius,
                        image_point[1] + radius,
                    ),
                    fill=color,
                )
    label = f"robot {robot_id}  selected={int(selected_index)}"
    draw.rectangle((4, 4, 8 + len(label) * 7, 24), fill=(0, 0, 0, 170))
    draw.text((8, 7), label, fill=(255, 255, 255, 255))
    return Image.alpha_composite(image, overlay).convert("RGB")


def _font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def _velocity_plot(
    velocity_frames: list[
        tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    ],
    frame_index: int,
    width: int,
    height: int,
    window_frames: int,
    max_linear: float,
    max_angular: float,
) -> Image.Image:
    """Draw synchronized controller-command and executed velocity traces."""
    image = Image.new("RGB", (width, height), (22, 24, 29))
    draw = ImageDraw.Draw(image)
    font = _font(13)
    title_font = _font(15)
    margin_left, margin_right = 52, 12
    margin_top, margin_bottom = 25, 18
    gap = 22
    plot_height = max(20, (height - margin_top - margin_bottom - gap) // 2)
    x0, x1 = margin_left, width - margin_right
    start = max(0, frame_index - window_frames + 1)
    values = velocity_frames[start : frame_index + 1]
    colors = [(72, 196, 255), (255, 170, 55), (120, 220, 120), (220, 110, 220)]

    draw.text(
        (8, 4), "Velocity: command solid / executed dotted",
        fill=(240, 240, 245), font=title_font,
    )
    for plot_id, (label, limit, command_component, executed_component) in enumerate((
        ("v [m/s]", max(max_linear, 1e-6), 0, 2),
        ("w [rad/s]", max(max_angular, 1e-6), 1, 3),
    )):
        top = margin_top + plot_id * (plot_height + gap)
        bottom = top + plot_height
        draw.rectangle((x0, top, x1, bottom), outline=(85, 88, 98), width=1)
        zero_y = bottom if command_component == 0 else (top + bottom) // 2
        draw.line((x0, zero_y, x1, zero_y), fill=(75, 78, 86), width=1)
        draw.text((5, top), label, fill=(205, 208, 218), font=font)
        if not values:
            continue
        robot_count = len(values[-1][command_component])
        for robot_id in range(robot_count):
            command = np.asarray([
                entry[command_component][robot_id] for entry in values
            ])
            executed = np.asarray([
                entry[executed_component][robot_id] for entry in values
            ])
            if len(command) == 1:
                xs = np.asarray([x1], dtype=np.float64)
            else:
                xs = np.linspace(x0, x1, len(command))
            color = colors[robot_id % len(colors)]
            traces = ((command, True), (executed, False))
            for samples, solid in traces:
                if command_component == 0:
                    normalized = np.clip(samples / limit, 0.0, 1.0)
                    ys = bottom - normalized * plot_height
                else:
                    normalized = np.clip(samples / limit, -1.0, 1.0)
                    ys = (top + bottom) / 2.0 - normalized * plot_height / 2.0
                points = [
                    (int(round(x)), int(round(y))) for x, y in zip(xs, ys)
                ]
                if len(points) >= 2:
                    if solid:
                        draw.line(points, fill=color, width=2, joint="curve")
                    else:
                        for segment in range(0, len(points) - 1, 2):
                            draw.line(
                                (points[segment], points[segment + 1]),
                                fill=(200, 205, 215), width=1,
                            )
                elif points:
                    x, y = points[0]
                    radius = 2 if solid else 1
                    draw.ellipse(
                        (x - radius, y - radius, x + radius, y + radius),
                        fill=color if solid else (200, 205, 215),
                    )
            draw.text(
                (x0 + 6 + robot_id * 105, top + 3),
                f"R{robot_id} {command[-1]:+.2f}/{executed[-1]:+.2f}",
                fill=color,
                font=font,
            )
    return image


def _compose_flux_gif_frame(
    map_frame: Image.Image,
    robot_frames: list[Image.Image],
    velocity_frames: list[
        tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    ],
    frame_index: int,
    *,
    panel_width: int,
    window_frames: int,
    max_linear: float,
    max_angular: float,
) -> Image.Image:
    """Compose only an equal-height global map and first-person trajectory views."""
    del velocity_frames, frame_index, window_frames, max_linear, max_angular
    if not robot_frames:
        return map_frame

    panel_width = max(160, int(panel_width))
    gap = 6
    fitted_robot_frames = []
    for frame in robot_frames:
        aspect = frame.height / max(frame.width, 1)
        tile_height = max(1, int(round(panel_width * aspect)))
        fitted_robot_frames.append(
            frame.resize((panel_width, tile_height), Image.Resampling.BILINEAR)
        )
    column_height = sum(frame.height for frame in fitted_robot_frames)
    column_height += gap * max(len(fitted_robot_frames) - 1, 0)
    column = Image.new("RGB", (panel_width, column_height), (0, 0, 0))
    y = 0
    for frame in fitted_robot_frames:
        column.paste(frame, (0, y))
        y += frame.height + gap

    map_width = max(1, int(round(
        map_frame.width * column_height / max(map_frame.height, 1)
    )))
    fitted_map = map_frame.resize(
        (map_width, column_height), Image.Resampling.BILINEAR
    )
    combined = Image.new(
        "RGB", (map_width + gap + panel_width, column_height), (0, 0, 0)
    )
    combined.paste(fitted_map, (0, 0))
    combined.paste(column, (map_width + gap, 0))
    return combined


def _make_flux_frame_transform(
    first_person_frames: list[list[Image.Image]],
    velocity_frames: list[
        tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    ],
    fps: float,
    panel_width: int,
    window_seconds: float,
    max_linear: float,
    max_angular: float,
):
    window_frames = max(2, int(round(float(window_seconds) * float(fps))))

    def transform(frame_index: int, map_frame: Image.Image) -> Image.Image:
        robot_frames = (
            first_person_frames[frame_index]
            if frame_index < len(first_person_frames) else []
        )
        return _compose_flux_gif_frame(
            map_frame, robot_frames, velocity_frames, frame_index,
            panel_width=panel_width, window_frames=window_frames,
            max_linear=max_linear, max_angular=max_angular,
        )

    return transform


def _load_runtime_config(args: argparse.Namespace):
    config_path = cfg_path(args.env_config, PROJECT_ROOT)
    config = load_config(config_path)
    selection_mode = getattr(args, "selection_mode", None)
    reward_checkpoint = getattr(args, "reward_checkpoint", None)
    if selection_mode is not None:
        config["model"]["selection_mode"] = selection_mode
    if reward_checkpoint is not None:
        config["model"]["reward_checkpoint"] = reward_checkpoint
    if getattr(args, "topdown_video_out", None):
        config.setdefault("sensors", {}).setdefault(
            "topdown_camera", {}
        )["enabled"] = True
    return config_path, config


def _new_async_output_base(requested_output=None) -> Path:
    if requested_output:
        return Path(requested_output)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return Path(f"output/flux_eval/{stamp}.gif")


def _async_trial_output_path(base_output, trial_index: int) -> Path:
    path = Path(base_output)
    return path.with_name(
        f"{path.stem}_run{trial_index + 1}{path.suffix or '.gif'}"
    )


def _save_async_trial_gif(
    recorder,
    canvas,
    first_person_frames,
    velocity_frames,
    output_path: Path,
    render_cfg: dict,
    rl_cfg: dict,
) -> None:
    if not len(recorder):
        print("[FLUX ENV] Trial has no planned trajectory frames; GIF skipped")
        return
    gif_fps = float(render_cfg.get("gif_fps", 10.0))
    render_gif(
        recorder, canvas, output_path, gif_fps,
        float(render_cfg.get("scale", 2.0)),
        int(render_cfg.get("agent_size", 6)),
        frame_transform=_make_flux_frame_transform(
            first_person_frames, velocity_frames, gif_fps,
            int(render_cfg.get("first_person_width", 640)),
            float(render_cfg.get("velocity_window_seconds", 8.0)),
            float(rl_cfg["max_linear_velocity"]),
            float(rl_cfg["max_angular_velocity"]),
        ),
        palette_colors=int(render_cfg.get("gif_palette_colors", 128)),
        optimize=bool(render_cfg.get("gif_optimize", True)),
    )


class _ClosedLoopMetrics:
    """Accumulate terminal navigation metrics for asynchronous evaluation."""

    def __init__(self, nav_manager, simulation_dt: float) -> None:
        self.nav_manager = nav_manager
        self.dt = float(simulation_dt)
        self.num_robots = int(nav_manager.config.num_robots)
        self.robot_offset = int(nav_manager.config.num_humanoids)
        self.static_clearance_map = build_static_clearance_map(
            nav_manager.obstacle_map,
            map_resolution=float(nav_manager.config.map_resolution),
            agent_radius=float(nav_manager.config.agent_radius),
        ) if nav_manager.obstacle_map is not None else None
        self.episodes: list[dict] = []
        self.reset_batch()

    def reset_batch(self) -> None:
        self.episodes = []
        self.steps = np.zeros(self.num_robots, dtype=np.int64)
        self.path_length = np.zeros(self.num_robots, dtype=np.float64)
        self.min_pedestrian_clearance = np.full(self.num_robots, np.inf)
        self.min_static_clearance = np.full(self.num_robots, np.inf)
        self.previous_xy = None
        self._capture_episode_baselines()

    def _capture_episode_baselines(self, robot_ids=None) -> None:
        if not hasattr(self, "shortest_path"):
            self.shortest_path = np.zeros(self.num_robots, dtype=np.float64)
            self.start_xy = np.zeros((self.num_robots, 2), dtype=np.float64)
            self.goal_xy = np.zeros((self.num_robots, 2), dtype=np.float64)
        ids = range(self.num_robots) if robot_ids is None else robot_ids
        for robot_id in ids:
            agent_id = self.robot_offset + int(robot_id)
            path = np.asarray(self.nav_manager.paths_xy[agent_id], dtype=np.float64)
            shortest = float(
                np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
            ) if len(path) > 1 else 0.0
            self.shortest_path[int(robot_id)] = shortest
            self.start_xy[int(robot_id)] = self.nav_manager.starts_xy[agent_id]
            self.goal_xy[int(robot_id)] = self.nav_manager.goals_xy[agent_id]

    def observe(self, positions: np.ndarray) -> None:
        robot_xy = np.asarray(
            positions[self.robot_offset:self.robot_offset + self.num_robots, :2],
            dtype=np.float64,
        )
        if self.previous_xy is not None:
            self.path_length += np.linalg.norm(robot_xy - self.previous_xy, axis=1)
        self.previous_xy = robot_xy.copy()
        self.steps += 1
        if self.robot_offset:
            human_xy = np.asarray(positions[:self.robot_offset, :2], dtype=np.float64)
            distances = np.linalg.norm(robot_xy[:, None, :] - human_xy[None, :, :], axis=2)
            self.min_pedestrian_clearance = np.minimum(
                self.min_pedestrian_clearance, distances.min(axis=1)
            )
        if self.static_clearance_map is not None:
            static = sample_static_trajectory_clearance(
                robot_xy[:, None, None, :], self.static_clearance_map,
                map_origin_xy=tuple(self.nav_manager.config.map_origin_xy),
                map_resolution=float(self.nav_manager.config.map_resolution),
            )[:, 0]
            self.min_static_clearance = np.minimum(self.min_static_clearance, static)

    def finish(self, done_mask: np.ndarray, info: dict) -> None:
        done_ids = np.flatnonzero(done_mask)
        for robot_id in done_ids:
            reached = bool(info["reached"][robot_id].item())
            collision = bool(info["collision"][robot_id].item())
            timeout = bool(info["timeout"][robot_id].item())
            stuck = bool(info["stuck"][robot_id].item())
            success = reached and not (collision or timeout or stuck)
            shortest = float(self.shortest_path[robot_id])
            actual = float(self.path_length[robot_id])
            spl = float(success) * shortest / max(shortest, actual, 1.0e-9)
            self.episodes.append({
                "robot_id": int(robot_id), "success": success, "reached": reached,
                "collision": collision, "timeout": timeout, "stuck": stuck,
                "start_xy": self.start_xy[robot_id].tolist(),
                "goal_xy": self.goal_xy[robot_id].tolist(),
                "steps": int(self.steps[robot_id]),
                "time_s": float(self.steps[robot_id] * self.dt),
                "path_length_m": actual, "shortest_path_m": shortest,
                "spl": spl,
                "min_pedestrian_clearance_m": float(
                    self.min_pedestrian_clearance[robot_id]
                ),
                "min_static_clearance_m": float(self.min_static_clearance[robot_id]),
                "final_distance_to_goal_m": float(
                    info["distance_to_goal"][robot_id].item()
                ),
            })
        if len(done_ids):
            self.steps[done_ids] = 0
            self.path_length[done_ids] = 0.0
            self.min_pedestrian_clearance[done_ids] = np.inf
            self.min_static_clearance[done_ids] = np.inf

    def after_reset(self, done_mask: np.ndarray, positions: np.ndarray) -> None:
        done_ids = np.flatnonzero(done_mask)
        if not len(done_ids):
            return
        self._capture_episode_baselines(done_ids)
        self.previous_xy[done_ids] = positions[
            self.robot_offset + done_ids, :2
        ]

    def summary(self, seed: int) -> dict:
        count = len(self.episodes)
        def rate(key):
            return sum(bool(item[key]) for item in self.episodes) / max(count, 1)
        def mean(key):
            values = [float(item[key]) for item in self.episodes if np.isfinite(item[key])]
            return float(np.mean(values)) if values else None
        return {
            "seed": int(seed), "episodes": count,
            "incomplete_episodes": int((self.steps > 0).sum()),
            "success_rate": rate("success"), "reached_rate": rate("reached"),
            "collision_rate": rate("collision"),
            "timeout_rate": rate("timeout"), "stuck_rate": rate("stuck"),
            "spl": mean("spl"), "mean_time_s": mean("time_s"),
            "mean_path_length_m": mean("path_length_m"),
            "mean_min_pedestrian_clearance_m": mean("min_pedestrian_clearance_m"),
            "mean_min_static_clearance_m": mean("min_static_clearance_m"),
            "mean_final_distance_to_goal_m": mean("final_distance_to_goal_m"),
            "episode_records": self.episodes,
        }

    def progress(self, target: int) -> dict:
        count = len(self.episodes)
        return {
            "episodes": count,
            "target_episodes": int(target),
            "successes": sum(bool(item["success"]) for item in self.episodes),
            "collisions": sum(bool(item["collision"]) for item in self.episodes),
            "timeouts": sum(bool(item["timeout"]) for item in self.episodes),
            "stuck": sum(bool(item["stuck"]) for item in self.episodes),
        }


def _run_environment_node(args: argparse.Namespace) -> None:
    """Own Isaac continuously and execute latest actions from navigation."""
    _load_environment_components()
    config_path, config = _load_runtime_config(args)
    model_cfg = config.get("model", {})
    run_cfg = config.get("run", {})
    control_cfg = config.get("controller", {})
    render_cfg = config.get("render", {})
    nav_cfg = config.get("navigation", {})
    rl_cfg = nav_cfg.get("rl", {})
    eval_seed = int(args.eval_seed if args.eval_seed is not None else nav_cfg.get("path", {}).get("seed", 7))
    config.setdefault("navigation", {}).setdefault("path", {})["seed"] = eval_seed
    random.seed(eval_seed)
    np.random.seed(eval_seed)
    torch.manual_seed(eval_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(eval_seed)
    # A dedicated environment is persistent by default. Supplying --steps
    # defines each finite trial; completing trials never closes Isaac.
    steps = int(args.steps) if args.steps is not None else 0
    eval_runs = int(args.eval_runs)
    if steps < 0 or eval_runs <= 0:
        raise ValueError("--steps must be >= 0 and --eval-runs must be positive")
    headless = bool(_value(args.headless, run_cfg, "headless", True))
    if not headless and "DISPLAY" not in os.environ:
        headless = True

    print(f"[FLUX ENV] Loading CrowdSim config: {config_path}")
    result = build_env(config, num_envs=args.num_envs, headless=headless)
    if result is None:
        return
    env, agent, nav_manager, _runtime = result
    num_robots = nav_manager.config.num_robots
    robot_offset = nav_manager.config.num_humanoids
    simulation_hz = float(nav_cfg["update_hz"])
    simulation_dt = 1.0 / simulation_hz
    closed_loop_metrics = _ClosedLoopMetrics(nav_manager, simulation_dt)
    history_period = float(model_cfg.get("history_period", 0.16))
    planning_period = float(model_cfg.get("planning_period", 1.0))
    control_period = float(control_cfg.get("control_period", 0.1))
    gif_every = max(1, int(render_cfg.get("gif_every", 3)))
    history_clock = FixedPeriodControlClock(history_period, simulation_dt)
    planning_clock = FixedPeriodControlClock(planning_period, simulation_dt)
    control_clock = FixedPeriodControlClock(control_period, simulation_dt)
    channel = _LatestMessageChannel(
        (args.ipc_host, int(args.ipc_port)), server=True
    )

    map_path = str(
        getattr(nav_manager.config, "map_path", None)
        or render_cfg.get("map_path", "")
    )
    origin = getattr(nav_manager.config, "map_origin_xy", None)
    origin_xy = tuple(origin) if origin is not None else (
        float(render_cfg.get("map_origin_x", 0.0)),
        float(render_cfg.get("map_origin_y", 0.0)),
    )
    canvas = make_canvas(
        map_path or None,
        float(getattr(
            nav_manager.config, "map_resolution",
            render_cfg.get("map_resolution", 0.05),
        )),
        origin_xy,
        int(render_cfg.get("crop_px", 900)),
        float(render_cfg.get("world_extent", 40.0)),
    )
    recorder = TrajectoryRecorder(
        num_robots, nav_manager.config.num_humanoids,
        int(render_cfg.get("trail_length", 120)),
    )
    first_person_enabled = bool(render_cfg.get("first_person_projection", True))
    first_person_frames: list[list[Image.Image]] = []
    velocity_frames: list[
        tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    ] = []
    camera_cfg = config["sensors"]["camera"]
    camera_sensor = getattr(env, "crowdsim_robot_camera", None)
    camera_intrinsics = _raw_camera_intrinsics(camera_sensor)
    topdown_camera = getattr(env, "crowdsim_topdown_camera", None)
    topdown_cfg = config.get("sensors", {}).get("topdown_camera", {})
    follow_humanoid_ids = topdown_cfg.get("follow_humanoid_ids")
    if follow_humanoid_ids is None:
        singleton_follow_id = topdown_cfg.get("follow_humanoid_id")
        follow_humanoid_ids = (
            [] if singleton_follow_id is None else [singleton_follow_id]
        )
    follow_humanoid_ids = [int(value) for value in follow_humanoid_ids]
    follow_offset = np.asarray(
        topdown_cfg.get("follow_offset", [3.0, -4.0, 2.5]), dtype=np.float32
    )
    follow_look_at_height = float(topdown_cfg.get("follow_look_at_height", 1.0))
    follow_smoothing = float(topdown_cfg.get("follow_smoothing", 0.2))
    for follow_id in follow_humanoid_ids:
        if not 0 <= follow_id < nav_manager.config.num_humanoids:
            raise ValueError(
                "topdown camera follow humanoid ids must be in "
                f"[0, {nav_manager.config.num_humanoids}), got {follow_id}"
            )
    if follow_humanoid_ids:
        if follow_offset.shape != (3,):
            raise ValueError("sensors.topdown_camera.follow_offset must have 3 values")
        if not 0.0 < follow_smoothing <= 1.0:
            raise ValueError("topdown camera follow_smoothing must be in (0, 1]")
    current_follow_humanoid_id: int | None = None
    smoothed_follow_target: np.ndarray | None = None
    topdown_video_base = (
        args.topdown_video_out or render_cfg.get("topdown_video_out")
    )
    topdown_recorder: TopDownRgbVideoRecorder | None = None
    topdown_video_path: Path | None = None

    def start_topdown_recorder(index: int) -> TopDownRgbVideoRecorder | None:
        nonlocal topdown_video_path, smoothed_follow_target
        nonlocal current_follow_humanoid_id
        if not topdown_video_base:
            topdown_video_path = None
            return None
        if topdown_camera is None:
            raise RuntimeError(
                "Top-down video was requested, but the environment has no "
                "crowdsim_topdown_camera. Pass --topdown-video-out when "
                "starting run_flux_environment.py."
            )
        topdown_video_path = _async_trial_output_path(
            Path(topdown_video_base), index
        )
        smoothed_follow_target = None
        current_follow_humanoid_id = (
            follow_humanoid_ids[index % len(follow_humanoid_ids)]
            if follow_humanoid_ids else None
        )
        mode = (
            f", following humanoid {current_follow_humanoid_id}"
            if current_follow_humanoid_id is not None else ""
        )
        print(
            f"[FLUX ENV] Top-down RGB recording: {topdown_video_path} "
            f"({int(topdown_cfg.get('width', 1280))}x"
            f"{int(topdown_cfg.get('height', 720))} @ "
            f"{float(render_cfg.get('topdown_video_fps', 20.0)):g}fps{mode})"
        )
        return TopDownRgbVideoRecorder(
            topdown_camera,
            topdown_video_path,
            fps=float(render_cfg.get("topdown_video_fps", 20.0)),
            simulation_hz=simulation_hz,
            quality=int(render_cfg.get("topdown_video_quality", 8)),
        )

    robot_action = torch.zeros(
        num_robots, 2, dtype=torch.float32, device=nav_manager.config.device
    )
    episode_generation = 0
    sequence_id = 0
    planning_id = 0
    acknowledged_planning_id = 0
    last_action_sequence = -1
    latest_world_camera_trajectories = None
    latest_selected_indices = None
    pending_resets = np.zeros(num_robots, dtype=bool)
    robot_episode_ids = np.zeros(num_robots, dtype=np.int64)
    feedback_done = np.zeros(num_robots, dtype=bool)
    feedback_reached = np.zeros(num_robots, dtype=bool)
    feedback_collision = np.zeros(num_robots, dtype=bool)
    done_indices = None
    cached_camera_rgb = None
    cached_camera_depth = None
    camera_rgb_history = deque(maxlen=int(model_cfg.get("memory_size", 8)))
    agent.eval()
    if steps > 0:
        print("[FLUX ENV] Finite evaluation waiting for navigation node...")
        try:
            while not channel.connected:
                time.sleep(0.05)
        except KeyboardInterrupt:
            channel.close()
            return
    trial_wall_start = time.monotonic()
    trial_step = 0
    trial_index = 0
    trial_output_base = _new_async_output_base(
        args.gif_out or render_cfg.get("gif_out")
    )
    if steps > 0:
        topdown_recorder = start_topdown_recorder(0)
    metrics_output = Path(args.metrics_out) if args.metrics_out else trial_output_base.with_suffix(".metrics.json")
    evaluation_metadata = {}
    print(
        f"[FLUX ENV] physics={simulation_hz:.1f} Hz, "
        f"sensor={1.0/history_period:.1f} Hz, "
        f"planning={1.0/planning_period:.1f} Hz, "
        f"control={1.0/control_period:.1f} Hz"
    )

    try:
        for step in itertools.count():
            obs, _ = env.reset(done_indices)
            obs = agent.add_agent_info_to_obs(obs)
            obs_td = agent.obs_dict_to_tensordict(obs)
            with torch.no_grad():
                model_outs = agent.model(obs_td)
                humanoid_action = model_outs.get("mean_action", model_outs["action"])

            history_due = history_clock.step()
            planning_due = planning_clock.step()
            control_due = control_clock.step()
            gif_due = trial_step % gif_every == 0
            camera_due = history_due or planning_due or (
                first_person_enabled and gif_due
            )
            current_camera_depth = None
            if camera_due:
                _render_headless_camera(env)
                current_camera_rgb = nav_manager._read_camera_rgb()
                if current_camera_rgb is not None:
                    cached_camera_rgb = current_camera_rgb
                    nav_manager._robot_last_rgb = current_camera_rgb
                    if history_due:
                        camera_rgb_history.append(
                            current_camera_rgb.detach().cpu().numpy()
                        )
                if planning_due:
                    current_camera_depth = nav_manager._read_camera_depth()
                    if current_camera_depth is not None:
                        cached_camera_depth = current_camera_depth
                        nav_manager._robot_last_depth = current_camera_depth
                        planning_id += 1

            positions, velocities = nav_manager._read_agent_state()
            world_robot_xy = positions[
                robot_offset : robot_offset + num_robots, :2
            ]
            world_robot_yaw = nav_manager.robot_yaws()
            world_goal_xy = nav_manager.goals_xy[
                robot_offset : robot_offset + num_robots
            ]
            world_camera_position, _, world_camera_yaw = camera_pose_from_robot(
                world_robot_xy,
                world_robot_yaw,
                np.asarray(camera_cfg["pos"], dtype=np.float64),
            )
            camera_point_goal = world_goals_to_camera_frame(
                world_camera_position[:, :2], world_camera_yaw, world_goal_xy
            )

            planning_pending = planning_id > acknowledged_planning_id
            # Publish state at the union of the configured clocks. A pending
            # planning request is piggybacked on these ticks rather than
            # increasing transport/MPC frequency to the 30 Hz physics rate.
            if history_due or planning_due or control_due:
                if cached_camera_rgb is None:
                    raise RuntimeError("Async environment has no valid RGB frame")
                history_payload = None
                if planning_pending:
                    if not camera_rgb_history:
                        camera_rgb_history.append(
                            cached_camera_rgb.detach().cpu().numpy()
                        )
                    padding = [np.zeros_like(camera_rgb_history[0])] * (
                        camera_rgb_history.maxlen - len(camera_rgb_history)
                    )
                    history_payload = np.stack(
                        padding + list(camera_rgb_history), axis=1
                    )
                sequence_id += 1
                observation_message = {
                    "type": "observation",
                    "protocol_version": ASYNC_PROTOCOL_VERSION,
                    "num_robots": num_robots,
                    "sequence_id": sequence_id,
                    "state_id": sequence_id,
                    "timestamp": time.time(),
                    "episode_generation": episode_generation,
                    "episode_id": robot_episode_ids.copy(),
                    "simulation_step": step,
                    "simulation_time": step * simulation_dt,
                    "eval_trial_index": trial_index,
                    "eval_runs": eval_runs if steps > 0 else 0,
                    "eval_step": trial_step + 1,
                    "eval_steps": steps,
                    "history_due": bool(history_due),
                    "planning_due": bool(planning_pending),
                    "planning_id": planning_id,
                    "camera_rgb_history": history_payload,
                    "camera_depth": (
                        cached_camera_depth.detach().cpu().numpy()
                        if planning_pending and cached_camera_depth is not None
                        else None
                    ),
                    "camera_point_goal": camera_point_goal,
                    "world_camera_position_xy": world_camera_position[:, :2].copy(),
                    "world_camera_yaw": world_camera_yaw.copy(),
                    "robot_velocity": np.asarray(
                        velocities[robot_offset:robot_offset + num_robots, :2],
                        dtype=np.float32,
                    ).copy(),
                    "robot_xy": np.asarray(world_robot_xy, dtype=np.float32).copy(),
                    "robot_yaw": np.asarray(world_robot_yaw, dtype=np.float32).copy(),
                    "goal_xy": np.asarray(world_goal_xy, dtype=np.float32).copy(),
                    "humanoid_xy": np.asarray(
                        positions[:robot_offset, :2], dtype=np.float32
                    ).copy(),
                    "humanoid_velocity": np.asarray(
                        velocities[:robot_offset, :2], dtype=np.float32
                    ).copy(),
                    "done": feedback_done.copy(),
                    "reached": feedback_reached.copy(),
                    "collision": feedback_collision.copy(),
                }
                validate_observation(observation_message)
                channel.send(observation_message)
                feedback_done[:] = False
                feedback_reached[:] = False
                feedback_collision[:] = False

            incoming = channel.pop_latest()
            if incoming is not None and incoming.get("type") == "start_eval":
                requested_seed = incoming.get("eval_seed")
                if requested_seed is not None and int(requested_seed) != eval_seed:
                    raise RuntimeError(
                        f"Navigation requested eval_seed={requested_seed}, but the "
                        f"persistent environment was created with eval_seed={eval_seed}. "
                        "Start a fresh environment for paired checkpoint evaluation."
                    )
                evaluation_metadata = dict(incoming.get("evaluation_metadata") or {})
            if (
                incoming is not None
                and incoming.get("type") == "start_eval"
                and int(incoming.get("protocol_version", -1))
                == ASYNC_PROTOCOL_VERSION
                and steps == 0
            ):
                requested_steps = int(incoming.get("steps", 0))
                requested_runs = int(incoming.get("eval_runs", 0))
                if requested_steps > 0 and requested_runs > 0:
                    steps = requested_steps
                    eval_runs = requested_runs
                    trial_output_base = _new_async_output_base(
                        incoming.get("gif_out")
                    )
                    topdown_video_base = (
                        incoming.get("topdown_video_out")
                        or args.topdown_video_out
                        or render_cfg.get("topdown_video_out")
                    )
                    trial_index = 0
                    trial_step = 0
                    metrics_output = Path(
                        incoming.get("metrics_out")
                        or trial_output_base.with_suffix(".metrics.json")
                    )
                    recorder = TrajectoryRecorder(
                        num_robots, nav_manager.config.num_humanoids,
                        int(render_cfg.get("trail_length", 120)),
                    )
                    first_person_frames = []
                    velocity_frames = []
                    topdown_recorder = start_topdown_recorder(0)
                    reset_all = torch.ones(
                        num_robots, dtype=torch.bool,
                        device=nav_manager.config.device,
                    )
                    nav_manager.reset_robot_rl_episodes(reset_all)
                    closed_loop_metrics.reset_batch()
                    initial_metric_positions, _ = nav_manager._read_agent_state()
                    closed_loop_metrics.previous_xy = initial_metric_positions[
                        robot_offset:robot_offset + num_robots, :2
                    ].copy()
                    episode_generation += 1
                    acknowledged_planning_id = planning_id
                    camera_rgb_history.clear()
                    cached_camera_depth = None
                    latest_world_camera_trajectories = None
                    latest_selected_indices = None
                    last_action_sequence = -1
                    robot_action.zero_()
                    pending_resets[:] = True
                    done_indices = None
                    history_clock = FixedPeriodControlClock(
                        history_period, simulation_dt
                    )
                    planning_clock = FixedPeriodControlClock(
                        planning_period, simulation_dt
                    )
                    control_clock = FixedPeriodControlClock(
                        control_period, simulation_dt
                    )
                    trial_wall_start = time.monotonic()
                    print(
                        f"[FLUX ENV] Starting evaluation batch: "
                        f"{eval_runs} trial(s) x {steps} steps"
                    )
                    continue
            if incoming is not None and incoming.get("type") == "action":
                source_sequence = int(incoming.get("source_sequence_id", -1))
                if (
                    int(incoming.get("protocol_version", -1))
                    == ASYNC_PROTOCOL_VERSION
                    and int(incoming.get("episode_generation", -1))
                    == episode_generation
                    and source_sequence > last_action_sequence
                ):
                    values = np.asarray(incoming["action"], dtype=np.float32)
                    if values.shape == (num_robots, 2):
                        updated_action, matching_rows = apply_episode_scoped_action(
                            robot_action.detach().cpu().numpy(),
                            values,
                            incoming.get("episode_id"),
                            robot_episode_ids,
                        )
                        robot_action = torch.as_tensor(
                            updated_action, dtype=torch.float32,
                            device=nav_manager.config.device,
                        )
                        last_action_sequence = source_sequence
                        if bool(matching_rows.all()):
                            latest_world_camera_trajectories = incoming.get(
                                "world_camera_trajectories"
                            )
                            latest_selected_indices = incoming.get("selected_indices")
                        acknowledged_planning_id = max(
                            acknowledged_planning_id,
                            int(incoming.get("planning_id", 0)),
                        )

            nav_manager.set_robot_rl_actions(robot_action)
            _, _, dones, _, _ = env.step(humanoid_action)
            if topdown_recorder is not None:
                if current_follow_humanoid_id is not None:
                    follow_positions, _ = nav_manager._read_agent_state()
                    target = np.asarray(
                        [
                            follow_positions[current_follow_humanoid_id, 0],
                            follow_positions[current_follow_humanoid_id, 1],
                            follow_look_at_height,
                        ],
                        dtype=np.float32,
                    )
                    if smoothed_follow_target is None:
                        smoothed_follow_target = target
                    else:
                        smoothed_follow_target = (
                            (1.0 - follow_smoothing) * smoothed_follow_target
                            + follow_smoothing * target
                        )
                    set_follow_camera_pose(
                        topdown_camera, smoothed_follow_target, follow_offset
                    )
                topdown_recorder.capture_if_due(
                    trial_step, lambda: _render_headless_camera(env)
                )
            _, _, robot_done, robot_info, _, _, _, _ = nav_manager.get_robot_rl_feedback()
            reset_mask = robot_done.bool().detach().cpu().numpy()
            feedback_done = reset_mask.copy()
            feedback_reached = (
                robot_info["reached"].detach().cpu().numpy().astype(bool)
            )
            feedback_collision = (
                robot_info["collision"].detach().cpu().numpy().astype(bool)
            )
            metric_positions, _ = nav_manager._read_agent_state()
            closed_loop_metrics.observe(metric_positions)
            closed_loop_metrics.finish(reset_mask, robot_info)
            if np.any(reset_mask):
                progress = closed_loop_metrics.progress(int(args.target_episodes))
                print(
                    "[FLUX ENV] Closed-loop progress: "
                    f"episodes={progress['episodes']}/{progress['target_episodes']} "
                    f"success={progress['successes']} "
                    f"collision={progress['collisions']} "
                    f"timeout={progress['timeouts']} stuck={progress['stuck']}"
                )
                channel.send({
                    "type": "eval_progress",
                    "protocol_version": ASYNC_PROTOCOL_VERSION,
                    **progress,
                })
            pending_resets |= reset_mask
            if np.any(reset_mask):
                robot_episode_ids[reset_mask] += 1
                camera_rgb_history = deque(
                    [
                        clear_reset_robot_rows(frame, reset_mask)
                        for frame in camera_rgb_history
                    ],
                    maxlen=camera_rgb_history.maxlen,
                )
                robot_action[torch.as_tensor(
                    reset_mask, dtype=torch.bool, device=robot_action.device
                )] = 0.0
            nav_manager.reset_robot_rl_episodes(robot_done)
            if np.any(reset_mask):
                reset_positions, _ = nav_manager._read_agent_state()
                closed_loop_metrics.after_reset(reset_mask, reset_positions)
            done_indices = dones.nonzero(as_tuple=False).squeeze(-1)

            if gif_due and latest_world_camera_trajectories is not None:
                world_camera_trajectories = [
                    np.asarray(value) for value in latest_world_camera_trajectories
                ]
                selected_indices = np.asarray(latest_selected_indices, dtype=np.int64)
                positions, _ = nav_manager._read_agent_state()
                yaws = nav_manager.robot_yaws()
                world_goal_xy = nav_manager.goals_xy[
                    robot_offset : robot_offset + num_robots
                ].copy()
                recorder.record(
                    trial_step,
                    positions,
                    yaws,
                    world_goal_xy,
                    world_camera_trajectories,
                    selected_indices, pending_resets,
                )
                drive = getattr(nav_manager, "drive", None)
                normalized = robot_action.detach().cpu().numpy()
                commanded_linear = normalized[:, 0] * float(
                    rl_cfg["max_linear_velocity"]
                )
                commanded_angular = normalized[:, 1] * float(
                    rl_cfg["max_angular_velocity"]
                )
                if drive is not None:
                    executed_linear = np.linalg.norm(drive.velocities_xy(), axis=1)
                    executed_angular = drive.angular_velocities()
                else:
                    executed_linear = commanded_linear
                    executed_angular = commanded_angular
                velocity_frames.append((
                    commanded_linear.copy(), commanded_angular.copy(),
                    executed_linear.copy(), executed_angular.copy(),
                ))
                if first_person_enabled:
                    # Render after the physics step so RGB, robot pose,
                    # trajectory projection and executed velocity describe the
                    # same simulation instant.
                    _render_headless_camera(env)
                    gif_rgb = _read_raw_camera_rgb(camera_sensor, num_robots)
                    gif_world_robot_xy = positions[
                        robot_offset : robot_offset + num_robots, :2
                    ]
                    gif_world_camera_position, _, gif_world_camera_yaw = (
                        camera_pose_from_robot(
                            gif_world_robot_xy,
                            yaws,
                            np.asarray(camera_cfg["pos"], dtype=np.float64),
                        )
                    )
                else:
                    gif_rgb = None
                if gif_rgb is not None:
                    first_person_frames.append([
                        _draw_projected_trajectories(
                            gif_rgb[robot_id], world_camera_trajectories[robot_id],
                            int(selected_indices[robot_id]),
                            gif_world_camera_position[robot_id, :2],
                            float(gif_world_camera_yaw[robot_id]),
                            float(camera_cfg["horizontal_fov"]),
                            float(camera_cfg["pos"][2]), robot_id,
                            None if camera_intrinsics is None else camera_intrinsics[robot_id],
                        )
                        for robot_id in range(num_robots)
                    ])
                pending_resets[:] = False

            factor = float(args.realtime_factor)
            if factor > 0.0:
                deadline = (
                    trial_wall_start
                    + (trial_step + 1) * simulation_dt / factor
                )
                remaining = deadline - time.monotonic()
                if remaining > 0.0:
                    time.sleep(remaining)
            trial_step += 1

            episode_target_reached = (
                int(args.target_episodes) > 0
                and len(closed_loop_metrics.episodes) >= int(args.target_episodes)
            )
            if steps > 0 and (trial_step >= steps or episode_target_reached):
                output_path = _async_trial_output_path(
                    trial_output_base, trial_index
                )
                print(
                    f"[FLUX ENV] Trial {trial_index + 1}/{eval_runs} complete; "
                    f"saving {output_path}"
                )
                _save_async_trial_gif(
                    recorder, canvas, first_person_frames, velocity_frames,
                    output_path, render_cfg, rl_cfg,
                )
                if topdown_recorder is not None:
                    video_frames = topdown_recorder.close()
                    print(
                        f"[FLUX ENV] Top-down MP4 saved: {topdown_video_path} "
                        f"({video_frames} RGB frames)"
                    )
                    topdown_recorder = None
                trial_index += 1
                recorder = TrajectoryRecorder(
                    num_robots, nav_manager.config.num_humanoids,
                    int(render_cfg.get("trail_length", 120)),
                )
                first_person_frames = []
                velocity_frames = []

                if trial_index >= eval_runs:
                    metrics = closed_loop_metrics.summary(eval_seed)
                    metrics.update({
                        "eval_runs": eval_runs, "eval_steps": steps,
                        "evaluation": evaluation_metadata,
                    })
                    metrics_output.parent.mkdir(parents=True, exist_ok=True)
                    metrics_output.write_text(
                        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
                    )
                    robot_action.zero_()
                    nav_manager.set_robot_rl_actions(robot_action)
                    channel.send({
                        "type": "eval_complete",
                        "protocol_version": ASYNC_PROTOCOL_VERSION,
                        "eval_runs": eval_runs,
                        "eval_steps": steps,
                        "metrics": {key: value for key, value in metrics.items() if key != "episode_records"},
                        "metrics_out": str(metrics_output),
                        "topdown_video_out": (
                            str(topdown_video_path)
                            if topdown_video_path is not None else None
                        ),
                    })
                    print(
                        f"[FLUX ENV] Completed {eval_runs} eval trial(s). "
                        "Isaac remains alive and idle. Restart a navigation "
                        "node with --steps/--eval-runs to start another batch."
                    )
                    if args.exit_on_complete:
                        break
                    while True:
                        command = channel.pop_latest()
                        if (
                            command is not None
                            and command.get("type") == "start_eval"
                            and int(command.get("protocol_version", -1))
                            == ASYNC_PROTOCOL_VERSION
                        ):
                            requested_steps = int(command.get("steps", 0))
                            requested_runs = int(command.get("eval_runs", 0))
                            if requested_steps > 0 and requested_runs > 0:
                                steps = requested_steps
                                eval_runs = requested_runs
                                trial_output_base = _new_async_output_base(
                                    command.get("gif_out")
                                )
                                topdown_video_base = (
                                    command.get("topdown_video_out")
                                    or args.topdown_video_out
                                    or render_cfg.get("topdown_video_out")
                                )
                                metrics_output = Path(
                                    command.get("metrics_out")
                                    or trial_output_base.with_suffix(".metrics.json")
                                )
                                trial_index = 0
                                print(
                                    f"[FLUX ENV] Starting new batch: "
                                    f"{eval_runs} trial(s) x {steps} steps"
                                )
                                break
                        time.sleep(0.05)

                # Restore the fixed/random task through the existing reset
                # API, then invalidate every policy/controller state tied to
                # the previous episode generation.
                reset_all = torch.ones(
                    num_robots, dtype=torch.bool,
                    device=nav_manager.config.device,
                )
                nav_manager.reset_robot_rl_episodes(reset_all)
                closed_loop_metrics.reset_batch()
                initial_metric_positions, _ = nav_manager._read_agent_state()
                closed_loop_metrics.previous_xy = initial_metric_positions[
                    robot_offset:robot_offset + num_robots, :2
                ].copy()
                episode_generation += 1
                acknowledged_planning_id = planning_id
                camera_rgb_history.clear()
                cached_camera_depth = None
                latest_world_camera_trajectories = None
                latest_selected_indices = None
                last_action_sequence = -1
                robot_action.zero_()
                pending_resets[:] = True
                done_indices = None
                history_clock = FixedPeriodControlClock(
                    history_period, simulation_dt
                )
                planning_clock = FixedPeriodControlClock(
                    planning_period, simulation_dt
                )
                control_clock = FixedPeriodControlClock(
                    control_period, simulation_dt
                )
                trial_step = 0
                topdown_recorder = start_topdown_recorder(trial_index)
                trial_wall_start = time.monotonic()
    except KeyboardInterrupt:
        print("[FLUX ENV] Interrupted")
    finally:
        if topdown_recorder is not None:
            video_frames = topdown_recorder.close()
            print(
                f"[FLUX ENV] Top-down MP4 closed after interruption: "
                f"{topdown_video_path} ({video_frames} RGB frames)"
            )
        channel.close()

    # Infinite deployment, or an interrupted partial finite trial.
    if len(recorder):
        output_path = _async_trial_output_path(
            trial_output_base, trial_index,
        )
        _save_async_trial_gif(
            recorder, canvas, first_person_frames, velocity_frames,
            output_path, render_cfg, rl_cfg,
        )


def _run_navigation_node(args: argparse.Namespace) -> None:
    """Load FLUX/MPC independently and control the latest environment state."""
    if not args.flux_ckpt:
        raise ValueError("--flux-ckpt is required for navigation mode")
    config_path, config = _load_runtime_config(args)
    model_cfg = config.get("model", {})
    control_cfg = config.get("controller", {})
    rl_cfg = config["navigation"]["rl"]
    device = args.device or model_cfg.get("device") or (
        "cuda:0" if torch.cuda.is_available() else "cpu"
    )
    sample_num = int(_value(args.sample_num, model_cfg, "sample_num", 16))
    cfm_steps = int(_value(args.cfm_steps, model_cfg, "cfm_steps", 5))
    flux_root = Path(_value(args.flux_root, model_cfg, "flux_root", "FLUX"))
    num_robots = int(config["navigation"]["num_robots"])
    print(f"[FLUX NAV] Loading config: {config_path}")
    print(f"[FLUX NAV] Loading checkpoint: {args.flux_ckpt}")
    policy = load_flux_policy(
        args.flux_ckpt, flux_root, device=device, cfm_steps=cfm_steps,
        temporal_depth=int(model_cfg.get("temporal_depth", 16)),
        normalization_config=(
            args.normalization_config or model_cfg.get("normalization_config")
        ),
    )
    normalization_config = (
        args.normalization_config or model_cfg.get("normalization_config")
    )
    scorer = _load_optional_reward_scorer(
        model_cfg,
        flux_root=flux_root,
        device=device,
        cfm_steps=cfm_steps,
        normalization_config=normalization_config,
    )
    adapter = FluxPolicyAdapter(
        policy, num_robots, sample_num=sample_num,
        memory_size=int(model_cfg.get("memory_size", 8)),
        crowd_depth_max_range=float(rl_cfg.get("depth_max_range", 20.0)),
        input_color=str(model_cfg.get("camera_color", "rgb")),
        scorer=scorer,
        reward_shaping=model_cfg.get("reward_shaping"),
        selection_mode=str(model_cfg.get("selection_mode", "rule")),
    )
    planner = _AsyncFluxPlanner(adapter, control_cfg, rl_cfg, num_robots)
    mpc_worker = _AsyncMPCWorker(
        float(control_cfg.get("control_period", 0.1)), torch.device(device),
        float(rl_cfg["max_linear_velocity"]),
        float(rl_cfg["max_angular_velocity"]),
        float(control_cfg.get("max_linear_acceleration", 1.0)),
        float(control_cfg.get("max_angular_acceleration", 2.0)),
    )
    channel = _LatestMessageChannel(
        (args.ipc_host, int(args.ipc_port)), server=False
    )
    generation = None
    last_sequence = -1
    last_planning_id = 0
    submitted_planning_id = 0
    mpc_solves = 0
    mpc_overruns = 0
    mpc_solve_time = 0.0
    last_mpc_report_at = time.monotonic()
    last_progress_at = -np.inf
    progress_active = False
    completed_episodes = 0
    print(
        f"[FLUX NAV] Ready: controller={control_cfg.get('type')}, samples={sample_num}, "
        f"device={device}"
    )
    if args.steps is not None and int(args.steps) > 0:
        channel.send({
            "type": "start_eval",
            "protocol_version": ASYNC_PROTOCOL_VERSION,
            "steps": int(args.steps),
            "eval_runs": int(args.eval_runs),
            "gif_out": args.gif_out,
            "topdown_video_out": args.topdown_video_out,
            "metrics_out": args.metrics_out,
            "eval_seed": args.eval_seed,
            "evaluation_metadata": {
                "checkpoint": str(args.flux_ckpt),
                "selection_mode": str(model_cfg.get("selection_mode", "rule")),
                "sample_num": sample_num,
                "cfm_steps": cfm_steps,
                "controller": dict(control_cfg),
            },
            "target_episodes": int(args.target_episodes),
        })
    try:
        while True:
            control_result = mpc_worker.pop_result()
            if control_result is not None:
                if control_result.get("error") is not None:
                    if progress_active:
                        print()
                        progress_active = False
                    print(f"[FLUX NAV] MPC failed: {control_result['error']}")
                elif int(control_result["episode_generation"]) == generation:
                    channel.send({
                        "type": "action",
                        "protocol_version": ASYNC_PROTOCOL_VERSION,
                        "episode_generation": generation,
                        "episode_id": control_result["episode_id"],
                        "source_sequence_id": control_result["source_sequence_id"],
                        "planning_id": control_result["planning_id"],
                        "action": control_result["action"],
                        "world_camera_trajectories": control_result[
                            "world_camera_trajectories"
                        ],
                        "selected_indices": control_result["selected_indices"],
                    })
                    mpc_solves += 1
                    mpc_solve_time += float(control_result["solve_time"])
                    mpc_overruns += int(control_result["overrun"])
                    now = time.monotonic()
                    if now - last_mpc_report_at >= 5.0:
                        if progress_active:
                            print()
                            progress_active = False
                        print(
                            f"[FLUX NAV] MPC mean="
                            f"{1000.0 * mpc_solve_time / max(mpc_solves, 1):.1f}ms "
                            f"overruns={mpc_overruns}/{mpc_solves}"
                        )
                        mpc_solves = 0
                        mpc_overruns = 0
                        mpc_solve_time = 0.0
                        last_mpc_report_at = now

            result = planner.pop_result()
            if result is not None:
                if result.get("error") is not None:
                    print(
                        f"[FLUX NAV] Planning {result.get('planning_id')} failed: "
                        f"{result['error']}"
                    )
                    submitted_planning_id = last_planning_id
                elif int(result["episode_generation"]) == generation:
                    last_planning_id = int(result["planning_id"])
                    mpc_worker.update_plan(result)

            message = channel.pop_latest()
            if message is None:
                time.sleep(0.002)
                continue
            if message.get("type") == "eval_complete":
                if progress_active:
                    print()
                    progress_active = False
                print(
                    f"[FLUX NAV] Evaluation complete: "
                    f"{int(message['eval_runs'])} trial(s) x "
                    f"{int(message['eval_steps'])} steps; environment is idle"
                )
                if message.get("metrics"):
                    metrics = message["metrics"]
                    spl_text = (
                        f"{float(metrics['spl']):.3f}"
                        if metrics.get("spl") is not None else "n/a"
                    )
                    print(
                        "[FLUX NAV] Closed-loop: "
                        f"episodes={metrics['episodes']} "
                        f"success={100.0 * metrics['success_rate']:.1f}% "
                        f"collision={100.0 * metrics['collision_rate']:.1f}% "
                        f"timeout={100.0 * metrics['timeout_rate']:.1f}% "
                        f"stuck={100.0 * metrics['stuck_rate']:.1f}% "
                        f"SPL={spl_text}"
                    )
                    print(f"[FLUX NAV] Metrics: {message.get('metrics_out')}")
                if args.exit_on_complete:
                    break
                continue
            if message.get("type") == "eval_progress":
                if progress_active:
                    print()
                    progress_active = False
                completed_episodes = int(message["episodes"])
                target_episodes = int(message.get("target_episodes", 0))
                print(
                    "[FLUX NAV] Closed-loop progress: "
                    f"episodes={completed_episodes}/{target_episodes} "
                    f"success={int(message['successes'])} "
                    f"collision={int(message['collisions'])} "
                    f"timeout={int(message['timeouts'])} "
                    f"stuck={int(message['stuck'])}"
                )
                continue
            if message.get("type") != "observation":
                continue
            if (
                int(message.get("protocol_version", -1))
                != ASYNC_PROTOCOL_VERSION
            ):
                raise RuntimeError("Incompatible FLUX async protocol version")
            if int(message.get("num_robots", -1)) != num_robots:
                raise RuntimeError("Environment/navigation num_robots mismatch")
            sequence = int(message["sequence_id"])
            if sequence <= last_sequence:
                continue
            last_sequence = sequence
            eval_steps = int(message.get("eval_steps", 0))
            eval_runs = int(message.get("eval_runs", 0))
            if eval_steps > 0 and eval_runs > 0:
                now = time.monotonic()
                eval_step = min(int(message.get("eval_step", 0)), eval_steps)
                eval_trial = min(
                    int(message.get("eval_trial_index", 0)) + 1, eval_runs
                )
                if now - last_progress_at >= 0.25 or eval_step >= eval_steps:
                    completed = (eval_trial - 1) * eval_steps + eval_step
                    total = eval_runs * eval_steps
                    if int(args.target_episodes) > 0:
                        progress_value = completed_episodes
                        progress_total = int(args.target_episodes)
                        progress_label = (
                            f"episodes {progress_value}/{progress_total}  "
                            f"step {eval_step}"
                        )
                    else:
                        progress_value = completed
                        progress_total = total
                        progress_label = (
                            f"trial {eval_trial}/{eval_runs}  "
                            f"step {eval_step}/{eval_steps}"
                        )
                    percent = 100.0 * progress_value / max(progress_total, 1)
                    width = 24
                    filled = min(
                        width, int(width * progress_value / max(progress_total, 1))
                    )
                    bar = "=" * filled + ">" + "." * max(0, width - filled - 1)
                    if progress_value >= progress_total:
                        bar = "=" * width
                    print(
                        f"\r[FLUX NAV] [{bar}] {percent:6.2f}%  "
                        f"{progress_label}",
                        end="", flush=True,
                    )
                    progress_active = True
                    last_progress_at = now
            message_generation = int(message["episode_generation"])
            if generation != message_generation:
                generation = message_generation
                mpc_worker.reset()
                last_planning_id = 0
                submitted_planning_id = 0

            world_camera_position_xy = np.asarray(
                message["world_camera_position_xy"], dtype=np.float64
            )
            world_camera_yaw = np.asarray(
                message["world_camera_yaw"], dtype=np.float64
            )
            mpc_worker.update_state(
                sequence, generation, np.asarray(message["episode_id"]),
                world_camera_position_xy, world_camera_yaw
            )
            message_planning_id = int(message.get("planning_id", 0))
            if (
                message_planning_id > submitted_planning_id
                and message.get("camera_rgb_history") is not None
                and message.get("camera_depth") is not None
            ):
                planner.submit({
                    "episode_generation": generation,
                    "episode_id": np.asarray(
                        message["episode_id"], dtype=np.int64
                    ).copy(),
                    "planning_id": message_planning_id,
                    "camera_rgb_history": message["camera_rgb_history"],
                    "camera_depth": message["camera_depth"],
                    "camera_point_goal": message["camera_point_goal"],
                    "world_camera_position_xy": world_camera_position_xy.copy(),
                    "world_camera_yaw": world_camera_yaw.copy(),
                })
                submitted_planning_id = message_planning_id

    except KeyboardInterrupt:
        if progress_active:
            print()
        print("[FLUX NAV] Interrupted")
    finally:
        planner.close()
        mpc_worker.close()
        channel.close()


def _run_monolithic(
    args: argparse.Namespace,
    candidate_observer=None,
    *,
    record_gif: bool = True,
) -> None:
    _load_environment_components()
    if not args.flux_ckpt:
        raise ValueError("--flux-ckpt is required for monolithic mode")
    config_path, config = _load_runtime_config(args)
    if candidate_observer is not None:
        candidate_observer.prepare_environment(config)
    model_cfg = config.get("model", {})
    run_cfg = config.get("run", {})
    control_cfg = config.get("controller", {})
    render_cfg = config.get("render", {})
    nav_cfg = config.get("navigation", {})
    rl_cfg = nav_cfg.get("rl", {})

    flux_root = Path(_value(args.flux_root, model_cfg, "flux_root", "FLUX"))
    steps = (
        None
        if candidate_observer is not None and args.steps is None
        else int(_value(args.steps, run_cfg, "steps", 600))
    )
    sample_num = int(_value(args.sample_num, model_cfg, "sample_num", 16))
    cfm_steps = int(_value(args.cfm_steps, model_cfg, "cfm_steps", 5))
    headless = bool(_value(args.headless, run_cfg, "headless", True))
    if not headless and "DISPLAY" not in os.environ:
        print("[FLUX] No DISPLAY detected; forcing headless mode")
        headless = True
    device = args.device or model_cfg.get("device") or (
        "cuda:0" if torch.cuda.is_available() else "cpu"
    )

    print(f"[FLUX] Loading CrowdSim config: {config_path}")
    result = build_env(config, num_envs=args.num_envs, headless=headless)
    if result is None:
        return
    env, agent, nav_manager, runtime = result

    print(f"[FLUX] Loading checkpoint in process: {args.flux_ckpt}")
    policy = load_flux_policy(
        args.flux_ckpt,
        flux_root,
        device=device,
        cfm_steps=cfm_steps,
        temporal_depth=int(model_cfg.get("temporal_depth", 16)),
        normalization_config=args.normalization_config or model_cfg.get("normalization_config"),
    )
    normalization_config = (
        args.normalization_config or model_cfg.get("normalization_config")
    )
    scorer = _load_optional_reward_scorer(
        model_cfg,
        flux_root=flux_root,
        device=device,
        cfm_steps=cfm_steps,
        normalization_config=normalization_config,
    )
    adapter = FluxPolicyAdapter(
        policy,
        nav_manager.config.num_robots,
        sample_num=sample_num,
        memory_size=int(model_cfg.get("memory_size", 8)),
        crowd_depth_max_range=float(rl_cfg.get("depth_max_range", 20.0)),
        input_color=str(model_cfg.get("camera_color", "rgb")),
        scorer=scorer,
        reward_shaping=model_cfg.get("reward_shaping"),
        selection_mode=str(model_cfg.get("selection_mode", "rule")),
    )
    fallback_controller = FluxTrajectoryController(
        lookahead_index=int(control_cfg.get("lookahead_index", 3)),
        linear_gain=float(control_cfg.get("linear_gain", 1.0)),
        angular_gain=float(control_cfg.get("angular_gain", 1.5)),
        max_linear_velocity=float(rl_cfg.get("max_linear_velocity", 1.0)),
        max_angular_velocity=float(rl_cfg.get("max_angular_velocity", 1.0)),
    )
    requested_controller_type = str(control_cfg.get("type", "trajectory_trend")).lower()
    controller_type = (
        "trajectory_trend" if requested_controller_type == "mpc"
        else requested_controller_type
    )
    if controller_type in {"official_navdp", "trajectory_trend"}:
        controller = OfficialNavDPMPC(
            controller_type=controller_type,
            horizon=int(control_cfg["horizon"]),
            max_linear_velocity=float(
                control_cfg.get(
                    "max_linear_velocity", rl_cfg.get("max_linear_velocity", 1.0)
                )
            ),
            max_angular_velocity=float(
                control_cfg.get(
                    "max_angular_velocity", rl_cfg.get("max_angular_velocity", 1.0)
                )
            ),
            action_linear_scale=float(rl_cfg["max_linear_velocity"]),
            action_angular_scale=float(rl_cfg["max_angular_velocity"]),
            control_index=int(control_cfg["control_index"]),
            prediction_dt=float(control_cfg["prediction_dt"]),
            trajectory_dt=float(control_cfg.get("trajectory_dt", 0.16)),
            position_weight=float(control_cfg["position_weight"]),
            heading_weight=float(control_cfg["heading_weight"]),
            terminal_position_weight=float(control_cfg["terminal_position_weight"]),
            terminal_heading_weight=float(control_cfg["terminal_heading_weight"]),
            linear_control_weight=float(control_cfg["linear_control_weight"]),
            angular_control_weight=float(control_cfg["angular_control_weight"]),
            linear_delta_weight=float(control_cfg["linear_delta_weight"]),
            angular_delta_weight=float(control_cfg["angular_delta_weight"]),
            solver_max_iterations=int(control_cfg["solver_max_iterations"]),
            solver_acceptable_tolerance=float(
                control_cfg["solver_acceptable_tolerance"]
            ),
            solver_acceptable_objective_change=float(
                control_cfg["solver_acceptable_objective_change"]
            ),
        )
    elif controller_type == "lookahead":
        controller = fallback_controller
    else:
        raise ValueError(
            f"Unknown controller.type={requested_controller_type!r}; expected "
            "official_navdp, trajectory_trend, mpc (legacy alias), or lookahead"
        )
    print(f"[FLUX] Trajectory controller: {controller_type}")

    map_path = str(getattr(nav_manager.config, "map_path", None) or render_cfg.get("map_path", ""))
    origin = getattr(nav_manager.config, "map_origin_xy", None)
    origin_xy = tuple(origin) if origin is not None else (
        float(render_cfg.get("map_origin_x", 0.0)),
        float(render_cfg.get("map_origin_y", 0.0)),
    )
    canvas = None
    recorder = None
    if record_gif:
        canvas = make_canvas(
            map_path or None,
            float(
                getattr(
                    nav_manager.config,
                    "map_resolution",
                    render_cfg.get("map_resolution", 0.05),
                )
            ),
            origin_xy,
            int(render_cfg.get("crop_px", 900)),
            float(render_cfg.get("world_extent", 40.0)),
        )
        recorder = TrajectoryRecorder(
            nav_manager.config.num_robots,
            nav_manager.config.num_humanoids,
            int(render_cfg.get("trail_length", 120)),
        )
    first_person_enabled = record_gif and bool(
        render_cfg.get("first_person_projection", True)
    )
    first_person_frames: list[list[Image.Image]] = []
    velocity_frames: list[
        tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    ] = []
    camera_cfg = config["sensors"]["camera"]
    camera_fov = float(camera_cfg["horizontal_fov"])
    camera_height = float(camera_cfg["pos"][2])
    camera_sensor = getattr(env, "crowdsim_robot_camera", None)
    camera_intrinsics = _raw_camera_intrinsics(camera_sensor)

    gif_every = max(1, int(render_cfg.get("gif_every", 3)))
    simulation_hz = float(nav_cfg["update_hz"])
    planning_period = float(model_cfg.get("planning_period", 2.4))
    history_period = float(model_cfg.get("history_period", 0.16))
    # Controller choice selects the tracking formulation, not its scheduling
    # frequency. Both implementations follow the explicit YAML period.
    control_period = float(control_cfg.get("control_period", 0.1))
    planning_clock = FixedPeriodControlClock(planning_period, 1.0 / simulation_hz)
    history_clock = FixedPeriodControlClock(history_period, 1.0 / simulation_hz)
    control_clock = FixedPeriodControlClock(control_period, 1.0 / simulation_hz)
    robot_offset = nav_manager.config.num_humanoids
    pending_resets = np.zeros(nav_manager.config.num_robots, dtype=bool)
    inference_ms: list[float] = []
    done_indices = None
    camera_local_selected_trajectory = None
    camera_local_candidate_trajectories = None
    world_camera_position_xy = None
    world_camera_yaw = None
    world_camera_trajectories = None
    robot_action = torch.zeros(
        nav_manager.config.num_robots, 2, device=torch.device(device)
    )
    needs_replan = True
    agent.eval()
    print(
        f"[FLUX] Running "
        f"{'until preference target' if steps is None else f'{steps} steps'}, "
        f"samples={sample_num}, "
        f"cfm_steps={cfm_steps}, planning={1.0 / planning_period:.2f} Hz, "
        f"MPC={1.0 / control_period:.1f} Hz, "
        f"RGB/RTX={1.0 / history_period:.1f} Hz, "
        f"physics={simulation_hz:.1f} Hz, device={device}"
    )

    try:
        step_iterator = itertools.count() if steps is None else range(steps)
        for step in step_iterator:
            obs, _ = env.reset(done_indices)
            obs = agent.add_agent_info_to_obs(obs)
            obs_td = agent.obs_dict_to_tensordict(obs)
            with torch.no_grad():
                model_outs = agent.model(obs_td)
                humanoid_action = model_outs.get("mean_action", model_outs["action"])

            force = needs_replan
            history_due = history_clock.step(force=force)
            planning_due = planning_clock.step(force=force)
            gif_due = record_gif and step % gif_every == 0

            # RTX is the dominant wall-clock cost. FLUX needs a 10 Hz RGB
            # history and 1 Hz planning depth; enabled GIF recording also
            # needs 10 Hz frames. These consumers share one render and reuse
            # the most recent observations between ticks.
            camera_due = history_due or planning_due or (
                first_person_enabled and gif_due
            )
            camera_rgb = getattr(nav_manager, "_robot_last_rgb", None)
            camera_depth = getattr(nav_manager, "_robot_last_depth", None)
            if camera_due:
                _render_headless_camera(env)
                if getattr(nav_manager, "_robot_last_obs", None) is None:
                    # Initialize all observation caches once so feedback does
                    # not trigger an implicit second camera read later.
                    _, _, _, camera_depth, _ = (
                        nav_manager.get_robot_rl_observations()
                    )
                    camera_rgb = getattr(nav_manager, "_robot_last_rgb", None)
                else:
                    current_camera_rgb = nav_manager._read_camera_rgb()
                    if current_camera_rgb is not None:
                        camera_rgb = current_camera_rgb
                        nav_manager._robot_last_rgb = current_camera_rgb
                    if planning_due:
                        current_camera_depth = nav_manager._read_camera_depth()
                        if current_camera_depth is not None:
                            camera_depth = current_camera_depth
                            nav_manager._robot_last_depth = current_camera_depth
            if camera_rgb is None or (planning_due and camera_depth is None):
                raise RuntimeError(
                    "FLUX camera cache is unavailable after an RTX render"
                )

            positions, _ = nav_manager._read_agent_state()
            world_robot_xy = positions[
                robot_offset : robot_offset + nav_manager.config.num_robots, :2
            ]
            world_robot_yaw = nav_manager.robot_yaws()
            world_goal_xy = nav_manager.goals_xy[
                robot_offset : robot_offset + nav_manager.config.num_robots
            ]
            world_camera_position, _, world_camera_yaw = camera_pose_from_robot(
                world_robot_xy,
                world_robot_yaw,
                np.asarray(config["sensors"]["camera"]["pos"], dtype=np.float64),
            )
            camera_point_goal = world_goals_to_camera_frame(
                world_camera_position[:, :2], world_camera_yaw, world_goal_xy
            )

            if history_due:
                adapter.observe_rgb(camera_rgb)
            if planning_due:
                if str(device).startswith("cuda"):
                    torch.cuda.synchronize(torch.device(device))
                started = time.perf_counter()
                (
                    camera_local_selected_trajectory,
                    camera_local_candidate_trajectories,
                ) = adapter.act(
                    camera_rgb,
                    camera_depth,
                    camera_point_goal,
                    update_history=False,
                )
                world_camera_position_xy = world_camera_position[:, :2].copy()
                camera_local_candidate_trajectories_numpy = (
                    camera_local_candidate_trajectories.detach().cpu().numpy()
                )
                world_camera_trajectories = [
                    camera_local_trajectories_to_world(
                        camera_local_candidate_trajectories_numpy[i],
                        world_camera_position_xy[i],
                        float(world_camera_yaw[i]),
                    )
                    for i in range(nav_manager.config.num_robots)
                ]
                if candidate_observer is not None:
                    candidate_observer.record(
                        adapter=adapter,
                        nav_manager=nav_manager,
                        world_camera_trajectories=world_camera_trajectories,
                        world_camera_position_xy=world_camera_position_xy,
                        world_camera_yaw=world_camera_yaw,
                        world_robot_xy=world_robot_xy,
                        world_goal_xy=world_goal_xy,
                    )
                    if candidate_observer.full:
                        print("[FLUX PREF] target observation count reached")
                        break
                camera_local_selected_trajectory_numpy = (
                    camera_local_selected_trajectory.detach().cpu().numpy()
                )
                reference_world_camera_trajectories = np.stack([
                    camera_local_trajectories_to_world(
                        camera_local_selected_trajectory_numpy[i],
                        world_camera_position_xy[i],
                        float(world_camera_yaw[i]),
                    )
                    for i in range(nav_manager.config.num_robots)
                ])
                if controller_type in {"official_navdp", "trajectory_trend"}:
                    controller.set_reference_world_camera_trajectories(
                        reference_world_camera_trajectories
                    )
                if str(device).startswith("cuda"):
                    torch.cuda.synchronize(torch.device(device))
                inference_ms.append((time.perf_counter() - started) * 1000.0)
                needs_replan = False
            if control_clock.step(force=force):
                if camera_local_selected_trajectory is None:
                    raise RuntimeError("FLUX trajectory has not been initialized")
                if controller_type in {"official_navdp", "trajectory_trend"}:
                    robot_action = controller(
                        world_camera_position[:, :2],
                        world_camera_yaw,
                        device=torch.device(device),
                    )
                else:
                    robot_action = controller(camera_local_selected_trajectory)

            nav_manager.set_robot_rl_actions(robot_action)
            _, _, dones, _, _ = env.step(humanoid_action)
            _, _, robot_done, _, _, _, _, _ = nav_manager.get_robot_rl_feedback()
            reset_mask = robot_done.bool().detach().cpu().numpy()
            pending_resets |= reset_mask
            reset_ids = np.flatnonzero(reset_mask)
            if len(reset_ids):
                adapter.reset(reset_ids)
                needs_replan = True
            nav_manager.reset_robot_rl_episodes(robot_done)
            done_indices = dones.nonzero(as_tuple=False).squeeze(-1)

            if (
                gif_due
                and recorder is not None
                and world_camera_trajectories is not None
            ):
                positions, _ = nav_manager._read_agent_state()
                yaws = nav_manager.robot_yaws()
                world_goal_xy = nav_manager.goals_xy[
                    robot_offset : robot_offset + nav_manager.config.num_robots
                ].copy()
                recorder.record(
                    step,
                    positions,
                    yaws,
                    world_goal_xy,
                    world_camera_trajectories,
                    adapter.last_selection_indices.detach().cpu().numpy(),
                    pending_resets,
                )
                drive = getattr(nav_manager, "drive", None)
                normalized = robot_action.detach().cpu().numpy()
                commanded_linear = normalized[:, 0] * float(
                    rl_cfg["max_linear_velocity"]
                )
                commanded_angular = normalized[:, 1] * float(
                    rl_cfg["max_angular_velocity"]
                )
                if drive is not None:
                    executed_xy = drive.velocities_xy()
                    executed_linear = np.linalg.norm(executed_xy, axis=1)
                    executed_angular = drive.angular_velocities()
                else:
                    executed_linear = commanded_linear
                    executed_angular = commanded_angular
                velocity_frames.append((
                    np.asarray(commanded_linear, dtype=np.float32).copy(),
                    np.asarray(commanded_angular, dtype=np.float32).copy(),
                    np.asarray(executed_linear, dtype=np.float32).copy(),
                    np.asarray(executed_angular, dtype=np.float32).copy(),
                ))
                if first_person_enabled:
                    _render_headless_camera(env)
                    gif_rgb = _read_raw_camera_rgb(
                        camera_sensor, nav_manager.config.num_robots
                    )
                    gif_world_robot_xy = positions[
                        robot_offset : robot_offset + nav_manager.config.num_robots,
                        :2,
                    ]
                    (
                        gif_world_camera_position,
                        _,
                        gif_world_camera_yaw,
                    ) = camera_pose_from_robot(
                        gif_world_robot_xy,
                        yaws,
                        np.asarray(camera_cfg["pos"], dtype=np.float64),
                    )
                    selected_indices = (
                        adapter.last_selection_indices.detach().cpu().numpy()
                    )
                    if gif_rgb is not None:
                        first_person_frames.append([
                            _draw_projected_trajectories(
                                gif_rgb[robot_id],
                                world_camera_trajectories[robot_id],
                                int(selected_indices[robot_id]),
                                gif_world_camera_position[robot_id, :2],
                                float(gif_world_camera_yaw[robot_id]),
                                camera_fov,
                                camera_height,
                                robot_id,
                                (
                                    camera_intrinsics[robot_id]
                                    if camera_intrinsics is not None else None
                                ),
                            )
                            for robot_id in range(nav_manager.config.num_robots)
                        ])
                pending_resets[:] = False

            if (step + 1) % 100 == 0:
                steady = inference_ms[min(10, len(inference_ms)) :]
                values = steady or inference_ms
                if candidate_observer is not None and not candidate_observer.full:
                    print(
                        f"[FLUX] step={step + 1:,} "
                        f"{candidate_observer.progress_summary()} "
                        f"inference={np.mean(values):.2f} ms"
                    )
                else:
                    progress = (
                        f"step={step + 1:,}"
                        if steps is None
                        else f"{step + 1}/{steps}"
                    )
                    print(
                        f"[FLUX] {progress}, "
                        f"inference={np.mean(values):.2f} ms"
                    )
    except KeyboardInterrupt:
        if record_gif:
            print("[FLUX] Interrupted; rendering collected frames")
        else:
            print("[FLUX] Interrupted")

    if recorder is not None and len(recorder):
        output = args.gif_out or render_cfg.get("gif_out")
        if not output:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output = (
                f"output/flux_eval/run_{stamp}_{Path(args.flux_ckpt).stem}.gif"
            )
        output_path = Path(output)
        gif_fps = float(render_cfg.get("gif_fps", 10.0))
        frame_transform = _make_flux_frame_transform(
            first_person_frames,
            velocity_frames,
            gif_fps,
            int(render_cfg.get("first_person_width", 640)),
            float(render_cfg.get("velocity_window_seconds", 8.0)),
            float(rl_cfg["max_linear_velocity"]),
            float(rl_cfg["max_angular_velocity"]),
        )
        render_gif(
            recorder,
            canvas,
            output_path,
            gif_fps,
            float(render_cfg.get("scale", 2.0)),
            int(render_cfg.get("agent_size", 6)),
            frame_transform=frame_transform,
            palette_colors=int(render_cfg.get("gif_palette_colors", 128)),
            optimize=bool(render_cfg.get("gif_optimize", True)),
        )
    if inference_ms:
        values = np.asarray(inference_ms[min(10, len(inference_ms)) : ] or inference_ms)
        print(
            f"[FLUX] latency mean={values.mean():.2f} ms, "
            f"median={np.median(values):.2f} ms, p95={np.percentile(values, 95):.2f} ms"
        )


def main(role: str = "monolithic") -> None:
    args = parse_args()
    if role == "environment":
        _run_environment_node(args)
    elif role == "navigation":
        _run_navigation_node(args)
    elif role == "monolithic":
        _run_monolithic(args)
    else:
        raise ValueError(f"Unknown FLUX runtime role: {role!r}")


if __name__ == "__main__":
    main()
