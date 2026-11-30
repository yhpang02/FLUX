"""Build NavDP training data from synchronized CrowdSim PPO episodes."""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime
from pathlib import Path
import sys
from typing import Any
from collections import Counter

import numpy as np
import torch

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, **kwargs):
        return iterable

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from CrowdSim.flux.bench_sensor_profile import (
    CAMERA_PITCH_DEGREES, CAMERA_PROFILE_ID, CAMERA_WORLD_HEIGHT_M, HORIZONTAL_FOV_DEGREES,
)
from CrowdSim.navdp.navdp_dataset import (  # noqa: E402
    ACTION_SCALE,
    GOAL_LIMIT,
    HISTORY_STRIDE,
    IMAGE_SIZE,
    MEMORY_SIZE,
    PREDICT_SIZE,
    SOURCE_HZ,
    TRAJECTORY_STRIDE,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build NavDP training data from a CrowdSim PPO raw buffer.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--raw-buffer", nargs="+",
        help="One or more compatible 25 Hz PPO raw buffers.",
    )
    parser.add_argument(
        "--input", nargs="+",
        help="PPO files or an offline raw/dataset shard directory.",
    )
    parser.add_argument(
        "--input-format", choices=("auto", "ppo", "offline-shards"),
        default="auto",
    )
    parser.add_argument("--output-dir", default=None)
    parser.add_argument(
        "--camera-mount-pos", type=float, nargs=3, default=None,
        metavar=("X", "Y", "Z"),
        help="Required only for legacy buffers without camera_mount_pos metadata.",
    )
    parser.set_defaults(require_complete_rgb_history=False)
    parser.add_argument(
        "--require-complete-rgb-history", action="store_true",
        help="Legacy ablation: reject early windows instead of padding with frame 0.",
    )
    parser.add_argument(
        "--allow-incomplete-rgb-history", dest="require_complete_rgb_history",
        action="store_false", help=argparse.SUPPRESS,
    )
    parser.add_argument("--far-goal-distance", type=float, default=1.5)
    parser.add_argument("--min-far-mean-speed", type=float, default=0.4)
    parser.add_argument("--min-far-goal-progress", type=float, default=-0.25)
    parser.add_argument("--max-waypoint-speed", type=float, default=1.5)
    parser.add_argument(
        "--source-hz", type=float, default=None,
        help="Required only for legacy buffers without source_hz metadata.",
    )
    parser.add_argument(
        "--depth-max-range", type=float, default=None,
        help="Required only for legacy buffers without depth_max_range metadata.",
    )
    return parser.parse_args()


def source_file_metadata(path: Path) -> dict[str, Any]:
    """Capture immutable provenance information for a raw input buffer."""
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    stat = path.stat()
    return {
        "path": str(path),
        "size_bytes": int(stat.st_size),
        "mtime": float(stat.st_mtime),
        "sha256": digest.hexdigest(),
    }


def wrap_angle(value: np.ndarray) -> np.ndarray:
    """Wrap radians to ``[-pi, pi)`` without changing array shape."""
    return (value + np.pi) % (2.0 * np.pi) - np.pi


def world_to_camera_xy(
    world_points_xy: np.ndarray,
    world_camera_position_xy: np.ndarray,
    world_camera_yaw: float,
) -> np.ndarray:
    """Transform world XY points into camera forward/left coordinates."""
    delta_world = np.asarray(world_points_xy, dtype=np.float32) - np.asarray(
        world_camera_position_xy, dtype=np.float32
    )
    cosine, sine = np.cos(world_camera_yaw), np.sin(world_camera_yaw)
    rotation_world_to_camera = np.asarray(
        [[cosine, sine], [-sine, cosine]], dtype=np.float32
    )
    return delta_world @ rotation_world_to_camera.T


def camera_point_goal_target(
    world_camera_position_xy: np.ndarray,
    world_camera_yaw: float,
    world_goal_xy: np.ndarray,
) -> np.ndarray:
    """Return a clipped goal in the camera ROS forward/left frame."""
    camera_local_goal_xy = world_to_camera_xy(
        np.asarray(world_goal_xy)[None],
        world_camera_position_xy,
        world_camera_yaw,
    )[0]
    # Match NavDP_Agent.process_pointgoal: forward cannot be negative.
    camera_forward = np.clip(camera_local_goal_xy[0], 0.0, GOAL_LIMIT)
    camera_left = np.clip(camera_local_goal_xy[1], -GOAL_LIMIT, GOAL_LIMIT)
    return np.asarray([camera_forward, camera_left, 0.0], dtype=np.float32)


def camera_local_action_target(
    world_camera_position_xy: np.ndarray,
    world_camera_yaw: np.ndarray,
    start: int,
    terminal_index: int,
    terminal_xy: np.ndarray,
    terminal_yaw: float,
    terminal_transition_steps: int = 1,
    trajectory_stride: int = TRAJECTORY_STRIDE,
) -> np.ndarray:
    """Return camera-local increments with gradual terminal convergence."""
    requested_indices = start + np.arange(PREDICT_SIZE + 1) * trajectory_stride
    waypoint_indices = np.minimum(requested_indices, terminal_index)
    absolute_positions = world_camera_position_xy[waypoint_indices].copy()
    absolute_yaws = world_camera_yaw[waypoint_indices].copy()
    terminal_mask = requested_indices > terminal_index
    if np.any(terminal_mask):
        transition_steps = max(int(terminal_transition_steps), 1)
        transition_rank = np.cumsum(terminal_mask)[terminal_mask]
        transition_progress = np.clip(
            transition_rank / transition_steps, 0.0, 1.0
        ).astype(np.float32)
        source_position = world_camera_position_xy[terminal_index]
        target_position = np.asarray(terminal_xy, dtype=np.float32)
        absolute_positions[terminal_mask] = (
            source_position[None]
            + transition_progress[:, None] * (target_position - source_position)[None]
        )
        source_yaw = float(world_camera_yaw[terminal_index])
        yaw_delta = float(wrap_angle(np.asarray([terminal_yaw - source_yaw]))[0])
        absolute_yaws[terminal_mask] = source_yaw + transition_progress * yaw_delta
    camera_local_xy = world_to_camera_xy(
        absolute_positions[1:],
        world_camera_position_xy[start],
        float(world_camera_yaw[start]),
    )
    camera_local_cumulative_xy = np.concatenate(
        (np.zeros((1, 2), dtype=np.float32), camera_local_xy), axis=0
    )
    camera_local_xy_increments = np.diff(camera_local_cumulative_xy, axis=0)
    # Compute angular increments pairwise so crossing -pi/pi never creates a
    # spurious near-2pi target.
    camera_local_yaw_increments = wrap_angle(
        np.diff(np.concatenate((
            np.asarray([world_camera_yaw[start]], dtype=np.float32),
            absolute_yaws[1:],
        )))
    ).astype(np.float32)
    camera_local_increments = np.concatenate(
        (camera_local_xy_increments, camera_local_yaw_increments[:, None]), axis=1
    )
    return (camera_local_increments * ACTION_SCALE).astype(np.float32)


def terminal_statistics(point_goal: np.ndarray, actions: np.ndarray) -> dict[str, float]:
    """Return terminal-aware label statistics for one sample."""
    increments = np.asarray(actions, dtype=np.float32) / ACTION_SCALE
    norms = np.linalg.norm(increments, axis=1)
    return {
        "goal_distance": float(np.linalg.norm(point_goal[:2])),
        "trajectory_length": float(np.linalg.norm(increments[:, :2], axis=1).sum()),
        "nonzero_action_steps": float(np.count_nonzero(norms > 1.0e-5)),
        "tail_action_norm": float(np.linalg.norm(increments[-4:])),
    }


def terminal_step_from_actions(actions: np.ndarray, epsilon: float = 1.0e-5) -> int:
    """Return the first action in the contiguous zero tail, or 24 if absent."""
    norms = np.linalg.norm(np.asarray(actions, dtype=np.float32) / ACTION_SCALE, axis=1)
    terminal_step = len(norms)
    while terminal_step > 0 and norms[terminal_step - 1] <= epsilon:
        terminal_step -= 1
    return terminal_step


def effective_min_far_mean_speed(
    configured_minimum: float, nominal_speed: float | None,
) -> float:
    """Scale the motion-quality floor without rejecting designed slow tiers."""
    configured_minimum = float(configured_minimum)
    if nominal_speed is None:
        return configured_minimum
    return min(configured_minimum, 0.75 * float(nominal_speed))


def sample_quality_rejection(
    start: int,
    point_goal: np.ndarray,
    actions: np.ndarray,
    *,
    prediction_dt: float,
    require_complete_history: bool,
    far_goal_distance: float,
    min_far_mean_speed: float,
    min_far_goal_progress: float,
    max_waypoint_speed: float,
    raw_goal_forward: float,
    history_stride: int = HISTORY_STRIDE,
) -> str | None:
    """Return a conservative rejection reason for one SFT supervision window."""
    if require_complete_history and start < (MEMORY_SIZE - 1) * history_stride:
        return "incomplete_rgb_history"
    if raw_goal_forward < 0.0:
        return "goal_behind_camera"
    increments = np.asarray(actions, dtype=np.float32) / ACTION_SCALE
    if not np.isfinite(increments).all() or not np.isfinite(point_goal).all():
        return "nonfinite"
    step_speed = np.linalg.norm(increments[:, :2], axis=1) / prediction_dt
    if float(step_speed.max(initial=0.0)) > max_waypoint_speed:
        return "excessive_waypoint_speed"
    trajectory = np.cumsum(increments, axis=0)
    arc_length = float(np.linalg.norm(increments[:, :2], axis=1).sum())
    mean_speed = arc_length / (len(increments) * prediction_dt)
    goal_xy = np.asarray(point_goal[:2], dtype=np.float32)
    goal_distance = float(np.linalg.norm(goal_xy))
    final_goal_distance = float(np.linalg.norm(goal_xy - trajectory[-1, :2]))
    goal_progress = goal_distance - final_goal_distance
    if goal_distance > far_goal_distance:
        if mean_speed < min_far_mean_speed:
            return "low_far_goal_speed"
        if goal_progress < min_far_goal_progress:
            return "backward_far_goal_progress"
    return None


def _validate_episode(
    episode: dict[str, Any], episode_id: int, *, direct_camera: bool = False
) -> int:
    required = ("rgb", "depth") if direct_camera else ("rgb", "depth", "world")
    missing = [key for key in required if episode.get(key) is None]
    if missing:
        raise ValueError(f"Episode {episode_id} is missing {missing}")
    rgb, depth = episode["rgb"], episode["depth"]
    if rgb.ndim != 4 or tuple(rgb.shape[1:]) != (3, IMAGE_SIZE, IMAGE_SIZE):
        raise ValueError(
            f"Episode {episode_id} RGB must be [T,3,{IMAGE_SIZE},{IMAGE_SIZE}], "
            f"got {tuple(rgb.shape)}"
        )
    if rgb.dtype != torch.uint8:
        raise ValueError(f"Episode {episode_id} RGB must be uint8, got {rgb.dtype}")
    if depth.ndim != 3 or tuple(depth.shape[1:]) != (IMAGE_SIZE, IMAGE_SIZE):
        raise ValueError(
            f"Episode {episode_id} depth must be [T,{IMAGE_SIZE},{IMAGE_SIZE}], "
            f"got {tuple(depth.shape)}"
        )
    if not depth.is_floating_point():
        raise ValueError(
            f"Episode {episode_id} normalized depth must be floating point, got {depth.dtype}"
        )
    if depth.numel() and (depth.min().item() < 0.0 or depth.max().item() > 1.0):
        raise ValueError(f"Episode {episode_id} normalized depth must be in [0,1]")
    length = len(rgb)
    if direct_camera:
        fields = {
            "depth": len(depth),
            "world_camera_position_xy": len(episode.get("world_camera_position_xy", [])),
            "world_camera_yaw": len(episode.get("world_camera_yaw", [])),
        }
        if episode.get("planned_goal_xy") is None:
            raise ValueError(f"Episode {episode_id} is missing planned_goal_xy")
    else:
        world = episode["world"]
        fields = {
            "depth": len(depth),
            "robot_xy": len(world.get("robot_xy", [])),
            "yaw": len(world.get("yaw", [])),
            "goal_xy": len(world.get("goal_xy", [])),
        }
    if any(value != length for value in fields.values()):
        raise ValueError(f"Episode {episode_id} has inconsistent lengths: rgb={length}, {fields}")
    return length


def build_dataset(
    raw: dict[str, Any],
    camera_mount_pos: list[float] | None = None,
    source_hz: float | None = None,
    depth_max_range: float | None = None,
    require_complete_history: bool = False,
    far_goal_distance: float = 1.5,
    min_far_mean_speed: float = 0.4,
    min_far_goal_progress: float = -0.25,
    max_waypoint_speed: float = 1.5,
) -> dict[str, Any]:
    """Convert CrowdSim episodes while storing each camera frame only once."""
    raw_meta = raw.get("meta", raw.get("metadata", {}))
    raw_episodes = raw["episodes"]
    if not raw_episodes:
        raise ValueError("Raw buffer contains no episodes")

    def uniform_camera_value(key: str, expected, *, tolerance: float = 1.0e-6):
        values = [episode.get(key) for episode in raw_episodes]
        if any(value is None for value in values):
            raise ValueError(
                f"Raw buffer lacks {key}; rerender it with a versioned camera profile"
            )
        mismatched = [
            value for value in values
            if (
                not math.isclose(float(value), float(expected), rel_tol=0.0, abs_tol=tolerance)
                if isinstance(expected, (int, float))
                else str(value) != str(expected)
            )
        ]
        if mismatched:
            raise ValueError(
                f"Raw buffer camera profile mismatch for {key}: "
                f"expected {expected!r}, got {mismatched[0]!r}"
            )
        return expected

    camera_profile_id = uniform_camera_value(
        "camera_profile_id", CAMERA_PROFILE_ID
    )
    camera_world_height_m = uniform_camera_value(
        "camera_height_m", CAMERA_WORLD_HEIGHT_M
    )
    camera_pitch_degrees = uniform_camera_value(
        "camera_pitch_degrees", CAMERA_PITCH_DEGREES
    )
    camera_horizontal_fov_degrees = uniform_camera_value(
        "horizontal_fov_degrees", HORIZONTAL_FOV_DEGREES
    )
    direct_camera = "world_camera_position_xy" in raw_episodes[0]
    source_value = source_hz if source_hz is not None else raw_meta.get("source_hz")
    if source_value is None:
        raise ValueError(
            "Raw buffer lacks source_hz; rebuild collection or pass --source-hz."
        )
    source_hz = float(source_value)
    trajectory_stride = int(raw_meta.get(
        "trajectory_stride",
        raw_meta.get("camera_local_action_stride", 1 if direct_camera else TRAJECTORY_STRIDE),
    ))
    history_stride = int(raw_meta.get(
        "history_stride",
        2 if direct_camera else HISTORY_STRIDE,
    ))
    prediction_dt = trajectory_stride / source_hz
    history_dt = history_stride / source_hz
    expected_dt = TRAJECTORY_STRIDE / SOURCE_HZ
    expected_history_dt = HISTORY_STRIDE / SOURCE_HZ
    if not np.isclose(prediction_dt, expected_dt, rtol=0.0, atol=1e-6):
        raise ValueError(
            f"NavDP/FLUX require {expected_dt:.3f}s action spacing, got "
            f"{trajectory_stride}/{source_hz}={prediction_dt:.3f}s"
        )
    if not np.isclose(history_dt, expected_history_dt, rtol=0.0, atol=1e-6):
        raise ValueError(
            f"NavDP/FLUX require {expected_history_dt:.3f}s RGB history spacing, got "
            f"{history_stride}/{source_hz}={history_dt:.3f}s"
        )
    if float(far_goal_distance) <= 0.0:
        raise ValueError("far_goal_distance must be positive")
    if float(min_far_mean_speed) < 0.0:
        raise ValueError("min_far_mean_speed cannot be negative")
    if float(max_waypoint_speed) <= 0.0:
        raise ValueError("max_waypoint_speed must be positive")
    depth_value = (
        depth_max_range
        if depth_max_range is not None
        else raw_meta.get("depth_max_range", raw_meta.get("depth_max_range_m"))
    )
    if depth_value is None:
        raise ValueError(
            "Raw buffer lacks depth_max_range; rebuild collection or pass "
            "--depth-max-range."
        )
    depth_range = float(depth_value)
    pedestrian_fov_degrees = float(raw_meta.get(
        "horizontal_fov_degrees",
        raw_meta.get("camera_horizontal_fov_deg", 69.0),
    ))
    pedestrian_max_distance_m = float(raw_meta.get(
        "pedestrian_visibility_max_distance_m", 10.0
    ))
    if abs(depth_range - 5.0) > 1e-6:
        raise ValueError(
            f"NavDP/FLUX require a 5 m normalized depth sensor, got {depth_range} m"
        )
    mount = (
        camera_mount_pos
        if camera_mount_pos is not None
        else raw_meta.get("camera_mount_pos", [0.0, 0.0, 0.0] if direct_camera else None)
    )
    if mount is None:
        raise ValueError(
            "Raw buffer lacks camera_mount_pos; rebuild collection or pass "
            "--camera-mount-pos X Y Z explicitly."
        )
    mount = np.asarray(mount, dtype=np.float32)
    if mount.shape != (3,):
        raise ValueError("camera_mount_pos must contain exactly three values")
    convention = str(raw_meta.get("camera_convention", "ros")).lower()
    if convention != "ros":
        raise ValueError(f"NavDP/FLUX require a ROS camera convention, got {convention!r}")
    episodes: list[dict[str, torch.Tensor]] = []
    sample_index: list[tuple[int, int]] = []
    camera_point_goals: list[np.ndarray] = []
    camera_local_actions: list[np.ndarray] = []
    quality_counts: Counter[str] = Counter()
    terminal_metrics: list[dict[str, float]] = []
    terminal_steps: list[int] = []
    speed_ids: list[int] = []
    group_ids: list[tuple[int, int]] = []
    speed_values = np.asarray([1.0 / 3.0, 2.0 / 3.0, 1.0], dtype=np.float32)
    nominal_speed = raw_meta.get("camera_speed_mps", 1.0 if not direct_camera else None)
    if nominal_speed is None and direct_camera:
        observed_speeds = []
        for episode in raw_episodes[: min(20, len(raw_episodes))]:
            positions = np.asarray(episode["world_camera_position_xy"], dtype=np.float32)
            distances = np.linalg.norm(np.diff(positions, axis=0), axis=1)
            observed_speeds.extend((distances[distances > 1e-5] * source_hz).tolist())
        if not observed_speeds:
            raise ValueError("Cannot infer nominal offline speed from stationary episodes")
        nominal_speed = float(np.median(observed_speeds))
    speed_id = -1 if nominal_speed is None else int(
        np.abs(speed_values - float(nominal_speed)).argmin()
    )
    if nominal_speed is not None and not np.isclose(
        float(nominal_speed), float(speed_values[speed_id]), rtol=0.02, atol=0.01
    ):
        raise ValueError(
            f"Nominal speed {nominal_speed:.4f}m/s is not one of {speed_values.tolist()}"
        )
    nominal_horizon = (
        float(nominal_speed) * PREDICT_SIZE * prediction_dt
        if nominal_speed is not None else float("nan")
    )
    effective_min_speed = effective_min_far_mean_speed(
        min_far_mean_speed, nominal_speed
    )
    for raw_episode_id, episode in enumerate(
        tqdm(raw_episodes, desc="[NavDP Build] episodes", unit="episode")
    ):
        length = _validate_episode(
            episode, raw_episode_id, direct_camera=direct_camera
        )
        if direct_camera:
            world_camera_position_xy = np.asarray(
                episode["world_camera_position_xy"], dtype=np.float32
            )
            world_camera_yaw = np.asarray(
                episode["world_camera_yaw"], dtype=np.float32
            )
            final_goal_xy = np.asarray(episode["planned_goal_xy"], dtype=np.float32)
        else:
            world = episode["world"]
            world_robot_xy = np.asarray(world["robot_xy"], dtype=np.float32)
            world_camera_yaw = np.asarray(world["yaw"], dtype=np.float32)
            world_goal_xy = np.asarray(world["goal_xy"], dtype=np.float32)
            final_goal_xy = world_goal_xy[-1]
            world_camera_position_xy = world_robot_xy + np.stack(
                (
                    np.cos(world_camera_yaw) * mount[0]
                    - np.sin(world_camera_yaw) * mount[1],
                    np.sin(world_camera_yaw) * mount[0]
                    + np.cos(world_camera_yaw) * mount[1],
                ),
                axis=-1,
            )
        terminal_index = int(np.argmin(
            np.linalg.norm(world_camera_position_xy - final_goal_xy, axis=1)
        ))
        terminal_yaw = float(world_camera_yaw[terminal_index])
        max_start = min(length - 1, terminal_index)
        terminal_distance = float(np.linalg.norm(
            final_goal_xy - world_camera_position_xy[terminal_index]
        ))
        max_terminal_step = max_waypoint_speed * prediction_dt
        terminal_transition_steps = max(
            1, int(np.ceil(terminal_distance / max_terminal_step))
        )
        output_episode_id = len(episodes)
        compact_episode = {
            "rgb": episode["rgb"].cpu(),
            "depth": episode["depth"].cpu(),
        }
        if "static_people_xy" in episode:
            if "people_xy" in episode or "people_id" in episode:
                raise ValueError(
                    f"episode {raw_episode_id} mixes static and dynamic "
                    "pedestrian labels"
                )
            static_people_xy = episode["static_people_xy"].cpu().float()
            if static_people_xy.ndim != 2 or static_people_xy.shape[1] != 2:
                raise ValueError(
                    f"episode {raw_episode_id} static_people_xy must be [P,2]"
                )
            episode = {
                **episode,
                "people_xy": static_people_xy[None].expand(
                    length, -1, -1
                ),
                "people_id": torch.arange(
                    len(static_people_xy), dtype=torch.long
                ),
            }
        pedestrian_keys = ("people_xy", "people_id")
        present_pedestrian_keys = [
            key for key in pedestrian_keys if key in episode
        ]
        if present_pedestrian_keys and len(present_pedestrian_keys) != len(
            pedestrian_keys
        ):
            missing = sorted(
                set(pedestrian_keys).difference(present_pedestrian_keys)
            )
            raise ValueError(
                f"episode {raw_episode_id} has incomplete pedestrian labels; "
                f"missing {missing}"
            )
        if len(present_pedestrian_keys) == len(pedestrian_keys):
            people_xy = episode["people_xy"].cpu().float()
            people_id = episode["people_id"].cpu().long()
            camera_xy = episode["world_camera_position_xy"].cpu().float()
            camera_yaw = episode["world_camera_yaw"].cpu().float()
            if people_id.ndim != 1 or people_id.unique().numel() != people_id.numel():
                raise ValueError(
                    f"episode {raw_episode_id} people_id must be unique [P]"
                )
            if people_xy.ndim != 3 or people_xy.shape[1:] != (len(people_id), 2):
                raise ValueError(
                    f"episode {raw_episode_id} people_xy must be [T,P,2]"
                )
            frame_count = len(people_xy)
            if camera_xy.shape != (frame_count, 2) or camera_yaw.shape != (frame_count,):
                raise ValueError(
                    f"episode {raw_episode_id} camera pose must share people clock"
                )
            relative = people_xy - camera_xy[:, None]
            cosine = torch.cos(camera_yaw)[:, None]
            sine = torch.sin(camera_yaw)[:, None]
            forward = cosine * relative[..., 0] + sine * relative[..., 1]
            lateral = -sine * relative[..., 0] + cosine * relative[..., 1]
            bearing = torch.abs(torch.atan2(lateral, forward))
            visible = (
                torch.isfinite(relative).all(-1)
                & (forward > 0.0)
                & (bearing <= math.radians(pedestrian_fov_degrees * 0.5))
                & (torch.linalg.vector_norm(relative, dim=-1)
                   <= pedestrian_max_distance_m)
            )
            compact_episode.update({
                "people_xy": people_xy,
                "people_id": people_id,
                "world_camera_position_xy": camera_xy,
                "world_camera_yaw": camera_yaw,
                "people_visible": visible,
            })
        episodes.append(compact_episode)
        for start in tqdm(
            range(max_start + 1),
            desc=f"episode {raw_episode_id} windows",
            unit="sample",
            leave=False,
        ):
            raw_camera_goal_xy = world_to_camera_xy(
                final_goal_xy[None],
                world_camera_position_xy[start],
                float(world_camera_yaw[start]),
            )[0]
            point_goal = camera_point_goal_target(
                world_camera_position_xy[start],
                float(world_camera_yaw[start]),
                final_goal_xy,
            )
            actions = camera_local_action_target(
                world_camera_position_xy, world_camera_yaw, start,
                terminal_index, final_goal_xy, terminal_yaw,
                terminal_transition_steps,
                trajectory_stride=trajectory_stride,
            )
            rejection = sample_quality_rejection(
                start,
                point_goal,
                actions,
                prediction_dt=prediction_dt,
                require_complete_history=require_complete_history,
                far_goal_distance=float(far_goal_distance),
                min_far_mean_speed=effective_min_speed,
                min_far_goal_progress=float(min_far_goal_progress),
                max_waypoint_speed=float(max_waypoint_speed),
                raw_goal_forward=float(raw_camera_goal_xy[0]),
                history_stride=history_stride,
            )
            quality_counts[rejection or "accepted"] += 1
            if rejection is not None:
                continue
            sample_index.append((output_episode_id, start))
            camera_point_goals.append(point_goal)
            camera_local_actions.append(actions)
            terminal_metrics.append(terminal_statistics(point_goal, actions))
            terminal_steps.append(terminal_step_from_actions(actions))
            speed_ids.append(speed_id)
            group_ids.append((
                int(episode.get("layout_id", -1)),
                int(episode.get("pair_id", raw_episode_id)),
            ))

    if not sample_index:
        raise ValueError("No episode is long enough for the requested NavDP horizon")
    terminal_summary = {
        key: {
            "mean": float(np.mean([item[key] for item in terminal_metrics])),
            "p50": float(np.percentile([item[key] for item in terminal_metrics], 50)),
            "p95": float(np.percentile([item[key] for item in terminal_metrics], 95)),
        }
        for key in ("goal_distance", "trajectory_length", "nonzero_action_steps", "tail_action_norm")
    }
    return {
        "metadata": {
            "schema": "crowdsim_navdp_flux_v2_camera_frame",
            "source_hz": source_hz,
            "rgb_history_frames": MEMORY_SIZE,
            "rgb_history_stride": history_stride,
            "rgb_history_interval_s": history_dt,
            "rgb_history_span_s": (MEMORY_SIZE - 1) * history_dt,
            "rgb_history_padding": "repeat_first",
            "camera_local_action_steps": PREDICT_SIZE,
            "camera_local_action_stride": trajectory_stride,
            "action_scale": ACTION_SCALE,
            "depth_max_range_m": depth_range,
            "camera_profile_id": camera_profile_id,
            "camera_world_height_m": camera_world_height_m,
            "camera_pitch_degrees": camera_pitch_degrees,
            "camera_horizontal_fov_degrees": camera_horizontal_fov_degrees,
            "pedestrian_supervision_schema": "visible_future_xy_v1",
            "pedestrian_query_count": 4,
            "pedestrian_future_steps": 24,
            "pedestrian_visibility_fov_degrees": pedestrian_fov_degrees,
            "pedestrian_visibility_max_distance_m": pedestrian_max_distance_m,
            "camera_local_actions_frame": "camera_ros_forward_left_yaw_increment",
            "camera_point_goal_frame": "camera_ros_forward_left",
            "camera_local_trajectory_origin_included": False,
            "camera_local_trajectory_prediction_dt": (
                prediction_dt
            ),
            "camera_mount_pos": mount.tolist(),
            "camera_convention": "ros",
            "source": "physics_free_offline_camera" if direct_camera else "crowdsim_ppo",
            "speed_values_mps": speed_values.tolist(),
            "rgb_storage": "uint8_rgb_chw",
            "depth_storage": "normalized_sensor_range",
            "terminal_supervision": {
                "endpoint_repeat": True,
                "delta_zero_tail": True,
                "stats": terminal_summary,
            },
            "sft_quality_guard": {
                "require_complete_history": bool(require_complete_history),
                "far_goal_distance_m": float(far_goal_distance),
                "configured_min_far_mean_speed_mps": float(min_far_mean_speed),
                "min_far_mean_speed_mps": effective_min_speed,
                "min_far_goal_progress_m": float(min_far_goal_progress),
                "max_waypoint_speed_mps": float(max_waypoint_speed),
                "counts": dict(quality_counts),
            },
        },
        "episodes": episodes,
        "sample_index": torch.as_tensor(sample_index, dtype=torch.long),
        "camera_point_goal": torch.from_numpy(np.stack(camera_point_goals)),
        "camera_local_actions": torch.from_numpy(np.stack(camera_local_actions)),
        "terminal_stats": torch.from_numpy(np.asarray([
            [item[key] for key in ("goal_distance", "trajectory_length", "nonzero_action_steps", "tail_action_norm")]
            for item in terminal_metrics
        ], dtype=np.float32)),
        "terminal_step": torch.as_tensor(terminal_steps, dtype=torch.long),
        "terminal_mask": torch.as_tensor(
            [step < PREDICT_SIZE for step in terminal_steps], dtype=torch.bool
        ),
        "trajectory_speed_id": torch.as_tensor(speed_ids, dtype=torch.long),
        "sample_group_id": torch.as_tensor(group_ids, dtype=torch.long),
        "nominal_speed_mps": torch.full(
            (len(speed_ids),), float(nominal_speed or float("nan")), dtype=torch.float32
        ),
        "nominal_horizon_m": torch.full(
            (len(speed_ids),), nominal_horizon, dtype=torch.float32
        ),
    }


def merge_datasets(datasets: list[dict[str, Any]], sources: list[str]) -> dict[str, Any]:
    """Merge independently built datasets while preserving episode ownership."""
    if not datasets or len(datasets) != len(sources):
        raise ValueError("datasets and sources must be non-empty and aligned")
    contract_exceptions = {"sft_quality_guard", "terminal_supervision", "sources"}
    reference = datasets[0]["metadata"]
    for source, dataset in zip(sources[1:], datasets[1:]):
        mismatches = {
            key: (reference.get(key), dataset["metadata"].get(key))
            for key in set(reference) | set(dataset["metadata"])
            if key not in contract_exceptions
            and reference.get(key) != dataset["metadata"].get(key)
        }
        if mismatches:
            raise ValueError(f"Dataset contract mismatch for {source}: {mismatches}")

    merged_episodes: list[dict[str, torch.Tensor]] = []
    indices, goals, actions, terminal_stats, terminal_steps, terminal_masks = [], [], [], [], [], []
    speed_ids, group_ids = [], []
    nominal_speeds, nominal_horizons = [], []
    source_metadata = []
    quality_counts: Counter[str] = Counter()
    for source, dataset in zip(sources, datasets):
        episode_offset = len(merged_episodes)
        index = dataset["sample_index"].clone()
        index[:, 0] += episode_offset
        merged_episodes.extend(dataset["episodes"])
        indices.append(index)
        goals.append(dataset["camera_point_goal"])
        actions.append(dataset["camera_local_actions"])
        terminal_stats.append(dataset["terminal_stats"])
        terminal_steps.append(dataset["terminal_step"])
        terminal_masks.append(dataset["terminal_mask"])
        speed_ids.append(dataset["trajectory_speed_id"])
        group_ids.append(dataset["sample_group_id"])
        nominal_speeds.append(dataset["nominal_speed_mps"])
        nominal_horizons.append(dataset["nominal_horizon_m"])
        guard = dataset["metadata"]["sft_quality_guard"]
        quality_counts.update(guard["counts"])
        source_metadata.append({
            "path": str(source),
            "episodes": len(dataset["episodes"]),
            "samples": len(index),
            "quality_counts": dict(guard["counts"]),
        })

    metadata = dict(reference)
    merged_stats = torch.cat(terminal_stats).numpy()
    stat_names = ("goal_distance", "trajectory_length", "nonzero_action_steps", "tail_action_norm")
    metadata["terminal_supervision"] = {
        "endpoint_repeat": True,
        "delta_zero_tail": True,
        "stats": {
            key: {
                "mean": float(merged_stats[:, col].mean()),
                "p50": float(np.percentile(merged_stats[:, col], 50)),
                "p95": float(np.percentile(merged_stats[:, col], 95)),
            }
            for col, key in enumerate(stat_names)
        },
    }
    metadata["sft_quality_guard"] = dict(reference["sft_quality_guard"])
    metadata["sft_quality_guard"]["counts"] = dict(quality_counts)
    metadata["sources"] = source_metadata
    return {
        "metadata": metadata,
        "episodes": merged_episodes,
        "sample_index": torch.cat(indices),
        "camera_point_goal": torch.cat(goals),
        "camera_local_actions": torch.cat(actions),
        "terminal_stats": torch.cat(terminal_stats),
        "terminal_step": torch.cat(terminal_steps),
        "terminal_mask": torch.cat(terminal_masks),
        "trajectory_speed_id": torch.cat(speed_ids),
        "sample_group_id": torch.cat(group_ids),
        "nominal_speed_mps": torch.cat(nominal_speeds),
        "nominal_horizon_m": torch.cat(nominal_horizons),
    }


def main() -> None:
    args = parse_args()
    inputs = args.input if args.input is not None else args.raw_buffer
    if not inputs:
        raise SystemExit("one of --input or --raw-buffer is required")
    input_paths = [Path(value).expanduser().resolve() for value in inputs]
    offline_directory = (
        args.input_format == "offline-shards"
        or (args.input_format == "auto" and len(input_paths) == 1 and input_paths[0].is_dir())
    )
    if offline_directory:
        if len(input_paths) != 1 or not input_paths[0].is_dir():
            raise ValueError("offline-shards input must be exactly one directory")
        raw_paths = sorted(input_paths[0].glob("navdp_raw_offline_*.pt"))
        if not raw_paths:
            # Backward compatibility: old shards contain both rendered episodes
            # and obsolete precomputed labels.  The latter are ignored.
            raw_paths = sorted(input_paths[0].glob("navdp_offline_*.pt"))
        episode_dir = input_paths[0] / "episodes"
        if not raw_paths and episode_dir.is_dir():
            episode_files = sorted(episode_dir.glob("episode_*_mode_*.pt"))
            manifest_path = episode_dir / "render_manifest.json"
            if not episode_files or not manifest_path.exists():
                raise FileNotFoundError(f"No complete episode files under {episode_dir}")
            manifest = json.loads(manifest_path.read_text())
            meta = dict(manifest.get("meta", {}))
            output_dir = Path(args.output_dir) if args.output_dir else input_paths[0].with_name(
                input_paths[0].name + "_terminal"
            )
            output_dir.mkdir(parents=True, exist_ok=True)
            for shard_id, episode_path in enumerate(episode_files):
                payload = torch.load(str(episode_path), map_location="cpu", weights_only=False)
                raw = {"meta": meta, "episodes": [payload["episode"]]}
                dataset = build_dataset(
                    raw,
                    camera_mount_pos=args.camera_mount_pos,
                    source_hz=args.source_hz,
                    depth_max_range=args.depth_max_range,
                    require_complete_history=args.require_complete_rgb_history,
                    far_goal_distance=args.far_goal_distance,
                    min_far_mean_speed=args.min_far_mean_speed,
                    min_far_goal_progress=args.min_far_goal_progress,
                    max_waypoint_speed=args.max_waypoint_speed,
                )
                output_path = output_dir / f"navdp_offline_{shard_id:06d}.pt"
                torch.save(dataset, output_path)
            print(f"[NavDP Build] Saved {len(episode_files):,} episode shards from {episode_dir}")
            return
        if not raw_paths:
            raise FileNotFoundError(f"No offline shards under {input_paths[0]}")
        output_dir = Path(args.output_dir) if args.output_dir else input_paths[0].with_name(
            input_paths[0].name + "_terminal"
        )
        output_dir.mkdir(parents=True, exist_ok=True)
        for shard_id, raw_path in enumerate(raw_paths):
            print(f"[NavDP Build] Loading offline shard {raw_path}")
            raw = torch.load(str(raw_path), map_location="cpu", weights_only=False, mmap=True)
            dataset = build_dataset(
                raw,
                camera_mount_pos=args.camera_mount_pos,
                source_hz=args.source_hz,
                depth_max_range=args.depth_max_range,
                require_complete_history=args.require_complete_rgb_history,
                far_goal_distance=args.far_goal_distance,
                min_far_mean_speed=args.min_far_mean_speed,
                min_far_goal_progress=args.min_far_goal_progress,
                max_waypoint_speed=args.max_waypoint_speed,
            )
            dataset["metadata"]["provenance"] = {
                "builder": "CrowdSim/navdp/build_navdp_dataset.py",
                "source": source_file_metadata(raw_path),
                "source_format": "offline_rendered_shard",
            }
            output_path = output_dir / f"navdp_offline_{shard_id:06d}.pt"
            torch.save(dataset, output_path)
            print(
                f"[NavDP Build] Saved {output_path} "
                f"episodes={len(dataset['episodes']):,} "
                f"samples={len(dataset['sample_index']):,}"
            )
        return

    raw_paths = input_paths
    datasets = []
    source_metadata = []
    for raw_path in raw_paths:
        print(f"[NavDP Build] Loading {raw_path}")
        source_metadata.append(source_file_metadata(raw_path))
        raw = torch.load(raw_path, map_location="cpu", weights_only=False)
        datasets.append(build_dataset(
            raw,
            camera_mount_pos=args.camera_mount_pos,
            source_hz=args.source_hz,
            depth_max_range=args.depth_max_range,
            require_complete_history=args.require_complete_rgb_history,
            far_goal_distance=args.far_goal_distance,
            min_far_mean_speed=args.min_far_mean_speed,
            min_far_goal_progress=args.min_far_goal_progress,
            max_waypoint_speed=args.max_waypoint_speed,
        ))
    dataset = (
        datasets[0] if len(datasets) == 1
        else merge_datasets(datasets, [str(path) for path in raw_paths])
    )
    dataset["metadata"]["provenance"] = {
        "builder": "CrowdSim/navdp/build_navdp_dataset.py",
        "source_count": len(source_metadata),
        "sources": source_metadata,
    }
    output_dir = Path(args.output_dir) if args.output_dir else raw_paths[0].parent
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = output_dir / f"navdp_dataset_{timestamp}.pt"
    torch.save(dataset, output_path)
    print(
        f"[NavDP Build] Saved {output_path} ({output_path.stat().st_size / 1e9:.2f} GB)\n"
        f"  episodes={len(dataset['episodes']):,} samples={len(dataset['sample_index']):,} "
        f"trajectory={PREDICT_SIZE}x{TRAJECTORY_STRIDE / SOURCE_HZ:.3f}s "
        f"history={MEMORY_SIZE} frames"
    )
    stats = dataset["terminal_stats"].numpy()
    print(
        "  terminal: goal_distance mean=%.3fm p50=%.3fm; "
        "trajectory_length mean=%.3fm; nonzero_action_steps mean=%.1f; "
        "tail_action_norm mean=%.5f"
        % (stats[:, 0].mean(), np.percentile(stats[:, 0], 50),
           stats[:, 1].mean(), stats[:, 2].mean(), stats[:, 3].mean())
    )


if __name__ == "__main__":
    main()
