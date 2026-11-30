"""Small, algorithm-independent contract for FLUX runtime messages."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np


ASYNC_PROTOCOL_VERSION = 2


def matching_episode_mask(
    source_episode_id: Any,
    current_episode_id: Any,
) -> np.ndarray:
    """Return robots for which an action still belongs to the active episode."""
    source = np.asarray(source_episode_id, dtype=np.int64)
    current = np.asarray(current_episode_id, dtype=np.int64)
    if source.ndim != 1 or current.shape != source.shape:
        raise ValueError(
            f"Episode ID vectors must share shape [R], got "
            f"{source.shape}/{current.shape}"
        )
    return source == current


def apply_episode_scoped_action(
    current_action: Any,
    incoming_action: Any,
    source_episode_id: Any,
    current_episode_id: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """Update only robot rows that still belong to the source episodes."""
    current = np.asarray(current_action, dtype=np.float32)
    incoming = np.asarray(incoming_action, dtype=np.float32)
    if current.ndim != 2 or current.shape[1] != 2 or incoming.shape != current.shape:
        raise ValueError(
            f"Action arrays must share shape [R,2], got "
            f"{current.shape}/{incoming.shape}"
        )
    mask = matching_episode_mask(source_episode_id, current_episode_id)
    updated = current.copy()
    updated[mask] = incoming[mask]
    return updated, mask


def clear_reset_robot_rows(values: Any, reset_mask: Any) -> np.ndarray:
    """Zero reset robot rows while preserving every unaffected robot row."""
    array = np.asarray(values)
    mask = np.asarray(reset_mask, dtype=bool)
    if array.ndim < 1 or mask.shape != (array.shape[0],):
        raise ValueError(
            f"reset_mask must match the first dimension, got "
            f"{mask.shape}/{array.shape}"
        )
    cleared = array.copy()
    cleared[mask] = 0
    return cleared


def require_message(
    message: Mapping[str, Any],
    message_type: str,
    *required_fields: str,
) -> None:
    """Fail early when two runtime processes disagree on their contract."""
    if message.get("type") != message_type:
        raise ValueError(
            f"Expected {message_type!r} message, got {message.get('type')!r}"
        )
    if int(message.get("protocol_version", -1)) != ASYNC_PROTOCOL_VERSION:
        raise ValueError(
            "Incompatible FLUX async protocol version: "
            f"{message.get('protocol_version')!r}"
        )
    missing = [field for field in required_fields if field not in message]
    if missing:
        raise ValueError(f"{message_type!r} message missing fields: {missing}")


def validate_collection_observation(message: Mapping[str, Any]) -> None:
    """Validate the stable state consumed by non-FLUX policy clients."""
    validate_observation(message)
    require_message(
        message,
        "observation",
        "num_robots",
        "state_id",
        "episode_generation",
        "episode_id",
        "robot_obs",
        "robot_velocity",
        "neighbors",
        "neighbor_mask",
    )
    robots = int(message["num_robots"])
    if robots <= 0:
        raise ValueError("Observation num_robots must be positive")
    expected_shapes = {
        "robot_obs": (robots, 5),
    }
    for field, expected_shape in expected_shapes.items():
        values = np.asarray(message[field])
        if values.shape != expected_shape:
            raise ValueError(
                f"Invalid {field} shape: {values.shape}; expected {expected_shape}"
            )
        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite values in observation field {field}")
    neighbors = np.asarray(message["neighbors"])
    neighbor_mask = np.asarray(message["neighbor_mask"])
    if neighbors.ndim != 3 or neighbors.shape[0] != robots or neighbors.shape[2] != 5:
        raise ValueError(f"Invalid neighbors shape: {neighbors.shape}")
    if neighbor_mask.shape != neighbors.shape[:2]:
        raise ValueError(f"Invalid neighbor_mask shape: {neighbor_mask.shape}")
    if neighbor_mask.dtype != np.bool_:
        raise ValueError("neighbor_mask must be boolean")


def validate_observation(message: Mapping[str, Any]) -> None:
    """Validate the algorithm-independent environment observation."""
    require_message(
        message,
        "observation",
        "sequence_id", "state_id", "timestamp", "num_robots",
        "episode_generation", "episode_id", "simulation_step",
        "simulation_time", "camera_point_goal",
        "world_camera_position_xy", "world_camera_yaw",
        "robot_velocity", "robot_xy", "robot_yaw", "goal_xy",
        "humanoid_xy", "humanoid_velocity", "done", "reached",
        "collision",
    )
    robots = int(message["num_robots"])
    if robots <= 0:
        raise ValueError("Observation num_robots must be positive")
    if int(message["sequence_id"]) < 0 or int(message["state_id"]) < 0:
        raise ValueError("Observation sequence/state IDs must be nonnegative")
    if not np.isfinite(float(message["timestamp"])):
        raise ValueError("Observation timestamp must be finite")
    expected_shapes = {
        "episode_id": (robots,),
        "camera_point_goal": (robots, 3),
        "world_camera_position_xy": (robots, 2),
        "world_camera_yaw": (robots,),
        "robot_velocity": (robots, 2),
        "robot_xy": (robots, 2),
        "robot_yaw": (robots,),
        "goal_xy": (robots, 2),
        "done": (robots,),
        "reached": (robots,),
        "collision": (robots,),
    }
    for field, expected_shape in expected_shapes.items():
        values = np.asarray(message[field])
        if values.shape != expected_shape or not np.isfinite(values).all():
            raise ValueError(
                f"Invalid {field} shape/value: {values.shape}; "
                f"expected {expected_shape}"
            )
    humanoid_xy = np.asarray(message["humanoid_xy"])
    humanoid_velocity = np.asarray(message["humanoid_velocity"])
    if (
        humanoid_xy.ndim != 2
        or humanoid_xy.shape[-1] != 2
        or humanoid_velocity.shape != humanoid_xy.shape
        or not np.isfinite(humanoid_xy).all()
        or not np.isfinite(humanoid_velocity).all()
    ):
        raise ValueError(
            "Invalid humanoid state shapes: "
            f"{humanoid_xy.shape}/{humanoid_velocity.shape}"
        )
    optional_shapes = {
        "camera_rgb": (4, robots),
        "camera_depth": (3, robots),
        "camera_rgb_history": (5, robots),
        "map_patch": (3, robots),
    }
    for field, (dimensions, first_dimension) in optional_shapes.items():
        value = message.get(field)
        if value is None:
            continue
        array = np.asarray(value)
        if array.ndim != dimensions or array.shape[0] != first_dimension:
            raise ValueError(f"Invalid {field} shape: {array.shape}")


def validate_action(message: Mapping[str, Any], num_robots: int) -> None:
    require_message(
        message,
        "action",
        "episode_generation",
        "episode_id",
        "source_sequence_id",
        "state_id",
        "timestamp",
        "policy_version",
        "planning_id",
        "action",
    )
    episode_id = np.asarray(message["episode_id"])
    if episode_id.shape != (int(num_robots),):
        raise ValueError(f"Invalid action episode_id shape: {episode_id.shape}")
    values = np.asarray(message["action"], dtype=np.float32)
    if values.shape != (int(num_robots), 2) or not np.isfinite(values).all():
        raise ValueError(f"Invalid action shape/value: {values.shape}")


__all__ = [
    "ASYNC_PROTOCOL_VERSION",
    "apply_episode_scoped_action",
    "clear_reset_robot_rows",
    "matching_episode_mask",
    "require_message",
    "validate_action",
    "validate_collection_observation",
    "validate_observation",
]
