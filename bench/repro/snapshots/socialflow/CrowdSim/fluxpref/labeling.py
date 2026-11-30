"""Pedestrian-collision teacher for FLUX trajectory preferences."""

from __future__ import annotations

import random

import numpy as np
import torch

from CrowdSim.flux.rewards.teacher_reward import score_pedestrian_proximity_numpy


TEACHER_SCHEMA = "crowdsim_flux_pedestrian_proximity_teacher_v3"
COMPONENT_NAMES = ("world_pedestrian_min_distance",)
REQUIRES_GEOMETRY_RELABEL = False
LABEL_CONFIG_KEYS = (
    "pedestrian_safety_distance",
    "pedestrian_risk_weight",
    "min_pedestrian_distance_difference",
    "min_score_margin",
    "max_pairs_per_observation",
)


def validate_label_config(label_config: dict) -> None:
    missing = [key for key in LABEL_CONFIG_KEYS if key not in label_config]
    if missing:
        raise ValueError(f"Pedestrian teacher config is missing: {missing}")
    if float(label_config["pedestrian_safety_distance"]) <= 0.0:
        raise ValueError("pedestrian_safety_distance must be positive")
    for key in (
        "pedestrian_risk_weight",
        "min_score_margin",
    ):
        if float(label_config[key]) < 0.0:
            raise ValueError(f"{key} must be nonnegative")
    if float(label_config["min_pedestrian_distance_difference"]) <= 0.0:
        raise ValueError("min_pedestrian_distance_difference must be positive")
    if int(label_config["max_pairs_per_observation"]) <= 0:
        raise ValueError("max_pairs_per_observation must be positive")


def visible_pedestrian_mask(
    world_camera_position_xy: np.ndarray,
    world_camera_yaw: float,
    world_pedestrian_xy: np.ndarray,
    *,
    max_distance_m: float,
    half_angle_degrees: float,
) -> np.ndarray:
    """Return pedestrians currently visible in the configured camera sector."""
    pedestrians = np.asarray(world_pedestrian_xy, dtype=np.float32)
    if pedestrians.ndim != 2 or pedestrians.shape[1] != 2:
        raise ValueError("world_pedestrian_xy must be [P,2]")
    delta = pedestrians - np.asarray(
        world_camera_position_xy, dtype=np.float32
    )[None]
    distance = np.linalg.norm(delta, axis=1)
    cosine, sine = np.cos(world_camera_yaw), np.sin(world_camera_yaw)
    forward = cosine * delta[:, 0] + sine * delta[:, 1]
    left = -sine * delta[:, 0] + cosine * delta[:, 1]
    angle = np.abs(np.arctan2(left, forward))
    return (
        (forward > 0.0)
        & (distance <= float(max_distance_m))
        & (angle <= np.deg2rad(float(half_angle_degrees)))
    )


def score_person_trajectory(
    world_person_xy: np.ndarray,
    world_person_velocity_xy: np.ndarray,
    world_robot_trajectory_xy: np.ndarray,
    *,
    prediction_dt: float,
    label_config: dict,
) -> tuple[float, float]:
    """Score one car trajectory against one constant-velocity pedestrian.

    Returns ``(quality, minimum_distance_m)``. Higher quality is
    safer. The first robot waypoint and first predicted pedestrian position
    both correspond to one ``prediction_dt`` after the observation.
    """
    validate_label_config(label_config)
    trajectory = np.asarray(world_robot_trajectory_xy, dtype=np.float32)
    if trajectory.ndim != 2 or trajectory.shape[1] != 2:
        raise ValueError("world_robot_trajectory_xy must be [H,2]")
    person_xy = np.asarray(world_person_xy, dtype=np.float32)
    person_velocity = np.asarray(world_person_velocity_xy, dtype=np.float32)
    if person_xy.shape != (2,) or person_velocity.shape != (2,):
        raise ValueError("person position and velocity must be [2]")
    quality, minimum_distance = score_pedestrian_proximity_numpy(
        person_xy[None],
        person_velocity[None],
        trajectory[None],
        prediction_dt=prediction_dt,
        safety_distance=float(label_config["pedestrian_safety_distance"]),
        risk_weight=float(label_config["pedestrian_risk_weight"]),
    )
    return float(quality[0]), float(minimum_distance[0])


def score_pedestrian_trajectories(
    world_pedestrian_xy: np.ndarray,
    world_pedestrian_velocity_xy: np.ndarray,
    world_robot_candidate_trajectories_xy: np.ndarray,
    *,
    prediction_dt: float,
    label_config: dict,
) -> tuple[np.ndarray, np.ndarray]:
    """Score every candidate by its worst interaction with visible people."""
    pedestrians = np.asarray(world_pedestrian_xy, dtype=np.float32)
    velocities = np.asarray(world_pedestrian_velocity_xy, dtype=np.float32)
    trajectories = np.asarray(
        world_robot_candidate_trajectories_xy, dtype=np.float32
    )
    if pedestrians.ndim != 2 or pedestrians.shape[1] != 2:
        raise ValueError("world_pedestrian_xy must be [P,2]")
    if velocities.shape != pedestrians.shape:
        raise ValueError("pedestrian velocity must match pedestrian positions")
    if trajectories.ndim != 3 or trajectories.shape[-1] != 2:
        raise ValueError("world_robot_candidate_trajectories_xy must be [K,H,2]")
    if not len(pedestrians):
        raise ValueError("Pedestrian teacher requires at least one visible person")

    qualities, minimum_distance = score_pedestrian_proximity_numpy(
        pedestrians,
        velocities,
        trajectories,
        prediction_dt=prediction_dt,
        safety_distance=float(label_config["pedestrian_safety_distance"]),
        risk_weight=float(label_config["pedestrian_risk_weight"]),
    )
    return qualities, minimum_distance[:, None]


def pedestrian_pair_priorities(
    world_score_components: np.ndarray | torch.Tensor,
    label_config: dict,
) -> np.ndarray:
    """Permit only collision-status or meaningful clearance differences."""
    validate_label_config(label_config)
    components = np.asarray(
        world_score_components.detach().cpu().numpy()
        if isinstance(world_score_components, torch.Tensor)
        else world_score_components,
        dtype=np.float32,
    )
    if components.ndim != 2 or components.shape[1] != 1:
        raise ValueError("world_score_components must be [K,1]")
    distances = np.minimum(
        components[:, 0], float(label_config["pedestrian_safety_distance"])
    )
    priorities = np.full((len(components), len(components)), -1, dtype=np.int8)
    for first in range(len(components)):
        for second in range(first + 1, len(components)):
            if abs(distances[first] - distances[second]) >= float(
                label_config["min_pedestrian_distance_difference"]
            ):
                priority = 0
            else:
                continue
            priorities[first, second] = priorities[second, first] = priority
    return priorities


def make_observation_pairs(
    observation: int,
    scores: np.ndarray,
    *,
    min_score_margin: float,
    max_pairs: int,
    rng: random.Random,
    pair_priorities: np.ndarray,
) -> list[tuple[int, int, int, int, float]]:
    values = []
    for first in range(len(scores)):
        for second in range(first + 1, len(scores)):
            priority = int(pair_priorities[first, second])
            difference = float(scores[first] - scores[second])
            if priority < 0 or abs(difference) < float(min_score_margin):
                continue
            label = int(difference > 0.0)
            a, b = first, second
            if rng.random() < 0.5:
                a, b, label = b, a, 1 - label
            values.append((priority, observation, a, b, label, abs(difference)))
    rng.shuffle(values)
    values.sort(key=lambda value: value[0])
    return [value[1:] for value in values[: int(max_pairs)]]


def score_candidates(
    world_score_components: np.ndarray | torch.Tensor,
    label_config: dict,
) -> tuple[np.ndarray, np.ndarray]:
    """Re-score stored pedestrian distances after changing teacher thresholds."""
    validate_label_config(label_config)
    components = np.asarray(
        world_score_components.detach().cpu().numpy()
        if isinstance(world_score_components, torch.Tensor)
        else world_score_components,
        dtype=np.float32,
    ).copy()
    if components.ndim < 2 or components.shape[-1] != 1:
        raise ValueError("world_score_components must contain min_distance")
    distance = components[..., 0]
    quality = -float(label_config["pedestrian_risk_weight"]) * np.maximum(
        float(label_config["pedestrian_safety_distance"]) - distance, 0.0
    )
    return quality.astype(np.float32), components


def build_preference_pairs(
    quality: np.ndarray | torch.Tensor,
    *,
    min_score_margin: float,
    max_pairs_per_observation: int,
    seed: int,
    world_score_components: np.ndarray | torch.Tensor,
    label_config: dict,
) -> torch.Tensor:
    scores = np.asarray(
        quality.detach().cpu().numpy()
        if isinstance(quality, torch.Tensor) else quality,
        dtype=np.float32,
    )
    components = np.asarray(
        world_score_components.detach().cpu().numpy()
        if isinstance(world_score_components, torch.Tensor)
        else world_score_components,
        dtype=np.float32,
    )
    rng = random.Random(int(seed))
    pairs = []
    for observation, observation_scores in enumerate(scores):
        pairs.extend(
            make_observation_pairs(
                observation,
                observation_scores,
                min_score_margin=min_score_margin,
                max_pairs=max_pairs_per_observation,
                rng=rng,
                pair_priorities=pedestrian_pair_priorities(
                    components[observation], label_config
                ),
            )
        )
    return torch.tensor(pairs, dtype=torch.float32).reshape(-1, 5)


def validate_pedestrian_teacher_payload(payload: dict) -> None:
    if payload.get("teacher_schema") != TEACHER_SCHEMA:
        raise ValueError(
            f"Expected teacher_schema {TEACHER_SCHEMA!r}, got "
            f"{payload.get('teacher_schema')!r}"
        )
    if tuple(payload.get("component_names", ())) != COMPONENT_NAMES:
        raise ValueError("Pedestrian teacher component_names mismatch")
    validate_label_config(payload.get("label_config", {}))


__all__ = [
    "COMPONENT_NAMES", "LABEL_CONFIG_KEYS", "REQUIRES_GEOMETRY_RELABEL",
    "TEACHER_SCHEMA",
    "build_preference_pairs", "make_observation_pairs",
    "pedestrian_pair_priorities", "score_candidates",
    "score_pedestrian_trajectories", "score_person_trajectory",
    "validate_label_config", "validate_pedestrian_teacher_payload",
    "visible_pedestrian_mask",
]
