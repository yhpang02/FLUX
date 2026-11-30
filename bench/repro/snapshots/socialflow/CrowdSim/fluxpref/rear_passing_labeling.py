"""Independent rear-passing teacher for FLUX trajectory preferences."""

from __future__ import annotations

import random

import numpy as np
import torch

from CrowdSim.flux.rewards.teacher_reward import score_rear_passing_numpy
from CrowdSim.fluxpref.labeling import make_observation_pairs


TEACHER_SCHEMA = "crowdsim_flux_pedestrian_rear_passing_teacher_v2"
COMPONENT_NAMES = (
    "rear_passing_class",
    "crossing_longitudinal_m",
    "crossing_clearance_m",
    "candidate_displacement_m",
    "crossing_pedestrian_index",
    "crossing_step",
)
LABEL_CONFIG_KEYS = (
    "type",
    "rear_passing_interaction_distance",
    "rear_passing_minimum_speed",
    "rear_passing_path_crossing_lateral_margin",
    "rear_passing_longitudinal_margin",
    "rear_passing_minimum_candidate_displacement",
    "rear_passing_max_pair_clearance_difference",
    "rear_passing_max_pair_displacement_difference",
    "min_score_margin",
    "max_pairs_per_observation",
)
REQUIRES_GEOMETRY_RELABEL = True


def validate_label_config(label_config: dict) -> None:
    missing = [key for key in LABEL_CONFIG_KEYS if key not in label_config]
    if missing:
        raise ValueError(f"Rear-passing teacher config is missing: {missing}")
    if label_config["type"] != "rear_passing":
        raise ValueError("Rear-passing teacher requires label.type=rear_passing")
    for key in (
        "rear_passing_interaction_distance",
        "rear_passing_path_crossing_lateral_margin",
        "rear_passing_longitudinal_margin",
        "rear_passing_minimum_candidate_displacement",
        "rear_passing_max_pair_clearance_difference",
        "rear_passing_max_pair_displacement_difference",
    ):
        if float(label_config[key]) <= 0.0:
            raise ValueError(f"{key} must be positive")
    for key in ("rear_passing_minimum_speed", "min_score_margin"):
        if float(label_config[key]) < 0.0:
            raise ValueError(f"{key} must be nonnegative")
    if int(label_config["max_pairs_per_observation"]) <= 0:
        raise ValueError("max_pairs_per_observation must be positive")


def score_pedestrian_trajectories(
    world_pedestrian_xy: np.ndarray,
    world_pedestrian_velocity_xy: np.ndarray,
    world_robot_candidate_trajectories_xy: np.ndarray,
    *,
    prediction_dt: float,
    label_config: dict,
) -> tuple[np.ndarray, np.ndarray]:
    validate_label_config(label_config)
    score, event_components, interaction = score_rear_passing_numpy(
        world_pedestrian_xy,
        world_pedestrian_velocity_xy,
        world_robot_candidate_trajectories_xy,
        prediction_dt=prediction_dt,
        interaction_distance_m=float(
            label_config["rear_passing_interaction_distance"]
        ),
        minimum_pedestrian_speed_mps=float(
            label_config["rear_passing_minimum_speed"]
        ),
        path_crossing_lateral_margin_m=float(
            label_config["rear_passing_path_crossing_lateral_margin"]
        ),
        longitudinal_margin_m=float(label_config["rear_passing_longitudinal_margin"]),
        minimum_candidate_displacement_m=float(
            label_config["rear_passing_minimum_candidate_displacement"]
        ),
    )
    components = np.concatenate((score[:, None], event_components), axis=-1)
    return score, components


def score_candidates(
    world_score_components: np.ndarray | torch.Tensor,
    label_config: dict,
) -> tuple[np.ndarray, np.ndarray]:
    validate_label_config(label_config)
    components = np.asarray(
        world_score_components.detach().cpu().numpy()
        if isinstance(world_score_components, torch.Tensor)
        else world_score_components,
        dtype=np.float32,
    ).copy()
    if components.ndim < 2 or components.shape[-1] != len(COMPONENT_NAMES):
        raise ValueError("Rear-passing components must end with [score, interaction]")
    return components[..., 0].copy(), components


def pedestrian_pair_priorities(
    world_score_components: np.ndarray | torch.Tensor,
    label_config: dict,
) -> np.ndarray:
    _, components = score_candidates(world_score_components, label_config)
    priorities = np.full((len(components), len(components)), -1, dtype=np.int8)
    for first in range(len(components)):
        for second in range(first + 1, len(components)):
            opposite_crossings = components[first, 0] * components[second, 0] < 0.0
            comparable_clearance = abs(components[first, 2] - components[second, 2]) <= float(
                label_config["rear_passing_max_pair_clearance_difference"]
            )
            comparable_displacement = abs(components[first, 3] - components[second, 3]) <= float(
                label_config["rear_passing_max_pair_displacement_difference"]
            )
            if opposite_crossings and comparable_clearance and comparable_displacement:
                priorities[first, second] = priorities[second, first] = 0
    return priorities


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
        pairs.extend(make_observation_pairs(
            observation,
            observation_scores,
            min_score_margin=min_score_margin,
            max_pairs=max_pairs_per_observation,
            rng=rng,
            pair_priorities=pedestrian_pair_priorities(
                components[observation], label_config
            ),
        ))
    return torch.tensor(pairs, dtype=torch.float32).reshape(-1, 5)


def validate_pedestrian_teacher_payload(payload: dict) -> None:
    if payload.get("teacher_schema") != TEACHER_SCHEMA:
        raise ValueError(
            f"Expected teacher_schema {TEACHER_SCHEMA!r}, got "
            f"{payload.get('teacher_schema')!r}"
        )
    if tuple(payload.get("component_names", ())) != COMPONENT_NAMES:
        raise ValueError("Rear-passing teacher component_names mismatch")
    validate_label_config(payload.get("label_config", {}))


__all__ = [
    "COMPONENT_NAMES", "LABEL_CONFIG_KEYS", "REQUIRES_GEOMETRY_RELABEL",
    "TEACHER_SCHEMA", "build_preference_pairs", "pedestrian_pair_priorities",
    "score_candidates", "score_pedestrian_trajectories",
    "validate_label_config", "validate_pedestrian_teacher_payload",
]
