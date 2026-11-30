"""Shared pedestrian-proximity Teacher for collection and FLUX GRPO."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from CrowdSim.flux.rewards.composite_reward import camera_local_actions_to_trajectories


@dataclass(frozen=True)
class PedestrianTeacherState:
    world_camera_position_xy: torch.Tensor
    world_camera_yaw: torch.Tensor
    world_robot_xy: torch.Tensor
    world_pedestrian_xy: torch.Tensor
    world_pedestrian_velocity_xy: torch.Tensor
    visible_pedestrian_mask: torch.Tensor
    prediction_dt: float
    safety_distance: float
    risk_weight: float

    def validate(self, batch_size: int) -> None:
        if self.world_camera_position_xy.shape != (batch_size, 2):
            raise ValueError("world_camera_position_xy must be [B,2]")
        if self.world_camera_yaw.shape != (batch_size,):
            raise ValueError("world_camera_yaw must be [B]")
        if self.world_robot_xy.shape != (batch_size, 2):
            raise ValueError("world_robot_xy must be [B,2]")
        shape = self.world_pedestrian_xy.shape
        if len(shape) != 3 or shape[0] != batch_size or shape[2] != 2:
            raise ValueError("world_pedestrian_xy must be [B,P,2]")
        if self.world_pedestrian_velocity_xy.shape != shape:
            raise ValueError("pedestrian velocity shape mismatch")
        if self.visible_pedestrian_mask.shape != shape[:2]:
            raise ValueError("visible_pedestrian_mask must be [B,P]")
        if not bool(self.visible_pedestrian_mask.any(dim=1).all()):
            raise ValueError("Every Teacher state requires a visible pedestrian")
        if self.prediction_dt <= 0 or self.safety_distance <= 0 or self.risk_weight < 0:
            raise ValueError("Invalid Teacher parameters")


def teacher_state_from_payload(payload: dict, observation_ids: list[int], *, device: torch.device) -> PedestrianTeacherState:
    index = torch.as_tensor(observation_ids, dtype=torch.long)
    label = payload["label_config"]
    return PedestrianTeacherState(
        world_camera_position_xy=payload["world_camera_position_xy"][index].to(device).float(),
        world_camera_yaw=payload["world_camera_yaw"][index].to(device).float(),
        world_robot_xy=payload["world_robot_xy"][index].to(device).float(),
        world_pedestrian_xy=payload["world_pedestrian_xy"][index].to(device).float(),
        world_pedestrian_velocity_xy=payload["world_pedestrian_velocity_xy"][index].to(device).float(),
        visible_pedestrian_mask=payload["visible_pedestrian_mask"][index].to(device).bool(),
        prediction_dt=float(payload["camera_local_trajectory_prediction_dt"]),
        safety_distance=float(label["pedestrian_safety_distance"]),
        risk_weight=float(label["pedestrian_risk_weight"]),
    )


def score_pedestrian_proximity_numpy(
    world_pedestrian_xy: np.ndarray,
    world_pedestrian_velocity_xy: np.ndarray,
    world_robot_candidate_trajectories_xy: np.ndarray,
    *, prediction_dt: float, safety_distance: float, risk_weight: float,
) -> tuple[np.ndarray, np.ndarray]:
    pedestrians = np.asarray(world_pedestrian_xy, dtype=np.float32)
    velocities = np.asarray(world_pedestrian_velocity_xy, dtype=np.float32)
    trajectories = np.asarray(world_robot_candidate_trajectories_xy, dtype=np.float32)
    if pedestrians.ndim != 2 or pedestrians.shape[-1] != 2 or not len(pedestrians):
        raise ValueError("world_pedestrian_xy must be non-empty [P,2]")
    if velocities.shape != pedestrians.shape:
        raise ValueError("pedestrian velocity must match positions")
    if trajectories.ndim != 3 or trajectories.shape[-1] != 2:
        raise ValueError("world_robot_candidate_trajectories_xy must be [G,H,2]")
    times = np.arange(1, trajectories.shape[1] + 1, dtype=np.float32) * prediction_dt
    predicted = pedestrians[:, None, :] + velocities[:, None, :] * times[None, :, None]
    distance = np.linalg.norm(trajectories[:, None] - predicted[None], axis=-1)
    minimum = distance.min(axis=(1, 2))
    quality = -risk_weight * np.maximum(safety_distance - minimum, 0.0)
    return quality.astype(np.float32), minimum.astype(np.float32)


def score_rear_passing_numpy(
    world_pedestrian_xy: np.ndarray,
    world_pedestrian_velocity_xy: np.ndarray,
    world_robot_candidate_trajectories_xy: np.ndarray,
    *,
    prediction_dt: float,
    interaction_distance_m: float = 3.0,
    minimum_pedestrian_speed_mps: float = 0.2,
    path_crossing_lateral_margin_m: float = 0.25,
    longitudinal_margin_m: float = 0.25,
    minimum_candidate_displacement_m: float = 0.8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Classify active front/rear crossings of a pedestrian motion line.

    Returns ``(crossing_class, components, interaction_mask)``. A class of
    ``+1`` is a rear crossing, ``-1`` is a front crossing, and ``0`` is not a
    usable crossing. Components are ``[longitudinal_m, clearance_m,
    displacement_m, pedestrian_index, crossing_step]`` per candidate.
    """
    pedestrians = np.asarray(world_pedestrian_xy, dtype=np.float32)
    velocities = np.asarray(world_pedestrian_velocity_xy, dtype=np.float32)
    trajectories = np.asarray(
        world_robot_candidate_trajectories_xy, dtype=np.float32
    )
    if pedestrians.ndim != 2 or pedestrians.shape[-1] != 2 or not len(pedestrians):
        raise ValueError("world_pedestrian_xy must be non-empty [P,2]")
    if velocities.shape != pedestrians.shape:
        raise ValueError("pedestrian velocity must match positions")
    if trajectories.ndim != 3 or trajectories.shape[-1] != 2:
        raise ValueError("world_robot_candidate_trajectories_xy must be [G,H,2]")
    if prediction_dt <= 0.0:
        raise ValueError("prediction_dt must be positive")
    if interaction_distance_m <= 0.0 or path_crossing_lateral_margin_m <= 0.0:
        raise ValueError("rear-passing distances must be positive")
    if longitudinal_margin_m <= 0.0 or minimum_candidate_displacement_m <= 0.0:
        raise ValueError("rear-passing margins must be positive")
    if minimum_pedestrian_speed_mps < 0.0:
        raise ValueError("minimum pedestrian speed must be nonnegative")

    times = (
        np.arange(1, trajectories.shape[1] + 1, dtype=np.float32)
        * float(prediction_dt)
    )
    predicted = pedestrians[:, None, :] + velocities[:, None, :] * times[None, :, None]
    relative = trajectories[:, None] - predicted[None]
    speed = np.linalg.norm(velocities, axis=-1)
    forward = velocities / np.maximum(speed[:, None], 1.0e-6)
    left = np.stack((-forward[:, 1], forward[:, 0]), axis=-1)
    longitudinal = np.einsum("kphi,pi->kph", relative, forward)
    lateral = np.einsum("kphi,pi->kph", relative, left)
    crosses_line = (
        (lateral.min(axis=2) <= -float(path_crossing_lateral_margin_m))
        & (lateral.max(axis=2) >= float(path_crossing_lateral_margin_m))
    )
    crossing_step = np.abs(lateral).argmin(axis=2)
    rows = np.arange(len(trajectories))[:, None]
    people_index = np.arange(len(pedestrians))[None]
    event_longitudinal = longitudinal[rows, people_index, crossing_step]
    event_clearance = np.abs(event_longitudinal)
    valid_event = (
        crosses_line
        & (speed[None] >= float(minimum_pedestrian_speed_mps))
        & (event_clearance <= float(interaction_distance_m))
        & (np.abs(event_longitudinal) >= float(longitudinal_margin_m))
    )
    event_priority = np.where(valid_event, event_clearance, np.inf)
    selected_person = event_priority.argmin(axis=1)
    candidates = np.arange(len(trajectories))
    selected_valid = np.isfinite(event_priority[candidates, selected_person])
    selected_step = crossing_step[candidates, selected_person]
    selected_longitudinal = event_longitudinal[candidates, selected_person]
    selected_clearance = event_clearance[candidates, selected_person]
    displacement = np.linalg.norm(trajectories[:, -1] - trajectories[:, 0], axis=-1)
    interaction = selected_valid & (
        displacement >= float(minimum_candidate_displacement_m)
    )
    crossing_class = np.where(
        interaction, np.where(selected_longitudinal < 0.0, 1.0, -1.0), 0.0
    ).astype(np.float32)
    components = np.stack((
        selected_longitudinal,
        selected_clearance,
        displacement,
        selected_person.astype(np.float32),
        selected_step.astype(np.float32),
    ), axis=-1).astype(np.float32)
    components[~selected_valid, :2] = 0.0
    return crossing_class, components, interaction


@torch.no_grad()
def script_teacher_scores(policy, camera_local_candidate_actions: torch.Tensor, state: PedestrianTeacherState) -> dict[str, torch.Tensor]:
    if camera_local_candidate_actions.ndim != 4:
        raise ValueError("camera_local_candidate_actions must be [B,G,H,3]")
    batch_size = len(camera_local_candidate_actions)
    state.validate(batch_size)
    trajectories = camera_local_actions_to_trajectories(policy, camera_local_candidate_actions).float()
    device = trajectories.device
    camera_xy = state.world_camera_position_xy.to(device)
    camera_yaw = state.world_camera_yaw.to(device)
    robot_xy = state.world_robot_xy.to(device)
    pedestrians = state.world_pedestrian_xy.to(device)
    velocity = state.world_pedestrian_velocity_xy.to(device)
    visible = state.visible_pedestrian_mask.to(device)
    cosine, sine = camera_yaw.cos(), camera_yaw.sin()
    delta = camera_xy - robot_xy
    mount_x = cosine * delta[:, 0] + sine * delta[:, 1]
    mount_y = -sine * delta[:, 0] + cosine * delta[:, 1]
    x, y = trajectories[..., 0], trajectories[..., 1]
    camera_x = camera_xy[:, None, None, 0] + cosine[:, None, None] * x - sine[:, None, None] * y
    camera_y = camera_xy[:, None, None, 1] + sine[:, None, None] * x + cosine[:, None, None] * y
    yaw = camera_yaw[:, None, None] + trajectories[..., 2]
    world_robot = torch.stack((
        camera_x - yaw.cos() * mount_x[:, None, None] + yaw.sin() * mount_y[:, None, None],
        camera_y - yaw.sin() * mount_x[:, None, None] - yaw.cos() * mount_y[:, None, None],
    ), dim=-1)
    times = torch.arange(1, trajectories.shape[2] + 1, device=device, dtype=trajectories.dtype) * state.prediction_dt
    predicted = pedestrians[:, :, None] + velocity[:, :, None] * times[None, None, :, None]
    distance = (world_robot[:, :, None] - predicted[:, None]).norm(dim=-1)
    distance = distance.masked_fill(~visible[:, None, :, None], float("inf"))
    minimum = distance.amin(dim=(2, 3))
    score = -state.risk_weight * (state.safety_distance - minimum).clamp_min(0.0)
    return {
        "raw_preference_score": score,
        "teacher_min_distance_m": minimum,
        "world_robot_candidate_trajectories_xy": world_robot,
    }


__all__ = [
    "PedestrianTeacherState",
    "score_pedestrian_proximity_numpy",
    "score_rear_passing_numpy",
    "script_teacher_scores",
    "teacher_state_from_payload",
]
