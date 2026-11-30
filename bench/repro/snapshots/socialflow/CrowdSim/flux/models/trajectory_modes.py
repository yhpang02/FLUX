"""Shared constants and geometry for direction×speed trajectory modes."""
from __future__ import annotations
import torch
from CrowdSim.navdp.navdp_dataset import ACTION_SCALE

DIRECTION_COUNT = 5
SPEED_COUNT = 3
SPEED_VALUES_MPS = (1.0 / 3.0, 2.0 / 3.0, 1.0)
MODE_NAMES = tuple(
    f"direction_{direction}_speed_{speed}"
    for direction in range(DIRECTION_COUNT)
    for speed in range(SPEED_COUNT)
)
MODE_COUNT = len(MODE_NAMES)


def compose_mode_id(direction_id, speed_id):
    return direction_id * SPEED_COUNT + speed_id


def split_mode_id(mode_id):
    return mode_id // SPEED_COUNT, mode_id % SPEED_COUNT


def direction_shape_features(camera_local_trajectories: torch.Tensor) -> torch.Tensor:
    """Return unit endpoint vectors containing direction and no length signal."""
    trajectories = camera_local_trajectories.float()[..., :2]
    endpoint = trajectories[..., -1, :]
    return endpoint / endpoint.norm(dim=-1, keepdim=True).clamp_min(1e-6)

def trajectory_features(camera_local_actions: torch.Tensor) -> dict[str, torch.Tensor]:
    actions = camera_local_actions.float()
    if actions.ndim != 3 or actions.shape[-1] != 3:
        raise ValueError("camera_local_actions must be [N,H,3]")
    increments = actions[..., :2] / ACTION_SCALE
    trajectory = torch.cumsum(increments, dim=1)
    arc = increments.norm(dim=-1).sum(dim=1)
    endpoint = trajectory[:, -1]
    angle = torch.atan2(endpoint[:, 1], endpoint[:, 0])
    lateral = trajectory[:, :, 1].abs().amax(dim=1)
    return {"trajectory": trajectory, "increments": increments, "arc_length": arc,
            "endpoint": endpoint, "endpoint_angle": angle,
            "lateral_deviation": lateral}

def mode_name(mode_id: int) -> str:
    return MODE_NAMES[int(mode_id)]
