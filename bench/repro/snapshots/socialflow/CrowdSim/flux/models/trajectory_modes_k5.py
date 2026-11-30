"""Shared constants for the semantic five-mode trajectory experiment."""

from __future__ import annotations

import torch

MODE_COUNT = 5
MODE_NAMES = ("straight", "left_turn", "right_turn", "left_detour", "right_detour")
MODE_SCHEMA = "trajectory_semantic5_geometry_v1"
FEATURE_SIZE = 98


def trajectory_cluster_features(trajectories: torch.Tensor) -> torch.Tensor:
    """Encode direction-aware path shape while suppressing length dominance."""
    xy = trajectories.float()[..., :2]
    if xy.shape[-2:] != (24, 2):
        raise ValueError(f"trajectories must end in [24,2], got {xy.shape}")
    origin = torch.zeros_like(xy[..., :1, :])
    increments = torch.diff(torch.cat((origin, xy), dim=-2), dim=-2)
    arc = increments.norm(dim=-1).sum(dim=-1).clamp_min(1e-6)
    endpoint = xy[..., -1, :]
    direction = endpoint / endpoint.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    perpendicular = torch.stack((-direction[..., 1], direction[..., 0]), dim=-1)
    forward = (xy * direction.unsqueeze(-2)).sum(dim=-1) / arc.unsqueeze(-1)
    lateral = (xy * perpendicular.unsqueeze(-2)).sum(dim=-1) / arc.unsqueeze(-1)
    shape = torch.stack((forward, lateral), dim=-1).flatten(-2)
    progress = torch.linspace(
        1.0 / 24.0, 1.0, 24, device=xy.device, dtype=xy.dtype
    )
    deviation = xy - progress.reshape(*([1] * (xy.ndim - 2)), 24, 1) * endpoint.unsqueeze(-2)
    deviation_forward = (
        deviation * direction.unsqueeze(-2)
    ).sum(dim=-1) / arc.unsqueeze(-1)
    deviation_lateral = (
        deviation * perpendicular.unsqueeze(-2)
    ).sum(dim=-1) / arc.unsqueeze(-1)
    deviation_shape = torch.stack(
        (deviation_forward, deviation_lateral), dim=-1
    ).flatten(-2)
    return torch.cat((
        shape,
        3.0 * deviation_shape,
        1.5 * direction,
    ), dim=-1)


def mode_name(mode_id: int) -> str:
    mode = int(mode_id)
    if not 0 <= mode < MODE_COUNT:
        raise ValueError(f"mode_id must be in [0,{MODE_COUNT - 1}], got {mode}")
    return MODE_NAMES[mode]
