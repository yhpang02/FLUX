"""Frozen-SFT-relative motion constraints for FLUX GRPO training rewards."""

from __future__ import annotations

from typing import Any, Mapping

import torch

from CrowdSim.flux.rewards.composite_reward import camera_local_actions_to_trajectories
from CrowdSim.flux.training.sde_policy import sample_flux_sde_group


@torch.no_grad()
def sample_policy_and_reference_groups(
    policy,
    reference_policy,
    camera_rgbd_embedding: torch.Tensor,
    camera_point_goal: torch.Tensor,
    *,
    group_size: int,
    flow_steps: int,
    noise_level: float,
):
    """Sample current and frozen SFT policies from identical random draws."""
    cpu_state = torch.random.get_rng_state()
    cuda_state = (
        torch.cuda.get_rng_state(camera_rgbd_embedding.device)
        if camera_rgbd_embedding.device.type == "cuda" else None
    )
    rollout = sample_flux_sde_group(
        policy, camera_rgbd_embedding, camera_point_goal,
        group_size=group_size, flow_steps=flow_steps, noise_level=noise_level,
    )
    torch.random.set_rng_state(cpu_state)
    if cuda_state is not None:
        torch.cuda.set_rng_state(cuda_state, camera_rgbd_embedding.device)
    reference_rollout = sample_flux_sde_group(
        reference_policy, camera_rgbd_embedding, camera_point_goal,
        group_size=group_size, flow_steps=flow_steps, noise_level=noise_level,
    )
    return rollout, reference_rollout["camera_local_candidate_actions"]


def _motion_metrics(policy, actions: torch.Tensor, goals: torch.Tensor):
    trajectories = camera_local_actions_to_trajectories(policy, actions)
    increments = torch.diff(
        trajectories[..., :2], dim=2,
        prepend=torch.zeros_like(trajectories[:, :, :1, :2]),
    )
    arc_length = increments.norm(dim=-1).sum(dim=2)
    displacement = trajectories[:, :, -1, :2].norm(dim=-1)
    goal_xy = goals[:, None, :2]
    start_distance = goals[:, :2].norm(dim=-1, keepdim=True)
    final_distance = (goal_xy - trajectories[:, :, -1, :2]).norm(dim=-1)
    progress = start_distance - final_distance
    return displacement, arc_length, progress


@torch.no_grad()
def frozen_sft_motion_constraint(
    policy,
    current_actions: torch.Tensor,
    reference_policy,
    reference_actions: torch.Tensor,
    camera_point_goal: torch.Tensor,
    config: Mapping[str, Any] | None,
) -> dict[str, torch.Tensor]:
    values = dict(config or {})
    enabled = bool(values.get("enabled", True))
    weight = float(values.get("weight", 4.0))
    floors = current_actions.new_tensor([
        float(values.get("min_arc_length_ratio", 1.0)),
        float(values.get("min_goal_progress_ratio", 1.0)),
    ])
    if weight < 0.0 or bool((floors <= 0.0).any()):
        raise ValueError("Invalid GRPO motion constraint configuration")
    current = _motion_metrics(policy, current_actions, camera_point_goal)
    reference = _motion_metrics(
        reference_policy, reference_actions, camera_point_goal
    )
    reference_median = [metric.median(dim=1).values for metric in reference]
    displacement_ratio = current[0] / reference_median[0].clamp_min(0.1)[:, None]
    arc_length_ratio = current[1] / reference_median[1].clamp_min(0.1)[:, None]
    progress_valid = reference_median[2] > 0.1
    progress_ratio = current[2] / reference_median[2].clamp_min(0.1)[:, None]
    costs = [
        (floors[0] - arc_length_ratio).clamp_min(0.0) / floors[0],
        (floors[1] - progress_ratio).clamp_min(0.0) / floors[1],
    ]
    costs[1] = torch.where(progress_valid[:, None], costs[1], 0.0)
    cost = torch.stack(costs).mean(dim=0) if enabled else torch.zeros_like(costs[0])
    return {
        "motion_constraint_cost": cost,
        "motion_constraint_penalty": weight * cost,
        "displacement_ratio": displacement_ratio,
        "arc_length_ratio": arc_length_ratio,
        "goal_progress_ratio": progress_ratio,
        "reference_displacement_m": reference_median[0],
        "reference_arc_length_m": reference_median[1],
        "reference_goal_progress_m": reference_median[2],
    }


__all__ = [
    "frozen_sft_motion_constraint",
    "sample_policy_and_reference_groups",
]
