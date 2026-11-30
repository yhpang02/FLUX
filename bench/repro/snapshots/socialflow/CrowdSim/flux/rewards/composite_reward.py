"""Scale-free FLUX reward shaping shared by GRPO and deployment."""

from __future__ import annotations

from typing import Any, Mapping

import torch


DEFAULT_COMPOSITE_REWARD_CONFIG: dict[str, float] = {
    "preference_weight": 2.0,
    "goal_progress_scale_m": 1.0,
    "goal_reward_weight": 1.0,
    "stop_displacement_m": 0.5,
    "stop_penalty_weight": 1.0,
    "goal_tolerance_m": 0.5,
    "smoothness_weight": 0.1,
    "smoothness_position_scale_m": 0.1,
    "smoothness_yaw_scale_rad": 0.2,
    "static_obstacle_weight": 0.0,
    "static_obstacle_safety_distance_m": 1.0,
}


def resolve_composite_reward_config(
    config: Mapping[str, Any] | None,
) -> dict[str, float]:
    """Validate and fill the bounded composite-reward configuration."""
    values = dict(DEFAULT_COMPOSITE_REWARD_CONFIG)
    supplied = {} if config is None else dict(config)
    unknown = sorted(set(supplied) - set(values))
    if unknown:
        raise ValueError(f"Unknown reward_shaping fields: {unknown}")
    values.update({key: float(value) for key, value in supplied.items()})

    for key in (
        "goal_progress_scale_m",
        "stop_displacement_m",
        "goal_tolerance_m",
        "smoothness_position_scale_m",
        "smoothness_yaw_scale_rad",
        "static_obstacle_safety_distance_m",
    ):
        if values[key] <= 0.0:
            raise ValueError(f"reward_shaping.{key} must be positive")
    for key in (
        "preference_weight",
        "goal_reward_weight",
        "stop_penalty_weight",
        "smoothness_weight",
        "static_obstacle_weight",
    ):
        if values[key] < 0.0:
            raise ValueError(f"reward_shaping.{key} cannot be negative")

    return values


def percentile_rank_utility(raw_scores: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Map group preferences to [-1,1], assigning ties their average rank."""
    if raw_scores.ndim != 2 or raw_scores.shape[1] < 2:
        raise ValueError("raw_scores must be [B,G] with G >= 2")
    if not bool(torch.isfinite(raw_scores).all()):
        raise ValueError("raw_scores contains non-finite values")
    less = (raw_scores[:, :, None] > raw_scores[:, None, :]).sum(dim=2)
    equal = torch.isclose(
        raw_scores[:, :, None], raw_scores[:, None, :], rtol=1e-6, atol=1e-7
    ).sum(dim=2)
    ranks = less.float() + 0.5 * (equal.float() - 1.0)
    utility = ranks.mul(2.0 / (raw_scores.shape[1] - 1)).sub(1.0)
    return utility, ranks


def trajectory_smoothness_penalty(
    trajectories: torch.Tensor,
    *,
    position_scale_m: float,
    yaw_scale_rad: float,
) -> torch.Tensor:
    """Bound changes in consecutive XY and yaw increments to [0,1]."""
    if trajectories.shape[2] < 3:
        return trajectories.new_zeros(trajectories.shape[:2])
    increments = trajectories.diff(dim=2)
    position_change = increments[..., :2].diff(dim=2).norm(dim=-1).mean(dim=2)
    yaw_increment = torch.atan2(
        increments[..., 2].sin(), increments[..., 2].cos()
    )
    yaw_change_raw = yaw_increment.diff(dim=2)
    yaw_change = torch.atan2(yaw_change_raw.sin(), yaw_change_raw.cos()).abs().mean(dim=2)
    return (
        0.5 * position_change / float(position_scale_m)
        + 0.5 * yaw_change / float(yaw_scale_rad)
    ).clamp(0.0, 1.0)


def camera_local_actions_to_trajectories(
    policy,
    camera_local_candidate_actions: torch.Tensor,
) -> torch.Tensor:
    """Convert normalized FLUX action deltas to metric camera-local trajectories."""
    if camera_local_candidate_actions.ndim != 4:
        raise ValueError("camera_local_candidate_actions must be [B,G,H,3]")
    if camera_local_candidate_actions.shape[-1] != 3:
        raise ValueError("FLUX actions must have three channels")
    denormalized = policy.denormalize_action_tensor(
        camera_local_candidate_actions.float()
    )
    return torch.cumsum(denormalized / 4.0, dim=2)


def composite_flux_rewards(
    raw_scores: torch.Tensor,
    camera_point_goal: torch.Tensor | Any,
    camera_local_candidate_trajectories: torch.Tensor,
    config: Mapping[str, Any] | None = None,
    static_obstacle_clearance_m: torch.Tensor | Any | None = None,
) -> dict[str, torch.Tensor]:
    """Combine relative safety ranking with bounded progress and anti-stop terms."""
    values = resolve_composite_reward_config(config)
    raw_scores = raw_scores.float()
    trajectories = camera_local_candidate_trajectories.float().to(raw_scores.device)
    if trajectories.ndim != 4 or trajectories.shape[-1] < 2:
        raise ValueError("camera_local_candidate_trajectories must be [B,G,H,2+]")
    if trajectories.shape[:2] != raw_scores.shape:
        raise ValueError("trajectory batch/group dimensions must match raw_scores")
    goals = torch.as_tensor(
        camera_point_goal, device=raw_scores.device, dtype=torch.float32
    )
    if goals.shape != (raw_scores.shape[0], 3):
        raise ValueError("camera_point_goal must be [B,3]")

    preference_reward, preference_rank = percentile_rank_utility(raw_scores)

    final_xy = trajectories[:, :, -1, :2]
    raw_final_displacement_m = final_xy.norm(dim=2)
    short_mask = raw_final_displacement_m < values["stop_displacement_m"]
    # Official FLUX zeros the XY trajectory before control when its final
    # displacement is below 0.5 m. Apply the same contract while training.
    effective_final_xy = torch.where(short_mask[..., None], 0.0, final_xy)
    goal_xy = goals[:, None, :2]
    start_goal_distance_m = goals[:, :2].norm(dim=1, keepdim=True)
    goal_distance_m = (goal_xy - effective_final_xy).norm(dim=2)
    goal_progress_m = start_goal_distance_m - goal_distance_m
    goal_reward = (
        goal_progress_m / values["goal_progress_scale_m"]
    ).clamp(-1.0, 1.0)
    final_displacement_m = effective_final_xy.norm(dim=2)
    stop_penalty = (
        (values["stop_displacement_m"] - final_displacement_m)
        / values["stop_displacement_m"]
    ).clamp(0.0, 1.0)
    stop_penalty = stop_penalty * (
        start_goal_distance_m > values["goal_tolerance_m"]
    ).to(stop_penalty.dtype)

    smoothness_penalty = trajectory_smoothness_penalty(
        trajectories,
        position_scale_m=values["smoothness_position_scale_m"],
        yaw_scale_rad=values["smoothness_yaw_scale_rad"],
    )
    if static_obstacle_clearance_m is None:
        static_clearance = torch.full_like(raw_scores, float("inf"))
        static_penalty = torch.zeros_like(raw_scores)
    else:
        static_clearance = torch.as_tensor(
            static_obstacle_clearance_m,
            device=raw_scores.device,
            dtype=torch.float32,
        )
        if static_clearance.shape != raw_scores.shape:
            raise ValueError("static_obstacle_clearance_m must be [B,G]")
        static_penalty = (
            (values["static_obstacle_safety_distance_m"] - static_clearance)
            / values["static_obstacle_safety_distance_m"]
        ).clamp(0.0, 1.0)
    composite_reward = (
        values["preference_weight"] * preference_reward
        + values["goal_reward_weight"] * goal_reward
        - values["stop_penalty_weight"] * stop_penalty
        - values["smoothness_weight"] * smoothness_penalty
        - values["static_obstacle_weight"] * static_penalty
    )
    return {
        "composite_reward": composite_reward,
        "raw_reward": raw_scores,
        "preference_reward": preference_reward,
        "preference_rank": preference_rank,
        "network_reward": preference_reward,
        "goal_reward": goal_reward,
        "goal_progress_m": goal_progress_m,
        "goal_distance_m": goal_distance_m,
        "final_displacement_m": final_displacement_m,
        "short_mask": short_mask,
        "stop_penalty": stop_penalty,
        "smoothness_penalty": smoothness_penalty,
        "static_obstacle_clearance_m": static_clearance,
        "static_obstacle_penalty": static_penalty,
    }


def navigation_rule_rewards(
    camera_point_goal: torch.Tensor | Any,
    camera_local_candidate_trajectories: torch.Tensor,
    config: Mapping[str, Any] | None = None,
) -> dict[str, torch.Tensor]:
    """Score goal progress and stopping using deployment-visible geometry."""
    trajectories = camera_local_candidate_trajectories
    if trajectories.ndim != 4:
        raise ValueError("camera_local_candidate_trajectories must be [B,G,H,3]")
    dummy = trajectories.new_zeros(trajectories.shape[:2])
    components = composite_flux_rewards(
        dummy, camera_point_goal, trajectories, config
    )
    values = resolve_composite_reward_config(config)
    # Keep the deployment rule unsaturated so candidates that make different
    # amounts of progress toward the same goal cannot collapse into a tie.
    rule_reward = (
        -values["goal_reward_weight"] * components["goal_distance_m"]
        - values["stop_penalty_weight"] * components["stop_penalty"]
    )
    components["rule_reward"] = rule_reward
    return components


__all__ = [
    "DEFAULT_COMPOSITE_REWARD_CONFIG",
    "camera_local_actions_to_trajectories",
    "composite_flux_rewards",
    "navigation_rule_rewards",
    "percentile_rank_utility",
    "resolve_composite_reward_config",
    "trajectory_smoothness_penalty",
]
