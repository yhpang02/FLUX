from __future__ import annotations

import pytest
import torch

from CrowdSim.flux.rewards.composite_reward import (
    composite_flux_rewards,
    percentile_rank_utility,
    resolve_composite_reward_config,
)
from CrowdSim.utils.config_loader import load_config


def _stop_biased_candidates() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    raw_scores = torch.tensor([[10.0, 9.0, 0.0, -1.0]])
    camera_point_goal = torch.tensor([[2.0, 0.0, 0.0]])
    trajectories = torch.zeros(1, 4, 4, 3)
    trajectories[0, 1, :, 0] = torch.linspace(0.25, 1.0, 4)
    trajectories[0, 2, :, 0] = torch.linspace(0.5, 2.0, 4)
    trajectories[0, 3, :, 0] = torch.linspace(-0.25, -1.0, 4)
    return raw_scores, camera_point_goal, trajectories


def test_percentile_reward_has_fixed_scale_and_is_affine_invariant() -> None:
    raw_scores, _, _ = _stop_biased_candidates()
    utility, ranks = percentile_rank_utility(raw_scores)
    shifted_utility, shifted_ranks = percentile_rank_utility(raw_scores * 100 + 37)
    torch.testing.assert_close(utility, shifted_utility)
    torch.testing.assert_close(ranks, shifted_ranks)
    assert float(utility.min()) == -1.0
    assert float(utility.max()) == 1.0


def test_composite_reward_balances_preference_progress_and_stop() -> None:
    raw_scores, camera_point_goal, trajectories = _stop_biased_candidates()
    shaped = composite_flux_rewards(
        raw_scores, camera_point_goal, trajectories
    )
    assert int(shaped["raw_reward"].argmax(dim=1)) == 0
    assert int(shaped["composite_reward"].argmax(dim=1)) == 1
    assert float(shaped["stop_penalty"][0, 0]) == 1.0
    assert float(shaped["goal_reward"][0, 1]) == 1.0


def test_stop_penalty_is_disabled_inside_goal_tolerance() -> None:
    raw_scores = torch.tensor([[1.0, 0.0]])
    goals = torch.tensor([[0.2, 0.0, 0.0]])
    trajectories = torch.zeros(1, 2, 4, 3)
    shaped = composite_flux_rewards(raw_scores, goals, trajectories)
    torch.testing.assert_close(shaped["stop_penalty"], torch.zeros(1, 2))


def test_percentile_reward_assigns_equal_scores_equal_utility() -> None:
    utility, ranks = percentile_rank_utility(torch.zeros(2, 4))
    torch.testing.assert_close(utility, torch.zeros(2, 4))
    torch.testing.assert_close(ranks, torch.full((2, 4), 1.5))


def test_reward_config_rejects_negative_weights() -> None:
    with pytest.raises(ValueError, match="cannot be negative"):
        resolve_composite_reward_config({"smoothness_weight": -0.1})


def test_smoothness_penalizes_a_zigzag_more_than_a_straight_path() -> None:
    raw_scores = torch.zeros(1, 2)
    goals = torch.tensor([[2.0, 0.0, 0.0]])
    trajectories = torch.zeros(1, 2, 5, 3)
    trajectories[0, 0, :, 0] = torch.linspace(0.0, 2.0, 5)
    trajectories[0, 1, :, 0] = torch.linspace(0.0, 2.0, 5)
    trajectories[0, 1, :, 1] = torch.tensor([0.0, 0.4, -0.4, 0.4, 0.0])
    shaped = composite_flux_rewards(raw_scores, goals, trajectories)
    assert shaped["smoothness_penalty"][0, 0] < shaped["smoothness_penalty"][0, 1]
    assert shaped["composite_reward"][0, 0] > shaped["composite_reward"][0, 1]


def test_static_obstacle_clearance_penalizes_close_trajectories() -> None:
    raw_scores = torch.zeros(1, 2)
    goals = torch.tensor([[2.0, 0.0, 0.0]])
    trajectories = torch.zeros(1, 2, 4, 3)
    clearance = torch.tensor([[0.0, 1.0]])
    shaped = composite_flux_rewards(
        raw_scores,
        goals,
        trajectories,
        {"static_obstacle_weight": 1.0},
        static_obstacle_clearance_m=clearance,
    )
    torch.testing.assert_close(
        shaped["static_obstacle_penalty"], torch.tensor([[1.0, 0.0]])
    )
    assert shaped["composite_reward"][0, 0] < shaped["composite_reward"][0, 1]


def test_training_and_deployment_share_reward_shaping_config() -> None:
    common = load_config("CrowdSim/config/common/flux_composite_reward.yaml")
    training = load_config("CrowdSim/config/train/flux_offline_grpo.yaml")
    policy = load_config("CrowdSim/config/eval/flux_policy.yaml")
    benchmark = load_config("CrowdSim/config/eval/flux_benchmark.yaml")
    expected = training["train"]["reward_shaping"]
    assert expected == common
    assert policy["model"]["reward_shaping"] == expected
    assert benchmark["model"]["reward_shaping"] == expected
