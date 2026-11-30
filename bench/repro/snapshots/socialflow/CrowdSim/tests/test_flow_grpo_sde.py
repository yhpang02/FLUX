import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from CrowdSim.flow.flow_policy import (
    FlowTrajectoryPolicy,
    integrate_normalized_actions_midpoint,
    integrate_normalized_actions_midpoint_numpy,
)
from CrowdSim.flow.sde_policy import (
    SDEFlowPolicy,
    flow_sde_step_with_logprob,
)


def _upstream_reference(
    velocity: torch.Tensor,
    timestep: torch.Tensor,
    sample: torch.Tensor,
    next_sample: torch.Tensor,
    *,
    num_steps: int,
    noise_level: float,
):
    """Literal upstream equation with navigation's direction mapping."""
    sigma = (1.0 - timestep).reshape(-1, 1, 1)
    sigma_next = (sigma - 1.0 / num_steps).clamp_min(0.0)
    dt = sigma_next - sigma
    sigma_max = 1.0 - 1.0 / num_steps
    denominator_sigma = torch.where(
        sigma == 1,
        torch.as_tensor(sigma_max, dtype=sigma.dtype),
        sigma,
    )
    std_dev_t = torch.sqrt(sigma / (1.0 - denominator_sigma)) * noise_level
    model_output = -velocity
    mean = (
        sample * (1.0 + std_dev_t**2 / (2.0 * sigma) * dt)
        + model_output
        * (1.0 + std_dev_t**2 * (1.0 - sigma) / (2.0 * sigma))
        * dt
    )
    transition_std = std_dev_t * torch.sqrt(-dt)
    element_log_prob = (
        -((next_sample - mean) ** 2) / (2.0 * transition_std**2)
        - torch.log(transition_std)
        - math.log(math.sqrt(2.0 * math.pi))
    )
    return mean, element_log_prob.mean(dim=(-2, -1))


def test_navigation_sde_matches_upstream_equation():
    torch.manual_seed(7)
    sample = torch.randn(3, 6, 2)
    velocity = torch.randn_like(sample)
    timestep = torch.tensor([0.0, 0.2, 0.6])
    next_sample = torch.randn_like(sample)

    _, actual_log_prob, actual_mean, _ = flow_sde_step_with_logprob(
        velocity,
        timestep,
        sample,
        num_steps=5,
        noise_level=0.7,
        next_sample=next_sample,
    )
    expected_mean, expected_log_prob = _upstream_reference(
        velocity,
        timestep,
        sample,
        next_sample,
        num_steps=5,
        noise_level=0.7,
    )

    torch.testing.assert_close(actual_mean, expected_mean)
    torch.testing.assert_close(actual_log_prob, expected_log_prob)


def test_rollout_log_prob_is_exactly_recomputable():
    torch.manual_seed(11)
    sample = torch.randn(4, 8, 2)
    velocity = torch.randn_like(sample)
    timestep = torch.full((4,), 0.4)

    next_sample, old_log_prob, _, _ = flow_sde_step_with_logprob(
        velocity,
        timestep,
        sample,
        num_steps=5,
        noise_level=0.7,
    )
    _, new_log_prob, _, _ = flow_sde_step_with_logprob(
        velocity,
        timestep,
        sample,
        num_steps=5,
        noise_level=0.7,
        next_sample=next_sample,
    )

    torch.testing.assert_close(new_log_prob, old_log_prob, rtol=0.0, atol=0.0)


def test_group_advantage_matches_population_normalization():
    rewards = torch.tensor([[1.0, 2.0, 3.0], [4.0, 4.0, 4.0]])
    advantages = SDEFlowPolicy.group_advantages(rewards, adv_clip_max=5.0)

    expected_first = (
        rewards[0] - rewards[0].mean()
    ) / (rewards[0].std(unbiased=False) + 1e-4)
    torch.testing.assert_close(advantages[0], expected_first)
    torch.testing.assert_close(advantages[1], torch.zeros(3))


def test_midpoint_integration_matches_robot_drive():
    actions = torch.tensor([[[1.0, 1.0], [1.0, 1.0]]])
    actual = integrate_normalized_actions_midpoint(actions, 1.0, 1.0, 1.0)
    expected = torch.tensor(
        [[
            [math.cos(0.5), math.sin(0.5)],
            [math.cos(0.5) + math.cos(1.5), math.sin(0.5) + math.sin(1.5)],
        ]]
    )
    torch.testing.assert_close(actual, expected)

    actual_numpy = integrate_normalized_actions_midpoint_numpy(
        actions.numpy(),
        1.0,
        1.0,
        1.0,
    )
    np.testing.assert_allclose(actual_numpy, expected.numpy(), rtol=1e-6, atol=1e-6)


class _RewardNav:
    def __init__(
        self,
        positions: np.ndarray,
        velocities: np.ndarray,
        *,
        num_humanoids: int,
        previous_action: tuple[float, float] = (0.0, 0.0),
    ):
        self._positions = positions.astype(np.float32)
        self._velocities = velocities.astype(np.float32)
        num_robots = len(positions) - num_humanoids
        self.config = SimpleNamespace(
            num_humanoids=num_humanoids,
            num_robots=num_robots,
            rl_max_linear_velocity=1.0,
            rl_max_angular_velocity=1.0,
        )
        self.goals_xy = np.zeros_like(self._positions)
        self._robot_rl_actions = np.broadcast_to(
            np.asarray(previous_action, dtype=np.float32),
            (num_robots, 2),
        ).copy()

    def _read_agent_state(self):
        return self._positions.copy(), self._velocities.copy()

    def _robot_yaws(self):
        return np.zeros(self.config.num_robots, dtype=np.float32)

    @staticmethod
    def _dt():
        return 1.0

    @staticmethod
    def _min_static_obstacle_dist(_position, radius):
        return radius


def test_rule_reward_penalizes_first_action_jump_separately():
    nav = _RewardNav(
        np.array([[0.0, 0.0]]),
        np.array([[0.0, 0.0]]),
        num_humanoids=0,
        previous_action=(0.5, 0.0),
    )
    trajectories = torch.tensor(
        [[
            [[0.5, 0.0], [0.5, 0.0]],
            [[1.0, 0.0], [1.0, 0.0]],
        ]]
    )
    rewards = SDEFlowPolicy.trajectory_reward(
        None,
        trajectories,
        nav,
        w_goal=0.0,
        w_wall=0.0,
        w_smooth=0.0,
        w_first_action=1.0,
        w_agent=0.0,
        dt=1.0,
    )
    torch.testing.assert_close(rewards, torch.tensor([[0.0, -0.5]]))


def test_rule_reward_components_sum_to_total():
    nav = _RewardNav(
        np.array([[2.0, 0.0], [0.0, 0.0]]),
        np.array([[-0.5, 0.0], [0.0, 0.0]]),
        num_humanoids=1,
        previous_action=(0.25, 0.1),
    )
    trajectories = torch.tensor(
        [[
            [[0.5, 0.0], [0.6, 0.1]],
            [[0.1, -0.2], [0.2, -0.1]],
        ]]
    )
    rewards, components = SDEFlowPolicy.trajectory_reward(
        None,
        trajectories,
        nav,
        w_goal=1.0,
        w_wall=0.5,
        w_smooth=0.1,
        w_first_action=0.02,
        w_agent=1.0,
        agent_distance=1.5,
        dt=1.0,
        return_components=True,
    )
    assert set(components) == {
        "goal", "wall", "smooth", "first_action", "agent",
    }
    for component in components.values():
        assert component.shape == rewards.shape == (1, 2)
    torch.testing.assert_close(
        rewards,
        torch.stack(tuple(components.values())).sum(dim=0),
    )


def test_rule_reward_linearly_predicts_dynamic_agents():
    nav = _RewardNav(
        np.array([[2.0, 0.0], [0.0, 0.0]]),
        np.array([[-1.0, 0.0], [0.0, 0.0]]),
        num_humanoids=1,
    )
    trajectories = torch.zeros(1, 1, 2, 2)
    rewards = SDEFlowPolicy.trajectory_reward(
        None,
        trajectories,
        nav,
        w_goal=0.0,
        w_wall=0.0,
        w_smooth=0.0,
        w_first_action=0.0,
        w_agent=1.0,
        agent_distance=1.5,
        dt=1.0,
    )
    torch.testing.assert_close(rewards, torch.tensor([[-2.0]]))


def test_checkpoint_architecture_mismatch_is_rejected():
    flow = FlowTrajectoryPolicy(
        obs_dim=5,
        vector_obs_dim=5,
        depth_enabled=False,
        rgb_enabled=False,
        horizon=2,
        decoder_dim=32,
        decoder_layers=1,
        num_neighbors=1,
    )
    checkpoint = {
        "schema_version": 7,
        "architecture": flow.checkpoint_architecture(),
        "model": flow.state_dict(),
    }
    flow.validate_checkpoint(checkpoint, "memory.pt")

    checkpoint["architecture"] = {
        **checkpoint["architecture"],
        "horizon": 3,
    }
    with pytest.raises(ValueError, match="architecture mismatch"):
        flow.validate_checkpoint(checkpoint, "memory.pt")


def test_checkpoint_rejects_pre_latent_action_schema():
    flow = FlowTrajectoryPolicy(
        obs_dim=5,
        vector_obs_dim=5,
        depth_enabled=False,
        rgb_enabled=False,
        horizon=3,
        decoder_dim=32,
        decoder_layers=2,
        num_neighbors=1,
    )
    architecture = flow.checkpoint_architecture()
    early_v2_architecture = {
        key: architecture[key]
        for key in ("num_neighbors", "neighbor_dim", "vector_input_dim")
    }
    checkpoint = {
        "schema_version": 2,
        "architecture": early_v2_architecture,
        "model": flow.state_dict(),
    }

    with pytest.raises(ValueError, match="predates the FLUX-style causal decoder"):
        flow.validate_checkpoint(checkpoint, "early_v2.pt")
