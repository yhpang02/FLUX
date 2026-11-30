from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch

from CrowdSim.navdp.build_navdp_dataset import _validate_episode
from CrowdSim.vo.vo_policy import MODE_NAMES, VOMultimodalPolicy, rollout_unicycle


def test_unicycle_rollout_straight_and_left() -> None:
    start = torch.zeros(1, 2)
    yaw = torch.zeros(1)
    linear = torch.tensor([[1.0, 1.0]])
    angular = torch.tensor([[0.0, 1.0]])
    trajectory = rollout_unicycle(
        start, yaw, linear, angular, horizon=2, dt=0.1
    )
    torch.testing.assert_close(
        trajectory[0, 0, :, 0], torch.tensor([0.1, 0.2])
    )
    torch.testing.assert_close(
        trajectory[0, 0, :, 1], torch.zeros(2)
    )
    assert trajectory[0, 1, -1, 1] > 0.0
    assert trajectory[0, 1, -1, 2] > 0.0


class _FakeManager:
    def __init__(self) -> None:
        self.config = SimpleNamespace(
            num_robots=4,
            num_humanoids=4,
            rl_max_linear_velocity=1.0,
            rl_max_angular_velocity=0.5,
            agent_radius=0.35,
            map_origin_xy=(-10.0, -10.0),
            map_resolution=0.1,
        )
        self.obstacle_map = np.zeros((200, 200), dtype=np.uint8)
        self.paths_xy = [
            np.asarray([[0.0, i * 2.0], [8.0, i * 2.0]], dtype=np.float32)
            for i in range(4)
        ] + [
            np.asarray([[0.0, i * 2.0], [8.0, i * 2.0]], dtype=np.float32)
            for i in range(4)
        ]
        self.waypoint_ids = np.ones(8, dtype=np.int64)

    def _current_waypoint(self, agent_id: int) -> np.ndarray:
        robot_id = agent_id - self.config.num_humanoids
        return np.asarray([8.0, robot_id * 2.0], dtype=np.float32)


def test_policy_returns_parallel_normalized_actions_and_modes() -> None:
    manager = _FakeManager()
    policy = VOMultimodalPolicy(
        {"horizon": 8, "trajectory_dt": 0.16, "action_smoothing": 0.0},
        device="cpu",
    )
    policy.initialize(manager)
    robot_xy = np.asarray([[0.0, i * 2.0] for i in range(4)], np.float32)
    human_xy = robot_xy + np.asarray([2.0, 0.0], np.float32)
    positions = np.concatenate((human_xy, robot_xy), axis=0)
    velocities = np.zeros_like(positions)
    actions, modes = policy.act(
        positions=positions,
        velocities=velocities,
        robot_yaws=np.zeros(4, np.float32),
        goals=np.asarray([[8.0, i * 2.0] for i in range(4)], np.float32),
        nav_manager=manager,
    )
    assert actions.shape == (4, 2)
    assert modes.shape == (4,)
    assert torch.isfinite(actions).all()
    assert bool(((actions[:, 0] >= 0.0) & (actions[:, 0] <= 1.0)).all())
    assert bool((actions[:, 1].abs() <= 1.0).all())
    assert set(modes.tolist()).issubset(set(range(len(MODE_NAMES))))


def test_candidate_bank_has_eight_variants_per_mode() -> None:
    manager = _FakeManager()
    policy = VOMultimodalPolicy(device="cpu")
    policy.initialize(manager)
    linear, angular, modes = policy._candidate_controls(batch=4)
    assert linear.shape == angular.shape == (4, 32)
    assert torch.bincount(modes, minlength=4).tolist() == [8, 8, 8, 8]


def test_candidate_bank_is_centered_on_route_steering() -> None:
    manager = _FakeManager()
    policy = VOMultimodalPolicy(device="cpu")
    policy.initialize(manager)
    base = torch.tensor([0.2, -0.2])
    _, angular, _ = policy._candidate_controls(batch=2, base_angular=base)
    assert angular[0, :8].mean() > 0.15
    assert angular[1, :8].mean() < -0.15


def test_reset_rotates_episode_mode_assignment() -> None:
    manager = _FakeManager()
    policy = VOMultimodalPolicy(device="cpu")
    policy.initialize(manager)
    before = policy.episode_ids.copy()
    policy.step_ids[:] = 12
    policy.reset(np.asarray([1, 3]))
    np.testing.assert_array_equal(policy.episode_ids, before + [0, 1, 0, 1])
    np.testing.assert_array_equal(policy.step_ids, [12, 0, 12, 0])


def test_policy_turns_in_place_when_route_is_behind() -> None:
    manager = _FakeManager()
    policy = VOMultimodalPolicy(
        {"horizon": 8, "trajectory_dt": 0.16, "action_smoothing": 0.0},
        device="cpu",
    )
    policy.initialize(manager)
    robot_xy = np.asarray([[0.0, i * 2.0] for i in range(4)], np.float32)
    human_xy = robot_xy + np.asarray([50.0, 0.0], np.float32)
    actions, _ = policy.act(
        positions=np.concatenate((human_xy, robot_xy), axis=0),
        velocities=np.zeros((8, 2), dtype=np.float32),
        robot_yaws=np.full(4, np.pi, dtype=np.float32),
        goals=np.asarray([[8.0, i * 2.0] for i in range(4)], np.float32),
        nav_manager=manager,
    )
    torch.testing.assert_close(actions[:, 0], torch.zeros(4), atol=1e-6, rtol=0)
    assert bool((actions[:, 1].abs() > 0.5).all())


def test_navdp_episode_validation_ignores_vo_mode_channel() -> None:
    length = 2
    episode = {
        "rgb": torch.zeros(length, 3, 224, 224, dtype=torch.uint8),
        "depth": torch.zeros(length, 224, 224, dtype=torch.float16),
        "mode": torch.tensor([1, 2], dtype=torch.int8),
        "world": {
            "robot_xy": np.zeros((length, 2), dtype=np.float32),
            "yaw": np.zeros(length, dtype=np.float32),
            "goal_xy": np.ones((length, 2), dtype=np.float32),
        },
    }
    assert _validate_episode(episode, 0) == length
