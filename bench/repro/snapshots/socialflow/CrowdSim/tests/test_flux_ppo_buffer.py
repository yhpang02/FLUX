from types import SimpleNamespace

import numpy as np
import torch

from CrowdSim.flux.clients.collect_ppo_environment_client import _collection_settings
from CrowdSim.flux.runtime.ppo_buffer import PPOEpisodeBuffer


def _message() -> dict:
    return {
        "robot_xy": np.array([[0.0, 0.0], [1.0, 0.0]]),
        "robot_yaw": np.array([0.0, 0.0]),
        "goal_xy": np.array([[2.0, 0.0], [3.0, 0.0]]),
        "humanoid_xy": np.array([[0.0, 2.0]]),
    }


def _append(buffer: PPOEpisodeBuffer) -> None:
    buffer.append(
        _message(),
        observations=torch.zeros(2, 5),
        neighbors=torch.zeros(2, 4, 5),
        neighbor_mask=torch.zeros(2, 4, dtype=torch.bool),
        depth=None,
        map_patch=None,
        rgb=None,
        actions=torch.zeros(2, 2),
    )


def test_ppo_episode_buffer_filters_each_robot_independently() -> None:
    buffer = PPOEpisodeBuffer(2, min_episode_len=2, only_success=True)
    _append(buffer)
    _append(buffer)
    saved = buffer.finish_terminals(
        np.array([True, True]), np.array([True, False])
    )

    assert len(saved) == 1
    assert len(buffer.completed) == 1
    assert buffer.completed[0]["obs"].shape == (2, 5)
    assert buffer.total_episodes == 2
    assert buffer.total_goals == 1
    assert buffer.discarded == 1


def test_collection_settings_balance_route_modes() -> None:
    config = {
        "navigation": {"num_robots": 2},
        "collection": {"collect_steps": 100},
    }
    args = SimpleNamespace(
        steps=None,
        fixed_route_episodes=None,
        route_repeats=None,
        episodes=20,
        route_guided=True,
        random_modes=False,
    )
    settings = _collection_settings(config, args)
    assert settings["steps"] == 100
    assert settings["target_episodes"] == 20
    assert not settings["repeat_robot_routes"]
