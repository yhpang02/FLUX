import numpy as np

from CrowdSim.flux.rewards.static_obstacle_reward import (
    build_static_clearance_map,
    sample_static_trajectory_clearance,
)


def test_static_clearance_map_and_trajectory_sampling() -> None:
    obstacles = np.zeros((7, 7), dtype=np.uint8)
    obstacles[3, 3] = 1
    clearance = build_static_clearance_map(
        obstacles, map_resolution=1.0, agent_radius=0.0
    )
    trajectories = np.array([
        [[0.0, 6.0], [1.0, 6.0]],
        [[2.0, 3.0], [3.0, 3.0]],
    ])
    result = sample_static_trajectory_clearance(
        trajectories,
        clearance,
        map_origin_xy=(0.0, 0.0),
        map_resolution=1.0,
    )
    assert result[0] > 0.0
    assert result[1] == 0.0
