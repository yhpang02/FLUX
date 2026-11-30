from types import SimpleNamespace

import numpy as np

from CrowdSim.flux.closed_loop_metrics import ClosedLoopMetrics


class _Navigation:
    def __init__(self) -> None:
        self.config = SimpleNamespace(
            num_robots=2,
            num_humanoids=1,
            map_resolution=0.1,
            agent_radius=0.3,
            map_origin_xy=(0.0, 0.0),
        )
        self.obstacle_map = None
        self.paths_xy = [
            np.array([[9.0, 9.0], [10.0, 9.0]]),
            np.array([[0.0, 0.0], [2.0, 0.0]]),
            np.array([[0.0, 1.0], [0.0, 4.0]]),
        ]
        self.starts_xy = np.array([[9.0, 9.0], [0.0, 0.0], [0.0, 1.0]])
        self.goals_xy = np.array([[10.0, 9.0], [2.0, 0.0], [0.0, 4.0]])


def _positions(robot_0=(0.0, 0.0), robot_1=(0.0, 1.0)) -> np.ndarray:
    return np.array([[9.0, 9.0], robot_0, robot_1], dtype=np.float64)


def test_closed_loop_metrics_records_terminal_outcomes_and_spl() -> None:
    metrics = ClosedLoopMetrics(_Navigation(), simulation_dt=0.1)
    metrics.start_batch(_positions())
    metrics.observe(_positions(robot_0=(1.0, 0.0), robot_1=(0.0, 2.0)))
    metrics.observe(_positions(robot_0=(2.0, 0.0), robot_1=(0.0, 3.0)))
    metrics.finish(
        np.array([True, True]),
        {
            "reached": np.array([True, False]),
            "collision": np.array([False, True]),
            "timeout": np.array([False, False]),
            "stuck": np.array([False, False]),
            "distance_to_goal": np.array([0.0, 1.0]),
        },
    )

    summary = metrics.summary(seed=11)
    assert summary["episodes"] == 2
    assert summary["success_rate"] == 0.5
    assert summary["collision_rate"] == 0.5
    assert summary["spl"] == 0.5
    assert summary["episode_records"][0]["path_length_m"] == 2.0
    assert summary["episode_records"][0]["time_s"] == 0.2
    assert summary["episode_records"][0]["min_static_clearance_m"] is None


def test_trial_restart_preserves_completed_and_counts_incomplete_episodes() -> None:
    metrics = ClosedLoopMetrics(_Navigation(), simulation_dt=0.1)
    metrics.start_batch(_positions())
    metrics.observe(_positions(robot_0=(0.5, 0.0)))
    metrics.finish(
        np.array([True, False]),
        {
            "reached": np.array([True, False]),
            "collision": np.array([False, False]),
            "timeout": np.array([False, False]),
            "stuck": np.array([False, False]),
            "distance_to_goal": np.array([1.5, 3.0]),
        },
    )
    metrics.restart_episodes([0], _positions(robot_0=(0.0, 0.0)))
    metrics.restart_episodes(
        range(2), _positions(), count_incomplete=True
    )

    summary = metrics.summary(seed=7)
    assert summary["episodes"] == 1
    assert summary["incomplete_episodes"] == 1
