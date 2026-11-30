import numpy as np
import torch

from CrowdSim.bev_cfm.bev_cfm_dataset import TRAJECTORY_HORIZON
from CrowdSim.bev_cfm.bev_cfm_runtime import (
    FixedPeriodControlClock,
    robot_trajectories_to_world,
    score_trajectories,
    trajectory_turn_metrics,
)


def test_robot_trajectory_transform_uses_forward_left_frame() -> None:
    local = np.asarray([[[1.0, 0.0], [1.0, 1.0]]])
    world = robot_trajectories_to_world(local, np.asarray([[2.0, 3.0]]), np.asarray([np.pi / 2]))
    np.testing.assert_allclose(world, [[[2.0, 4.0], [1.0, 4.0]]], atol=1e-6)


def test_clock_has_no_integer_ratio_requirement() -> None:
    clock = FixedPeriodControlClock(0.15, 1 / 30)
    ticks = [index for index in range(30) if clock.step()]
    assert ticks[:4] == [0, 5, 9, 14]


def test_planning_and_render_clocks_are_independent() -> None:
    planning = FixedPeriodControlClock(0.3, 1 / 30)
    rendering = FixedPeriodControlClock(0.1, 1 / 30)
    planning_ticks = []
    render_ticks = []
    for step in range(30):
        if planning.step():
            planning_ticks.append(step)
        if rendering.step():
            render_ticks.append(step)
    assert planning_ticks == [0, 9, 18, 27]
    assert render_ticks == list(range(0, 30, 3))


def test_candidate_collision_is_penalized() -> None:
    trajectories = torch.tensor([[[[0.5, 0.0], [1.0, 0.0]], [[0.5, 1.0], [1.0, 1.0]]]])
    scores = score_trajectories(
        trajectories, torch.tensor([[2.0, 0.0]]),
        torch.tensor([[[0.125, 0.0, 1.0, 0.0, 0.0]]]), torch.tensor([[True]]),
        trajectory_dt=0.1, neighbor_radius=4.0, max_linear_velocity=10.0,
        safety_distance=0.8, collision_distance=0.4, progress_weight=1.0,
        safety_weight=1.0, smoothness_weight=0.0, feasibility_weight=0.0,
        collision_penalty=100.0,
    )
    assert scores[0, 1] > scores[0, 0]


def test_depth_bev_static_collision_is_penalized() -> None:
    trajectories = torch.tensor(
        [[[[0.5, 0.0], [1.0, 0.0]], [[0.5, 1.0], [1.0, 1.0]]]]
    )
    geometry = torch.zeros(1, 3, 64, 64)
    # Robot-local (x=0.75m, y=0m) in x=[-2,6], y=[-4,4].
    geometry[0, 0, 42, 32] = 1.0
    scores = score_trajectories(
        trajectories,
        torch.tensor([[2.0, 0.0]]),
        torch.zeros(1, 1, 5),
        torch.zeros(1, 1, dtype=torch.bool),
        trajectory_dt=0.1,
        neighbor_radius=4.0,
        max_linear_velocity=10.0,
        safety_distance=0.8,
        collision_distance=0.4,
        progress_weight=1.0,
        safety_weight=1.0,
        smoothness_weight=0.0,
        feasibility_weight=0.0,
        collision_penalty=100.0,
        geometry_bev=geometry,
        bev_x_range=(-2.0, 6.0),
        bev_y_range=(-4.0, 4.0),
        static_safety_distance=0.6,
        static_collision_distance=0.35,
        static_safety_weight=4.0,
        static_collision_penalty=100.0,
        static_samples_per_segment=4,
    )
    assert scores[0, 1] > scores[0, 0] + 90.0


def test_trajectory_turn_metrics_distinguish_straight_and_curved_paths() -> None:
    x = torch.arange(1, TRAJECTORY_HORIZON + 1, dtype=torch.float32) * 0.1
    straight = torch.stack((x, torch.zeros_like(x)), dim=-1)
    curved = torch.stack((x, 0.3 * (x / x[-1]).square()), dim=-1)
    metrics = trajectory_turn_metrics(
        torch.stack((straight, curved)), trajectory_dt=0.1
    )
    assert metrics["final_abs_lateral_m"][0] == 0
    assert metrics["final_abs_lateral_m"][1] > 0.25
    assert metrics["mean_abs_omega"][1] > metrics["mean_abs_omega"][0]


def test_trend_mpc_reacts_before_a_late_bend() -> None:
    from CrowdSim.mpc.trajectory_tracking import TrajectoryTrendMPCController

    x = np.arange(1, TRAJECTORY_HORIZON + 1, dtype=np.float64) * 0.1
    y = np.where(x < 0.5, 0.0, 0.5 * (x - 0.5) ** 2)
    controller = TrajectoryTrendMPCController(
        np.stack((x, y), axis=-1), N=TRAJECTORY_HORIZON, prediction_dt=0.1,
        v_max=1.0, w_max=1.0,
    )
    controls, _ = controller.solve(np.asarray([0.0, 0.0, 0.0]))
    assert controls[0, 1] > 0.1
