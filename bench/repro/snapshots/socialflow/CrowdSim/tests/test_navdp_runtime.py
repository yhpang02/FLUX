import math
from functools import partial

import numpy as np
import torch

from CrowdSim.navdp.navdp_runtime import (
    FixedPeriodControlClock,
    OfficialNavDPMPC,
    RGBHistory,
    camera_pose_from_robot,
    camera_local_trajectories_to_world,
    clear_reset_actions,
    official_stop_trajectory,
    world_goals_to_camera_frame,
)


def test_fixed_period_control_clock_matches_official_navdp_timing():
    clock = FixedPeriodControlClock(period=0.15, simulation_dt=1.0 / 30.0)
    ticks = [step for step in range(46) if clock.step()]
    assert ticks[:7] == [0, 5, 9, 14, 18, 23, 27]
    # Ten 0.15-second intervals occupy exactly 1.5 simulated seconds.
    assert ticks[10] == 45


def test_fixed_period_control_clock_force_restarts_period():
    clock = FixedPeriodControlClock(period=0.15, simulation_dt=1.0 / 30.0)
    assert clock.step()
    assert not clock.step()
    assert clock.step(force=True)
    assert not clock.step()


def test_fixed_period_control_clock_runs_25hz_on_30hz_simulation():
    clock = FixedPeriodControlClock(period=0.04, simulation_dt=1.0 / 30.0)
    ticks = [step for step in range(30) if clock.step()]
    assert len(ticks) == 25


def test_navdp_25hz_clock_contract_is_exact_integer_steps():
    history = FixedPeriodControlClock(period=0.16, simulation_dt=0.04)
    mpc = FixedPeriodControlClock(period=0.08, simulation_dt=0.04)
    assert [step for step in range(12) if history.step()] == [0, 4, 8]
    assert [step for step in range(12) if mpc.step()] == [0, 2, 4, 6, 8, 10]


def _rgb(red: int, green: int) -> torch.Tensor:
    frames = torch.zeros(2, 3, 224, 224, dtype=torch.uint8)
    frames[0, 0] = red
    frames[1, 1] = green
    return frames


def test_rgb_history_is_independent_and_zero_padded():
    history = RGBHistory(2)
    first = history.push(_rgb(10, 20))
    assert first.shape == (2, 8, 3, 224, 224)
    assert torch.count_nonzero(first[:, :-1]) == 0
    assert first[0, -1, 0, 0, 0].item() == 10
    assert first[1, -1, 1, 0, 0].item() == 20

    history.reset(np.asarray([True, False]))
    second = history.push(_rgb(30, 40))
    assert torch.count_nonzero(second[0, :-1]) == 0
    assert second[0, -1, 0, 0, 0].item() == 30
    assert second[1, -2, 1, 0, 0].item() == 20
    assert second[1, -1, 1, 0, 0].item() == 40


def test_world_goal_transform_uses_forward_left_axes_and_clips():
    world_camera_position_xy = np.asarray(
        [[2.0, 1.0], [0.0, 0.0]], dtype=np.float32
    )
    world_camera_yaw = np.asarray([math.pi / 2, 0.0], dtype=np.float32)
    world_goal_xy = np.asarray([[1.0, 6.0], [-3.0, 20.0]], dtype=np.float32)
    camera_point_goal = world_goals_to_camera_frame(
        world_camera_position_xy, world_camera_yaw, world_goal_xy
    )
    torch.testing.assert_close(
        camera_point_goal[0], torch.tensor([5.0, 1.0, 0.0]), atol=1e-5, rtol=0
    )
    torch.testing.assert_close(
        camera_point_goal[1], torch.tensor([0.0, 10.0, 0.0])
    )


def test_world_goal_transform_uses_camera_origin() -> None:
    world_camera_position_xy = np.asarray([[2.0, 3.25]], dtype=np.float32)
    world_camera_yaw = np.asarray([math.pi / 2], dtype=np.float32)
    world_goal_xy = np.asarray([[2.0, 5.0]], dtype=np.float32)
    camera_point_goal = world_goals_to_camera_frame(
        world_camera_position_xy, world_camera_yaw, world_goal_xy
    )
    torch.testing.assert_close(
        camera_point_goal[0], torch.tensor([1.75, 0.0, 0.0]), atol=1e-5, rtol=0
    )


def test_official_camera_trajectory_transform():
    trajectory = np.asarray([[[1.0, 0.5, 0.0], [2.0, 0.0, 0.0]]])
    position = np.asarray([[3.0, 4.0, 0.6]])
    rotation = np.asarray([[[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]])
    world = camera_local_trajectories_to_world(trajectory, position, rotation)
    np.testing.assert_allclose(world, [[[2.5, 5.0], [3.0, 6.0]]])


def test_camera_pose_and_world_trajectory_follow_moving_robot():
    mount = np.asarray([0.25, 0.0, 0.6])
    local = np.asarray([[[1.0, 0.0, 0.0]]])

    first_position, first_rotation, _ = camera_pose_from_robot(
        np.asarray([[1.0, 2.0]]), np.asarray([0.0]), mount
    )
    second_position, second_rotation, _ = camera_pose_from_robot(
        np.asarray([[3.0, 4.0]]), np.asarray([math.pi / 2]), mount
    )
    first_world = camera_local_trajectories_to_world(
        local, first_position, first_rotation
    )
    second_world = camera_local_trajectories_to_world(
        local, second_position, second_rotation
    )
    np.testing.assert_allclose(first_position, [[1.25, 2.0, 0.6]], atol=1e-7)
    np.testing.assert_allclose(second_position, [[3.0, 4.25, 0.6]], atol=1e-7)
    np.testing.assert_allclose(first_world, [[[2.25, 2.0]]], atol=1e-7)
    np.testing.assert_allclose(second_world, [[[3.0, 5.25]]], atol=1e-7)


def test_shared_mpc_wrapper_executes_selected_control_and_normalizes():
    created = []

    class FakeMPC:
        def __init__(self, trajectory, **kwargs):
            created.append((trajectory, kwargs))

        def solve(self, state):
            controls = np.asarray([[0.1, -0.1], [0.25, 0.5], [0.4, 0.0]])
            return controls, np.zeros((4, 3))

    controller = OfficialNavDPMPC(
        horizon=15,
        max_linear_velocity=0.5,
        max_angular_velocity=0.5,
        control_index=1,
        mpc_factory=FakeMPC,
    )
    controller.set_reference_world_camera_trajectories(
        np.zeros((2, 24, 2))
    )
    action = controller(
        np.zeros((2, 2)), np.zeros(2), device=torch.device("cpu")
    )
    torch.testing.assert_close(action, torch.tensor([[0.5, 1.0], [0.5, 1.0]]))
    assert controller.last_predicted_world_camera_states.shape == (2, 4, 3)
    assert len(created) == 2
    assert created[0][1] == {
        "N": 15, "v_max": 0.5, "w_max": 0.5,
    }


def test_trajectory_trend_resamples_016_waypoints_to_008_mpc_reference():
    created = []

    class FakeMPC:
        def __init__(self, trajectory, **kwargs):
            created.append(np.asarray(trajectory))

    controller = OfficialNavDPMPC(
        horizon=24,
        max_linear_velocity=1.0,
        max_angular_velocity=1.0,
        control_index=0,
        trajectory_dt=0.16,
        prediction_dt=0.08,
        mpc_factory=FakeMPC,
    )
    source = np.zeros((1, 24, 2), dtype=np.float64)
    source[0, :, 0] = np.arange(24)
    controller.set_reference_world_camera_trajectories(source)
    assert created[0].shape == (48, 2)
    np.testing.assert_allclose(
        created[0][:5, 0], [0.0, 0.0, 0.5, 1.0, 1.5]
    )


def test_navdp_defaults_to_shared_trajectory_trend_mpc():
    from CrowdSim.mpc.trajectory_tracking import TrajectoryTrendMPCController

    controller = OfficialNavDPMPC(
        horizon=15,
        max_linear_velocity=0.5,
        max_angular_velocity=0.5,
        control_index=0,
    )
    assert isinstance(controller.mpc_factory, partial)
    assert controller.mpc_factory.func is TrajectoryTrendMPCController


def test_official_navdp_mode_selects_exact_released_tracker_preset():
    from CrowdSim.mpc.trajectory_tracking import OfficialNavDPMPCController

    controller = OfficialNavDPMPC(
        controller_type="official_navdp",
        horizon=24,
        max_linear_velocity=0.5,
        max_angular_velocity=0.5,
        control_index=0,
        prediction_dt=0.2,
        heading_weight=2.0,
        angular_control_weight=0.05,
    )
    assert isinstance(controller.mpc_factory, partial)
    assert controller.mpc_factory.func is OfficialNavDPMPCController
    assert controller.horizon == 15
    assert controller.control_index == 1
    assert controller.prediction_dt == 0.2
    assert controller.heading_weight == 0.0
    assert controller.angular_control_weight == 0.15
    assert controller.reference_gap == 3
    assert controller.interpolation_ratio == 50


def test_shared_mpc_rejects_unknown_controller_type():
    try:
        OfficialNavDPMPC(
            controller_type="unknown",
            horizon=15,
            max_linear_velocity=0.5,
            max_angular_velocity=0.5,
            control_index=0,
        )
    except ValueError as error:
        assert "official_navdp or trajectory_trend" in str(error)
    else:
        raise AssertionError("unknown controller type was accepted")


def test_official_mpc_wrapper_resolves_again_from_latest_pose():
    solved_states = []

    class FakeMPC:
        def __init__(self, trajectory, **kwargs):
            pass

        def solve(self, state):
            solved_states.append(state.copy())
            controls = np.asarray([[0.0, 0.0], [0.25, state[2]]])
            return controls, np.zeros((3, 3))

    controller = OfficialNavDPMPC(
        horizon=15,
        max_linear_velocity=0.5,
        max_angular_velocity=0.5,
        control_index=1,
        mpc_factory=FakeMPC,
    )
    controller.set_reference_world_camera_trajectories(
        np.zeros((1, 24, 2))
    )
    first = controller(
        np.asarray([[1.0, 2.0]]), np.asarray([0.1]), device=torch.device("cpu")
    )
    second = controller(
        np.asarray([[1.2, 2.1]]), np.asarray([0.2]), device=torch.device("cpu")
    )

    np.testing.assert_allclose(solved_states, [[1.0, 2.0, 0.1], [1.2, 2.1, 0.2]])
    assert controller.last_predicted_world_camera_states.shape == (1, 3, 3)
    torch.testing.assert_close(first, torch.tensor([[0.5, 0.2]]))
    torch.testing.assert_close(second, torch.tensor([[0.5, 0.4]]))


def test_official_stop_threshold_postprocessing():
    camera_local_selected_trajectory = torch.ones(2, 24, 3)
    camera_local_selected_trajectory[0, :, 1] = -2.0
    stopped = official_stop_trajectory(
        camera_local_selected_trajectory,
        torch.full((2, 8), -4.0),
        threshold=-3.0,
    )
    assert torch.count_nonzero(stopped[:, :, 0]) == 0
    assert torch.equal(stopped[:, :, 1], -torch.ones(2, 24))
    unchanged = official_stop_trajectory(
        camera_local_selected_trajectory, torch.zeros(2, 8), threshold=-3.0
    )
    assert unchanged is camera_local_selected_trajectory


def test_reset_actions_accepts_tensor_created_in_inference_mode():
    with torch.inference_mode():
        inference_actions = torch.ones(3, 2)
    cleared = clear_reset_actions(
        inference_actions, np.asarray([False, True, False])
    )
    torch.testing.assert_close(
        cleared,
        torch.tensor([[1.0, 1.0], [0.0, 0.0], [1.0, 1.0]]),
    )
    # The returned tensor supports ordinary in-place runtime updates.
    cleared[0] = 0.0
