from __future__ import annotations

import numpy as np
import torch

from CrowdSim.flux.selection.depth_esdf import (
    DepthESDFConfig,
    DepthESDFMap,
    TrajectoryClearance,
)
from CrowdSim.flux.selection.mode_allocator import PriorModeAllocator
from CrowdSim.flux.models.trajectory_modes import MODE_COUNT
from CrowdSim.flux.selection.trajectory_selector import (
    TrajectoryCostSelector,
    SelectorConfig,
)


def test_prior_allocator_keeps_one_per_joint_mode_and_total_sixteen():
    allocator = PriorModeAllocator(total_candidates=16, minimum_per_mode=1)
    probabilities = torch.ones(2, MODE_COUNT)
    probabilities[0, 0] = 20.0
    counts, modes = allocator.allocate_probabilities(probabilities)
    assert counts.shape == (2, MODE_COUNT)
    assert modes.shape == (2, 16)
    assert bool((counts >= 1).all())
    assert counts.sum(dim=1).tolist() == [16, 16]
    assert counts[0, 0] > counts[0, 1:].max()
    torch.testing.assert_close(
        torch.stack([
            torch.bincount(row, minlength=MODE_COUNT) for row in modes
        ]),
        counts,
    )


def test_depth_esdf_detects_obstacle_on_forward_trajectory():
    depth = np.zeros((101, 101), dtype=np.float32)
    depth[48:53, 48:53] = 2.0
    intrinsic = np.array([
        [100.0, 0.0, 50.0],
        [0.0, 100.0, 50.0],
        [0.0, 0.0, 1.0],
    ])
    config = DepthESDFConfig(
        max_depth_m=4.0,
        voxel_size_m=0.1,
        grid_size=(20, 10, 40),
        grid_origin_m=(-1.0, -0.5, 0.0),
        pointcloud_downsample=1,
        obstacle_inflation_m=0.1,
        camera_height_m=0.3,
        query_height_m=0.3,
        max_query_points=20,
    )
    esdf = DepthESDFMap.from_depth(depth, intrinsic, config)
    trajectories = np.zeros((2, 20, 3), dtype=np.float32)
    trajectories[0, :, 0] = np.linspace(0.2, 3.0, 20)
    trajectories[1, :, 0] = np.linspace(0.2, 3.0, 20)
    trajectories[1, :, 1] = 0.8
    clearance = esdf.trajectory_clearance(trajectories)
    assert clearance.minimum_m[0] < 0.1


def test_debug_esdf_slice_draws_near_field_at_bottom():
    config = DepthESDFConfig(
        voxel_size_m=0.1,
        grid_size=(4, 3, 5),
        grid_origin_m=(-0.2, 0.0, 0.0),
        camera_height_m=0.2,
        query_height_m=0.1,
    )
    values = np.zeros(config.grid_size, dtype=np.float32)
    for forward_index in range(values.shape[2]):
        values[:, :, forward_index] = 0.1 * forward_index
    image = DepthESDFMap(values, config).debug_slice()
    assert image.shape == (5, 4)
    assert bool((image[0] > image[-1]).all())


def test_depth_esdf_filters_flat_floor_before_obstacle_inflation():
    height = width = 101
    focal = 80.0
    center = 50.0
    camera_height = 0.30
    rows = np.arange(height, dtype=np.float32)[:, None]
    below_horizon = rows > center
    depth = np.divide(
        camera_height * focal,
        rows - center,
        out=np.zeros_like(rows),
        where=below_horizon,
    )
    depth = np.broadcast_to(depth, (height, width)).copy()
    depth[(depth <= 0.0) | (depth > 4.0)] = 0.0
    intrinsic = np.array([
        [focal, 0.0, center],
        [0.0, focal, center],
        [0.0, 0.0, 1.0],
    ])
    config = DepthESDFConfig(
        max_depth_m=4.0,
        voxel_size_m=0.05,
        grid_size=(80, 30, 80),
        grid_origin_m=(-2.0, -0.5, 0.0),
        pointcloud_downsample=1,
        obstacle_inflation_m=0.20,
        # Deliberately wrong nominal height: adaptive plane estimation must
        # recover the actual 0.30 m floor from depth.
        camera_height_m=0.40,
        minimum_obstacle_height_m=0.05,
        query_height_m=0.15,
        max_query_points=24,
    )
    esdf = DepthESDFMap.from_depth(depth, intrinsic, config)
    assert esdf.ground_plane_estimated
    assert abs(float(esdf.ground_plane[2]) - camera_height) < 0.02
    trajectories = np.zeros((3, 24, 3), dtype=np.float32)
    trajectories[:, :, 0] = np.linspace(0.1, 3.5, 24)
    trajectories[0, :, 1] = -1.0
    trajectories[2, :, 1] = 1.0
    clearance = esdf.trajectory_clearance(trajectories)
    assert bool((clearance.minimum_m >= 0.1).all())

    depth_with_obstacle = depth.copy()
    depth_with_obstacle[46:56, 46:56] = 2.0
    obstacle_esdf = DepthESDFMap.from_depth(
        depth_with_obstacle, intrinsic, config
    )
    obstacle_clearance = obstacle_esdf.trajectory_clearance(trajectories)
    assert obstacle_esdf.ground_plane_estimated
    assert obstacle_clearance.minimum_m[1] < 0.1
    assert obstacle_clearance.minimum_m[0] > obstacle_clearance.minimum_m[1]
    assert obstacle_clearance.minimum_m[2] > obstacle_clearance.minimum_m[1]


def test_trajectory_clearance_ignores_shared_robot_start_segment():
    common = dict(
        voxel_size_m=0.1,
        grid_size=(10, 3, 20),
        grid_origin_m=(-0.5, 0.0, 0.0),
        camera_height_m=0.2,
        query_height_m=0.1,
        max_query_points=24,
    )
    values = np.ones(common["grid_size"], dtype=np.float32)
    values[:, :, :2] = -0.2
    trajectory = np.zeros((1, 24, 3), dtype=np.float32)
    trajectory[0, :, 0] = np.linspace(0.02, 1.5, 24)
    without_ignore = DepthESDFMap(
        values,
        DepthESDFConfig(
            **common, trajectory_start_ignore_distance_m=0.0
        ),
    ).trajectory_clearance(trajectory)
    with_ignore = DepthESDFMap(
        values,
        DepthESDFConfig(
            **common, trajectory_start_ignore_distance_m=0.20
        ),
    ).trajectory_clearance(trajectory)
    assert without_ignore.minimum_m[0] < 0.0
    assert with_ignore.minimum_m[0] >= 0.1


def test_unified_cost_combines_goal_and_clearance_costs():
    selector = TrajectoryCostSelector()
    trajectories = np.zeros((1, 3, 8, 3), dtype=np.float32)
    trajectories[0, :, :, 0] = np.linspace(0.1, 2.0, 8)
    clearance = TrajectoryClearance(
        minimum_m=np.array([0.0, 0.3, 0.2], dtype=np.float32),
    )
    result = selector.select_batch(
        trajectories,
        np.array([[0, 1, 2]]),
        np.array([[0.8, 0.5, 1.0]], dtype=np.float32),
        [clearance],
    )[0]
    assert result.selected_index == 1
    np.testing.assert_allclose(
        result.final_costs,
        np.array([4.8, 2.5, 11.0 / 3.0], dtype=np.float32),
    )


def test_unified_cost_handles_low_clearance_without_fallback():
    selector = TrajectoryCostSelector()
    trajectories = np.zeros((1, 3, 8, 3), dtype=np.float32)
    clearance = TrajectoryClearance(
        minimum_m=np.array([-0.2, 0.1, 0.3], dtype=np.float32),
    )
    result = selector.select_batch(
        trajectories,
        np.array([[0, 1, 2]]),
        np.array([[1.0, 0.5, 1.0]], dtype=np.float32),
        [clearance],
    )[0]
    assert result.selected_index == 2


def test_goal_cost_is_endpoint_distance():
    from CrowdSim.flux.benchmark.navdp_mode_benchmark import (
        cost_navigation_rule_candidates,
    )

    trajectories = torch.zeros(1, 3, 8, 3)
    trajectories[0, 0, :, 0] = torch.linspace(0.1, 1.0, 8)
    trajectories[0, 1, :, 0] = torch.linspace(0.2, 2.0, 8)
    trajectories[0, 2, :, 1] = torch.linspace(0.1, 1.0, 8)
    costs = cost_navigation_rule_candidates(
        torch.tensor([[8.0, 0.0, 0.0]]), trajectories
    )
    torch.testing.assert_close(
        costs, torch.tensor([[7.0, 6.0, 8.062257]], dtype=torch.float32)
    )
    assert costs[0, 0] < costs[0, 2]


def test_unified_cost_selects_current_argmin():
    selector = TrajectoryCostSelector(SelectorConfig(
        clearance_cost_weight=0.0,
        continuity_cost_weight=0.0,
    ))
    first = np.zeros((1, 2, 12, 3), dtype=np.float32)
    first[0, :, :, 0] = np.linspace(0.1, 2.0, 12)
    first[0, 1, :, 1] = np.linspace(0.0, 1.0, 12)
    clearance = TrajectoryClearance(
        minimum_m=np.ones(2, dtype=np.float32),
    )
    initial = selector.select_batch(
        first, np.array([[0, 4]]), np.array([[0.0, 1.0]]), [clearance]
    )[0]
    assert initial.selected_index == 0

    second = first.copy()
    result = selector.select_batch(
        second, np.array([[0, 4]]), np.array([[1.0, 0.9]]), [clearance]
    )[0]
    assert result.selected_index == int(result.final_costs.argmin())
    assert result.selected_index == 1


def test_continuity_cost_is_mean_2d_waypoint_difference():
    selector = TrajectoryCostSelector(SelectorConfig(
        clearance_cost_weight=0.0,
        continuity_cost_weight=2.0,
    ))
    selector.reset(1)
    trajectories = np.zeros((1, 2, 4, 3), dtype=np.float32)
    trajectories[0, 1, :, 1] = 1.0
    clearance = TrajectoryClearance(
        minimum_m=np.ones(2, dtype=np.float32),
    )
    first = selector.select_batch(
        trajectories, np.array([[0, 1]]), np.array([[0.0, 1.0]]), [clearance]
    )[0]
    np.testing.assert_allclose(first.continuity_costs, [0.0, 0.0])

    second = selector.select_batch(
        trajectories, np.array([[0, 1]]), np.array([[0.4, 0.0]]), [clearance]
    )[0]
    np.testing.assert_allclose(second.continuity_costs, [0.0, 1.0])
    np.testing.assert_allclose(second.final_costs, [0.4, 2.0])
    assert second.selected_index == 0


def test_reset_env_clears_continuity_history():
    selector = TrajectoryCostSelector()
    selector.reset(1)
    trajectories = np.zeros((1, 1, 4, 3), dtype=np.float32)
    clearance = TrajectoryClearance(minimum_m=np.ones(1, dtype=np.float32))
    selector.select_batch(
        trajectories, np.array([[0]]), np.array([[0.0]]), [clearance]
    )
    trajectories[:, :, :, 1] = 1.0
    selector.reset_env(0)
    result = selector.select_batch(
        trajectories, np.array([[0]]), np.array([[0.0]]), [clearance]
    )[0]
    np.testing.assert_allclose(result.continuity_costs, [0.0])
