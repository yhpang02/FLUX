# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import numpy as np
import torch

from CrowdSim.flux.models.policy_adapter import (
    FluxPolicyAdapter,
    world_goals_to_camera_frame,
)
from CrowdSim.flux.models.trajectory_controller import (
    FluxTrajectoryController,
    OfficialFluxMPCController,
    camera_local_trajectories_to_world,
)
from CrowdSim.navdp.navdp_runtime import camera_pose_from_robot
from CrowdSim.tools.panel_render import camera_local_trajectory_to_world


class _FakeFluxPolicy:
    def forward_train_pointgoal(
        self, camera_point_goals, camera_images, camera_depths, sample_num
    ):
        assert camera_point_goals.shape == (2, 3)
        assert camera_images.shape == (2, 8, 224, 224, 3)
        assert camera_depths.shape == (2, 224, 224, 1)
        camera_local_trajectories = torch.zeros(2, sample_num, 24, 3)
        camera_local_trajectories[:, :, :, 0] = torch.arange(24) / 4.0
        scores = torch.arange(sample_num).repeat(2, 1).float()
        camera_local_actions = torch.zeros_like(camera_local_trajectories)
        camera_local_actions[:, :, 0, 0] = torch.arange(sample_num).float()
        return (
            camera_local_trajectories,
            scores,
            camera_local_actions,
        )


def test_flux_adapter_prepares_observations_and_selects_best_candidate():
    adapter = FluxPolicyAdapter(
        _FakeFluxPolicy(), 2, sample_num=4, crowd_depth_max_range=20.0
    )
    rgb = torch.zeros(2, 3, 64, 64, dtype=torch.uint8)
    depth = torch.full((2, 64, 64), 0.1)
    camera_local_selected_trajectory, camera_local_candidate_trajectories = (
        adapter.act(rgb, depth, np.zeros((2, 3), dtype=np.float32))
    )
    assert camera_local_selected_trajectory.shape == (2, 24, 3)
    assert camera_local_candidate_trajectories.shape == (2, 4, 24, 3)
    assert adapter.last_selection_indices.tolist() == [0, 0]
    assert adapter.last_camera_local_actions.shape == (2, 4, 24, 3)
    assert len(adapter.histories[0]) == 1


class _FakeRewardScorer:
    def __init__(self):
        self.goals_seen = None

    def score_candidates(self, images, depths, goals, actions):
        self.goals_seen = np.asarray(goals).copy()
        return -actions[:, :, 0, 0]


class _StopBiasedFluxPolicy(_FakeFluxPolicy):
    def forward_train_pointgoal(
        self, camera_point_goals, camera_images, camera_depths, sample_num
    ):
        trajectories, scores, actions = super().forward_train_pointgoal(
            camera_point_goals, camera_images, camera_depths, sample_num
        )
        trajectories.zero_()
        trajectories[:, 1, :, 0] = torch.linspace(0.0, 1.0, 24)
        trajectories[:, 2, :, 0] = torch.linspace(0.0, 2.0, 24)
        trajectories[:, 3, :, 0] = torch.linspace(0.0, -1.0, 24)
        return trajectories, scores, actions


def test_flux_adapter_uses_goal_conditioned_reward_scores_when_configured():
    scorer = _FakeRewardScorer()
    adapter = FluxPolicyAdapter(
        _FakeFluxPolicy(),
        2,
        sample_num=4,
        crowd_depth_max_range=20.0,
        scorer=scorer,
        selection_mode="reward_model",
    )
    rgb = torch.zeros(2, 3, 64, 64, dtype=torch.uint8)
    depth = torch.full((2, 64, 64), 0.1)
    goals = np.array([[2.0, 0.0, 0.0], [3.0, 1.0, 0.0]], dtype=np.float32)
    adapter.act(rgb, depth, goals)
    assert adapter.last_selection_indices.tolist() == [0, 0]
    np.testing.assert_allclose(scorer.goals_seen, goals)


def test_flux_adapter_rule_mode_uses_goal_progress_and_stop_penalty():
    adapter = FluxPolicyAdapter(
        _StopBiasedFluxPolicy(),
        2,
        sample_num=4,
        crowd_depth_max_range=20.0,
        selection_mode="rule",
        reward_shaping={},
    )
    rgb = torch.zeros(2, 3, 64, 64, dtype=torch.uint8)
    depth = torch.full((2, 64, 64), 0.1)
    goals = np.array([[2.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=np.float32)
    adapter.act(rgb, depth, goals)
    assert adapter.last_selection_indices.tolist() == [2, 2]


def test_flux_adapter_reward_mode_requires_reward_model():
    try:
        FluxPolicyAdapter(
            _FakeFluxPolicy(), 2, selection_mode="reward_model"
        )
    except ValueError as error:
        assert "requires reward_checkpoint" in str(error)
    else:
        raise AssertionError("reward_model mode accepted a missing scorer")


def test_flux_adapter_uses_composite_reward_to_avoid_stop_selection():
    scorer = _FakeRewardScorer()
    adapter = FluxPolicyAdapter(
        _StopBiasedFluxPolicy(),
        2,
        sample_num=4,
        crowd_depth_max_range=20.0,
        scorer=scorer,
        reward_shaping={},
        selection_mode="rule_reward_model",
    )
    rgb = torch.zeros(2, 3, 64, 64, dtype=torch.uint8)
    depth = torch.full((2, 64, 64), 0.1)
    goals = np.array([[2.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=np.float32)
    adapter.act(rgb, depth, goals)
    assert adapter.last_raw_scores.argmax(dim=1).tolist() == [0, 0]
    assert adapter.last_selection_indices.tolist() == [1, 1]
    assert adapter.last_reward_components is not None


def test_goal_and_trajectory_camera_frame_transforms_are_inverse_consistent():
    world_robot_xy = np.array([[2.0, 3.0]], dtype=np.float32)
    world_robot_yaw = np.array([np.pi / 2], dtype=np.float32)
    world_goal_xy = np.array([[2.0, 5.0]], dtype=np.float32)
    world_camera_position, _, world_camera_yaw = camera_pose_from_robot(
        world_robot_xy, world_robot_yaw, np.array([0.25, 0.0, 0.6])
    )
    camera_point_goal = world_goals_to_camera_frame(
        world_camera_position[:, :2], world_camera_yaw, world_goal_xy
    )
    np.testing.assert_allclose(camera_point_goal[0, :2], [1.75, 0.0], atol=1e-6)
    camera_local_trajectory = camera_point_goal[:, None]
    world_camera_trajectory = camera_local_trajectories_to_world(
        camera_local_trajectory,
        world_camera_position[0, :2],
        float(world_camera_yaw[0]),
    )
    panel_world_camera_trajectory = camera_local_trajectory_to_world(
        camera_local_trajectory,
        world_camera_position[0, :2],
        float(world_camera_yaw[0]),
    )
    np.testing.assert_allclose(
        world_camera_trajectory, panel_world_camera_trajectory, atol=1e-6
    )
    np.testing.assert_allclose(
        world_camera_trajectory[0, 0], world_goal_xy[0], atol=1e-6
    )


def test_flux_trajectory_is_anchored_at_camera_not_robot_base():
    world_robot_xy = np.array([[2.0, 3.0]], dtype=np.float32)
    world_robot_yaw = np.array([np.pi / 2], dtype=np.float32)
    world_camera_position, _, world_camera_yaw = camera_pose_from_robot(
        world_robot_xy, world_robot_yaw, np.array([0.25, 0.0, 0.6])
    )
    camera_local_trajectory = np.array([[[1.0, 0.0, 0.0]]], dtype=np.float32)
    world_camera_trajectory = camera_local_trajectories_to_world(
        camera_local_trajectory,
        world_camera_position[0, :2],
        float(world_camera_yaw[0]),
    )
    np.testing.assert_allclose(
        world_camera_trajectory[0, 0], [2.0, 4.25], atol=1e-6
    )


def test_controller_turns_toward_lookahead_and_normalizes_action():
    controller = FluxTrajectoryController(
        lookahead_index=0,
        max_linear_velocity=0.5,
        max_angular_velocity=1.0,
    )
    camera_local_selected_trajectory = torch.tensor([[[1.0, 1.0, 0.0]]])
    action = controller(camera_local_selected_trajectory)
    assert action.shape == (1, 2)
    assert 0.0 < float(action[0, 0]) <= 1.0
    assert 0.0 < float(action[0, 1]) <= 1.0


class _FakeMPC:
    def __init__(self, reference_world_camera_trajectory, **kwargs):
        assert reference_world_camera_trajectory.shape == (24, 2)
        self.kwargs = kwargs

    def solve(self, state):
        assert state.shape == (3,)
        controls = np.zeros((15, 2), dtype=np.float64)
        controls[1] = [0.25, -0.3]
        return controls, np.zeros((16, 3), dtype=np.float64)


def test_official_mpc_adapter_normalizes_second_control():
    controller = OfficialFluxMPCController(
        ".",
        max_linear_velocity=0.5,
        max_angular_velocity=0.6,
        mpc_factory=_FakeMPC,
    )
    camera_local_selected_trajectory = torch.zeros(1, 24, 3)
    camera_local_selected_trajectory[0, :, 0] = torch.arange(24) * 0.1
    action = controller(
        camera_local_selected_trajectory,
        np.array([[2.0, 3.0]], dtype=np.float32),
        np.array([0.0], dtype=np.float32),
    )
    torch.testing.assert_close(action, torch.tensor([[0.5, -0.5]]))
    assert controller.last_predicted_world_camera_states.shape == (1, 16, 3)
