import numpy as np
import torch

from CrowdSim.flux.training.online_grpo_buffer import OnlineGRPORolloutBuffer
from CrowdSim.flux.rewards.grpo_motion_constraint import frozen_sft_motion_constraint
from CrowdSim.flux.training.online_grpo_update import group_online_grpo_metrics
from CrowdSim.flux.rewards.teacher_reward import (
    PedestrianTeacherState,
    score_pedestrian_proximity_numpy,
    script_teacher_scores,
)


class _IdentityPolicy:
    @staticmethod
    def denormalize_action_tensor(actions):
        return actions * 4.0


def test_frozen_sft_motion_constraint_penalizes_only_shrunk_candidates():
    reference = torch.zeros(1, 2, 2, 3)
    reference[..., 0] = 1.0
    current = reference.clone()
    current[:, 1, :, 0] = 0.5
    result = frozen_sft_motion_constraint(
        _IdentityPolicy(), current, _IdentityPolicy(), reference,
        torch.tensor([[5.0, 0.0, 0.0]]),
        {
            "enabled": True,
            "weight": 4.0,
            "min_arc_length_ratio": 1.0,
            "min_goal_progress_ratio": 1.0,
        },
    )
    torch.testing.assert_close(
        result["displacement_ratio"], torch.tensor([[1.0, 0.5]])
    )
    assert result["motion_constraint_penalty"][0, 0].item() == 0.0
    assert result["motion_constraint_penalty"][0, 1].item() > 0.0


def test_motion_constraint_uses_arc_length_not_endpoint_displacement():
    reference = torch.zeros(1, 1, 2, 3)
    reference[..., 0] = 1.0
    current = reference.clone()
    current[:, :, 1, 0] = -1.0
    result = frozen_sft_motion_constraint(
        _IdentityPolicy(), current, _IdentityPolicy(), reference,
        torch.zeros(1, 3),
        {
            "enabled": True,
            "weight": 4.0,
            "min_arc_length_ratio": 1.0,
            "min_goal_progress_ratio": 1.0,
        },
    )
    torch.testing.assert_close(result["arc_length_ratio"], torch.ones(1, 1))
    torch.testing.assert_close(result["displacement_ratio"], torch.zeros(1, 1))
    torch.testing.assert_close(
        result["motion_constraint_penalty"], torch.zeros(1, 1)
    )


def test_online_metrics_are_split_into_wandb_panels():
    grouped = group_online_grpo_metrics({
        "loss": 0.1,
        "reference_kl": 0.02,
        "reward_mean": 0.7,
        "goal_reward": 0.8,
        "goal_progress_m": 1.2,
        "short_fraction": 0.1,
    })
    assert grouped == {
        "optimization/loss": 0.1,
        "optimization/reference_kl": 0.02,
        "reward/mean": 0.7,
        "reward/goal": 0.8,
        "behavior/goal_progress_m": 1.2,
        "behavior/short_fraction": 0.1,
    }


def test_numpy_and_torch_teacher_match_without_camera_offset():
    trajectories = np.array([
        [[1.0, 0.0], [2.0, 0.0]],
        [[1.0, 2.0], [2.0, 2.0]],
    ], dtype=np.float32)
    actions = np.concatenate(
        (np.diff(np.pad(trajectories, ((0, 0), (1, 0), (0, 0))), axis=1),
         np.zeros((2, 2, 1), dtype=np.float32)), axis=-1,
    )[None]
    people = np.array([[2.0, 0.0], [10.0, 10.0]], dtype=np.float32)
    velocity = np.array([[0.0, 0.0], [0.0, 0.0]], dtype=np.float32)
    numpy_score, numpy_distance = score_pedestrian_proximity_numpy(
        people, velocity, trajectories, prediction_dt=1.0,
        safety_distance=3.0, risk_weight=10.0,
    )
    state = PedestrianTeacherState(
        world_camera_position_xy=torch.zeros(1, 2),
        world_camera_yaw=torch.zeros(1),
        world_robot_xy=torch.zeros(1, 2),
        world_pedestrian_xy=torch.from_numpy(people)[None],
        world_pedestrian_velocity_xy=torch.from_numpy(velocity)[None],
        visible_pedestrian_mask=torch.ones(1, 2, dtype=torch.bool),
        prediction_dt=1.0, safety_distance=3.0, risk_weight=10.0,
    )
    torch_result = script_teacher_scores(
        _IdentityPolicy(), torch.from_numpy(actions), state
    )
    torch.testing.assert_close(
        torch_result["raw_preference_score"][0], torch.from_numpy(numpy_score)
    )
    torch.testing.assert_close(
        torch_result["teacher_min_distance_m"][0], torch.from_numpy(numpy_distance)
    )


def test_online_buffer_masks_caps_and_drains_complete_sde_groups():
    batch, group, steps, horizon = 3, 4, 2, 5
    rollout = {
        "latents": torch.randn(batch, group, steps, horizon, 3, requires_grad=True),
        "next_latents": torch.randn(batch, group, steps, horizon, 3),
        "timesteps": torch.rand(batch, group, steps),
        "old_log_probs": torch.rand(batch, group, steps),
    }
    buffer = OnlineGRPORolloutBuffer(capacity=2)
    added = buffer.add(
        camera_rgbd_embedding=torch.randn(batch, 8, 6),
        camera_point_goal=torch.randn(batch, 3),
        rollout=rollout,
        rewards=torch.randn(batch, group),
        advantages=torch.randn(batch, group),
        raw_preference_score=torch.randn(batch, group),
        teacher_min_distance_m=torch.rand(batch, group),
        preference_reward=torch.randn(batch, group),
        goal_reward=torch.randn(batch, group),
        goal_progress_m=torch.randn(batch, group),
        stop_penalty=torch.rand(batch, group),
        smoothness_penalty=torch.rand(batch, group),
        short_mask=torch.rand(batch, group) > 0.5,
        static_obstacle_clearance_m=torch.rand(batch, group),
        static_obstacle_penalty=torch.rand(batch, group),
        row_mask=torch.tensor([True, False, True]),
    )
    assert added == 2 and buffer.full
    value = buffer.drain()
    assert len(value) == 2
    assert value.latents.shape == (2, group, steps, horizon, 3)
    assert value.camera_point_goal.device.type == "cpu"
    assert not value.latents.requires_grad
    assert value.short_mask.shape == (2, group)
    assert len(buffer) == 0
