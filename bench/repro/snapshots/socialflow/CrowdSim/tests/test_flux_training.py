# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import numpy as np
from pathlib import Path
import torch
from torch import nn

from CrowdSim.flux.models.official_policy import (
    checkpoint_state,
    configure_generator_training,
    freeze_scorer,
    generate,
    generate_trajectories,
    keep_frozen_modules_in_eval,
    load_strict,
    prepare_inputs,
)
from CrowdSim.flux.train_flux import (
    flux_dataset_contract_mismatches,
    metadata_matches,
)
from CrowdSim.utils.config_loader import load_config


def test_official_input_adapter_matches_flux_server_convention():
    batch = {
        "camera_rgb_history": torch.zeros(2, 8, 3, 224, 224, dtype=torch.uint8),
        "camera_depth": torch.full((2, 224, 224), 0.5),
        "camera_point_goal": torch.tensor([[2.0, -1.0, 0.0]]).repeat(2, 1),
    }
    batch["camera_rgb_history"][:, :, 0] = 255
    camera_images, camera_depths, camera_point_goals = prepare_inputs(batch, 5.0)
    assert camera_images.shape == (2, 8, 224, 224, 3)
    assert camera_images[..., 2].min() == 1.0
    assert camera_depths.shape == (2, 224, 224, 1)
    assert float(camera_depths.mean()) == 2.5
    assert camera_point_goals.shape == (2, 3)


def test_checkpoint_adapter_keeps_raw_official_state_dict():
    state = {"decoder.layers.0.weight": torch.ones(2, 2)}
    raw = checkpoint_state(state)
    wrapped = checkpoint_state({"model": state})
    assert set(raw) == set(state)
    assert set(wrapped) == set(state)
    torch.testing.assert_close(raw["decoder.layers.0.weight"], state["decoder.layers.0.weight"])
    torch.testing.assert_close(wrapped["decoder.layers.0.weight"], state["decoder.layers.0.weight"])


def test_strict_loader_ignores_only_official_training_auxiliary_heads():
    model = nn.Linear(2, 2)
    state = dict(model.state_dict())
    state.update({
        "pixel_aux_head.weight": torch.ones(1),
        "pixel_aux_head.bias": torch.ones(1),
        "image_aux_head.weight": torch.ones(1),
        "image_aux_head.bias": torch.ones(1),
    })
    assert load_strict(model, state) == 2


def test_strict_loader_rejects_unknown_checkpoint_keys():
    model = nn.Linear(2, 2)
    state = dict(model.state_dict())
    state["unknown_head.weight"] = torch.ones(1)
    try:
        load_strict(model, state)
    except RuntimeError as error:
        assert "unknown_head.weight" in str(error)
    else:
        raise AssertionError("unknown checkpoint key was silently ignored")


def test_flux_metadata_comparison_tolerates_float32_roundoff():
    assert metadata_matches(
        [0.25, 0.0, 0.6000000238418579], [0.25, 0.0, 0.6]
    )
    assert not metadata_matches([0.25, 0.0, 0.61], [0.25, 0.0, 0.6])
    assert not metadata_matches([0.25, 0.0], [0.25, 0.0, 0.6])


def _direct_camera_metadata(source_hz: float = 6.25) -> dict:
    return {
        "schema": "crowdsim_navdp_flux_v2_camera_frame",
        "source_hz": source_hz,
        "rgb_history_frames": 8,
        "rgb_history_stride": 2,
        "camera_local_action_steps": 24,
        "camera_local_action_stride": 1,
        "action_scale": 4.0,
        "depth_max_range_m": 5.0,
        "camera_local_actions_frame": "camera_ros_forward_left_yaw_increment",
        "camera_point_goal_frame": "camera_ros_forward_left",
        "camera_local_trajectory_origin_included": False,
        "camera_local_trajectory_prediction_dt": 0.16,
        "camera_mount_pos": [0.0, 0.0, 0.0],
        "camera_convention": "ros",
        "camera_profile_id": "world060_pitch0_hfov69_v1",
        "camera_world_height_m": 0.6,
        "camera_pitch_degrees": 0.0,
        "camera_horizontal_fov_degrees": 69.0,
    }


def test_flux_contract_accepts_direct_016_second_camera_frames():
    assert flux_dataset_contract_mismatches(_direct_camera_metadata()) == {}


def test_flux_contract_rejects_wrong_effective_frame_interval():
    mismatches = flux_dataset_contract_mismatches(
        _direct_camera_metadata(source_hz=10.0)
    )
    assert mismatches["rgb_history_interval_s"] == (0.2, 0.32)


class _ModuleContract(nn.Module):
    def __init__(self):
        super().__init__()
        self.rgbd_encoder = nn.Linear(2, 2)
        self.point_encoder = nn.Linear(2, 2)
        self.decoder = nn.Linear(2, 2)
        self.input_embed = nn.Linear(2, 2)
        self.cond_pos_embed = nn.Linear(2, 2)
        self.out_pos_embed = nn.Linear(2, 2)
        self.time_emb = nn.Linear(2, 2)
        self.layernorm = nn.LayerNorm(2)
        self.action_head = nn.Linear(2, 2)
        self.critic_head = nn.Linear(2, 1)
        self.unused = nn.Linear(2, 2)


def test_generator_training_freezes_rgbd_critic_and_unused_modules():
    model = _ModuleContract()
    trainable = configure_generator_training(model)
    model.train()
    keep_frozen_modules_in_eval(model)
    assert trainable
    assert not model.rgbd_encoder.training
    assert not model.critic_head.training
    assert not any(p.requires_grad for p in model.rgbd_encoder.parameters())
    assert not any(p.requires_grad for p in model.critic_head.parameters())
    assert not any(p.requires_grad for p in model.unused.parameters())
    assert all(p.requires_grad for p in model.action_head.parameters())


class _Generator:
    def forward_train_pointgoal(
        self, camera_point_goals, camera_images, camera_depths, sample_num
    ):
        batch = len(camera_point_goals)
        camera_local_actions = torch.arange(
            batch * sample_num * 24 * 3, dtype=torch.float32
        ).reshape(batch * sample_num, 24, 3)
        camera_local_trajectories = camera_local_actions.reshape(
            batch, sample_num, 24, 3
        )
        return (
            camera_local_trajectories,
            torch.full((batch, sample_num), -99.0),
            camera_local_actions,
        )


class _GeneratorWithoutCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(()))
        self.rgbd_encoder = _RGBD()
        self.point_encoder = nn.Linear(3, 3)
        self.predict_size = 24
        self.cfm_num_steps = 5

    def _sample_ode_euler_grad(self, goal, rgbd, num_steps):
        assert len(goal) == len(rgbd)
        assert num_steps == self.cfm_num_steps
        return torch.ones(len(goal), self.predict_size, 3)

    @staticmethod
    def denormalize_action_tensor(actions):
        return actions

    def _predict_critic_grad(self, *_args, **_kwargs):
        raise AssertionError("Stage-1 validation called the built-in critic")


class _RGBD(nn.Module):
    def forward(self, images, depths):
        return torch.ones(len(images), 2, 3)


def test_stage_one_candidate_generation_does_not_call_critic():
    batch = {
        "camera_rgb_history": torch.zeros(2, 8, 3, 224, 224, dtype=torch.uint8),
        "camera_depth": torch.full((2, 224, 224), 0.5),
        "camera_point_goal": torch.zeros(2, 3),
    }
    trajectories = generate_trajectories(
        _GeneratorWithoutCritic(), batch, 5.0, 3
    )
    assert trajectories.shape == (2, 3, 24, 3)


class _Scorer(nn.Module):
    def __init__(self):
        super().__init__()
        self.rgbd_encoder = _RGBD()
        self.anchor = nn.Parameter(torch.ones(()))
        self.raw_seen = None

    def _predict_critic_grad(self, raw, rgbd):
        self.raw_seen = raw.clone()
        return raw[:, 0, 0]


def test_generate_rejects_the_built_in_critic_interface():
    batch = {
        "camera_rgb_history": torch.zeros(2, 8, 3, 224, 224, dtype=torch.uint8),
        "camera_depth": torch.full((2, 224, 224), 0.5),
        "camera_point_goal": torch.zeros(2, 3),
    }
    scorer = _Scorer()
    freeze_scorer(scorer)
    try:
        generate(
            _Generator(), batch, 5.0, 3, scorer=scorer,
            selection_mode="reward_model",
        )
    except TypeError as error:
        assert "independent reward-model API" in str(error)
    else:
        raise AssertionError("Built-in FLUX critic interface was accepted")


class _GoalConditionedScorer(nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = nn.Parameter(torch.ones(()))
        self.goals_seen = None
        self.actions_seen = None

    def score_candidates(self, images, depths, goals, actions):
        self.goals_seen = np.asarray(goals).copy()
        self.actions_seen = actions.clone()
        goal_score = torch.as_tensor(goals[:, 0], device=actions.device)[:, None]
        return goal_score + actions[:, :, 0, 0]


def test_generate_passes_goal_and_grouped_actions_to_reward_scorer():
    batch = {
        "camera_rgb_history": torch.zeros(2, 8, 3, 224, 224, dtype=torch.uint8),
        "camera_depth": torch.full((2, 224, 224), 0.5),
        "camera_point_goal": torch.tensor([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]),
    }
    scorer = _GoalConditionedScorer()
    freeze_scorer(scorer)
    _, scores = generate(
        _Generator(), batch, 5.0, 3, scorer=scorer,
        selection_mode="reward_model",
    )
    assert scores.shape == (2, 3)
    assert scorer.actions_seen.shape == (2, 3, 24, 3)
    np.testing.assert_allclose(scorer.goals_seen, batch["camera_point_goal"].numpy())
    expected = (
        scorer.actions_seen[:, :, 0, 0]
        + batch["camera_point_goal"][:, 0, None]
    )
    torch.testing.assert_close(scores, expected)


def test_flux_benchmark_keeps_navdp_public_environment_and_controller():
    navdp = load_config(Path("CrowdSim/config/eval/navdp_policy.yaml"))
    flux = load_config(Path("CrowdSim/config/eval/flux_benchmark.yaml"))
    for section in (
        "scene", "humanoid", "car", "sensors", "navigation", "controller",
        "render",
    ):
        assert flux[section] == navdp[section]
    navdp_evaluation = dict(navdp["evaluation"])
    flux_evaluation = dict(flux["evaluation"])
    navdp_evaluation.pop("output_dir")
    flux_evaluation.pop("output_dir")
    assert flux_evaluation == navdp_evaluation
