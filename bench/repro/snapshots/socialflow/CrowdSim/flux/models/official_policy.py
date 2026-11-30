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

"""Adapters that train and run the unmodified official FLUX policy."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from CrowdSim.flux.rewards.composite_reward import (
    composite_flux_rewards,
    navigation_rule_rewards,
    resolve_composite_reward_config,
)

def create_policy(
    flux_root: str | Path,
    *,
    device: str,
    integration_steps: int = 5,
    normalization_config=None,
):
    directory = Path(flux_root).expanduser().resolve() / "baselines" / "flux"
    path = directory / "policy_network.py"
    if not path.is_file():
        raise FileNotFoundError(f"Official FLUX policy not found: {path}")
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))
    name = "crowdsim_official_flux_policy_network"
    module = sys.modules.get(name)
    if module is None:
        spec = importlib.util.spec_from_file_location(name, path)
        if spec is None or spec.loader is None:
            raise ImportError(path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return module.CFM_RL_Policy(
        image_size=224,
        memory_size=8,
        predict_size=24,
        temporal_depth=16,
        heads=8,
        token_dim=384,
        device=device,
        normalization_config=(
            str(normalization_config) if normalization_config else None
        ),
        cfm_num_steps=int(integration_steps),
    )


def checkpoint_state(payload: Any) -> dict[str, torch.Tensor]:
    if not isinstance(payload, dict):
        raise ValueError("FLUX checkpoint must be a dictionary")
    for container in ("state_dict", "model", "policy", "model_state_dict"):
        if isinstance(payload.get(container), dict):
            payload = payload[container]
            break
    state = {}
    for key, value in payload.items():
        if not torch.is_tensor(value):
            continue
        for prefix in ("module.", "policy.", "model."):
            if key.startswith(prefix):
                key = key[len(prefix):]
                break
        state[key] = value
    return state


def load_strict(model, source: str | Path | dict[str, Any]) -> int:
    payload = (
        torch.load(source, map_location="cpu", weights_only=False)
        if isinstance(source, (str, Path))
        else source
    )
    state = checkpoint_state(payload)
    # Official FLUX training checkpoints may retain modality-specific auxiliary
    # prediction heads that are not part of the released CFM_RL_Policy class.
    # They are training-only outputs and do not feed the RGBD encoder, trajectory
    # decoder, action head, or critic.  Ignore only these known extras while
    # keeping the rest of the checkpoint contract fully strict.
    optional_auxiliary_keys = {
        "pixel_aux_head.weight",
        "pixel_aux_head.bias",
        "image_aux_head.weight",
        "image_aux_head.bias",
    }
    model_keys = set(model.state_dict())
    state = {
        key: value
        for key, value in state.items()
        if key in model_keys or key not in optional_auxiliary_keys
    }
    model.load_state_dict(state, strict=True)
    return len(state)


def configure_generator_training(model) -> list[torch.nn.Parameter]:
    """Train the flow generator while keeping perception and critic frozen."""
    model.requires_grad_(False)
    generator_modules = (
        model.point_encoder,
        model.decoder,
        model.input_embed,
        model.cond_pos_embed,
        model.out_pos_embed,
        model.time_emb,
        model.layernorm,
        model.action_head,
    )
    for module in generator_modules:
        module.requires_grad_(True)
    model.rgbd_encoder.eval()
    model.critic_head.eval()
    return [parameter for parameter in model.parameters() if parameter.requires_grad]


def keep_frozen_modules_in_eval(model) -> None:
    """Undo the recursive mode change caused by ``model.train()``."""
    model.rgbd_encoder.eval()
    model.critic_head.eval()


def freeze_scorer(model) -> None:
    model.requires_grad_(False)
    model.eval()


def prepare_inputs(batch: dict[str, torch.Tensor], depth_max_range: float):
    camera_rgb_history = batch["camera_rgb_history"].detach().cpu()
    if (
        camera_rgb_history.shape[1:] != (8, 3, 224, 224)
        or camera_rgb_history.dtype != torch.uint8
    ):
        raise ValueError("camera_rgb_history must be uint8 [B,8,3,224,224]")
    camera_images = (
        camera_rgb_history.permute(0, 1, 3, 4, 2)[..., [2, 1, 0]]
        .float()
        .div(255)
        .numpy()
    )
    camera_depth = batch["camera_depth"].detach().cpu().float()
    camera_metric_depth = camera_depth * float(depth_max_range)
    camera_metric_depth[
        (camera_metric_depth < 0.1)
        | (camera_metric_depth > 5.0)
        | (camera_depth >= 1.0 - 1e-6)
    ] = 0.0
    camera_point_goals = (
        batch["camera_point_goal"].detach().cpu().float().numpy()
    )
    return (
        camera_images,
        camera_metric_depth[..., None].numpy().astype(np.float32, copy=False),
        camera_point_goals,
    )


def flow_loss(model, batch: dict[str, torch.Tensor], depth_max_range: float):
    camera_local_clean_actions = batch["camera_local_actions"].float()
    if model.action_norm_scales is not None:
        camera_local_clean_actions = (
            camera_local_clean_actions
            / model.action_norm_scales.to(camera_local_clean_actions.device)
        )
    camera_local_noise_actions = torch.randn_like(camera_local_clean_actions)
    # Official predict_velocity expects one scheduler step and broadcasts it
    # across the batch (the inference path also passes k.unsqueeze(0)).
    time = torch.rand(
        (), device=camera_local_clean_actions.device,
        dtype=camera_local_clean_actions.dtype,
    )
    camera_local_interpolated_actions = (
        time * camera_local_noise_actions
        + (1 - time) * camera_local_clean_actions
    )
    camera_images, camera_depths, camera_point_goals = prepare_inputs(
        batch, depth_max_range
    )
    camera_rgbd_embedding = model.rgbd_encoder(camera_images, camera_depths)
    camera_point_goal_embedding = model.point_encoder(
        torch.as_tensor(
            camera_point_goals, device=camera_local_clean_actions.device
        )
    ).unsqueeze(1)
    scheduler_time = torch.clamp(torch.round(time * 9), 1, 9).reshape(1)
    camera_local_velocity_prediction = model.predict_velocity(
        camera_local_interpolated_actions,
        scheduler_time,
        camera_point_goal_embedding,
        camera_rgbd_embedding,
    )
    return F.mse_loss(
        camera_local_velocity_prediction,
        camera_local_clean_actions - camera_local_noise_actions,
    )


@torch.no_grad()
def generate(
    model,
    batch,
    depth_max_range: float,
    candidates: int,
    *,
    scorer=None,
    reward_shaping=None,
    selection_mode="rule",
):
    camera_images, camera_depths, camera_point_goals = prepare_inputs(
        batch, depth_max_range
    )
    camera_local_trajectories, _generator_scores, camera_local_actions = (
        model.forward_train_pointgoal(
            camera_point_goals,
            camera_images,
            camera_depths,
            sample_num=int(candidates),
        )
    )
    selection_mode = str(selection_mode).lower()
    if selection_mode == "rule":
        scores = navigation_rule_rewards(
            camera_point_goals, camera_local_trajectories, reward_shaping
        )["rule_reward"]
        return camera_local_trajectories, scores
    if selection_mode not in {"reward_model", "rule_reward_model"}:
        raise ValueError(f"Unsupported FLUX selection_mode {selection_mode!r}")
    if scorer is None:
        raise ValueError(f"selection_mode={selection_mode!r} requires a reward model")
    camera_local_candidate_actions = camera_local_actions.reshape(
        len(camera_point_goals), int(candidates), *camera_local_actions.shape[-2:]
    )
    if not hasattr(scorer, "score_candidates"):
        raise TypeError("FLUX scorer must implement the independent reward-model API")
    raw_scores = scorer.score_candidates(
        camera_images,
        camera_depths,
        camera_point_goals,
        camera_local_candidate_actions,
    )
    scores = raw_scores
    if selection_mode == "rule_reward_model":
        scores = composite_flux_rewards(
            raw_scores,
            camera_point_goals,
            camera_local_trajectories,
            reward_shaping,
        )["composite_reward"]
    return camera_local_trajectories, scores


@torch.no_grad()
def generate_trajectories(model, batch, depth_max_range: float, candidates: int):
    """Generate candidates without evaluating the built-in FLUX critic."""
    camera_images, camera_depths, camera_point_goals = prepare_inputs(
        batch, depth_max_range
    )
    device = next(model.parameters()).device
    camera_rgbd_embedding = model.rgbd_encoder(camera_images, camera_depths)
    camera_point_goal_embedding = model.point_encoder(
        torch.as_tensor(camera_point_goals, device=device)
    ).unsqueeze(1)
    candidates = int(candidates)
    repeated_rgbd = torch.repeat_interleave(
        camera_rgbd_embedding, candidates, dim=0
    )
    repeated_goal = torch.repeat_interleave(
        camera_point_goal_embedding, candidates, dim=0
    )
    actions = model._sample_ode_euler_grad(
        repeated_goal, repeated_rgbd, num_steps=model.cfm_num_steps
    )
    trajectories = torch.cumsum(
        model.denormalize_action_tensor(actions) / 4.0, dim=1
    ).reshape(len(camera_point_goals), candidates, model.predict_size, 3)
    short = trajectories[:, :, -1, :2].norm(dim=-1) < 0.5
    trajectories[short] = trajectories[short] * trajectories.new_tensor(
        [0.0, 0.0, 1.0]
    )
    return trajectories


class OfficialFluxEvaluator:
    def __init__(
        self, model, depth_max_range: float, *, scorer=None,
        reward_shaping=None, selection_mode="rule"
    ):
        self.model = model
        self.scorer = scorer
        self.selection_mode = str(selection_mode).lower()
        self.depth_max_range = float(depth_max_range)
        self.reward_shaping = (
            resolve_composite_reward_config(reward_shaping)
            if reward_shaping is not None
            else None
        )

    def sample_candidates(
        self,
        camera_rgb_history,
        camera_depth,
        camera_point_goal,
        *,
        num_candidates,
        **_,
    ):
        batch = {
            "camera_rgb_history": camera_rgb_history,
            "camera_depth": camera_depth,
            "camera_point_goal": camera_point_goal,
        }
        return generate(
            self.model, batch, self.depth_max_range, num_candidates,
            scorer=self.scorer,
            reward_shaping=self.reward_shaping,
            selection_mode=self.selection_mode,
        )
