# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0

"""Direct, in-process adapter for the official FLUX PyTorch policy."""

from __future__ import annotations

import importlib
import sys
from collections import deque
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch

from CrowdSim.flux.rewards.composite_reward import (
    composite_flux_rewards,
    navigation_rule_rewards,
    resolve_composite_reward_config,
)
from CrowdSim.utils.vision import resize_with_letterbox


def _checkpoint_state(checkpoint: Any) -> dict[str, torch.Tensor]:
    if not isinstance(checkpoint, dict):
        return checkpoint
    for key in ("state_dict", "model"):
        value = checkpoint.get(key)
        if isinstance(value, dict):
            return value
    return checkpoint


def load_flux_policy(
    checkpoint_path: str | Path,
    flux_root: str | Path,
    *,
    device: str = "cuda:0",
    cfm_steps: int = 5,
    temporal_depth: int = 16,
    normalization_config: str | Path | None = None,
):
    """Load the official ``CFM_RL_Policy`` without importing its Flask server."""
    flux_dir = Path(flux_root).expanduser().resolve() / "baselines" / "flux"
    policy_file = flux_dir / "policy_network.py"
    if not policy_file.is_file():
        raise FileNotFoundError(
            f"FLUX policy code not found at {policy_file}. "
            "Set model.flux_root to the official Zeying-Gong/FLUX checkout."
        )
    flux_dir_str = str(flux_dir)
    if flux_dir_str not in sys.path:
        sys.path.insert(0, flux_dir_str)
    module = importlib.import_module("policy_network")
    policy_cls = module.CFM_RL_Policy
    policy = policy_cls(
        image_size=224,
        memory_size=8,
        predict_size=24,
        temporal_depth=int(temporal_depth),
        heads=8,
        token_dim=384,
        device=device,
        normalization_config=(
            str(Path(normalization_config).expanduser().resolve())
            if normalization_config
            else None
        ),
        cfm_num_steps=int(cfm_steps),
    )

    checkpoint_path = Path(checkpoint_path).expanduser().resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"FLUX checkpoint not found: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    incompatible = policy.load_state_dict(_checkpoint_state(checkpoint), strict=False)
    critical_prefixes = (
        "rgbd_encoder.", "point_encoder.", "decoder.", "action_head.", "critic_head."
    )
    critical_missing = [
        key for key in incompatible.missing_keys if key.startswith(critical_prefixes)
    ]
    if critical_missing:
        preview = ", ".join(critical_missing[:10])
        raise RuntimeError(
            "FLUX checkpoint is incompatible with the loaded architecture; "
            f"critical parameters are missing: {preview}"
        )
    if incompatible.missing_keys or incompatible.unexpected_keys:
        print(
            "[FLUX] Checkpoint loaded with non-critical differences: "
            f"missing={len(incompatible.missing_keys)}, "
            f"unexpected={len(incompatible.unexpected_keys)}"
        )
    return policy.to(device).eval()


class FluxPolicyAdapter:
    """Convert CrowdSim camera/goal observations to official FLUX inputs."""

    def __init__(
        self,
        policy,
        num_robots: int,
        *,
        sample_num: int = 16,
        memory_size: int = 8,
        crowd_depth_max_range: float = 20.0,
        input_color: str = "rgb",
        scorer: torch.nn.Module | None = None,
        reward_shaping: dict[str, Any] | None = None,
        selection_mode: str = "rule",
    ) -> None:
        if input_color not in {"rgb", "bgr"}:
            raise ValueError("input_color must be 'rgb' or 'bgr'")
        self.policy = policy
        self.sample_num = int(sample_num)
        self.memory_size = int(memory_size)
        self.crowd_depth_max_range = float(crowd_depth_max_range)
        self.input_color = input_color
        self.scorer = scorer
        self.selection_mode = str(selection_mode).lower()
        supported_modes = {"rule", "reward_model", "rule_reward_model"}
        if self.selection_mode not in supported_modes:
            raise ValueError(
                f"selection_mode must be one of {sorted(supported_modes)}"
            )
        if self.selection_mode != "rule" and scorer is None:
            raise ValueError(
                f"selection_mode={self.selection_mode!r} requires reward_checkpoint"
            )
        self.reward_shaping = (
            resolve_composite_reward_config(reward_shaping)
            if reward_shaping is not None
            else None
        )
        self.histories = [deque(maxlen=self.memory_size) for _ in range(num_robots)]
        self.last_camera_local_trajectories: torch.Tensor | None = None
        self.last_scores: torch.Tensor | None = None
        self.last_raw_scores: torch.Tensor | None = None
        self.last_reward_components: dict[str, torch.Tensor] | None = None
        self.last_selection_indices: torch.Tensor | None = None
        self.last_camera_images: np.ndarray | None = None
        self.last_camera_depths: np.ndarray | None = None
        self.last_camera_point_goals: np.ndarray | None = None
        self.last_camera_local_actions: torch.Tensor | None = None

    def reset(self, robot_ids: Iterable[int] | None = None) -> None:
        ids = range(len(self.histories)) if robot_ids is None else robot_ids
        for robot_id in ids:
            self.histories[int(robot_id)].clear()

    @staticmethod
    def _as_tensor(value: torch.Tensor | np.ndarray) -> torch.Tensor:
        return value.detach() if isinstance(value, torch.Tensor) else torch.as_tensor(value)

    def _prepare_rgb(self, rgb: torch.Tensor | np.ndarray) -> np.ndarray:
        value = self._as_tensor(rgb).cpu()
        if value.ndim != 4:
            raise ValueError(f"Expected RGB [B,C,H,W] or [B,H,W,C], got {tuple(value.shape)}")
        if value.shape[1] in (3, 4):
            value = value[:, :3]
        elif value.shape[-1] in (3, 4):
            value = value[..., :3].permute(0, 3, 1, 2)
        else:
            raise ValueError(f"Cannot identify RGB channels in shape {tuple(value.shape)}")
        value = resize_with_letterbox(value.float(), 224)
        if float(value.max()) <= 1.0:
            value = value * 255.0
        value = value.clamp(0.0, 255.0).round().byte().permute(0, 2, 3, 1)
        if self.input_color == "rgb":
            # The official server converts PIL RGB to OpenCV BGR before inference.
            value = value[..., [2, 1, 0]]
        return value.float().numpy() / 255.0

    def _prepare_depth(self, depth: torch.Tensor | np.ndarray) -> np.ndarray:
        value = self._as_tensor(depth).cpu().float()
        if value.ndim == 4 and value.shape[1] == 1:
            value = value[:, 0]
        elif value.ndim == 4 and value.shape[-1] == 1:
            value = value[..., 0]
        if value.ndim != 3:
            raise ValueError(f"Expected depth [B,H,W], got {tuple(value.shape)}")
        value = torch.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0)
        # CrowdSim exposes normalized depth; FLUX expects metres.
        value = value * self.crowd_depth_max_range
        value = resize_with_letterbox(value[:, None], 224)[:, 0]
        value[(value < 0.1) | (value > 5.0)] = 0.0
        return value[..., None].numpy().astype(np.float32, copy=False)

    def _update_history(self, rgb: np.ndarray) -> np.ndarray:
        if len(rgb) != len(self.histories):
            raise ValueError(
                f"RGB batch has {len(rgb)} robots, adapter was built for {len(self.histories)}"
            )
        batches = []
        for robot_id, frame in enumerate(rgb):
            history = self.histories[robot_id]
            history.append(frame)
            padding = [np.zeros_like(frame)] * (self.memory_size - len(history))
            batches.append(np.stack(padding + list(history)))
        return np.stack(batches).astype(np.float32, copy=False)

    def observe_rgb(self, rgb: torch.Tensor | np.ndarray) -> None:
        """Append one 10 Hz camera observation without running the policy."""
        self._update_history(self._prepare_rgb(rgb))

    def _current_history(self) -> np.ndarray:
        batches = []
        for history in self.histories:
            if not history:
                raise RuntimeError("FLUX RGB history is empty")
            padding = [np.zeros_like(history[0])] * (self.memory_size - len(history))
            batches.append(np.stack(padding + list(history)))
        return np.stack(batches).astype(np.float32, copy=False)

    def act(
        self,
        rgb: torch.Tensor | np.ndarray,
        depth: torch.Tensor | np.ndarray,
        camera_point_goal: torch.Tensor | np.ndarray,
        *,
        update_history: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        camera_images = (
            self._update_history(self._prepare_rgb(rgb))
            if update_history
            else self._current_history()
        )
        camera_depths = self._prepare_depth(depth)
        camera_point_goal = self._as_tensor(camera_point_goal).cpu().numpy().astype(
            np.float32, copy=True
        )
        if camera_point_goal.ndim != 2 or camera_point_goal.shape[1] != 3:
            raise ValueError(
                f"Expected camera-frame point goals [B,3], got {camera_point_goal.shape}"
            )
        camera_point_goal = np.clip(camera_point_goal, -10.0, 10.0)
        camera_point_goal[:, 0] = np.clip(camera_point_goal[:, 0], 0.0, 10.0)

        with torch.inference_mode():
            camera_local_trajectories, _generator_scores, camera_local_actions = (
                self.policy.forward_train_pointgoal(
                    camera_point_goal,
                    camera_images,
                    camera_depths,
                    sample_num=self.sample_num,
                )
            )
            camera_local_actions = camera_local_actions.detach().reshape(
                len(camera_point_goal),
                self.sample_num,
                *camera_local_actions.shape[-2:],
            )
            reward_scores = (
                None
                if self.scorer is None
                else self.scorer.score_candidates(
                    camera_images,
                    camera_depths,
                    camera_point_goal,
                    camera_local_actions,
                )
            )
            rule_components = navigation_rule_rewards(
                camera_point_goal,
                camera_local_trajectories,
                self.reward_shaping,
            )
            reward_components = rule_components
            if self.selection_mode == "rule":
                scores = rule_components["rule_reward"]
                raw_scores = scores
            elif self.selection_mode == "reward_model":
                scores = reward_scores
                raw_scores = reward_scores
            else:
                raw_scores = reward_scores
                reward_components = composite_flux_rewards(
                    reward_scores,
                    camera_point_goal,
                    camera_local_trajectories,
                    self.reward_shaping,
                )
                scores = reward_components["composite_reward"]
        selected_indices = scores.argmax(dim=1)
        rows = torch.arange(scores.shape[0], device=scores.device)
        camera_local_selected_trajectory = camera_local_trajectories[
            rows, selected_indices
        ]
        self.last_camera_local_trajectories = camera_local_trajectories.detach()
        self.last_scores = scores.detach()
        self.last_raw_scores = raw_scores.detach()
        self.last_reward_components = (
            None
            if reward_components is None
            else {
                key: value.detach() for key, value in reward_components.items()
            }
        )
        self.last_selection_indices = selected_indices.detach()
        self.last_camera_images = camera_images
        self.last_camera_depths = camera_depths
        self.last_camera_point_goals = camera_point_goal
        self.last_camera_local_actions = camera_local_actions
        return camera_local_selected_trajectory, camera_local_trajectories


def world_goals_to_camera_frame(
    world_camera_position_xy: np.ndarray,
    world_camera_yaw: np.ndarray,
    world_goal_xy: np.ndarray,
) -> np.ndarray:
    """Convert world goals to FLUX camera-local forward/left coordinates."""
    delta_world = np.asarray(world_goal_xy) - np.asarray(world_camera_position_xy)
    world_camera_yaw = np.asarray(world_camera_yaw)
    cosine, sine = np.cos(world_camera_yaw), np.sin(world_camera_yaw)
    camera_forward = cosine * delta_world[:, 0] + sine * delta_world[:, 1]
    camera_left = -sine * delta_world[:, 0] + cosine * delta_world[:, 1]
    camera_point_goal = np.stack(
        (camera_forward, camera_left, np.zeros_like(camera_forward)), axis=-1
    ).astype(np.float32)
    camera_point_goal = np.clip(camera_point_goal, -10.0, 10.0)
    camera_point_goal[:, 0] = np.clip(camera_point_goal[:, 0], 0.0, 10.0)
    return camera_point_goal
