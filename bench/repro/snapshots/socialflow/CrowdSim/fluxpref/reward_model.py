"""Goal-conditioned scalar reward model for pedestrian-collision preferences."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from CrowdSim.flux.models.official_policy import create_policy
from CrowdSim.fluxpref import (
    EXPECTED_TRAJECTORY_DT,
    PREFERENCE_FRAME_CONTRACT,
    PREFERENCE_SCHEMA,
)


REWARD_MODEL_SCHEMA = "crowdsim_flux_goal_conditioned_reward_v2"


class GoalConditionedFluxRewardModel(nn.Module):
    """Score complete camera-local FLUX action sequences for a camera goal."""

    def __init__(
        self,
        generator: nn.Module,
        *,
        frozen_decoder_layers: int = 12,
        reward_head_hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        decoder_layers = len(generator.decoder.layers)
        if not 0 <= int(frozen_decoder_layers) <= decoder_layers:
            raise ValueError(
                "frozen_decoder_layers must be between 0 and "
                f"{decoder_layers}, got {frozen_decoder_layers}"
            )
        self.token_dim = int(generator.token_dim)
        self.predict_size = int(generator.predict_size)
        self.decoder_layers = decoder_layers
        self.frozen_decoder_layers = int(frozen_decoder_layers)
        self.reward_head_hidden_dim = int(reward_head_hidden_dim)
        if self.reward_head_hidden_dim <= 0:
            raise ValueError("reward_head_hidden_dim must be positive")
        condition_positions = getattr(
            getattr(generator.cond_pos_embed, "position_embedding", None),
            "num_embeddings",
            None,
        )
        if condition_positions is None or int(condition_positions) <= 4:
            raise ValueError(
                "Generator cond_pos_embed must expose at least five positions"
            )
        self.rgbd_tokens = int(condition_positions) - 4

        # These modules are copied, rather than shared, so reward training can
        # never mutate the generator that supplied the initialization.
        self.rgbd_encoder = copy.deepcopy(generator.rgbd_encoder)
        self.point_encoder = copy.deepcopy(generator.point_encoder)
        self.input_embed = copy.deepcopy(generator.input_embed)
        self.cond_pos_embed = copy.deepcopy(generator.cond_pos_embed)
        self.out_pos_embed = copy.deepcopy(generator.out_pos_embed)
        self.time_emb = copy.deepcopy(generator.time_emb)
        self.decoder = copy.deepcopy(generator.decoder)
        self.layernorm = copy.deepcopy(generator.layernorm)

        self.reward_head = nn.Sequential(
            nn.Linear(self.token_dim, self.reward_head_hidden_dim),
            nn.GELU(),
            nn.Linear(self.reward_head_hidden_dim, 1),
        )
        self._initialize_reward_head()
        self.configure_training()

    def _initialize_reward_head(self) -> None:
        for module in self.reward_head.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def model_config(self) -> dict[str, int]:
        return {
            "token_dim": self.token_dim,
            "predict_size": self.predict_size,
            "decoder_layers": self.decoder_layers,
            "rgbd_tokens": self.rgbd_tokens,
            "frozen_decoder_layers": self.frozen_decoder_layers,
            "reward_head_hidden_dim": self.reward_head_hidden_dim,
        }

    def configure_training(self) -> None:
        """Apply the documented generator-initialized freeze boundary."""
        self.requires_grad_(False)
        pretrained_trainable_modules = (
            self.point_encoder,
            self.input_embed,
            self.cond_pos_embed,
            self.out_pos_embed,
            self.layernorm,
        )
        for module in pretrained_trainable_modules:
            module.requires_grad_(True)
        for layer in self.decoder.layers[self.frozen_decoder_layers :]:
            layer.requires_grad_(True)
        self.reward_head.requires_grad_(True)
        self._keep_frozen_modules_in_eval()

    def _keep_frozen_modules_in_eval(self) -> None:
        self.rgbd_encoder.eval()
        for layer in self.decoder.layers[: self.frozen_decoder_layers]:
            layer.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        self._keep_frozen_modules_in_eval()
        return self

    def optimizer_parameter_groups(
        self,
        *,
        pretrained_learning_rate: float,
        new_learning_rate: float,
        weight_decay: float,
    ) -> list[dict[str, Any]]:
        new_parameter_ids = {id(parameter) for parameter in self.reward_head.parameters()}
        pretrained_parameters = [
            parameter
            for parameter in self.parameters()
            if parameter.requires_grad and id(parameter) not in new_parameter_ids
        ]
        new_parameters = [
            parameter for parameter in self.reward_head.parameters()
            if parameter.requires_grad
        ]
        if not pretrained_parameters or not new_parameters:
            raise RuntimeError("Reward model trainable parameter groups are empty")
        return [
            {
                "params": pretrained_parameters,
                "lr": float(pretrained_learning_rate),
                "weight_decay": float(weight_decay),
                "name": "generator_initialized",
            },
            {
                "params": new_parameters,
                "lr": float(new_learning_rate),
                "weight_decay": float(weight_decay),
                "name": "new_reward_head",
            },
        ]

    @torch.no_grad()
    def encode_camera_observation(
        self,
        camera_images: np.ndarray | torch.Tensor,
        camera_depths: np.ndarray | torch.Tensor,
    ) -> torch.Tensor:
        self.rgbd_encoder.eval()
        return self.rgbd_encoder(camera_images, camera_depths)

    def score_from_embeddings(
        self,
        camera_rgbd_embedding: torch.Tensor,
        camera_point_goal: torch.Tensor,
        camera_local_candidate_actions: torch.Tensor,
    ) -> torch.Tensor:
        """Return one scalar score for every candidate action sequence."""
        if camera_rgbd_embedding.ndim != 3:
            raise ValueError(
                "camera_rgbd_embedding must be [B,N,D], got "
                f"{tuple(camera_rgbd_embedding.shape)}"
            )
        if camera_point_goal.ndim != 2 or camera_point_goal.shape[1] != 3:
            raise ValueError(
                "camera_point_goal must be [B,3], got "
                f"{tuple(camera_point_goal.shape)}"
            )
        if (
            camera_local_candidate_actions.ndim != 4
            or camera_local_candidate_actions.shape[2:] != (self.predict_size, 3)
        ):
            raise ValueError(
                "camera_local_candidate_actions must be [B,K,"
                f"{self.predict_size},3], got "
                f"{tuple(camera_local_candidate_actions.shape)}"
            )
        batch_size, candidates = camera_local_candidate_actions.shape[:2]
        if len(camera_rgbd_embedding) != batch_size or len(camera_point_goal) != batch_size:
            raise ValueError("Reward-model inputs have inconsistent batch sizes")
        if camera_rgbd_embedding.shape[-1] != self.token_dim:
            raise ValueError(
                f"RGBD token width must be {self.token_dim}, got "
                f"{camera_rgbd_embedding.shape[-1]}"
            )
        if camera_rgbd_embedding.shape[1] != self.rgbd_tokens:
            raise ValueError(
                f"RGBD encoder must return {self.rgbd_tokens} tokens, got "
                f"{camera_rgbd_embedding.shape[1]}"
            )

        device = self.input_embed.weight.device
        dtype = self.input_embed.weight.dtype
        camera_rgbd_embedding = camera_rgbd_embedding.to(device=device, dtype=dtype)
        camera_point_goal = camera_point_goal.to(device=device, dtype=dtype)
        camera_local_candidate_actions = camera_local_candidate_actions.to(
            device=device, dtype=dtype
        )

        camera_goal_embedding = self.point_encoder(camera_point_goal).unsqueeze(1)
        clean_timestep = torch.zeros(
            batch_size, device=device, dtype=dtype
        )
        clean_time_condition = self.time_emb(clean_timestep).unsqueeze(1)
        condition_memory = torch.cat(
            (
                clean_time_condition,
                camera_goal_embedding,
                camera_goal_embedding,
                camera_goal_embedding,
                camera_rgbd_embedding,
            ),
            dim=1,
        )
        condition_memory = condition_memory + self.cond_pos_embed(condition_memory)
        condition_memory = torch.repeat_interleave(
            condition_memory, candidates, dim=0
        )

        flat_actions = camera_local_candidate_actions.reshape(
            batch_size * candidates, self.predict_size, 3
        )
        target = self.input_embed(flat_actions)
        target = target + self.out_pos_embed(target)

        # A completed trajectory is scored bidirectionally. Goal tokens remain
        # visible: the official goal-blind critic memory mask is not used.
        hidden = self.decoder(tgt=target, memory=condition_memory)
        pooled = self.layernorm(hidden).mean(dim=1)
        return self.reward_head(pooled)[:, 0].reshape(batch_size, candidates)

    def forward(
        self,
        camera_images: np.ndarray | torch.Tensor,
        camera_depths: np.ndarray | torch.Tensor,
        camera_point_goal: torch.Tensor,
        camera_local_candidate_actions: torch.Tensor,
    ) -> torch.Tensor:
        camera_rgbd_embedding = self.encode_camera_observation(
            camera_images, camera_depths
        )
        return self.score_from_embeddings(
            camera_rgbd_embedding,
            camera_point_goal,
            camera_local_candidate_actions,
        )

    @torch.no_grad()
    def score_candidates(
        self,
        camera_images: np.ndarray | torch.Tensor,
        camera_depths: np.ndarray | torch.Tensor,
        camera_point_goal: np.ndarray | torch.Tensor,
        camera_local_candidate_actions: torch.Tensor,
    ) -> torch.Tensor:
        device = self.input_embed.weight.device
        camera_point_goal = torch.as_tensor(
            camera_point_goal, dtype=torch.float32, device=device
        )
        return self(
            camera_images,
            camera_depths,
            camera_point_goal,
            camera_local_candidate_actions,
        )


def validate_reward_checkpoint(
    payload: dict[str, Any],
    *,
    expected_teacher_schema: str | None = None,
) -> None:
    if payload.get("reward_model_schema") != REWARD_MODEL_SCHEMA:
        raise ValueError(
            f"Expected reward_model_schema {REWARD_MODEL_SCHEMA!r}, got "
            f"{payload.get('reward_model_schema')!r}"
        )
    if payload.get("preference_schema") != PREFERENCE_SCHEMA:
        raise ValueError(
            f"Reward checkpoint requires preference schema {PREFERENCE_SCHEMA!r}"
        )
    if payload.get("frame_contract") != PREFERENCE_FRAME_CONTRACT:
        raise ValueError("Reward checkpoint frame_contract mismatch")
    prediction_dt = payload.get("camera_local_trajectory_prediction_dt")
    if not isinstance(prediction_dt, (int, float)) or abs(
        float(prediction_dt) - EXPECTED_TRAJECTORY_DT
    ) > 1.0e-9:
        raise ValueError(
            "Reward checkpoint trajectory dt mismatch: "
            f"expected {EXPECTED_TRAJECTORY_DT}, got {prediction_dt}"
        )
    if (
        expected_teacher_schema is not None
        and payload.get("teacher_schema") != expected_teacher_schema
    ):
        raise ValueError(
            f"Reward checkpoint requires teacher_schema "
            f"{expected_teacher_schema!r}, got {payload.get('teacher_schema')!r}"
        )
    if payload.get("teacher_schema") is not None and not isinstance(
        payload.get("teacher_label_config"), dict
    ):
        raise ValueError(
            "Versioned reward checkpoint does not contain teacher_label_config"
        )
    if not isinstance(payload.get("model"), dict):
        raise ValueError("Reward checkpoint does not contain model weights")
    if not isinstance(payload.get("model_config"), dict):
        raise ValueError("Reward checkpoint does not contain model_config")


def load_goal_conditioned_reward_model(
    checkpoint: str | Path | dict[str, Any],
    *,
    flux_root: str | Path,
    device: str | torch.device,
    integration_steps: int = 5,
    normalization_config: str | Path | None = None,
    expected_teacher_schema: str | None = None,
) -> tuple[GoalConditionedFluxRewardModel, dict[str, Any]]:
    """Recreate the FLUX-derived architecture and load a reward checkpoint."""
    payload = (
        torch.load(checkpoint, map_location="cpu", weights_only=False)
        if isinstance(checkpoint, (str, Path))
        else checkpoint
    )
    validate_reward_checkpoint(
        payload, expected_teacher_schema=expected_teacher_schema
    )
    config = payload["model_config"]
    architecture = create_policy(
        flux_root,
        device=str(device),
        integration_steps=int(integration_steps),
        normalization_config=normalization_config,
    ).to(device)
    model = GoalConditionedFluxRewardModel(
        architecture,
        frozen_decoder_layers=int(config["frozen_decoder_layers"]),
        reward_head_hidden_dim=int(config["reward_head_hidden_dim"]),
    ).to(device)
    actual = model.model_config()
    if actual != config:
        raise ValueError(
            f"Reward checkpoint architecture mismatch: expected {config}, got {actual}"
        )
    model.load_state_dict(payload["model"], strict=True)
    model.requires_grad_(False)
    model.eval()
    return model, payload


__all__ = [
    "GoalConditionedFluxRewardModel",
    "REWARD_MODEL_SCHEMA",
    "load_goal_conditioned_reward_model",
    "validate_reward_checkpoint",
]
