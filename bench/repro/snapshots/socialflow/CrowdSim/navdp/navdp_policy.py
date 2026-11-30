"""Point-goal NavDP policy for CrowdSim.

The public defaults reproduce the official cross-modal checkpoint geometry.
Only the point-goal branch is retained; RGB/depth preprocessing belongs to the
frozen RGBD backbone and the trajectory denoiser remains trainable.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from CrowdSim.models.navdp_rgbd_backbone import (
    LearnablePositionalEncoding,
    NavDPRGBDBackbone,
)


IMAGE_SIZE = 224
MEMORY_SIZE = 8
PREDICT_SIZE = 24
ACTION_DIM = 3
ACTION_SCALE = 4.0
TOKEN_DIM = 384
NUM_HEADS = 8
DECODER_LAYERS = 16
RGBD_TOKENS = 128
DIFFUSION_STEPS = 10


class SinusoidalPosEmb(nn.Module):
    """Official NavDP sinusoidal diffusion-timestep embedding."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = int(dim)

    def forward(self, timestep: torch.Tensor) -> torch.Tensor:
        timestep = timestep.reshape(-1)
        half_dim = self.dim // 2
        scale = math.log(10000.0) / (half_dim - 1)
        frequencies = torch.exp(
            torch.arange(half_dim, device=timestep.device, dtype=torch.float32)
            * -scale
        )
        embedding = timestep.float()[:, None] * frequencies[None, :]
        return torch.cat((embedding.sin(), embedding.cos()), dim=-1)


def _squared_cosine_betas(steps: int, maximum: float = 0.999) -> torch.Tensor:
    """Diffusers' ``squaredcos_cap_v2`` beta schedule."""
    grid = torch.linspace(0, 1, steps + 1, dtype=torch.float64)
    alpha_bar = torch.cos((grid + 0.008) / 1.008 * math.pi / 2).square()
    alpha_bar = alpha_bar / alpha_bar[0]
    return (1.0 - alpha_bar[1:] / alpha_bar[:-1]).clamp(max=maximum).float()


class NavDPDenoiser(nn.Module):
    """Causal Transformer denoiser, configurable only to permit cheap tests."""

    def __init__(
        self,
        *,
        token_dim: int = TOKEN_DIM,
        heads: int = NUM_HEADS,
        layers: int = DECODER_LAYERS,
        predict_size: int = PREDICT_SIZE,
        rgbd_tokens: int = RGBD_TOKENS,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.token_dim = int(token_dim)
        self.predict_size = int(predict_size)
        self.rgbd_tokens = int(rgbd_tokens)
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=token_dim,
            nhead=heads,
            dim_feedforward=4 * token_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=layers)
        self.input_embed = nn.Linear(ACTION_DIM, token_dim)
        self.cond_pos_embed = LearnablePositionalEncoding(
            token_dim, rgbd_tokens + 4
        )
        self.out_pos_embed = LearnablePositionalEncoding(token_dim, predict_size)
        self.time_emb = SinusoidalPosEmb(token_dim)
        self.layernorm = nn.LayerNorm(token_dim)
        self.action_head = nn.Linear(token_dim, ACTION_DIM)
        self.critic_head = nn.Linear(token_dim, 1)
        causal_mask = torch.full((predict_size, predict_size), float("-inf"))
        self.register_buffer(
            "causal_mask", torch.triu(causal_mask, diagonal=1), persistent=False
        )

    def predict_noise(
        self,
        noisy_action: torch.Tensor,
        timestep: torch.Tensor,
        goal_embedding: torch.Tensor,
        rgbd_embedding: torch.Tensor,
    ) -> torch.Tensor:
        batch = noisy_action.shape[0]
        if noisy_action.shape[1:] != (self.predict_size, ACTION_DIM):
            raise ValueError(
                f"noisy_action must be [B,{self.predict_size},3], "
                f"got {tuple(noisy_action.shape)}"
            )
        if goal_embedding.shape != (batch, 1, self.token_dim):
            raise ValueError("goal_embedding must be [B,1,token_dim]")
        if rgbd_embedding.shape != (batch, self.rgbd_tokens, self.token_dim):
            raise ValueError(
                f"rgbd_embedding must be [B,{self.rgbd_tokens},{self.token_dim}]"
            )
        time_embedding = self.time_emb(timestep).unsqueeze(1)
        condition = torch.cat(
            (time_embedding, goal_embedding, goal_embedding, goal_embedding,
             rgbd_embedding),
            dim=1,
        )
        condition = condition + self.cond_pos_embed(condition)
        action_embedding = self.input_embed(noisy_action)
        action_embedding = action_embedding + self.out_pos_embed(action_embedding)
        output = self.decoder(
            tgt=action_embedding,
            memory=condition,
            tgt_mask=self.causal_mask,
        )
        return self.action_head(self.layernorm(output))

    def predict_critic(
        self, action: torch.Tensor, rgbd_embedding: torch.Tensor
    ) -> torch.Tensor:
        """Score denoised action sequences using the official NavDP critic."""
        batch = action.shape[0]
        if action.shape[1:] != (self.predict_size, ACTION_DIM):
            raise ValueError(
                f"action must be [B,{self.predict_size},3], got {tuple(action.shape)}"
            )
        if rgbd_embedding.shape != (batch, self.rgbd_tokens, self.token_dim):
            raise ValueError(
                f"rgbd_embedding must be [B,{self.rgbd_tokens},{self.token_dim}]"
            )
        zero = rgbd_embedding.new_zeros(batch, 1, self.token_dim)
        condition = torch.cat((zero, zero, zero, zero, rgbd_embedding), dim=1)
        condition = condition + self.cond_pos_embed(condition)
        action_embedding = self.input_embed(action)
        action_embedding = action_embedding + self.out_pos_embed(action_embedding)
        memory_mask = action.new_zeros(
            self.predict_size, self.rgbd_tokens + 4
        )
        memory_mask[:, :4] = float("-inf")
        output = self.decoder(
            tgt=action_embedding,
            memory=condition,
            memory_mask=memory_mask,
        )
        return self.critic_head(self.layernorm(output).mean(dim=1)).squeeze(-1)


class CrowdNavDPPolicy(NavDPDenoiser):
    """Official-size NavDP denoiser with a frozen CrowdSim RGBD encoder."""

    def __init__(
        self,
        rgbd_encoder: nn.Module | None = None,
        *,
        token_dim: int = TOKEN_DIM,
        heads: int = NUM_HEADS,
        layers: int = DECODER_LAYERS,
        predict_size: int = PREDICT_SIZE,
        rgbd_tokens: int = RGBD_TOKENS,
        dropout: float = 0.1,
    ) -> None:
        super().__init__(
            token_dim=token_dim,
            heads=heads,
            layers=layers,
            predict_size=predict_size,
            rgbd_tokens=rgbd_tokens,
            dropout=dropout,
        )
        self.rgbd_encoder = rgbd_encoder or NavDPRGBDBackbone(IMAGE_SIZE)
        self.point_encoder = nn.Linear(3, token_dim)
        for parameter in self.rgbd_encoder.parameters():
            parameter.requires_grad_(False)
        self.rgbd_encoder.eval()
        betas = _squared_cosine_betas(DIFFUSION_STEPS)
        alphas_cumprod = torch.cumprod(1.0 - betas, dim=0)
        self.register_buffer("diffusion_betas", betas, persistent=False)
        self.register_buffer(
            "diffusion_alphas_cumprod", alphas_cumprod, persistent=False
        )

    def train(self, mode: bool = True):
        super().train(mode)
        self.rgbd_encoder.eval()
        return self

    @torch.no_grad()
    def encode_observation(
        self,
        camera_rgb_history: torch.Tensor,
        camera_depth: torch.Tensor,
    ) -> torch.Tensor:
        return self.rgbd_encoder(camera_rgb_history, camera_depth)

    def encode_point_goal(self, camera_point_goal: torch.Tensor) -> torch.Tensor:
        return self.point_encoder(camera_point_goal.float()).unsqueeze(1)

    def add_noise(
        self,
        camera_local_clean_actions: torch.Tensor,
        camera_local_noise_actions: torch.Tensor,
        timestep: torch.Tensor,
    ) -> torch.Tensor:
        alpha = self.diffusion_alphas_cumprod[timestep].to(
            camera_local_clean_actions.dtype
        )
        alpha = alpha.view(-1, 1, 1)
        return (
            alpha.sqrt() * camera_local_clean_actions
            + (1.0 - alpha).sqrt() * camera_local_noise_actions
        )

    def diffusion_loss(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        camera_local_clean_actions = batch["camera_local_actions"].float()
        batch_size = camera_local_clean_actions.shape[0]
        camera_local_noise_actions = torch.randn_like(camera_local_clean_actions)
        timestep = torch.randint(
            0,
            DIFFUSION_STEPS,
            (batch_size,),
            device=camera_local_clean_actions.device,
        )
        camera_local_noisy_actions = self.add_noise(
            camera_local_clean_actions, camera_local_noise_actions, timestep
        )
        camera_rgbd_embedding = self.encode_observation(
            batch["camera_rgb_history"], batch["camera_depth"]
        )
        camera_point_goal = batch["camera_point_goal"]
        camera_point_goal_embedding = self.encode_point_goal(camera_point_goal)
        camera_local_noise_prediction = self.predict_noise(
            camera_local_noisy_actions,
            timestep,
            camera_point_goal_embedding,
            camera_rgbd_embedding,
        )
        return F.mse_loss(
            camera_local_noise_prediction, camera_local_noise_actions
        )

    def _reverse_step(
        self, sample: torch.Tensor, noise_prediction: torch.Tensor, timestep: int
    ) -> torch.Tensor:
        alpha_prod = self.diffusion_alphas_cumprod[timestep].to(sample.dtype)
        previous_alpha_prod = (
            self.diffusion_alphas_cumprod[timestep - 1].to(sample.dtype)
            if timestep > 0 else sample.new_tensor(1.0)
        )
        beta_prod = 1.0 - alpha_prod
        predicted_clean = (
            sample - beta_prod.sqrt() * noise_prediction
        ) / alpha_prod.sqrt()
        predicted_clean = predicted_clean.clamp(-1.0, 1.0)
        current_alpha = alpha_prod / previous_alpha_prod
        current_beta = 1.0 - current_alpha
        clean_coefficient = previous_alpha_prod.sqrt() * current_beta / beta_prod
        sample_coefficient = current_alpha.sqrt() * (1.0 - previous_alpha_prod) / beta_prod
        previous = clean_coefficient * predicted_clean + sample_coefficient * sample
        if timestep > 0:
            variance = (
                (1.0 - previous_alpha_prod) / beta_prod * current_beta
            ).clamp(min=1e-20)
            previous = previous + variance.sqrt() * torch.randn_like(sample)
        return previous

    @torch.no_grad()
    def sample_candidates(
        self,
        camera_rgb_history: torch.Tensor,
        camera_depth: torch.Tensor,
        camera_point_goal: torch.Tensor,
        *,
        num_candidates: int = 8,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if num_candidates <= 0:
            raise ValueError("num_candidates must be positive")
        camera_rgbd_embedding = self.encode_observation(
            camera_rgb_history, camera_depth
        )
        camera_point_goal_embedding = self.encode_point_goal(camera_point_goal)
        batch = camera_point_goal.shape[0]
        camera_rgbd_embedding = torch.repeat_interleave(
            camera_rgbd_embedding, num_candidates, dim=0
        )
        camera_point_goal_embedding = torch.repeat_interleave(
            camera_point_goal_embedding, num_candidates, dim=0
        )
        camera_local_actions = torch.randn(
            batch * num_candidates,
            self.predict_size,
            ACTION_DIM,
            device=camera_point_goal.device,
        )
        for timestep in reversed(range(DIFFUSION_STEPS)):
            times = torch.full(
                (len(camera_local_actions),),
                timestep,
                dtype=torch.long,
                device=camera_local_actions.device,
            )
            camera_local_noise_prediction = self.predict_noise(
                camera_local_actions,
                times,
                camera_point_goal_embedding,
                camera_rgbd_embedding,
            )
            camera_local_actions = self._reverse_step(
                camera_local_actions,
                camera_local_noise_prediction,
                timestep,
            )
        scores = self.predict_critic(camera_local_actions, camera_rgbd_embedding)
        camera_local_trajectories = torch.cumsum(
            camera_local_actions / ACTION_SCALE, dim=1
        ).reshape(batch, num_candidates, self.predict_size, ACTION_DIM)
        # Preserve the official NavDP stop-trajectory postprocessing: very
        # short candidates keep only their angular component.
        short = camera_local_trajectories[:, :, -1, :2].norm(dim=-1) < 0.5
        camera_local_trajectories[short] = (
            camera_local_trajectories[short] * camera_local_trajectories.new_tensor(
            [0.0, 0.0, 1.0]
            )
        )
        return camera_local_trajectories, scores.reshape(batch, num_candidates)

    @torch.no_grad()
    def sample_camera_local_trajectories(
        self,
        camera_rgb_history: torch.Tensor,
        camera_depth: torch.Tensor,
        camera_point_goal: torch.Tensor,
        *,
        num_candidates: int = 8,
    ) -> torch.Tensor:
        camera_local_trajectories, _ = self.sample_candidates(
            camera_rgb_history,
            camera_depth,
            camera_point_goal,
            num_candidates=num_candidates,
        )
        return camera_local_trajectories

    def load_pretrained(
        self, source: str | Path | dict[str, torch.Tensor]
    ) -> dict[str, Any]:
        """Load every required point-goal tensor and reject partial loads."""
        state = (
            torch.load(source, map_location="cpu", weights_only=True)
            if isinstance(source, (str, Path)) else source
        )
        if not isinstance(state, dict) or not all(
            isinstance(key, str) for key in state
        ):
            raise ValueError("NavDP pretrained weights must be a raw state_dict")

        ignored_prefixes = (
            "image_encoder.", "image_aux_head.", "pixel_encoder.",
            "pixel_aux_head.", "decoder_layer.",
        )
        expected = self.state_dict()
        selected: dict[str, torch.Tensor] = {}
        shape_errors: list[str] = []
        unexpected: list[str] = []
        ignored: list[str] = []
        for key, value in state.items():
            if key.startswith(ignored_prefixes):
                ignored.append(key)
            elif key not in expected:
                unexpected.append(key)
            elif tuple(value.shape) != tuple(expected[key].shape):
                shape_errors.append(
                    f"{key}: checkpoint={tuple(value.shape)} model={tuple(expected[key].shape)}"
                )
            else:
                selected[key] = value
        missing = [key for key in expected if key not in selected]
        if shape_errors or missing or unexpected:
            details = []
            if missing:
                details.append(f"missing={missing[:12]}")
            if shape_errors:
                details.append(f"shape_mismatch={shape_errors[:8]}")
            if unexpected:
                details.append(f"unexpected={unexpected[:12]}")
            raise ValueError("Invalid NavDP checkpoint: " + "; ".join(details))
        self.load_state_dict(selected, strict=True)
        return {
            "loaded": len(selected),
            "ignored": len(ignored),
            "total": len(state),
        }
