"""Flow Trajectory Policy — Stage 1 imitation learning via CFM.

Trains a generative trajectory model that maps s_t → N candidate
trajectories (a_t, ..., a_{t+H-1}) using Conditional Flow Matching
on PPO rollout data.  No Critic, no RL.

Architecture:
  Encoder  : one of spatial RGB-D tokens, frozen NavDP tokens, or dynamic
             pedestrian BEV tokens, plus shared goal/scene tokens.
  Velocity : FLUX-style causal conditional Transformer decoder.
  Training : CFM loss  L = E[||v_θ(x_t,s,t) - (τ-ε)||²].
  Inference: 5-step Euler ODE, N samples with different initial noise.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from flow_matching.path import CondOTProbPath
    from flow_matching.solver import ODESolver
    _FM_LIB_AVAILABLE = True
except ImportError:
    _FM_LIB_AVAILABLE = False

from CrowdSim.ppo.ppo_policy import (
    DepthEncoder,
    MapEncoder,
    flatten_neighbor_observation,
    make_mlp,
    normalize_dims,
)
from CrowdSim.flow.local_bev_encoder import LocalBEVEncoder

_FROZEN_RGB_BACKBONE_PREFIXES = (
    "rgb_encoder.vit.",
    "local_bev_encoder.rgb_encoder.vit.",
)


def flow_checkpoint_architecture(checkpoint: dict) -> dict[str, object]:
    """Return normalized architecture metadata, inferring legacy shape fields."""
    architecture = dict(checkpoint.get("architecture") or {})
    state = checkpoint.get("model") or {}
    pos_embed = state.get("traj_pos_embed.weight")
    if isinstance(pos_embed, torch.Tensor) and pos_embed.ndim == 2:
        architecture.setdefault("horizon", int(pos_embed.shape[0]))
        architecture.setdefault("decoder_dim", int(pos_embed.shape[1]))
    layer_ids = {
        int(key.split(".")[2])
        for key in state
        if key.startswith("decoder.layers.")
        and len(key.split(".")) > 2
        and key.split(".")[2].isdigit()
    }
    if layer_ids:
        architecture.setdefault("decoder_layers", max(layer_ids) + 1)
    architecture.setdefault("flow_steps", 5)
    if "use_neighbors" not in architecture:
        vector_obs_dim = architecture.get("vector_obs_dim")
        vector_input_dim = architecture.get("vector_input_dim")
        if vector_obs_dim is not None and vector_input_dim is not None:
            architecture["use_neighbors"] = (
                int(vector_input_dim) > int(vector_obs_dim)
            )
        else:
            # Earliest supported checkpoints always flattened neighbors.
            architecture["use_neighbors"] = True
    has_map_weights = any(key.startswith("map_encoder.") for key in state)
    has_depth_weights = any(key.startswith("depth_encoder.") for key in state)
    has_rgb_weights = any(key.startswith("rgb_encoder.") for key in state)
    architecture.setdefault("map_enabled", has_map_weights)
    architecture.setdefault("map_size", 0)
    architecture.setdefault("depth_enabled", has_depth_weights)
    architecture.setdefault("rgb_enabled", has_rgb_weights)
    if architecture["map_enabled"] and int(architecture["map_size"]) <= 0:
        raise ValueError(
            "Checkpoint contains map encoder weights but no valid map_size metadata."
        )
    for modality in ("depth", "rgb"):
        if architecture[f"{modality}_enabled"] and int(
            architecture.get(f"{modality}_size", 0)
        ) <= 0:
            raise ValueError(
                f"Checkpoint contains {modality} encoder weights but no valid "
                f"{modality}_size metadata."
            )
    if "depth_encoder_type" not in architecture and architecture.get("depth_enabled"):
        architecture["depth_encoder_type"] = (
            "ViTDepthEncoder"
            if any(key.startswith("depth_encoder.vit.") for key in state)
            else "DepthEncoder"
        )
    if "rgb_encoder_type" not in architecture and architecture.get("rgb_enabled"):
        architecture["rgb_encoder_type"] = (
            "ViTRGBEncoder"
            if any(key.startswith("rgb_encoder.vit.") for key in state)
            else "RGBEncoder"
        )
    return architecture


def flow_policy_kwargs(
    checkpoint: dict,
    **overrides,
) -> dict[str, object]:
    """Build complete constructor kwargs from checkpoint architecture."""
    architecture = flow_checkpoint_architecture(checkpoint)
    required = ("obs_dim", "vector_obs_dim", "horizon", "decoder_dim", "decoder_layers")
    missing = [key for key in required if key not in architecture]
    if missing:
        raise ValueError(f"Flow checkpoint cannot infer model fields: {missing}")
    kwargs = {
        key: architecture[key]
        for key in (
            "obs_dim", "vector_obs_dim", "horizon", "decoder_dim",
            "decoder_layers", "flow_steps", "num_neighbors", "neighbor_dim",
            "use_neighbors", "map_enabled", "map_size", "depth_enabled",
            "depth_size", "depth_max_range", "rgb_enabled", "rgb_size", "vector_hidden_dims",
            "map_encoder_channels", "map_encoder_kernel_sizes",
            "map_encoder_strides", "map_encoder_paddings", "map_feature_dim",
            "depth_encoder_channels", "depth_encoder_kernel_sizes",
            "depth_encoder_strides", "depth_encoder_paddings", "depth_feature_dim",
            "rgb_encoder_channels", "rgb_encoder_kernel_sizes",
            "rgb_encoder_strides", "rgb_encoder_paddings", "rgb_feature_dim",
            "visual_backbone_type", "pedestrian_bev_size",
            "pedestrian_bev_grid", "pedestrian_bev_future_times",
            "pedestrian_bev_x_range", "pedestrian_bev_y_range",
            "pedestrian_bev_depth_weight", "pedestrian_bev_rgb_weight",
            "camera_horizontal_fov", "camera_position",
            "neighbor_radius", "max_linear_velocity", "ode_method",
        )
        if key in architecture
    }
    kwargs["depth_use_vit"] = "vit" in str(
        architecture.get("depth_encoder_type", "")
    ).lower()
    kwargs["rgb_use_vit"] = "vit" in str(
        architecture.get("rgb_encoder_type", "")
    ).lower()
    kwargs.update(overrides)
    return kwargs


def apply_flow_checkpoint_to_config(config: dict, checkpoint: dict) -> dict[str, object]:
    """Apply checkpoint-owned observation settings before CrowdSim is built."""
    architecture = flow_checkpoint_architecture(checkpoint)
    rl = config.setdefault("navigation", {}).setdefault("rl", {})
    for key in (
        "use_neighbors", "num_neighbors", "map_enabled", "map_size",
        "depth_enabled", "depth_size", "depth_max_range", "rgb_enabled", "rgb_size",
    ):
        if key in architecture:
            rl[key] = architecture[key]
    if "depth_encoder_type" in architecture:
        rl["depth_use_vit"] = "vit" in str(
            architecture["depth_encoder_type"]
        ).lower()
    if "rgb_encoder_type" in architecture:
        rl["rgb_use_vit"] = "vit" in str(
            architecture["rgb_encoder_type"]
        ).lower()
    return architecture


def print_flow_model_summary(model: nn.Module, *, title: str) -> None:
    """Print model architecture and top-level parameter trainability."""
    print(f"\n[{title}] Model architecture")
    architecture_fn = getattr(model, "checkpoint_architecture", None)
    if callable(architecture_fn):
        for key, value in architecture_fn().items():
            print(f"  {key}: {value}")

    print(f"[{title}] Top-level modules")
    for name, module in model.named_children():
        total = sum(parameter.numel() for parameter in module.parameters())
        trainable = sum(
            parameter.numel()
            for parameter in module.parameters()
            if parameter.requires_grad
        )
        if trainable == 0:
            state = "frozen"
        elif trainable == total:
            state = "trainable"
        else:
            state = "partially trainable"
        print(
            f"  {name:<24} {type(module).__name__:<24} "
            f"params={total:>11,}  trainable={trainable:>11,}  {state}"
        )

    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )
    print(
        f"[{title}] Parameters: total={total:,}  trainable={trainable:,}  "
        f"frozen={total - trainable:,}\n"
    )


def integrate_normalized_actions_midpoint(
    actions: torch.Tensor,
    max_linear_velocity: float,
    max_angular_velocity: float,
    dt: float,
) -> torch.Tensor:
    """Integrate normalized unicycle actions with the drive's midpoint rule.

    Positions are returned in the robot-local frame at the start of the
    trajectory.  This matches ``RobotDrive._apply_kinematic``.
    """
    linear = actions[..., 0].clamp(0.0, 1.0) * float(max_linear_velocity)
    angular = actions[..., 1].clamp(-1.0, 1.0) * float(max_angular_velocity)
    yaw_delta = angular * float(dt)
    yaw_after = torch.cumsum(yaw_delta, dim=-1)
    yaw_before = yaw_after - yaw_delta
    yaw_mid = yaw_before + 0.5 * yaw_delta
    displacement = torch.stack(
        (
            linear * torch.cos(yaw_mid) * float(dt),
            linear * torch.sin(yaw_mid) * float(dt),
        ),
        dim=-1,
    )
    return torch.cumsum(displacement, dim=-2)


def integrate_normalized_actions_midpoint_numpy(
    actions: np.ndarray,
    max_linear_velocity: float,
    max_angular_velocity: float,
    dt: float,
    *,
    initial_xy: np.ndarray | tuple[float, float] = (0.0, 0.0),
    initial_yaw: float = 0.0,
    include_initial: bool = False,
) -> np.ndarray:
    """Integrate normalized actions with ``RobotDrive``'s midpoint rule."""
    actions = np.asarray(actions)
    if actions.ndim < 2 or actions.shape[-1] != 2:
        raise ValueError(f"Expected actions [..., H, 2], got {actions.shape}")

    linear = np.clip(actions[..., 0], 0.0, 1.0) * float(max_linear_velocity)
    angular = np.clip(actions[..., 1], -1.0, 1.0) * float(max_angular_velocity)
    yaw_delta = angular * float(dt)
    yaw_after = np.cumsum(yaw_delta, axis=-1) + float(initial_yaw)
    yaw_mid = yaw_after - 0.5 * yaw_delta
    displacement = np.stack(
        (
            linear * np.cos(yaw_mid) * float(dt),
            linear * np.sin(yaw_mid) * float(dt),
        ),
        axis=-1,
    )
    positions = np.cumsum(displacement, axis=-2)
    positions = positions + np.asarray(initial_xy, dtype=positions.dtype)
    if not include_initial:
        return positions

    initial = np.broadcast_to(
        np.asarray(initial_xy, dtype=positions.dtype),
        (*positions.shape[:-2], 1, 2),
    )
    return np.concatenate((initial, positions), axis=-2)


class _VelocityCallable:
    """Non-module adapter making FlowTrajectoryPolicy._velocity compatible
    with flow_matching.solver.ODESolver.

    ODESolver calls  velocity_model(x=x, t=t, **model_extras).
    We pass ``cond`` as a model_extra so _velocity receives it correctly.
    """

    def __init__(self, policy: "FlowTrajectoryPolicy") -> None:
        self._policy = policy

    def __call__(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        cond: torch.Tensor,
    ) -> torch.Tensor:
        # torchdiffeq may pass t as a 0-dim scalar tensor; _velocity handles it.
        return self._policy._velocity(x, t, cond)


# ─────────────────────────────────────────────────────────────────
# Time-step embedding
# ─────────────────────────────────────────────────────────────────

class SinusoidalEmb(nn.Module):
    """Embed scalar time-step t ∈ [0,1] → (B, dim).

    Sin/cos encoding is followed by a small learnable SiLU MLP, allowing the model to
    non-linearly separate nearby time steps — e.g. t=0.1 and t=0.2 map to
    more distinct representations than the fixed sinusoidal encoding alone.
    """

    def __init__(self, dim: int) -> None:
        super().__init__()
        if dim % 2 != 0:
            raise ValueError(
                f"SinusoidalEmb requires even dim (got {dim}). "
                "sin/cos halves must be equal length."
            )
        self.dim = dim
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.SiLU(),
            nn.Linear(dim * 2, dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        # t: (B,)
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000) * torch.arange(half, device=t.device) / half
        )
        x      = t[:, None] * freqs[None]               # (B, half)
        sincos = torch.cat([x.sin(), x.cos()], dim=-1)  # (B, dim)
        return self.mlp(sincos)                          # (B, dim)  learnable


class _LearnablePositionalEncoding(nn.Module):
    """FLUX-compatible learned positional table for condition tokens."""

    def __init__(self, dim: int, max_len: int) -> None:
        super().__init__()
        self.position_embedding = nn.Embedding(int(max_len), int(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        length = x.shape[1]
        capacity = self.position_embedding.num_embeddings
        if length > capacity:
            raise ValueError(
                f"Condition length {length} exceeds positional capacity {capacity}"
            )
        positions = torch.arange(length, device=x.device).unsqueeze(0)
        return self.position_embedding(positions).expand(x.shape[0], -1, -1)


# ─────────────────────────────────────────────────────────────────
# Main model
# ─────────────────────────────────────────────────────────────────

class FlowTrajectoryPolicy(nn.Module):
    """Pure imitation-learning flow policy.

    Parameters
    ----------
    obs_dim, vector_obs_dim :
        Must match the CrowdSim environment.
    depth_enabled, depth_size :
        Whether to consume depth images.
    horizon :
        Number of future actions to generate per trajectory (H).
    n_samples :
        Number of candidate trajectories at inference time (N).
    flow_steps :
        Euler ODE integration steps (5 is sufficient for Rectified Flow).
    decoder_dim, decoder_layers :
        Conditional Transformer width and depth.
    vector_hidden_dims, depth_feature_dim :
        Encoder hyper-parameters — must match the PPO checkpoint you load
        weights from, or be kept at the CrowdSim defaults.
    """

    def __init__(
        self,
        obs_dim: int,
        vector_obs_dim: int,
        depth_enabled: bool = True,
        depth_size: int = 224,
        depth_max_range: float = 5.0,
        horizon: int = 8,
        n_samples: int = 8,
        flow_steps: int = 5,
        decoder_dim: int = 256,
        decoder_layers: int = 16,
        # encoder hyper-params (defaults match ppo.yaml / CrowdSim config)
        vector_hidden_dims: tuple[int, ...] = (128, 128),
        map_enabled: bool = False,
        map_size: int = 0,
        map_encoder_channels: tuple[int, ...] = (8, 16),
        map_encoder_kernel_sizes: tuple[int, ...] = (3, 3),
        map_encoder_strides: tuple[int, ...] = (2, 2),
        map_encoder_paddings: tuple[int, ...] = (1, 1),
        map_feature_dim: int = 64,
        depth_encoder_channels: tuple[int, ...] = (16, 32),
        depth_encoder_kernel_sizes: tuple[int, ...] = (3, 3),
        depth_encoder_strides: tuple[int, ...] = (2, 2),
        depth_encoder_paddings: tuple[int, ...] = (1, 1),
        depth_feature_dim: int = 64,
        depth_use_vit: bool = False,
        rgb_enabled: bool = False,
        rgb_size: int = 224,
        rgb_encoder_channels: tuple[int, ...] = (32, 64),
        rgb_encoder_kernel_sizes: tuple[int, ...] = (3, 3),
        rgb_encoder_strides: tuple[int, ...] = (2, 2),
        rgb_encoder_paddings: tuple[int, ...] = (1, 1),
        rgb_feature_dim: int = 256,
        rgb_use_vit: bool = False,
        visual_backbone_type: str = "spatial_tokens",
        pedestrian_bev_size: int = 64,
        pedestrian_bev_grid: int = 8,
        pedestrian_bev_future_times: tuple[float, ...] = (0.5, 1.0, 1.5, 2.0),
        pedestrian_bev_x_range: tuple[float, float] = (-2.0, 6.0),
        pedestrian_bev_y_range: tuple[float, float] = (-4.0, 4.0),
        pedestrian_bev_depth_weight: float = 0.8,
        pedestrian_bev_rgb_weight: float = 0.2,
        camera_horizontal_fov: float = 90.0,
        camera_position: tuple[float, float, float] = (0.25, 0.0, 0.6),
        neighbor_radius: float = 4.0,
        max_linear_velocity: float = 1.0,
        num_neighbors: int = 4,
        neighbor_dim: int = 5,
        use_neighbors: bool = True,
        # ── flow_matching library options ─────────────────────────
        ode_method: str = "euler",
    ) -> None:
        super().__init__()

        self.obs_dim        = int(obs_dim)
        self.vector_obs_dim = int(vector_obs_dim) if vector_obs_dim > 0 else obs_dim
        self.map_size       = int(map_size)
        self.map_enabled    = bool(map_enabled) and self.map_size > 0
        self.depth_enabled  = bool(depth_enabled)
        self.depth_size     = int(depth_size) if depth_enabled else 0
        if self.depth_enabled and self.depth_size != 224:
            raise ValueError(
                "Flow policy depth input is fixed at 224x224 for ViT compatibility; "
                f"got depth_size={self.depth_size}"
            )
        self.depth_max_range = float(depth_max_range)
        self.rgb_enabled    = bool(rgb_enabled)
        self.rgb_size       = int(rgb_size) if rgb_enabled else 0
        self.visual_backbone_type = str(visual_backbone_type)
        if self.visual_backbone_type not in {
            "spatial_tokens", "navdp", "pedestrian_bev"
        }:
            raise ValueError(
                "visual_backbone_type must be spatial_tokens, navdp or pedestrian_bev, "
                f"got {self.visual_backbone_type!r}"
            )
        if self.visual_backbone_type == "navdp" and not (
            self.depth_enabled and self.rgb_enabled
        ):
            raise ValueError("NavDP backbone requires both RGB and depth")
        if self.visual_backbone_type == "pedestrian_bev":
            if not (self.depth_enabled and self.rgb_enabled):
                raise ValueError("pedestrian_bev requires both RGB and depth")
        self.horizon        = int(horizon)
        self.n_samples      = int(n_samples)
        self.flow_steps     = int(flow_steps)
        self.decoder_dim    = int(decoder_dim)
        self.decoder_layers = int(decoder_layers)
        if self.decoder_dim % 8 != 0:
            raise ValueError(
                f"FLUX decoder_dim must be divisible by 8 heads, got {self.decoder_dim}"
            )
        if self.decoder_layers <= 0:
            raise ValueError("decoder_layers must be positive")
        self.ode_method     = ode_method
        self.num_neighbors  = int(num_neighbors)
        self.neighbor_dim   = int(neighbor_dim)
        self.use_neighbors  = bool(use_neighbors)
        self._encoder_architecture = {
            "map_encoder_channels": tuple(map_encoder_channels),
            "map_encoder_kernel_sizes": tuple(map_encoder_kernel_sizes),
            "map_encoder_strides": tuple(map_encoder_strides),
            "map_encoder_paddings": tuple(map_encoder_paddings),
            "map_feature_dim": int(map_feature_dim),
            "depth_encoder_channels": tuple(depth_encoder_channels),
            "depth_encoder_kernel_sizes": tuple(depth_encoder_kernel_sizes),
            "depth_encoder_strides": tuple(depth_encoder_strides),
            "depth_encoder_paddings": tuple(depth_encoder_paddings),
            "depth_feature_dim": int(depth_feature_dim),
            "rgb_encoder_channels": tuple(rgb_encoder_channels),
            "rgb_encoder_kernel_sizes": tuple(rgb_encoder_kernel_sizes),
            "rgb_encoder_strides": tuple(rgb_encoder_strides),
            "rgb_encoder_paddings": tuple(rgb_encoder_paddings),
            "rgb_feature_dim": int(rgb_feature_dim),
            "ode_method": str(ode_method),
        }
        self.action_selection = "rule"
        self.rule_selection = {
            "dt": 1.0 / 25.0,
            "max_linear_velocity": 1.0,
            "max_angular_velocity": 1.0,
            "goal_distance_scale": 10.0,
            "neighbor_radius": 4.0,
            "safety_distance": 0.8,
            "collision_distance": 0.4,
            "min_forward_speed": 0.1,
            "progress_weight": 4.0,
            "forward_weight": 0.25,
            "safety_weight": 4.0,
            "smoothness_weight": 0.2,
            "stop_weight": 2.0,
            "collision_penalty": 100.0,
        }
        self.last_selection_indices: torch.Tensor | None = None
        self.last_selection_scores: torch.Tensor | None = None
        # Runtime-only temporal state for FLUX/NavDP inference.  It is kept
        # outside state_dict because it belongs to simulator episodes, not to
        # model parameters.
        self._rgb_history_cache: torch.Tensor | None = None
        self._rgb_history_reset_mask: torch.Tensor | None = None

        vector_hidden_dims = normalize_dims(vector_hidden_dims)

        # ── Vector encoder ────────────────────────────────────────
        vector_input_dim = self.vector_obs_dim
        if self.use_neighbors:
            vector_input_dim += (self.num_neighbors + 1) * self.neighbor_dim
        self.vector_encoder = make_mlp(
            input_dim=vector_input_dim,
            hidden_dims=vector_hidden_dims,
        )
        feature_dim = vector_hidden_dims[-1]

        # Reuse the PPO occupancy-map CNN.  The flattened map occupies the
        # slice immediately after the vector observation in ``obs``.
        if self.map_enabled:
            self.map_encoder = MapEncoder(
                map_size=self.map_size,
                channels=map_encoder_channels,
                kernel_sizes=map_encoder_kernel_sizes,
                strides=map_encoder_strides,
                paddings=map_encoder_paddings,
                feature_dim=map_feature_dim,
            )
            feature_dim += map_feature_dim
        else:
            self.map_encoder = None

        # ── Visual encoder ────────────────────────────────────────
        if self.visual_backbone_type == "navdp":
            from CrowdSim.models.navdp_rgbd_backbone import NavDPRGBDBackbone
            self.rgbd_encoder = NavDPRGBDBackbone(
                image_size=224,
                depth_max_range=self.depth_max_range,
            )
            self.navdp_to_cfm = (
                nn.Identity()
                if decoder_dim == NavDPRGBDBackbone.token_dim
                else nn.Linear(NavDPRGBDBackbone.token_dim, decoder_dim)
            )
        else:
            self.rgbd_encoder = None
            self.navdp_to_cfm = None

        self.local_bev_encoder = (
            LocalBEVEncoder(
                decoder_dim=decoder_dim,
                bev_size=pedestrian_bev_size,
                output_grid=pedestrian_bev_grid,
                future_times=pedestrian_bev_future_times,
                x_range=pedestrian_bev_x_range,
                y_range=pedestrian_bev_y_range,
                depth_max_range=self.depth_max_range,
                horizontal_fov=camera_horizontal_fov,
                camera_position=camera_position,
                depth_weight=pedestrian_bev_depth_weight,
                rgb_weight=pedestrian_bev_rgb_weight,
                neighbor_radius=neighbor_radius,
                max_linear_velocity=max_linear_velocity,
            )
            if self.visual_backbone_type == "pedestrian_bev"
            else None
        )

        # ── Spatial depth encoder ─────────────────────────────────
        if self.visual_backbone_type == "spatial_tokens" and self.depth_enabled:
            if depth_use_vit:
                from CrowdSim.models.vit_depth_encoder import ViTDepthEncoder
                self.depth_encoder = ViTDepthEncoder(
                    feature_dim=depth_feature_dim,
                    freeze=False,   # FLUX-aligned: depth ViT is trainable
                    depth_size=depth_size,
                )
            else:
                self.depth_encoder = DepthEncoder(
                    depth_size=depth_size,
                    channels=depth_encoder_channels,
                    kernel_sizes=depth_encoder_kernel_sizes,
                    strides=depth_encoder_strides,
                    paddings=depth_encoder_paddings,
                    feature_dim=depth_feature_dim,
                )
            depth_token_dim = depth_feature_dim if depth_use_vit else depth_encoder_channels[-1]
            # ViT emits a 16x16 patch grid. Compress to 8x8 while retaining
            # left/right/up/down layout; RGB+depth then contribute 128 tokens.
            self.depth_spatial_grid = 8 if depth_use_vit else 4
            self.depth_token_proj = nn.Linear(depth_token_dim, decoder_dim)
            self.depth_pos_embed = nn.Parameter(torch.zeros(
                1, self.depth_spatial_grid ** 2, decoder_dim
            ))
            nn.init.trunc_normal_(self.depth_pos_embed, std=0.02)
        else:
            self.depth_encoder = None
            self.depth_token_proj = None
            self.register_parameter("depth_pos_embed", None)

        # ── Spatial RGB encoder (used only by the spatial-token baseline) ──
        if self.visual_backbone_type == "spatial_tokens" and self.rgb_enabled:
            if rgb_use_vit:
                from CrowdSim.models.vit_encoder import ViTRGBEncoder
                self.rgb_encoder = ViTRGBEncoder(
                    feature_dim=rgb_feature_dim,
                    freeze=True,
                )
            else:
                from CrowdSim.ppo.ppo_policy import RGBEncoder
                self.rgb_encoder = RGBEncoder(
                    rgb_size=rgb_size,
                    channels=rgb_encoder_channels,
                    kernel_sizes=rgb_encoder_kernel_sizes,
                    strides=rgb_encoder_strides,
                    paddings=rgb_encoder_paddings,
                    feature_dim=rgb_feature_dim,
                )
            rgb_token_dim = rgb_feature_dim if rgb_use_vit else rgb_encoder_channels[-1]
            self.rgb_spatial_grid = 8 if rgb_use_vit else 4
            self.rgb_token_proj = nn.Linear(rgb_token_dim, decoder_dim)
            self.rgb_pos_embed = nn.Parameter(torch.zeros(
                1, self.rgb_spatial_grid ** 2, decoder_dim
            ))
            nn.init.trunc_normal_(self.rgb_pos_embed, std=0.02)
        else:
            self.rgb_encoder = None
            self.rgb_token_proj = None
            self.register_parameter("rgb_pos_embed", None)

        self.feature_dim = feature_dim

        # ── Flow modules ──────────────────────────────────────────
        # Project encoder output to Decoder working dimension
        self.feature_proj = nn.Linear(feature_dim, decoder_dim)

        # obs[0:3] = [goal_dist/max_dist, sin(goal_angle), cos(goal_angle)]
        # Separating goal from the scene embedding lets the Decoder attend to
        # "where to go" independently of "what is around me".
        self.goal_proj = nn.Linear(3, decoder_dim)

        # Sinusoidal time embedding followed by a learnable MLP.
        self.time_emb = SinusoidalEmb(decoder_dim)

        # FLUX uses a single linear trajectory-token embedding.
        self.traj_input_embed = nn.Linear(2, decoder_dim)
        self.traj_pos_embed   = nn.Embedding(horizon, decoder_dim)

        # FLUX decoder geometry: learned condition positions, 8 heads,
        # GELU/Pre-LN TransformerDecoder layers, and causal trajectory attention.
        self.cond_pos_embed = _LearnablePositionalEncoding(
            decoder_dim, 1 + 2 + 128
        )
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=decoder_dim,
            nhead=8,
            dim_feedforward=decoder_dim * 4,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(
            decoder_layer=decoder_layer,
            num_layers=decoder_layers,
        )
        self.layernorm = nn.LayerNorm(decoder_dim)
        self.register_buffer(
            "causal_mask",
            torch.triu(torch.ones(horizon, horizon, dtype=torch.bool), diagonal=1),
            persistent=False,
        )

        # Action head: decoder hidden → (H, 2) velocity.
        # The velocity field must be unconstrained: the training target
        # v* = τ − ε can reach ≈ ±4 (τ ∈ [-1,1], ε ~ N(0,1)).
        # Clamping velocity to [-1,1] via Tanh would saturate gradients for
        # large displacements.  The final trajectory is clamped to [-1,1] in
        # sample() after ODE integration, not here.
        self.action_head = nn.Linear(decoder_dim, 2)

        # ── flow_matching library (Meta) integration ──────────────
        # CondOTProbPath: stateless path object — no parameters, safe to share.
        # _vel_fn: thin callable adapter for ODESolver compatibility.
        if _FM_LIB_AVAILABLE:
            self._cfm_path = CondOTProbPath()
            self._vel_fn   = _VelocityCallable(self)
        else:
            self._cfm_path = None
            self._vel_fn   = None
            if ode_method != "euler":
                raise ImportError(
                    "flow_matching library required for non-Euler ODE methods. "
                    "Install with: pip install flow_matching"
                )

    # ─────────────────────────────────────────────────────────────
    # Scene and spatial visual encoders
    # ─────────────────────────────────────────────────────────────

    def encode(
        self, obs: torch.Tensor,
        neighbors: torch.Tensor | None = None,
        neighbor_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return non-visual scene features.

        RGB and depth deliberately remain spatial token sequences and are
        appended in :meth:`_build_cond`; they are never globally pooled here.
        """
        if self.use_neighbors:
            if neighbors is None or neighbor_mask is None:
                raise ValueError(
                    "neighbors and neighbor_mask are required when "
                    "use_neighbors=True"
                )
            vec_obs = flatten_neighbor_observation(
                obs[:, : self.vector_obs_dim], neighbors, neighbor_mask
            )
        else:
            vec_obs = obs[:, : self.vector_obs_dim]
        parts = [self.vector_encoder(vec_obs)]

        if self.map_enabled:
            map_start = self.vector_obs_dim
            map_end = map_start + self.map_size * self.map_size
            if obs.shape[1] < map_end:
                raise ValueError(
                    f"map_enabled=True requires at least {map_end} obs values, "
                    f"got {obs.shape[1]}"
                )
            local_map = obs[:, map_start:map_end].reshape(
                obs.shape[0], self.map_size, self.map_size
            )
            parts.append(self.map_encoder(local_map))

        return torch.cat(parts, dim=-1)   # (B, feature_dim)

    @staticmethod
    def _validate_depth(depth: torch.Tensor) -> torch.Tensor:
        if not depth.is_floating_point():
            raise TypeError(
                "CFM depth input must be normalized floating point [0,1], "
                f"got {depth.dtype}"
            )
        depth = depth.float()
        if depth.numel() and (
            depth.min().item() < -1e-4 or depth.max().item() > 1.0001
        ):
            raise ValueError("CFM depth input must be normalized to [0,1]")
        return depth.clamp(0.0, 1.0)

    @staticmethod
    def _normalize_rgb(rgb: torch.Tensor) -> torch.Tensor:
        if rgb.dtype == torch.uint8:
            return rgb.float().div(255.0)
        if not rgb.is_floating_point():
            raise TypeError(f"CFM RGB input must be uint8 or float, got {rgb.dtype}")
        rgb = rgb.float()
        if rgb.numel() and (
            rgb.min().item() < -1e-4 or rgb.max().item() > 1.0001
        ):
            raise ValueError("Floating-point CFM RGB input must be in [0,1]")
        return rgb.clamp(0.0, 1.0)

    @staticmethod
    def _cnn_spatial_features(
        encoder: nn.Module, image: torch.Tensor
    ) -> torch.Tensor:
        """Run a PPO CNN up to its spatial pool and return flattened tokens."""
        x = image
        for layer in encoder.cnn:
            if isinstance(layer, nn.Flatten):
                break
            x = layer(x)
        return x.flatten(2).transpose(1, 2)  # (B, grid², channels)

    @staticmethod
    def _pool_spatial_tokens(
        tokens: torch.Tensor, target_grid: int
    ) -> torch.Tensor:
        """Spatially pool square patch tokens without collapsing their layout."""
        source_grid = math.isqrt(tokens.shape[1])
        if source_grid * source_grid != tokens.shape[1]:
            raise ValueError(
                f"Visual token count must form a square grid, got {tokens.shape[1]}"
            )
        if source_grid == target_grid:
            return tokens
        features = tokens.transpose(1, 2).reshape(
            tokens.shape[0], tokens.shape[2], source_grid, source_grid
        )
        features = F.adaptive_avg_pool2d(features, (target_grid, target_grid))
        return features.flatten(2).transpose(1, 2)

    def _depth_tokens(self, depth: torch.Tensor) -> torch.Tensor:
        if tuple(depth.shape[-2:]) != (self.depth_size, self.depth_size):
            raise ValueError(
                f"Depth input must be [B,{self.depth_size},{self.depth_size}], "
                f"got {tuple(depth.shape)}"
            )
        depth = self._validate_depth(depth)
        if hasattr(self.depth_encoder, "extract_spatial_features"):
            tokens = self.depth_encoder.extract_spatial_features(depth)
        else:
            if depth.dim() == 3:
                depth = depth.unsqueeze(1)
            tokens = self._cnn_spatial_features(self.depth_encoder, depth)
        tokens = self._pool_spatial_tokens(tokens, self.depth_spatial_grid)
        return self.depth_token_proj(tokens) + self.depth_pos_embed

    def _rgb_tokens(self, rgb: torch.Tensor) -> torch.Tensor:
        rgb = self._normalize_rgb(rgb)
        if rgb.dim() == 4 and rgb.shape[-1] == 3:
            rgb = rgb.permute(0, 3, 1, 2).contiguous()
        if hasattr(self.rgb_encoder, "extract_spatial_features"):
            tokens = self.rgb_encoder.extract_spatial_features(rgb)
        else:
            tokens = self._cnn_spatial_features(self.rgb_encoder, rgb)
        tokens = self._pool_spatial_tokens(tokens, self.rgb_spatial_grid)
        return self.rgb_token_proj(tokens) + self.rgb_pos_embed

    def reset_rgb_history(self, reset_mask: torch.Tensor | None = None) -> None:
        """Clear all, or mark selected robot histories for reinitialization."""
        if reset_mask is None:
            self._rgb_history_cache = None
            self._rgb_history_reset_mask = None
            return
        if reset_mask.dim() != 1:
            raise ValueError("RGB history reset mask must be one-dimensional")
        mask = reset_mask.detach().to(dtype=torch.bool)
        if self._rgb_history_cache is not None:
            if len(mask) != len(self._rgb_history_cache):
                raise ValueError(
                    "RGB history reset mask batch does not match cached robots"
                )
            mask = mask.to(self._rgb_history_cache.device)
        if self._rgb_history_reset_mask is None:
            self._rgb_history_reset_mask = mask
        else:
            self._rgb_history_reset_mask = (
                self._rgb_history_reset_mask.to(mask.device) | mask
            )

    def _append_rgb_history(self, rgb: torch.Tensor) -> torch.Tensor:
        """Convert a current RGB frame into an episode-safe eight-frame memory."""
        if rgb.dim() != 4:
            raise ValueError(
                f"Current RGB must be [B,3,H,W] or [B,H,W,3], got {tuple(rgb.shape)}"
            )
        if rgb.shape[-1] == 3:
            frame = rgb.permute(0, 3, 1, 2).contiguous()
        elif rgb.shape[1] == 3:
            frame = rgb
        else:
            raise ValueError(f"Current RGB has no three-channel axis: {tuple(rgb.shape)}")

        cache = self._rgb_history_cache
        compatible = (
            cache is not None
            and cache.shape[0] == frame.shape[0]
            and cache.shape[2:] == frame.shape[1:]
            and cache.device == frame.device
            and cache.dtype == frame.dtype
        )
        if not compatible:
            cache = frame.new_zeros(
                frame.shape[0], 8, *frame.shape[1:]
            )
            cache[:, -1] = frame
        else:
            cache = torch.cat((cache[:, 1:], frame.unsqueeze(1)), dim=1)

        reset_mask = self._rgb_history_reset_mask
        if reset_mask is not None:
            if len(reset_mask) != len(frame):
                raise ValueError("RGB history reset mask batch does not match RGB batch")
            reset_mask = reset_mask.to(frame.device)
            cache[reset_mask] = 0
            cache[reset_mask, -1] = frame[reset_mask]
        self._rgb_history_cache = cache.detach()
        self._rgb_history_reset_mask = None
        return cache

    def _build_spatial_tokens(
        self,
        obs: torch.Tensor,
        depth: torch.Tensor | None,
        rgb: torch.Tensor | None,
    ) -> torch.Tensor:
        """Encode directly concatenated RGB and depth spatial tokens."""
        tokens = []
        if self.depth_enabled:
            if depth is None:
                depth = torch.zeros(
                    obs.shape[0], self.depth_size, self.depth_size,
                    device=obs.device,
                )
            tokens.append(self._depth_tokens(depth))
        if self.rgb_enabled:
            if rgb is None:
                rgb = torch.zeros(
                    obs.shape[0], 3, self.rgb_size, self.rgb_size,
                    dtype=torch.uint8, device=obs.device,
                )
            tokens.append(self._rgb_tokens(rgb))
        if not tokens:
            return obs.new_empty((obs.shape[0], 0, self.decoder_dim))
        return torch.cat(tokens, dim=1)

    def _build_navdp_tokens(
        self, depth: torch.Tensor | None, rgb: torch.Tensor | None
    ) -> torch.Tensor:
        """Encode the official eight-RGB/one-depth NavDP condition tokens."""
        if depth is None or rgb is None:
            raise ValueError("NavDP backbone requires RGB history and current depth")
        if rgb.dim() == 4:
            rgb = self._append_rgb_history(rgb)
        return self.navdp_to_cfm(self.rgbd_encoder(rgb, depth))

    def _build_pedestrian_bev_tokens(
        self,
        depth: torch.Tensor | None,
        rgb: torch.Tensor | None,
        neighbors: torch.Tensor | None,
        neighbor_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        """Encode current depth geometry and dynamic nearby-agent BEV tokens."""
        if neighbors is None or neighbor_mask is None:
            raise ValueError("pedestrian_bev requires neighbors and neighbor_mask")
        if depth is None or rgb is None:
            raise ValueError("pedestrian_bev requires current RGB and depth")
        return self.local_bev_encoder(rgb, depth, neighbors, neighbor_mask)

    def _build_cond(
        self, obs: torch.Tensor, depth: torch.Tensor | None = None,
        rgb: torch.Tensor | None = None,
        neighbors: torch.Tensor | None = None,
        neighbor_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Build conditions with one of the three explicit encoder baselines.

        The goal and scene are kept as separate tokens.

        ``_velocity`` prepends a time token and exposes the resulting memory to
        every trajectory query through FLUX-style cross-attention.
        """
        scene = self.feature_proj(self.encode(obs, neighbors, neighbor_mask))  # (B, D)
        goal  = self.goal_proj(obs[:, :3])                       # (B, D)
        shared = torch.stack([goal, scene], dim=1)
        if self.visual_backbone_type == "navdp":
            method_tokens = self._build_navdp_tokens(depth, rgb)
        elif self.visual_backbone_type == "pedestrian_bev":
            method_tokens = self._build_pedestrian_bev_tokens(
                depth, rgb, neighbors, neighbor_mask
            )
        else:
            method_tokens = self._build_spatial_tokens(obs, depth, rgb)
        return torch.cat((shared, method_tokens), dim=1)

    # ─────────────────────────────────────────────────────────────
    # Velocity field
    # ─────────────────────────────────────────────────────────────

    def _velocity(
        self,
        x_t: torch.Tensor,                    # (BN, H, 2)  noisy trajectory at time t
        t: "float | torch.Tensor",            # scalar OR (BN,) per-sample tensor
        cond: torch.Tensor,                   # (BN, C, D) goal/scene/visual tokens
    ) -> torch.Tensor:                        # (BN, H, 2)  predicted velocity
        BN = x_t.shape[0]

        # Time embedding: (BN, D)
        # Accept scalar float, 0-dim tensor (torchdiffeq/ODESolver), or (BN,) tensor.
        if isinstance(t, float):
            t_vec = torch.full((BN,), t, device=x_t.device)
        elif isinstance(t, torch.Tensor) and t.dim() == 0:
            t_vec = t.float().to(x_t.device).expand(BN)   # 0-dim → (BN,)
        else:
            t_vec = t.float().to(x_t.device)               # (BN,)
        t_emb = self.time_emb(t_vec)                       # (BN, D)

        # Trajectory tokens with positional encoding
        pos  = torch.arange(self.horizon, device=x_t.device)
        toks = self.traj_input_embed(x_t) + self.traj_pos_embed(pos)  # (BN, H, D)

        # Match FLUX: time is the first memory token; learned positions are
        # added to the complete condition sequence.  Trajectory self-attention
        # is causal while cross-attention can see every condition token.
        memory = torch.cat((t_emb.unsqueeze(1), cond), dim=1)
        memory = memory + self.cond_pos_embed(memory)
        out = self.decoder(
            tgt=toks,
            memory=memory,
            tgt_mask=self.causal_mask,
        )
        out = self.layernorm(out)

        return self.action_head(out)                         # (BN, H, 2)

    # ─────────────────────────────────────────────────────────────
    # ODE sampling  (inference)
    # ─────────────────────────────────────────────────────────────

    @staticmethod
    def encode_action(action: torch.Tensor) -> torch.Tensor:
        """Map actions to a symmetric, linear CFM target space.

        Linear velocity uses an affine ``[0,1] -> [-1,1]`` mapping while
        angular velocity is unchanged.  Keeping angular velocity linear avoids
        amplifying small latent errors through an inverse/forward tanh pair.
        """
        linear = action[..., 0].clamp(0.0, 1.0)
        angular = action[..., 1].clamp(-1.0, 1.0)
        return torch.stack((2.0 * linear - 1.0, angular), dim=-1)

    @staticmethod
    def decode_action(latent: torch.Tensor) -> torch.Tensor:
        """Affinely decode CFM outputs and apply only final action limits."""
        linear = (0.5 * (latent[..., 0] + 1.0)).clamp(0.0, 1.0)
        angular = latent[..., 1].clamp(-1.0, 1.0)
        return torch.stack((linear, angular), dim=-1)

    @classmethod
    def clamp_action(cls, x: torch.Tensor) -> torch.Tensor:
        """Clamp a trajectory to the valid action range, per-dimension.

        Action layout: [..., 0] = v_lin ∈ [0, 1] (forward-only),
                       [..., 1] = v_ang ∈ [-1, 1].

        ODE integration can overshoot beyond the training-data range; this
        clamp brings the executed action back to what ``set_robot_rl_actions``
        (which clips v_lin to [0,1]) will actually honour, so the trajectory
        the policy commits to matches what the robot runs.  The previous
        ``x.clamp(-1, 1)`` allowed negative v_lin that was then silently
        dropped to 0 by the drive layer.
        """
        return cls.decode_action(x)

    @torch.no_grad()
    def sample(
        self,
        obs: torch.Tensor,
        depth: torch.Tensor | None = None,
        rgb: torch.Tensor | None = None,
        n_samples: int | None = None,
        neighbors: torch.Tensor | None = None,
        neighbor_mask: torch.Tensor | None = None,
        condition: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Sample N candidate trajectories via Euler ODE integration.

        Returns
        -------
        trajectories : (B, N, H, 2)
        """
        N   = n_samples or self.n_samples
        B   = obs.shape[0]

        # Validation can reuse a precomputed visual condition for both CFM loss
        # and sampling.  This avoids running the frozen RGBD backbone twice.
        cond = (
            self._build_cond(obs, depth, rgb, neighbors, neighbor_mask)
            if condition is None else condition
        )
        if cond.shape[0] != B:
            raise ValueError(
                f"Condition batch {cond.shape[0]} does not match observation batch {B}"
            )
        cond = cond.repeat_interleave(N, dim=0)                         # (B*N, 2, D)

        # Start from N independent noise samples  (t=0 in the CFM convention)
        x = torch.randn(B * N, self.horizon, 2, device=obs.device)

        time_grid = torch.linspace(0.0, 1.0, self.flow_steps + 1, device=obs.device)

        if _FM_LIB_AVAILABLE and self._vel_fn is not None:
            # ── Meta flow_matching ODESolver ──────────────────────
            # Supports euler / midpoint / heun3 / dopri5 via torchdiffeq.
            # cond is forwarded as a model_extra keyword argument.
            solver = ODESolver(velocity_model=self._vel_fn)
            x = solver.sample(
                x_init   = x,
                step_size= 1.0 / self.flow_steps,
                method   = self.ode_method,
                time_grid= time_grid,
                cond     = cond,        # forwarded as **model_extras
            )
        else:
            # ── Fallback: manual Euler (no library dependency) ────
            for i in range(self.flow_steps):
                dt = (time_grid[i + 1] - time_grid[i]).item()
                x  = x + self._velocity(x, time_grid[i].item(), cond) * dt

        # Clamp to the valid per-dimension action range after ODE integration.
        return self.decode_action(x).reshape(B, N, self.horizon, 2)

    # ─────────────────────────────────────────────────────────────
    # CFM training loss
    # ─────────────────────────────────────────────────────────────

    def _cfm_loss_per_sample(
        self,
        obs: torch.Tensor,              # (B, obs_dim)
        depth: torch.Tensor | None,     # (B, D, D) or None
        target_traj: torch.Tensor,      # (B, H, 2)
        eps: torch.Tensor,              # (B, H, 2)  fixed noise
        t: torch.Tensor,                # (B,)       fixed time steps
        rgb: torch.Tensor | None = None,
        neighbors: torch.Tensor | None = None,
        neighbor_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:                  # (B,)       per-sample MSE loss
        """Per-sample CFM loss used by CFM and WTA training.

        Returns unreduced losses (B,) so callers can average them or perform
        per-sample winner selection.
        """
        cond = self._build_cond(obs, depth, rgb, neighbors, neighbor_mask)
        return self._cfm_loss_from_condition_per_sample(
            cond, target_traj, eps, t
        )

    def _cfm_loss_from_condition_per_sample(
        self,
        cond: torch.Tensor,
        target_traj: torch.Tensor,
        eps: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        """Compute unreduced CFM loss from an already encoded condition."""
        if cond.shape[0] != target_traj.shape[0]:
            raise ValueError(
                f"Condition batch {cond.shape[0]} does not match target batch "
                f"{target_traj.shape[0]}"
            )

        if _FM_LIB_AVAILABLE and self._cfm_path is not None:
            # ── Meta flow_matching CondOTProbPath ─────────────────
            # path.sample returns PathSample with x_t and dx_t (= target - noise).
            ps       = self._cfm_path.sample(t=t, x_0=eps, x_1=target_traj)
            x_t      = ps.x_t
            v_target = ps.dx_t
        else:
            # ── Fallback: inline CondOT (no library dependency) ───
            t_exp    = t[:, None, None]
            x_t      = (1.0 - t_exp) * eps + t_exp * target_traj
            v_target = target_traj - eps

        v_pred = self._velocity(x_t, t, cond)
        return F.mse_loss(v_pred, v_target, reduction='none').mean(dim=(-2, -1))  # (B,)

    def _sample_t(self, B: int, device: torch.device) -> torch.Tensor:
        """Sample standard conditional-flow-matching times uniformly."""
        return torch.rand(B, device=device)

    def cfm_loss(
        self,
        obs: torch.Tensor,              # (B, obs_dim)
        depth: torch.Tensor | None,     # (B, depth_size, depth_size) or None
        target_traj: torch.Tensor,      # (B, H, 2)  PPO rollout actions
        rgb: torch.Tensor | None = None,
        neighbors: torch.Tensor | None = None,
        neighbor_mask: torch.Tensor | None = None,
        condition: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Conditional Flow Matching loss (scalar) for Stage-1 imitation training.

        L = E_{t,ε} [ ||v_θ(x_t, s, t) - (τ - ε)||² ]

        where  x_t = (1-t)·ε + t·τ  is the straight-line interpolant.
        """
        target_traj = self.encode_action(target_traj)
        B   = obs.shape[0]
        t   = self._sample_t(B, obs.device)
        eps = torch.randn_like(target_traj)
        if condition is None:
            losses = self._cfm_loss_per_sample(
                obs, depth, target_traj, eps, t, rgb, neighbors, neighbor_mask
            )
        else:
            losses = self._cfm_loss_from_condition_per_sample(
                condition, target_traj, eps, t
            )
        return losses.mean()

    def cfm_loss_wta(
        self,
        obs: torch.Tensor,              # (B, obs_dim)
        depth: torch.Tensor | None,     # (B, D, D) or None
        target_traj: torch.Tensor,      # (B, H, 2)
        K: int = 8,
        rgb: torch.Tensor | None = None,
        neighbors: torch.Tensor | None = None,
        neighbor_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Winner-Takes-All CFM loss (no anchors).

        Selects the noise vector whose t=0 velocity prediction is closest to
        the target trajectory, then computes the standard CFM loss only for
        that winner.  The other K-1 noise samples receive no gradient this
        step — they will win on other training samples instead.

        Algorithm
        ---------
        1. Sample K independent noise vectors  ε_1, ..., ε_K ~ N(0, I)
        2. Estimate each one's approximate endpoint at t=0 (single forward):
               τ̂_k = ε_k + v_θ(ε_k, s, t=0)
        3. Winner:  k* = argmin_k ||τ̂_k - τ*||²
        4. CFM loss on winner only:
               L = E_{t,ε_{k*}} [||v_θ(x_t, s, t) - (τ* - ε_{k*})||²]

        Why this helps diversity
        -------------------------
        With standard CFM all K samples converge toward τ*.  WTA breaks this
        symmetry: different training samples (left-turn, right-turn, …) tend to
        assign different noise regions as winner, so over many gradient steps
        each noise region specialises in a different behavioural mode.

        Limitation vs anchored WTA
        --------------------------
        Without fixed anchors, winner identity is unstable — the same type of
        training sample may select a different k* at different training steps,
        slowing specialisation.  Anchored WTA (FlowPilot) solves this by
        fixing mode identities via K-means cluster centres.
        """
        target_traj = self.encode_action(target_traj)
        B, H = target_traj.shape[:2]

        # ── Step 1: K noise candidates ────────────────────────────
        eps_all = torch.randn(B, K, H, 2, device=obs.device)   # (B, K, H, 2)

        # ── Step 2: Approximate endpoint via single t=0 step ─────
        # No gradient through winner selection — use no_grad here.
        with torch.no_grad():
            cond = self._build_cond(obs, depth, rgb, neighbors, neighbor_mask)
            cond_rep = cond.repeat_interleave(K, dim=0)         # (B*K, 2, D)
            eps_flat = eps_all.reshape(B * K, H, 2)
            v0       = self._velocity(eps_flat, 0.0, cond_rep)  # (B*K, H, 2)
            # τ̂_k = ε_k + v_θ(ε_k, s, t=0)
            tau_hat  = (eps_flat + v0).reshape(B, K, H, 2)      # (B, K, H, 2)

        # ── Step 3: Winner per batch item ─────────────────────────
        # distance: (B, K)  — mean squared error over H×2 elements
        dist     = (tau_hat - target_traj.unsqueeze(1)).pow(2).mean(dim=(-2, -1))
        k_star   = dist.argmin(dim=1)                           # (B,)
        winner_eps = eps_all[torch.arange(B, device=obs.device), k_star]  # (B, H, 2)

        # ── Step 4: Standard CFM loss on winner only ──────────────
        t = self._sample_t(B, obs.device)
        return self._cfm_loss_per_sample(
            obs, depth, target_traj, winner_eps, t, rgb, neighbors, neighbor_mask
        ).mean()

    # ─────────────────────────────────────────────────────────────
    # Inference entry point
    # ─────────────────────────────────────────────────────────────

    def configure_action_selection(self, mode: str = "rule", **values: float) -> None:
        """Configure inference-only selection among generated trajectories."""
        mode = str(mode).lower()
        if mode not in {"rule", "first", "mean"}:
            raise ValueError(
                f"Unknown action selection mode {mode!r}; expected rule, first or mean"
            )
        unknown = set(values) - set(self.rule_selection)
        if unknown:
            raise ValueError(f"Unknown rule-selection parameters: {sorted(unknown)}")
        self.action_selection = mode
        self.rule_selection.update({key: float(value) for key, value in values.items()})

    def _rule_trajectory_scores(
        self,
        trajectories: torch.Tensor,
        obs: torch.Tensor,
        neighbors: torch.Tensor,
        neighbor_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Score complete candidates by progress, safety and control quality."""
        cfg = self.rule_selection
        dt = cfg["dt"]
        max_linear = cfg["max_linear_velocity"]
        max_angular = cfg["max_angular_velocity"]

        linear_action = trajectories[..., 0].clamp(0.0, 1.0)
        angular_action = trajectories[..., 1].clamp(-1.0, 1.0)
        actions = torch.stack((linear_action, angular_action), dim=-1)
        linear = linear_action * max_linear
        robot_xy = integrate_normalized_actions_midpoint(
            actions,
            max_linear,
            max_angular,
            dt,
        )

        goal_distance = obs[:, 0].clamp_min(0.0) * cfg["goal_distance_scale"]
        goal_direction = F.normalize(
            torch.stack((obs[:, 2], obs[:, 1]), dim=-1), dim=-1
        )
        goal_xy = goal_direction * goal_distance[:, None]
        final_distance = torch.linalg.vector_norm(
            goal_xy[:, None] - robot_xy[:, :, -1], dim=-1
        )
        progress = goal_distance[:, None] - final_distance

        previous_action = obs[:, None, None, 3:5].expand(-1, actions.shape[1], -1, -1)
        action_sequence = torch.cat((previous_action, actions), dim=2)
        smoothness = torch.abs(action_sequence[:, :, 1:] - action_sequence[:, :, :-1]).mean(
            dim=(2, 3)
        )
        mean_forward_speed = linear.mean(dim=-1)
        stop_penalty = torch.relu(cfg["min_forward_speed"] - mean_forward_speed)

        distance = neighbors[..., 0].clamp_min(0.0) * cfg["neighbor_radius"]
        neighbor_xy0 = torch.stack(
            (distance * neighbors[..., 2], distance * neighbors[..., 1]), dim=-1
        )
        ego_speed = obs[:, 3] * max_linear
        neighbor_velocity = torch.stack(
            (
                neighbors[..., 3] * max_linear + ego_speed[:, None],
                neighbors[..., 4] * max_linear,
            ),
            dim=-1,
        )
        times = torch.arange(
            1, actions.shape[2] + 1, device=actions.device, dtype=actions.dtype
        ) * dt
        neighbor_xy = neighbor_xy0[:, :, None] + neighbor_velocity[:, :, None] * times[
            None, None, :, None
        ]
        separation = robot_xy[:, :, None] - neighbor_xy[:, None]
        neighbor_distances = torch.linalg.vector_norm(separation, dim=-1).masked_fill(
            ~neighbor_mask[:, None, :, None], float("inf")
        )
        min_neighbor_distance = neighbor_distances.amin(dim=(2, 3))
        proximity = torch.relu(cfg["safety_distance"] - min_neighbor_distance)
        collision = min_neighbor_distance < cfg["collision_distance"]

        return (
            cfg["progress_weight"] * progress
            + cfg["forward_weight"] * mean_forward_speed
            - cfg["safety_weight"] * proximity
            - cfg["smoothness_weight"] * smoothness
            - cfg["stop_weight"] * stop_penalty
            - cfg["collision_penalty"] * collision.to(trajectories.dtype)
        )

    def act(
        self,
        obs: torch.Tensor,
        depth: torch.Tensor | None = None,
        rgb: torch.Tensor | None = None,
        neighbors: torch.Tensor | None = None,
        neighbor_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Generate candidates and select their first command for execution."""
        if neighbors is None or neighbor_mask is None:
            raise ValueError(
                "neighbors and neighbor_mask are required for candidate selection"
            )
        trajs = self.sample(obs, depth, rgb, neighbors=neighbors, neighbor_mask=neighbor_mask)
        if self.action_selection == "rule":
            scores = self._rule_trajectory_scores(trajs, obs, neighbors, neighbor_mask)
            selected = scores.argmax(dim=1)
            batch = torch.arange(trajs.shape[0], device=trajs.device)
            action = trajs[batch, selected, 0]
            self.last_selection_indices = selected.detach()
            self.last_selection_scores = scores.detach()
        elif self.action_selection == "first":
            action = trajs[:, 0, 0]
            self.last_selection_indices = torch.zeros(
                trajs.shape[0], dtype=torch.long, device=trajs.device
            )
            self.last_selection_scores = None
        else:
            action = trajs[:, :, 0].mean(dim=1)
            self.last_selection_indices = None
            self.last_selection_scores = None
        return action, trajs

    # ─────────────────────────────────────────────────────────────
    # Checkpoint helpers
    # ─────────────────────────────────────────────────────────────

    def checkpoint_architecture(self) -> dict[str, object]:
        """Return the model structure required for safe checkpoint loading."""
        return {
            "action_parameterization": "affine_linear_clamped_angular_v1",
            "obs_dim": self.obs_dim,
            "vector_obs_dim": self.vector_obs_dim,
            "num_neighbors": self.num_neighbors,
            "neighbor_dim": self.neighbor_dim,
            "use_neighbors": self.use_neighbors,
            "vector_input_dim": self.vector_encoder[0].in_features,
            "vector_hidden_dims": tuple(
                module.out_features
                for module in self.vector_encoder
                if isinstance(module, nn.Linear)
            ),
            "horizon": self.horizon,
            "decoder_dim": self.decoder_dim,
            "decoder_layers": self.decoder_layers,
            "decoder_type": "flux_causal_transformer_decoder_v1",
            "decoder_heads": 8,
            "decoder_causal": True,
            "flow_steps": self.flow_steps,
            "feature_dim": self.feature_dim,
            "map_enabled": self.map_enabled,
            "map_size": self.map_size,
            "map_encoder_type": (
                type(self.map_encoder).__name__
                if self.map_encoder is not None else "none"
            ),
            "depth_enabled": self.depth_enabled,
            "depth_size": self.depth_size,
            "depth_max_range": self.depth_max_range,
            "rgb_enabled": self.rgb_enabled,
            "rgb_size": self.rgb_size,
            "depth_encoder_type": (
                type(self.depth_encoder).__name__
                if self.depth_encoder is not None else "none"
            ),
            "rgb_encoder_type": (
                type(self.rgb_encoder).__name__
                if self.rgb_encoder is not None else "none"
            ),
            "visual_backbone_type": self.visual_backbone_type,
            "visual_conditioning": (
                "navdp_8rgb_1depth_128x384_v1"
                if self.visual_backbone_type == "navdp"
                else (
                    "rgbd_dynamic_local_bev_64x64_v1"
                    if self.visual_backbone_type == "pedestrian_bev"
                    else "spatial_tokens_v1"
                )
            ),
            "navdp_memory_size": 8 if self.visual_backbone_type == "navdp" else 0,
            "navdp_output_tokens": 128 if self.visual_backbone_type == "navdp" else 0,
            "navdp_token_dim": 384 if self.visual_backbone_type == "navdp" else 0,
            "navdp_projection": (
                type(self.navdp_to_cfm).__name__
                if self.navdp_to_cfm is not None else "none"
            ),
            "pedestrian_bev_size": (
                self.local_bev_encoder.bev_size
                if self.local_bev_encoder is not None else 0
            ),
            "pedestrian_bev_grid": (
                self.local_bev_encoder.output_grid
                if self.local_bev_encoder is not None else 0
            ),
            "pedestrian_bev_future_times": (
                self.local_bev_encoder.future_times
                if self.local_bev_encoder is not None else ()
            ),
            "pedestrian_bev_x_range": (
                self.local_bev_encoder.x_range
                if self.local_bev_encoder is not None else ()
            ),
            "pedestrian_bev_y_range": (
                self.local_bev_encoder.y_range
                if self.local_bev_encoder is not None else ()
            ),
            "camera_horizontal_fov": (
                self.local_bev_encoder.horizontal_fov
                if self.local_bev_encoder is not None else 0.0
            ),
            "camera_position": (
                self.local_bev_encoder.camera_position
                if self.local_bev_encoder is not None else ()
            ),
            "pedestrian_bev_depth_weight": (
                self.local_bev_encoder.depth_weight
                if self.local_bev_encoder is not None else 0.0
            ),
            "pedestrian_bev_rgb_weight": (
                self.local_bev_encoder.rgb_weight
                if self.local_bev_encoder is not None else 0.0
            ),
            "neighbor_radius": (
                self.local_bev_encoder.neighbor_radius
                if self.local_bev_encoder is not None else 0.0
            ),
            "max_linear_velocity": (
                self.local_bev_encoder.max_linear_velocity
                if self.local_bev_encoder is not None else 0.0
            ),
            "depth_spatial_grid": (
                self.depth_spatial_grid
                if self.depth_enabled and self.visual_backbone_type == "spatial_tokens" else 0
            ),
            "rgb_spatial_grid": (
                self.rgb_spatial_grid
                if self.rgb_enabled and self.visual_backbone_type == "spatial_tokens" else 0
            ),
            **self._encoder_architecture,
        }

    @classmethod
    def from_checkpoint(
        cls,
        path: str | Path,
        *,
        device: str | torch.device = "cpu",
        **overrides,
    ) -> tuple["FlowTrajectoryPolicy", int, dict]:
        """Construct and load a policy using checkpoint-owned parameters."""
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        if int(checkpoint.get("schema_version", 1)) < 7:
            raise ValueError(
                f"Checkpoint {path} predates the FLUX-style causal decoder; "
                "retraining with schema_version >= 7 is required."
            )
        model = cls(**flow_policy_kwargs(checkpoint, **overrides)).to(device)
        model_state = model.validate_checkpoint(checkpoint, path)
        missing, unexpected = model.load_state_dict(model_state, strict=False)
        # Legacy spatial-token checkpoints intentionally omit their generic
        # frozen DINO weights.  Schema-v7 NavDP checkpoints are self-contained
        # and must retain the exact FLUX RGB backbone.
        real_missing = [
            key for key in missing
            if not key.startswith(_FROZEN_RGB_BACKBONE_PREFIXES)
        ]
        if real_missing or unexpected:
            raise RuntimeError(
                f"Checkpoint {path} load mismatch: missing={real_missing}, "
                f"unexpected={unexpected}"
            )
        return model, int(checkpoint.get("step", 0)), checkpoint

    def load_navdp_pretrained(self, path: str | Path) -> dict[str, object]:
        if self.visual_backbone_type != "navdp" or self.rgbd_encoder is None:
            raise ValueError("load_navdp_pretrained requires visual_backbone_type='navdp'")
        return self.rgbd_encoder.load_flux_checkpoint(path)

    def validate_checkpoint(self, checkpoint: dict, path: str | Path) -> dict:
        """Validate checkpoint metadata and stored tensors before loading."""
        if int(checkpoint.get("schema_version", 1)) < 7:
            raise ValueError(
                f"Checkpoint {path} predates the FLUX-style causal decoder; "
                "expected schema_version >= 7. Retraining is required."
            )
        stored_architecture = checkpoint.get("architecture")
        if not isinstance(stored_architecture, dict):
            raise ValueError(f"Checkpoint {path} has no architecture metadata.")

        stored_state = checkpoint.get("model")
        if not isinstance(stored_state, dict):
            raise ValueError(f"Checkpoint {path} has no model state.")

        # Early schema-v2 checkpoints recorded the flattened-neighbor input
        # dimensions, but not the trajectory Transformer dimensions.  Those
        # three values are unambiguous in the state dict, so recover them
        # without weakening the architecture or tensor-shape checks below.
        architecture = flow_checkpoint_architecture(checkpoint)
        pos_embed = stored_state.get("traj_pos_embed.weight")
        if isinstance(pos_embed, torch.Tensor) and pos_embed.ndim == 2:
            architecture.setdefault("horizon", int(pos_embed.shape[0]))
            architecture.setdefault("decoder_dim", int(pos_embed.shape[1]))

        decoder_layer_ids = {
            int(key.split(".")[2])
            for key in stored_state
            if key.startswith("decoder.layers.")
            and len(key.split(".")) > 2
            and key.split(".")[2].isdigit()
        }
        if decoder_layer_ids:
            architecture.setdefault(
                "decoder_layers", max(decoder_layer_ids) + 1
            )

        required = (
            "action_parameterization",
            "visual_conditioning",
            "depth_max_range",
            "num_neighbors",
            "neighbor_dim",
            "use_neighbors",
            "vector_input_dim",
            "horizon",
            "decoder_dim",
            "decoder_layers",
            "decoder_type",
            "decoder_heads",
            "decoder_causal",
        )
        required = required + ("visual_backbone_type",)
        missing_metadata = [key for key in required if key not in architecture]
        if missing_metadata:
            raise ValueError(
                f"Checkpoint {path} is missing architecture fields: {missing_metadata}."
            )

        expected = self.checkpoint_architecture()
        mismatches = {
            key: (architecture[key], expected[key])
            for key in architecture.keys() & expected.keys()
            if architecture[key] != expected[key]
        }
        if mismatches:
            details = ", ".join(
                f"{key}: checkpoint={actual!r}, model={wanted!r}"
                for key, (actual, wanted) in sorted(mismatches.items())
            )
            raise ValueError(f"Checkpoint {path} architecture mismatch: {details}")

        model_state = {
            key: value
            for key, value in stored_state.items()
            if not key.startswith("value_head.")
        }
        current_state = self.state_dict()
        unexpected = sorted(key for key in model_state if key not in current_state)
        shape_mismatches = sorted(
            (
                key,
                tuple(value.shape),
                tuple(current_state[key].shape),
            )
            for key, value in model_state.items()
            if key in current_state
            and tuple(value.shape) != tuple(current_state[key].shape)
        )
        missing = sorted(
            key
            for key in current_state
            if key not in model_state
            and not key.startswith(_FROZEN_RGB_BACKBONE_PREFIXES)
        )
        if unexpected or shape_mismatches or missing:
            parts = []
            if unexpected:
                parts.append(f"unexpected keys={unexpected[:8]}")
            if missing:
                parts.append(f"missing keys={missing[:8]}")
            if shape_mismatches:
                rendered = [
                    f"{key}: checkpoint={actual}, model={wanted}"
                    for key, actual, wanted in shape_mismatches[:8]
                ]
                parts.append(f"shape mismatches={rendered}")
            raise ValueError(
                f"Checkpoint {path} model state is incompatible: " + "; ".join(parts)
            )
        return model_state

    def save(self, path: str | Path, step: int = 0) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Generic frozen DINO backbones are reconstructed from torch.hub.
        # NavDP's RGB ViT remains embedded for byte-for-byte FLUX compatibility.
        trainable_state = {
            k: v for k, v in self.state_dict().items()
            if not k.startswith(_FROZEN_RGB_BACKBONE_PREFIXES)
        }
        torch.save(
            {
                "schema_version": 7,
                "architecture": self.checkpoint_architecture(),
                "model": trainable_state,
                "step": step,
            },
            path,
        )

    def load(self, path: str | Path, device: str = "cpu") -> int:
        ckpt = torch.load(path, map_location=device, weights_only=False)
        model_state = self.validate_checkpoint(ckpt, path)
        # strict=False is used only because compact checkpoints intentionally
        # omit the frozen RGB DINO backbone reconstructed from torch.hub.
        missing, unexpected = self.load_state_dict(model_state, strict=False)
        real_missing = [
            key for key in missing
            if not key.startswith(_FROZEN_RGB_BACKBONE_PREFIXES)
        ]
        if real_missing or unexpected:
            raise RuntimeError(
                f"Checkpoint {path} changed during validation: "
                f"missing={real_missing}, unexpected={unexpected}"
            )
        return int(ckpt.get("step", 0))

    def load_encoder_from_ppo(self, ppo_state_dict: dict) -> None:
        """Copy matching encoder weights from a PPO checkpoint.

        Copies vector_encoder, depth_encoder, rgb_encoder — skips actor /
        critic / log_std / decoder / flow modules.
        """
        own = self.state_dict()
        encoder_keys = {
            k: v for k, v in ppo_state_dict.items()
            if any(k.startswith(prefix) for prefix in (
                "vector_encoder.", "depth_encoder.", "rgb_encoder.",
            ))
        }
        matched = {k: v for k, v in encoder_keys.items() if k in own}
        own.update(matched)
        self.load_state_dict(own)
        print(f"[FlowPolicy] Loaded {len(matched)}/{len(own)} encoder weights from PPO ckpt.")
