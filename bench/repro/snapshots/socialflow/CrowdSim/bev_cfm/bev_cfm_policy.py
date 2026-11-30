"""Conditional-flow model that generates robot-local XY trajectories."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn

from CrowdSim.bev_cfm.bev_cfm_dataset import (
    TRAJECTORY_DT,
    TRAJECTORY_HORIZON,
    TRAJECTORY_SCALE,
)
from CrowdSim.bev_cfm.bev_encoder import LocalBEVEncoder


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = int(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 4), nn.SiLU(), nn.Linear(dim * 4, dim))

    def forward(self, time: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        frequencies = torch.exp(
            torch.arange(half, device=time.device, dtype=time.dtype)
            * (-math.log(10_000.0) / max(half - 1, 1))
        )
        angles = time[:, None] * frequencies[None]
        embedding = torch.cat((angles.sin(), angles.cos()), dim=-1)
        if embedding.shape[-1] < self.dim:
            embedding = torch.nn.functional.pad(embedding, (0, 1))
        return self.mlp(embedding)


class BEVCFMTrajectoryPolicy(nn.Module):
    """Generate candidate trajectories conditioned on goal and local crowd BEV."""

    def __init__(
        self,
        *,
        decoder_dim: int = 384,
        decoder_layers: int = 16,
        decoder_heads: int = 8,
        flow_steps: int = 5,
        trajectory_horizon: int = TRAJECTORY_HORIZON,
        trajectory_scale: float = TRAJECTORY_SCALE,
        depth_max_range: float = 5.0,
        bev_size: int = 64,
        bev_grid: int = 8,
        x_range: tuple[float, float] = (-2.0, 6.0),
        y_range: tuple[float, float] = (-4.0, 4.0),
        horizontal_fov: float = 90.0,
        camera_position: tuple[float, float, float] = (0.25, 0.0, 0.6),
        neighbor_radius: float = 4.0,
        max_linear_velocity: float = 1.0,
        max_angular_velocity: float = 1.0,
        max_linear_acceleration: float = 2.0,
        max_angular_acceleration: float = 4.0,
        speed_loss_weight: float = 0.1,
        angular_loss_weight: float = 0.2,
        linear_acceleration_loss_weight: float = 0.05,
        angular_acceleration_loss_weight: float = 0.1,
        smoothness_loss_weight: float = 0.05,
        training_candidates: int = 4,
        wta_loss_weight: float = 0.1,
        diversity_loss_weight: float = 0.02,
        diversity_ade_margin: float = 0.2,
        diversity_fde_margin: float = 0.4,
        loser_feasibility_weight: float = 0.1,
        required_progress_ratio: float = 0.8,
        progress_loss_weight: float = 0.0,
        backward_loss_weight: float = 0.0,
        terminal_heading_loss_weight: float = 0.0,
        persistent_turn_loss_weight: float = 0.0,
    ) -> None:
        super().__init__()
        if trajectory_scale <= 0.0 or flow_steps <= 0:
            raise ValueError("trajectory_scale and flow_steps must be positive")
        self.decoder_dim = int(decoder_dim)
        self.decoder_layers = int(decoder_layers)
        self.decoder_heads = int(decoder_heads)
        self.flow_steps = int(flow_steps)
        self.trajectory_horizon = int(trajectory_horizon)
        self.trajectory_scale = float(trajectory_scale)
        self.depth_max_range = float(depth_max_range)
        self.bev_encoder = LocalBEVEncoder(
            decoder_dim=decoder_dim,
            bev_size=bev_size,
            output_grid=bev_grid,
            x_range=x_range,
            y_range=y_range,
            depth_max_range=depth_max_range,
            horizontal_fov=horizontal_fov,
            camera_position=camera_position,
            neighbor_radius=neighbor_radius,
            max_linear_velocity=max_linear_velocity,
        )
        self.bev_size = int(bev_size)
        self.bev_grid = int(bev_grid)
        self.x_range = tuple(float(v) for v in x_range)
        self.y_range = tuple(float(v) for v in y_range)
        self.horizontal_fov = float(horizontal_fov)
        self.camera_position = tuple(float(v) for v in camera_position)
        self.neighbor_radius = float(neighbor_radius)
        self.max_linear_velocity = float(max_linear_velocity)
        self.max_angular_velocity = float(max_angular_velocity)
        self.max_linear_acceleration = float(max_linear_acceleration)
        self.max_angular_acceleration = float(max_angular_acceleration)
        self.speed_loss_weight = float(speed_loss_weight)
        self.angular_loss_weight = float(angular_loss_weight)
        self.linear_acceleration_loss_weight = float(
            linear_acceleration_loss_weight
        )
        self.angular_acceleration_loss_weight = float(
            angular_acceleration_loss_weight
        )
        self.smoothness_loss_weight = float(smoothness_loss_weight)
        self.training_candidates = int(training_candidates)
        self.wta_loss_weight = float(wta_loss_weight)
        self.diversity_loss_weight = float(diversity_loss_weight)
        self.diversity_ade_margin = float(diversity_ade_margin)
        self.diversity_fde_margin = float(diversity_fde_margin)
        self.loser_feasibility_weight = float(loser_feasibility_weight)
        self.required_progress_ratio = float(required_progress_ratio)
        self.progress_loss_weight = float(progress_loss_weight)
        self.backward_loss_weight = float(backward_loss_weight)
        self.terminal_heading_loss_weight = float(
            terminal_heading_loss_weight
        )
        self.persistent_turn_loss_weight = float(persistent_turn_loss_weight)
        limits = (
            self.max_linear_velocity,
            self.max_angular_velocity,
            self.max_linear_acceleration,
            self.max_angular_acceleration,
        )
        weights = (
            self.speed_loss_weight,
            self.angular_loss_weight,
            self.linear_acceleration_loss_weight,
            self.angular_acceleration_loss_weight,
            self.smoothness_loss_weight,
        )
        if min(limits) <= 0.0:
            raise ValueError("Kinematic limits must be positive")
        if min(weights) < 0.0:
            raise ValueError("Kinematic loss weights must be non-negative")
        if self.training_candidates < 2:
            raise ValueError("training_candidates must be at least 2 for WTA")
        if min(self.wta_loss_weight, self.diversity_loss_weight) < 0.0:
            raise ValueError("WTA and diversity loss weights must be non-negative")
        if min(self.diversity_ade_margin, self.diversity_fde_margin) <= 0.0:
            raise ValueError("Diversity margins must be positive")
        if self.loser_feasibility_weight < 0.0:
            raise ValueError("loser_feasibility_weight must be non-negative")
        navigation_weights = (
            self.progress_loss_weight,
            self.backward_loss_weight,
            self.terminal_heading_loss_weight,
            self.persistent_turn_loss_weight,
        )
        if not 0.0 <= self.required_progress_ratio <= 1.0:
            raise ValueError("required_progress_ratio must be in [0,1]")
        if min(navigation_weights) < 0.0:
            raise ValueError("Navigation loss weights must be non-negative")
        self.goal_proj = nn.Sequential(nn.Linear(2, decoder_dim), nn.SiLU(), nn.Linear(decoder_dim, decoder_dim))
        self.time_embedding = SinusoidalTimeEmbedding(decoder_dim)
        self.trajectory_embedding = nn.Linear(2, decoder_dim)
        self.trajectory_position = nn.Embedding(self.trajectory_horizon, decoder_dim)
        self.condition_position = nn.Parameter(
            torch.zeros(1, 2 + self.bev_grid * self.bev_grid, decoder_dim)
        )
        nn.init.trunc_normal_(self.condition_position, std=0.02)
        layer = nn.TransformerDecoderLayer(
            d_model=decoder_dim,
            nhead=decoder_heads,
            dim_feedforward=decoder_dim * 4,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(layer, num_layers=decoder_layers)
        self.output_norm = nn.LayerNorm(decoder_dim)
        self.velocity_head = nn.Linear(decoder_dim, 2)
        self.register_buffer(
            "causal_mask",
            torch.triu(torch.ones(self.trajectory_horizon, self.trajectory_horizon, dtype=torch.bool), diagonal=1),
            persistent=False,
        )

    def build_condition(
        self,
        depth: torch.Tensor,
        neighbors: torch.Tensor,
        neighbor_mask: torch.Tensor,
        point_goal: torch.Tensor,
    ) -> torch.Tensor:
        goal = (point_goal.float() / self.trajectory_scale).clamp(-2.0, 2.0)
        goal_token = self.goal_proj(goal).unsqueeze(1)
        bev_tokens = self.bev_encoder(depth, neighbors, neighbor_mask)
        return torch.cat((goal_token, bev_tokens), dim=1)

    def velocity(self, noisy: torch.Tensor, time: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        batch = noisy.shape[0]
        if time.ndim == 0:
            time = time.expand(batch)
        positions = torch.arange(self.trajectory_horizon, device=noisy.device)
        target = self.trajectory_embedding(noisy) + self.trajectory_position(positions)
        memory = torch.cat((self.time_embedding(time.float()).unsqueeze(1), condition), dim=1)
        if memory.shape[1] != self.condition_position.shape[1]:
            raise ValueError(
                f"Condition has {memory.shape[1]} tokens, expected {self.condition_position.shape[1]}"
            )
        memory = memory + self.condition_position
        decoded = self.decoder(target, memory, tgt_mask=self.causal_mask)
        return self.velocity_head(self.output_norm(decoded))

    @staticmethod
    def _wrap_angle(value: torch.Tensor) -> torch.Tensor:
        return torch.atan2(torch.sin(value), torch.cos(value))

    @staticmethod
    def _masked_smooth_l1(
        value: torch.Tensor, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        penalty = torch.nn.functional.smooth_l1_loss(
            value, torch.zeros_like(value), reduction="none"
        )
        if mask is None:
            return penalty.mean()
        weights = mask.to(penalty.dtype)
        return (penalty * weights).sum() / weights.sum().clamp_min(1.0)

    def kinematic_loss_terms(
        self, trajectory_m: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Return dimensionless soft penalties for forward-only unicycle motion."""
        if trajectory_m.ndim != 3 or trajectory_m.shape[-1] != 2:
            raise ValueError("trajectory_m must be [B,H,2]")
        origin = torch.zeros_like(trajectory_m[:, :1])
        segments = torch.diff(torch.cat((origin, trajectory_m), dim=1), dim=1)
        lengths = segments.norm(dim=-1)
        moving = lengths > 1.0e-4
        speed = lengths / TRAJECTORY_DT

        speed_excess = torch.relu(speed / self.max_linear_velocity - 1.0)
        speed_loss = self._masked_smooth_l1(speed_excess)

        safe_segments = torch.where(
            moving[..., None], segments,
            torch.tensor([1.0, 0.0], device=segments.device, dtype=segments.dtype),
        )
        heading = torch.atan2(safe_segments[..., 1], safe_segments[..., 0])
        heading_delta = self._wrap_angle(heading[:, 1:] - heading[:, :-1])
        # With midpoint integration the first segment direction is halfway
        # between the initial robot yaw (zero in the local frame) and yaw_1.
        initial_angular = 2.0 * self._wrap_angle(heading[:, :1]) / TRAJECTORY_DT
        later_angular = heading_delta / TRAJECTORY_DT
        angular_velocity = torch.cat((initial_angular, later_angular), dim=1)
        angular_valid = torch.cat(
            (moving[:, :1], moving[:, 1:] & moving[:, :-1]), dim=1
        )
        angular_excess = torch.relu(
            angular_velocity.abs() / self.max_angular_velocity - 1.0
        )
        angular_loss = self._masked_smooth_l1(angular_excess, angular_valid)

        linear_acceleration = torch.diff(speed, dim=1) / TRAJECTORY_DT
        linear_acceleration_excess = torch.relu(
            linear_acceleration.abs() / self.max_linear_acceleration - 1.0
        )
        linear_acceleration_loss = self._masked_smooth_l1(
            linear_acceleration_excess
        )

        angular_acceleration = torch.diff(angular_velocity, dim=1) / TRAJECTORY_DT
        angular_acceleration_valid = angular_valid[:, 1:] & angular_valid[:, :-1]
        angular_acceleration_excess = torch.relu(
            angular_acceleration.abs() / self.max_angular_acceleration - 1.0
        )
        angular_acceleration_loss = self._masked_smooth_l1(
            angular_acceleration_excess, angular_acceleration_valid
        )

        velocity_vectors = segments / TRAJECTORY_DT
        vector_acceleration = torch.diff(velocity_vectors, dim=1) / TRAJECTORY_DT
        smoothness_loss = self._masked_smooth_l1(
            vector_acceleration / self.max_linear_acceleration
        )
        return {
            "speed": speed_loss,
            "angular": angular_loss,
            "linear_acceleration": linear_acceleration_loss,
            "angular_acceleration": angular_acceleration_loss,
            "smoothness": smoothness_loss,
        }

    @staticmethod
    def _pairwise_distances(
        trajectories: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if trajectories.ndim != 4 or trajectories.shape[-1] != 2:
            raise ValueError("trajectories must be [B,K,H,2]")
        candidates = trajectories.shape[1]
        if candidates < 2:
            raise ValueError("Pairwise diversity requires at least two candidates")
        rows, cols = torch.triu_indices(
            candidates, candidates, offset=1, device=trajectories.device
        )
        separation = trajectories[:, rows] - trajectories[:, cols]
        distance = separation.norm(dim=-1)
        return distance.mean(dim=-1), distance[..., -1]

    @classmethod
    def pairwise_diversity(
        cls, trajectories: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return per-sample mean pairwise ADE/FDE in trajectory units."""
        pair_ade, pair_fde = cls._pairwise_distances(trajectories)
        return pair_ade.mean(dim=-1), pair_fde.mean(dim=-1)

    def diversity_loss(self, trajectories_m: torch.Tensor) -> torch.Tensor:
        """Bounded pairwise margin loss; diversity beyond the margins is free."""
        pair_ade, pair_fde = self._pairwise_distances(trajectories_m)
        ade_deficit = torch.relu(self.diversity_ade_margin - pair_ade)
        fde_deficit = torch.relu(self.diversity_fde_margin - pair_fde)
        return (
            (ade_deficit / self.diversity_ade_margin).square()
            + (fde_deficit / self.diversity_fde_margin).square()
        ).mean()

    def _integrate_flow(
        self, trajectory: torch.Tensor, condition: torch.Tensor
    ) -> torch.Tensor:
        """Run the same differentiable Euler integration used at inference."""
        for step in range(self.flow_steps):
            time = trajectory.new_full(
                (len(trajectory),), step / self.flow_steps
            )
            trajectory = trajectory + self.velocity(
                trajectory, time, condition
            ) / self.flow_steps
        return trajectory

    def candidate_kinematic_loss_terms(
        self, trajectories_m: torch.Tensor, winners: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Fully constrain winners and only weakly constrain loser feasibility."""
        if trajectories_m.ndim != 4:
            raise ValueError("trajectories_m must be [B,K,H,2]")
        batch, candidates = trajectories_m.shape[:2]
        if tuple(winners.shape) != (batch,):
            raise ValueError("winners must be [B]")
        rows = torch.arange(batch, device=trajectories_m.device)
        winner_terms = self.kinematic_loss_terms(
            trajectories_m[rows, winners]
        )
        loser_mask = torch.ones(
            batch, candidates, dtype=torch.bool, device=trajectories_m.device
        )
        loser_mask[rows, winners] = False
        loser_terms = self.kinematic_loss_terms(trajectories_m[loser_mask])
        # Losers must remain trackable, but acceleration and smoothness are
        # deliberately winner-only so they cannot collapse every mode to the
        # same straight trajectory.
        return {
            "speed": winner_terms["speed"]
            + self.loser_feasibility_weight * loser_terms["speed"],
            "angular": winner_terms["angular"]
            + self.loser_feasibility_weight * loser_terms["angular"],
            "linear_acceleration": winner_terms["linear_acceleration"],
            "angular_acceleration": winner_terms["angular_acceleration"],
            "smoothness": winner_terms["smoothness"],
        }

    def candidate_navigation_loss_terms(
        self,
        trajectories_m: torch.Tensor,
        target_m: torch.Tensor,
        point_goal: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Require every mode to make goal-directed, non-circular progress."""
        if trajectories_m.ndim != 4 or trajectories_m.shape[-1] != 2:
            raise ValueError("trajectories_m must be [B,K,H,2]")
        if target_m.shape != trajectories_m[:, 0].shape:
            raise ValueError("target_m must be [B,H,2]")
        if point_goal.shape != trajectories_m[:, 0, 0].shape:
            raise ValueError("point_goal must be [B,2]")
        origin = torch.zeros_like(trajectories_m[..., :1, :])
        increments = torch.diff(
            torch.cat((origin, trajectories_m), dim=-2), dim=-2
        )
        start_distance = point_goal.norm(dim=-1)
        target_final_distance = (target_m[:, -1] - point_goal).norm(dim=-1)
        required_progress = (
            start_distance - target_final_distance
        ).clamp_min(0.0) * self.required_progress_ratio
        final_distance = (
            trajectories_m[..., -1, :] - point_goal[:, None]
        ).norm(dim=-1)
        progress = start_distance[:, None] - final_distance
        progress_scale = (
            self.max_linear_velocity * self.trajectory_horizon * TRAJECTORY_DT
        )
        progress_loss = torch.relu(
            required_progress[:, None] - progress
        ).mean() / max(progress_scale, 1.0e-6)

        backward_loss = torch.relu(
            -increments[..., 0] / (TRAJECTORY_DT * self.max_linear_velocity)
        ).mean()

        terminal_direction = increments[..., -3:, :].mean(dim=-2)
        remaining_goal = point_goal[:, None] - trajectories_m[..., -1, :]
        terminal_cosine = torch.nn.functional.cosine_similarity(
            terminal_direction, remaining_goal, dim=-1, eps=1.0e-6
        )
        terminal_heading_loss = (1.0 - terminal_cosine).mean()

        lengths = increments.norm(dim=-1)
        moving = lengths > 1.0e-4
        safe_increments = torch.where(
            moving[..., None], increments,
            torch.tensor(
                [1.0, 0.0],
                device=increments.device,
                dtype=increments.dtype,
            ),
        )
        heading = torch.atan2(safe_increments[..., 1], safe_increments[..., 0])
        heading_delta = self._wrap_angle(heading[..., 1:] - heading[..., :-1])
        initial_angular = 2.0 * self._wrap_angle(
            heading[..., :1]
        ) / TRAJECTORY_DT
        angular_velocity = torch.cat(
            (initial_angular, heading_delta / TRAJECTORY_DT), dim=-1
        )
        angular_valid = torch.cat(
            (moving[..., :1], moving[..., 1:] & moving[..., :-1]), dim=-1
        )
        weights = angular_valid.to(angular_velocity.dtype)
        mean_signed_angular = (
            angular_velocity * weights
        ).sum(dim=-1) / weights.sum(dim=-1).clamp_min(1.0)
        persistent_turn_loss = (
            mean_signed_angular / self.max_angular_velocity
        ).abs().mean()
        return {
            "progress": progress_loss,
            "backward": backward_loss,
            "terminal_heading": terminal_heading_loss,
            "persistent_turn": persistent_turn_loss,
        }

    def loss_terms(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        target = batch["trajectory"].float() / self.trajectory_scale
        batch_size = target.shape[0]
        candidates = self.training_candidates
        condition = self.build_condition(
            batch["depth"], batch["neighbors"],
            batch["neighbor_mask"], batch["point_goal"],
        )

        # Preserve ordinary conditional flow matching across the complete time
        # interval. Diversity must not be measured here: at random t, residual
        # source noise can look diverse even when the final ODE samples collapse.
        flow_noise = torch.randn_like(target)
        time = torch.rand(batch_size, device=target.device, dtype=target.dtype)
        expanded = time[:, None, None]
        noisy = (1.0 - expanded) * flow_noise + expanded * target
        prediction = self.velocity(noisy, time, condition)
        flow = torch.nn.functional.mse_loss(prediction, target - flow_noise)

        # Match deployment exactly: WTA, diversity, and kinematics act on the
        # final trajectories produced by the complete Euler integration.
        endpoint_noise = torch.randn(
            batch_size, candidates, self.trajectory_horizon, 2,
            device=target.device, dtype=target.dtype,
        )
        sampled = self._integrate_flow(
            endpoint_noise.flatten(0, 1),
            condition.repeat_interleave(candidates, dim=0),
        ).reshape_as(endpoint_noise)
        clean_prediction_m = sampled * self.trajectory_scale
        reconstruction = torch.nn.functional.smooth_l1_loss(
            clean_prediction_m,
            batch["trajectory"][:, None].expand_as(clean_prediction_m),
            reduction="none",
        ).mean(dim=(-1, -2))
        winners = reconstruction.detach().argmin(dim=1)
        rows = torch.arange(batch_size, device=target.device)
        wta = reconstruction[rows, winners].mean()
        diversity = self.diversity_loss(clean_prediction_m)
        kinematic = self.candidate_kinematic_loss_terms(
            clean_prediction_m, winners
        )
        navigation = self.candidate_navigation_loss_terms(
            clean_prediction_m, batch["trajectory"].float(),
            batch["point_goal"].float(),
        )
        total = (
            flow
            + self.wta_loss_weight * wta
            + self.diversity_loss_weight * diversity
            + self.speed_loss_weight * kinematic["speed"]
            + self.angular_loss_weight * kinematic["angular"]
            + self.linear_acceleration_loss_weight
            * kinematic["linear_acceleration"]
            + self.angular_acceleration_loss_weight
            * kinematic["angular_acceleration"]
            + self.smoothness_loss_weight * kinematic["smoothness"]
            + self.progress_loss_weight * navigation["progress"]
            + self.backward_loss_weight * navigation["backward"]
            + self.terminal_heading_loss_weight
            * navigation["terminal_heading"]
            + self.persistent_turn_loss_weight
            * navigation["persistent_turn"]
        )
        return {
            "total": total,
            "flow": flow,
            "wta": wta,
            "diversity": diversity,
            **kinematic,
            **navigation,
        }

    def flow_loss(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        return self.loss_terms(batch)["total"]

    @torch.no_grad()
    def sample_candidates(
        self,
        depth: torch.Tensor,
        neighbors: torch.Tensor,
        neighbor_mask: torch.Tensor,
        point_goal: torch.Tensor,
        *,
        num_candidates: int,
    ) -> torch.Tensor:
        if num_candidates <= 0:
            raise ValueError("num_candidates must be positive")
        batch = len(depth)
        condition = self.build_condition(depth, neighbors, neighbor_mask, point_goal)
        condition = condition.repeat_interleave(num_candidates, dim=0)
        trajectory = torch.randn(
            batch * num_candidates, self.trajectory_horizon, 2,
            device=depth.device, dtype=depth.dtype,
        )
        trajectory = self._integrate_flow(trajectory, condition)
        return (trajectory * self.trajectory_scale).reshape(
            batch, num_candidates, self.trajectory_horizon, 2
        )

    def architecture(self) -> dict[str, Any]:
        return {
            "decoder_dim": self.decoder_dim,
            "decoder_layers": self.decoder_layers,
            "decoder_heads": self.decoder_heads,
            "flow_steps": self.flow_steps,
            "trajectory_horizon": self.trajectory_horizon,
            "trajectory_scale": self.trajectory_scale,
            "depth_max_range": self.depth_max_range,
            "bev_size": self.bev_size,
            "bev_grid": self.bev_grid,
            "x_range": self.x_range,
            "y_range": self.y_range,
            "horizontal_fov": self.horizontal_fov,
            "camera_position": self.camera_position,
            "neighbor_radius": self.neighbor_radius,
            "max_linear_velocity": self.max_linear_velocity,
            "max_angular_velocity": self.max_angular_velocity,
            "max_linear_acceleration": self.max_linear_acceleration,
            "max_angular_acceleration": self.max_angular_acceleration,
            "speed_loss_weight": self.speed_loss_weight,
            "angular_loss_weight": self.angular_loss_weight,
            "linear_acceleration_loss_weight": self.linear_acceleration_loss_weight,
            "angular_acceleration_loss_weight": self.angular_acceleration_loss_weight,
            "smoothness_loss_weight": self.smoothness_loss_weight,
            "training_candidates": self.training_candidates,
            "wta_loss_weight": self.wta_loss_weight,
            "diversity_loss_weight": self.diversity_loss_weight,
            "diversity_ade_margin": self.diversity_ade_margin,
            "diversity_fde_margin": self.diversity_fde_margin,
            "loser_feasibility_weight": self.loser_feasibility_weight,
            "required_progress_ratio": self.required_progress_ratio,
            "progress_loss_weight": self.progress_loss_weight,
            "backward_loss_weight": self.backward_loss_weight,
            "terminal_heading_loss_weight": self.terminal_heading_loss_weight,
            "persistent_turn_loss_weight": self.persistent_turn_loss_weight,
        }

    def checkpoint(self) -> dict[str, Any]:
        return {"model": self.state_dict(), "architecture": self.architecture()}

    @classmethod
    def from_checkpoint(cls, checkpoint: dict[str, Any]) -> "BEVCFMTrajectoryPolicy":
        model = cls(**checkpoint["architecture"])
        model.load_state_dict(checkpoint["model"], strict=True)
        return model
