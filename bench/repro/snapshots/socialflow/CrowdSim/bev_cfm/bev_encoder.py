"""Robot-local depth and dynamic-agent BEV condition encoder."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class _ResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size=3, stride=stride, padding=1
        )
        self.norm1 = nn.GroupNorm(8, out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(8, out_channels)
        self.skip = (
            nn.Identity()
            if stride == 1 and in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.skip(x)
        x = F.silu(self.norm1(self.conv1(x)))
        return F.silu(self.norm2(self.conv2(x)) + residual)


class LocalBEVEncoder(nn.Module):
    """Fuse metric depth geometry and nearby dynamic agents.

    The map uses robot coordinates: x points forward and y points left. Depth
    is assumed to use the standard optical frame (z forward, x right, y down).
    """

    geometry_channels = 3
    dynamic_channels = 3

    def __init__(
        self,
        *,
        decoder_dim: int = 384,
        bev_size: int = 64,
        output_grid: int = 8,
        x_range: tuple[float, float] = (-2.0, 6.0),
        y_range: tuple[float, float] = (-4.0, 4.0),
        depth_max_range: float = 5.0,
        horizontal_fov: float = 90.0,
        camera_position: tuple[float, float, float] = (0.25, 0.0, 0.6),
        neighbor_radius: float = 4.0,
        max_linear_velocity: float = 1.0,
    ) -> None:
        super().__init__()
        if bev_size <= 0 or output_grid <= 0 or output_grid > bev_size:
            raise ValueError("local BEV sizes must satisfy 0 < output_grid <= bev_size")
        if not x_range[0] < x_range[1] or not y_range[0] < y_range[1]:
            raise ValueError("local BEV ranges must be increasing")
        self.decoder_dim = int(decoder_dim)
        self.bev_size = int(bev_size)
        self.output_grid = int(output_grid)
        self.x_range = tuple(float(value) for value in x_range)
        self.y_range = tuple(float(value) for value in y_range)
        self.depth_max_range = float(depth_max_range)
        self.horizontal_fov = float(horizontal_fov)
        self.camera_position = tuple(float(value) for value in camera_position)
        self.neighbor_radius = float(neighbor_radius)
        self.max_linear_velocity = float(max_linear_velocity)
        self.geometry_stem = nn.Sequential(
            nn.Conv2d(self.geometry_channels, 32, 3, padding=1), nn.SiLU(),
            nn.Conv2d(32, 64, 3, padding=1), nn.GroupNorm(8, 64), nn.SiLU(),
        )
        self.dynamic_stem = nn.Sequential(
            nn.Conv2d(self.dynamic_channels, 32, 3, padding=1), nn.SiLU(),
            nn.Conv2d(32, 64, 3, padding=1), nn.GroupNorm(8, 64), nn.SiLU(),
        )
        self.fusion = nn.Sequential(
            nn.Conv2d(128, 128, kernel_size=1), nn.GroupNorm(8, 128), nn.SiLU()
        )
        self.backbone = nn.Sequential(
            _ResidualBlock(128, 128),
            _ResidualBlock(128, 192, stride=2),
            _ResidualBlock(192, 192),
            _ResidualBlock(192, 256, stride=2),
            _ResidualBlock(256, 256),
            _ResidualBlock(256, 384, stride=2),
            _ResidualBlock(384, 384),
            nn.AdaptiveAvgPool2d((self.output_grid, self.output_grid)),
        )
        self.token_proj = (
            nn.Identity() if self.decoder_dim == 384 else nn.Linear(384, self.decoder_dim)
        )
        self.pos_embed = nn.Parameter(
            torch.zeros(1, self.output_grid * self.output_grid, self.decoder_dim)
        )
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def _metric_points(self, depth: torch.Tensor) -> tuple[torch.Tensor, ...]:
        if depth.ndim != 3:
            raise ValueError(f"Expected depth [B,H,W], got {tuple(depth.shape)}")
        if not depth.is_floating_point():
            raise TypeError("Local BEV depth must be normalized floating point")
        if depth.numel() and (depth.min().item() < -1e-4 or depth.max().item() > 1.0001):
            raise ValueError("Local BEV depth must be normalized to [0,1]")
        metric = depth.float().clamp(0.0, 1.0) * self.depth_max_range
        height, width = metric.shape[-2:]
        focal = 0.5 * width / math.tan(math.radians(self.horizontal_fov) * 0.5)
        u = torch.arange(width, device=depth.device, dtype=metric.dtype)
        v = torch.arange(height, device=depth.device, dtype=metric.dtype)
        vv, uu = torch.meshgrid(v, u, indexing="ij")
        optical_x = (uu - (width - 1) * 0.5) * metric / focal
        optical_y = (vv - (height - 1) * 0.5) * metric / focal
        cam_x, cam_y, cam_z = self.camera_position
        robot_x = metric + cam_x
        robot_y = -optical_x + cam_y
        robot_z = -optical_y + cam_z
        valid = (metric >= 0.1) & (metric <= self.depth_max_range)
        return robot_x, robot_y, robot_z, valid

    def _cell_indices(
        self, x: torch.Tensor, y: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        col = ((y - self.y_range[0]) / (self.y_range[1] - self.y_range[0]) * self.bev_size).long()
        row = ((self.x_range[1] - x) / (self.x_range[1] - self.x_range[0]) * self.bev_size).long()
        valid = (
            (row >= 0) & (row < self.bev_size) & (col >= 0) & (col < self.bev_size)
        )
        return row * self.bev_size + col, valid

    def _scatter_scalar(
        self, values: torch.Tensor, indices: torch.Tensor, valid: torch.Tensor
    ) -> torch.Tensor:
        batch = values.shape[0]
        output = values.new_zeros((batch, self.bev_size * self.bev_size))
        safe_indices = indices.reshape(batch, -1).clamp(0, self.bev_size**2 - 1)
        source = values.reshape(batch, -1) * valid.reshape(batch, -1).to(values.dtype)
        output.scatter_add_(1, safe_indices, source)
        return output.reshape(batch, self.bev_size, self.bev_size)

    def geometry_bev(self, depth: torch.Tensor) -> torch.Tensor:
        sampled = F.interpolate(
            depth.unsqueeze(1).float(), size=(64, 64), mode="nearest"
        ).squeeze(1)
        x, y, z, depth_valid = self._metric_points(sampled)
        indices, inside = self._cell_indices(x, y)
        obstacle = depth_valid & inside & (z >= 0.1) & (z <= 1.8)
        occupied = self._scatter_scalar(torch.ones_like(x), indices, obstacle).clamp(0, 1)

        cam_x, cam_y, _ = self.camera_position
        fractions = torch.linspace(
            0.05, 0.95, 32, device=x.device, dtype=x.dtype
        ).reshape(1, 32, 1, 1)
        ray_x = cam_x + (x[:, None] - cam_x) * fractions
        ray_y = cam_y + (y[:, None] - cam_y) * fractions
        ray_indices, ray_inside = self._cell_indices(ray_x, ray_y)
        ray_valid = depth_valid[:, None] & ray_inside
        free = self._scatter_scalar(
            torch.ones_like(ray_x), ray_indices, ray_valid
        ).clamp(0, 1)
        free = free * (1.0 - occupied)
        unknown = 1.0 - torch.maximum(occupied, free)

        return torch.stack((occupied, free, unknown), dim=1)

    def dynamic_bev(
        self, neighbors: torch.Tensor, neighbor_mask: torch.Tensor
    ) -> torch.Tensor:
        if neighbors.ndim != 3 or neighbors.shape[-1] != 5:
            raise ValueError(f"Expected neighbors [B,K,5], got {tuple(neighbors.shape)}")
        if tuple(neighbor_mask.shape) != tuple(neighbors.shape[:2]):
            raise ValueError("neighbor_mask must match neighbors [B,K]")
        batch = neighbors.shape[0]
        if neighbors.shape[1] == 0:
            return neighbors.new_zeros((batch, self.dynamic_channels, self.bev_size, self.bev_size))
        distance = neighbors[..., 0].clamp(0, 1) * self.neighbor_radius
        position = torch.stack(
            (distance * neighbors[..., 2], distance * neighbors[..., 1]), dim=-1
        )
        velocity = neighbors[..., 3:5] * self.max_linear_velocity
        x_axis = torch.linspace(
            self.x_range[1], self.x_range[0], self.bev_size,
            device=neighbors.device, dtype=neighbors.dtype,
        )
        y_axis = torch.linspace(
            self.y_range[0], self.y_range[1], self.bev_size,
            device=neighbors.device, dtype=neighbors.dtype,
        )
        grid_x, grid_y = torch.meshgrid(x_axis, y_axis, indexing="ij")
        grid = torch.stack((grid_x, grid_y), dim=-1)
        half_fov_cos = math.cos(math.radians(self.horizontal_fov) * 0.5)
        visible_mask = neighbor_mask & (neighbors[..., 2] >= half_fov_cos)
        valid = visible_mask[:, :, None, None].to(neighbors.dtype)
        sigma = 0.3

        def weights(points: torch.Tensor) -> torch.Tensor:
            distance_sq = (grid[None, None] - points[:, :, None, None]).square().sum(-1)
            return torch.exp(-0.5 * distance_sq / sigma**2) * valid

        current_weights = weights(position)
        occupancy = current_weights.amax(1)
        weight_sum = current_weights.sum(1).clamp_min(1e-6)
        velocity_maps = [
            (current_weights * velocity[..., axis, None, None]).sum(1) / weight_sum
            / self.max_linear_velocity * occupancy
            for axis in range(2)
        ]
        return torch.stack((occupancy, *velocity_maps), dim=1)

    def build_bev(
        self,
        depth: torch.Tensor,
        neighbors: torch.Tensor,
        neighbor_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        geometry = self.geometry_bev(depth)
        dynamic = self.dynamic_bev(neighbors, neighbor_mask)
        geometry_features = self.geometry_stem(geometry)
        fused = torch.cat((geometry_features, self.dynamic_stem(dynamic)), dim=1)
        return self.fusion(fused), {
            "geometry": geometry,
            "dynamic": dynamic,
        }

    def forward(
        self,
        depth: torch.Tensor,
        neighbors: torch.Tensor,
        neighbor_mask: torch.Tensor,
    ) -> torch.Tensor:
        fused, _ = self.build_bev(depth, neighbors, neighbor_mask)
        features = self.backbone(fused)
        tokens = features.flatten(2).transpose(1, 2)
        return self.token_proj(tokens) + self.pos_embed
