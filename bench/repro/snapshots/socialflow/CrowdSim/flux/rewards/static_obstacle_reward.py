"""Fast occupancy-map clearance queries for FLUX candidate trajectories."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import distance_transform_edt


def build_static_clearance_map(
    obstacle_map: np.ndarray,
    *,
    map_resolution: float,
    agent_radius: float,
) -> np.ndarray:
    """Return robot-body clearance to the nearest occupied cell or map edge."""
    free = np.asarray(obstacle_map) == 0
    padded = np.pad(free, 1, mode="constant", constant_values=False)
    centre_distance = distance_transform_edt(padded)[1:-1, 1:-1]
    clearance = (
        (centre_distance - 0.5) * float(map_resolution) - float(agent_radius)
    )
    return np.maximum(clearance, 0.0).astype(np.float32)


def sample_static_trajectory_clearance(
    world_trajectories_xy: np.ndarray,
    clearance_map: np.ndarray,
    *,
    map_origin_xy: tuple[float, float],
    map_resolution: float,
) -> np.ndarray:
    """Return minimum clearance for world trajectories shaped ``[...,H,2]``."""
    trajectories = np.asarray(world_trajectories_xy, dtype=np.float32)
    if trajectories.ndim < 3 or trajectories.shape[-1] != 2:
        raise ValueError("world_trajectories_xy must be [...,H,2]")
    height, width = clearance_map.shape
    origin_x, origin_y = map_origin_xy
    pixel_x = np.rint((trajectories[..., 0] - origin_x) / map_resolution).astype(np.int64)
    pixel_y = np.rint(
        (height - 1) - (trajectories[..., 1] - origin_y) / map_resolution
    ).astype(np.int64)
    valid = (pixel_y >= 0) & (pixel_y < height) & (pixel_x >= 0) & (pixel_x < width)
    sampled = np.zeros(pixel_y.shape, dtype=np.float32)
    sampled[valid] = clearance_map[pixel_y[valid], pixel_x[valid]]
    return sampled.min(axis=-1)


__all__ = ["build_static_clearance_map", "sample_static_trajectory_clearance"]
