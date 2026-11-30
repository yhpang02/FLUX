"""Local metric-depth ESDF and batched trajectory-clearance queries.

The point-cloud, voxelization, signed EDT and trilinear-query structure is
adapted from ``sandplanner/sand_planner/utils/esdf.py`` and
``sandplanner/sand_planner/core/trajectory_evaluator.py``.  This copy is kept
independent so the FLUX benchmark node does not import SandPlanner runtime or
model dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt


@dataclass(frozen=True)
class DepthESDFConfig:
    max_depth_m: float = 6.0
    voxel_size_m: float = 0.05
    grid_size: tuple[int, int, int] = (80, 30, 120)
    grid_origin_m: tuple[float, float, float] = (-2.0, -0.5, 0.0)
    pointcloud_downsample: int = 2
    obstacle_inflation_m: float = 0.20
    camera_height_m: float = 0.40
    minimum_obstacle_height_m: float = 0.05
    maximum_obstacle_height_m: float = 1.50
    estimate_ground_plane: bool = True
    ground_plane_bin_size_m: float = 0.20
    ground_plane_distance_threshold_m: float = 0.04
    ground_plane_ransac_iterations: int = 64
    ground_plane_min_inliers: int = 20
    ground_plane_max_slope: float = 0.50
    query_height_m: float = 0.15
    trajectory_start_ignore_distance_m: float = 0.20
    max_query_points: int = 40

    def validate(self) -> None:
        if self.max_depth_m <= 0.0 or self.voxel_size_m <= 0.0:
            raise ValueError("ESDF max depth and voxel size must be positive")
        if len(self.grid_size) != 3 or min(self.grid_size) < 2:
            raise ValueError("ESDF grid_size must contain three dimensions >= 2")
        if len(self.grid_origin_m) != 3:
            raise ValueError("ESDF grid_origin_m must contain three values")
        if self.pointcloud_downsample <= 0 or self.max_query_points <= 0:
            raise ValueError("ESDF sampling values must be positive")
        if self.obstacle_inflation_m < 0.0:
            raise ValueError("obstacle_inflation_m cannot be negative")
        if self.camera_height_m <= 0.0 or self.query_height_m < 0.0:
            raise ValueError("camera/query heights are invalid")
        if self.minimum_obstacle_height_m < 0.0:
            raise ValueError("minimum_obstacle_height_m cannot be negative")
        if self.maximum_obstacle_height_m <= self.minimum_obstacle_height_m:
            raise ValueError(
                "maximum_obstacle_height_m must exceed the minimum"
            )
        if self.ground_plane_bin_size_m <= 0.0:
            raise ValueError("ground_plane_bin_size_m must be positive")
        if self.ground_plane_distance_threshold_m <= 0.0:
            raise ValueError(
                "ground_plane_distance_threshold_m must be positive"
            )
        if self.ground_plane_ransac_iterations <= 0:
            raise ValueError("ground_plane_ransac_iterations must be positive")
        if self.ground_plane_min_inliers < 3:
            raise ValueError("ground_plane_min_inliers must be at least 3")
        if self.ground_plane_max_slope < 0.0:
            raise ValueError("ground_plane_max_slope cannot be negative")
        if self.trajectory_start_ignore_distance_m < 0.0:
            raise ValueError(
                "trajectory_start_ignore_distance_m cannot be negative"
            )


@dataclass(frozen=True)
class TrajectoryClearance:
    minimum_m: np.ndarray


class DepthESDFMap:
    """Signed-distance grid in camera coordinates: right, down, forward."""

    def __init__(
        self,
        esdf: np.ndarray,
        config: DepthESDFConfig,
        *,
        observed_mask: np.ndarray | None = None,
        ground_plane: np.ndarray | None = None,
        ground_plane_estimated: bool = False,
    ) -> None:
        config.validate()
        self.config = config
        self.esdf = np.asarray(esdf, dtype=np.float32)
        if self.esdf.shape != tuple(config.grid_size):
            raise ValueError(
                f"ESDF shape {self.esdf.shape} != {tuple(config.grid_size)}"
            )
        self.observed_mask = (
            np.ones_like(self.esdf, dtype=bool)
            if observed_mask is None else np.asarray(observed_mask, dtype=bool)
        )
        if self.observed_mask.shape != self.esdf.shape:
            raise ValueError(
                f"observed mask shape {self.observed_mask.shape} != {self.esdf.shape}"
            )
        self.origin = np.asarray(config.grid_origin_m, dtype=np.float64)
        self.voxel_size = float(config.voxel_size_m)
        self.ground_plane = (
            None if ground_plane is None
            else np.asarray(ground_plane, dtype=np.float64).copy()
        )
        self.ground_plane_estimated = bool(ground_plane_estimated)

    @classmethod
    def from_depth(
        cls,
        depth_m: np.ndarray,
        intrinsic: np.ndarray,
        config: DepthESDFConfig,
    ) -> "DepthESDFMap":
        config.validate()
        depth = np.asarray(depth_m, dtype=np.float32)
        if depth.ndim == 3 and depth.shape[-1] == 1:
            depth = depth[..., 0]
        if depth.ndim != 2:
            raise ValueError(f"depth must be [H,W], got {depth.shape}")
        intrinsic = np.asarray(intrinsic, dtype=np.float64)
        if intrinsic.shape != (3, 3):
            raise ValueError(f"intrinsic must be [3,3], got {intrinsic.shape}")
        depth = np.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0)
        depth[(depth <= 0.0) | (depth > config.max_depth_m)] = 0.0
        points = _depth_to_pointcloud(
            depth, intrinsic, config.pointcloud_downsample
        )
        observed = _depth_observed_mask(depth, intrinsic, config)
        ground_plane = None
        ground_plane_estimated = False
        if len(points):
            # Fit down = a*right + b*forward + c from the lower point-cloud
            # envelope. This adapts to the true optical-center height and small
            # camera pitch instead of assuming camera_height_m is exact.
            ground_plane = (
                _estimate_ground_plane(points, config)
                if config.estimate_ground_plane else None
            )
            ground_plane_estimated = ground_plane is not None
            if ground_plane is None:
                ground_plane = np.array(
                    [0.0, 0.0, config.camera_height_m], dtype=np.float64
                )
            ground_down = (
                ground_plane[0] * points[:, 0]
                + ground_plane[1] * points[:, 2]
                + ground_plane[2]
            )
            height_above_floor = ground_down - points[:, 1]
            obstacle_height = (
                (height_above_floor >= config.minimum_obstacle_height_m)
                & (height_above_floor <= config.maximum_obstacle_height_m)
            )
            points = points[obstacle_height]
        occupancy = np.zeros(config.grid_size, dtype=bool)
        if len(points):
            indices = np.floor(
                (points - np.asarray(config.grid_origin_m))
                / config.voxel_size_m
            ).astype(np.int64)
            size = np.asarray(config.grid_size)
            valid = ((indices >= 0) & (indices < size)).all(axis=1)
            indices = indices[valid]
            if len(indices):
                occupancy[indices[:, 0], indices[:, 1], indices[:, 2]] = True
        dilation_iterations = int(np.ceil(
            config.obstacle_inflation_m / config.voxel_size_m
        ))
        if dilation_iterations > 0 and bool(occupancy.any()):
            occupancy = binary_dilation(
                occupancy, iterations=dilation_iterations
            )
        # Inflated obstacle volume is deliberately treated as known occupied
        # space even when part of it lies immediately behind a measured surface.
        observed |= occupancy
        if not bool(occupancy.any()):
            maximum = config.voxel_size_m * max(config.grid_size)
            esdf = np.full(config.grid_size, maximum, dtype=np.float32)
        elif bool(occupancy.all()):
            maximum = config.voxel_size_m * max(config.grid_size)
            esdf = np.full(config.grid_size, -maximum, dtype=np.float32)
        else:
            sampling = [config.voxel_size_m] * 3
            external = distance_transform_edt(~occupancy, sampling=sampling)
            internal = distance_transform_edt(occupancy, sampling=sampling)
            esdf = np.where(occupancy, -internal, external).astype(np.float32)
        return cls(
            esdf,
            config,
            observed_mask=observed,
            ground_plane=ground_plane,
            ground_plane_estimated=ground_plane_estimated,
        )

    def query_camera_points(self, camera_points: np.ndarray) -> np.ndarray:
        points = np.asarray(camera_points, dtype=np.float64)
        if points.ndim == 1:
            points = points[None]
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError("camera_points must be [N,3]")
        coordinates = (points - self.origin) / self.voxel_size
        lower = np.floor(coordinates).astype(np.int64)
        upper = lower + 1
        size = np.asarray(self.esdf.shape)
        valid = ((lower >= 0) & (upper < size)).all(axis=1)
        grid_rows = np.flatnonzero(valid)
        if len(grid_rows):
            lo = lower[grid_rows]
            hi = upper[grid_rows]
            corners_observed = (
                self.observed_mask[lo[:, 0], lo[:, 1], lo[:, 2]]
                & self.observed_mask[lo[:, 0], lo[:, 1], hi[:, 2]]
                & self.observed_mask[lo[:, 0], hi[:, 1], lo[:, 2]]
                & self.observed_mask[lo[:, 0], hi[:, 1], hi[:, 2]]
                & self.observed_mask[hi[:, 0], lo[:, 1], lo[:, 2]]
                & self.observed_mask[hi[:, 0], lo[:, 1], hi[:, 2]]
                & self.observed_mask[hi[:, 0], hi[:, 1], lo[:, 2]]
                & self.observed_mask[hi[:, 0], hi[:, 1], hi[:, 2]]
            )
            valid[grid_rows] &= corners_observed
        result = np.full(len(points), np.nan, dtype=np.float64)
        if not bool(valid.any()):
            return result
        rows = np.flatnonzero(valid)
        i0 = lower[rows]
        i1 = upper[rows]
        fraction = coordinates[rows] - i0
        x0, y0, z0 = i0.T
        x1, y1, z1 = i1.T
        dx, dy, dz = fraction.T
        v000 = self.esdf[x0, y0, z0]
        v001 = self.esdf[x0, y0, z1]
        v010 = self.esdf[x0, y1, z0]
        v011 = self.esdf[x0, y1, z1]
        v100 = self.esdf[x1, y0, z0]
        v101 = self.esdf[x1, y0, z1]
        v110 = self.esdf[x1, y1, z0]
        v111 = self.esdf[x1, y1, z1]
        v00 = v000 * (1.0 - dx) + v100 * dx
        v01 = v001 * (1.0 - dx) + v101 * dx
        v10 = v010 * (1.0 - dx) + v110 * dx
        v11 = v011 * (1.0 - dx) + v111 * dx
        v0 = v00 * (1.0 - dy) + v10 * dy
        v1 = v01 * (1.0 - dy) + v11 * dy
        result[rows] = v0 * (1.0 - dz) + v1 * dz
        return result

    def debug_slice(
        self, *, minimum_m: float = -0.25, maximum_m: float = 0.60,
    ) -> np.ndarray:
        """Return a uint8 right-forward ESDF slice for video diagnostics."""
        if maximum_m <= minimum_m:
            raise ValueError("debug ESDF maximum must exceed minimum")
        query_down = self.config.camera_height_m - self.config.query_height_m
        y_index = int(round((query_down - self.origin[1]) / self.voxel_size))
        y_index = int(np.clip(y_index, 0, self.esdf.shape[1] - 1))
        values = self.esdf[:, y_index, :].T
        finite = np.isfinite(values)
        normalized = np.zeros(values.shape, dtype=np.uint8)
        if finite.any():
            clipped = np.clip(values[finite], minimum_m, maximum_m)
            normalized[finite] = np.rint(
                (clipped - minimum_m) / (maximum_m - minimum_m) * 255.0
            ).astype(np.uint8)
        normalized[~finite] = 0
        # Grid z grows from the camera outward. Images grow downward, so flip
        # the forward axis to draw the robot/near field at the bottom.
        return np.flipud(normalized).copy()

    def trajectory_clearance(
        self,
        trajectories: np.ndarray,
    ) -> TrajectoryClearance:
        values = np.asarray(trajectories, dtype=np.float64)
        if values.ndim != 3 or values.shape[-1] < 2:
            raise ValueError("trajectories must be [K,H,2+]")
        all_distances = []
        for trajectory in values:
            local_all = trajectory[:, :2]
            origin_distance = np.linalg.norm(local_all[0])
            cumulative = np.concatenate((
                [origin_distance],
                origin_distance + np.cumsum(
                    np.linalg.norm(np.diff(local_all, axis=0), axis=1)
                ),
            ))
            eligible = np.flatnonzero(
                cumulative >= self.config.trajectory_start_ignore_distance_m
            )
            if not len(eligible):
                eligible = np.array([len(trajectory) - 1], dtype=np.int64)
            count = min(len(eligible), self.config.max_query_points)
            positions = np.linspace(0, len(eligible) - 1, count).round().astype(int)
            local = local_all[eligible[positions]]
            # FLUX camera-local [forward,left] -> pinhole [right,down,forward].
            camera = np.stack((
                -local[:, 1],
                np.full(count, self.config.camera_height_m - self.config.query_height_m),
                local[:, 0],
            ), axis=1)
            all_distances.append(self.query_camera_points(camera))
        minimum = np.empty(len(values), dtype=np.float64)
        for row, distances in enumerate(all_distances):
            known = np.isfinite(distances)
            if not bool(known.any()):
                minimum[row] = -np.inf
                continue
            minimum[row] = float(distances[known].min())
        return TrajectoryClearance(
            minimum_m=minimum.astype(np.float32),
        )


def _depth_to_pointcloud(
    depth: np.ndarray,
    intrinsic: np.ndarray,
    downsample: int,
) -> np.ndarray:
    height, width = depth.shape
    rows = np.arange(0, height, int(downsample))
    columns = np.arange(0, width, int(downsample))
    u, v = np.meshgrid(columns, rows)
    z = depth[v, u]
    valid = z > 0.0
    if not bool(valid.any()):
        return np.empty((0, 3), dtype=np.float32)
    z = z[valid]
    right = (u[valid] - intrinsic[0, 2]) * z / intrinsic[0, 0]
    down = (v[valid] - intrinsic[1, 2]) * z / intrinsic[1, 1]
    return np.stack((right, down, z), axis=1).astype(np.float32)


def _depth_observed_mask(
    depth: np.ndarray,
    intrinsic: np.ndarray,
    config: DepthESDFConfig,
) -> np.ndarray:
    """Voxelize measured camera rays; space behind/without depth stays unknown."""
    endpoints = _depth_to_pointcloud(
        depth, intrinsic, config.pointcloud_downsample
    )
    observed = np.zeros(config.grid_size, dtype=bool)
    if not len(endpoints):
        return observed
    # One sample per voxel is sufficient; a one-cell dilation closes raster
    # gaps between neighboring downsampled image rays and supports trilinear
    # queries without claiming large unobserved volumes as free.
    steps = max(2, int(np.ceil(config.max_depth_m / config.voxel_size_m)) + 1)
    fractions = np.linspace(0.0, 1.0, steps, dtype=np.float32)
    origin = np.asarray(config.grid_origin_m, dtype=np.float32)
    size = np.asarray(config.grid_size, dtype=np.int64)
    for start in range(0, len(endpoints), 1024):
        rays = endpoints[start:start + 1024]
        samples = rays[:, None, :] * fractions[None, :, None]
        # Do not mark samples beyond each measured surface: fractions end at 1.
        indices = np.floor(
            (samples.reshape(-1, 3) - origin) / config.voxel_size_m
        ).astype(np.int64)
        valid = ((indices >= 0) & (indices < size)).all(axis=1)
        indices = indices[valid]
        observed[indices[:, 0], indices[:, 1], indices[:, 2]] = True
    # Two cells cover the diagonal corners required by trilinear interpolation.
    return binary_dilation(observed, iterations=2)


def _estimate_ground_plane(
    points: np.ndarray,
    config: DepthESDFConfig,
) -> np.ndarray | None:
    """Estimate camera-frame floor as down=a*right+b*forward+c."""
    values = np.asarray(points, dtype=np.float64)
    plausible = (
        (values[:, 2] > 0.10)
        & (values[:, 2] <= config.max_depth_m)
        & (values[:, 1] >= config.camera_height_m - 0.35)
        & (values[:, 1] <= config.camera_height_m + 0.35)
    )
    candidates = values[plausible]
    if len(candidates) < config.ground_plane_min_inliers:
        return None

    # One lower-envelope point (largest camera-down coordinate) per right/
    # forward cell suppresses vertical obstacle faces before RANSAC.
    cell = np.floor(
        candidates[:, (0, 2)] / config.ground_plane_bin_size_m
    ).astype(np.int64)
    _, inverse = np.unique(cell, axis=0, return_inverse=True)
    # Sort once by cell and descending down-coordinate, then keep the first
    # row per cell. Avoid an O(num_cells * num_points) Python loop.
    order = np.lexsort((-candidates[:, 1], inverse))
    _, first = np.unique(inverse[order], return_index=True)
    envelope = candidates[order[first]]
    minimum = max(3, int(config.ground_plane_min_inliers))
    if len(envelope) < minimum:
        return None

    design = np.column_stack((
        envelope[:, 0], envelope[:, 2], np.ones(len(envelope))
    ))
    target = envelope[:, 1]
    rng = np.random.default_rng(0)
    best_inliers = None
    best_error = np.inf
    for _ in range(int(config.ground_plane_ransac_iterations)):
        rows = rng.choice(len(envelope), size=3, replace=False)
        try:
            coefficients = np.linalg.solve(design[rows], target[rows])
        except np.linalg.LinAlgError:
            continue
        if np.linalg.norm(coefficients[:2]) > config.ground_plane_max_slope:
            continue
        residual = np.abs(design @ coefficients - target)
        inliers = residual <= config.ground_plane_distance_threshold_m
        count = int(inliers.sum())
        if count < minimum:
            continue
        error = float(residual[inliers].mean())
        if best_inliers is None or count > int(best_inliers.sum()) or (
            count == int(best_inliers.sum()) and error < best_error
        ):
            best_inliers = inliers
            best_error = error
    if best_inliers is None:
        return None
    coefficients, *_ = np.linalg.lstsq(
        design[best_inliers], target[best_inliers], rcond=None
    )
    if np.linalg.norm(coefficients[:2]) > config.ground_plane_max_slope:
        return None
    return coefficients.astype(np.float64)


__all__ = ["DepthESDFConfig", "DepthESDFMap", "TrajectoryClearance"]
