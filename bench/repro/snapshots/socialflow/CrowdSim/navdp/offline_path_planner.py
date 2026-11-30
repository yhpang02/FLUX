"""Physics-free multimodal expert paths for NavDP camera collection."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import random

import cv2
import numpy as np
from PIL import Image
from scipy.interpolate import splprep, splev
from scipy.ndimage import distance_transform_edt, map_coordinates

from CrowdSim.utils.map_metadata import OccupancyMapMetadata
from CrowdSim.world.planning import Path_Planner


@dataclass(frozen=True)
class ExpertPath:
    """One collision-checked camera centreline sampled at constant arc length."""

    mode_id: int
    start_xy: np.ndarray
    goal_xy: np.ndarray
    xy: np.ndarray
    yaw: np.ndarray
    arc_length_m: float
    minimum_clearance_m: float
    used_cubic_spline: bool
    pair_id: int = -1
    initial_heading_offset_degrees: float = 0.0


class OfflineExpertPathPlanner:
    """Plan diverse A* corridors, refine by ESDF and smooth without physics."""

    def __init__(
        self,
        metadata: OccupancyMapMetadata,
        *,
        seed: int,
        robot_radius_m: float = 0.25,
        coarse_resolution_m: float = 0.20,
        waypoint_spacing_m: float = 0.16,
        minimum_route_length_m: float = 5.0,
        maximum_route_length_m: float = 12.0,
        preferred_clearance_max_m: float | None = None,
        lateral_offsets_m: tuple[float, ...] = (0.0, 1.5, -1.5, 3.0, -3.0),
        via_fractions: tuple[float, ...] = (0.35, 0.5, 0.65),
        refinement_radius_m: float = 0.30,
        refinement_deviation_weight: float = 0.8,
        spline_smoothing: float = 0.04,
        minimum_mode_separation_m: float = 0.35,
        yaw_endpoint_lookahead_points: int = 3,
        global_smoothing_iterations: int = 160,
        global_smoothing_step: float = 0.22,
        global_reference_weight: float = 0.025,
        obstacle_influence_m: float = 0.80,
        maximum_turn_radians: float = 0.40,
        circular_obstacles: tuple[tuple[float, float, float], ...] = (),
    ) -> None:
        if robot_radius_m <= 0 or coarse_resolution_m <= 0:
            raise ValueError("robot radius and coarse resolution must be positive")
        if waypoint_spacing_m <= 0:
            raise ValueError("waypoint spacing must be positive")
        self.metadata = metadata
        self.resolution = float(metadata.resolution)
        self.origin_xy = tuple(float(value) for value in metadata.origin_xy)
        self.robot_radius_m = float(robot_radius_m)
        self.waypoint_spacing_m = float(waypoint_spacing_m)
        self.minimum_route_length_m = float(minimum_route_length_m)
        self.maximum_route_length_m = float(maximum_route_length_m)
        self.preferred_clearance_max_m = (
            None if preferred_clearance_max_m is None
            else float(preferred_clearance_max_m)
        )
        self.lateral_offsets_m = tuple(float(value) for value in lateral_offsets_m)
        self.via_fractions = tuple(float(value) for value in via_fractions)
        self.refinement_radius_m = float(refinement_radius_m)
        self.refinement_deviation_weight = float(refinement_deviation_weight)
        self.spline_smoothing = float(spline_smoothing)
        self.minimum_mode_separation_m = float(minimum_mode_separation_m)
        self.yaw_endpoint_lookahead_points = max(1, int(yaw_endpoint_lookahead_points))
        self.global_smoothing_iterations = max(0, int(global_smoothing_iterations))
        self.global_smoothing_step = float(global_smoothing_step)
        self.global_reference_weight = float(global_reference_weight)
        self.obstacle_influence_m = max(
            self.robot_radius_m, float(obstacle_influence_m)
        )
        self.maximum_turn_radians = float(maximum_turn_radians)
        self.rng = random.Random(int(seed))

        gray = np.asarray(Image.open(metadata.image_path).convert("L"), dtype=np.uint8)
        # DynBench's offline map is mirrored along world X relative to the
        # planner coordinate convention. Normalize it once at the load
        # boundary so all subsequent pixel/world conversions stay consistent.
        gray = np.fliplr(gray).copy()
        if int(metadata.negate):
            gray = 255 - gray
        self.free_mask = gray >= int(metadata.free_threshold)
        self.height, self.width = self.free_mask.shape
        free_uint8 = self.free_mask.astype(np.uint8)
        for world_x, world_y, radius_m in circular_obstacles:
            pixel = self.world_to_pixel(np.asarray([world_x, world_y]))
            cv2.circle(
                free_uint8,
                (int(pixel[1]), int(pixel[0])),
                max(1, int(math.ceil(float(radius_m) / self.resolution))),
                0,
                thickness=-1,
            )
        self.free_mask = free_uint8.astype(bool)
        self.esdf_m = distance_transform_edt(self.free_mask) * self.resolution
        self._esdf_gradient_row, self._esdf_gradient_col = np.gradient(
            self.esdf_m, self.resolution
        )
        obstacle_map = (~self.free_mask).astype(np.uint8)
        self.astar = Path_Planner(
            obstacle_map,
            map_resolution=self.resolution,
            step_size_m=float(coarse_resolution_m),
            clearance_m=self.robot_radius_m,
            smooth=False,
            viz=False,
            verbose=False,
        )
        self.navigable_mask = self.astar.map_dialate == 0
        labels_count, labels = cv2.connectedComponents(
            self.navigable_mask.astype(np.uint8), connectivity=8
        )
        del labels_count
        self.component_labels = labels.astype(np.int32, copy=False)
        self.component_pixels: dict[int, np.ndarray] = {}
        valid_labels = self.component_labels[self.navigable_mask]
        if valid_labels.size == 0:
            raise ValueError("occupancy map contains no navigable pixels")
        counts = np.bincount(valid_labels)
        self.main_component = int(np.argmax(counts[1:]) + 1)

    def world_to_pixel(self, xy: np.ndarray) -> np.ndarray:
        x, y = np.asarray(xy, dtype=np.float64)[:2]
        px = int(round((x - self.origin_xy[0]) / self.resolution))
        py = int(round((self.height - 1) - (y - self.origin_xy[1]) / self.resolution))
        return np.asarray(
            [np.clip(py, 0, self.height - 1), np.clip(px, 0, self.width - 1)],
            dtype=np.int64,
        )

    def pixel_to_world(self, pixel_yx: np.ndarray) -> np.ndarray:
        py, px = np.asarray(pixel_yx, dtype=np.float64)[:2]
        return np.asarray(
            [
                self.origin_xy[0] + px * self.resolution,
                self.origin_xy[1] + (self.height - 1 - py) * self.resolution,
            ],
            dtype=np.float32,
        )

    def sample_start_goal(self, maximum_attempts: int = 500) -> tuple[np.ndarray, np.ndarray]:
        pixels = self._pixels_for_component(self.main_component)
        preferred = pixels
        if self.preferred_clearance_max_m is not None:
            preferred = [
                pixel for pixel in pixels
                if self.esdf_m[int(pixel[0]), int(pixel[1])] <= self.preferred_clearance_max_m
            ]
        for _ in range(maximum_attempts):
            endpoint_pool = preferred if len(preferred) > 0 else pixels
            start_px = endpoint_pool[self.rng.randrange(len(endpoint_pool))]
            goal_px = pixels[self.rng.randrange(len(pixels))]
            start_xy, goal_xy = self.pixel_to_world(start_px), self.pixel_to_world(goal_px)
            distance = float(np.linalg.norm(goal_xy - start_xy))
            if self.minimum_route_length_m <= distance <= self.maximum_route_length_m:
                return start_xy, goal_xy
        raise RuntimeError("failed to sample a safe start/goal pair")

    def plan_modes(
        self,
        start_xy: np.ndarray,
        goal_xy: np.ndarray,
        *,
        modes: int,
    ) -> list[ExpertPath]:
        """Return up to ``modes`` geometrically distinct, safe paths."""
        if modes <= 0:
            return []
        start_px = self._nearest_navigable(self.world_to_pixel(start_xy))
        goal_px = self._nearest_navigable(self.world_to_pixel(goal_xy))
        delta = np.asarray(goal_xy, dtype=np.float32) - np.asarray(start_xy, dtype=np.float32)
        distance = float(np.linalg.norm(delta))
        if distance < 1.0e-6:
            return []
        left = np.asarray([-delta[1], delta[0]], dtype=np.float32) / distance

        corridor_specs: list[tuple[float, float]] = [(0.5, 0.0)]
        for offset in self.lateral_offsets_m:
            if abs(offset) < 1.0e-6:
                continue
            for fraction in self.via_fractions:
                corridor_specs.append((fraction, offset))

        accepted: list[ExpertPath] = []
        for fraction, lateral_offset in corridor_specs:
            if len(accepted) >= modes:
                break
            pixel_path = self._corridor_path(
                start_px,
                goal_px,
                start_xy + fraction * delta + lateral_offset * left,
                use_via=abs(lateral_offset) > 1.0e-6,
            )
            if pixel_path is None or len(pixel_path) < 2:
                continue
            refined = self._refine_path(pixel_path)
            dense_xy, used_spline = self._safe_smooth(refined)
            sampled_xy = resample_polyline(dense_xy, self.waypoint_spacing_m)
            sampled_xy = self._global_smooth(sampled_xy)
            sampled_xy = resample_polyline(
                densify_polyline(sampled_xy, 0.02), self.waypoint_spacing_m
            )
            if len(sampled_xy) < 2:
                continue
            arc_length = polyline_length(sampled_xy)
            if (
                arc_length < self.minimum_route_length_m
                or arc_length > self.maximum_route_length_m
            ):
                continue
            if not self._path_is_safe(sampled_xy):
                continue
            if maximum_path_turn(sampled_xy) > self.maximum_turn_radians:
                continue
            if any(
                path_mode_distance(sampled_xy, previous.xy)
                < self.minimum_mode_separation_m
                for previous in accepted
            ):
                continue
            yaw = path_tangent_yaw(
                sampled_xy,
                endpoint_lookahead_points=self.yaw_endpoint_lookahead_points,
            )
            clearance = self._sample_esdf(sampled_xy)
            accepted.append(ExpertPath(
                mode_id=len(accepted),
                start_xy=self.pixel_to_world(start_px),
                goal_xy=self.pixel_to_world(goal_px),
                xy=sampled_xy.astype(np.float32),
                yaw=yaw.astype(np.float32),
                arc_length_m=float(arc_length),
                minimum_clearance_m=float(clearance.min()),
                used_cubic_spline=bool(used_spline),
            ))
        return accepted

    def align_initial_heading(
        self,
        route_xy: np.ndarray,
        initial_yaw: float,
        *,
        join_distances_m: tuple[float, ...] = (2.0, 3.0, 4.0, 5.0),
        control_lengths_m: tuple[float, ...] = (0.6, 1.0, 1.4, 1.8, 2.2),
    ) -> np.ndarray | None:
        """Find a collision-free smooth prefix from ``initial_yaw`` to a route.

        The camera/robot starts at the original route origin, but its prescribed
        heading may differ by up to pi from the route tangent.  Cubic Bézier
        prefixes with different merge distances and turning radii are searched;
        only footprint-safe paths are retained.  The best candidate maximizes
        ESDF clearance while discouraging discontinuous local turns.
        """
        route = np.asarray(route_xy, dtype=np.float32)
        if route.ndim != 2 or route.shape[1] != 2 or len(route) < 5:
            raise ValueError("route_xy must be [N,2] with at least five points")
        cumulative = np.r_[
            0.0, np.cumsum(np.linalg.norm(np.diff(route, axis=0), axis=1))
        ]
        start_direction = np.asarray(
            [math.cos(float(initial_yaw)), math.sin(float(initial_yaw))],
            dtype=np.float32,
        )
        candidates: list[tuple[float, np.ndarray]] = []
        for join_distance in join_distances_m:
            join = int(np.searchsorted(cumulative, float(join_distance)))
            join = int(np.clip(join, 3, len(route) - 2))
            p0, p3 = route[0], route[join]
            end_direction = route[join + 1] - route[join - 1]
            end_direction /= max(float(np.linalg.norm(end_direction)), 1.0e-6)
            for start_control in control_lengths_m:
                for end_control in control_lengths_m:
                    p1 = p0 + float(start_control) * start_direction
                    p2 = p3 - float(end_control) * end_direction
                    t = np.linspace(0.0, 1.0, 120, dtype=np.float32)[:, None]
                    curve = (
                        (1.0 - t) ** 3 * p0
                        + 3.0 * (1.0 - t) ** 2 * t * p1
                        + 3.0 * (1.0 - t) * t ** 2 * p2
                        + t ** 3 * p3
                    )
                    path = resample_polyline(
                        np.concatenate((curve[:-1], route[join:]), axis=0),
                        self.waypoint_spacing_m,
                    )
                    if len(path) < 3 or not self._path_is_safe(path):
                        continue
                    clearance = float(self._sample_esdf(path).min())
                    local_turn = maximum_path_turn(path)
                    # Prefer clearance first, then smoothness and short detours.
                    score = (
                        4.0 * clearance
                        - 1.5 * local_turn
                        - 0.03 * polyline_length(path)
                    )
                    candidates.append((score, path.astype(np.float32)))
        if not candidates:
            return None
        return max(candidates, key=lambda item: item[0])[1]

    def _corridor_path(
        self,
        start_px: np.ndarray,
        goal_px: np.ndarray,
        via_xy: np.ndarray,
        *,
        use_via: bool,
    ) -> np.ndarray | None:
        if not use_via:
            return self.astar.get_astar_path(start_px, goal_px)
        try:
            via_px = self._nearest_navigable(
                self.world_to_pixel(via_xy), maximum_radius_m=1.2
            )
        except RuntimeError:
            return None
        first = self.astar.get_astar_path(start_px, via_px)
        second = self.astar.get_astar_path(via_px, goal_px)
        if first is None or second is None:
            return None
        return np.concatenate((first, second[1:]), axis=0)

    def _nearest_navigable(
        self, pixel: np.ndarray, maximum_radius_m: float | None = None
    ) -> np.ndarray:
        pixel = np.asarray(pixel, dtype=np.int64)
        if self.navigable_mask[tuple(pixel)]:
            return pixel.copy()
        radius_px = int(round(
            (maximum_radius_m if maximum_radius_m is not None else 2.0)
            / self.resolution
        ))
        y0, x0 = pixel
        ys = slice(max(0, y0 - radius_px), min(self.height, y0 + radius_px + 1))
        xs = slice(max(0, x0 - radius_px), min(self.width, x0 + radius_px + 1))
        candidates = np.column_stack(np.nonzero(self.navigable_mask[ys, xs]))
        if len(candidates) == 0:
            raise RuntimeError("no navigable pixel near requested waypoint")
        candidates[:, 0] += ys.start
        candidates[:, 1] += xs.start
        distances = np.linalg.norm(candidates - pixel[None], axis=1)
        return candidates[int(np.argmin(distances))].astype(np.int64)

    def _refine_path(self, path_px: np.ndarray) -> np.ndarray:
        """Greedily move internal A* points toward higher high-res ESDF."""
        result = np.asarray(path_px, dtype=np.int64).copy()
        radius = max(1, int(round(self.refinement_radius_m / self.resolution)))
        for index in range(1, len(result) - 1):
            anchor = result[index]
            y0, x0 = anchor
            ys = np.arange(max(0, y0 - radius), min(self.height, y0 + radius + 1))
            xs = np.arange(max(0, x0 - radius), min(self.width, x0 + radius + 1))
            yy, xx = np.meshgrid(ys, xs, indexing="ij")
            candidates = np.stack((yy.ravel(), xx.ravel()), axis=1)
            safe = self.navigable_mask[candidates[:, 0], candidates[:, 1]]
            candidates = candidates[safe]
            if not len(candidates):
                continue
            deviation_m = np.linalg.norm(candidates - anchor[None], axis=1) * self.resolution
            smooth_target = 0.5 * (result[index - 1] + result[index + 1])
            smooth_m = np.linalg.norm(candidates - smooth_target[None], axis=1) * self.resolution
            clearance = self.esdf_m[candidates[:, 0], candidates[:, 1]]
            score = clearance - self.refinement_deviation_weight * deviation_m - 0.25 * smooth_m
            result[index] = candidates[int(np.argmax(score))]
        return np.asarray([self.pixel_to_world(pixel) for pixel in result], dtype=np.float32)

    def _safe_smooth(self, path_xy: np.ndarray) -> tuple[np.ndarray, bool]:
        path_xy = remove_near_duplicate_points(path_xy)
        if len(path_xy) < 4:
            return densify_polyline(path_xy, self.resolution), False
        samples = max(200, int(math.ceil(polyline_length(path_xy) / 0.02)))
        for smoothing in (self.spline_smoothing, self.spline_smoothing * 0.25, 0.0):
            try:
                tck, _ = splprep(path_xy.T, s=smoothing * len(path_xy), k=3)
                values = np.asarray(splev(np.linspace(0.0, 1.0, samples), tck)).T
            except (TypeError, ValueError):
                continue
            values[0], values[-1] = path_xy[0], path_xy[-1]
            if self._path_is_safe(values):
                return values.astype(np.float32), True
        fallback = densify_polyline(path_xy, min(self.resolution, 0.04))
        return fallback.astype(np.float32), False

    def _path_is_safe(self, path_xy: np.ndarray) -> bool:
        dense = densify_polyline(path_xy, min(self.resolution, 0.04))
        return bool(np.all(self._sample_esdf(dense) >= self.robot_radius_m - 1.0e-6))

    def _sample_esdf(self, path_xy: np.ndarray) -> np.ndarray:
        pixels = self._world_to_pixel_float(path_xy)
        return map_coordinates(
            self.esdf_m,
            (pixels[:, 0], pixels[:, 1]),
            order=1,
            mode="constant",
            cval=0.0,
        )

    def _world_to_pixel_float(self, path_xy: np.ndarray) -> np.ndarray:
        points = np.asarray(path_xy, dtype=np.float64)
        pixel_x = (points[:, 0] - self.origin_xy[0]) / self.resolution
        pixel_y = (
            (self.height - 1)
            - (points[:, 1] - self.origin_xy[1]) / self.resolution
        )
        return np.stack((pixel_y, pixel_x), axis=1)

    def _sample_esdf_world_gradient(self, path_xy: np.ndarray) -> np.ndarray:
        pixels = self._world_to_pixel_float(path_xy)
        gradient_col = map_coordinates(
            self._esdf_gradient_col,
            (pixels[:, 0], pixels[:, 1]),
            order=1,
            mode="constant",
            cval=0.0,
        )
        gradient_row = map_coordinates(
            self._esdf_gradient_row,
            (pixels[:, 0], pixels[:, 1]),
            order=1,
            mode="constant",
            cval=0.0,
        )
        return np.stack((gradient_col, -gradient_row), axis=1)

    def _global_smooth(self, path_xy: np.ndarray) -> np.ndarray:
        """Globally smooth all internal points with safe synchronous updates."""
        reference = np.asarray(path_xy, dtype=np.float64)
        if len(reference) < 3 or self.global_smoothing_iterations <= 0:
            return reference.astype(np.float32)
        current = reference.copy()
        for _ in range(self.global_smoothing_iterations):
            direction = np.zeros_like(current)
            direction[1:-1] = (
                0.5 * (current[:-2] + current[2:]) - current[1:-1]
            )
            direction += self.global_reference_weight * (reference - current)

            clearance = self._sample_esdf(current)
            obstacle_mask = clearance < self.obstacle_influence_m
            obstacle_gradient = self._sample_esdf_world_gradient(current)
            gradient_norm = np.linalg.norm(
                obstacle_gradient, axis=1, keepdims=True
            )
            obstacle_gradient /= np.maximum(gradient_norm, 1.0e-6)
            direction[obstacle_mask] += (
                self.obstacle_influence_m - clearance[obstacle_mask]
            )[:, None] * obstacle_gradient[obstacle_mask]
            direction[[0, -1]] = 0.0

            step = self.global_smoothing_step
            accepted = False
            while step >= 1.0e-4:
                proposal = current + step * direction
                proposal[0], proposal[-1] = reference[0], reference[-1]
                if self._path_is_safe(proposal):
                    current = proposal
                    accepted = True
                    break
                step *= 0.5
            if not accepted:
                break
            if np.max(np.linalg.norm(step * direction, axis=1)) < 1.0e-5:
                break
        return current.astype(np.float32)

    def _pixels_for_component(self, component: int) -> np.ndarray:
        if component not in self.component_pixels:
            self.component_pixels[component] = np.column_stack(
                np.nonzero(self.component_labels == component)
            ).astype(np.int64)
        return self.component_pixels[component]


def polyline_length(points: np.ndarray) -> float:
    points = np.asarray(points, dtype=np.float64)
    return float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum()) if len(points) > 1 else 0.0


def remove_near_duplicate_points(points: np.ndarray, tolerance: float = 1.0e-5) -> np.ndarray:
    points = np.asarray(points, dtype=np.float32)
    if len(points) < 2:
        return points
    keep = np.concatenate(([True], np.linalg.norm(np.diff(points, axis=0), axis=1) > tolerance))
    return points[keep]


def densify_polyline(points: np.ndarray, maximum_spacing: float) -> np.ndarray:
    points = remove_near_duplicate_points(points)
    if len(points) < 2:
        return points
    output = [points[0]]
    for start, end in zip(points[:-1], points[1:]):
        distance = float(np.linalg.norm(end - start))
        count = max(1, int(math.ceil(distance / maximum_spacing)))
        output.extend(start + (end - start) * (step / count) for step in range(1, count + 1))
    return np.asarray(output, dtype=np.float32)


def resample_polyline(points: np.ndarray, spacing: float) -> np.ndarray:
    points = remove_near_duplicate_points(points)
    if len(points) < 2:
        return points
    segment = np.linalg.norm(np.diff(points, axis=0), axis=1)
    cumulative = np.concatenate(([0.0], np.cumsum(segment)))
    total = float(cumulative[-1])
    distances = np.arange(0.0, total + 1.0e-9, spacing, dtype=np.float64)
    # Do not append a shorter final segment: every rendered pose must remain
    # exactly ``spacing / speed`` seconds apart.  The camera stops less than
    # one spacing before the continuous curve endpoint.
    x = np.interp(distances, cumulative, points[:, 0])
    y = np.interp(distances, cumulative, points[:, 1])
    return np.stack((x, y), axis=1).astype(np.float32)


def path_tangent_yaw(
    points: np.ndarray,
    *,
    endpoint_lookahead_points: int = 3,
) -> np.ndarray:
    """Estimate continuous path yaw from a short, centered chord.

    A one-sample finite difference at an A* corner can create an artificial
    multi-radian turn over one 0.16 s frame.  Averaging the tangent over a
    short chord suppresses grid/spline jitter while preserving the path's
    overall direction and keeps endpoint orientation stable as well.
    """
    points = np.asarray(points, dtype=np.float64)
    if len(points) < 2:
        return np.zeros(len(points), dtype=np.float32)
    lookahead = min(max(1, int(endpoint_lookahead_points)), len(points) - 1)
    tangent = np.empty_like(points)
    for index in range(len(points)):
        if index == 0:
            left, right = 0, 1
        else:
            left = max(0, index - lookahead)
            right = min(len(points) - 1, index + lookahead)
        if right == left:
            right = min(len(points) - 1, left + 1)
        tangent[index] = points[right] - points[left]
    yaw = np.unwrap(np.arctan2(tangent[:, 1], tangent[:, 0]))
    return ((yaw + np.pi) % (2.0 * np.pi) - np.pi).astype(np.float32)


def maximum_path_turn(points: np.ndarray) -> float:
    points = remove_near_duplicate_points(points)
    if len(points) < 3:
        return 0.0
    segment = np.diff(points, axis=0)
    heading = np.unwrap(np.arctan2(segment[:, 1], segment[:, 0]))
    return float(np.max(np.abs(np.diff(heading)), initial=0.0))


def path_mode_distance(first: np.ndarray, second: np.ndarray, samples: int = 64) -> float:
    first_sampled = _normalized_path_samples(first, samples)
    second_sampled = _normalized_path_samples(second, samples)
    direct = np.linalg.norm(first_sampled - second_sampled, axis=1).mean()
    return float(direct)


def _normalized_path_samples(points: np.ndarray, samples: int) -> np.ndarray:
    points = remove_near_duplicate_points(points)
    segment = np.linalg.norm(np.diff(points, axis=0), axis=1)
    cumulative = np.concatenate(([0.0], np.cumsum(segment)))
    if cumulative[-1] <= 1.0e-9:
        return np.repeat(points[:1], samples, axis=0)
    query = np.linspace(0.0, cumulative[-1], samples)
    return np.stack(
        (np.interp(query, cumulative, points[:, 0]), np.interp(query, cumulative, points[:, 1])),
        axis=1,
    )


__all__ = [
    "ExpertPath",
    "OfflineExpertPathPlanner",
    "densify_polyline",
    "path_mode_distance",
    "path_tangent_yaw",
    "maximum_path_turn",
    "polyline_length",
    "resample_polyline",
]
