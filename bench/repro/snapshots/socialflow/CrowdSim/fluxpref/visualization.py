"""Shared candidate colors and camera-frame trajectory projection helpers."""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import numpy as np


# Tableau's categorical colors remain distinguishable over both RGB images and
# white chart backgrounds. Candidate ids keep the same color in every view.
CANDIDATE_COLOR_PALETTE = (
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
    "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
    "#393b79", "#637939", "#8c6d31", "#843c39", "#7b4173",
    "#3182bd", "#e6550d", "#31a354", "#756bb1", "#636363",
)


def candidate_color(candidate: int) -> str:
    """Return the stable display color for one zero-based candidate id."""
    candidate = int(candidate)
    if candidate < 0:
        raise ValueError("candidate id must be non-negative")
    return CANDIDATE_COLOR_PALETTE[candidate % len(CANDIDATE_COLOR_PALETTE)]


def candidate_colors(count: int) -> list[str]:
    """Return stable colors for candidate ids ``0..count-1``."""
    if int(count) < 0:
        raise ValueError("candidate count must be non-negative")
    return [candidate_color(candidate) for candidate in range(int(count))]


def project_camera_local_trajectory(
    camera_local_trajectory: np.ndarray,
    image_shape: tuple[int, ...],
    *,
    horizontal_fov_deg: float = 90.0,
    camera_height_m: float = 0.6,
    min_forward_m: float = 0.1,
    source_image_shape: tuple[int, int] = (480, 640),
) -> np.ndarray:
    """Project camera-local ground points into an RGB image.

    The CrowdSim camera frame is ROS-style: x points forward, y points left,
    and z points up. Trajectory tensors contain ``[x, y, yaw]``; yaw is not a
    height coordinate. The path is therefore projected onto the ground plane
    at ``z=-camera_height_m``.
    """
    trajectory = np.asarray(camera_local_trajectory, dtype=np.float64)
    if trajectory.ndim != 2 or trajectory.shape[1] not in (2, 3):
        raise ValueError(
            "camera_local_trajectory must be [H,2/3], got "
            f"{tuple(trajectory.shape)}"
        )
    if len(image_shape) < 2:
        raise ValueError(f"image_shape must contain height and width: {image_shape}")
    height, width = int(image_shape[0]), int(image_shape[1])
    if height <= 0 or width <= 0:
        raise ValueError(f"image dimensions must be positive: {(height, width)}")
    horizontal_fov_deg = float(horizontal_fov_deg)
    if not 0.0 < horizontal_fov_deg < 180.0:
        raise ValueError("horizontal_fov_deg must be in (0, 180)")
    camera_height_m = float(camera_height_m)
    if camera_height_m <= 0.0:
        raise ValueError("camera_height_m must be positive")
    source_height, source_width = map(int, source_image_shape)
    if source_height <= 0 or source_width <= 0:
        raise ValueError("source_image_shape dimensions must be positive")

    # Model RGB is an aspect-preserving resize followed by square letterbox
    # padding. Projection is valid only inside the resized camera content;
    # points landing in padding were outside the original camera image.
    scale = min(width / source_width, height / source_height)
    content_width = min(width, max(1, int(round(source_width * scale))))
    content_height = min(height, max(1, int(round(source_height * scale))))
    content_left = (width - content_width) // 2
    content_top = (height - content_height) // 2

    forward = trajectory[:, 0]
    left = trajectory[:, 1]
    valid = (
        np.isfinite(forward)
        & np.isfinite(left)
        & (forward >= float(min_forward_m))
    )
    projected = np.full((len(trajectory), 2), np.nan, dtype=np.float64)
    focal = (0.5 * content_width) / np.tan(
        np.deg2rad(horizontal_fov_deg) * 0.5
    )
    center_x = content_left + (content_width - 1) * 0.5
    center_y = content_top + (content_height - 1) * 0.5
    projected[valid, 0] = center_x - focal * left[valid] / forward[valid]
    projected[valid, 1] = (
        center_y + focal * camera_height_m / forward[valid]
    )
    inside_content = (
        valid
        & (projected[:, 0] >= content_left)
        & (projected[:, 0] < content_left + content_width)
        & (projected[:, 1] >= content_top)
        & (projected[:, 1] < content_top + content_height)
    )
    projected[~inside_content] = np.nan
    return projected.astype(np.float32)


def draw_camera_candidate_overlay(
    axis,
    image: np.ndarray,
    camera_local_candidate_trajectories: np.ndarray,
    *,
    emphasized_candidates: Iterable[int] = (),
    candidate_tags: Mapping[int, str] | None = None,
    candidate_linestyles: Mapping[int, str] | None = None,
    horizontal_fov_deg: float = 90.0,
    camera_height_m: float = 0.6,
    source_image_shape: tuple[int, int] = (480, 640),
) -> None:
    """Draw colored candidate paths over RGB and label emphasized paths."""
    trajectories = np.asarray(camera_local_candidate_trajectories)
    if trajectories.ndim != 3 or trajectories.shape[-1] not in (2, 3):
        raise ValueError(
            "camera_local_candidate_trajectories must be [K,H,2/3], got "
            f"{tuple(trajectories.shape)}"
        )
    image = np.asarray(image)
    emphasized = {int(value) for value in emphasized_candidates}
    tags = {int(key): str(value) for key, value in (candidate_tags or {}).items()}
    linestyles = {
        int(key): str(value) for key, value in (candidate_linestyles or {}).items()
    }
    colors = candidate_colors(len(trajectories))

    axis.imshow(image)
    projected_paths: list[np.ndarray] = []
    for candidate, trajectory in enumerate(trajectories):
        projected = project_camera_local_trajectory(
            trajectory,
            image.shape,
            horizontal_fov_deg=horizontal_fov_deg,
            camera_height_m=camera_height_m,
            source_image_shape=source_image_shape,
        )
        projected_paths.append(projected)
        linewidth = 3.2 if candidate in emphasized else 1.4
        alpha = 1.0 if candidate in emphasized else 0.78
        linestyle = linestyles.get(candidate, "-")
        if candidate in emphasized:
            axis.plot(
                projected[:, 0], projected[:, 1],
                color="black", linewidth=linewidth + 2.4, alpha=0.78,
                linestyle=linestyle, solid_capstyle="round", zorder=3,
            )
        axis.plot(
            projected[:, 0], projected[:, 1],
            color=colors[candidate], linewidth=linewidth, alpha=alpha,
            linestyle=linestyle, solid_capstyle="round",
            zorder=4 if candidate in emphasized else 2,
        )

    height, width = image.shape[:2]
    for candidate, projected in enumerate(projected_paths):
        if candidate not in emphasized and candidate not in tags:
            continue
        visible = (
            np.isfinite(projected).all(axis=1)
            & (projected[:, 0] >= 0.0)
            & (projected[:, 0] < width)
            & (projected[:, 1] >= 0.0)
            & (projected[:, 1] < height)
        )
        if not visible.any():
            continue
        point = projected[np.flatnonzero(visible)[-1]]
        tag = tags.get(candidate)
        label = f"c{candidate}" + (f" {tag}" if tag else "")
        axis.annotate(
            label,
            xy=point,
            xytext=(4, -4 if candidate % 2 else 4),
            textcoords="offset points",
            color="white",
            fontsize=7.5,
            fontweight="bold" if candidate in emphasized else "normal",
            bbox={
                "boxstyle": "round,pad=0.18",
                "facecolor": colors[candidate],
                "edgecolor": "black" if candidate in emphasized else "white",
                "linewidth": 1.2 if candidate in emphasized else 0.5,
                "alpha": 0.9,
            },
            zorder=6,
        )

    axis.set_xlim(-0.5, width - 0.5)
    axis.set_ylim(height - 0.5, -0.5)
    axis.axis("off")


def style_candidate_tick_labels(
    axis,
    candidate_ids: Iterable[int],
    *,
    emphasized_candidates: Iterable[int] = (),
) -> None:
    """Color candidate tick labels and bold selected/best candidates."""
    emphasized = {int(value) for value in emphasized_candidates}
    for label, candidate in zip(axis.get_xticklabels(), candidate_ids):
        candidate = int(candidate)
        label.set_color(candidate_color(candidate))
        if candidate in emphasized:
            label.set_fontweight("bold")


__all__ = [
    "CANDIDATE_COLOR_PALETTE",
    "candidate_color",
    "candidate_colors",
    "draw_camera_candidate_overlay",
    "project_camera_local_trajectory",
    "style_candidate_tick_labels",
]
