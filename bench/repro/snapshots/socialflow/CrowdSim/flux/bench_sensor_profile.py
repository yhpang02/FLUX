"""Canonical FLUXBench Dingo camera and model-input specification."""
from __future__ import annotations

import math
from typing import Any
import torch

from CrowdSim.utils.vision import resize_with_letterbox

RAW_WIDTH = 640
RAW_HEIGHT = 360
MODEL_IMAGE_SIZE = 224
CAMERA_PROFILE_ID = "world060_pitch0_hfov69_v1"
FOCAL_LENGTH = 1.4
HORIZONTAL_FOV_DEGREES = 69.0
HORIZONTAL_APERTURE = 2.0 * FOCAL_LENGTH * math.tan(
    math.radians(HORIZONTAL_FOV_DEGREES) / 2.0
)
CAMERA_WORLD_HEIGHT_M = 0.60
CAMERA_PITCH_DEGREES = 0.0
DEPTH_MIN_M = 0.10
DEPTH_MAX_M = 5.0
RGB_HISTORY_FRAMES = 8
RGB_HISTORY_INTERVAL_S = 0.32
TRAJECTORY_INTERVAL_S = 0.16


def preprocess_metric_depth(
    depth: torch.Tensor, *, output_size: int = MODEL_IMAGE_SIZE,
) -> torch.Tensor:
    """Convert raw metric depth to the FLUXBench 224-square metric contract."""
    value = torch.as_tensor(depth).float()
    if value.ndim == 4 and value.shape[1] == 1:
        value = value[:, 0]
    elif value.ndim == 4 and value.shape[-1] == 1:
        value = value[..., 0]
    if value.ndim != 3:
        raise ValueError(f"metric depth must be [B,H,W], got {tuple(value.shape)}")
    # Match the official server: invalid rays are zero before resize, range
    # filtering is applied to the resized metric image.
    value = torch.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0)
    value = resize_with_letterbox(value[:, None], int(output_size))[:, 0]
    invalid = (value < DEPTH_MIN_M) | (value > DEPTH_MAX_M)
    return value.masked_fill(invalid, 0.0).contiguous()


def normalized_storage_to_metric(depth: torch.Tensor) -> torch.Tensor:
    """Decode existing normalized dataset storage to metric model input."""
    normalized = torch.nan_to_num(
        torch.as_tensor(depth).float(), nan=0.0, posinf=0.0, neginf=0.0
    )
    metric = normalized * DEPTH_MAX_M
    # Existing datasets encode no-return/+Inf as exactly one.
    invalid = (
        (normalized >= 1.0 - 1e-6)
        | (metric < DEPTH_MIN_M)
        | (metric > DEPTH_MAX_M)
    )
    return metric.masked_fill(invalid, 0.0).contiguous()


def validate_dingo_camera_cfg(camera_cfg) -> None:
    """Fail when the checked-out FLUX camera drifts from this profile."""
    checks = {
        "width": (float(camera_cfg.width), float(RAW_WIDTH)),
        "height": (float(camera_cfg.height), float(RAW_HEIGHT)),
        "focal_length": (float(camera_cfg.spawn.focal_length), FOCAL_LENGTH),
        "horizontal_aperture": (
            float(camera_cfg.spawn.horizontal_aperture), HORIZONTAL_APERTURE
        ),
        "world_height": (
            float(getattr(camera_cfg, "world_height_m", float("nan"))),
            CAMERA_WORLD_HEIGHT_M,
        ),
    }
    mismatched = {
        key: (actual, expected)
        for key, (actual, expected) in checks.items()
        if not math.isclose(actual, expected, rel_tol=0.0, abs_tol=1e-6)
    }
    if mismatched:
        raise ValueError(f"FLUXBench Dingo camera/profile mismatch: {mismatched}")
    if str(getattr(camera_cfg, "profile_id", "")) != CAMERA_PROFILE_ID:
        raise ValueError(
            "FLUXBench Dingo camera profile mismatch: "
            f"{getattr(camera_cfg, 'profile_id', None)!r} != {CAMERA_PROFILE_ID!r}"
        )


def canonical_offline_camera_config(
    supplied: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Overlay the canonical Bench sensor geometry on collector options."""
    values = dict(supplied or {})
    values.update({
        "width": RAW_WIDTH,
        "height": RAW_HEIGHT,
        "output_size": MODEL_IMAGE_SIZE,
        "horizontal_fov_degrees": HORIZONTAL_FOV_DEGREES,
        "camera_profile_id": CAMERA_PROFILE_ID,
        "height_range_m": [CAMERA_WORLD_HEIGHT_M, CAMERA_WORLD_HEIGHT_M],
        "pitch_range_degrees": [CAMERA_PITCH_DEGREES, CAMERA_PITCH_DEGREES],
        "depth_max_range_m": DEPTH_MAX_M,
    })
    return values


__all__ = [name for name in globals() if name.isupper()] + [
    "normalized_storage_to_metric", "preprocess_metric_depth",
    "canonical_offline_camera_config", "validate_dingo_camera_cfg",
]
