"""Deterministic static-person placement for offline NavDP collection."""

from __future__ import annotations

from dataclasses import dataclass
import math
import random

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt

from CrowdSim.utils.map_metadata import OccupancyMapMetadata


# Per-process cache shared by all layouts in one collector. The map is
# immutable during sampling, so reusing the raster and ESDF avoids reopening
# the PNG and recomputing a distance transform for every route.
_PLACEMENT_CACHE: dict[tuple, tuple[int, np.ndarray, np.ndarray]] = {}


@dataclass(frozen=True)
class StaticPerson:
    xy: np.ndarray
    yaw: float
    radius_m: float


def sample_initial_people(
    metadata: OccupancyMapMetadata,
    *,
    count: int,
    radius_m: float,
    minimum_spacing_m: float,
    minimum_static_clearance_m: float,
    seed: int,
    maximum_attempts: int = 20_000,
    reference_xy: np.ndarray | None = None,
    maximum_reference_distance_m: float = 5.0,
    excluded_xy: np.ndarray | None = None,
    exclusion_radius_m: float = 1.2,
) -> list[StaticPerson]:
    """Place non-overlapping people in free map space with deterministic yaw."""
    if count <= 0:
        return []
    if radius_m <= 0.0 or minimum_spacing_m < 2.0 * radius_m:
        raise ValueError("static person radius/spacing are inconsistent")
    cache_key = (
        str(metadata.image_path), float(metadata.resolution),
        int(metadata.free_threshold), int(metadata.negate),
        float(radius_m), float(minimum_static_clearance_m),
    )
    cached = _PLACEMENT_CACHE.get(cache_key)
    if cached is None:
        gray = np.asarray(Image.open(metadata.image_path).convert("L"), dtype=np.uint8)
        # Keep placement in the same mirrored-X convention as the offline planner.
        gray = np.fliplr(gray).copy()
        if int(metadata.negate):
            gray = 255 - gray
        free = gray >= int(metadata.free_threshold)
        esdf = distance_transform_edt(free) * float(metadata.resolution)
        valid = np.column_stack(np.nonzero(
            free & (esdf >= float(radius_m + minimum_static_clearance_m))
        ))
        _PLACEMENT_CACHE[cache_key] = (int(gray.shape[0]), valid, np.empty((0, 2)))
        cached = _PLACEMENT_CACHE[cache_key]
    height, valid, _ = cached
    if len(valid) == 0:
        raise RuntimeError("map has no valid static-person placement cells")
    rng = random.Random(int(seed))
    origin_x, origin_y = (float(value) for value in metadata.origin_xy)
    # Build the route corridor once. The previous rejection sampler repeatedly
    # drew cells from the whole map, which is especially slow when a narrow
    # Hospital/Office corridor occupies only a small fraction of free space.
    valid_xy = np.column_stack((
        origin_x + valid[:, 1].astype(np.float64) * metadata.resolution,
        origin_y + (height - 1 - valid[:, 0].astype(np.float64)) * metadata.resolution,
    ))
    candidate_mask = np.ones(len(valid_xy), dtype=bool)
    if reference_xy is not None:
        reference = np.asarray(reference_xy, dtype=np.float64).reshape(-1, 2)
        candidate_mask &= np.min(
            np.linalg.norm(valid_xy[:, None, :] - reference[None, :, :], axis=2), axis=1
        ) <= float(maximum_reference_distance_m)
    if excluded_xy is not None:
        candidate_mask &= np.linalg.norm(
            valid_xy - np.asarray(excluded_xy, dtype=np.float64)[None, :], axis=1
        ) >= float(exclusion_radius_m)
    candidate_indices = np.flatnonzero(candidate_mask).tolist()
    rng.shuffle(candidate_indices)
    selected: list[StaticPerson] = []
    attempts = 0
    for candidate_index in candidate_indices[:max(0, int(maximum_attempts))]:
        attempts += 1
        xy = valid_xy[candidate_index].astype(np.float32)
        if any(
            np.linalg.norm(xy - person.xy) < minimum_spacing_m
            for person in selected
        ):
            continue
        selected.append(StaticPerson(
            xy=xy,
            yaw=rng.uniform(-math.pi, math.pi),
            radius_m=float(radius_m),
        ))
        if len(selected) == count:
            return selected
    raise RuntimeError(
        f"placed only {len(selected)}/{count} static people after "
        f"{attempts} candidate attempts ({len(candidate_indices)} valid corridor cells)"
    )


def sample_static_people(metadata: OccupancyMapMetadata, **kwargs) -> list[StaticPerson]:
    """Backward-compatible static layout sampling."""
    return sample_initial_people(metadata, **kwargs)


__all__ = ["StaticPerson", "sample_initial_people", "sample_static_people"]
