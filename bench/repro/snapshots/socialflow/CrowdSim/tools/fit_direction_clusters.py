"""Fit five direction clusters and attach three nominal speed classes."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from CrowdSim.flux.models.trajectory_modes import (
    DIRECTION_COUNT,
    MODE_COUNT,
    SPEED_COUNT,
    SPEED_VALUES_MPS,
    compose_mode_id,
    direction_shape_features,
)
from CrowdSim.navdp.navdp_dataset import ACTION_SCALE, NavDPDataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", default=None)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def fit_clusters(
    actions: np.ndarray,
    seed: int,
    speed_ids: np.ndarray | None = None,
    terminal_mask: np.ndarray | None = None,
    terminal_steps: np.ndarray | None = None,
) -> dict[str, torch.Tensor]:
    if actions.ndim != 3 or actions.shape[1:] != (24, 3):
        raise ValueError(
            f"camera_local_actions must be [N,24,3], got {actions.shape}"
        )
    increments = actions[..., :2] / ACTION_SCALE
    trajectory = np.cumsum(increments, axis=1)
    features = direction_shape_features(
        torch.from_numpy(trajectory)
    ).numpy().astype(np.float32)
    displacement = np.linalg.norm(trajectory[:, -1], axis=1)
    if terminal_steps is not None:
        terminal_steps = np.asarray(terminal_steps, dtype=np.int64)
        if terminal_steps.shape != (len(actions),):
            raise ValueError("terminal_steps must be [N]")
        derived_terminal_mask = terminal_steps < actions.shape[1]
        if terminal_mask is not None and not np.array_equal(
            np.asarray(terminal_mask, dtype=bool), derived_terminal_mask
        ):
            raise ValueError("terminal_mask disagrees with terminal_steps")
        terminal_mask = derived_terminal_mask
    elif terminal_mask is None:
        # Legacy fallback: only a contiguous zero-action suffix is terminal;
        # an isolated zero action in the middle is not.
        zero = np.linalg.norm(actions / ACTION_SCALE, axis=2) < 1e-5
        terminal_mask = zero[:, -1] & (zero.sum(axis=1) >= 1)
    terminal_mask = np.asarray(terminal_mask, dtype=bool)
    if terminal_mask.shape != (len(actions),):
        raise ValueError("terminal_mask must be [N]")
    fit_mask = (~terminal_mask) & (displacement > 1e-4)
    if int(fit_mask.sum()) < DIRECTION_COUNT:
        raise ValueError("not enough non-terminal trajectories to fit direction clusters")
    feature_mean = features[fit_mask].mean(axis=0)
    feature_std = np.maximum(features[fit_mask].std(axis=0), 1e-6)
    normalized = (features - feature_mean) / feature_std
    fit_values = normalized[fit_mask]

    rng = np.random.default_rng(seed)
    centers = fit_values[
        rng.choice(len(fit_values), DIRECTION_COUNT, replace=False)
    ].copy()
    fit_labels = np.full(len(fit_values), -1, dtype=np.int64)
    for _ in range(100):
        updated = (
            (fit_values[:, None] - centers[None]) ** 2
        ).sum(axis=2).argmin(axis=1)
        if np.array_equal(updated, fit_labels):
            break
        fit_labels = updated
        for cluster in range(DIRECTION_COUNT):
            members = fit_labels == cluster
            if members.any():
                centers[cluster] = fit_values[members].mean(axis=0)

    endpoint = trajectory[:, -1]
    endpoint_angle = np.arctan2(endpoint[:, 1], endpoint[:, 0])
    angle_means = np.asarray([
        endpoint_angle[fit_mask][fit_labels == cluster].mean()
        for cluster in range(DIRECTION_COUNT)
    ])
    canonical_order = np.argsort(angle_means)
    old_to_new = np.empty(DIRECTION_COUNT, dtype=np.int64)
    old_to_new[canonical_order] = np.arange(DIRECTION_COUNT)
    fit_labels = old_to_new[fit_labels]
    centers = centers[canonical_order]
    angle_means = angle_means[canonical_order]
    labels = ((normalized[:, None] - centers[None]) ** 2).sum(axis=2).argmin(axis=1)
    labels[fit_mask] = fit_labels
    labels[displacement <= 1e-4] = DIRECTION_COUNT // 2
    if speed_ids is None:
        speed_ids = np.full(len(actions), SPEED_COUNT - 1, dtype=np.int64)
    speed_ids = np.asarray(speed_ids, dtype=np.int64)
    if speed_ids.shape != (len(actions),) or np.any((speed_ids < 0) | (speed_ids >= SPEED_COUNT)):
        raise ValueError("speed_ids must be [N] values in [0,2]")
    composite = compose_mode_id(labels, speed_ids).astype(np.int64)

    return {
        "direction_id": torch.from_numpy(labels),
        "speed_id": torch.from_numpy(speed_ids),
        "composite_mode_id": torch.from_numpy(composite),
        "direction_cluster_id": torch.from_numpy(labels),
        "terminal_mask": torch.from_numpy(terminal_mask),
        "feature_mean": torch.from_numpy(feature_mean),
        "feature_std": torch.from_numpy(feature_std),
        "cluster_centers": torch.from_numpy(centers.astype(np.float32)),
        "canonical_order": torch.from_numpy(canonical_order.astype(np.int64)),
        "endpoint_angle_mean": torch.from_numpy(angle_means.astype(np.float32)),
    }


def main() -> None:
    args = parse_args()
    dataset_path = Path(args.dataset)
    output_path = (
        Path(args.output) if args.output
        else (
            dataset_path / "direction5_speed3.pt" if dataset_path.is_dir()
            else dataset_path.with_suffix(".direction5_speed3.pt")
        )
    )
    dataset = NavDPDataset(dataset_path)
    result = fit_clusters(
        np.asarray(dataset.camera_local_actions, dtype=np.float32), args.seed,
        np.asarray(dataset.trajectory_speed_id, dtype=np.int64),
        np.asarray(dataset.terminal_mask, dtype=bool),
        np.asarray(dataset.terminal_step, dtype=np.int64),
    )
    result["metadata"] = {
        "schema": "direction5_speed3_v2",
        "num_clusters": DIRECTION_COUNT,
        "direction_count": DIRECTION_COUNT,
        "speed_count": SPEED_COUNT,
        "joint_mode_count": MODE_COUNT,
        "speed_values_mps": list(SPEED_VALUES_MPS),
        "feature": "unit camera-local trajectory endpoint direction",
        "feature_schema": "endpoint_direction_v3",
        "terminal_supervision": "all_modes",
        "terminal_source": "dataset_terminal_step",
        "canonicalization": "ascending mean endpoint angle",
        "dataset": str(dataset_path),
        "seed": int(args.seed),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(result, output_path)
    counts = torch.bincount(
        result["composite_mode_id"], minlength=MODE_COUNT
    ).tolist()
    angles = np.rad2deg(result["endpoint_angle_mean"].numpy()).round(2).tolist()
    print(
        f"saved {output_path} labels={len(result['composite_mode_id'])} "
        f"counts={counts} endpoint_angles_deg={angles}"
    )


if __name__ == "__main__":
    main()
