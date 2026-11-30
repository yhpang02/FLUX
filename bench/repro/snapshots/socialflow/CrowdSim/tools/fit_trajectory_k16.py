"""Fit 16 categorical modes directly to 24-step camera-local trajectories."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from sklearn.cluster import MiniBatchKMeans

from CrowdSim.flux.models.trajectory_modes_k16 import (
    MODE_COUNT, MODE_SCHEMA, trajectory_cluster_features,
)
from CrowdSim.navdp.navdp_dataset import ACTION_SCALE, NavDPDataset
from CrowdSim.navdp.train_navdp import split_episode_indices


def fit_trajectory_clusters(
    actions: np.ndarray,
    terminal_mask: np.ndarray,
    train_mask: np.ndarray,
    seed: int = 42,
) -> dict:
    if actions.ndim != 3 or actions.shape[1:] != (24, 3):
        raise ValueError(f"camera_local_actions must be [N,24,3], got {actions.shape}")
    trajectories = np.cumsum(actions[..., :2] / ACTION_SCALE, axis=1)
    terminal_mask = np.asarray(terminal_mask, dtype=bool)
    train_mask = np.asarray(train_mask, dtype=bool)
    if terminal_mask.shape != (len(actions),) or train_mask.shape != (len(actions),):
        raise ValueError("terminal_mask and train_mask must be [N]")
    features = trajectory_cluster_features(
        torch.from_numpy(trajectories)
    ).numpy().astype(np.float32)
    displacement = np.linalg.norm(trajectories[:, -1], axis=1)
    fit_mask = train_mask & ~terminal_mask & (displacement > 1e-4)
    if int(fit_mask.sum()) < MODE_COUNT:
        raise ValueError("not enough train non-terminal trajectories for K=16")
    mean = features[fit_mask].mean(0)
    std = np.maximum(features[fit_mask].std(0), 1e-6)
    normalized = (features - mean) / std
    kmeans = MiniBatchKMeans(
        n_clusters=MODE_COUNT, random_state=seed, batch_size=8192,
        n_init=10, max_iter=300, reassignment_ratio=0.01,
    )
    kmeans.fit(normalized[fit_mask])
    raw_labels = kmeans.predict(normalized)
    centers = np.stack([
        trajectories[fit_mask & (raw_labels == cluster)].mean(axis=0)
        for cluster in range(MODE_COUNT)
    ])
    angles = np.arctan2(centers[:, -1, 1], centers[:, -1, 0])
    radii = np.linalg.norm(centers[:, -1], axis=1)
    order = np.lexsort((radii, angles))
    old_to_new = np.empty(MODE_COUNT, dtype=np.int64)
    old_to_new[order] = np.arange(MODE_COUNT)
    labels = old_to_new[raw_labels]
    centers = centers[order]
    normalized_centers = kmeans.cluster_centers_[order]

    # Terminal samples do not define motion clusters. Match them only by the
    # direction of their reached endpoint, like the direction5×speed3 scheme.
    center_angle = np.arctan2(centers[:, -1, 1], centers[:, -1, 0])
    endpoint = trajectories[:, -1]
    endpoint_angle = np.arctan2(endpoint[:, 1], endpoint[:, 0])
    angular_cost = np.abs(np.arctan2(
        np.sin(endpoint_angle[:, None] - center_angle[None]),
        np.cos(endpoint_angle[:, None] - center_angle[None]),
    ))
    labels[terminal_mask] = angular_cost[terminal_mask].argmin(axis=1)
    return {
        "cluster_id": torch.from_numpy(labels.astype(np.int64)),
        "cluster_centers_trajectory": torch.from_numpy(centers.astype(np.float32)),
        "cluster_centers_normalized": torch.from_numpy(normalized_centers.astype(np.float32)),
        "feature_mean": torch.from_numpy(mean),
        "feature_std": torch.from_numpy(std),
        "fit_mask": torch.from_numpy(fit_mask),
        "train_mask": torch.from_numpy(train_mask),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-ratio", type=float, default=0.1)
    args = parser.parse_args()
    dataset_path = Path(args.dataset).expanduser().resolve()
    output = Path(args.output).expanduser().resolve() if args.output else dataset_path / "trajectory_k16.pt"
    dataset = NavDPDataset(dataset_path)
    train_ids, val_ids = split_episode_indices(
        dataset.sample_index, args.validation_ratio, args.seed
    )
    train_mask = np.zeros(len(dataset), dtype=bool)
    train_mask[train_ids] = True
    result = fit_trajectory_clusters(
        np.asarray(dataset.camera_local_actions),
        np.asarray(dataset.terminal_mask), train_mask, args.seed,
    )
    result["terminal_mask"] = dataset.terminal_mask.clone()
    result["metadata"] = {
        "schema": MODE_SCHEMA, "num_clusters": MODE_COUNT,
        "feature": "arc-normalized shape + chord deviation + endpoint direction",
        "normalization": "per-feature z-score", "dataset": str(dataset_path),
        "samples": len(dataset), "seed": args.seed,
        "validation_ratio": args.validation_ratio,
        "train_samples": len(train_ids), "validation_samples": len(val_ids),
        "fit_samples": int(result["fit_mask"].sum()),
        "fit_policy": "train_non_terminal_only",
        "terminal_assignment": "nearest_center_endpoint_direction",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(result, output)
    counts = torch.bincount(result["cluster_id"], minlength=MODE_COUNT).tolist()
    regular_counts = torch.bincount(
        result["cluster_id"][~result["terminal_mask"]], minlength=MODE_COUNT
    ).tolist()
    print(
        f"saved {output} samples={len(dataset):,} counts={counts} "
        f"non_terminal_counts={regular_counts}"
    )


if __name__ == "__main__":
    main()
