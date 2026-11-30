"""Visualize fixed trajectory clusters attached to a NavDP/FLUX dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from CrowdSim.navdp.navdp_dataset import ACTION_SCALE, NavDPDataset
from CrowdSim.flux.models.trajectory_modes import (
    DIRECTION_COUNT, MODE_COUNT, SPEED_COUNT, SPEED_VALUES_MPS, split_mode_id,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--cluster-artifact", default=None)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-trajectories-per-cluster", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _stats(values: np.ndarray) -> dict[str, float | int | None]:
    if not len(values):
        return {
            "count": 0, "mean": None, "std": None,
            "p10": None, "p50": None, "p90": None,
        }
    return {
        "count": int(len(values)),
        "mean": float(values.mean()),
        "std": float(values.std()),
        "p10": float(np.percentile(values, 10)),
        "p50": float(np.percentile(values, 50)),
        "p90": float(np.percentile(values, 90)),
    }


def kmeans_direction_rays(
    artifact: dict[str, object], *, steps: int = 24, action_dt: float = 0.16,
) -> np.ndarray:
    """Render standardized K-means direction centers as speed-scaled rays."""
    centers = np.asarray(artifact["cluster_centers"], dtype=np.float32)
    feature_mean = np.asarray(artifact["feature_mean"], dtype=np.float32)
    feature_std = np.asarray(artifact["feature_std"], dtype=np.float32)
    if centers.shape != (DIRECTION_COUNT, 2):
        raise ValueError(f"cluster_centers must be [{DIRECTION_COUNT},2]")
    directions = centers * feature_std[None] + feature_mean[None]
    directions /= np.maximum(np.linalg.norm(directions, axis=1, keepdims=True), 1e-6)
    rays = []
    progress = np.linspace(0.0, 1.0, steps + 1, dtype=np.float32)[:, None]
    for mode in range(MODE_COUNT):
        direction_id, speed_id = split_mode_id(mode)
        horizon_m = float(SPEED_VALUES_MPS[int(speed_id)]) * steps * action_dt
        rays.append(progress * directions[int(direction_id)][None] * horizon_m)
    return np.stack(rays)


def main() -> None:
    args = parse_args()
    dataset_path = Path(args.dataset).expanduser().resolve()
    artifact_path = (
        Path(args.cluster_artifact).expanduser().resolve()
        if args.cluster_artifact
        else (
            dataset_path / "direction5_speed3.pt" if dataset_path.is_dir()
            else dataset_path.with_suffix(".direction5_speed3.pt")
        )
    )
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = NavDPDataset(dataset_path)
    artifact = torch.load(
        str(artifact_path), map_location="cpu", weights_only=False
    )
    actions = np.asarray(dataset.camera_local_actions, dtype=np.float32)
    labels = np.asarray(artifact["composite_mode_id"], dtype=np.int64)
    if len(actions) != len(labels):
        raise ValueError(f"Action/label count mismatch: {len(actions)} != {len(labels)}")
    increments = actions[..., :2] / ACTION_SCALE
    trajectories = np.cumsum(increments, axis=1)
    step_norm = np.linalg.norm(increments, axis=2)
    arc_length = step_norm.sum(axis=1)
    endpoint = trajectories[:, -1]
    endpoint_angle = np.rad2deg(np.arctan2(endpoint[:, 1], endpoint[:, 0]))
    goal_distance = np.linalg.norm(
        np.asarray(dataset.camera_point_goal, dtype=np.float32)[:, :2], axis=1
    )
    nonzero_steps = (np.linalg.norm(actions / ACTION_SCALE, axis=2) > 1e-5).sum(axis=1)
    clusters = int(artifact["metadata"]["joint_mode_count"])
    colors = plt.get_cmap("Dark2")(np.linspace(0, 1, clusters))
    center_rays = kmeans_direction_rays(artifact)
    rng = np.random.default_rng(args.seed)

    figure, axes = plt.subplots(DIRECTION_COUNT, SPEED_COUNT, figsize=(16, 22), constrained_layout=True)
    summary: dict[str, object] = {
        "dataset": str(dataset_path),
        "cluster_artifact": str(artifact_path),
        "samples": int(len(labels)),
        "clusters": [],
    }
    all_xy = trajectories.reshape(-1, 2)
    x_limit = float(np.percentile(np.abs(all_xy[:, 0]), 99.5))
    y_limit = float(np.percentile(np.abs(all_xy[:, 1]), 99.5))
    for cluster, axis in enumerate(axes.flat[:clusters]):
        rows = np.flatnonzero(labels == cluster)
        selected = rng.choice(
            rows, min(len(rows), args.max_trajectories_per_cluster), replace=False
        )
        for trajectory in trajectories[selected]:
            axis.plot(
                trajectory[:, 0], trajectory[:, 1], color=colors[cluster],
                alpha=0.28, linewidth=1.0,
            )
        axis.plot(
            center_rays[cluster, :, 0], center_rays[cluster, :, 1],
            color="black", linewidth=3, label="K-means direction center",
        )
        axis.scatter([0], [0], marker="x", color="red", s=45, label="robot")
        axis.set(
            title=f"D{split_mode_id(cluster)[0]} S{split_mode_id(cluster)[1]}  n={len(rows):,} ({100 * len(rows) / len(labels):.1f}%)",
            xlabel="forward (m)", ylabel="left (m)",
            xlim=(-0.25, x_limit), ylim=(-y_limit, y_limit),
        )
        axis.set_aspect("equal", adjustable="box")
        axis.grid(alpha=0.25)
        axis.legend(loc="upper left", fontsize=8)
        summary["clusters"].append({
            "id": cluster,
            "direction_id": int(split_mode_id(cluster)[0]),
            "speed_id": int(split_mode_id(cluster)[1]),
            "count": int(len(rows)),
            "fraction": float(len(rows) / len(labels)),
            "arc_length_m": _stats(arc_length[rows]),
            "endpoint_angle_deg": _stats(endpoint_angle[rows]),
            "goal_distance_m": _stats(goal_distance[rows]),
            "nonzero_action_steps": _stats(nonzero_steps[rows]),
        })
    figure.suptitle("NavDP/FLUX direction5 × speed3 trajectory modes", fontsize=16)
    figure.savefig(output_dir / "cluster_trajectories.png", dpi=170)
    plt.close(figure)

    figure, axes = plt.subplots(2, 3, figsize=(17, 10), constrained_layout=True)
    counts = np.bincount(labels, minlength=clusters)
    axes[0, 0].bar(np.arange(clusters), counts, color=colors)
    axes[0, 0].set(title="Cluster support", xlabel="mode", ylabel="samples")
    metrics = (
        (arc_length, "Arc length", "m"),
        (endpoint_angle, "Endpoint angle", "degrees"),
        (goal_distance, "PointGoal distance", "m"),
        (nonzero_steps, "Nonzero action steps", "steps"),
    )
    for axis, (values, title, unit) in zip(axes.flat[1:5], metrics):
        distributions = [
            values[labels == cluster] for cluster in range(clusters)
        ]
        # Matplotlib's boxplot cannot compute quartiles for an empty mode.
        # Preserve its slot in the 5x3 schema with a NaN placeholder.
        distributions = [
            distribution if len(distribution) else np.asarray([np.nan])
            for distribution in distributions
        ]
        axis.boxplot(
            distributions,
            positions=np.arange(clusters), showfliers=False,
        )
        axis.set_xticks(np.arange(clusters))
        axis.set(title=title, xlabel="mode", ylabel=unit)
        axis.grid(axis="y", alpha=0.25)
    sample = rng.choice(len(labels), min(len(labels), 12000), replace=False)
    axes[1, 2].scatter(
        endpoint_angle[sample], arc_length[sample],
        c=colors[labels[sample]], s=7, alpha=0.65,
    )
    axes[1, 2].set(
        title="Clustering geometry", xlabel="endpoint angle (degrees)",
        ylabel="arc length (m)",
    )
    axes[1, 2].grid(alpha=0.25)
    figure.suptitle("Cluster feature distributions", fontsize=16)
    figure.savefig(output_dir / "cluster_distributions.png", dpi=170)
    plt.close(figure)

    (output_dir / "cluster_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    (output_dir / "index.html").write_text(
        "<!doctype html><meta charset='utf-8'><title>Trajectory clusters</title>"
        "<style>body{font-family:sans-serif;background:#111;color:#eee;margin:24px}"
        "img{display:block;max-width:98vw;margin:20px auto;background:white}</style>"
        "<h1>NavDP/FLUX trajectory clusters</h1>"
        "<img src='cluster_trajectories.png'><img src='cluster_distributions.png'>",
        encoding="utf-8",
    )
    print(f"Rendered {len(labels):,} samples across {clusters} clusters -> {output_dir}")


if __name__ == "__main__":
    main()
