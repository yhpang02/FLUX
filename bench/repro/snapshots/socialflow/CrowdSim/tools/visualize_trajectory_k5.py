"""Render the five semantic trajectory classes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from CrowdSim.flux.models.trajectory_modes_k5 import MODE_COUNT, MODE_NAMES
from CrowdSim.navdp.navdp_dataset import ACTION_SCALE, NavDPDataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--cluster-artifact", default=None)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-trajectories-per-cluster", type=int, default=350)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--include-terminal", action="store_true")
    args = parser.parse_args()
    dataset_path = Path(args.dataset).expanduser().resolve()
    artifact_path = Path(args.cluster_artifact).expanduser().resolve() if args.cluster_artifact else dataset_path / "trajectory_k5.pt"
    output = Path(args.output_dir).expanduser().resolve(); output.mkdir(parents=True, exist_ok=True)
    dataset = NavDPDataset(dataset_path)
    artifact = torch.load(str(artifact_path), map_location="cpu", weights_only=False)
    actions = np.asarray(dataset.camera_local_actions, dtype=np.float32)
    trajectories = np.cumsum(actions[..., :2] / ACTION_SCALE, axis=1)
    labels = np.asarray(artifact["cluster_id"], dtype=np.int64)
    centers = np.asarray(artifact["cluster_centers_trajectory"], dtype=np.float32)
    if len(labels) != len(trajectories) or centers.shape != (MODE_COUNT, 24, 2):
        raise ValueError("Semantic-5 artifact does not match dataset")
    if not args.include_terminal:
        regular = ~np.asarray(dataset.terminal_mask, dtype=bool)
        trajectories = trajectories[regular]
        labels = labels[regular]
    rng = np.random.default_rng(args.seed)
    colors = plt.get_cmap("tab20")(np.arange(MODE_COUNT))
    all_xy = trajectories.reshape(-1, 2)
    xlim = float(np.percentile(np.abs(all_xy[:, 0]), 99.5))
    ylim = float(np.percentile(np.abs(all_xy[:, 1]), 99.5))
    counts = np.bincount(labels, minlength=MODE_COUNT)
    summary = []
    figure, axes = plt.subplots(1, 5, figsize=(22, 5), constrained_layout=True)
    for mode, axis in enumerate(axes.flat):
        rows = np.flatnonzero(labels == mode)
        selected = rng.choice(rows, min(len(rows), args.max_trajectories_per_cluster), replace=False)
        for trajectory in trajectories[selected]:
            axis.plot(trajectory[:, 0], trajectory[:, 1], color=colors[mode], alpha=.15, linewidth=.7)
        axis.plot(centers[mode, :, 0], centers[mode, :, 1], color="black", linewidth=3)
        axis.scatter([0], [0], marker="x", color="red", s=35)
        axis.set(title=f"{MODE_NAMES[mode]} n={len(rows):,} ({100*len(rows)/len(labels):.1f}%)", xlabel="forward (m)", ylabel="left (m)", xlim=(-.3, xlim), ylim=(-ylim, ylim))
        axis.set_aspect("equal"); axis.grid(alpha=.2)
        summary.append({"id": mode, "count": int(len(rows)), "fraction": float(len(rows)/len(labels)), "center_endpoint_m": centers[mode, -1].tolist()})
    population = "all samples" if args.include_terminal else "non-terminal samples"
    figure.suptitle(f"Categorical trajectory modes (Semantic-5, {population})", fontsize=18)
    figure.savefig(output / "semantic5_trajectories.png", dpi=170); plt.close(figure)
    figure, axis = plt.subplots(figsize=(14, 5), constrained_layout=True)
    axis.bar(np.arange(MODE_COUNT), counts, color=colors); axis.set(xticks=np.arange(MODE_COUNT), xticklabels=MODE_NAMES, xlabel="mode", ylabel="samples", title="Semantic-5 support"); axis.tick_params(axis="x", rotation=20); axis.grid(axis="y", alpha=.2)
    figure.savefig(output / "semantic5_counts.png", dpi=170); plt.close(figure)
    (output / "cluster_summary.json").write_text(json.dumps({"population": population, "samples": len(labels), "clusters": summary}, indent=2), encoding="utf-8")
    (output / "index.html").write_text("<!doctype html><meta charset='utf-8'><style>body{background:#111;color:#eee;font-family:sans-serif}img{display:block;max-width:98vw;margin:20px auto;background:white}</style><h1>Trajectory Semantic-5</h1><img src='semantic5_trajectories.png'><img src='semantic5_counts.png'>", encoding="utf-8")
    print(f"rendered {len(labels):,} samples across {MODE_COUNT} modes -> {output}")


if __name__ == "__main__":
    main()
