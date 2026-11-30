"""Visualize one real BEV-CFM dataset sample and checkpoint inference."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from CrowdSim.bev_cfm.bev_cfm_dataset import BEVCFMDataset, TRAJECTORY_DT
from CrowdSim.bev_cfm.bev_cfm_policy import BEVCFMTrajectoryPolicy
from CrowdSim.bev_cfm.bev_cfm_runtime import score_trajectories
from CrowdSim.utils.config_loader import cfg_path, load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run BEV-CFM on one dataset frame and save a diagnostic figure"
    )
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--config", type=Path,
        default=PROJECT_ROOT / "CrowdSim/config/eval/bev_cfm_policy.yaml",
    )
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--candidates", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--output", type=Path,
        default=PROJECT_ROOT / "output/bev_cfm_diagnostics/sample_inference.png",
    )
    return parser.parse_args()


def _geometry_rgb(geometry: np.ndarray) -> np.ndarray:
    occupied, free, unknown = geometry
    image = np.zeros((*occupied.shape, 3), dtype=np.float32)
    image += unknown[..., None] * np.asarray([0.25, 0.25, 0.25])
    image += free[..., None] * np.asarray([0.20, 0.65, 0.95])
    image += occupied[..., None] * np.asarray([1.00, 0.20, 0.10])
    return image.clip(0.0, 1.0)


def _draw_local_scene(
    axis,
    geometry: np.ndarray,
    candidates: np.ndarray,
    selected_id: int,
    target: np.ndarray,
    goal: np.ndarray,
    neighbors: np.ndarray,
    neighbor_mask: np.ndarray,
    neighbor_radius: float,
    x_range: tuple[float, float],
    y_range: tuple[float, float],
) -> None:
    axis.imshow(
        _geometry_rgb(geometry),
        extent=(y_range[0], y_range[1], x_range[0], x_range[1]),
        origin="upper",
        interpolation="nearest",
    )
    for index, trajectory in enumerate(candidates):
        selected = index == selected_id
        axis.plot(
            trajectory[:, 1], trajectory[:, 0],
            color="lime" if selected else "white",
            alpha=1.0 if selected else 0.25,
            linewidth=3.0 if selected else 1.0,
        )
    axis.plot(target[:, 1], target[:, 0], "--", color="gold", linewidth=2, label="PPO target")
    axis.scatter([0.0], [0.0], marker="^", s=90, color="cyan", edgecolor="black", label="robot")
    axis.scatter([goal[1]], [goal[0]], marker="*", s=160, color="magenta", label="goal")
    valid_neighbors = neighbors[neighbor_mask]
    if len(valid_neighbors):
        distance = valid_neighbors[:, 0].clip(0, 1) * neighbor_radius
        xy = np.stack(
            (distance * valid_neighbors[:, 2], distance * valid_neighbors[:, 1]), axis=-1
        )
        velocity = valid_neighbors[:, 3:5]
        axis.scatter(xy[:, 1], xy[:, 0], s=65, color="orange", edgecolor="black", label="neighbors")
        axis.quiver(
            xy[:, 1], xy[:, 0], velocity[:, 1], velocity[:, 0],
            color="orange", angles="xy", scale_units="xy", scale=1.0, width=0.006,
        )
    axis.set_xlim(y_range)
    axis.set_ylim(x_range)
    axis.set_aspect("equal")
    axis.set_xlabel("left y (m)")
    axis.set_ylabel("forward x (m)")
    axis.set_title("Geometry BEV + generated trajectories")
    axis.legend(loc="upper right", fontsize=8)


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    config = load_config(cfg_path(str(args.config), PROJECT_ROOT))
    dataset = BEVCFMDataset(cfg_path(str(args.dataset), PROJECT_ROOT))
    index = args.sample_index if args.sample_index >= 0 else len(dataset) + args.sample_index
    if not 0 <= index < len(dataset):
        raise IndexError(f"sample-index {args.sample_index} outside dataset of {len(dataset)}")
    sample = dataset[index]
    device = torch.device(args.device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    checkpoint = torch.load(
        cfg_path(str(args.checkpoint), PROJECT_ROOT), map_location="cpu", weights_only=True
    )
    policy = BEVCFMTrajectoryPolicy.from_checkpoint(checkpoint).to(device).eval()
    candidates_count = int(args.candidates or config["model"]["candidates"])
    inputs = {
        name: sample[name].unsqueeze(0).to(device)
        for name in ("depth", "neighbors", "neighbor_mask", "point_goal")
    }
    with torch.inference_mode():
        candidates = policy.sample_candidates(**inputs, num_candidates=candidates_count)
        geometry = policy.bev_encoder.geometry_bev(inputs["depth"])
        scores = score_trajectories(
            candidates,
            inputs["point_goal"],
            inputs["neighbors"],
            inputs["neighbor_mask"],
            trajectory_dt=TRAJECTORY_DT,
            neighbor_radius=policy.neighbor_radius,
            max_linear_velocity=policy.max_linear_velocity,
            geometry_bev=geometry,
            bev_x_range=policy.bev_encoder.x_range,
            bev_y_range=policy.bev_encoder.y_range,
            **config["selection"],
        )
    selected_id = int(scores[0].argmax())
    candidates_np = candidates[0].cpu().numpy()
    geometry_np = geometry[0].cpu().numpy()

    figure, axes = plt.subplots(1, 3, figsize=(19, 6), constrained_layout=True)
    depth = sample["depth"].numpy()
    depth_image = axes[0].imshow(depth, cmap="turbo", vmin=0.0, vmax=1.0)
    axes[0].set_title(f"Normalized depth (range={policy.depth_max_range:g}m)")
    axes[0].axis("off")
    figure.colorbar(depth_image, ax=axes[0], fraction=0.046)
    _draw_local_scene(
        axes[1], geometry_np, candidates_np, selected_id,
        sample["trajectory"].numpy(), sample["point_goal"].numpy(),
        sample["neighbors"].numpy(), sample["neighbor_mask"].numpy(),
        policy.neighbor_radius,
        policy.bev_encoder.x_range, policy.bev_encoder.y_range,
    )
    colors = ["lime" if index == selected_id else "steelblue" for index in range(candidates_count)]
    axes[2].bar(np.arange(candidates_count), scores[0].cpu().numpy(), color=colors)
    axes[2].set_xlabel("candidate")
    axes[2].set_ylabel("heuristic score (higher is better)")
    axes[2].set_title(f"Selected candidate {selected_id}")
    axes[2].grid(axis="y", alpha=0.25)
    figure.suptitle(
        f"dataset sample={index} episode={int(sample['episode_id'])} "
        f"step={int(sample['step_id'])} checkpoint={args.checkpoint.name}"
    )
    output = cfg_path(str(args.output), PROJECT_ROOT)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=160)
    plt.close(figure)
    print(
        f"[BEV-CFM Diagnostic] saved={output} sample={index} selected={selected_id} "
        f"score={float(scores[0, selected_id]):.4f} candidates={candidates_count}"
    )


if __name__ == "__main__":
    main()
