"""Build the dedicated BEV-CFM dataset from synchronized PPO episodes."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from CrowdSim.bev_cfm.bev_cfm_dataset import (  # noqa: E402
    IMAGE_SIZE,
    SOURCE_HZ,
    TRAJECTORY_DT,
    TRAJECTORY_HORIZON,
    TRAJECTORY_SCALE,
    TRAJECTORY_STRIDE,
)


def world_to_robot_xy(points: np.ndarray, origin: np.ndarray, yaw: float) -> np.ndarray:
    delta = np.asarray(points, dtype=np.float32) - np.asarray(origin, dtype=np.float32)
    c, s = np.cos(yaw), np.sin(yaw)
    return delta @ np.asarray([[c, s], [-s, c]], dtype=np.float32).T


def _validate_episode(episode: dict[str, Any], episode_id: int) -> int:
    required = ("depth", "neighbors", "neighbor_mask", "world")
    missing = [key for key in required if episode.get(key) is None]
    if missing:
        raise ValueError(f"Episode {episode_id} is missing {missing}")
    depth = episode["depth"]
    neighbors, mask, world = episode["neighbors"], episode["neighbor_mask"], episode["world"]
    if tuple(depth.shape[1:]) != (IMAGE_SIZE, IMAGE_SIZE) or not depth.is_floating_point():
        raise ValueError(f"Episode {episode_id} depth must be float [T,224,224]")
    if depth.numel() and (depth.min().item() < 0.0 or depth.max().item() > 1.0):
        raise ValueError(f"Episode {episode_id} depth must be normalized to [0,1]")
    if neighbors.ndim != 3 or neighbors.shape[-1] != 5:
        raise ValueError(f"Episode {episode_id} neighbors must be [T,K,5]")
    if tuple(mask.shape) != tuple(neighbors.shape[:2]):
        raise ValueError(f"Episode {episode_id} neighbor_mask shape mismatch")
    length = len(depth)
    lengths = {
        "depth": len(depth), "neighbors": len(neighbors), "neighbor_mask": len(mask),
        "robot_xy": len(world.get("robot_xy", [])), "yaw": len(world.get("yaw", [])),
        "goal_xy": len(world.get("goal_xy", [])),
    }
    if any(value != length for value in lengths.values()):
        raise ValueError(f"Episode {episode_id} has inconsistent lengths: {lengths}")
    return length


def build_dataset(
    raw: dict[str, Any], *, depth_max_range: float | None = None
) -> dict[str, Any]:
    raw_episodes = raw.get("episodes", [])
    if not raw_episodes:
        raise ValueError("Raw buffer contains no episodes")
    stored_depth_range = float(raw.get("meta", {}).get("depth_max_range", -1.0))
    if depth_max_range is not None and depth_max_range <= 0.0:
        raise ValueError("depth_max_range must be positive")
    if stored_depth_range <= 0.0 and depth_max_range is None:
        raise ValueError(
            "Raw buffer has no depth_max_range metadata; pass --depth-max-range "
            "with the value used during collection"
        )
    if (
        stored_depth_range > 0.0 and depth_max_range is not None
        and abs(stored_depth_range - depth_max_range) > 1e-6
    ):
        raise ValueError("Explicit depth_max_range conflicts with raw metadata")
    resolved_depth_range = float(depth_max_range) if depth_max_range is not None else stored_depth_range

    episodes: list[dict[str, torch.Tensor]] = []
    sample_index: list[tuple[int, int]] = []
    goals: list[np.ndarray] = []
    trajectories: list[np.ndarray] = []
    future_offsets = np.arange(1, TRAJECTORY_HORIZON + 1) * TRAJECTORY_STRIDE
    for raw_id, episode in enumerate(raw_episodes):
        length = _validate_episode(episode, raw_id)
        max_start = length - int(future_offsets[-1]) - 1
        if max_start < 0:
            continue
        world = episode["world"]
        robot_xy = np.asarray(world["robot_xy"], dtype=np.float32)
        yaws = np.asarray(world["yaw"], dtype=np.float32)
        goal_xy = np.asarray(world["goal_xy"], dtype=np.float32)
        output_id = len(episodes)
        episodes.append({
            "depth": episode["depth"].cpu(),
            "neighbors": episode["neighbors"].cpu(),
            "neighbor_mask": episode["neighbor_mask"].cpu(),
        })
        for start in range(max_start + 1):
            sample_index.append((output_id, start))
            goals.append(world_to_robot_xy(goal_xy[start:start + 1], robot_xy[start], float(yaws[start]))[0])
            local = world_to_robot_xy(
                robot_xy[start + future_offsets], robot_xy[start], float(yaws[start])
            )
            trajectories.append(local.astype(np.float32))
    if not sample_index:
        raise ValueError("No episode is long enough for the BEV-CFM horizon")
    first = episodes[0]
    return {
        "episodes": episodes,
        "sample_index": torch.as_tensor(sample_index, dtype=torch.long),
        "point_goal": torch.from_numpy(np.stack(goals)),
        "trajectory": torch.from_numpy(np.stack(trajectories)),
        "meta": {
            "samples": len(sample_index),
            "episodes": len(episodes),
            "image_size": IMAGE_SIZE,
            "num_neighbors": int(first["neighbors"].shape[1]),
            "neighbor_dim": 5,
            "depth_max_range": resolved_depth_range,
            "source_hz": SOURCE_HZ,
            "trajectory_horizon": TRAJECTORY_HORIZON,
            "trajectory_dt": TRAJECTORY_DT,
            "trajectory_scale": TRAJECTORY_SCALE,
            "coordinate_frame": "robot_forward_left",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-buffer", required=True)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument(
        "--depth-max-range", type=float, default=None,
        help="Collection depth range when recovered raw metadata is missing it.",
    )
    args = parser.parse_args()
    raw_path = Path(args.raw_buffer).expanduser().resolve()
    raw = torch.load(raw_path, map_location="cpu", weights_only=False)
    dataset = build_dataset(raw, depth_max_range=args.depth_max_range)
    output_dir = Path(args.output_dir) if args.output_dir else raw_path.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"bev_cfm_dataset_{datetime.now():%Y%m%d_%H%M%S}.pt"
    torch.save(dataset, path)
    print(
        f"[BEV-CFM Build] Saved {path} ({path.stat().st_size / 1e9:.2f} GB) "
        f"episodes={len(dataset['episodes']):,} samples={len(dataset['sample_index']):,} "
        f"trajectory={TRAJECTORY_HORIZON}x{TRAJECTORY_DT:.2f}s"
    )


if __name__ == "__main__":
    main()
