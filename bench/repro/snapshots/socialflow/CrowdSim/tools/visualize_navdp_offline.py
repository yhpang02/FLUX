"""Inspect NavDP offline RGB-D shards and render route episodes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
from typing import Any

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in __import__("sys").path:
    __import__("sys").path.insert(0, str(PROJECT_ROOT))

from CrowdSim.tools import panel_render  # noqa: E402
from CrowdSim.utils.map_metadata import load_occupancy_map_metadata  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inspect and render physics-free NavDP offline shards.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("input", help="Shard .pt file or directory containing shards.")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument(
        "--episodes", type=int, nargs="*", default=[0, 1, 2, 3, 4],
        help="Global episode indices to render; default is the five modes of pair 0.",
    )
    parser.add_argument("--max-frames", type=int, default=0, help="0 keeps all frames.")
    parser.add_argument("--fps", type=float, default=8.0)
    parser.add_argument("--tile-px", type=int, default=360)
    parser.add_argument("--map-path", default=None)
    parser.add_argument("--map-origin", type=float, nargs=2, default=None)
    parser.add_argument("--map-resolution", type=float, default=None)
    return parser.parse_args()


def resolve_shards(input_path: Path) -> list[Path]:
    if input_path.is_file():
        return [input_path]
    shards = sorted(input_path.glob("navdp_raw_offline_*.pt"))
    if not shards:
        shards = sorted(input_path.glob("navdp_offline_*.pt"))
    if not shards:
        raise FileNotFoundError(
            f"No NavDP offline shards under {input_path}"
        )
    return shards


def load_payloads(shards: list[Path]) -> list[dict[str, Any]]:
    return [torch.load(path, map_location="cpu", weights_only=False) for path in shards]


def episode_global_index(payloads: list[dict[str, Any]], index: int) -> tuple[dict[str, Any], int]:
    offset = 0
    for payload in payloads:
        episodes = payload.get("episodes", [])
        if index < offset + len(episodes):
            return payload, index - offset
        offset += len(episodes)
    raise IndexError(f"Episode index {index} outside [0, {offset})")


def build_distribution(payloads: list[dict[str, Any]]) -> dict[str, Any]:
    episodes = [episode for payload in payloads for episode in payload.get("episodes", [])]
    sample_count = sum(
        int(payload["sample_index"].shape[0])
        if "sample_index" in payload
        else sum(len(ep["world_camera_yaw"]) for ep in payload.get("episodes", []))
        for payload in payloads
    )
    lengths = np.asarray([len(ep["world_camera_yaw"]) for ep in episodes], dtype=np.float64)
    route_lengths = np.asarray([float(ep["arc_length_m"]) for ep in episodes], dtype=np.float64)
    clearances = np.asarray(
        [float(ep["minimum_clearance_m"]) for ep in episodes], dtype=np.float64
    )
    modes: dict[str, int] = {}
    pairs: dict[str, int] = {}
    for episode in episodes:
        modes[str(int(episode["mode_id"]))] = modes.get(str(int(episode["mode_id"])), 0) + 1
        pairs[str(int(episode["pair_id"]))] = pairs.get(str(int(episode["pair_id"])), 0) + 1

    samples_by_mode: dict[str, int] = {}
    for payload in payloads:
        if "sample_index" in payload:
            for episode_id, _ in payload["sample_index"].tolist():
                mode = str(int(payload["episodes"][episode_id]["mode_id"]))
                samples_by_mode[mode] = samples_by_mode.get(mode, 0) + 1
        else:
            for episode in payload.get("episodes", []):
                mode = str(int(episode["mode_id"]))
                samples_by_mode[mode] = (
                    samples_by_mode.get(mode, 0)
                    + len(episode["world_camera_yaw"])
                )

    action_batches = []
    for payload in payloads:
        if "camera_local_actions" in payload:
            action_batches.append(
                payload["camera_local_actions"].reshape(-1, 3).float().numpy()
            )
            continue
        for episode in payload.get("episodes", []):
            position = torch.as_tensor(
                episode["world_camera_position_xy"]
            ).float().numpy()
            yaw = torch.as_tensor(episode["world_camera_yaw"]).float().numpy()
            world_delta = np.diff(position, axis=0, prepend=position[:1])
            reference_yaw = np.concatenate((yaw[:1], yaw[:-1]))
            cosine, sine = np.cos(reference_yaw), np.sin(reference_yaw)
            forward = cosine * world_delta[:, 0] + sine * world_delta[:, 1]
            left = -sine * world_delta[:, 0] + cosine * world_delta[:, 1]
            yaw_delta = (
                np.diff(yaw, prepend=yaw[:1]) + np.pi
            ) % (2.0 * np.pi) - np.pi
            action_batches.append(
                4.0 * np.stack((forward, left, yaw_delta), axis=1)
            )
    action_values = np.concatenate(action_batches, axis=0)
    valid_depth = []
    maximum_position_turn = []
    for episode in episodes:
        depth = torch.as_tensor(episode["depth"]).float().numpy()
        valid_depth.append(float(np.count_nonzero(depth > 0.0) / max(depth.size, 1)))
        position = torch.as_tensor(episode["world_camera_position_xy"]).float().numpy()
        segment = np.diff(position, axis=0)
        heading = np.unwrap(np.arctan2(segment[:, 1], segment[:, 0]))
        maximum_position_turn.append(
            float(np.max(np.abs(np.diff(heading)), initial=0.0))
        )

    def stats(values: np.ndarray) -> dict[str, float]:
        return {
            "mean": float(values.mean()),
            "std": float(values.std()),
            "min": float(values.min()),
            "p10": float(np.percentile(values, 10)),
            "median": float(np.median(values)),
            "p90": float(np.percentile(values, 90)),
            "max": float(values.max()),
        }

    metadata = (
        payloads[0].get("metadata", payloads[0].get("meta", {}))
        if payloads else {}
    )
    return {
        "shards": len(payloads),
        "episodes": len(episodes),
        "samples": sample_count,
        "modes": modes,
        "samples_by_mode": samples_by_mode,
        "pairs": pairs,
        "episode_frames": stats(lengths),
        "route_arc_length_m": stats(route_lengths),
        "minimum_clearance_m": stats(clearances),
        "route_maximum_position_turn_rad": stats(
            np.asarray(maximum_position_turn, dtype=np.float64)
        ),
        "camera_action_xyz": {
            axis: stats(action_values[:, i]) for i, axis in enumerate(("dx", "dy", "dyaw"))
        },
        "camera_action_yaw_rate_rad_s": stats(action_values[:, 2] / (4.0 * 0.16)),
        "episode_valid_depth_fraction": stats(np.asarray(valid_depth, dtype=np.float64)),
        "metadata": metadata,
    }


def make_visual_episode(episode: dict[str, Any]) -> dict[str, Any]:
    camera_xy = torch.as_tensor(episode["world_camera_position_xy"]).float().numpy()
    camera_yaw = torch.as_tensor(episode["world_camera_yaw"]).float().numpy()
    goal = torch.as_tensor(episode["planned_goal_xy"]).float().numpy()
    frames = len(camera_xy)
    yaw_delta = (np.diff(camera_yaw, prepend=camera_yaw[:1]) + np.pi) % (2.0 * np.pi) - np.pi
    linear_speed = np.linalg.norm(np.diff(camera_xy, axis=0, prepend=camera_xy[:1]), axis=1) / 0.16
    action = torch.from_numpy(np.stack((linear_speed, yaw_delta / 0.16), axis=1).astype(np.float32))
    return {
        "obs": torch.zeros((frames, 5), dtype=torch.float32),
        "neighbors": None,
        "neighbor_mask": None,
        "action": action,
        "rgb": episode["rgb"],
        "depth": episode["depth"],
        "world": {
            "robot_xy": camera_xy,
            "yaw": camera_yaw,
            "goal_xy": np.repeat(goal[None], frames, axis=0),
            "hum_xys": np.repeat(
                torch.as_tensor(
                    episode.get("static_people_xy", torch.empty((0, 2)))
                ).float().numpy()[None],
                frames,
                axis=0,
            ),
            "all_robot_xys": camera_xy[:, None, :],
            "all_robot_yaws": camera_yaw[:, None],
            "focal_idx": 0,
            "route_sparse_path": camera_xy,
            "route_sparse_target": np.repeat(goal[None], frames, axis=0),
        },
    }


def main() -> None:
    args = parse_args()
    input_path = Path(args.input).expanduser().resolve()
    shards = resolve_shards(input_path)
    payloads = load_payloads(shards)
    source_dir = input_path if input_path.is_dir() else input_path.parent
    output_dir = Path(args.output_dir or source_dir / "visualization").expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    distribution = build_distribution(payloads)
    stats_path = output_dir / "distribution.json"
    stats_path.write_text(json.dumps(distribution, indent=2), encoding="utf-8")
    print(
        f"[NavDP Viz] shards={distribution['shards']} episodes={distribution['episodes']} "
        f"samples={distribution['samples']} stats={stats_path}"
    )
    print(
        "[NavDP Viz] arc_length_m="
        f"{distribution['route_arc_length_m']['mean']:.3f} ± "
        f"{distribution['route_arc_length_m']['std']:.3f}, "
        "clearance_m="
        f"{distribution['minimum_clearance_m']['mean']:.3f} ± "
        f"{distribution['minimum_clearance_m']['std']:.3f}"
    )

    map_path = Path(args.map_path).expanduser().resolve() if args.map_path else None
    if map_path is None:
        metadata = distribution["metadata"]
        map_path = Path(metadata.get("scene_map", ""))
    if map_path and map_path.exists():
        preview = source_dir / "expert_paths_preview.png"
        if preview.exists():
            shutil.copy2(preview, output_dir / "expert_paths_preview.png")

    map_metadata = load_occupancy_map_metadata(map_path) if map_path and map_path.exists() else None
    map_origin = (
        tuple(args.map_origin) if args.map_origin is not None
        else (map_metadata.origin_xy if map_metadata is not None else (0.0, 0.0))
    )
    map_resolution = float(
        args.map_resolution
        if args.map_resolution is not None
        else (map_metadata.resolution if map_metadata is not None else 0.05)
    )
    birdseye = panel_render.BirdseyeRenderer(
        map_path=str(map_path or ""), origin=map_origin,
        resolution=map_resolution, tile_px=int(args.tile_px),
        robot_radius=0.25, goal_tolerance=0.1,
    )
    opts = panel_render.RenderOpts(
        show_rgb=True, show_depth=True, depth_max_range=5.0,
        tile_px=int(args.tile_px), max_frames=int(args.max_frames),
        show_diagnostics=False,
    )
    for index in args.episodes:
        payload, local_index = episode_global_index(payloads, int(index))
        episode = make_visual_episode(payload["episodes"][local_index])
        frames = panel_render.render_episode_frames(
            episode, birdseye if birdseye.has_map else None, opts, ep_idx=int(index)
        )
        if not frames:
            continue
        output_path = output_dir / f"episode_{int(index):04d}.gif"
        frames[0].save(
            output_path, save_all=True, append_images=frames[1:],
            duration=max(1, int(round(1000.0 / float(args.fps)))), loop=0,
        )
        print(f"[NavDP Viz] episode={index} frames={len(frames)} -> {output_path}")


if __name__ == "__main__":
    main()
