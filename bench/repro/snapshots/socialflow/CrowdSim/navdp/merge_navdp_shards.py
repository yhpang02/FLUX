"""Merge physics-free NavDP shards into one trainable dataset file."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch

from CrowdSim.navdp.navdp_dataset import PREDICT_SIZE, infer_terminal_steps


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merge navdp_offline_*.pt shards into one NavDP dataset."
    )
    parser.add_argument("input_dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def merge_shards(input_dir: Path) -> dict[str, Any]:
    paths = sorted(input_dir.glob("navdp_offline_*.pt"))
    if not paths:
        raise FileNotFoundError(f"No navdp_offline_*.pt under {input_dir}")
    payloads = [torch.load(path, map_location="cpu", weights_only=False) for path in paths]
    reference = dict(payloads[0]["metadata"])
    episodes: list[dict[str, Any]] = []
    indices: list[torch.Tensor] = []
    goals: list[torch.Tensor] = []
    actions: list[torch.Tensor] = []
    terminal_stats: list[torch.Tensor] = []
    terminal_steps: list[torch.Tensor] = []
    terminal_masks: list[torch.Tensor] = []
    speed_ids: list[torch.Tensor] = []
    group_ids: list[torch.Tensor] = []
    nominal_speeds: list[torch.Tensor] = []
    nominal_horizons: list[torch.Tensor] = []
    sources = []
    for path, payload in zip(paths, payloads):
        metadata = payload["metadata"]
        mismatches = {
            key: (reference.get(key), metadata.get(key))
            for key in set(reference) | set(metadata)
            if key not in {
                "sources", "merged_shards", "provenance",
                "terminal_supervision", "sft_quality_guard",
            } and reference.get(key) != metadata.get(key)
        }
        if mismatches:
            raise ValueError(f"Metadata mismatch in {path}: {mismatches}")
        offset = len(episodes)
        index = payload["sample_index"].long().clone()
        index[:, 0] += offset
        episodes.extend(payload["episodes"])
        indices.append(index)
        goals.append(payload["camera_point_goal"].float())
        actions.append(payload["camera_local_actions"].float())
        if "terminal_stats" in payload:
            terminal_stats.append(payload["terminal_stats"].float())
        steps = payload.get(
            "terminal_step", infer_terminal_steps(payload["camera_local_actions"])
        ).long()
        terminal_steps.append(steps)
        terminal_masks.append(payload.get("terminal_mask", steps < PREDICT_SIZE).bool())
        speed_ids.append(payload.get(
            "trajectory_speed_id", torch.full((len(index),), -1)
        ).long())
        group_ids.append(payload.get(
            "sample_group_id", torch.full((len(index), 2), -1)
        ).long())
        nominal_speeds.append(payload.get(
            "nominal_speed_mps", torch.full((len(index),), float("nan"))
        ).float())
        nominal_horizons.append(payload.get(
            "nominal_horizon_m", torch.full((len(index),), float("nan"))
        ).float())
        sources.append({
            "path": str(path),
            "episodes": len(payload["episodes"]),
            "samples": len(payload["sample_index"]),
        })
    metadata = dict(reference)
    metadata["sources"] = sources
    metadata["merged_shards"] = len(paths)
    merged = {
        "metadata": metadata,
        "episodes": episodes,
        "sample_index": torch.cat(indices),
        "camera_point_goal": torch.cat(goals),
        "camera_local_actions": torch.cat(actions),
        "trajectory_speed_id": torch.cat(speed_ids),
        "sample_group_id": torch.cat(group_ids),
        "nominal_speed_mps": torch.cat(nominal_speeds),
        "nominal_horizon_m": torch.cat(nominal_horizons),
        "terminal_step": torch.cat(terminal_steps),
        "terminal_mask": torch.cat(terminal_masks),
    }
    if terminal_stats:
        if len(terminal_stats) != len(payloads):
            raise ValueError("terminal_stats must be present in every shard")
        merged["terminal_stats"] = torch.cat(terminal_stats)
    return merged


def main() -> None:
    args = parse_args()
    dataset = merge_shards(args.input_dir.expanduser().resolve())
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.tmp")
    torch.save(dataset, temporary)
    temporary.replace(output)
    print(
        f"[NavDP Merge] saved={output} shards={dataset['metadata']['merged_shards']} "
        f"episodes={len(dataset['episodes'])} samples={len(dataset['sample_index'])} "
        f"size={output.stat().st_size / 1e9:.2f}GB"
    )


if __name__ == "__main__":
    main()
