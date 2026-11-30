"""Merge append-only FLUX preference checkpoints into one dataset."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from CrowdSim.fluxpref import (
    PREFERENCE_FRAME_CONTRACT,
    PREFERENCE_SCHEMA,
    V2_REQUIRED_TENSOR_KEYS,
    validate_v2_preference_payload,
)
from CrowdSim.fluxpref.online_collect import _atomic_torch_save
from CrowdSim.fluxpref.preference_registry import get_preference_labeler_for_schema
from CrowdSim.utils.config_loader import cfg_path


def checkpoint_paths(directory: Path) -> list[Path]:
    paths = sorted(directory.glob("ckpt_*.pt"))
    if not paths:
        raise FileNotFoundError(f"No ckpt_XXXXXX.pt files found in {directory}")
    expected = [f"ckpt_{index:06d}.pt" for index in range(1, len(paths) + 1)]
    actual = [path.name for path in paths]
    if actual != expected:
        raise ValueError(f"Checkpoint sequence is incomplete: {actual}")
    return paths


def recover(directory: Path, output: Path) -> Path:
    chunks = None
    tensor_keys = None
    pairs = []
    template = None
    observation_offset = 0
    for path in checkpoint_paths(directory):
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if payload.get("schema") != PREFERENCE_SCHEMA:
            raise ValueError(f"Unsupported schema in {path}: {payload.get('schema')!r}")
        validate_v2_preference_payload(payload)
        current_tensor_keys = V2_REQUIRED_TENSOR_KEYS
        if tensor_keys is None:
            tensor_keys = current_tensor_keys
            chunks = {key: [] for key in tensor_keys}
        elif current_tensor_keys != tensor_keys:
            raise ValueError(
                f"Preference collection schema differs in {path}"
            )
        if template is not None:
            for key in (
                "teacher_schema",
                "component_names",
                "label_config",
            ):
                if payload.get(key) != template.get(key):
                    raise ValueError(
                        f"Preference shard metadata {key!r} differs in {path}"
                    )
        count = len(payload["camera_rgb_history"])
        if any(len(payload[key]) != count for key in tensor_keys):
            raise ValueError(f"Inconsistent observation count in {path}")
        for key in tensor_keys:
            chunks[key].append(payload[key])
        shard_pairs = payload["pairs"].clone()
        if len(shard_pairs):
            shard_pairs[:, 0] += observation_offset
            pairs.append(shard_pairs)
        observation_offset += count
        template = payload
        print(
            f"[FLUXPREF recover] {path.name}: observations={count:,} "
            f"total={observation_offset:,}"
        )

    if chunks is None or tensor_keys is None or template is None:
        raise RuntimeError("No preference checkpoints were loaded")
    result = {
        key: torch.cat(values, dim=0)
        for key, values in chunks.items()
    }
    result.update({
        "schema": PREFERENCE_SCHEMA,
        "frame_contract": dict(PREFERENCE_FRAME_CONTRACT),
        "camera_local_trajectory_prediction_dt": template[
            "camera_local_trajectory_prediction_dt"
        ],
        "pairs": torch.cat(pairs, dim=0) if pairs else torch.empty((0, 5)),
        "component_names": template["component_names"],
        "label_config": template["label_config"],
        "config": template["config"],
        "recovered_from": [str(path.resolve()) for path in checkpoint_paths(directory)],
    })
    if template.get("teacher_schema") is not None:
        result["teacher_schema"] = template["teacher_schema"]
    result["collection_stats"] = {
        "accepted_observations": observation_offset,
        "accepted_pairs": len(result["pairs"]),
    }
    if template.get("collection_runtime_stats") is not None:
        result["collection_runtime_stats"] = template["collection_runtime_stats"]
    validate_v2_preference_payload(result)
    if result.get("teacher_schema") is not None:
        get_preference_labeler_for_schema(
            result["teacher_schema"]
        ).validate_pedestrian_teacher_payload(result)
    _atomic_torch_save(result, output)
    print(
        f"[FLUXPREF recover] saved observations={observation_offset:,} "
        f"pairs={len(result['pairs']):,} -> {output}"
    )
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    recover(
        cfg_path(args.checkpoint_dir, PROJECT_ROOT),
        cfg_path(args.output, PROJECT_ROOT),
    )


if __name__ == "__main__":
    main()
