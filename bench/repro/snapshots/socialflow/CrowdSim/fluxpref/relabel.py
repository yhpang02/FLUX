"""Re-score an existing FLUX preference dataset without rerunning simulation."""

from __future__ import annotations

import argparse
import copy
from datetime import datetime
from pathlib import Path
import sys

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from CrowdSim.fluxpref import (
    DEFAULT_CONFIG,
    PREFERENCE_SCHEMA,
    SUPPORTED_PREFERENCE_SCHEMAS,
    V2_REQUIRED_TENSOR_KEYS,
    validate_v2_preference_payload,
)
from CrowdSim.fluxpref.preference_registry import get_preference_labeler
from CrowdSim.utils.config_loader import cfg_path, load_config


def relabel(config: dict, source: Path, output: Path | None = None) -> Path:
    payload = torch.load(source, map_location="cpu", weights_only=False)
    if payload.get("schema") not in SUPPORTED_PREFERENCE_SCHEMAS:
        raise ValueError(f"Unsupported preference schema: {payload.get('schema')!r}")
    if payload.get("schema") == PREFERENCE_SCHEMA:
        validate_v2_preference_payload(payload)
    component_key = (
        "world_score_components"
        if "world_score_components" in payload else "score_components"
    )
    if component_key not in payload:
        raise ValueError("Preference dataset does not contain score_components")

    label_config = config["label"]
    labeler = get_preference_labeler(label_config)
    labeler.validate_label_config(label_config)
    source_teacher_schema = payload.get("teacher_schema")
    source_component_names = payload.get("component_names")
    if labeler.REQUIRES_GEOMETRY_RELABEL:
        required = (
            "world_pedestrian_xy", "world_pedestrian_velocity_xy",
            "visible_pedestrian_mask", "world_robot_candidate_trajectories_xy",
            "camera_local_trajectory_prediction_dt",
        )
        missing = [key for key in required if key not in payload]
        if missing:
            raise ValueError(
                f"{label_config['type']} relabel requires geometry fields: {missing}"
            )
        qualities, components = [], []
        prediction_dt = float(payload["camera_local_trajectory_prediction_dt"])
        for observation in range(len(payload["world_pedestrian_xy"])):
            visible = payload["visible_pedestrian_mask"][observation].bool()
            quality, measured = labeler.score_pedestrian_trajectories(
                payload["world_pedestrian_xy"][observation][visible].numpy(),
                payload["world_pedestrian_velocity_xy"][observation][visible].numpy(),
                payload["world_robot_candidate_trajectories_xy"][observation].numpy(),
                prediction_dt=prediction_dt,
                label_config=label_config,
            )
            qualities.append(quality)
            components.append(measured)
        candidate_quality = np.stack(qualities)
        world_score_components = np.stack(components)
    else:
        candidate_quality, world_score_components = labeler.score_candidates(
            payload[component_key], label_config
        )
    pairs = labeler.build_preference_pairs(
        candidate_quality,
        min_score_margin=float(label_config["min_score_margin"]),
        max_pairs_per_observation=int(label_config["max_pairs_per_observation"]),
        seed=int(config["seed"]),
        world_score_components=world_score_components,
        label_config=label_config,
    )

    payload["candidate_quality"] = torch.from_numpy(candidate_quality)
    payload[component_key] = torch.from_numpy(world_score_components)
    payload["pairs"] = pairs
    payload["teacher_schema"] = labeler.TEACHER_SCHEMA
    payload["component_names"] = list(labeler.COMPONENT_NAMES)
    payload["label_config"] = {
        key: label_config[key]
        for key in labeler.LABEL_CONFIG_KEYS
    }
    stored_config = payload.get("config")
    if isinstance(stored_config, dict):
        payload["config"] = copy.deepcopy(stored_config)
        payload["config"]["label"] = dict(payload["label_config"])
    payload["relabel_source"] = str(source)
    payload["relabel_source_teacher_schema"] = source_teacher_schema
    payload["relabel_source_component_names"] = source_component_names
    original_observations = len(payload["camera_rgb_history"])
    retained = torch.unique(pairs[:, 0].long(), sorted=True)
    if not len(retained):
        raise ValueError("Relabeling produced no valid pedestrian preferences")
    if len(retained) != original_observations:
        mapping = torch.full((original_observations,), -1, dtype=torch.long)
        mapping[retained] = torch.arange(len(retained))
        payload["pairs"] = pairs.clone()
        payload["pairs"][:, 0] = mapping[pairs[:, 0].long()].float()
        for key in V2_REQUIRED_TENSOR_KEYS:
            payload[key] = payload[key][retained]
        payload["relabel_filtered_observations"] = (
            original_observations - len(retained)
        )
        payload["collection_stats"] = {
            "accepted_observations": len(retained),
            "accepted_pairs": len(payload["pairs"]),
        }
    if payload.get("schema") == PREFERENCE_SCHEMA:
        validate_v2_preference_payload(payload)
        labeler.validate_pedestrian_teacher_payload(payload)

    if output is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output = source.with_name(f"{source.stem}_relabel_{stamp}.pt")
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, output)
    print(
        f"[FLUXPREF relabel] observations={candidate_quality.shape[0]:,} "
        f"candidates={candidate_quality.shape[1]:,} "
        f"pairs={len(pairs):,} -> {output}"
    )
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preferences", required=True)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    config = load_config(cfg_path(args.config, PROJECT_ROOT))
    source = cfg_path(args.preferences, PROJECT_ROOT)
    output = cfg_path(args.output, PROJECT_ROOT) if args.output else None
    relabel(config, source, output)


if __name__ == "__main__":
    main()
