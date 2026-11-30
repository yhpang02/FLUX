"""Rebuild a plan manifest from dynamic or static NPZ plan checkpoints."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import numpy as np

from CrowdSim.utils.config_loader import cfg_path, load_config

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan-dir", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--scene-map", required=True)
    parser.add_argument("--scene-usd", required=True)
    parser.add_argument("--expected", type=int, default=500)
    parser.add_argument("--camera-speed-mps", type=float, required=True)
    parser.add_argument("--waypoint-spacing-m", type=float, required=True)
    parser.add_argument("--planning-waypoint-spacing-m", type=float, required=True)
    parser.add_argument("--source-hz", type=float, required=True)
    args = parser.parse_args()
    plan_dir = Path(args.plan_dir).resolve()
    entries = []
    static_layouts = {}
    pattern = re.compile(r"(?:dynamic|planned)_pair_(\d+)_mode_(\d+)\.npz$")
    plan_paths = list(plan_dir.glob("dynamic_pair_*_mode_*.npz"))
    plan_paths.extend(plan_dir.glob("planned_pair_*_mode_*.npz"))
    for npz_path in sorted(plan_paths):
        match = pattern.match(npz_path.name)
        if match is None:
            continue
        pair_id, mode_id = map(int, match.groups())
        data = np.load(npz_path)
        robot = np.asarray(data["robot_xy"], dtype=np.float32)
        metrics_path = npz_path.with_suffix(".json")
        metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
        entries.append({
            "mode_id": mode_id,
            "pair_id": pair_id,
            "frames": int(len(robot)),
            "arc_length_m": float(np.linalg.norm(np.diff(robot, axis=0), axis=1).sum()),
            "minimum_clearance_m": float(metrics.get("minimum_static_surface_gap_m", 0.0)),
            "used_cubic_spline": False,
            "start_xy": robot[0].tolist(),
            "goal_xy": robot[-1].tolist(),
            "rendered_endpoint_xy": robot[-1].tolist(),
        })
        if "static_people_xy" in data:
            layout_id = int(data["layout_id"])
            people_xy = np.asarray(data["static_people_xy"], dtype=np.float32)
            people_yaw = np.asarray(data["static_people_yaw"], dtype=np.float32)
            people_radius = np.asarray(
                data["static_people_radius_m"], dtype=np.float32
            )
            layout = static_layouts.setdefault(layout_id, {
                "layout_id": layout_id, "pair_ids": set(), "people": [
                    {
                        "xy": xy.tolist(), "yaw": float(yaw),
                        "radius_m": float(radius),
                    }
                    for xy, yaw, radius in zip(
                        people_xy, people_yaw, people_radius
                    )
                ],
            })
            layout["pair_ids"].add(pair_id)
    if len({entry["pair_id"] for entry in entries}) < args.expected:
        raise RuntimeError(
            f"only {len(entries)} plan files found, expected {args.expected}"
        )
    config = load_config(cfg_path(args.config, PROJECT_ROOT))
    camera = dict(config.get("camera", {}))
    dynamic_people = dict(config.get("dynamic_people", {}))
    seed = int(config.get("collection", {}).get("seed", 42))
    serialized_layouts = []
    for layout_id in sorted(static_layouts):
        layout = static_layouts[layout_id]
        serialized_layouts.append({
            **layout, "pair_ids": sorted(layout["pair_ids"]),
        })
    manifest = {
        "schema": "crowdsim_dynamic_plan_manifest_v1",
        "seed": seed,
        "scene": plan_dir.parent.name,
        "scene_usd": str(Path(args.scene_usd).resolve()),
        "scene_map": str(Path(args.scene_map).resolve()),
        "camera": camera,
        "dynamic_people": dynamic_people,
        "camera_speed_mps": float(args.camera_speed_mps),
        "waypoint_spacing_m": float(args.waypoint_spacing_m),
        "planning_waypoint_spacing_m": float(args.planning_waypoint_spacing_m),
        "source_hz": float(args.source_hz),
        "static_people_layouts": serialized_layouts,
        "paths": sorted(entries, key=lambda item: (item["pair_id"], item["mode_id"])),
    }
    (plan_dir / "expert_paths_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(plan_dir / "expert_paths_manifest.json")


if __name__ == "__main__":
    main()
