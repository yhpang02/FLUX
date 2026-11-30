"""Preview smooth offline expert prefixes with large initial heading errors."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from CrowdSim.navdp.collect_offline_dataset import _make_planner  # noqa: E402
from CrowdSim.navdp.offline_path_planner import (  # noqa: E402
    maximum_path_turn,
    polyline_length,
    resample_polyline,
)
from CrowdSim.utils.config_loader import load_config  # noqa: E402
from CrowdSim.utils.map_metadata import load_occupancy_map_metadata  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", default="CrowdSim/config/collect/navdp_offline_camera.yaml"
    )
    parser.add_argument(
        "--output", default="output/offline_initial_heading_turn_preview.png"
    )
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--join-distance", type=float, default=3.0)
    parser.add_argument(
        "--heading-offsets", type=float, nargs="+",
        default=(-90.0, -60.0, -45.0, 0.0, 45.0, 60.0, 90.0),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config_path = (PROJECT_ROOT / args.config).resolve()
    config = load_config(config_path)
    scene = load_config(PROJECT_ROOT / "CrowdSim/config/scenes" / f"{config['scene']}.yaml")
    map_meta = load_occupancy_map_metadata((PROJECT_ROOT / scene["scene_map"]).resolve())
    planner = _make_planner(map_meta, config["planner"], seed=args.seed, static_people=[])

    route = None
    aligned_paths = None
    for _ in range(200):
        start, goal = planner.sample_start_goal()
        candidates = planner.plan_modes(start, goal, modes=1)
        if candidates and len(candidates[0].xy) > 30:
            candidate_route = candidates[0].xy
            candidate_yaw = float(np.arctan2(*(candidate_route[2] - candidate_route[0])[::-1]))
            paths = [
                planner.align_initial_heading(
                    candidate_route, candidate_yaw + math.radians(offset)
                )
                for offset in args.heading_offsets
            ]
            if sum(path is not None for path in paths) >= max(3, len(paths) - 2):
                route, aligned_paths = candidate_route, paths
                break
    if route is None:
        raise RuntimeError("could not sample a suitable route")

    base_yaw = float(np.arctan2(*(route[2] - route[0])[::-1]))
    background = np.asarray(Image.open(map_meta.image_path).convert("L"))
    figure, axis = plt.subplots(figsize=(10, 13))
    axis.imshow(background, cmap="gray", origin="upper")
    colors = plt.get_cmap("turbo")(np.linspace(0.05, 0.95, len(args.heading_offsets)))
    summary = []
    for offset_deg, color, path in zip(args.heading_offsets, colors, aligned_paths):
        initial_yaw = base_yaw + math.radians(offset_deg)
        if path is None:
            summary.append((offset_deg, False, float("nan"), float("nan")))
            continue
        pixels = np.stack([planner.world_to_pixel(point)[::-1] for point in path])
        safe = planner._path_is_safe(path)
        turn_deg = math.degrees(maximum_path_turn(path))
        axis.plot(pixels[:, 0], pixels[:, 1], color=color, linewidth=2.2,
                  label=f"{offset_deg:+.0f}°  safe={safe}  maxΔ={turn_deg:.1f}°")
        start_px = pixels[0]
        arrow_length = 28
        axis.arrow(start_px[0], start_px[1], arrow_length * math.cos(initial_yaw),
                   -arrow_length * math.sin(initial_yaw), color=color, width=1.2,
                   head_width=8, length_includes_head=True)
        summary.append((offset_deg, safe, turn_deg, polyline_length(path)))
    start_px = planner.world_to_pixel(route[0])[::-1]
    goal_px = planner.world_to_pixel(route[-1])[::-1]
    axis.scatter(*start_px, s=100, c="cyan", edgecolors="black", label="start")
    axis.scatter(*goal_px, s=140, c="lime", marker="*", edgecolors="black", label="goal")
    axis.set_title("Offline initial-heading alignment prefixes (arrows show initial yaw)")
    axis.set_axis_off()
    axis.legend(loc="upper right", fontsize=8, framealpha=.9)
    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(output, dpi=180)
    print(f"saved {output}")
    for offset, safe, turn, length in summary:
        print(f"offset={offset:+.0f}deg safe={safe} max_turn={turn:.2f}deg length={length:.2f}m")


if __name__ == "__main__":
    main()
