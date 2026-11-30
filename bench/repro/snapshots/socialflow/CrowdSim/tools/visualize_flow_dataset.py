# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Visualise a raw rollout buffer (flow dataset) as a per-episode GIF.

Thin CLI wrapper around ``CrowdSim.tools.panel_render``: renders every selected
episode with the unified layout (bird's-eye + RGB + depth + obs + action),
every frame, so you can verify the recorded data against the true world state.

Layout (per frame):
  ┌──────────────────────────────────────────────────────────────┐
  │ [bird's-eye] │ [RGB / depth]  │  [obs bar chart]  │  [action] │
  │  (world)     │                │                   │           │
  ├──────────────┴────────────────┴───────────────────┴───────────┤
  │  Step info: episode / step / goal_dist / ...                  │
  └───────────────────────────────────────────────────────────────┘

The bird's-eye panel is auto-added when the buffer carries a ``world`` field
(written by collect_cbf_buffer.py / collect_ppo_buffer.py).  The occupancy-map
background is auto-loaded from ``meta["map_path"]``; override with --map-path.

Usage
-----
    # Default — render 3 random episodes
    python tools/visualize_flow_dataset.py raw_20260702_130000.pt

    # Specific episodes
    python tools/visualize_flow_dataset.py raw.pt --episodes 0 3 5 --output viz.gif

    # Limit frames per episode
    python tools/visualize_flow_dataset.py raw.pt --max-frames-per-ep 100

    # Skip RGB / depth
    python tools/visualize_flow_dataset.py raw.pt --no-rgb
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from CrowdSim.tools import panel_render  # noqa: E402


# ── CLI ─────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Visualise raw rollout buffer (flow dataset) as a per-episode GIF.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("buffer", type=str,
                   help="Path to raw_*.pt buffer file")
    p.add_argument("--output", "-o", default=None,
                   help="Output .gif path. Default: <buffer>.gif")
    p.add_argument("--episodes", type=int, nargs="*", default=None,
                   help="Episode indices to render (0-based). Default: 3 random episodes")
    p.add_argument("--max-frames-per-ep", type=int, default=200,
                   help="Max frames per episode (0 = all).")
    p.add_argument("--no-rgb", action="store_true",
                   help="Skip RGB panel")
    p.add_argument("--no-depth", action="store_true",
                   help="Skip depth panel")
    p.add_argument("--depth-max-range", type=float, default=5.0,
                   help="Depth colour-map max range (metres)")
    p.add_argument("--fps", type=float, default=10.0,
                   help="Output video FPS")
    # ── Bird's-eye panel (synced world view) ───────────────────────
    p.add_argument("--no-birdseye", action="store_true",
                   help="Skip the bird's-eye panel even if the buffer has world coords.")
    p.add_argument("--map-path", default=None,
                   help="Occupancy-map image for the bird's-eye background "
                        "(default: meta['map_path']).")
    p.add_argument("--map-origin", type=float, nargs=2, default=None,
                   metavar=("OX", "OY"),
                   help="Occupancy-map world origin xy (default: meta['map_origin_xy']).")
    p.add_argument("--map-resolution", type=float, default=None,
                   help="Occupancy-map metres/pixel (default: meta['map_resolution']).")
    p.add_argument("--bird-tile", type=int, default=320,
                   help="Bird's-eye tile size in pixels.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    buffer_path = Path(args.buffer).expanduser().resolve()
    if not buffer_path.exists():
        print(f"ERROR: buffer not found: {buffer_path}")
        sys.exit(1)

    print(f"[Viz] Loading buffer: {buffer_path}")
    data = torch.load(buffer_path, map_location="cpu", weights_only=False)

    # Accept both the full dict schema {"episodes": [...], "meta": {...}}
    # and the raw-list schema (checkpoint shards that store a bare list).
    if isinstance(data, dict):
        episodes = data.get("episodes", data.get("data", []))
        meta = data.get("meta", {})
    else:
        episodes = data
        meta = {}

    if not episodes:
        print("ERROR: no episodes found in buffer")
        sys.exit(1)

    print(f"[Viz] {len(episodes)} episodes, meta: {meta}")
    # Episode selection: user-specified > random 3 > first 3.
    if args.episodes is not None:
        ep_indices = args.episodes
    else:
        rng = random.Random(42)
        k = min(3, len(episodes))
        ep_indices = sorted(rng.sample(range(len(episodes)), k))
    print(f"[Viz] Rendering episodes: {ep_indices}")

    # Output path: default to .gif next to the buffer.
    if args.output:
        output_path = Path(args.output).expanduser().resolve()
    else:
        output_path = buffer_path.with_suffix(".gif")

    # ── Bird's-eye renderer (auto from meta, override via CLI) ─────
    birdseye = None
    if not args.no_birdseye:
        map_path = args.map_path or meta.get("map_path", "")
        origin = (args.map_origin if args.map_origin is not None
                  else meta.get("map_origin_xy", (0.0, 0.0)))
        resolution = (args.map_resolution if args.map_resolution is not None
                      else float(meta.get("map_resolution", 0.05)))
        robot_radius = float(meta.get("robot_radius", 0.3))
        goal_tolerance = float(meta.get("goal_tolerance", 0.75))
        birdseye = panel_render.BirdseyeRenderer(
            map_path=map_path, origin=origin, resolution=resolution,
            tile_px=args.bird_tile, robot_radius=robot_radius,
            goal_tolerance=goal_tolerance,
        )
        if not birdseye.has_map:
            print(f"[Viz] Bird's-eye: map not found at '{map_path}' — "
                  f"panel will show a placeholder. Pass --map-path.")

    opts = panel_render.RenderOpts(
        show_rgb=not args.no_rgb,
        show_depth=not args.no_depth,
        depth_max_range=args.depth_max_range,
        tile_px=args.bird_tile,
        max_frames=args.max_frames_per_ep,
    )

    # Render each selected episode into its own GIF (per-episode, every frame).
    has_bird_field = episodes[0].get("world") is not None
    n_with_bird = 0
    for ep_idx in ep_indices:
        if ep_idx >= len(episodes):
            continue
        ep = episodes[ep_idx]
        if has_bird_field:
            n_with_bird += 1
        frames = panel_render.render_episode_frames(ep, birdseye, opts, ep_idx=ep_idx)
        out = output_path
        if len(ep_indices) > 1:
            out = output_path.with_name(f"{output_path.stem}_ep{ep_idx:04d}.gif")
        panel_render.save_gif(frames, out, args.fps)

    print(f"[Viz] RGB: {'✅' if not args.no_rgb and episodes[0].get('rgb') is not None else '❌'}  "
          f"Depth: {'✅' if not args.no_depth and episodes[0].get('depth') is not None else '❌'}  "
          f"Bird's-eye: {'✅' if birdseye is not None and n_with_bird > 0 else '❌'}")


if __name__ == "__main__":
    main()
