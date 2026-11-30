# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""Interactively inspect recorded CrowdSim episodes and sensor quality.

The upper pane reuses :mod:`CrowdSim.tools.panel_render`.  The lower pane
shows episode-level control, proximity, and sensor-health curves so suspicious
frames can be found without rendering a complete GIF.

Keyboard
--------
Left/Right: previous/next step.  Up/Down: previous/next episode.
PageUp/PageDown: jump 10 episodes.  Home/End: first/last step.
R: random episode.  Q or Escape: quit.
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
import random
import sys
from typing import Any

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from CrowdSim.tools import panel_render  # noqa: E402
from CrowdSim.utils.map_metadata import load_occupancy_map_metadata  # noqa: E402


DEFAULT_MAP_YAML = PROJECT_ROOT / "CrowdSim/maps/newmap.yaml"


def load_raw_buffer(path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(payload, dict):
        episodes = payload.get("episodes", payload.get("data"))
        metadata = payload.get("meta", {})
    elif isinstance(payload, (list, tuple)):
        episodes, metadata = payload, {}
    else:
        raise ValueError(f"Unsupported raw buffer payload: {type(payload).__name__}")
    if not isinstance(episodes, (list, tuple)) or not episodes:
        raise ValueError("Raw buffer contains no episodes")
    return list(episodes), dict(metadata)


def _numpy(value: Any) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


@dataclass
class EpisodeDiagnostics:
    length: int
    goal_distance: np.ndarray
    command_linear: np.ndarray
    command_angular: np.ndarray
    measured_linear: np.ndarray
    measured_angular: np.ndarray
    minimum_neighbor_distance: np.ndarray
    rgb_black_fraction: np.ndarray
    depth_zero_fraction: np.ndarray
    depth_nonfinite_fraction: np.ndarray


def episode_diagnostics(
    episode: dict[str, Any], neighbor_radius: float
) -> EpisodeDiagnostics:
    obs = _numpy(episode["obs"]).astype(np.float32, copy=False)
    action = _numpy(episode["action"]).astype(np.float32, copy=False)
    if obs.ndim != 2 or action.ndim != 2 or action.shape[1] != 2:
        raise ValueError(
            f"Expected obs [T,D] and action [T,2], got {obs.shape}, {action.shape}"
        )
    length = len(obs)
    if len(action) != length:
        raise ValueError(f"obs/action length mismatch: {length} != {len(action)}")

    minimum_neighbor = np.full(length, np.nan, dtype=np.float32)
    neighbors = episode.get("neighbors")
    mask = episode.get("neighbor_mask")
    if neighbors is not None and mask is not None:
        neighbors_np = _numpy(neighbors)
        mask_np = _numpy(mask).astype(bool, copy=False)
        if neighbors_np.shape[:2] != mask_np.shape or len(neighbors_np) != length:
            raise ValueError("neighbors/neighbor_mask shape mismatch")
        distances = neighbors_np[..., 0].astype(np.float32) * neighbor_radius
        distances = np.where(mask_np, distances, np.inf)
        minimum_neighbor = distances.min(axis=1)
        minimum_neighbor[~np.isfinite(minimum_neighbor)] = np.nan

    rgb_black = np.full(length, np.nan, dtype=np.float32)
    rgb = episode.get("rgb")
    if rgb is not None:
        rgb_np = _numpy(rgb)
        if len(rgb_np) != length:
            raise ValueError("rgb length does not match obs")
        if rgb_np.ndim != 4:
            raise ValueError(f"Expected RGB [T,3,H,W] or [T,H,W,3], got {rgb_np.shape}")
        channel_axis = 1 if rgb_np.shape[1] == 3 else -1
        rgb_black = np.all(rgb_np <= 3, axis=channel_axis).mean(
            axis=tuple(range(1, 3)), dtype=np.float64
        ).astype(np.float32)

    depth_zero = np.full(length, np.nan, dtype=np.float32)
    depth_nonfinite = np.full(length, np.nan, dtype=np.float32)
    depth = episode.get("depth")
    if depth is not None:
        depth_np = _numpy(depth).astype(np.float32, copy=False)
        if len(depth_np) != length:
            raise ValueError("depth length does not match obs")
        flat = depth_np.reshape(length, -1)
        depth_zero = (flat <= 1.0e-6).mean(axis=1).astype(np.float32)
        depth_nonfinite = (~np.isfinite(flat)).mean(axis=1).astype(np.float32)

    zeros = np.zeros(length, dtype=np.float32)
    return EpisodeDiagnostics(
        length=length,
        goal_distance=obs[:, 0] if obs.shape[1] > 0 else zeros,
        command_linear=action[:, 0],
        command_angular=action[:, 1],
        measured_linear=obs[:, 3] if obs.shape[1] > 3 else zeros,
        measured_angular=obs[:, 4] if obs.shape[1] > 4 else zeros,
        minimum_neighbor_distance=minimum_neighbor,
        rgb_black_fraction=rgb_black,
        depth_zero_fraction=depth_zero,
        depth_nonfinite_fraction=depth_nonfinite,
    )


class RawBufferBrowser:
    _FRAME_CACHE_SIZE = 32
    _PREFETCH_RADIUS = 2

    def __init__(
        self,
        episodes: list[dict[str, Any]],
        metadata: dict[str, Any],
        birdseye: panel_render.BirdseyeRenderer | None,
        opts: panel_render.RenderOpts,
        initial_episode: int,
    ) -> None:
        import matplotlib.pyplot as plt

        self.plt = plt
        self.episodes = episodes
        self.metadata = metadata
        self.birdseye = birdseye
        self.opts = opts
        self.episode_index = min(max(initial_episode, 0), len(episodes) - 1)
        self.step_index = 0
        self._diagnostics: EpisodeDiagnostics | None = None
        self._frame_cache: OrderedDict[tuple[int, int], np.ndarray] = OrderedDict()
        self._panel_image = None
        self._motion_cursor = None
        self._quality_cursor = None
        self._prefetch_timer = None

        self.figure = plt.figure(figsize=(18, 11))
        grid = self.figure.add_gridspec(3, 1, height_ratios=(7.0, 1.5, 1.5))
        self.panel_axis = self.figure.add_subplot(grid[0])
        self.motion_axis = self.figure.add_subplot(grid[1])
        self.quality_axis = self.figure.add_subplot(grid[2], sharex=self.motion_axis)
        self.figure.canvas.mpl_connect("key_press_event", self._on_key)
        self._load_episode()

    def _load_episode(self) -> None:
        neighbor_radius = float(self.metadata.get("neighbor_radius", 4.0))
        self._diagnostics = episode_diagnostics(
            self.episodes[self.episode_index], neighbor_radius
        )
        self.step_index = min(self.step_index, self._diagnostics.length - 1)
        self._draw_episode()

    def _cached_frame(self, step_index: int) -> np.ndarray:
        key = (self.episode_index, step_index)
        cached = self._frame_cache.get(key)
        if cached is not None:
            self._frame_cache.move_to_end(key)
            return cached

        frame = panel_render.render_episode_frames(
            self.episodes[self.episode_index],
            self.birdseye,
            self.opts,
            ep_idx=self.episode_index,
            frame_indices=[step_index],
        )[0]
        self._store_frame(key, frame)
        return frame

    def _store_frame(self, key: tuple[int, int], frame: np.ndarray) -> None:
        self._frame_cache[key] = frame
        self._frame_cache.move_to_end(key)
        while len(self._frame_cache) > self._FRAME_CACHE_SIZE:
            self._frame_cache.popitem(last=False)

    def _prefetch_nearby_frames(self) -> None:
        diagnostics = self._diagnostics
        assert diagnostics is not None
        first = max(0, self.step_index - self._PREFETCH_RADIUS)
        last = min(diagnostics.length, self.step_index + self._PREFETCH_RADIUS + 1)
        missing = [
            index
            for index in range(first, last)
            if (self.episode_index, index) not in self._frame_cache
        ]
        if not missing:
            return
        frames = panel_render.render_episode_frames(
            self.episodes[self.episode_index],
            self.birdseye,
            self.opts,
            ep_idx=self.episode_index,
            frame_indices=missing,
        )
        for index, frame in zip(missing, frames, strict=True):
            self._store_frame((self.episode_index, index), frame)

    def _draw_episode(self) -> None:
        diagnostics = self._diagnostics
        assert diagnostics is not None
        frame = self._cached_frame(self.step_index)

        self.panel_axis.clear()
        self._panel_image = self.panel_axis.imshow(frame)
        self.panel_axis.axis("off")

        self.motion_axis.clear()
        steps = np.arange(diagnostics.length)
        self.motion_axis.plot(steps, diagnostics.command_linear, label="command v", lw=1.2)
        self.motion_axis.plot(steps, diagnostics.measured_linear, label="measured v", lw=1.0)
        self.motion_axis.plot(steps, diagnostics.command_angular, label="command w", lw=1.2)
        self.motion_axis.plot(steps, diagnostics.measured_angular, label="measured w", lw=1.0)
        self.motion_axis.plot(steps, diagnostics.goal_distance, label="goal distance", lw=1.0, alpha=0.7)
        self.motion_axis.legend(loc="upper right", ncol=5, fontsize=8)
        self.motion_axis.set_ylabel("motion / goal")
        self.motion_axis.grid(alpha=0.2)

        self.quality_axis.clear()
        self.quality_axis.plot(steps, diagnostics.minimum_neighbor_distance, label="min neighbor (m)")
        self.quality_axis.plot(steps, diagnostics.rgb_black_fraction, label="RGB black fraction")
        self.quality_axis.plot(steps, diagnostics.depth_zero_fraction, label="depth zero fraction")
        self.quality_axis.plot(steps, diagnostics.depth_nonfinite_fraction, label="depth nonfinite fraction")
        self.quality_axis.legend(loc="upper right", ncol=4, fontsize=8)
        self.quality_axis.set_ylabel("quality")
        self.quality_axis.set_xlabel("step")
        self.quality_axis.grid(alpha=0.2)

        self._motion_cursor = self.motion_axis.axvline(
            self.step_index, color="red", lw=1.2, alpha=0.8
        )
        self._quality_cursor = self.quality_axis.axvline(
            self.step_index, color="red", lw=1.2, alpha=0.8
        )

        self.figure.tight_layout(rect=(0, 0, 1, 0.94))
        self._update_step_artists(frame=frame)
        self._schedule_prefetch()

    def _update_step_artists(self, frame: np.ndarray | None = None) -> None:
        diagnostics = self._diagnostics
        assert diagnostics is not None
        if frame is None:
            frame = self._cached_frame(self.step_index)
        assert self._panel_image is not None
        assert self._motion_cursor is not None
        assert self._quality_cursor is not None
        self._panel_image.set_data(frame)
        cursor_x = [self.step_index, self.step_index]
        self._motion_cursor.set_xdata(cursor_x)
        self._quality_cursor.set_xdata(cursor_x)

        values = (
            f"min_neighbor={diagnostics.minimum_neighbor_distance[self.step_index]:.2f}m  "
            f"rgb_black={diagnostics.rgb_black_fraction[self.step_index]:.3f}  "
            f"depth_zero={diagnostics.depth_zero_fraction[self.step_index]:.3f}  "
            f"depth_bad={diagnostics.depth_nonfinite_fraction[self.step_index]:.3f}"
        )
        self.figure.suptitle(
            f"Episode {self.episode_index + 1}/{len(self.episodes)}  "
            f"step {self.step_index + 1}/{diagnostics.length}  |  {values}\n"
            "←/→ step   ↑/↓ episode   PgUp/PgDn ±10 episodes   "
            "Home/End boundary   R random   Q quit",
            fontsize=11,
        )
        self.figure.canvas.draw_idle()

    def _schedule_prefetch(self) -> None:
        # Let draw_idle() paint the requested frame before doing more CPU work.
        # Restarting the single-shot timer also coalesces rapid key repeats, so
        # browsing never queues a long chain of obsolete prefetch requests.
        if self._prefetch_timer is not None:
            self._prefetch_timer.stop()
        timer = self.figure.canvas.new_timer(interval=1)
        timer.single_shot = True

        def prefetch() -> None:
            self._prefetch_timer = None
            self._prefetch_nearby_frames()

        timer.add_callback(prefetch)
        self._prefetch_timer = timer
        timer.start()

    def _on_key(self, event) -> None:
        diagnostics = self._diagnostics
        assert diagnostics is not None
        key = event.key
        reload_episode = False
        if key == "left":
            self.step_index = max(0, self.step_index - 1)
        elif key == "right":
            self.step_index = min(diagnostics.length - 1, self.step_index + 1)
        elif key == "home":
            self.step_index = 0
        elif key == "end":
            self.step_index = diagnostics.length - 1
        elif key in ("up", "down", "pageup", "pagedown", "r"):
            if key == "up":
                delta = -1
            elif key == "down":
                delta = 1
            elif key == "pageup":
                delta = -10
            elif key == "pagedown":
                delta = 10
            else:
                self.episode_index = random.randrange(len(self.episodes))
                delta = 0
            self.episode_index = min(
                max(self.episode_index + delta, 0), len(self.episodes) - 1
            )
            self.step_index = 0
            reload_episode = True
        elif key in ("q", "escape"):
            self.plt.close(self.figure)
            return
        else:
            return
        if reload_episode:
            self._load_episode()
        else:
            self._update_step_artists()
            self._schedule_prefetch()

    def show(self) -> None:
        self.plt.show()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Interactively inspect a raw CrowdSim rollout buffer.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("buffer", type=Path)
    parser.add_argument("--episode", type=int, default=0, help="Initial zero-based episode")
    parser.add_argument("--no-rgb", action="store_true")
    parser.add_argument("--no-depth", action="store_true")
    parser.add_argument("--no-birdseye", action="store_true")
    parser.add_argument(
        "--map-yaml",
        type=Path,
        default=DEFAULT_MAP_YAML,
        help="Fallback occupancy-map YAML used when raw metadata has no map",
    )
    parser.add_argument("--map-path", type=Path, default=None)
    parser.add_argument("--map-origin", type=float, nargs=2, default=None)
    parser.add_argument("--map-resolution", type=float, default=None)
    parser.add_argument("--tile-px", type=int, default=420)
    parser.add_argument("--depth-max-range", type=float, default=None)
    parser.add_argument(
        "--neighbor-radius", type=float, default=None,
        help="Metres represented by normalized neighbor distance 1.0",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    path = args.buffer.expanduser().resolve()
    print(f"[Browse] Loading {path}")
    episodes, metadata = load_raw_buffer(path)
    if args.neighbor_radius is not None:
        if args.neighbor_radius <= 0.0:
            raise ValueError("--neighbor-radius must be positive")
        metadata["neighbor_radius"] = args.neighbor_radius
    total_steps = sum(len(episode["obs"]) for episode in episodes)
    print(f"[Browse] episodes={len(episodes):,} steps={total_steps:,}")

    depth_max_range = float(
        args.depth_max_range
        if args.depth_max_range is not None
        else metadata.get("depth_max_range", 5.0)
    )
    birdseye = None
    if not args.no_birdseye:
        map_yaml = args.map_yaml.expanduser()
        if not map_yaml.is_absolute():
            map_yaml = PROJECT_ROOT / map_yaml
        default_map = load_occupancy_map_metadata(map_yaml)
        map_path = (
            args.map_path
            or metadata.get("map_path")
            or default_map.image_path
        )
        map_origin = (
            args.map_origin
            or metadata.get("map_origin_xy")
            or default_map.origin_xy
        )
        map_resolution = float(
            args.map_resolution
            if args.map_resolution is not None
            else metadata.get("map_resolution", default_map.resolution)
        )
        birdseye = panel_render.BirdseyeRenderer(
            map_path=map_path,
            origin=map_origin,
            resolution=map_resolution,
            tile_px=args.tile_px,
            robot_radius=float(metadata.get("robot_radius", 0.3)),
            goal_tolerance=float(metadata.get("goal_tolerance", 0.75)),
        )
        if not birdseye.has_map:
            print(f"[Browse] map not found: {map_path!s}; using placeholder")

    opts = panel_render.RenderOpts(
        show_rgb=not args.no_rgb,
        show_depth=not args.no_depth,
        depth_max_range=depth_max_range,
        tile_px=args.tile_px,
    )
    RawBufferBrowser(
        episodes, metadata, birdseye, opts, args.episode
    ).show()


if __name__ == "__main__":
    main()
