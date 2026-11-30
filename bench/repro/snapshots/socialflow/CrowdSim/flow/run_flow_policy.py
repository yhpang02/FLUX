"""Flow Policy (CFM) deployment — load checkpoint, real-time inference, GIF export.

Rendering is aligned with tools/render_navigation_fast.py:
  - PIL/ImageDraw (not matplotlib) for all drawing
  - Same 20-colour agent palette as render_navigation_fast.py
  - Real occupancy-map background (MapCanvas) when --map-path is given
  - CFM candidate trajectories drawn as fan-out polylines, with per-waypoint
    dots and an arrowhead on the selected trajectory

Usage
-----
    python CrowdSim/flow/run_flow_policy.py \\
        --flow-ckpt  output/flow_policy/latest/ckpt/flow_latest.pt \\
        --num-envs   4  --headless \\
        --steps      600 \\
        --map-path   output/crowdsim_navigation/map.png \\
        --gif-out    output/flow_deploy/run.gif
"""

from __future__ import annotations

import argparse
import colorsys
import math
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from protomotions.utils.simulator_imports import import_simulator_before_torch  # noqa: E402

AppLauncher = import_simulator_before_torch("isaaclab")

import torch  # noqa: E402

from CrowdSim.flow.flow_policy import (  # noqa: E402
    FlowTrajectoryPolicy,
    apply_flow_checkpoint_to_config,
    integrate_normalized_actions_midpoint_numpy,
)
from CrowdSim.utils.config_loader import cfg_path as _cfg_path, load_config  # noqa: E402
from CrowdSim.world.builder import build_env  # noqa: E402

_INFERENCE_WARMUP_STEPS = 10


def cfg_path(p: str) -> Path:
    return _cfg_path(p, PROJECT_ROOT)


def _flow_act_with_latency(
    flow: FlowTrajectoryPolicy,
    robot_obs: torch.Tensor,
    robot_depth,
    robot_rgb,
    robot_map,
    robot_neighbors,
    neighbor_mask,
):
    """Run CFM inference and measure synchronized end-to-end latency."""
    if flow.map_enabled:
        if robot_map is None:
            raise ValueError("CFM checkpoint requires map input, but CrowdSim returned none")
        robot_obs = torch.cat((robot_obs, robot_map.flatten(start_dim=1)), dim=1)
    if robot_obs.is_cuda:
        torch.cuda.synchronize(robot_obs.device)
    start = time.perf_counter()
    result = flow.act(
        robot_obs, robot_depth, robot_rgb, robot_neighbors, neighbor_mask
    )
    if robot_obs.is_cuda:
        torch.cuda.synchronize(robot_obs.device)
    return result, (time.perf_counter() - start) * 1000.0


def _latency_summary(latencies_ms: list[float]) -> dict[str, float | int | None]:
    steady = latencies_ms[_INFERENCE_WARMUP_STEPS:]
    if not steady:
        steady = latencies_ms
    if not steady:
        return {
            "mean_ms": None, "median_ms": None, "p95_ms": None,
            "num_measured": 0, "warmup_excluded": 0,
        }
    values = np.asarray(steady, dtype=np.float64)
    return {
        "mean_ms": float(values.mean()),
        "median_ms": float(np.median(values)),
        "p95_ms": float(np.percentile(values, 95)),
        "num_measured": int(values.size),
        "warmup_excluded": min(_INFERENCE_WARMUP_STEPS, len(latencies_ms)),
    }


# ─────────────────────────────────────────────────────────────────
# Colour palette — identical to render_navigation_fast.py
# ─────────────────────────────────────────────────────────────────

BLACK = (0, 0, 0, 230)
WHITE = (255, 255, 255, 235)

def _agent_color(agent_id: int) -> tuple[int, int, int]:
    palette = [
        (230, 40,  40), (40, 160, 230), (40, 210,  80), (230, 180,  30),
        (170, 50, 210), (230, 80, 170), (30, 200, 190), (210, 130,  40),
        (70, 130, 230), (190, 210,  30), (210, 60, 130), (50, 210, 150),
        (230, 100, 70), (80, 180, 230), (160, 210,  50), (230,  60, 100),
        (60, 160, 210), (220, 140, 220), (100, 210, 120), (220, 200,  50),
    ]
    return palette[agent_id % len(palette)]


# ─────────────────────────────────────────────────────────────────
# Map canvas — identical interface to render_navigation_fast.py
# ─────────────────────────────────────────────────────────────────

@dataclass
class MapCanvas:
    static_image: Image.Image
    full_size: tuple[int, int]
    crop_box: tuple[int, int, int, int]
    resolution: float
    origin_xy: tuple[float, float]

    @property
    def size(self) -> tuple[int, int]:
        return self.static_image.size


def _centered_crop_box(w: int, h: int, crop_size: int) -> tuple[int, int, int, int]:
    if crop_size <= 0:
        return 0, 0, w, h
    cw, ch = min(w, crop_size), min(h, crop_size)
    left = max(0, (w - cw) // 2)
    top  = max(0, (h - ch) // 2)
    return left, top, left + cw, top + ch


def world_to_pixel(
    xy: tuple[float, float] | np.ndarray,
    full_w: int, full_h: int,
    resolution: float,
    origin_xy: tuple[float, float],
    crop_box: tuple[int, int, int, int],
) -> tuple[int, int]:
    ox, oy = origin_xy
    cl, ct, _, _ = crop_box
    px = int(round((float(xy[0]) - ox) / resolution))
    py = int(round((full_h - 1) - (float(xy[1]) - oy) / resolution))
    return px - cl, py - ct


def make_canvas(
    map_path: str | None,
    resolution: float,
    origin_xy: tuple[float, float],
    crop_center_pixels: int,
    world_extent: float,
) -> MapCanvas:
    """Build a MapCanvas from a PNG file or synthesise a blank one.

    When no map file is provided the canvas is auto-sized to cover
    ±world_extent metres and the origin is set so that world (0, 0)
    lands at the centre pixel.
    """
    if map_path and Path(map_path).exists():
        from PIL import ImageOps
        img = Image.open(map_path).convert("L")
        img = ImageOps.autocontrast(img).convert("RGB")
        # keep caller-supplied origin_xy
    else:
        # Auto-size: 2*world_extent wide, centred on world (0,0).
        # origin_xy is the world coordinate of the BOTTOM-LEFT pixel, so
        # set it to (-world_extent, -world_extent) to centre the map.
        side_px   = max(128, int(round(2 * world_extent / resolution)))
        origin_xy = (-world_extent, -world_extent)     # override CLI default
        img = Image.new("RGB", (side_px, side_px), color=(25, 25, 35))
        d   = ImageDraw.Draw(img)
        cx, cy = side_px // 2, side_px // 2
        # light grid lines every 10 m
        step_px = max(1, int(10.0 / resolution))
        for off in range(-side_px, side_px, step_px):
            d.line([(cx + off, 0), (cx + off, side_px)], fill=(40, 40, 55), width=1)
            d.line([(0, cy + off), (side_px, cy + off)], fill=(40, 40, 55), width=1)
        # origin cross
        d.line([(cx - 15, cy), (cx + 15, cy)], fill=(70, 70, 90), width=2)
        d.line([(cx, cy - 15), (cx, cy + 15)], fill=(70, 70, 90), width=2)

    w, h = img.size
    crop_box = _centered_crop_box(w, h, crop_center_pixels)
    return MapCanvas(
        static_image=img.crop(crop_box).convert("RGB"),
        full_size=(w, h),
        crop_box=crop_box,
        resolution=resolution,
        origin_xy=origin_xy,
    )


# ─────────────────────────────────────────────────────────────────
# Drawing primitives — matching render_navigation_fast.py
# ─────────────────────────────────────────────────────────────────

def _draw_circle(draw, center, radius, fill, outline=BLACK):
    x, y = center
    draw.ellipse((x - radius, y - radius, x + radius, y + radius),
                 fill=fill, outline=outline, width=2)


def _draw_square(draw, center, radius, fill, outline=BLACK):
    x, y = center
    draw.rectangle((x - radius, y - radius, x + radius, y + radius),
                   fill=fill, outline=outline, width=2)


def _draw_goal_marker(draw, center, radius, fill):
    x, y = center
    pts = [
        (x + int(math.cos(math.pi * 0.5 * i) * radius),
         y + int(math.sin(math.pi * 0.5 * i) * radius))
        for i in range(4)
    ]
    draw.polygon(pts, fill=fill, outline=BLACK)


def _draw_arrowhead(
    draw,
    p_from: tuple[int, int],
    p_to: tuple[int, int],
    color: tuple,
    size: int = 7,
) -> None:
    dx = p_to[0] - p_from[0]
    dy = p_to[1] - p_from[1]
    length = math.hypot(dx, dy)
    if length < 1e-3:
        return
    ux, uy = dx / length, dy / length
    px, py = -uy, ux
    tip = p_to
    left  = (int(tip[0] - ux * size + px * size * 0.45),
             int(tip[1] - uy * size + py * size * 0.45))
    right = (int(tip[0] - ux * size - px * size * 0.45),
             int(tip[1] - uy * size - py * size * 0.45))
    draw.polygon([tip, left, right], fill=color)


def _load_font() -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype("DejaVuSans.ttf", 14)
    except OSError:
        return ImageFont.load_default()


# ─────────────────────────────────────────────────────────────────
# CFM trajectory drawing — the key new primitive
# ─────────────────────────────────────────────────────────────────

def _hsv_rotate(rgb: tuple[int, int, int], hue_shift: float) -> tuple[int, int, int]:
    """Rotate the hue of an RGB colour by *hue_shift* (0..1 = full circle)."""
    r, g, b = rgb[0] / 255.0, rgb[1] / 255.0, rgb[2] / 255.0
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    h = (h + hue_shift) % 1.0
    s = min(1.0, s * 0.85 + 0.15)   # keep saturation high so colours stay vivid
    v = min(1.0, v * 0.80 + 0.20)   # lift dark colours so they show on the map
    rr, gg, bb = colorsys.hsv_to_rgb(h, s, v)
    return int(rr * 255), int(gg * 255), int(bb * 255)


def _draw_flow_trajectories(
    draw: ImageDraw.ImageDraw,
    trajs_world: np.ndarray,          # (N, H+1, 2) world-frame waypoints
    robot_color: tuple[int, int, int],
    canvas: MapCanvas,
    selected_idx: int | None = 0,
) -> None:
    """Draw N CFM candidate trajectories as clearly distinct thin lines.

    Visual encoding:
      • Each trajectory gets its own colour via uniform HSV hue rotation
        (0°, 360°/N, 2×360°/N, …).  Even when directions overlap, the
        colours make every line individually traceable.
      • All trajectories: width=1, no dots, no arrowheads — pure thin lines.
      • Selected trajectory drawn last so it sits on top of the others.
    """
    full_w, full_h = canvas.full_size
    N = len(trajs_world)
    if N == 0:
        return

    # Build a per-trajectory colour by rotating hue uniformly around the wheel.
    traj_colors = [
        _hsv_rotate(robot_color, n / N)
        for n in range(N)
    ]

    # Non-selected first so selected lands on top.
    draw_order = list(range(N)) if selected_idx is None else (
        [n for n in range(N) if n != selected_idx] + [selected_idx]
    )

    for n in draw_order:
        traj   = trajs_world[n]        # (H+1, 2)
        is_sel = (n == selected_idx)
        c      = traj_colors[n]
        alpha  = 255 if is_sel else 110

        # Reset-isolated asynchronous frames may intentionally carry NaN for
        # a robot whose episode changed.  Draw only finite contiguous pieces;
        # never pass NaN coordinates into PIL's integer conversion.
        segments: list[list[tuple[int, int]]] = []
        segment: list[tuple[int, int]] = []
        for point in np.asarray(traj):
            if not np.isfinite(point).all():
                if len(segment) >= 2:
                    segments.append(segment)
                segment = []
                continue
            segment.append(world_to_pixel(
                point, full_w, full_h,
                canvas.resolution, canvas.origin_xy, canvas.crop_box
            ))
        if len(segment) >= 2:
            segments.append(segment)

        # Thin polyline — no waypoint dots, they clutter the view
        for pixels in segments:
            draw.line(
                pixels,
                fill=(*c, alpha),
                width=4 if is_sel else 1,
                joint="curve",
            )
            if is_sel and pixels:
                end_x, end_y = pixels[-1]
                radius = 3
                draw.ellipse(
                    (
                        end_x - radius,
                        end_y - radius,
                        end_x + radius,
                        end_y + radius,
                    ),
                    fill=(*c, 255),
                    outline=(255, 255, 255, 255),
                    width=1,
                )


# ─────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run FlowTrajectoryPolicy in CrowdSim and export a GIF.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--env-config", default="CrowdSim/config/eval/flow.yaml",
                   help="Online CrowdSim evaluation config.")
    p.add_argument("--flow-ckpt",   required=True,
                   help="Path to FlowTrajectoryPolicy checkpoint (.pt).")
    p.add_argument("--num-envs",    type=int,   default=None,
                   help="IsaacLab parallel envs. Defaults to "
                        "max(num_humanoids, num_robots) from env.yaml.")
    p.add_argument("--headless",    action="store_true", default=None)
    p.add_argument("--no-headless", dest="headless", action="store_false", default=None)
    p.add_argument("--steps",       type=int,   default=None,
                   help="Simulation steps to run.")
    p.add_argument("--n-samples",   type=int,   default=None,
                   help="Number of CFM candidate trajectories per robot.")
    p.add_argument("--horizon",     type=int,   default=None,
                   help="Trajectory length H. Inferred from checkpoint if omitted.")
    p.add_argument("--gif-out",     default=None,
                   help="Output GIF path. Defaults to <ckpt_dir>/../eval/run.gif")
    p.add_argument("--gif-every",   type=int,   default=None,
                   help="Record a GIF frame every N sim steps.")
    # Real-time playback: control_hz(30) / gif_every(4) = 7.5 FPS
    # to match wall-clock speed of the simulation.
    p.add_argument("--gif-fps",     type=float, default=None)
    p.add_argument("--trail-length",type=int,   default=None,
                   help="History trail length in recorded frames.")
    p.add_argument("--scale",       type=float, default=None,
                   help="Output image scale factor. 2.0 gives ~1800×1800 output "
                        "(2.25× pixels vs old 1.5) with ~40s render time.")
    p.add_argument("--agent-size",  type=int,   default=None)
    p.add_argument("--map-path",    default=None,
                   help="Occupancy map PNG. Falls back to plain background.")
    p.add_argument("--map-resolution", type=float, default=None,
                   help="Metres per pixel of the map PNG.")
    p.add_argument("--map-origin-x",   type=float, default=None)
    p.add_argument("--map-origin-y",   type=float, default=None)
    p.add_argument("--crop-px",    type=int,   default=None,
                   help="Centre-crop side in pixels (0 = no crop).")
    p.add_argument("--world-extent",type=float, default=None,
                   help="Half-width for blank-background fallback (metres).")
    p.add_argument("--max-lin",     type=float, default=None)
    p.add_argument("--max-ang",     type=float, default=None)
    p.add_argument("--hz",          type=float, default=None)
    p.add_argument("--traj-scale",  type=float, default=None,
                   help="Visual amplification for CFM trajectories.")
    # ── Eval mode ─────────────────────────────────────────────────
    p.add_argument("--eval",         action="store_true", default=None,
                   help="Benchmark mode: concurrently evaluates all configured "
                        "robots and records per-robot success/time/path/min-dist "
                        "metrics to JSON.")
    p.add_argument("--no-eval",      dest="eval", action="store_false", default=None)
    p.add_argument("--eval-episodes",type=int,   default=None,
                   help="Number of episodes to evaluate per robot.")
    p.add_argument("--eval-seed",    type=int,   default=None,
                   help="Random seed for reproducible episode ordering.")
    p.add_argument("--eval-out",     default=None,
                   help="JSON output path. Defaults to <ckpt_dir>/../eval/metrics.json")
    p.add_argument("--eval-timeout", type=int,   default=None,
                   help="Max steps per episode before timeout.")
    p.add_argument("--eval-no-gif",  action="store_true", default=None,
                   help="Skip GIF rendering in eval mode (faster).")
    p.add_argument("--eval-gif", dest="eval_no_gif", action="store_false", default=None)
    return p.parse_args()


def _apply_runtime_config(args: argparse.Namespace, config: dict) -> None:
    """Resolve runtime options with CLI > YAML > fallback priority."""
    run_cfg = config.get("run", {}) if isinstance(config.get("run", {}), dict) else {}
    render_cfg = (
        config.get("render", {}) if isinstance(config.get("render", {}), dict) else {}
    )
    eval_cfg = run_cfg.get("evaluation", {})
    if not isinstance(eval_cfg, dict):
        raise ValueError("run.evaluation must be a mapping")
    nav_cfg = (
        config.get("navigation", {})
        if isinstance(config.get("navigation", {}), dict) else {}
    )
    rl_cfg = nav_cfg.get("rl", {}) if isinstance(nav_cfg.get("rl", {}), dict) else {}
    values = {
        "num_envs": run_cfg.get("num_envs"),
        "headless": run_cfg.get("headless", True),
        "steps": run_cfg.get("steps", 600),
        "n_samples": run_cfg.get("n_samples", 8),
        "horizon": run_cfg.get("horizon"),
        "hz": run_cfg.get("hz", nav_cfg.get("update_hz", 25.0)),
        "max_lin": run_cfg.get("max_linear_velocity", rl_cfg.get("max_linear_velocity", 1.0)),
        "max_ang": run_cfg.get("max_angular_velocity", rl_cfg.get("max_angular_velocity", 1.0)),
        "gif_out": render_cfg.get("gif_out"),
        "gif_every": render_cfg.get("gif_every", 4),
        "gif_fps": render_cfg.get("gif_fps", 7.5),
        "trail_length": render_cfg.get("trail_length", 120),
        "scale": render_cfg.get("scale", 2.0),
        "agent_size": render_cfg.get("agent_size", 6),
        "map_path": render_cfg.get("map_path"),
        "map_resolution": render_cfg.get("map_resolution", 0.05),
        "map_origin_x": render_cfg.get("map_origin_x", 0.0),
        "map_origin_y": render_cfg.get("map_origin_y", 0.0),
        "crop_px": render_cfg.get("crop_px", 900),
        "world_extent": render_cfg.get("world_extent", 40.0),
        "traj_scale": render_cfg.get("trajectory_scale", 5.0),
        "eval": eval_cfg.get("enabled", False),
        "eval_episodes": eval_cfg.get("episodes", 20),
        "eval_seed": eval_cfg.get("seed", 42),
        "eval_out": eval_cfg.get("output"),
        "eval_timeout": eval_cfg.get("timeout_steps", 800),
        "eval_no_gif": not bool(eval_cfg.get("render_gif", False)),
    }
    for name, value in values.items():
        if getattr(args, name) is None:
            setattr(args, name, value)


# ─────────────────────────────────────────────────────────────────
# Kinematics
# ─────────────────────────────────────────────────────────────────

def integrate_to_world(
    actions: np.ndarray,   # (H, 2)  normalised [v_lin, v_ang]
    robot_xy: np.ndarray,  # (2,)
    robot_yaw: float,
    max_lin: float,
    max_ang: float,
    dt: float,
) -> np.ndarray:           # (H+1, 2) world-frame waypoints
    return integrate_normalized_actions_midpoint_numpy(
        actions,
        max_lin,
        max_ang,
        dt,
        initial_xy=robot_xy,
        initial_yaw=robot_yaw,
        include_initial=True,
    ).astype(np.float32, copy=False)


# ─────────────────────────────────────────────────────────────────
# Frame recorder
# ─────────────────────────────────────────────────────────────────

class TrajectoryRecorder:
    def __init__(self, num_robots: int, num_humanoids: int, trail_length: int = 120):
        self.num_robots    = num_robots
        self.num_humanoids = num_humanoids
        self.frames: list[dict] = []
        self._trail: list[deque] = [
            deque(maxlen=trail_length) for _ in range(num_robots)
        ]

    def record(
        self,
        step: int,
        positions: np.ndarray,                     # (num_agents, 2)
        yaws: np.ndarray,                          # (num_robots,)
        goals: np.ndarray,                         # (num_robots, 2)
        flow_trajs_world: list[np.ndarray] | None, # per-robot (N, H+1, 2)
        selected_indices: np.ndarray | None,       # (num_robots,) or None for mean
        reset_mask: np.ndarray | None = None,      # (num_robots,) bool
    ) -> None:
        robot_off = self.num_humanoids
        for i in range(self.num_robots):
            # When a robot's episode resets, positions jump to the new spawn
            # point.  Clear the trail so the GIF doesn't draw a line across
            # the whole map connecting the old and new positions.
            if reset_mask is not None and bool(reset_mask[i]):
                self._trail[i].clear()
            self._trail[i].append(positions[robot_off + i].copy())

        self.frames.append({
            "step":       step,
            "positions":  positions.copy(),
            "yaws":       yaws.copy(),
            "goals":      goals.copy(),
            "trails":     [np.array(d) for d in self._trail],
            "flow_trajs": [t.copy() for t in flow_trajs_world]
                          if flow_trajs_world else None,
            "selected_indices": (
                selected_indices.copy() if selected_indices is not None else None
            ),
        })

    def __len__(self) -> int:
        return len(self.frames)


# ─────────────────────────────────────────────────────────────────
# GIF rendering (PIL, aligned with render_navigation_fast.py)
# ─────────────────────────────────────────────────────────────────

def render_gif(
    recorder: TrajectoryRecorder,
    canvas: MapCanvas,
    output_path: Path,
    fps: int,
    scale: float,
    agent_size: int,
    frame_transform=None,
    palette_colors: int = 256,
    optimize: bool = False,
) -> None:
    """Render recorded frames to one GIF using PIL (no matplotlib).

    ``frame_transform(index, map_frame)`` may add policy-specific panels before
    quantization.  The final composed frames are still encoded exactly once.
    """
    full_w, full_h = canvas.full_size
    num_robots    = recorder.num_robots
    num_humanoids = recorder.num_humanoids
    robot_off     = num_humanoids
    font          = _load_font()

    out_w = max(1, int(round(canvas.size[0] * scale)))
    out_h = max(1, int(round(canvas.size[1] * scale)))

    base_rgba = canvas.static_image.convert("RGBA")
    gif_frames: list[Image.Image] = []

    for frame in recorder.frames:
        image   = base_rgba.copy()
        overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
        draw    = ImageDraw.Draw(overlay, "RGBA")

        pos  = frame["positions"]   # (num_agents, 2)
        yaws = frame["yaws"]        # (num_robots,)

        # ── Humanoids: circle ────────────────────────────────────
        for hid in range(num_humanoids):
            c = _agent_color(hid)
            px = world_to_pixel(pos[hid], full_w, full_h,
                                canvas.resolution, canvas.origin_xy, canvas.crop_box)
            _draw_circle(draw, px, agent_size, (*c, 210), BLACK)

        for i in range(num_robots):
            c     = _agent_color(robot_off + i)
            rxy   = pos[robot_off + i]
            theta = float(yaws[i])
            robot_px = world_to_pixel(rxy, full_w, full_h,
                                      canvas.resolution, canvas.origin_xy, canvas.crop_box)

            # ── CFM candidate trajectories ───────────────────────
            if frame["flow_trajs"] is not None and i < len(frame["flow_trajs"]):
                _draw_flow_trajectories(
                    draw,
                    trajs_world  = frame["flow_trajs"][i],   # (N, H+1, 2)
                    robot_color  = c,
                    canvas       = canvas,
                    selected_idx = (
                        int(frame["selected_indices"][i])
                        if frame["selected_indices"] is not None else None
                    ),
                )

            # ── History trail ────────────────────────────────────
            trail = frame["trails"][i]
            if len(trail) >= 2:
                trail_px = [
                    world_to_pixel(xy, full_w, full_h,
                                   canvas.resolution, canvas.origin_xy, canvas.crop_box)
                    for xy in trail
                ]
                draw.line(trail_px, fill=(*c, 200), width=2, joint="curve")

            # ── Goal marker ──────────────────────────────────────
            g = frame["goals"][i]
            goal_px = world_to_pixel(g, full_w, full_h,
                                     canvas.resolution, canvas.origin_xy, canvas.crop_box)
            _draw_goal_marker(draw, goal_px, agent_size + 2, (*c, 230))

            # ── Robot: square (car) + heading arrow ──────────────
            _draw_square(draw, robot_px, agent_size, (*c, 245), BLACK)

        # ── Frame info text ──────────────────────────────────────
        step_txt = f"step {frame['step']}  |  {num_robots}R  {num_humanoids}H"
        pad = 4
        # textbbox available since PIL 8.0; fall back to fixed-size box
        if hasattr(draw, "textbbox"):
            bbox = draw.textbbox((10, 8), step_txt, font=font)
        else:
            tw, th = (len(step_txt) * 8, 16)
            bbox   = (10, 8, 10 + tw, 8 + th)
        draw.rectangle(
            (bbox[0] - pad, bbox[1] - pad, bbox[2] + pad, bbox[3] + pad),
            fill=(0, 0, 0, 150),
        )
        draw.text((10, 8), step_txt, fill=WHITE, font=font)

        rendered = Image.alpha_composite(image, overlay).convert("RGB")
        if rendered.size != (out_w, out_h):
            rendered = rendered.resize((out_w, out_h), Image.Resampling.BILINEAR)
        if frame_transform is not None:
            rendered = frame_transform(len(gif_frames), rendered)
        gif_frames.append(rendered)

    if not gif_frames:
        print("[Flow] No frames to render.")
        return

    # Per-frame adaptive palette.
    # A shared palette built from frame-0 (background only) would map all
    # trajectory colours to the nearest dark entry → everything turns black.
    # Per-frame quantisation faithfully preserves the agent/trajectory colours
    # at the cost of minor inter-frame palette variation (acceptable here).
    palette_colors = min(256, max(2, int(palette_colors)))
    quantized = [
        f.convert("P", palette=Image.Palette.ADAPTIVE, colors=palette_colors)
        for f in gif_frames
    ]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    duration_ms = int(round(1000.0 / max(fps, 1)))
    quantized[0].save(
        output_path,
        save_all=True,
        append_images=quantized[1:],
        duration=duration_ms,
        loop=0,
        optimize=bool(optimize),
    )
    print(f"[Flow] GIF saved → {output_path}  "
          f"({len(gif_frames)} frames @ {fps}fps, "
          f"{output_path.stat().st_size // 1024} KB)")


# ─────────────────────────────────────────────────────────────────
# Main inference loop
# ─────────────────────────────────────────────────────────────────

def run_flow_policy_loop(
    flow: FlowTrajectoryPolicy,
    runtime,
    nav_manager,
    args: argparse.Namespace,
) -> TrajectoryRecorder:
    agent    = runtime.agent
    env      = runtime.env
    dt       = 1.0 / args.hz
    robot_off = nav_manager.config.num_humanoids

    recorder = TrajectoryRecorder(
        num_robots    = nav_manager.config.num_robots,
        num_humanoids = nav_manager.config.num_humanoids,
        trail_length  = args.trail_length,
    )

    agent.eval()
    flow.eval()
    done_indices = None
    step = 0
    inference_latencies_ms: list[float] = []
    # Accumulate resets across all steps between two recording events so that
    # even resets on non-gif steps clear the trail on the next recorded frame.
    pending_resets = np.zeros(nav_manager.config.num_robots, dtype=bool)

    print(f"[Flow] Running {args.steps} steps "
          f"(n_samples={args.n_samples}, gif_every={args.gif_every}) …")
    try:
        while step < args.steps:
            obs, _   = env.reset(done_indices)
            obs      = agent.add_agent_info_to_obs(obs)
            obs_td   = agent.obs_dict_to_tensordict(obs)
            with torch.no_grad():
                model_outs      = agent.model(obs_td)
                humanoid_action = model_outs.get("mean_action", model_outs["action"])

            robot_obs, robot_neighbors, neighbor_mask, robot_depth, _robot_map = nav_manager.get_robot_rl_observations()
            robot_rgb = getattr(nav_manager, "_robot_last_rgb", None)
            with torch.no_grad():
                # a_t: (B, 2)  trajs: (B, N, H, 2)
                (robot_action, trajs), inference_ms = _flow_act_with_latency(
                    flow, robot_obs, robot_depth, robot_rgb, _robot_map,
                    robot_neighbors, neighbor_mask,
                )
            inference_latencies_ms.append(inference_ms)

            nav_manager.set_robot_rl_actions(robot_action)
            _, _, dones, _, _      = env.step(humanoid_action)
            _, _, robot_done, _, _, _, _, _ = nav_manager.get_robot_rl_feedback()
            # Accumulate resets since last recorded frame.
            reset_this_step = (robot_done.bool().cpu().numpy()
                               if hasattr(robot_done, "cpu") else
                               np.asarray(robot_done, dtype=bool))
            pending_resets |= reset_this_step
            nav_manager.reset_robot_rl_episodes(robot_done)
            flow.reset_rgb_history(robot_done)
            done_indices = dones.nonzero(as_tuple=False).squeeze(-1)

            if step % args.gif_every == 0:
                positions, _ = nav_manager._read_agent_state()
                yaws  = nav_manager.robot_yaws()
                goals = nav_manager.goals_xy[
                    robot_off : robot_off + nav_manager.config.num_robots
                ].copy()

                # Project all N trajectories to world frame, then amplify
                # displacement for visibility (H=8 at 30 Hz ≈ 8 px raw).
                flow_trajs_world: list[np.ndarray] = []
                trajs_np = trajs.cpu().numpy()           # (B, N, H, 2)
                N_show = min(args.n_samples, trajs_np.shape[1])
                for i in range(nav_manager.config.num_robots):
                    rxy   = positions[robot_off + i]
                    theta = float(yaws[i])
                    world_trajs = np.stack([
                        integrate_to_world(trajs_np[i, n], rxy, theta,
                                           args.max_lin, args.max_ang, dt)
                        for n in range(N_show)
                    ])                                   # (N_show, H+1, 2)
                    if args.traj_scale != 1.0:
                        # Stretch displacement from robot origin; keep pt[0] fixed.
                        world_trajs[:, 1:, :] = (
                            rxy
                            + (world_trajs[:, 1:, :] - rxy) * args.traj_scale
                        )
                    flow_trajs_world.append(world_trajs)

                recorder.record(
                    step=step,
                    positions=positions,
                    yaws=yaws,
                    goals=goals,
                    flow_trajs_world=flow_trajs_world,
                    selected_indices=(
                        flow.last_selection_indices.cpu().numpy()
                        if flow.last_selection_indices is not None else None
                    ),
                    reset_mask=pending_resets,
                )
                pending_resets[:] = False   # consumed; start fresh

            if (step + 1) % 100 == 0:
                latency = _latency_summary(inference_latencies_ms)
                print(f"  [Flow] {step + 1}/{args.steps} steps  "
                      f"frames={len(recorder)}  CFM={latency['mean_ms']:.2f}ms")
            step += 1

    except KeyboardInterrupt:
        print(f"\n[Flow] Interrupted after {step} steps.")

    latency = _latency_summary(inference_latencies_ms)
    print(f"[Flow] Recorded {len(recorder)} frames.")
    if latency["mean_ms"] is not None:
        print(f"[Flow] CFM latency: mean={latency['mean_ms']:.3f}ms  "
              f"median={latency['median_ms']:.3f}ms  p95={latency['p95_ms']:.3f}ms")
    return recorder


# ─────────────────────────────────────────────────────────────────
# Eval mode — concurrent multi-robot benchmark
# ─────────────────────────────────────────────────────────────────

@dataclass
class EpisodePath:
    """World-frame trajectory for one evaluation episode."""
    episode_id: int
    robot_id:   int
    outcome:    str             # "success" | "collision" | "timeout"
    path_xy:    np.ndarray      # (T, 2)  robot positions each step
    start_xy:   np.ndarray      # (2,)
    goal_xy:    np.ndarray      # (2,)


@dataclass
class EvalEpisodeMetrics:
    """Per-episode benchmark metrics.

    Used to compare algorithms fairly across the same set of episodes:
      success       — robot reached the goal within timeout
      collision     — at least one collision event occurred
      timeout       — episode ended because max_steps was reached
      time_s        — wall-clock episode duration in seconds (steps / hz)
      path_length_m — total distance travelled in metres
      min_dist_m    — closest approach to any other agent in metres
                      (static obstacle proximity via rl obs is approximate)
      spl           — Success weighted by (inverse) Path Length;
                      standard navigation benchmark metric:
                      spl = success × optimal_dist / max(path_length, optimal_dist)
    """
    episode_id:    int
    robot_id:      int
    success:       bool
    collision:     bool
    timeout:       bool
    time_s:        float
    path_length_m: float
    min_dist_m:    float
    optimal_dist_m:float
    spl:           float


def run_eval_loop(
    flow: "FlowTrajectoryPolicy",
    runtime,
    nav_manager,
    args: argparse.Namespace,
) -> tuple[list[EvalEpisodeMetrics], list[EpisodePath], list[float]]:
    """Run fixed evaluation episodes and return per-episode metrics + paths.

    Design principles
    -----------------
    * All configured robots run concurrently and interact in the same scene.
    * Every robot owns independent path/time/min-distance accumulators.
    * ``eval_episodes`` is the number of episodes evaluated per robot.
    * Each robot episode runs until success / collision / timeout.
    * Uses the same nav_manager episode-reset logic as normal rollout,
      so the environment sees real IsaacLab physics each episode.
    * Metrics are collected from nav_manager info dict (no extra probes).
    * Fixed seed controls the sequence of start/goal pairs sampled by
      nav_manager, giving reproducible episode ordering across algorithms.
    """
    agent      = runtime.agent
    env        = runtime.env
    robot_off  = nav_manager.config.num_humanoids
    hz         = args.hz
    dt         = 1.0 / hz
    max_steps  = args.eval_timeout
    episodes_per_robot = args.eval_episodes
    if episodes_per_robot <= 0:
        raise ValueError("evaluation.episodes must be greater than zero")

    # Fix the random seed for reproducible episode ordering
    import random as _random
    np.random.seed(args.eval_seed)
    _random.seed(args.eval_seed)

    agent.eval()
    flow.eval()

    all_metrics: list[EvalEpisodeMetrics] = []
    all_paths:   list[EpisodePath]        = []
    inference_latencies_ms: list[float]   = []

    num_robots      = int(nav_manager.config.num_robots)
    if num_robots <= 0:
        raise ValueError("Multi-robot evaluation requires navigation.num_robots > 0")

    # Independent episode state for every concurrently evaluated robot.
    ep_steps       = np.zeros(num_robots, dtype=np.int64)
    ep_path_m      = np.zeros(num_robots, dtype=np.float64)
    ep_min_dist_m  = np.full(num_robots, np.inf, dtype=np.float64)
    prev_robot_pos: list[np.ndarray | None] = [None] * num_robots
    ep_positions: list[list[np.ndarray]] = [[] for _ in range(num_robots)]
    ep_start_xy: list[np.ndarray | None] = [None] * num_robots
    completed_per_robot = np.zeros(num_robots, dtype=np.int64)
    episode_id      = 0
    done_indices    = None

    total_episodes = episodes_per_robot * num_robots
    print(f"\n[Eval] Running {episodes_per_robot} episodes/robot "
          f"({total_episodes} robot episodes total) with "
          f"{num_robots} concurrent robots "
          f"(seed={args.eval_seed}, timeout={max_steps} steps, hz={hz})")
    print(f"{'Ep':>4}  {'Robot':>5}  {'Result':>8}  {'Time(s)':>8}  "
          f"{'Path(m)':>8}  {'MinDist(m)':>10}  {'SPL':>6}")
    print("-" * 66)

    while np.any(completed_per_robot < episodes_per_robot):
        # ── step ─────────────────────────────────────────────────
        env_obs, _ = env.reset(done_indices)
        env_obs    = agent.add_agent_info_to_obs(env_obs)
        obs_td     = agent.obs_dict_to_tensordict(env_obs)

        with torch.no_grad():
            model_outs      = agent.model(obs_td)
            humanoid_action = model_outs.get("mean_action", model_outs["action"])
            robot_obs, robot_neighbors, neighbor_mask, robot_depth, _robot_map = nav_manager.get_robot_rl_observations()
            robot_rgb = getattr(nav_manager, "_robot_last_rgb", None)
            (robot_action, _), inference_ms = _flow_act_with_latency(
                flow, robot_obs, robot_depth, robot_rgb, _robot_map,
                robot_neighbors, neighbor_mask,
            )
        inference_latencies_ms.append(inference_ms)

        nav_manager.set_robot_rl_actions(robot_action)
        _, _, dones, _, _         = env.step(humanoid_action)
        _, _, robot_done, info, _, _, _, _ = nav_manager.get_robot_rl_feedback()
        done_indices = dones.nonzero(as_tuple=False).squeeze(-1)

        # Capture terminal positions and route metadata BEFORE resetting.  A
        # reset teleports robots and samples new start/goal pairs.
        positions, _ = nav_manager._read_agent_state()
        terminal_starts = nav_manager.starts_xy[
            robot_off : robot_off + num_robots
        ].copy()
        terminal_goals = nav_manager.goals_xy[
            robot_off : robot_off + num_robots
        ].copy()

        for robot_id in range(num_robots):
            robot_pos = positions[robot_off + robot_id].copy()
            ep_positions[robot_id].append(robot_pos)
            if ep_start_xy[robot_id] is None:
                ep_start_xy[robot_id] = terminal_starts[robot_id].copy()
                prev_robot_pos[robot_id] = ep_start_xy[robot_id]
            if prev_robot_pos[robot_id] is not None:
                ep_path_m[robot_id] += float(
                    np.linalg.norm(robot_pos - prev_robot_pos[robot_id])
                )
            prev_robot_pos[robot_id] = robot_pos
            ep_steps[robot_id] += 1

            # The independent neighbor channel includes other robots and
            # humanoids, so this measures closest dynamic-agent approach.
            if robot_neighbors is not None and neighbor_mask is not None:
                valid_distances = robot_neighbors[robot_id, :, 0][
                    neighbor_mask[robot_id]
                ]
                if valid_distances.numel() > 0:
                    closest_m = (
                        float(valid_distances.min().item())
                        * nav_manager.config.neighbor_radius
                    )
                    ep_min_dist_m[robot_id] = min(
                        ep_min_dist_m[robot_id], closest_m
                    )

        # ── episode end detection ─────────────────────────────────
        r_done_np = (robot_done.bool().cpu().numpy()
                     if hasattr(robot_done, "cpu")
                     else np.asarray(robot_done, dtype=bool))

        timeout_mask = ep_steps >= max_steps
        end_mask = r_done_np | timeout_mask

        for robot_id in np.nonzero(end_mask)[0]:
            if completed_per_robot[robot_id] < episodes_per_robot:
                reached = bool(
                    info.get("reached", torch.zeros(num_robots))[robot_id].item()
                )
                collision = bool(
                    info.get("collision", torch.zeros(num_robots))[robot_id].item()
                )
                # Any terminal event that is neither success nor collision is
                # reported as timeout (including NavManager timeout/stuck).
                timeout = not reached and not collision
                time_s = float(ep_steps[robot_id]) * dt
                optimal_m = float(
                    np.linalg.norm(
                        terminal_starts[robot_id] - terminal_goals[robot_id]
                    )
                )
                path_m = float(ep_path_m[robot_id])
                spl = float(reached) * optimal_m / max(path_m, optimal_m, 1e-6)
                outcome = ("success" if reached else
                           "collision" if collision else "timeout")

                m = EvalEpisodeMetrics(
                    episode_id=episode_id,
                    robot_id=int(robot_id),
                    success=reached,
                    collision=collision,
                    timeout=timeout,
                    time_s=time_s,
                    path_length_m=path_m,
                    min_dist_m=(float(ep_min_dist_m[robot_id])
                                if np.isfinite(ep_min_dist_m[robot_id]) else -1.0),
                    optimal_dist_m=optimal_m,
                    spl=spl,
                )
                all_metrics.append(m)
                all_paths.append(EpisodePath(
                    episode_id=episode_id,
                    robot_id=int(robot_id),
                    outcome=outcome,
                    path_xy=(np.stack(ep_positions[robot_id])
                             if ep_positions[robot_id] else np.zeros((0, 2))),
                    start_xy=(ep_start_xy[robot_id]
                              if ep_start_xy[robot_id] is not None else np.zeros(2)),
                    goal_xy=terminal_goals[robot_id].copy(),
                ))

                result_str = ("✓ goal" if reached else
                              "✗ crash" if collision else "✗ timeout")
                print(f"{episode_id:>4}  {robot_id:>5}  {result_str:>8}  "
                      f"{time_s:>8.1f}  {path_m:>8.2f}  "
                      f"{m.min_dist_m:>10.2f}  {spl:>6.3f}")
                completed_per_robot[robot_id] += 1
                episode_id += 1

            # Always clear a completed local episode. Robots that finish their
            # quota keep participating in the shared scene until all peers do.
            ep_steps[robot_id] = 0
            ep_path_m[robot_id] = 0.0
            ep_min_dist_m[robot_id] = float("inf")
            prev_robot_pos[robot_id] = None
            ep_positions[robot_id] = []
            ep_start_xy[robot_id] = None

        # Reset native terminations and evaluation timeouts together, after
        # terminal route data has been consumed.
        nav_manager.reset_robot_rl_episodes(end_mask)
        flow.reset_rgb_history(
            torch.as_tensor(end_mask, dtype=torch.bool, device=robot_done.device)
        )

    # ── Summary ───────────────────────────────────────────────────
    n  = len(all_metrics)
    sr = sum(m.success   for m in all_metrics) / n * 100
    cr = sum(m.collision for m in all_metrics) / n * 100
    tr = sum(m.timeout   for m in all_metrics) / n * 100

    succ = [m for m in all_metrics if m.success]
    avg_t   = float(np.mean([m.time_s        for m in succ])) if succ else float("nan")
    avg_p   = float(np.mean([m.path_length_m for m in succ])) if succ else float("nan")
    valid_d = [m.min_dist_m for m in all_metrics if m.min_dist_m >= 0]
    avg_d   = float(np.mean(valid_d)) if valid_d else float("nan")
    avg_spl = float(np.mean([m.spl           for m in all_metrics]))

    print("-" * 66)
    print(f"[Eval] {n} episodes  "
          f"SR={sr:.1f}%  CR={cr:.1f}%  TO={tr:.1f}%")
    print(f"       AvgTime={avg_t:.1f}s  AvgPath={avg_p:.2f}m  "
          f"AvgMinDist={avg_d:.2f}m  SPL={avg_spl:.3f}")

    latency = _latency_summary(inference_latencies_ms)
    if latency["mean_ms"] is not None:
        print(f"[Eval] CFM latency: mean={latency['mean_ms']:.3f}ms  "
              f"median={latency['median_ms']:.3f}ms  p95={latency['p95_ms']:.3f}ms")
    return all_metrics, all_paths, inference_latencies_ms


def render_trajectory_overview(
    paths:     list[EpisodePath],
    metrics:   list[EvalEpisodeMetrics],
    canvas:    MapCanvas,
    out_path:  Path,
    scale:     float = 2.0,
) -> None:
    """Draw all episode trajectories on the map and save as PNG.

    Colour coding:
      green  — success
      red    — collision
      orange — timeout

    Each episode gets:
      • the robot's path as a polyline
      • a filled circle at start
      • a diamond at goal
      • episode-ID label near start
    A legend and aggregate stats are drawn in the top-left corner.
    """
    COLORS = {
        "success":   (50,  200,  80, 220),   # green
        "collision": (220,  50,  50, 220),   # red
        "timeout":   (230, 150,  30, 220),   # orange
    }
    START_COLOR = (255, 255, 255, 240)       # white circle
    GOAL_COLOR  = (249, 199,  79, 240)       # gold diamond
    LINE_W      = 2
    DOT_R       = 4
    GOAL_R      = 6

    full_w, full_h = canvas.full_size

    def w2p(xy):
        return world_to_pixel(xy, full_w, full_h,
                              canvas.resolution, canvas.origin_xy, canvas.crop_box)

    # Build base image
    base    = canvas.static_image.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw    = ImageDraw.Draw(overlay, "RGBA")

    try:
        font_sm = ImageFont.truetype("DejaVuSans.ttf", 11)
        font_lg = ImageFont.truetype("DejaVuSans.ttf", 14)
    except OSError:
        font_sm = ImageFont.load_default()
        font_lg = font_sm

    # Draw episodes in fixed order: timeout → collision → success (success on top)
    order = {"timeout": 0, "collision": 1, "success": 2}
    sorted_paths = sorted(paths, key=lambda p: order.get(p.outcome, 0))

    for ep in sorted_paths:
        col  = COLORS.get(ep.outcome, (180, 180, 180, 180))
        pts  = ep.path_xy          # (T, 2)
        if len(pts) < 2:
            continue

        # ── Path polyline ─────────────────────────────────────────
        px_pts = [w2p(pts[i]) for i in range(len(pts))]
        draw.line(px_pts, fill=col, width=LINE_W, joint="curve")

        # ── Arrowhead at path end ─────────────────────────────────
        if len(px_pts) >= 2:
            _draw_arrowhead(draw, px_pts[-2], px_pts[-1],
                            color=col[:3], size=6)

        # ── Start circle ──────────────────────────────────────────
        sx, sy = w2p(ep.start_xy)
        r = DOT_R
        draw.ellipse((sx-r, sy-r, sx+r, sy+r),
                     fill=(*START_COLOR[:3], 200), outline=col[:3], width=1)

        # ── Episode ID label near start ───────────────────────────
        draw.text((sx + r + 2, sy - r), f"{ep.episode_id}/R{ep.robot_id}",
                  fill=(*col[:3], 230), font=font_sm)

    # ── Goal diamonds (draw once per unique goal location) ────────
    seen_goals: set[tuple[int, int]] = set()
    for ep in paths:
        gx, gy = w2p(ep.goal_xy)
        key = (gx // 3, gy // 3)       # merge goals within 3 px
        if key in seen_goals:
            continue
        seen_goals.add(key)
        r = GOAL_R
        pts_diamond = [(gx, gy-r), (gx+r, gy), (gx, gy+r), (gx-r, gy)]
        draw.polygon(pts_diamond, fill=(*GOAL_COLOR[:3], 230),
                     outline=(0, 0, 0, 200))

    # ── Legend ────────────────────────────────────────────────────
    n  = len(paths)
    sr = sum(1 for p in paths if p.outcome == "success") / max(n, 1) * 100
    cr = sum(1 for p in paths if p.outcome == "collision") / max(n, 1) * 100
    tr = sum(1 for p in paths if p.outcome == "timeout")  / max(n, 1) * 100
    avg_spl = float(np.mean([m.spl for m in metrics])) if metrics else 0.0

    legend_lines = [
        f"N={n}  SR={sr:.0f}%  CR={cr:.0f}%  TO={tr:.0f}%  SPL={avg_spl:.3f}",
        "● start    ◆ goal",
        "─ success  ─ collision  ─ timeout",
    ]
    legend_colors = [
        (255, 255, 255, 220),
        (255, 255, 255, 200),
        None,  # multi-color legend handled separately
    ]
    pad, lh = 8, 18
    bx0, by0 = 6, 6
    bx1 = bx0 + 260
    by1 = by0 + pad * 2 + lh * len(legend_lines)
    draw.rectangle((bx0, by0, bx1, by1), fill=(0, 0, 0, 160))
    for i, (line, col_txt) in enumerate(zip(legend_lines, legend_colors)):
        y = by0 + pad + i * lh
        if col_txt:
            draw.text((bx0 + pad, y), line, fill=col_txt, font=font_sm)

    # Third line: colour-coded
    y3 = by0 + pad + 2 * lh
    x  = bx0 + pad
    parts = [
        ("─ success",   COLORS["success"][:3]   + (230,)),
        ("  ─ collision", COLORS["collision"][:3] + (230,)),
        ("  ─ timeout",   COLORS["timeout"][:3]   + (230,)),
    ]
    for txt, c in parts:
        draw.text((x, y3), txt, fill=c, font=font_sm)
        try:
            bbox = draw.textbbox((x, y3), txt, font=font_sm)
            x += bbox[2] - bbox[0]
        except AttributeError:
            x += len(txt) * 7

    # ── Composite and save ────────────────────────────────────────
    combined = Image.alpha_composite(base, overlay).convert("RGB")
    out_w = max(1, int(round(combined.size[0] * scale)))
    out_h = max(1, int(round(combined.size[1] * scale)))
    if scale != 1.0:
        combined = combined.resize((out_w, out_h), Image.Resampling.BILINEAR)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    combined.save(out_path)
    print(f"[Eval] Trajectory overview → {out_path}")


def save_eval_results(
    metrics: list[EvalEpisodeMetrics],
    out_path: Path,
    run_info: dict,
    inference_latencies_ms: list[float] | None = None,
) -> None:
    """Save per-episode metrics and aggregate stats to JSON."""
    import json as _json

    n     = len(metrics)
    succ  = [m for m in metrics if m.success]
    sr    = len(succ) / n if n else 0.0
    cr    = sum(m.collision for m in metrics) / n if n else 0.0
    spl_m = float(np.mean([m.spl for m in metrics])) if metrics else 0.0

    valid_min_dist = [m.min_dist_m for m in metrics if m.min_dist_m >= 0]
    summary = {
        "n_episodes":     n,
        "success_rate":   round(sr, 4),
        "collision_rate": round(cr, 4),
        "timeout_rate":   round(sum(m.timeout for m in metrics) / n, 4) if n else 0.0,
        "spl":            round(spl_m, 4),
        "avg_time_s":     round(float(np.mean([m.time_s        for m in succ])), 3) if succ else None,
        "avg_path_m":     round(float(np.mean([m.path_length_m for m in succ])), 3) if succ else None,
        "avg_min_dist_m": (round(float(np.mean(valid_min_dist)), 3)
                           if valid_min_dist else None),
        "std_time_s":     round(float(np.std([m.time_s         for m in succ])), 3) if succ else None,
        "std_path_m":     round(float(np.std([m.path_length_m  for m in succ])), 3) if succ else None,
    }
    summary["cfm_inference_latency_ms"] = {
        key: (round(value, 4) if isinstance(value, float) else value)
        for key, value in _latency_summary(inference_latencies_ms or []).items()
    }

    per_robot = {}
    for robot_id in sorted({m.robot_id for m in metrics}):
        robot_metrics = [m for m in metrics if m.robot_id == robot_id]
        robot_success = [m for m in robot_metrics if m.success]
        robot_valid_d = [m.min_dist_m for m in robot_metrics if m.min_dist_m >= 0]
        count = len(robot_metrics)
        per_robot[str(robot_id)] = {
            "n_episodes": count,
            "success_rate": round(sum(m.success for m in robot_metrics) / count, 4),
            "collision_rate": round(sum(m.collision for m in robot_metrics) / count, 4),
            "timeout_rate": round(sum(m.timeout for m in robot_metrics) / count, 4),
            "spl": round(float(np.mean([m.spl for m in robot_metrics])), 4),
            "avg_time_s": (round(float(np.mean([m.time_s for m in robot_success])), 3)
                           if robot_success else None),
            "avg_path_m": (round(float(np.mean(
                [m.path_length_m for m in robot_success]
            )), 3) if robot_success else None),
            "avg_min_dist_m": (round(float(np.mean(robot_valid_d)), 3)
                               if robot_valid_d else None),
        }

    episodes_out = [
        {
            "ep":           m.episode_id,
            "robot_id":     m.robot_id,
            "success":      m.success,
            "collision":    m.collision,
            "timeout":      m.timeout,
            "time_s":       round(m.time_s, 2),
            "path_m":       round(m.path_length_m, 3),
            "min_dist_m":   round(m.min_dist_m, 3),
            "optimal_m":    round(m.optimal_dist_m, 3),
            "spl":          round(m.spl, 4),
        }
        for m in metrics
    ]

    out = {
        "run_info": run_info,
        "summary": summary,
        "per_robot": per_robot,
        "episodes": episodes_out,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(_json.dumps(out, indent=2))
    print(f"[Eval] Metrics saved → {out_path}")


# ─────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────

def main() -> None:
    args   = parse_args()
    print(f"[Flow] Loading config: {args.env_config}")
    config = load_config(cfg_path(args.env_config))
    ckpt_path = Path(args.flow_ckpt).expanduser().resolve()
    _ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    _architecture = apply_flow_checkpoint_to_config(config, _ckpt)
    print(f"[Flow] Architecture inferred from checkpoint: {_architecture}")
    _apply_runtime_config(args, config)
    run_cfg = config.get("run", {})
    nav_yaml = config.get("navigation", {})
    rl_yaml = nav_yaml.get("rl", {})
    args.steps = int(args.steps if args.steps is not None else run_cfg.get("steps", 600))
    args.n_samples = int(
        args.n_samples if args.n_samples is not None else run_cfg.get("n_samples", 8)
    )
    args.max_lin = float(
        args.max_lin if args.max_lin is not None else rl_yaml.get("max_linear_velocity", 1.0)
    )
    args.max_ang = float(
        args.max_ang if args.max_ang is not None else rl_yaml.get("max_angular_velocity", 1.0)
    )
    args.hz = float(args.hz if args.hz is not None else nav_yaml.get("update_hz", 25.0))
    args.headless = args.headless or bool(run_cfg.get("headless", False))
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Auto-detect headless: if no DISPLAY and not explicitly set, force headless
    if not args.headless and "DISPLAY" not in __import__('os').environ:
        print("[Flow] No DISPLAY detected → auto headless")
        args.headless = True

    if args.eval:
        nav_cfg = config.get("navigation", {})
        n_h = int(nav_cfg.get("num_humanoids", 1))
        n_r = int(nav_cfg.get("num_robots", 1))
        if args.num_envs is None:
            args.num_envs = max(n_h, n_r, 1)
        print(f"[Eval] multi-robot eval: {n_r} robot(s), {n_h} humanoid(s) "
              f"→ num_envs={args.num_envs}")

    result = build_env(config, num_envs=args.num_envs, headless=args.headless)
    if result is None:
        return
    env, agent, nav_manager, runtime = result

    # ── Map canvas ───────────────────────────────────────────────
    # nav_manager.config carries map_path / map_resolution / map_origin_xy
    # directly (same values written to the trajectory JSONL and used by
    # render_navigation_fast.py).  Fall back to CLI args when absent.
    cfg_nav = nav_manager.config
    map_path  = str(getattr(cfg_nav, "map_path",   None) or args.map_path or "")
    resolution = float(getattr(cfg_nav, "map_resolution", args.map_resolution))
    _origin    = getattr(cfg_nav, "map_origin_xy", None)
    if _origin is not None:
        origin_xy = (float(_origin[0]), float(_origin[1]))
    else:
        origin_xy = (float(args.map_origin_x), float(args.map_origin_y))

    canvas = make_canvas(map_path or None, resolution, origin_xy,
                         args.crop_px, args.world_extent)
    print(f"[Flow] Canvas {canvas.size[0]}×{canvas.size[1]}px  "
          f"res={resolution}m/px  origin={origin_xy}  "
          f"map={map_path or '(blank)'}")

    # ── Flow model ───────────────────────────────────────────────
    # The current checkpoint contract always stores trajectory positions.
    _mdl = _ckpt["model"]
    if "traj_pos_embed.weight" not in _mdl:
        raise ValueError("CFM checkpoint has no traj_pos_embed.weight")
    _ckpt_horizon = _mdl["traj_pos_embed.weight"].shape[0]
    H = _ckpt_horizon
    if args.horizon is not None and args.horizon != _ckpt_horizon:
        print(
            f"[Flow] Ignoring --horizon={args.horizon}; checkpoint requires "
            f"H={_ckpt_horizon}"
        )

    flow, loaded_step, _ = FlowTrajectoryPolicy.from_checkpoint(
        ckpt_path, device=device, n_samples=args.n_samples
    )
    selection_cfg = config.get("selection", {})
    if not isinstance(selection_cfg, dict):
        raise ValueError("selection must be a mapping")
    selection_values = dict(selection_cfg)
    selection_mode = str(selection_values.pop("mode", "rule"))
    selection_values.update({
        "dt": 1.0 / args.hz,
        "max_linear_velocity": args.max_lin,
        "max_angular_velocity": args.max_ang,
        "goal_distance_scale": float(
            nav_yaml.get("path", {}).get("max_start_goal_distance", 10.0)
        ),
        "neighbor_radius": float(nav_yaml.get("local", {}).get("neighbor_radius", 4.0)),
    })
    flow.configure_action_selection(mode=selection_mode, **selection_values)
    print(f"[Flow] Candidate selection: {flow.action_selection} {flow.rule_selection}")

    print(f"[Flow] Loaded ckpt {ckpt_path.name}  "
          f"step={loaded_step}  params={sum(p.numel() for p in flow.parameters()):,}")

    # ── Auto-detect output paths ─────────────────────────────────
    ckpt_dir = ckpt_path.parent          # .../<run_dir>/ckpt/
    eval_dir = ckpt_dir.parent / "eval"  # .../<run_dir>/eval/
    eval_dir.mkdir(parents=True, exist_ok=True)

    if args.gif_out is None:
        # Build a descriptive GIF filename encoding run time, model name
        # (from the checkpoint stem) and the active selection rule so that
        # outputs from different runs / models / rules are self-documenting.
        _run_time   = datetime.now().strftime("%Y%m%d_%H%M%S")
        _model_name = ckpt_path.stem
        _sel_rule   = flow.action_selection
        gif_stem = f"run_{_run_time}_{_model_name}_{_sel_rule}"
        args.gif_out = str(eval_dir / f"{gif_stem}.gif")
        print(f"[Flow] Auto GIF path → {args.gif_out}")

    # ── Eval mode ────────────────────────────────────────────────
    if args.eval:
        metrics, paths, inference_latencies_ms = run_eval_loop(
            flow, runtime, nav_manager, args
        )

        json_path = Path(args.eval_out) if args.eval_out else (eval_dir / "metrics.json")
        save_eval_results(
            metrics  = metrics,
            out_path = json_path,
            run_info = {
                "ckpt":        str(ckpt_path),
                "env_config":  args.env_config,
                "n_episodes":  args.eval_episodes,
                "episodes_per_robot": args.eval_episodes,
                "num_robots": nav_manager.config.num_robots,
                "total_robot_episodes": len(metrics),
                "seed":        args.eval_seed,
                "timeout":     args.eval_timeout,
                "hz":          args.hz,
                "n_samples":   args.n_samples,
                "horizon":     H,
            },
            inference_latencies_ms=inference_latencies_ms,
        )

        # ── Trajectory overview image ─────────────────────────────
        traj_png = eval_dir / "trajectories.png"
        render_trajectory_overview(
            paths    = paths,
            metrics  = metrics,
            canvas   = canvas,
            out_path = traj_png,
            scale    = args.scale,
        )

        if not args.eval_no_gif:
            # Run one GIF pass using the normal ``run.steps`` duration.
            recorder = run_flow_policy_loop(flow, runtime, nav_manager, args)
            if len(recorder) > 0:
                render_gif(
                    recorder    = recorder,
                    canvas      = canvas,
                    output_path = eval_dir / "eval_preview.gif",
                    fps         = args.gif_fps,
                    scale       = args.scale,
                    agent_size  = args.agent_size,
                )
        return

    # ── Normal run mode ──────────────────────────────────────────
    recorder = run_flow_policy_loop(flow, runtime, nav_manager, args)

    if len(recorder) > 0:
        render_gif(
            recorder    = recorder,
            canvas      = canvas,
            output_path = Path(args.gif_out),
            fps         = args.gif_fps,
            scale       = args.scale,
            agent_size  = args.agent_size,
        )
    else:
        print("[Flow] No frames recorded.")


if __name__ == "__main__":
    main()
