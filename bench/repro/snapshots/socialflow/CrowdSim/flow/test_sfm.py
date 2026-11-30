"""2D pure-Python simulation test for the Social Force Model (SFM) controller.

No IsaacLab / GPU / checkpoint needed — just numpy + OpenCV + PIL.

Multiple agents navigate to their goals while avoiding each other and walls.
Renders a GIF so you can visually verify SFM avoidance behaviour.

Usage
-----
    python CrowdSim/flow/test_sfm.py                       # run + show plot
    python CrowdSim/flow/test_sfm.py --headless            # save plot, no display
    python CrowdSim/flow/test_sfm.py --steps 600 --agents 8
"""

from __future__ import annotations

import argparse
import math
import sys
from collections import deque
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from CrowdSim.world.sfm import Social_Force


# ─────────────────────────────────────────────────────────────────
# Map helpers
# ─────────────────────────────────────────────────────────────────

def make_room_map(size_px: int = 200, wall_thickness: int = 5,
                  resolution: float = 0.05) -> tuple[np.ndarray, dict]:
    """Create a simple room with outer walls + a central obstacle.

    Returns (obstacle_map, cfg) where cfg is the dict layout Social_Force
    expects (env.*, agent.*, map.*).
    """
    occ = np.zeros((size_px, size_px), dtype=np.uint8)

    # Outer walls
    occ[:wall_thickness, :] = 1
    occ[-wall_thickness:, :] = 1
    occ[:, :wall_thickness] = 1
    occ[:, -wall_thickness:] = 1

    # Central box obstacle
    c0 = size_px // 2 - 15
    c1 = size_px // 2 + 15
    occ[c0:c1, c0:c1] = 1

    # Compute EDT (distance to nearest obstacle, in metres)
    free = (occ == 0).astype(np.uint8)
    dist_px = cv2.distanceTransform(free, cv2.DIST_L2, 5)
    edt = dist_px * resolution

    cfg = {
        "env": {
            "dt": 1.0 / 30.0,
            "safe_distance": 0.6,
            "neighbor_radius": 4.0,
            "reach_distance": 0.75,
        },
        "agent": {
            "radius": 0.35,
            "max_vel": 1.5,
        },
        "map": {
            "resolution": resolution,
            "origin_xy": (0.0, 0.0),
        },
    }
    return occ, edt, cfg


def world_to_pixel(xy: np.ndarray, origin: tuple, res: float,
                   height: int) -> tuple[int, int]:
    """World (x, y) → (pixel_y, pixel_x)."""
    ox, oy = origin
    px = int(round((float(xy[0]) - ox) / res))
    py = int(round((height - 1) - (float(xy[1]) - oy) / res))
    return py, px


# ─────────────────────────────────────────────────────────────────
# Agent definition
# ─────────────────────────────────────────────────────────────────

class Agent:
    def __init__(self, pos: np.ndarray, goal: np.ndarray, color: tuple):
        self.pos = np.array(pos, dtype=np.float64)
        self.vel = np.zeros(2, dtype=np.float64)
        self.goal = np.array(goal, dtype=np.float64)
        self.color = color
        self.reached = False


# ─────────────────────────────────────────────────────────────────
# Simulation loop
# ─────────────────────────────────────────────────────────────────

def simulate(
    agents: list[Agent],
    sfm: Social_Force,
    occ_map: np.ndarray,
    origin: tuple,
    resolution: float,
    steps: int,
) -> list[dict]:
    """Run SFM rollout, return per-step snapshots."""
    snapshots = []
    H, W = occ_map.shape
    reach = sfm.reach_dis

    for _ in range(steps):
        positions = np.stack([a.pos for a in agents])
        velocities = np.stack([a.vel for a in agents])
        n_agents = len(agents)

        # Build neighbor lists (within neighbor_radius, excluding self)
        relpos_all = positions[:, None, :] - positions[None, :, :]   # (N, N, 2)
        reldis_all = np.linalg.norm(relpos_all, axis=2)               # (N, N)
        np.fill_diagonal(reldis_all, np.inf)

        for i, a in enumerate(agents):
            if a.reached:
                continue

            mask = reldis_all[i] < sfm.avoid_dis
            nbr_idx = np.nonzero(mask)[0]
            nbr_dis = reldis_all[i, nbr_idx]
            nbr_relpos = -relpos_all[i, nbr_idx]   # from neighbor → agent

            # Pixel coords for EDT lookup
            py, px = world_to_pixel(a.pos, origin, resolution, H)
            py = max(0, min(H - 1, py))
            px = max(0, min(W - 1, px))

            new_vel, _ = sfm.get_action(
                (a.pos, (py, px), a.vel, a.goal),
                (nbr_idx, nbr_dis, nbr_relpos),
            )
            a.vel = np.asarray(new_vel, dtype=np.float64)
            a.pos = a.pos + a.vel * sfm.dt

            # Clamp inside map bounds
            a.pos[0] = np.clip(a.pos[0], 0.1, (W - 1) * resolution - 0.1)
            a.pos[1] = np.clip(a.pos[1], 0.1, (H - 1) * resolution - 0.1)

            if np.linalg.norm(a.goal - a.pos) < reach:
                a.reached = True

        # Snapshot for rendering (velocity is per-frame; do not read a.vel
        # at render time — reached agents freeze and would show a stale arrow)
        snapshots.append({
            "positions": np.stack([a.pos.copy() for a in agents]),
            "velocities": np.stack([a.vel.copy() for a in agents]),
            "reached":   [a.reached for a in agents],
        })

    return snapshots


# ─────────────────────────────────────────────────────────────────
# GIF renderer (PIL-only)
# ─────────────────────────────────────────────────────────────────

VIEW = (-1.0, 21.0)     # metres (x0, x1) = (y0, y1) for square map

AGENT_COLOR = (40, 160, 230)
GOAL_COLOR  = (249, 199, 79)
WALL_COLOR  = (90, 92, 108)
TRAIL_COLOR = (40, 120, 200)
TEXT_COLOR  = (255, 255, 255)


def _load_font(size: int = 13):
    for name in ("DejaVuSans.ttf", "DejaVuSansMono.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def render_gif(
    snapshots: list[dict],
    agents: list[Agent],
    occ_map: np.ndarray,
    resolution: float,
    out_path: Path,
    fps: float = 10.0,
    every: int = 2,
) -> None:
    """Render an animated GIF of the SFM rollout."""
    font = _load_font(12)

    # Pre-render occupancy background
    H, W = occ_map.shape
    bg = np.full((H, W, 3), 30, dtype=np.uint8)
    bg[occ_map > 0] = WALL_COLOR

    # Fit view
    view_lo, view_hi = VIEW
    side_m = view_hi - view_lo
    margin = 40
    px_per_m = (W - 2 * margin) / side_m if side_m > 0 else 10

    def w2p(wx: float, wy: float):
        px = int((wx - view_lo) * px_per_m) + margin
        py = int((view_hi - wy) * px_per_m) + margin
        return px, py

    frames: list[Image.Image] = []
    trails: list[deque[tuple[int, int]]] = [deque(maxlen=60) for _ in agents]

    for fi in range(0, len(snapshots), every):
        snap = snapshots[fi]
        img = Image.fromarray(bg.copy())
        draw = ImageDraw.Draw(img)

        positions = snap["positions"]
        reached = snap["reached"]

        # Trails
        for ai, a in enumerate(agents):
            rp = w2p(float(positions[ai, 0]), float(positions[ai, 1]))
            trails[ai].append(rp)
            if len(trails[ai]) >= 2:
                draw.line(list(trails[ai]), fill=TRAIL_COLOR, width=1)

        # Goals
        for ai, a in enumerate(agents):
            gp = w2p(float(a.goal[0]), float(a.goal[1]))
            s = 4
            draw.polygon(
                [(gp[0] - s, gp[1]), (gp[0], gp[1] - s),
                 (gp[0] + s, gp[1]), (gp[0], gp[1] + s)],
                fill=GOAL_COLOR, outline=(0, 0, 0, 200),
            )

        # Agents
        velocities = snap["velocities"]
        for ai, a in enumerate(agents):
            rp = w2p(float(positions[ai, 0]), float(positions[ai, 1]))
            r = max(3, int(0.35 * px_per_m))
            draw.ellipse(
                (rp[0] - r, rp[1] - r, rp[0] + r, rp[1] + r),
                fill=a.color if not reached[ai] else (120, 120, 130),
                outline=(0, 0, 0, 200), width=1,
            )
            # Velocity arrow (per-frame, from snapshot)
            v = velocities[ai]
            speed = float(np.linalg.norm(v))
            if speed > 0.05:
                scale = 15 / max(speed, 0.5)
                end = (rp[0] + int(v[0] * scale), rp[1] - int(v[1] * scale))
                draw.line([rp, end], fill=(*a.color, 220), width=2)

        # Info
        n_reached = sum(snap["reached"])
        txt = f"step {fi}/{len(snapshots)}  reached={n_reached}/{len(agents)}"
        pad = 3
        bb = draw.textbbox((6, 4), txt, font=font) if hasattr(draw, "textbbox") \
             else (0, 0, len(txt) * 7, 14)
        draw.rectangle((6, 4, bb[2] + 2 * pad + 6, bb[3] * 2), fill=(0, 0, 0, 140))
        draw.text((6 + pad, 4 + pad), txt, fill=TEXT_COLOR, font=font)

        frames.append(img)

    if not frames:
        print("[SFM] No frames to render.")
        return

    out_path.parent.mkdir(parents=True, exist_ok=True)
    dur_ms = int(round(1000.0 / max(fps, 1)))
    quantised = [f.convert("P", palette=Image.Palette.ADAPTIVE) for f in frames]
    quantised[0].save(
        str(out_path), save_all=True, append_images=quantised[1:],
        duration=dur_ms, loop=0, optimize=False,
    )
    kb = out_path.stat().st_size // 1024
    print(f"[SFM] GIF saved -> {out_path}  ({len(frames)} frames @ {fps} fps, {kb} KB)")


# ─────────────────────────────────────────────────────────────────
# CLI / entry point
# ─────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="2D SFM simulation test.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--steps",  type=int, default=600)
    p.add_argument("--agents", type=int, default=6)
    p.add_argument("--dt",     type=float, default=1 / 30.0)
    p.add_argument("--gif-out", default="output/cbf_test/sfm.gif")
    p.add_argument("--headless", action="store_true")
    p.add_argument("--every",  type=int, default=2)
    p.add_argument("--fps",    type=float, default=10.0)
    return p.parse_args()


def make_scenario(n_agents: int) -> list[Agent]:
    """Spawn agents around the perimeter with goals on the opposite side.

    Room is 10m x 10m (world origin (0,0) to (10,10)), walls are 0.25m
    thick (5px at 0.05 res).  Free space is ~0.25..9.75 m; agents are kept
    at least 0.6 m from the walls and from the central obstacle.
    """
    palette = [
        (40, 160, 230), (230, 60, 60), (60, 200, 100), (230, 180, 40),
        (170, 60, 210), (60, 200, 200), (230, 120, 40), (100, 100, 230),
    ]
    agents = []
    rng = np.random.default_rng(42)
    center = np.array([5.0, 5.0])   # room center

    # Keep agents clear of the central box (which spans world 3.5..6.5 m)
    margin_wall = 0.6
    r_min, r_max = 2.5, 4.0

    for i in range(n_agents):
        angle = 2 * math.pi * i / n_agents + rng.uniform(-0.2, 0.2)
        r = rng.uniform(r_min, r_max)
        start = center + r * np.array([math.cos(angle), math.sin(angle)])
        goal  = center - r * np.array([math.cos(angle), math.sin(angle)])
        # Clamp inside the free space
        start = np.clip(start, margin_wall, 10.0 - margin_wall)
        goal  = np.clip(goal,  margin_wall, 10.0 - margin_wall)
        agents.append(Agent(start, goal, palette[i % len(palette)]))
    return agents


def main() -> None:
    args = parse_args()

    occ_map, edt, cfg = make_room_map(size_px=200, resolution=0.05)
    cfg["env"]["dt"] = args.dt

    # Override dt inside SFM
    sfm = Social_Force(edt, cfg)
    sfm.dt = args.dt

    agents = make_scenario(args.agents)
    print(f"[SFM] {len(agents)} agents  steps={args.steps}  dt={args.dt:.4f}s  "
          f"safe_dis={sfm.safe_dis}m  avoid_dis={sfm.avoid_dis}m")
    print(f"      room=10x10m  central obstacle=3x3m  "
          f"starts/goals on a ring r=2.5-4m around centre (5,5)")

    snapshots = simulate(agents, sfm, occ_map,
                         cfg["map"]["origin_xy"], cfg["map"]["resolution"],
                         args.steps)

    n_reached = sum(a.reached for a in agents)
    print(f"[SFM] Done  reached={n_reached}/{len(agents)}")

    render_gif(
        snapshots, agents, occ_map, cfg["map"]["resolution"],
        Path(args.gif_out), fps=args.fps, every=args.every,
    )


if __name__ == "__main__":
    main()
