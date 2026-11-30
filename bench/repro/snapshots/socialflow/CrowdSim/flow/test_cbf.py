"""2D pure-Python simulation test for the MPC-CBF controller.

No IsaacLab / GPU / checkpoint needed — just numpy + matplotlib + casadi
(the latter is already a dependency of ``CBFMPCAgent``).

A unicycle robot navigates to a goal while avoiding moving obstacles.
``CBFMPCAgent`` returns a normalised action on every step; we denormalise it
and integrate the same unicycle dynamics the MPC uses internally.

Usage
-----
    python CrowdSim/flow/test_cbf.py                # run + show plot
    python CrowdSim/flow/test_cbf.py --headless     # save plot, no display
    python CrowdSim/flow/test_cbf.py --steps 600 --cbf-gamma 0.3
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from CrowdSim.mpc.cbf_mpc import CBFMPCAgent


# ─────────────────────────────────────────────────────────────────
# Scenario primitives
# ─────────────────────────────────────────────────────────────────

ROBOT_RADIUS = 0.3   # metres — physical robot body radius
OBSTACLE_RADIUS = 0.3   # metres — default radius for every obstacle


def _to_robot_frame_robot(
    robot_pose: np.ndarray,
    goal_xy: np.ndarray,
    obstacles: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """World → robot-local frame (position + velocity)."""
    rx, ry, yaw = float(robot_pose[0]), float(robot_pose[1]), float(robot_pose[2])
    cos_a, sin_a = math.cos(-yaw), math.sin(-yaw)

    dx, dy = float(goal_xy[0]) - rx, float(goal_xy[1]) - ry
    goal_rel = np.array([dx * cos_a - dy * sin_a,
                         dx * sin_a + dy * cos_a], dtype=np.float64)

    if len(obstacles) == 0:
        return goal_rel, obstacles

    rel = obstacles.astype(np.float64, copy=True)
    ox = obstacles[:, 0] - rx
    oy = obstacles[:, 1] - ry
    rel[:, 0] = ox * cos_a - oy * sin_a
    rel[:, 1] = ox * sin_a + oy * cos_a
    vx, vy = obstacles[:, 2], obstacles[:, 3]
    rel[:, 2] = vx * cos_a - vy * sin_a
    rel[:, 3] = vx * sin_a + vy * cos_a
    return goal_rel, rel


class Obstacle:
    """A circular obstacle moving at constant velocity.

    ``state()`` returns the ``[x, y, vx, vy]`` row that ``CBFMPCAgent`` eats.
    """

    def __init__(self, x: float, y: float, vx: float, vy: float, radius: float = OBSTACLE_RADIUS):
        self.x = float(x)
        self.y = float(y)
        self.vx = float(vx)
        self.vy = float(vy)
        self.radius = float(radius)

    def step(self, dt: float) -> None:
        self.x += self.vx * dt
        self.y += self.vy * dt

    def state(self) -> list[float]:
        return [self.x, self.y, self.vx, self.vy]

    def distance_to(self, px: float, py: float) -> float:
        return math.hypot(self.x - px, self.y - py)


def make_scenario(seed: int = 0, extra_crossers: int = 0):
    """A fixed scene: robot crosses a field of oncoming / crossing obstacles.

    ``extra_crossers`` adds additional randomised obstacles for stress tests.
    Returns (robot_start, goal, obstacles).
    """
    rng = np.random.default_rng(seed)
    robot_start = [0.0, 0.0, 0.0]          # x, y, theta  (facing +x)
    goal = [10.0, 0.0]

    # Deterministic obstacles + a few randomised crossers placed ahead.
    obstacles = [
        Obstacle(4.0, 0.0, 0.0, 0.0),      # static — dead centre, forces a detour
        Obstacle(6.0, 0.6, 0.0, 0.0),      # static — upper pin
        Obstacle(8.0, -0.5, 0.0, 0.0),     # static — lower pin near goal
        Obstacle(3.5, -3.0, 0.0, 0.10),    # walks up into the path
        Obstacle(7.0, 3.5, 0.0, -0.10),    # walks down into the path
    ]
    # Random crossers (3 by default + any extras for stress testing)
    for _ in range(3 + extra_crossers):
        x = float(rng.uniform(2.0, 9.0))
        y = float(rng.uniform(-3.0, 3.0))
        vx = float(rng.uniform(-0.05, 0.05))
        vy = float(rng.uniform(-0.08, 0.08))
        obstacles.append(Obstacle(x, y, vx, vy))

    return robot_start, goal, obstacles


# ─────────────────────────────────────────────────────────────────
# Simulation loop
# ─────────────────────────────────────────────────────────────────

def simulate(
    robot_start: list[float],
    goal: list[float],
    obstacles: list[Obstacle],
    *,
    max_v: float,
    max_w: float,
    dt: float,
    cbf_gamma: float,
    safety_margin: float,
    mpc_horizon: int,
    max_steps: int,
    goal_tolerance: float = 0.75,
    robot_radius: float = ROBOT_RADIUS,
):
    """Run the unicycle + CBF loop.

    Returns a dict with the full trajectory and per-step diagnostics so the
    caller can plot whatever it wants.
    """
    controller = CBFMPCAgent(
        max_linear_vel  = max_v,
        max_angular_vel = max_w,
        robot_radius    = robot_radius,
        safety_margin   = safety_margin,
        cbf_gamma       = cbf_gamma,
        horizon         = mpc_horizon,
        dt              = dt,
    )

    safe_r = robot_radius + safety_margin
    gx, gy = goal
    x, y, theta = robot_start

    # Per-step records
    traj_x: list[float] = [x]
    traj_y: list[float] = [y]
    traj_theta: list[float] = [theta]
    speed: list[float] = [0.0]        # v applied at this step
    yawrate: list[float] = [0.0]      # w applied at this step
    clearance: list[float] = []       # min (dist - safe_r) to any obstacle
    min_dist: list[float] = []        # raw min centre-to-centre distance
    obs_traj: list[list[list[float]]] = []   # per-step obstacle [x, y, radius]
    pred_traj: list[list[float]] = []        # per-step CBF planned path [x0,y0,x1,y1,...]
    solver_failures = 0
    reached = False
    colliding = False

    def _record_obs() -> None:
        obs_traj.append([[o.x, o.y, o.radius] for o in obstacles])

    _record_obs()

    for step in range(max_steps):
        # Clearance at the *current* position (before this step's motion).
        if obstacles:
            dists = [o.distance_to(x, y) for o in obstacles]
            d_min = min(dists)
            min_dist.append(d_min)
            clearance.append(d_min - safe_r)
            if d_min < robot_radius + min(o.radius for o in obstacles):
                colliding = True
        else:
            min_dist.append(float("inf"))
            clearance.append(float("inf"))

        # Stop when we are within goal_tolerance of the goal.
        if math.hypot(gx - x, gy - y) < goal_tolerance:
            reached = True
            break

        # CBF only handles n_obs_max obstacles.  Pass the closest ones so the
        # robot at least reacts to the most relevant hazards.
        obstacles_sorted = sorted(obstacles, key=lambda o: o.distance_to(x, y))
        cbf_obs_world = [o.state() for o in obstacles_sorted[: controller.n_obs_max]]

        # ── Convert to robot-local frame before solving ──────────────
        # Robot ends up at origin facing +x; goal + obstacles are translated
        # and rotated accordingly (velocities included).
        goal_rel, obs_rel = _to_robot_frame_robot(
            np.array([x, y, theta]), goal, np.array(cbf_obs_world),
        )

        # CBF action (normalised).  Pose arg is canonical [0, 0, 0]; the
        # world pose is passed separately for warm-start frame shifting.
        world_pose = np.array([x, y, theta])
        v_norm, w_norm = controller.act(
            np.zeros(3), goal_rel, obs_rel, world_pose=world_pose,
        )
        if v_norm == 0.0 and w_norm == 0.0:
            solver_failures += 1

        # CBF's planned trajectory (warm-start state trajectory) for overlay.
        xopt = getattr(controller, "_prev_x_opt", None)
        if xopt is not None:
            pred_traj.append([float(v) for pt in xopt for v in pt[:2]])
        else:
            pred_traj.append([x, y])

        # Denormalise and integrate the unicycle forward by dt.
        v = v_norm * max_v
        w = w_norm * max_w
        x += v * math.cos(theta) * dt
        y += v * math.sin(theta) * dt
        theta += w * dt

        speed.append(v)
        yawrate.append(w)
        traj_x.append(x)
        traj_y.append(y)
        traj_theta.append(theta)

        # Step the obstacles so they move between CBF calls.
        for o in obstacles:
            o.step(dt)
        _record_obs()

    n = len(traj_x)
    while len(speed) < n:
        speed.append(0.0)
    while len(yawrate) < n:
        yawrate.append(0.0)

    # Trim frame arrays to the common length.
    n_frames = len(obs_traj)

    return {
        "x":          np.array(traj_x),
        "y":          np.array(traj_y),
        "theta":      np.array(traj_theta),
        "speed":      np.array(speed[:n]),
        "yawrate":    np.array(yawrate[:n]),
        "clearance":  np.array(clearance[:n]),
        "min_dist":   np.array(min_dist[:n]),
        "obs_traj":   obs_traj,
        "pred_traj":  pred_traj,
        "clearance_min": float(np.min(clearance)) if clearance else float("inf"),
        "n_steps":    n - 1,
        "n_frames":   n_frames,
        "reached":    reached,
        "colliding":  colliding,
        "solver_failures": solver_failures,
        "safe_r":     safe_r,
        "goal":       goal,
        "robot_start": robot_start,
        "obstacle_radius": robot_radius,
    }


# ─────────────────────────────────────────────────────────────────
# GIF renderer (PIL-only, no matplotlib)
# ─────────────────────────────────────────────────────────────────

# World view window (metres).
VIEW_X0, VIEW_X1 = -1.5, 12.0
VIEW_Y0, VIEW_Y1 = -5.5, 5.5

# Colours
BG_COLOR       = (25, 25, 35)
GRID_COLOR     = (45, 45, 60)
TRAIL_COLOR    = (40, 120, 200)
ROBOT_COLOR    = (40, 160, 230)
GOAL_COLOR     = (249, 199, 79)
OBSTACLE_COLOR = (110, 112, 128)
OBSTACLE_EDGE  = (150, 152, 168)
PRED_COLOR     = (120, 200, 120)
SAFE_RING      = (40, 160, 230)
START_COLOR    = (60, 200, 90)
TEXT_COLOR     = (255, 255, 255)


def _load_font(size: int = 14):
    for name in ("DejaVuSans.ttf", "DejaVuSansMono.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def render_gif(
    result: dict,
    out_path: Path,
    *,
    fps: float = 10.0,
    every: int = 2,
    px_per_m: float = 40.0,
) -> None:
    """Render an animated GIF of the CBF run.

    Frames are sparse (``every``-th sim step) to keep the file manageable.
    Each frame shows: grid, static obstacles, robot trail, the robot with a
    heading arrow + safety ring, the CBF's planned trajectory, the goal, and a
    live text overlay.
    """
    font = _load_font(13)

    view_w = VIEW_X1 - VIEW_X0
    view_h = VIEW_Y1 - VIEW_Y0
    W = max(120, int(round(view_w * px_per_m)))
    H = max(120, int(round(view_h * px_per_m)))

    corner_x = VIEW_X0
    corner_y = VIEW_Y1   # top of image = max y (PIL y grows downward)

    def w2p(wx: float, wy: float):
        px = int(round((wx - corner_x) * px_per_m))
        py = int(round((corner_y - wy) * px_per_m))
        return px, py

    x = result["x"]
    y = result["y"]
    theta = result["theta"]
    speed = result["speed"]
    clearance = result["clearance"]
    obs_traj = result["obs_traj"]
    pred_traj = result["pred_traj"]
    n_frames = result["n_frames"]

    frames: list[Image.Image] = []
    trail: list[tuple[int, int]] = []

    for fi in range(0, n_frames, every):
        img = Image.new("RGB", (W, H), BG_COLOR)
        draw = ImageDraw.Draw(img)

        # ── Grid (1 m) ────────────────────────────────────────────
        for gx in range(int(VIEW_X0) - 1, int(VIEW_X1) + 2):
            pxl, _ = w2p(gx, 0)
            draw.line([(pxl, 0), (pxl, H)], fill=GRID_COLOR, width=1)
        for gy in range(int(VIEW_Y0) - 1, int(VIEW_Y1) + 2):
            _, pyl = w2p(0, gy)
            draw.line([(0, pyl), (W, pyl)], fill=GRID_COLOR, width=1)

        # ── Obstacles at this frame ───────────────────────────────
        for (ox, oy, orad) in obs_traj[fi]:
            op = w2p(ox, oy)
            r = max(3, int(round(orad * px_per_m)))
            draw.ellipse((op[0] - r, op[1] - r, op[0] + r, op[1] + r),
                         fill=OBSTACLE_COLOR, outline=OBSTACLE_EDGE, width=1)

        # ── Goal (gold diamond) ───────────────────────────────────
        gx, gy = result["goal"]
        gp = w2p(gx, gy)
        gs = 6
        draw.polygon(
            [(gp[0], gp[1] - gs), (gp[0] + gs, gp[1]),
             (gp[0], gp[1] + gs), (gp[0] - gs, gp[1])],
            fill=GOAL_COLOR, outline=(0, 0, 0, 200),
        )

        # ── Start (green ring) ────────────────────────────────────
        sx, sy = result["robot_start"][:2]
        sp = w2p(sx, sy)
        sr = 4
        draw.ellipse((sp[0] - sr, sp[1] - sr, sp[0] + sr, sp[1] + sr),
                     outline=START_COLOR, width=2)

        # ── Trail ─────────────────────────────────────────────────
        cx, cy = w2p(float(x[fi]), float(y[fi]))
        trail.append((cx, cy))
        if len(trail) > 400:
            trail.pop(0)
        if len(trail) >= 2:
            draw.line(trail, fill=TRAIL_COLOR, width=2)

        # ── CBF planned trajectory (faint green polyline) ─────────
        # pred_traj was recorded in robot-local frame (CBF solves around
        # the origin) — rotate it back to world frame for display.
        if fi < len(pred_traj):
            flat = pred_traj[fi]
            if len(flat) >= 4:
                yaw = float(result["theta"][fi])
                cos_a, sin_a = math.cos(yaw), math.sin(yaw)
                rx_w, ry_w = float(result["x"][fi]), float(result["y"][fi])
                pts = []
                for k in range(0, len(flat), 2):
                    dx, dy = flat[k], flat[k + 1]
                    wx = rx_w + dx * cos_a - dy * sin_a
                    wy = ry_w + dx * sin_a + dy * cos_a
                    pts.append(w2p(wx, wy))
                if len(pts) >= 2:
                    draw.line(pts, fill=(*PRED_COLOR, 160), width=1)
                    for pp in pts[1:]:
                        draw.ellipse(
                            (pp[0] - 1, pp[1] - 1, pp[0] + 1, pp[1] + 1),
                            fill=PRED_COLOR,
                        )

        # ── Robot radius ring ──────────────────────────────────────
        # Shows the physical robot body (not the inflated safe_r).
        rob_r = max(3, int(round(result["obstacle_radius"] * px_per_m)))
        draw.ellipse(
            (cx - rob_r, cy - rob_r, cx + rob_r, cy + rob_r),
            outline=(*SAFE_RING, 80), width=1,
        )

        # ── Robot body + heading arrow ────────────────────────────
        rbody = max(3, int(round(0.25 * px_per_m)))
        draw.rectangle(
            (cx - rbody, cy - rbody, cx + rbody, cy + rbody),
            fill=ROBOT_COLOR, outline=(0, 0, 0, 200), width=1,
        )
        ti = float(theta[fi])
        axp = (cx + int(rbody * 2.5 * math.cos(ti)),
               cy - int(rbody * 2.5 * math.sin(ti)))
        draw.line([(cx, cy), axp], fill=ROBOT_COLOR, width=2)

        # ── Text overlay ───────────────────────────────────────────
        v_now = float(speed[fi]) if fi < len(speed) else 0.0
        cl_now = float(clearance[fi]) if fi < len(clearance) else float("inf")
        cl_s = f"{cl_now:+.2f}" if math.isfinite(cl_now) else "inf"
        lines = [
            f"step {fi}/{result['n_steps']}",
            f"v={v_now:.2f} m/s",
            f"clearance={cl_s}m",
        ]
        if result["colliding"]:
            lines.append("COLLISION")
        pad = 3
        y_off = 6
        for line in lines:
            bb = draw.textbbox((0, 0), line, font=font) if hasattr(draw, "textbbox") \
                 else (0, 0, len(line) * 8, 14)
            tw = bb[2] - bb[0]
            th = bb[3] - bb[1]
            draw.rectangle((6, y_off, 6 + tw + 2 * pad, y_off + th + 2 * pad),
                           fill=(0, 0, 0, 150))
            draw.text((6 + pad, y_off + pad), line, fill=TEXT_COLOR, font=font)
            y_off += th + 2 * pad + 2

        frames.append(img)

    if not frames:
        print("[CBF] no frames to render.")
        return

    out_path.parent.mkdir(parents=True, exist_ok=True)
    dur_ms = int(round(1000.0 / max(fps, 1)))
    quantized = [f.convert("P", palette=Image.Palette.ADAPTIVE) for f in frames]
    quantized[0].save(
        str(out_path), save_all=True, append_images=quantized[1:],
        duration=dur_ms, loop=0, optimize=False,
    )
    kb = out_path.stat().st_size // 1024
    print(f"[CBF] GIF saved -> {out_path}  ({len(frames)} frames @ {fps} fps, {kb} KB)")


# ─────────────────────────────────────────────────────────────────
# CLI / entry point
# ─────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="2D pure-Python simulation test for the MPC-CBF controller.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--steps",        type=int, default=400,
                   help="Max simulation steps.")
    p.add_argument("--dt",           type=float, default=0.1,
                   help="Simulation timestep (also passed to the CBF).")
    p.add_argument("--max-v",        type=float, default=1.0)
    p.add_argument("--max-w",        type=float, default=1.0)
    p.add_argument("--cbf-gamma",    type=float, default=0.5)
    p.add_argument("--safety-margin", type=float, default=0.3)
    p.add_argument("--mpc-horizon",   type=int,   default=30)
    p.add_argument("--seed",         type=int,   default=0,
                   help="Seed for the random crossers.")
    p.add_argument("--extra-crossers", type=int, default=0,
                   help="Add N extra random obstacles for stress testing.")
    p.add_argument("--gif-out",      default="output/cbf_test/cbf_2d.gif",
                   help="Output GIF path.")
    p.add_argument("--gif-fps",      type=float, default=10.0,
                   help="GIF playback speed.")
    p.add_argument("--gif-every",    type=int,   default=2,
                   help="Render one GIF frame every N sim steps.")
    p.add_argument("--px-per-m",     type=float, default=40.0,
                   help="Pixels per metre (controls GIF resolution).")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    robot_start, goal, obstacles = make_scenario(seed=args.seed, extra_crossers=args.extra_crossers)

    print(f"[CBF] 2D sim: dt={args.dt}  max_v={args.max_v}  max_w={args.max_w}  "
          f"γ={args.cbf_gamma}  horizon={args.mpc_horizon}  "
          f"safe_r={args.safety_margin:.2f}m  steps={args.steps}  "
          f"obstacles={len(obstacles)}")

    result = simulate(
        robot_start, goal, obstacles,
        max_v=args.max_v, max_w=args.max_w, dt=args.dt,
        cbf_gamma=args.cbf_gamma, safety_margin=args.safety_margin,
        mpc_horizon=args.mpc_horizon, max_steps=args.steps,
    )

    print(f"[CBF] done: steps={result['n_steps']}  reached={result['reached']}  "
          f"min_clearance={result['clearance_min']:.2f}m  "
          f"colliding={result['colliding']}  "
          f"solver_failures={result['solver_failures']}")

    render_gif(
        result,
        Path(args.gif_out),
        fps=args.gif_fps,
        every=args.gif_every,
        px_per_m=args.px_per_m,
    )


if __name__ == "__main__":
    main()
