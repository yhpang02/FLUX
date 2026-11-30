"""Collect flow-policy training data using the MPC-CBF controller.

Unlike ``collect_ppo_buffer.py`` (which uses a learned PPO policy),
this script drives the robot with the MPC + Control Barrier Function
controller from ``CrowdSim/mpc/cbf_mpc.py``.  The CBF controller
produces safety-aware trajectories that are qualitatively different from
PPO: it explicitly enforces minimum clearance constraints via CasADi/IPOPT,
resulting in smoother, more legible avoidance manoeuvres.

Parallelism note
---------------
IPOPT is a serial NLP solver.  One ``CBFMPCAgent`` call takes ~50-200 ms,
so running many parallel robots does not help — they would just block each
other.  **Exactly 1 active robot** is used (num_robots=1); the crowd size
(num_humanoids) is preserved from env.yaml so the robot sees the full
multi-humanoid scene.  If you need more data, run multiple instances of
this script with different seeds.

Output format (identical to collect_ppo_buffer.py)::

    {
        "episodes": [
            {"obs": (T, obs_dim), "depth": (T, 224, 224) | None,
             "rgb": (T, 3, 224, 224) | None, "action": (T, 2)},
            ...
        ],
        "meta": { "algorithm": "cbf_mpc", ... }
    }

Usage
-----
Collect training data (no GIF)::

    python CrowdSim/flow/collect_cbf_buffer.py \\
        --headless \\
        --collect-steps 10000 \\
        --output-dir output/collect_buffer/cbf

Quick visual check — collect 200 steps and generate a GIF::

    python CrowdSim/flow/collect_cbf_buffer.py \\
        --headless \\
        --collect-steps 200 \\
        --gif-out output/collect_buffer/cbf/preview/run.gif

Continue collecting data but only record the first 400 steps for the GIF::

    python CrowdSim/flow/collect_cbf_buffer.py \\
        --headless \\
        --collect-steps 5000 \\
        --gif-out output/collect_buffer/cbf/preview/run.gif \\
        --gif-steps 400

GIF contents
------------
- Blue square + arrow     : robot position and heading
- Faint blue circle       : CBF barrier radius (0.3 m) around robot
- Blue trail              : path history (last 80 frames)
- Gold diamond            : current goal
- Gold dashed circle      : goal_tolerance radius (0.75 m) — robot must enter
                            this zone to succeed
- Grey dots               : humanoids (dynamic obstacles)
- Top-left text           : CBF output  ``v=0.82  ω=-0.31``

What to look for:

- Robot moves toward goal → CBF is converging
- Robot detours around humanoids → CBF constraint is active
- Robot stops just outside goal circle → goal too close to a static obstacle
  (the barrier radius prevents entering the tolerance zone)
- ``v ≈ 0`` or oscillates rapidly → solver instability
  (try reducing ``--cbf-gamma`` or ``--mpc-horizon``)
"""

from __future__ import annotations

import argparse
import math
import os
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from protomotions.utils.simulator_imports import import_simulator_before_torch  # noqa: E402
AppLauncher = import_simulator_before_torch("isaaclab")

import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_float32_matmul_precision("high")

from CrowdSim.utils.config_loader import cfg_path as _cfg_path, load_config  # noqa: E402
from CrowdSim.world.builder import build_env  # noqa: E402
from CrowdSim.tools import panel_render  # noqa: E402

from CrowdSim.mpc.cbf_mpc import CBFMPCAgent  # noqa: E402


def cfg_path(p: str) -> Path:
    return _cfg_path(p, PROJECT_ROOT)


# ─────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────

ROBOT_RADIUS = 0.3   # metres — physical robot body radius


# ─────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────

class FixedPeriodControlClock:
    """Run a slower controller without drift on the simulation clock."""

    def __init__(self, period: float, simulation_dt: float) -> None:
        self.period = float(period)
        self.simulation_dt = float(simulation_dt)
        if self.period <= 0.0 or self.simulation_dt <= 0.0:
            raise ValueError("control period and simulation dt must be positive")
        self.remaining = 0.0

    def step(self, *, force: bool = False) -> bool:
        due = force or self.remaining <= 1.0e-9
        if force:
            self.remaining = self.period
        elif due:
            self.remaining += self.period
        self.remaining -= self.simulation_dt
        return due


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Collect CFM training data with MPC-CBF controller.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--env-config",     default="CrowdSim/config/collect/cbf.yaml")
    # ── All runtime params default to None and fall back to the yaml
    #    (see navigation.cbf, collection, gif, wandb sections) so this
    #    script can be launched with zero flags for the common case.
    #    CLI values are overrides for quick experiments.
    p.add_argument("--headless",       action="store_true", default=None)
    p.add_argument("--collect-steps",  type=int, default=None)
    p.add_argument("--min-episode-len",type=int, default=None)
    p.add_argument("--only-success",   action="store_true", default=None)
    p.add_argument("--output-dir",     default=None)
    p.add_argument("--no-wandb",       dest="disable_wandb",
                   action="store_true", default=None)
    # CBF tuning knobs.
    p.add_argument("--cbf-gamma",      type=float, default=None)
    p.add_argument("--safety-margin",  type=float, default=None)
    p.add_argument("--mpc-horizon",    type=int,   default=None)
    p.add_argument("--cbf-horizon",    type=int,   default=None,
                   help="Steps enforcing CBF constraints (default: navigation.cbf.cbf_horizon).")
    p.add_argument("--mpc-dt",         type=float, default=None,
                   help="MPC timestep in seconds (default: navigation.cbf.dt).")
    p.add_argument("--static-obstacles", action="store_true", default=None)
    # GIF preview (per-episode full-panel: bird's-eye + RGB + depth + obs + action).
    p.add_argument("--gif-out",        default=None)
    p.add_argument("--gif-fps",        type=float, default=None)
    p.add_argument("--gif-every-episodes", type=int, default=None,
                   help="Render a full-panel GIF every N completed episodes.")
    return p.parse_args()


# ─────────────────────────────────────────────────────────────────
# World-frame state extraction helpers
# ─────────────────────────────────────────────────────────────────

# ─────────────────────────────────────────────────────────────────
# Minimal GIF renderer (PIL-only, no matplotlib dependency)
# ─────────────────────────────────────────────────────────────────

# ─────────────────────────────────────────────────────────────────
# GIF rendering is unified in CrowdSim.tools.panel_render (bird's-eye +
# RGB + depth + obs + action, per episode, every frame).  Real-time
# collection triggers one full-panel GIF every ``gif_every_episodes``
# completed episodes (see the episode-finalize block in collect()).
# ─────────────────────────────────────────────────────────────────


def _to_robot_frame(
    robot_pose: np.ndarray,
    goal_xy: np.ndarray,
    obstacles: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Express goal + obstacles in the robot's local frame.

    Robot ends up at the origin facing +x (heading 0).  Velocities are
    rotated too so the CBF sees the correct relative motion.

    Returns (goal_rel, obstacles_rel) — robot_pose is implied [0, 0, 0].
    """
    rx, ry, yaw = float(robot_pose[0]), float(robot_pose[1]), float(robot_pose[2])
    cos_a, sin_a = math.cos(-yaw), math.sin(-yaw)   # world → robot rotation

    # Goal: translate then rotate.
    dx, dy = float(goal_xy[0]) - rx, float(goal_xy[1]) - ry
    goal_rel = np.array([dx * cos_a - dy * sin_a,
                         dx * sin_a + dy * cos_a], dtype=np.float64)

    # Obstacles: translate, rotate position AND velocity.
    if len(obstacles) == 0:
        return goal_rel, obstacles

    rel = obstacles.astype(np.float64, copy=True)
    ox = obstacles[:, 0] - rx
    oy = obstacles[:, 1] - ry
    rel[:, 0] = ox * cos_a - oy * sin_a
    rel[:, 1] = ox * sin_a + oy * cos_a
    vx = obstacles[:, 2]
    vy = obstacles[:, 3]
    rel[:, 2] = vx * cos_a - vy * sin_a
    rel[:, 3] = vx * sin_a + vy * cos_a
    return goal_rel, rel


def sample_static_obstacles(
    nav_manager,
    robot_xy: np.ndarray,
    radius: float = 3.5,
    n_max: int = 5,
    cluster_res: float = 0.5,
) -> np.ndarray:
    """Sample representative static obstacle positions from the occupancy map.

    Scans a square region of ``radius`` metres around the robot in the
    obstacle map, collects occupied pixel centres, clusters nearby pixels
    into representative points (so a contiguous wall becomes one obstacle,
    not hundreds), then returns the ``n_max`` closest ones to the robot.

    Returns
    -------
    static_obs : (K, 4) float  [[x, y, 0, 0], ...]  vx=vy=0,  K <= n_max
    """
    occ_map = nav_manager.obstacle_map           # (H_px, W_px) uint8, 1=obstacle
    res     = nav_manager.config.map_resolution  # metres / pixel
    task    = nav_manager.task

    # Robot pixel location
    robot_pyx = task.world_to_pixel(robot_xy)    # (pixel_y, pixel_x)
    r_py, r_px = int(robot_pyx[0]), int(robot_pyx[1])

    # Bounding box in pixel space
    half_px = max(1, int(round(radius / res)))
    h_px, w_px = occ_map.shape
    y0 = max(0,    r_py - half_px)
    y1 = min(h_px, r_py + half_px + 1)
    x0 = max(0,    r_px - half_px)
    x1 = min(w_px, r_px + half_px + 1)

    patch = occ_map[y0:y1, x0:x1]               # local obstacle crop
    ys, xs = np.nonzero(patch)                   # occupied pixel indices (local)

    if ys.size == 0:
        return np.zeros((0, 4), dtype=np.float32)

    # ── Vectorised pixel → world conversion ───────────────────────
    # Avoids a Python for-loop over every pixel (10-50x faster).
    global_ys = (ys + y0).astype(np.float32)
    global_xs = (xs + x0).astype(np.float32)
    origin_x, origin_y = nav_manager.config.map_origin_xy
    world_x = origin_x + global_xs * res
    world_y = origin_y + (task.height - 1 - global_ys) * res
    world_pts = np.stack([world_x, world_y], axis=1)   # (M, 2)

    # ── Cluster nearby pixels into representative points ─────────
    # Connected wall pixels should become *one* obstacle, not many.
    # Bin world points into a coarse grid of ``cluster_res`` metres and
    # keep the centroid of each occupied cell.
    if cluster_res > 0 and len(world_pts) > n_max:
        cell_x = np.floor(world_pts[:, 0] / cluster_res).astype(np.int64)
        cell_y = np.floor(world_pts[:, 1] / cluster_res).astype(np.int64)
        # Unique cells via a composite 1D key (assumes map < 10^5 m).
        key = cell_x * 100_000 + cell_y
        _, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
        n_clusters = len(cnt)
        centroids = np.zeros((n_clusters, 2), dtype=np.float32)
        np.add.at(centroids, inv, world_pts)
        centroids /= cnt[:, None]
        world_pts = centroids

    # Keep only the n_max closest (most relevant for near-term avoidance)
    if len(world_pts) > n_max:
        dists = np.linalg.norm(world_pts - robot_xy, axis=1)
        idx   = np.argpartition(dists, n_max)[:n_max]
        world_pts = world_pts[idx]

    zeros = np.zeros((len(world_pts), 2), dtype=np.float32)
    return np.concatenate([world_pts, zeros], axis=1)


def get_world_state(
    nav_manager,
    n_static: int = 4,
    static_obs: bool = False,
    n_obs_max: int = 10,
):
    """Return robot pose, goal, and obstacles (dynamic + static) in world frame.

    Pools dynamic (humanoids) and static (map) obstacles together, then keeps
    the closest ``n_obs_max``.  This matches the selection policy used by the
    2D test in ``CrowdSim/flow/test_cbf.py`` — a far obstacle, whether
    humanoid or wall, is (correctly) dominated by any nearer one for
    near-term avoidance.

    Returns
    -------
    robot_pose : (3,) float  [x, y, yaw]
    goal_pos   : (2,) float  [gx, gy]
    obstacles  : (K, 4) float  [[x, y, vx, vy], ...]  K ≤ n_obs_max
    hum_pos    : (num_h, 2) float  world xy of ALL humanoids (untruncated,
                 for bird's-eye visualization; ``obstacles`` above is pooled
                 and truncated to n_obs_max).
    """
    positions, velocities = nav_manager._read_agent_state()  # (N_agents, 2) each

    num_h     = nav_manager.config.num_humanoids
    robot_pos = positions[num_h].astype(float)       # (2,)
    robot_yaw = float(nav_manager.robot_yaws()[0])
    robot_pose = np.array([robot_pos[0], robot_pos[1], robot_yaw], dtype=float)

    goal_xy = nav_manager.goals_xy[num_h].astype(float)  # (2,)

    # ── Dynamic obstacles (humanoids) ────────────────────────────
    hum_pos = positions[:num_h].astype(float)
    hum_vel = velocities[:num_h].astype(float)
    dynamic_obs = np.concatenate([hum_pos, hum_vel], axis=1)  # (num_h, 4)

    # ── Static obstacles (from occupancy map) ────────────────────
    static_obs_arr = sample_static_obstacles(
        nav_manager,
        robot_xy = robot_pos,
        radius   = 3.5,          # scan 3.5 m around the robot
        n_max    = n_static,
    )   if static_obs else np.zeros((0, 4), dtype=np.float32)   # (K, 4)

    # ── Pool + keep nearest n_obs_max (same as 2D test) ──────────
    # A nearer obstacle always matters more than a farther one regardless
    # of type.  n_obs_max is passed in from the caller (CBF agent's limit).
    if len(static_obs_arr) > 0:
        all_obs = np.concatenate([dynamic_obs, static_obs_arr], axis=0)
    else:
        all_obs = dynamic_obs

    if len(all_obs) > n_obs_max:
        all_pos = all_obs[:, :2]
        dists   = np.linalg.norm(all_pos - robot_pos, axis=1)
        idx     = np.argpartition(dists, n_obs_max)[:n_obs_max]
        all_obs = all_obs[idx]

    obstacles = all_obs

    return robot_pose, goal_xy, obstacles, hum_pos


# ─────────────────────────────────────────────────────────────────
# Checkpoint helpers — flush / merge episode shards
# ─────────────────────────────────────────────────────────────────

_CKPT_FILENAME = "ckpt_latest.pt"


def _flush_checkpoint(checkpoint_dir: Path, new_episodes: list[dict]) -> None:
    """Append ``new_episodes`` to the single on-disk checkpoint.

    Only one shard is kept on disk at a time.  Each flush reads the existing
    list (if any), extends it with the new episodes (already on CPU), and
    overwrites the file.  This keeps peak disk usage to ~one checkpoint's
    worth instead of one file per flush.
    """
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    path = checkpoint_dir / _CKPT_FILENAME

    # Load existing episodes on CPU (skip if first flush).
    if path.exists():
        existing = torch.load(path, weights_only=False)
    else:
        existing = []

    # new_episodes were already moved to CPU by the caller.
    existing.extend(new_episodes)
    torch.save(existing, path)

    kb = path.stat().st_size // 1024
    mb = kb / 1024
    print(f"[CBF] Checkpoint updated → {path.name}  ({len(existing)} eps total, {mb:.1f} MB)")


def _load_latest_checkpoint(checkpoint_dir: Path) -> list[dict]:
    """Load the single checkpoint file; [] if missing."""
    path = checkpoint_dir / _CKPT_FILENAME
    if not path.exists():
        return []
    return torch.load(path, weights_only=False)


_CKPT_PREFIX = "ckpt_"


def _payload_nbytes(value) -> int:
    if isinstance(value, torch.Tensor):
        return value.numel() * value.element_size()
    if isinstance(value, np.ndarray):
        return value.nbytes
    if isinstance(value, dict):
        return sum(_payload_nbytes(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return sum(_payload_nbytes(item) for item in value)
    return 0


def _atomic_torch_save(payload, path: Path) -> None:
    """Crash-safe save matching the current PPO collector."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    estimated = max(int(_payload_nbytes(payload) * 1.10), 64 * 1024**2)
    free = shutil.disk_usage(path.parent).free
    if free < estimated:
        raise RuntimeError(
            "Insufficient disk space for CBF buffer checkpoint: "
            f"need approximately {estimated / 1024**3:.2f} GiB, "
            f"available {free / 1024**3:.2f} GiB in {path.parent}."
        )
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    except Exception as error:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass
        raise RuntimeError(
            f"Failed to write CBF buffer checkpoint {path}; existing shards "
            "remain recoverable."
        ) from error


def _flush_checkpoint_shard(
    checkpoint_dir: Path, new_episodes: list[dict]
) -> None:
    """Atomically append one shard without rewriting recovery history."""
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    existing_ids = [
        int(path.stem.removeprefix(_CKPT_PREFIX))
        for path in checkpoint_dir.glob(f"{_CKPT_PREFIX}[0-9]*.pt")
        if path.stem.removeprefix(_CKPT_PREFIX).isdigit()
    ]
    shard_id = max(existing_ids, default=0) + 1
    path = checkpoint_dir / f"{_CKPT_PREFIX}{shard_id:06d}.pt"
    _atomic_torch_save(new_episodes, path)
    print(
        f"[CBF] Checkpoint shard saved: {path.name} "
        f"({len(new_episodes)} eps, {path.stat().st_size / 1024**2:.1f} MB)"
    )


def _load_checkpoint_shards(checkpoint_dir: Path) -> list[dict]:
    """Load a legacy checkpoint followed by all append-only shards."""
    episodes: list[dict] = []
    legacy = checkpoint_dir / _CKPT_FILENAME
    if legacy.exists():
        episodes.extend(torch.load(legacy, weights_only=False))
    for path in sorted(checkpoint_dir.glob(f"{_CKPT_PREFIX}[0-9]*.pt")):
        episodes.extend(torch.load(path, weights_only=False))
    return episodes


# ─────────────────────────────────────────────────────────────────
# Main collection loop
# ─────────────────────────────────────────────────────────────────

def _render_episode_gif(episode_dict, birdseye, gif_base, fps, *,
                        ep_idx, wandb_run, wandb_step):
    """Render one episode's full-panel GIF via the shared renderer + upload.

    Thin wrapper around ``panel_render.render_episode_gif`` so the call site
    stays terse.  (``scale`` from the old renderer is no longer applied — the
    unified panel uses a fixed tile size.)
    """
    panel_render.render_episode_gif(
        episode_dict, birdseye, gif_base, fps,
        ep_idx=ep_idx, wandb_run=wandb_run, wandb_step=wandb_step,
    )


def collect(
    config: dict,
    headless: bool,
    collect_steps: int,
    min_episode_len: int,
    only_success: bool,
    cbf_gamma: float,
    mpc_horizon: int,
    n_obs_max: int = 5,
    cbf_horizon: int = 5,
    mpc_dt: float = 0.1,
    control_period: float = 0.1,
    safety_margin: float = 0.3,
    static_obs: bool = False,
    gif_out: "str | None" = None,
    gif_fps: float = 7.5,
    gif_every_episodes: int = 50,
    wandb_run=None,
    checkpoint_dir: Path | None = None,
    checkpoint_every: int = 5,
) -> dict:
    """Run MPC-CBF rollout and return per-episode data."""
    # ── Ensure goals are reachable by the CBF controller ─────────
    # A* uses planning_clearance to sample valid goal positions.
    # CBF enforces d >= robot_radius(0.3m) from every obstacle, and the
    # robot must get within goal_tolerance(0.75m) to succeed.
    # Required clearance: robot_radius + goal_tolerance + margin = ~1.5m.
    # Default planning_clearance=0.5m is too small → goals near obstacles
    # are physically unreachable, causing every episode to time out.
    import copy as _copy
    config = _copy.deepcopy(config)
    nav_cfg = config.setdefault("navigation", {})
    robot_radius = float(
        nav_cfg.get("local", {}).get("agent_radius", ROBOT_RADIUS)
    )
    _path_cfg = config.setdefault("navigation", {}).setdefault("path", {})
    cbf_min_clearance = 1.5   # metres — must be > robot_radius + goal_tolerance
    if float(_path_cfg.get("planning_clearance", 0)) < cbf_min_clearance:
        print(f"[CBF] Overriding planning_clearance "
              f"{_path_cfg.get('planning_clearance', '?')} → {cbf_min_clearance}m "
              f"(ensures goals are reachable with barrier radius=0.3m)")
        _path_cfg["planning_clearance"] = cbf_min_clearance

    # ── Build env ───────────────────────────────────────────────
    # CBF is serial (IPOPT single-threaded), so exactly 1 active robot.
    # But the crowd size (num_humanoids) is preserved: num_envs =
    # max(num_humanoids, 1) so the robot (env 0) sees all humanoids via the
    # shared positions array, while extra envs hold frozen humanoid slots.
    nav_cfg["num_robots"] = 1
    n_h = int(nav_cfg.get("num_humanoids", 1))
    cbf_num_envs = max(n_h, 1)
    result = build_env(config, num_envs=cbf_num_envs, headless=headless)
    if result is None:
        raise RuntimeError("CrowdSim environment initialization failed")
    env, agent, nav_manager, runtime = result

    assert nav_manager.config.num_robots == 1, (
        "CBF collection requires exactly 1 robot.  "
        "Set num_robots=1 in your env config."
    )

    # ── Instantiate MPC-CBF controller ───────────────────────────
    max_v  = float(nav_manager.config.rl_max_linear_velocity)
    max_w  = float(nav_manager.config.rl_max_angular_velocity)
    env_dt = 1.0 / float(nav_manager.config.update_hz)
    if abs(mpc_dt - control_period) / control_period > 0.05:
        raise ValueError(
            f"CBF MPC dt ({mpc_dt:.4f}s) must match control_period "
            f"({control_period:.4f}s)"
        )
    control_clock = FixedPeriodControlClock(control_period, env_dt)

    controller = CBFMPCAgent(
        max_linear_vel  = max_v,
        max_angular_vel = max_w,
        robot_radius    = robot_radius,
        safety_margin   = safety_margin,
        cbf_gamma       = cbf_gamma,
        horizon         = mpc_horizon,
        cbf_horizon     = cbf_horizon,
        dt              = mpc_dt,
        n_obs_max       = n_obs_max,
    )
    print(f"[CBF] Controller ready  max_v={max_v}  max_w={max_w}  "
          f"γ={cbf_gamma}  safe_r={robot_radius+safety_margin:.2f}m  horizon={mpc_horizon}  "
          f"dt={mpc_dt:.4f}s")

    camera_enabled = bool(
        nav_manager.config.rl_depth_enabled
        or nav_manager.config.rl_rgb_enabled
    )

    def render_camera() -> None:
        if not camera_enabled:
            return
        simulator = getattr(env, "simulator", None)
        sim_context = getattr(simulator, "_sim", None)
        if sim_context is None:
            raise RuntimeError(
                "RGB/depth collection requires an Isaac Sim rendering context."
            )
        sim_context.render()

    # ── Episode accumulators ──────────────────────────────────────
    live_steps:         list[dict]  = []
    completed_episodes: list[dict]  = []

    done_indices   = None
    total_episodes = 0
    total_goals    = 0
    discarded      = 0
    solver_failures = 0
    dep_cpu        = None   # set inside loop; initialised here to avoid NameError

    # ── Per-episode GIF rendering (unified panel: bird's-eye + RGB + depth +
    # obs + action, every frame).  Built once from the nav config so the
    # bird's-eye background loads only once.  Triggered every
    # ``gif_every_episodes`` completed episodes — renders the just-finished
    # episode, saves to ``gif_out`` dir, uploads to wandb.
    gif_path = Path(gif_out) if gif_out else None
    record_gif = gif_path is not None
    birdseye = None
    if record_gif:
        birdseye = panel_render.BirdseyeRenderer(
            map_path=str(getattr(nav_manager.config, "map_path", "") or ""),
            origin=getattr(nav_manager.config, "map_origin_xy", (0.0, 0.0)),
            resolution=float(getattr(nav_manager.config, "map_resolution", 0.05)),
            tile_px=320, robot_radius=robot_radius,
            goal_tolerance=float(getattr(nav_manager.config, "goal_tolerance", 0.75)),
        )
        if not birdseye.has_map:
            print(f"[CBF] GIF: occupancy map not found — bird's-eye panel will "
                  f"show a placeholder.")
    completed_episode_count = 0   # episodes that made it into the buffer

    t0 = time.time()
    robot_reset_since_render = False
    force_control = True
    action_norm = np.zeros(2, dtype=np.float32)

    print(f"[CBF] Rolling out {collect_steps} steps (1 env) …"
          + (f"  full-panel GIF every {gif_every_episodes} episodes" if record_gif else ""))

    for step in range(collect_steps):

        # ── 1. Humanoid (MaskedMimic) policy step ────────────────
        humanoid_reset = step == 0 or (
            done_indices is not None and len(done_indices) > 0
        )
        env_obs, _ = env.reset(done_indices)
        if humanoid_reset or robot_reset_since_render:
            render_camera()
        robot_reset_since_render = False
        env_obs    = agent.add_agent_info_to_obs(env_obs)
        obs_td     = agent.obs_dict_to_tensordict(env_obs)
        with torch.no_grad():
            model_outs      = agent.model(obs_td)
            humanoid_action = model_outs.get("mean_action", model_outs["action"])

        # ── 2. Get RL observation (stored in buffer, same as PPO) ─
        robot_obs, robot_neighbors, neighbor_mask, robot_depth, robot_map = nav_manager.get_robot_rl_observations()
        # RGB is cached on _robot_last_rgb (filled inside the call above) and
        # read here for the buffer only — the CBF controller never consumes it.
        robot_rgb = getattr(nav_manager, "_robot_last_rgb", None)

        # ── 3. CBF action (robot-relative geometry) ───────────────
        robot_pose, goal_pos, obstacles, hum_pos = get_world_state(
            nav_manager, static_obs=static_obs, n_obs_max=controller.n_obs_max,
        )
        control_tick = control_clock.step(force=force_control)
        force_control = False
        if control_tick:
            # Solve every control_period and hold the command on intervening
            # 30 Hz simulation steps.
            goal_rel, obs_rel = _to_robot_frame(robot_pose, goal_pos, obstacles)
            v_norm, w_norm = controller.act(
                np.zeros(3), goal_rel, obs_rel, world_pose=robot_pose,
            )
            if not controller.last_solve_success:
                solver_failures += 1
            action_norm = np.array([v_norm, w_norm], dtype=np.float32)

        # action tensor shape (1, 2) to match nav_manager expectations
        action_tensor = torch.from_numpy(action_norm).unsqueeze(0)

        # ── 4. Step world ─────────────────────────────────────────
        nav_manager.set_robot_rl_actions(action_tensor)
        _, _, dones, _, _ = env.step(humanoid_action)
        render_camera()
        _, _, robot_done, info, _, _, _, _ = nav_manager.get_robot_rl_feedback()
        done_indices = dones.nonzero(as_tuple=False).squeeze(-1)

        # ── 5. Accumulate step ────────────────────────────────────
        # Read from nav_manager._robot_rl_actions (already clipped to [0,1]/[-1,1]
        # by set_robot_rl_actions) BEFORE reset so we don't get the zeroed value.
        # Consistent with collect_ppo_buffer.py which also reads before reset.
        # Store 224² normalized depth as float16; training converts it back to
        # float32 before visual encoding.
        dep_cpu = (
            robot_depth.to(device="cpu", dtype=torch.float16)
            if robot_depth is not None else None
        )
        map_cpu = robot_map.cpu() if robot_map is not None else None
        # _read_camera_rgb already returns uint8 (N,3,S,S) [0,255]; just move
        # to CPU.  (Previously multiplied by 255 here, but that assumed a
        # float [0,1] input — now rgb is pre-converted in nav_manager.)
        rgb_cpu = robot_rgb.cpu() if robot_rgb is not None else None
        action_stored = torch.as_tensor(
            nav_manager._robot_rl_actions.copy(), dtype=torch.float32
        )
        live_steps.append({
            "obs":    robot_obs.cpu()[0],                   # (robot_rl_obs_dim,) = vector only
            "neighbors": robot_neighbors.cpu()[0],
            "neighbor_mask": neighbor_mask.cpu()[0],
            "depth":  dep_cpu[0] if dep_cpu is not None else None,  # (224,224) | None
            "map":    map_cpu[0] if map_cpu is not None else None,  # (24,24) | None
            "rgb":    rgb_cpu[0] if rgb_cpu is not None else None,  # (3,224,224) | None
            "action": action_stored[0],                     # (2,)  v_lin ∈ [0,1]
            # World-frame state for offline + real-time bird's-eye visualization
            # (synced with obs/depth/rgb/action at the SAME step).  numpy on CPU
            # so no GPU sync / no .cpu() needed in the checkpoint flush path.
            # CBF is single-robot: all_robot_* carry just the one robot.
            "world": {
                "robot_xy":       np.array(robot_pose[:2], dtype=np.float32),        # (2,)
                "yaw":            np.float32(robot_pose[2]),                         # scalar
                "goal_xy":        np.asarray(goal_pos, dtype=np.float32),            # (2,)
                "hum_xys":        np.asarray(hum_pos, dtype=np.float32),             # (num_h, 2)
                "all_robot_xys":  np.array(robot_pose[:2], dtype=np.float32)[None],  # (1, 2)
                "all_robot_yaws": np.array([robot_pose[2]], dtype=np.float32),       # (1,)
                "focal_idx":      0,
            },
        })

        # ── 6. Episode boundary — finalize BEFORE reset ────────────
        # robot_done / info are clones from get_robot_rl_feedback(), so they
        # are safe to read after reset too, but we finalize first (matching
        # collect_ppo_buffer.py) so the live_steps we just appended belong to
        # the ending episode, then reset teleports the robot to a fresh start.
        robot_done_np  = robot_done.detach().cpu().numpy() if hasattr(robot_done, "detach") \
                         else np.asarray(robot_done)
        reached_np     = info.get("reached", None) if isinstance(info, dict) else None

        if robot_done_np[0]:
            # Optional success filter
            is_success = reached_np is not None and bool(reached_np[0])
            if only_success and not is_success:
                discarded += 1
                live_steps = []
                total_episodes += 1
            elif len(live_steps) >= min_episode_len:
                ep_obs = torch.stack([s["obs"]    for s in live_steps])
                ep_act = torch.stack([s["action"] for s in live_steps])
                ep_dep = torch.stack([s["depth"]  for s in live_steps]) \
                         if dep_cpu is not None else None
                ep_map = (torch.stack([s["map"] for s in live_steps])
                          if map_cpu is not None and live_steps[0].get("map") is not None
                          else None)
                ep_rgb = (torch.stack([s["rgb"] for s in live_steps])
                          if rgb_cpu is not None and live_steps[0].get("rgb") is not None
                          else None)
                ep_world = panel_render.stack_world(live_steps)
                episode_dict = {
                    "obs":    ep_obs,
                    "neighbors": torch.stack([s["neighbors"] for s in live_steps]),
                    "neighbor_mask": torch.stack([s["neighbor_mask"] for s in live_steps]),
                    "depth":  ep_dep,
                    "map":    ep_map,
                    "rgb":    ep_rgb,
                    "action": ep_act,
                    "world":  ep_world,
                }
                completed_episodes.append(episode_dict)
                total_episodes += 1
                if reached_np is not None and bool(reached_np[0]):
                    total_goals += 1
                # ── Per-episode full-panel GIF (every N completed episodes) ─
                # Renders the just-finished episode with the unified layout
                # (bird's-eye + RGB + depth + obs + action, every frame) and
                # uploads to wandb.  Capped by gif_every_episodes so a long
                # collection run only emits a few GIFs.
                completed_episode_count += 1
                if record_gif and completed_episode_count % gif_every_episodes == 0:
                    _render_episode_gif(
                        episode_dict, birdseye, gif_path, gif_fps,
                        ep_idx=total_episodes - 1, wandb_run=wandb_run,
                        wandb_step=step + 1,
                    )
                live_steps = []
            else:
                discarded += 1
                live_steps = []
                total_episodes += 1

            # Reset CBF warm-start when episode ends
            controller.reset()
            force_control = True

            # ── Memory-aware checkpoint: flush completed episodes to disk ─
            # RGB data is ~150 KB/frame; with many episodes in memory this
            # quickly exhausts RAM + GPU VRAM.  Flush to the single on-disk
            # checkpoint every `checkpoint_every` episodes and free the
            # tensors.  Only one shard is kept — each flush reads, appends,
            # and overwrites.
            if (checkpoint_dir is not None
                    and len(completed_episodes) >= checkpoint_every):
                import gc
                # Move everything off the GPU before the flush frees memory.
                for _ep in completed_episodes:
                    for _t in _ep.values():
                        if isinstance(_t, torch.Tensor):
                            _t.cpu()
                _flush_checkpoint_shard(checkpoint_dir, completed_episodes)
                completed_episodes.clear()
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        # Reset AFTER finalizing the episode — robot teleports to new start/goal.
        # Without this call the robot stays at the old goal and CBF keeps
        # outputting near-zero velocity → robot never actually stops.
        nav_manager.reset_robot_rl_episodes(robot_done)
        robot_reset_since_render = bool(robot_done_np.any())

        # ── 7. Progress ───────────────────────────────────────────
        if (step + 1) % 500 == 0:
            sr = (total_goals / max(total_episodes, 1)) * 100
            elapsed = time.time() - t0
            print(f"  step {step+1}/{collect_steps}  "
                  f"episodes={total_episodes}  completed={len(completed_episodes)}  "
                  f"goal_rate={sr:.1f}%  solver_fail={solver_failures}  "
                  f"elapsed={elapsed:.0f}s")

            if wandb_run is not None:
                wandb_run.log({
                    "collect/steps":        step + 1,
                    "collect/episodes":     total_episodes,
                    "collect/completed":    len(completed_episodes),
                    "collect/goal_rate":    sr,
                    "collect/solver_fail":  solver_failures,
                }, step=step + 1)

        # (Per-episode GIFs are emitted from the episode-finalize block above,
        # not on a step cadence — see completed_episode_count / gif_every_episodes.)

    # ── Finalize any incomplete episode ──────────────────────────
    # A live tail is non-terminal and therefore not a successful episode.
    if len(live_steps) >= min_episode_len and not only_success:
        completed_episodes.append({
            "obs":    torch.stack([s["obs"]    for s in live_steps]),
            "neighbors": torch.stack([s["neighbors"] for s in live_steps]),
            "neighbor_mask": torch.stack([s["neighbor_mask"] for s in live_steps]),
            "depth":  torch.stack([s["depth"]  for s in live_steps]) if dep_cpu is not None else None,
            "map":    (torch.stack([s["map"] for s in live_steps])
                       if map_cpu is not None and live_steps[0].get("map") is not None else None),
            "rgb":    (torch.stack([s["rgb"] for s in live_steps])
                       if rgb_cpu is not None and live_steps[0].get("rgb") is not None else None),
            "action": torch.stack([s["action"] for s in live_steps]),
            "world":  panel_render.stack_world(live_steps),
        })
    elif len(live_steps) > 0:
        discarded += 1

    # ── Flush any remaining episodes to the single checkpoint ───
    if checkpoint_dir is not None and completed_episodes:
        import gc
        for _ep in completed_episodes:
            for _t in _ep.values():
                if isinstance(_t, torch.Tensor):
                    _t.cpu()
        _flush_checkpoint_shard(checkpoint_dir, completed_episodes)
        completed_episodes.clear()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ── Load the final merged buffer from the single checkpoint ──
    if checkpoint_dir is not None:
        merged_episodes = _load_checkpoint_shards(checkpoint_dir)
    else:
        merged_episodes = list(completed_episodes)

    elapsed = time.time() - t0
    sr = (total_goals / max(total_episodes, 1)) * 100
    total_steps = sum(ep["obs"].shape[0] for ep in merged_episodes)
    final_goal_rate = sr

    print(f"[CBF] Done  {elapsed:.0f}s  {total_steps:,} steps  "
          f"{len(merged_episodes)} episodes  "
          f"goal_rate={final_goal_rate:.1f}%  "
          f"solver_failures={solver_failures}")

    # (Per-episode GIFs were emitted during the rollout — nothing to render
    # at the end.  The merged buffer on disk carries the ``world`` field so
    # visualize_flow_dataset.py can render any episode offline.)

    if wandb_run is not None:
        wandb_run.log({
            "final/episodes":     len(merged_episodes),
            "final/steps":        total_steps,
            "final/goal_rate":    final_goal_rate,
            "final/solver_fail":  solver_failures,
        })
        wandb_run.finish()

    # ── Clean up the single checkpoint file (merged result is kept ──
    #     in ``merged_episodes`` which the caller will .pt-save).
    return {
        "episodes": merged_episodes,
        "meta": {
            "algorithm":       "cbf_mpc",
            # build_flow_dataset.py reads meta["ppo_ckpt"] as the source label.
            # Set it to a descriptive string so the downstream dataset is traceable.
            "ppo_ckpt":        "cbf_mpc",
            "num_episodes":    len(merged_episodes),
            "total_steps":     total_steps,
            "discarded":       discarded,
            "total_episodes":  total_episodes,
            "goal_rate":       final_goal_rate,
            "solver_failures": solver_failures,
            "obs_dim":         merged_episodes[0]["obs"].shape[1] if merged_episodes else 0,
            "depth_size":      merged_episodes[0]["depth"].shape[-1]
                               if merged_episodes and merged_episodes[0]["depth"] is not None else 0,
            "depth_max_range": float(nav_manager.config.rl_depth_max_range),
            "cbf_gamma":       cbf_gamma,
            "safety_margin":   safety_margin,
            "safe_radius":     robot_radius + safety_margin,
            "mpc_horizon":     mpc_horizon,
            "cbf_horizon":     cbf_horizon,
            "mpc_dt":          mpc_dt,
            "control_period":  control_period,
            "static_obs":      static_obs,
            "max_linear_vel":  max_v,
            "max_angular_vel": max_w,
            "num_neighbors":   int(nav_manager.config.rl_num_neighbors),
            "neighbor_dim":    int(nav_manager.robot_rl_neighbor_dim),
            "schema_version":  2,
            # Bird's-eye visualization metadata — lets the offline visualizer
            # (visualize_flow_dataset.py) load the occupancy-map background +
            # convert world↔pixel without a live nav_manager.  map_path is an
            # absolute path and may not exist on another machine; the viz
            # falls back to a plain background if missing.
            "map_path":        str(getattr(nav_manager.config, "map_path", "") or ""),
            "map_resolution":  float(getattr(nav_manager.config, "map_resolution", 0.05)),
            "map_origin_xy":   list(getattr(nav_manager.config, "map_origin_xy", (0.0, 0.0))),
            "num_humanoids":   int(nav_manager.config.num_humanoids),
            "num_robots":      int(nav_manager.config.num_robots),
            "num_envs":        int(env.num_envs),
            "min_episode_len": min_episode_len,
            "robot_radius":    robot_radius,
        },
    }


# ─────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────

def main() -> None:
    args   = parse_args()
    config = load_config(cfg_path(args.env_config))

    # ── Helper: resolve CLI > yaml > default for any param ────────
    # cli=None means "not passed on the command line".
    def resolve(cli, yaml_dict, key, default):
        return cli if cli is not None else yaml_dict.get(key, default)

    cfg_coll = config.get("collection", {})
    cfg_cbf  = config.get("navigation", {}).get("cbf", {})
    cfg_gif  = config.get("gif", {})
    cfg_wandb = config.get("wandb", {})

    # ── Output dir ───────────────────────────────────────────────
    output_dir = resolve(
        args.output_dir, cfg_coll, "output_dir", "output/collect_buffer/cbf"
    )
    buf_dir = Path(output_dir)
    buf_dir.mkdir(parents=True, exist_ok=True)

    # ── Checkpoint dir (memory management for RGB data) ──────────
    # Shards are written here during the rollout, then merged at the end
    # and deleted.  Disabled by default (`checkpoint_every <= 0`).
    ckpt_every = resolve(None, cfg_coll, "checkpoint_every", 0)
    checkpoint_dir = buf_dir / "checkpoints" if ckpt_every > 0 else None

    # ── Collection & CBF params (CLI > yaml > default) ────────────
    # Resolved BEFORE wandb init so the config dict is complete.
    headless        = resolve(args.headless,        cfg_coll, "headless",         True)
    collect_steps   = resolve(args.collect_steps,   cfg_coll, "collect_steps",    10_000)
    min_episode_len = resolve(args.min_episode_len, cfg_coll, "min_episode_len",  16)
    only_success    = resolve(args.only_success,    cfg_coll, "only_success",     True)
    cbf_gamma       = resolve(args.cbf_gamma,       cfg_cbf,  "gamma",            0.7)
    safety_margin   = resolve(args.safety_margin,   cfg_cbf,  "safety_margin",    0.3)
    mpc_horizon     = resolve(args.mpc_horizon,     cfg_cbf,  "horizon",          15)
    cbf_horizon     = resolve(args.cbf_horizon,     cfg_cbf,  "cbf_horizon",      5)
    mpc_dt          = resolve(args.mpc_dt,          cfg_cbf,  "dt",               0.1)
    control_period  = resolve(None,                 cfg_cbf,  "control_period",   0.1)
    static_obs      = resolve(args.static_obstacles,cfg_cbf,  "static_obstacles", True)
    n_obs_max       = resolve(None,                  cfg_cbf,  "n_obs_max",        5)

    # ── Wandb ─────────────────────────────────────────────────────
    # --no-wandb (CLI) overrides yaml; otherwise fall back to yaml.
    if args.disable_wandb is True:
        wandb_enabled = False
    elif args.disable_wandb is False:
        wandb_enabled = True
    else:
        wandb_enabled = cfg_wandb.get("enabled", True)
    wandb_run = None
    if wandb_enabled:
        try:
            import wandb
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            wandb_run = wandb.init(
                project=cfg_wandb.get("project", "crowdsim-flow-data"),
                name=f"collect_cbf_{ts}",
                dir=str(buf_dir / "wandb_collect"),
                config={
                    "cbf_gamma":       cbf_gamma,
                    "safety_margin":   safety_margin,
                    "mpc_horizon":     mpc_horizon,
                    "cbf_horizon":     cbf_horizon,
                    "mpc_dt":          mpc_dt,
                    "control_period":  control_period,
                    "static_obs":      static_obs,
                    "collect_steps":   collect_steps,
                    "min_episode_len": min_episode_len,
                    "only_success":    only_success,
                    "headless":        headless,
                    "n_obs_max":       cfg_cbf.get("n_obs_max", 5),
                },
            )
        except ImportError:
            pass

    # ── GIF params (CLI > yaml > default) ────────────────────────
    # gif_out is a directory/base: per-episode GIFs are written alongside it
    # with an episode index suffix.  gif_every_episodes controls how often a
    # full-panel GIF is emitted during the rollout.
    gif_out  = resolve(args.gif_out,  cfg_gif, "out",       None)
    gif_fps  = resolve(args.gif_fps,  cfg_gif, "fps",       7.5)
    gif_every_episodes = resolve(args.gif_every_episodes, cfg_gif,
                                 "every_episodes", 50)

    # Auto-create a timestamped sub-folder for the GIFs so each run
    # lands in its own folder, e.g.
    #   output/collect_buffer/cbf/preview/run.gif
    #   → output/collect_buffer/cbf/preview/20250710_153022/run.gif
    if gif_out is not None:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        p = Path(gif_out)
        gif_out = str(p.parent / ts / p.name)

    data = collect(
        config          = config,
        headless        = headless,
        collect_steps   = collect_steps,
        min_episode_len = min_episode_len,
        only_success    = only_success,
        cbf_gamma       = cbf_gamma,
        mpc_horizon     = mpc_horizon,
        n_obs_max       = n_obs_max,
        cbf_horizon     = cbf_horizon,
        mpc_dt          = mpc_dt,
        control_period  = control_period,
        safety_margin   = safety_margin,
        static_obs      = static_obs,
        gif_out         = gif_out,
        gif_fps         = gif_fps,
        gif_every_episodes = gif_every_episodes,
        wandb_run       = wandb_run,
        checkpoint_dir  = checkpoint_dir,
        checkpoint_every= ckpt_every,
    )

    ts       = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = buf_dir / f"raw_cbf_{ts}.pt"
    _atomic_torch_save(data, out_path)
    print(f"[CBF] Saved → {out_path}  ({out_path.stat().st_size / 1e6:.1f} MB)")

    # The final raw buffer is durable now. Remove the recovery checkpoint so
    # the next CBF run cannot append episodes left over from this run.
    if checkpoint_dir is not None:
        recovery_files = [checkpoint_dir / _CKPT_FILENAME]
        recovery_files.extend(
            checkpoint_dir.glob(f"{_CKPT_PREFIX}[0-9]*.pt")
        )
        for checkpoint_path in recovery_files:
            try:
                checkpoint_path.unlink()
            except FileNotFoundError:
                pass
        try:
            checkpoint_dir.rmdir()
        except OSError:
            pass


if __name__ == "__main__":
    main()
