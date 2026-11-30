"""Visualise FlowTrajectoryPolicy — generated trajectory overlay.

For each scene sample two figures are produced:
  1. Bird-eye view  : local occupancy map + N generated trajectories
  2. First-person   : depth image + projected trajectory points

No IsaacLab / IsaacSim required — pure PyTorch + matplotlib.

Usage
-----
    python CrowdSim/tools/eval_flow_policy.py \\
        --buffer  output/flow_policy/buffers/buffer_20260702_125500.pt \\
        --ckpt    output/flow_policy/20260702_130000/ckpt/flow_latest.pt \\
        --n-samples 8 \\
        --n-scenes  6

Figures are saved to <run_dir>/eval/ automatically when the checkpoint
lives in a <run>/ckpt/ directory.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from CrowdSim.flow.flow_policy import (
    FlowTrajectoryPolicy,
    integrate_normalized_actions_midpoint_numpy,
)


# ─────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Visualise FlowTrajectoryPolicy trajectory generation.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--buffer",    required=True, help="Path to buffer.pt")
    p.add_argument("--ckpt",      required=True, help="Path to flow checkpoint")
    p.add_argument("--n-samples", type=int, default=8,  help="Trajectories per scene")
    p.add_argument("--n-scenes",  type=int, default=6,  help="Number of scenes to show")
    p.add_argument("--save-dir",  default=None,
                   help="Save directory. Auto-detected as <run>/eval/ if ckpt is in <run>/ckpt/")
    p.add_argument("--no-show",   action="store_true")
    p.add_argument(
        "--depth-use-vit", action=argparse.BooleanOptionalAction, default=True,
        help="Match the depth encoder architecture used by the Flow checkpoint",
    )
    # Physics constants (should match env.yaml)
    p.add_argument("--max-lin",   type=float, default=1.0,  help="Max linear speed m/s")
    p.add_argument("--max-ang",   type=float, default=1.0,  help="Max angular speed rad/s")
    p.add_argument("--hz",        type=float, default=25.0, help="Control frequency Hz")
    p.add_argument("--map-size",  type=int,   default=24,   help="Local map side (cells)")
    p.add_argument("--map-extent",type=float, default=8.0,  help="Local map extent (metres)")
    # Camera for first-person projection
    p.add_argument("--cam-height",type=float, default=0.6,  help="Camera height above ground (m)")
    p.add_argument("--cam-fov",   type=float, default=60.0, help="Horizontal FOV (degrees)")
    # Obs de-normalisation constants (must match env.yaml / NavManagerConfig)
    p.add_argument("--max-goal-dist",    type=float, default=10.0,
                   help="max_start_goal_distance in metres (for goal de-normalisation)")
    p.add_argument("--neighbor-radius",  type=float, default=4.0,
                   help="neighbor_radius in metres (for agent de-normalisation)")
    p.add_argument("--num-neighbors",    type=int,   default=4,
                   help="rl_num_neighbors (number of K-NN agent slots in obs)")
    return p.parse_args()


def resolve_save_dir(ckpt_path: str, save_dir_arg: str | None) -> Path | None:
    if save_dir_arg:
        d = Path(save_dir_arg)
        d.mkdir(parents=True, exist_ok=True)
        return d
    ckpt = Path(ckpt_path).expanduser().resolve()
    if ckpt.parent.name == "ckpt":
        d = ckpt.parent.parent / "eval"
        d.mkdir(parents=True, exist_ok=True)
        print(f"[Eval] Auto-detected save dir: {d}")
        return d
    return None


# ─────────────────────────────────────────────────────────────────
# Kinematics: action sequence → 2D trajectory in robot local frame
# ─────────────────────────────────────────────────────────────────

def actions_to_xy(
    actions: np.ndarray,   # (H, 2)  normalised [v_lin, v_ang]
    max_lin: float,
    max_ang: float,
    dt: float,
) -> np.ndarray:           # (H+1, 2) x,y positions in robot frame
    """Integrate commands with the real vehicle's midpoint rule.

    Robot frame: x = forward, y = left.  Robot starts at (0, 0) heading 0.
    """
    return integrate_normalized_actions_midpoint_numpy(
        actions,
        max_lin,
        max_ang,
        dt,
        include_initial=True,
    ).astype(np.float32, copy=False)


# ─────────────────────────────────────────────────────────────────
# Obs decoding — goal and agent positions in robot local frame
# ─────────────────────────────────────────────────────────────────

def decode_obs(
    obs_np: np.ndarray,      # (5,) goal + ego motion
    neighbors_np: np.ndarray,
    neighbor_mask_np: np.ndarray,
    max_goal_dist: float,    # de-normalise goal distance
    neighbor_radius: float,  # de-normalise agent distances
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Decode goal and agent positions from the obs vector.

    Obs layout (see NavManager._build_robot_rl_observations).  The occupancy
    map no longer enters the observation (rl_map_size=0), so vec_dim == obs_dim
    and there is no [vec_dim:] map slice — static obstacles are perceived via
    depth, not the obs vector.
      [0:3]          goal:     [dist/max_dist, sin(heading_angle), cos(heading_angle)]
      [3:5]          motion:   [fwd_speed, ang_vel]   (not used here)
      neighbors[K,5]: [dist/r, sin, cos, rel_vfwd, rel_vlat]
      mask[K]:        True for valid neighbor slots

    All angles are heading-relative: 0 = straight ahead, +left.
    Returns positions in robot local frame: x = forward, y = left.
    """
    # ── Goal ──────────────────────────────────────────────────────
    dist_norm  = float(obs_np[0])
    goal_angle = float(np.arctan2(obs_np[1], obs_np[2]))
    goal_dist  = dist_norm * max_goal_dist
    goal_xy    = np.array([goal_dist * np.cos(goal_angle),
                           goal_dist * np.sin(goal_angle)], dtype=np.float32)

    # ── Independent Top-K neighbor channel ────────────────────────
    agent_xys: list[np.ndarray] = []
    for neighbor, valid in zip(neighbors_np, neighbor_mask_np):
        if not bool(valid):
            continue
        d_norm = float(neighbor[0])
        angle = float(np.arctan2(neighbor[1], neighbor[2]))
        d     = d_norm * neighbor_radius
        agent_xys.append(np.array([d * np.cos(angle), d * np.sin(angle)],
                                   dtype=np.float32))

    return goal_xy, agent_xys


# ─────────────────────────────────────────────────────────────────
# Figure 1 — Bird-eye view
# ─────────────────────────────────────────────────────────────────

def plot_birdseye(
    local_map: np.ndarray | None,    # (map_size, map_size) float32, 0=free 1=obstacle; None = no map
    trajs_xy: list[np.ndarray],      # list of (H+1, 2) x,y in metres, robot frame
    map_extent: float,
    ax,
    title: str = "",
    target_xy: np.ndarray | None = None,    # (H+1, 2) PPO target trajectory
    goal_xy: np.ndarray | None = None,      # (2,) goal position in robot frame
    agent_xys: list[np.ndarray] | None = None,  # list of (2,) agent positions
) -> None:
    """Draw occupancy map + trajectory overlays on *ax*.

    Map is in robot-centric egocentric frame:
      row 0 = most forward, col 0 = most left.
    x = forward, y = left, origin at robot centre.
    All positions follow the same (x=fwd, y=left) convention;
    matplotlib axes use (col=y, row=x) so every plot call is (y, x).

    If *local_map* is None the map background is skipped (map-free obs).
    """
    half = map_extent / 2

    if local_map is not None:
        # Show map: row 0 = max forward → flip vertically so +x points up
        map_disp = np.flipud(local_map)
        ax.imshow(
            map_disp,
            extent=[-half, half, -half, half],
            origin="lower",
            cmap="gray_r",
            alpha=0.6,
            vmin=0, vmax=1,
        )

    # ── Agents (pedestrians / other robots) ──────────────────────
    AGENT_RADIUS_M = 0.35   # visual circle radius, matches NavManagerConfig
    if agent_xys:
        import matplotlib.patches as mpatches
        for i, axy in enumerate(agent_xys):
            ax.plot(axy[1], axy[0], "o",
                    color="#e63946", ms=7, zorder=6,
                    label="agent" if i == 0 else None)
            ax.add_patch(mpatches.Circle(
                (axy[1], axy[0]), AGENT_RADIUS_M,
                color="#e63946", fill=False, lw=1.0, alpha=0.6, zorder=6,
            ))

    # ── Goal: star inside map, or boundary arrow when out of range ──
    if goal_xy is not None:
        gx, gy = float(goal_xy[0]), float(goal_xy[1])
        in_map = abs(gx) <= half and abs(gy) <= half
        if in_map:
            ax.plot(gy, gx, "*", color="#f9c74f", ms=14,
                    markeredgecolor="#333", markeredgewidth=0.5,
                    zorder=7, label="goal")
        else:
            # Goal is outside the displayed map area — draw a dashed line
            # from robot origin to the map boundary, plus an arrowhead.
            dist  = math.hypot(gx, gy)
            scale = half * 0.9 / dist        # clip to 90% of half-extent
            bx, by = gx * scale, gy * scale  # boundary point (x=fwd, y=left)
            ax.annotate(
                "goal", xy=(by, bx), xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color="#f9c74f",
                                lw=1.5, linestyle="dashed"),
                color="#f9c74f", fontsize=6, zorder=7,
            )

    # ── Generated trajectories ────────────────────────────────────
    colours = [
        "#457b9d", "#2a9d8f", "#e9c46a",
        "#f4a261", "#6d4c41", "#9c89b8", "#43aa8b", "#adb5bd",
    ]
    N = len(trajs_xy)
    for n, xy in enumerate(trajs_xy):
        c = colours[n % len(colours)]
        ax.plot(xy[:, 1], xy[:, 0], "-o", color=c,
                lw=1.4, ms=2.5, alpha=0.85,
                label=f"sample {n}" if n < 4 else None)
        if len(xy) > 1:
            ax.annotate("", xy=(xy[-1, 1], xy[-1, 0]),
                        xytext=(xy[-2, 1], xy[-2, 0]),
                        arrowprops=dict(arrowstyle="->", color=c, lw=1.2))

    # ── PPO target trajectory ─────────────────────────────────────
    if target_xy is not None:
        ax.plot(target_xy[:, 1], target_xy[:, 0], "b--",
                lw=2, alpha=0.7, label="PPO target")
        ax.plot(target_xy[-1, 1], target_xy[-1, 0], "b*", ms=8)

    # ── Robot ─────────────────────────────────────────────────────
    ax.plot(0, 0, "k^", ms=8, zorder=5, label="robot")

    ax.set_xlim(-half, half)
    ax.set_ylim(-half, half)
    ax.set_xlabel("y (left +)")
    ax.set_ylabel("x (forward +)")
    ax.set_title(title, fontsize=9)
    ax.set_aspect("equal")
    if N <= 5:
        ax.legend(fontsize=6, loc="upper right")


# ─────────────────────────────────────────────────────────────────
# Figure 2 — First-person projection onto depth image
# ─────────────────────────────────────────────────────────────────

def project_to_image(
    xy_robot: np.ndarray,   # (H+1, 2) x,y in robot frame (x=forward, y=left)
    cam_height: float,      # camera height above ground
    img_w: int,
    img_h: int,
    fov_deg: float,
) -> np.ndarray:            # (H+1, 3) u,v,depth — invalid points have depth<=0
    """Project ground-plane trajectory into the camera image.

    Camera is at (0, 0, cam_height) in robot frame, pointing along +x.
    Camera axes: right = -y_robot, up = +z, forward = +x_robot.
    """
    fx = (img_w / 2) / math.tan(math.radians(fov_deg / 2))
    fy = fx
    cx, cy = img_w / 2.0, img_h / 2.0

    uvd = np.zeros((len(xy_robot), 3), dtype=np.float32)
    for i, (xr, yr) in enumerate(xy_robot):
        # In camera frame: forward=xr, right=-yr, up=cam_height (point is on ground)
        x_cam = xr          # forward
        y_cam = -yr         # right  (left robot → right in cam is negative)
        z_cam = cam_height  # camera above ground, point is at z=0 → relative = +cam_height below cam
        # Points behind the camera are invalid
        if x_cam <= 0.05:
            uvd[i] = [0, 0, -1]
            continue
        u = fx * (y_cam / x_cam) + cx    # +right → +u
        v = fy * (z_cam / x_cam) + cy    # camera looks forward-horizontal;
                                          # ground is below → z_cam > 0 → v > cy
        uvd[i] = [u, v, x_cam]
    return uvd


def plot_fpv(
    depth_img: np.ndarray,     # (H_img, W_img) float32, normalised [0,1]
    trajs_xy: list[np.ndarray],  # list of (H+1, 2) x,y in robot frame
    cam_height: float,
    fov_deg: float,
    ax,
    title: str = "",
    target_xy: np.ndarray | None = None,
) -> None:
    """Show depth image with trajectory points projected onto it."""
    H_img, W_img = depth_img.shape

    # Display depth image (invert so far=dark, near=bright)
    ax.imshow(1.0 - depth_img, cmap="gray", vmin=0, vmax=1, aspect="auto")

    colours = [
        "#e63946", "#457b9d", "#2a9d8f", "#e9c46a",
        "#f4a261", "#6d4c41", "#9c89b8", "#43aa8b",
    ]
    N = len(trajs_xy)

    for n, xy in enumerate(trajs_xy):
        uvd = project_to_image(xy, cam_height, W_img, H_img, fov_deg)
        valid = uvd[:, 2] > 0
        u = uvd[valid, 0]
        v = uvd[valid, 1]
        in_img = (u >= 0) & (u < W_img) & (v >= 0) & (v < H_img)
        c = colours[n % len(colours)]
        if in_img.any():
            ax.scatter(u[in_img], v[in_img],
                       s=20, color=c, alpha=0.8, zorder=3,
                       label=f"sample {n}" if n < 4 else None)
            # Connect visible points
            ax.plot(u[in_img], v[in_img], "-", color=c, lw=1.2, alpha=0.6)

    if target_xy is not None:
        uvd = project_to_image(target_xy, cam_height, W_img, H_img, fov_deg)
        valid = uvd[:, 2] > 0
        u, v = uvd[valid, 0], uvd[valid, 1]
        in_img = (u >= 0) & (u < W_img) & (v >= 0) & (v < H_img)
        if in_img.any():
            ax.scatter(u[in_img], v[in_img], s=30, color="blue",
                       alpha=0.9, marker="x", zorder=4, label="PPO target")

    ax.set_xlim(0, W_img)
    ax.set_ylim(H_img, 0)   # image y goes top-to-bottom
    ax.set_title(title, fontsize=9)
    ax.axis("off")
    if N <= 5:
        ax.legend(fontsize=6, loc="upper right")


# ─────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────

def main() -> None:
    import matplotlib
    args = parse_args()
    if args.no_show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    device   = "cuda" if torch.cuda.is_available() else "cpu"
    save_dir = resolve_save_dir(args.ckpt, args.save_dir)
    dt       = 1.0 / args.hz

    # ── Load buffer ──────────────────────────────────────────────
    print(f"[Eval] Loading buffer: {args.buffer}")
    buf      = torch.load(args.buffer, map_location="cpu", weights_only=False)
    obs_all  = buf["obs"]       # (N, 606)
    dep_all  = buf.get("depth")
    map_all  = buf.get("map")
    rgb_all  = buf.get("rgb")
    traj_all = buf["traj"]      # (N, H, 2)
    N_total  = len(obs_all)
    H        = traj_all.shape[1]
    print(f"  Samples={N_total:,}  horizon={H}")

    # ── Load model ───────────────────────────────────────────────
    print(f"[Eval] Loading checkpoint: {args.ckpt}")
    flow, step, checkpoint = FlowTrajectoryPolicy.from_checkpoint(
        args.ckpt, device=device, n_samples=args.n_samples
    )
    if flow.depth_enabled and dep_all is None:
        raise ValueError("Checkpoint requires depth input, but buffer has no 'depth' tensor.")
    if flow.map_enabled and map_all is None:
        raise ValueError("Checkpoint requires map input, but buffer has no 'map' tensor.")
    if flow.rgb_enabled and rgb_all is None:
        raise ValueError("Checkpoint requires RGB input, but buffer has no 'rgb' tensor.")
    neighbor_all = buf.get("neighbors")
    neighbor_mask_all = buf.get("neighbor_mask")
    if neighbor_all is None or neighbor_mask_all is None:
        if flow.use_neighbors:
            raise ValueError(
                "Checkpoint requires neighbor input, but buffer has no neighbor tensors."
            )
        neighbor_all = torch.zeros(
            N_total, flow.num_neighbors, flow.neighbor_dim, dtype=obs_all.dtype
        )
        neighbor_mask_all = torch.zeros(
            N_total, flow.num_neighbors, dtype=torch.bool
        )
    flow.eval()
    print(f"  Loaded step={step}  params={sum(p.numel() for p in flow.parameters()):,}")

    # ── Pick random scenes ───────────────────────────────────────
    n_scenes = min(args.n_scenes, N_total)
    indices  = torch.randperm(N_total)[:n_scenes]

    # ── Generate trajectories for all scenes at once ─────────────
    obs_batch = obs_all[indices].to(device)
    if flow.map_enabled:
        obs_batch = torch.cat(
            (obs_batch, map_all[indices].flatten(start_dim=1).to(device)), dim=1
        )
    dep_batch = dep_all[indices].to(device) if flow.depth_enabled else None
    rgb_batch = None
    if flow.rgb_enabled:
        rgb_batch = rgb_all[indices].to(device)
        if rgb_batch.dtype == torch.uint8:
            rgb_batch = rgb_batch.float() / 255.0
    neighbor_batch = neighbor_all[indices].to(device)
    neighbor_mask_batch = neighbor_mask_all[indices].to(device)
    with torch.no_grad():
        trajs_t = flow.sample(
            obs_batch, dep_batch, rgb_batch, n_samples=args.n_samples,
            neighbors=neighbor_batch, neighbor_mask=neighbor_mask_batch,
        )
    # trajs_t: (n_scenes, N_samples, H, 2)

    # Map was removed from the obs vector — the full obs is now the vector part.
    vec_dim = obs_all.shape[1]

    cols = min(3, n_scenes)
    rows = math.ceil(n_scenes / cols)

    fig_bev, axes_bev = plt.subplots(rows, cols,
                                      figsize=(cols * 4.5, rows * 4.5))
    fig_fpv, axes_fpv = plt.subplots(rows, cols,
                                      figsize=(cols * 4.5, rows * 3.0))
    fig_bev.suptitle("Bird-eye view — generated trajectories", fontsize=13)
    fig_fpv.suptitle("First-person depth + trajectory projection", fontsize=13)

    axes_bev = np.array(axes_bev).reshape(-1) if n_scenes > 1 else [axes_bev]
    axes_fpv = np.array(axes_fpv).reshape(-1) if n_scenes > 1 else [axes_fpv]

    for idx in range(n_scenes):
        scene_idx = int(indices[idx].item())
        obs_np  = obs_all[scene_idx].numpy()          # (606,)
        dep_np = (
            dep_all[scene_idx].numpy()
            if dep_all is not None
            else np.zeros((64, 64), dtype=np.float32)
        )
        tgt_np  = traj_all[scene_idx].numpy()         # (H, 2)
        traj_np = trajs_t[idx].cpu().numpy()          # (N_samples, H, 2)

        goal_xy, agent_xys = decode_obs(
            obs_np,
            neighbor_all[scene_idx].numpy(),
            neighbor_mask_all[scene_idx].numpy(),
            max_goal_dist    = args.max_goal_dist,
            neighbor_radius  = args.neighbor_radius,
        )

        # Convert each generated trajectory to x,y
        trajs_xy = [
            actions_to_xy(traj_np[n], args.max_lin, args.max_ang, dt)
            for n in range(args.n_samples)
        ]
        target_xy = actions_to_xy(tgt_np, args.max_lin, args.max_ang, dt)

        title = f"scene {scene_idx}"

        local_map = map_all[scene_idx].numpy() if map_all is not None else None
        plot_birdseye(
            local_map, trajs_xy, args.map_extent,
            axes_bev[idx], title=title, target_xy=target_xy,
            goal_xy=goal_xy, agent_xys=agent_xys,
        )

        # First-person view
        plot_fpv(
            dep_np, trajs_xy, args.cam_height, args.cam_fov,
            axes_fpv[idx], title=title, target_xy=target_xy,
        )

    # Hide unused subplots
    for idx in range(n_scenes, len(axes_bev)):
        axes_bev[idx].set_visible(False)
        axes_fpv[idx].set_visible(False)

    for fig in (fig_bev, fig_fpv):
        fig.tight_layout()

    if save_dir:
        bev_path = save_dir / "birdseye_trajectories.png"
        fpv_path = save_dir / "fpv_projection.png"
        fig_bev.savefig(bev_path, dpi=130, bbox_inches="tight")
        fig_fpv.savefig(fpv_path, dpi=130, bbox_inches="tight")
        print(f"[Eval] Saved:\n  {bev_path}\n  {fpv_path}")

    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
