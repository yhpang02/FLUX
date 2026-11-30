#!/usr/bin/env python3
"""Visualize trained reward model predictions on CrowdSim preference data.

For each sampled segment, renders:
  - BEV trajectory coloured by predicted per-step reward
  - Distance-to-nearest-agent curve
  - Linear speed curve
  - Predicted reward per step (summed to segment total)

Usage::

    python CrowdSim/tools/check_reward_model.py \\
        --buffer output/pref_data/buffer.pkl \\
        --reward-ckpt output/reward_models/best.pt \\
        --num-vis 30
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.markers import MarkerStyle
from matplotlib.transforms import Affine2D

matplotlib.use("Agg")

_PROJECT = Path(__file__).resolve().parents[2]
if str(_PROJECT) not in sys.path:
    sys.path.insert(0, str(_PROJECT))

from CrowdSim.pref.pref_buffer import CrowdSimPrefBuffer
from CrowdSim.pref.pref_train_reward import CrowdSimRewardNet


# ═══════════════════════════════════════════════════════════════════
# Visualizer
# ═══════════════════════════════════════════════════════════════════

class RewardModelVisualizer:
    """Render per-step reward predictions over BEV + curves."""

    def __init__(self, save_dir: str, view_range: float = 5.0):
        self.save_dir = save_dir
        self.view_range = view_range
        self.counter = 0
        os.makedirs(save_dir, exist_ok=True)

    def render(self, seg: dict, step_rewards: np.ndarray, tag: str = "") -> None:
        steps = seg["steps"]
        T = len(steps)
        if T < 2:
            return

        # ── extract data ──────────────────────────────────────
        poses = np.array([s["robot_pose"] for s in steps])          # (T, 3)
        xy = poses[:, :2]
        speeds = np.array([abs(np.asarray(s["action"], np.float32)[0])
                           for s in steps])
        dists = np.array([s.get("min_dist_mov", 10.0) for s in steps])

        # Neighbour positions over time
        all_obs_x, all_obs_y, all_obs_t = [], [], []
        for ti, s in enumerate(steps):
            mov = s.get("mov_obs", [])
            if mov:
                for p in mov:
                    all_obs_x.append(p[0])
                    all_obs_y.append(p[1])
                    all_obs_t.append(ti)

        # ── reward normalisation (for colour map) ─────────────
        r_norm = np.zeros_like(step_rewards)
        rng = step_rewards.ptp()
        if rng > 1e-6:
            r_norm = (step_rewards - step_rewards.min()) / rng

        # ── layout ────────────────────────────────────────────
        fig = plt.figure(figsize=(10, 14))
        gs = fig.add_gridspec(4, 1, height_ratios=[3, 1, 1, 1], hspace=0.3)

        ax_bev   = fig.add_subplot(gs[0])
        ax_dist  = fig.add_subplot(gs[1])
        ax_speed = fig.add_subplot(gs[2], sharex=ax_dist)
        ax_reward= fig.add_subplot(gs[3], sharex=ax_dist)

        # ── A. BEV ────────────────────────────────────────────
        cmap = plt.get_cmap("viridis")
        stride = max(1, T // 25)
        for i in range(0, T, stride):
            x, y, yaw = poses[i]
            if not np.isfinite(yaw):
                yaw = 0.0
            color = cmap(r_norm[i])
            marker = MarkerStyle("^")
            marker._transform = Affine2D().rotate(yaw - np.pi / 2)
            ax_bev.scatter(x, y, marker=marker, s=100, facecolors="none",
                           edgecolors=color, linewidths=2.0, zorder=5)
        ax_bev.plot(xy[:, 0], xy[:, 1], color="black", alpha=0.3, lw=1.2, zorder=2)

        # Goal
        g = steps[0].get("goal_position", steps[-1].get("goal_position"))
        if g:
            ax_bev.scatter(g[0], g[1], marker="*", s=200, c="gold",
                           edgecolors="k", linewidths=1.0, zorder=6)

        # Human positions
        if all_obs_x:
            t_norms = np.array(all_obs_t) / max(1, T - 1)
            colors = [plt.get_cmap("Oranges")(0.3 + 0.7 * tn) for tn in t_norms]
            ax_bev.scatter(all_obs_x, all_obs_y, s=30, c=colors, marker="o",
                           edgecolors="white", linewidths=0.5, alpha=0.7, zorder=4)

        cx, cy = xy.mean(axis=0)
        R = self.view_range
        ax_bev.set(xlim=(cx - R, cx + R), ylim=(cy - R, cy + R), aspect="equal")
        ax_bev.axis("off")
        ax_bev.set_title(f"Predicted Reward  sum={step_rewards.sum():.3f}  {tag}",
                         fontsize=10, fontweight="bold")

        # ── B. distance curve ─────────────────────────────────
        ax_dist.plot(np.arange(T), dists, color="tab:orange", lw=1.8,
                     label="min_dist")
        ax_dist.axhline(3.0, color="red", ls="--", alpha=0.3, label="3m")
        ax_dist.set_ylabel("Dist (m)", fontsize=9)
        ax_dist.legend(loc="upper right", fontsize=7)
        ax_dist.grid(True, alpha=0.2)

        # ── C. speed curve ────────────────────────────────────
        ax_speed.plot(np.arange(T), speeds, color="tab:blue", lw=1.8,
                      label="|lin_vel|")
        ax_speed.set_ylabel("Speed", fontsize=9)
        ax_speed.set_ylim(0, 1.2)
        ax_speed.legend(loc="upper right", fontsize=7)
        ax_speed.grid(True, alpha=0.2)

        # ── D. reward curve ───────────────────────────────────
        ax_reward.plot(np.arange(T), step_rewards, color="tab:red", lw=2,
                       label="predicted")
        ax_reward.axhline(0, color="black", lw=0.8, alpha=0.5)
        ax_reward.set_xlabel("Step", fontsize=9)
        ax_reward.set_ylabel("Reward", fontsize=9)
        ax_reward.legend(loc="upper right", fontsize=7)
        ax_reward.grid(True, alpha=0.2)

        # ── save ──────────────────────────────────────────────
        out = os.path.join(self.save_dir,
                           f"seg_{self.counter:04d}_{tag}.png")
        fig.savefig(out, dpi=150, bbox_inches="tight")
        plt.close(fig)
        self.counter += 1


# ═══════════════════════════════════════════════════════════════════
# Inference helpers
# ═══════════════════════════════════════════════════════════════════

@torch.no_grad()
def infer_segment(
    model: CrowdSimRewardNet,
    segment: dict,
    window: int = 25,
    device: str = "cpu",
) -> np.ndarray:
    """Sliding-window per-step reward inference (like the original pref_nav).

    For each step *t*, feeds the last *window* steps through the model
    and takes the last-step reward.
    """
    steps = segment["steps"]
    T = len(steps)
    rewards = np.zeros(T, dtype=np.float32)

    for t in range(T):
        start = max(0, t - window + 1)
        window_steps = steps[start:t + 1]
        # Pad with first step if needed
        if len(window_steps) < window:
            pad = [window_steps[0]] * (window - len(window_steps))
            window_steps = pad + window_steps

        seg = {"steps": window_steps}
        r = model([seg], device=device)  # (1,) summed reward
        # Take last-step reward: subtract sum of first T-1 steps
        if len(window_steps) > 1:
            seg_prev = {"steps": window_steps[:-1]}
            r_prev = model([seg_prev], device=device)
            last_r = (r - r_prev).item()
        else:
            last_r = r.item()
        rewards[t] = float(last_r)

    return rewards


# ═══════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════

def main():
    p = argparse.ArgumentParser(description="Visualize reward model predictions")
    p.add_argument("--buffer", default="output/pref_data/buffer.pkl")
    p.add_argument("--reward-ckpt", required=True)
    p.add_argument("--num-vis", type=int, default=30)
    p.add_argument("--view-range", type=float, default=5.0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--output-dir", default=None,
                   help="Default: <reward_ckpt_dir>/rewardnet_vis/")
    args = p.parse_args()

    # Load model
    buf = CrowdSimPrefBuffer.load(args.buffer)
    s0 = buf.pairs[0][0]["steps"][0]
    system_dim = len(s0["sys_state"]) + len(s0["action"])
    vec_dim = len(s0["sys_state"])
    model = CrowdSimRewardNet(system_dim=system_dim, vec_dim=vec_dim).to(args.device)
    model.load_state_dict(torch.load(args.reward_ckpt, map_location=args.device))
    model.eval()
    print(f"[RewardVis] Loaded model, system_dim={system_dim}, {len(buf)} pairs")

    # Output dir
    if args.output_dir is None:
        args.output_dir = os.path.join(os.path.dirname(
            os.path.abspath(args.reward_ckpt)), "rewardnet_vis")

    viz = RewardModelVisualizer(args.output_dir, args.view_range)

    # Process pairs: render both A and B segments
    num = min(args.num_vis, len(buf.pairs))
    for i in range(num):
        seg_a, seg_b, label = buf.pairs[i]
        r_a = infer_segment(model, seg_a, device=args.device)
        r_b = infer_segment(model, seg_b, device=args.device)
        lbl = "A>B" if label == 1 else "B>A"

        viz.render(seg_a, r_a, tag=f"pair{i}_A_{lbl}")
        viz.render(seg_b, r_b, tag=f"pair{i}_B_{lbl}")

        if (i + 1) % 10 == 0:
            print(f"  rendered {i + 1}/{num} pairs")

    print(f"[RewardVis] Done — {viz.counter} images → {args.output_dir}")


if __name__ == "__main__":
    main()
