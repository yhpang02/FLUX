#!/usr/bin/env python3
"""Interactive preference-pair viewer for CrowdSim.

Loads a buffer saved by ``pref_collect.py`` and displays pairs one at a time
with trajectory curves + BEV render + depth image.  Keyboard: ← → to navigate,
q to quit.

Usage::

    python CrowdSim/tools/check_pref_pairs.py --buffer output/pref_data/buffer.pkl
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

_PROJECT = Path(__file__).resolve().parents[2]
if str(_PROJECT) not in sys.path:
    sys.path.insert(0, str(_PROJECT))

from CrowdSim.pref.pref_buffer import CrowdSimPrefBuffer, PreferenceRule


# ═══════════════════════════════════════════════════════════════════
# BEV renderer (minimal, no ROS dependency)
# ═══════════════════════════════════════════════════════════════════

def _draw_bev(ax: plt.Axes, ep: dict, color: str, label: str) -> None:
    """Draw bird's-eye view of a single episode trajectory."""
    steps = ep.get("steps", [])
    if not steps:
        ax.text(0.5, 0.5, "empty", ha="center", transform=ax.transAxes)
        return

    xs = [s["robot_pose"][0] for s in steps]
    ys = [s["robot_pose"][1] for s in steps]

    # Path
    ax.plot(xs, ys, color=color, lw=2, alpha=0.8, label=label)
    # Start / end markers
    ax.scatter(xs[0], ys[0], color=color, marker="o", s=80, zorder=5)
    ax.scatter(xs[-1], ys[-1], color=color, marker="s", s=80, zorder=5)
    # Direction arrows every N steps
    stride = max(1, len(steps) // 8)
    for i in range(0, len(steps), stride):
        s = steps[i]
        x, y, yaw = s["robot_pose"]
        dx, dy = 0.15 * np.cos(yaw), 0.15 * np.sin(yaw)
        ax.arrow(x, y, dx, dy, head_width=0.08, head_length=0.08,
                 fc=color, ec=color, alpha=0.5, zorder=4)

    # Goal
    g = steps[0]["goal_position"]
    ax.scatter(g[0], g[1], marker="*", s=200, c="gold", edgecolors="k",
               linewidths=1.0, zorder=6, label="Goal")

    # Neighbour positions over time (faded trail)
    all_mov_x: list[float] = []
    all_mov_y: list[float] = []
    all_alphas: list[float] = []
    n = len(steps)
    for i, s in enumerate(steps):
        mov = s.get("mov_obs", [])
        if not mov:
            continue
        alpha = 0.15 + 0.55 * i / max(n - 1, 1)  # fade in over time
        for p in mov:
            all_mov_x.append(p[0])
            all_mov_y.append(p[1])
            all_alphas.append(alpha)
    if all_mov_x:
        ax.scatter(all_mov_x, all_mov_y, c="red", marker="x", s=30,
                   alpha=[min(1.0, a) for a in all_alphas], zorder=3)

    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(label, fontsize=10, fontweight="bold")


def _draw_depth(ax: plt.Axes, ep: dict, color: str, label: str) -> None:
    """Display the depth image at the most critical step (minimum min-dist).

    Renders a warning in red when the stored depth is all-zeros, which
    indicates depth was not captured (rl_depth_enabled=False or camera error).
    """
    steps = ep.get("steps", [])
    if not steps:
        ax.text(0.5, 0.5, "empty", ha="center", va="center",
                transform=ax.transAxes)
        ax.axis("off")
        ax.set_title(f"{label} depth", fontsize=9, color=color, fontweight="bold")
        return

    # Find the most critical frame: minimum distance to moving obstacles.
    min_dists: list[float] = []
    for s in steps:
        rob_xy = np.asarray(s["robot_pose"][:2], dtype=np.float32)
        mov = s.get("mov_obs", [])
        if mov:
            d = float(np.min(
                np.linalg.norm(np.asarray(mov, dtype=np.float32) - rob_xy, axis=1)
            ))
        else:
            d = 10.0
        min_dists.append(d)
    worst_idx = int(np.argmin(min_dists))

    depth_raw = steps[worst_idx].get("depth")
    if depth_raw is None:
        ax.text(0.5, 0.5, "depth field\nmissing", ha="center", va="center",
                color="red", fontsize=10, transform=ax.transAxes)
        ax.axis("off")
        ax.set_title(f"{label} depth @ step {worst_idx}", fontsize=9,
                     color=color, fontweight="bold")
        return

    depth_arr = np.asarray(depth_raw, dtype=np.float32)

    # Detect all-zero depth (depth not captured).
    all_zero = (depth_arr == 0).all()
    nonzero_frac = float((depth_arr > 0).mean())

    im = ax.imshow(depth_arr, cmap="viridis", vmin=0.0, vmax=1.0, origin="upper")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    if all_zero:
        ax.text(0.5, 0.5, "ALL ZERO\n(depth not captured?)",
                ha="center", va="center", color="red", fontsize=10,
                fontweight="bold", transform=ax.transAxes,
                bbox=dict(boxstyle="round", fc="white", ec="red", alpha=0.8))

    status = "⚠ all-zero" if all_zero else f"{nonzero_frac*100:.0f}% valid"
    ax.set_title(
        f"{label} depth  @ step {worst_idx}  "
        f"(dist={min_dists[worst_idx]:.2f}m)  [{status}]",
        fontsize=8, color=color, fontweight="bold",
    )
    ax.axis("off")


# ═══════════════════════════════════════════════════════════════════
# Interactive viewer
# ═══════════════════════════════════════════════════════════════════

class PairViewer:
    """Matplotlib-based interactive pair browser."""

    def __init__(self, pairs: list, rule_type: str = "avoid"):
        self.pairs = pairs
        self.pref_rule = PreferenceRule(rule_type)
        self.idx = 0
        self.n = len(pairs)

        # ── Layout ────────────────────────────────────────────────
        # Top row  : BEV_A | Depth_A | BEV_B | Depth_B  (4 columns)
        # Bottom   : 3 curve rows (full width)
        self.fig = plt.figure(figsize=(22, 11))
        gs_top = self.fig.add_gridspec(
            1, 4, top=0.92, bottom=0.62,
            hspace=0.3, wspace=0.35,
            width_ratios=[2, 1, 2, 1],   # BEV wider than depth panel
        )
        gs_bot = self.fig.add_gridspec(3, 1, top=0.57, bottom=0.05, hspace=0.4)

        self.ax_bev_a   = self.fig.add_subplot(gs_top[0, 0])
        self.ax_depth_a = self.fig.add_subplot(gs_top[0, 1])
        self.ax_bev_b   = self.fig.add_subplot(gs_top[0, 2])
        self.ax_depth_b = self.fig.add_subplot(gs_top[0, 3])

        self.ax_score = self.fig.add_subplot(gs_bot[0, 0])
        self.ax_speed = self.fig.add_subplot(gs_bot[1, 0], sharex=self.ax_score)
        self.ax_dist  = self.fig.add_subplot(gs_bot[2, 0], sharex=self.ax_score)

        self.label_text = self.fig.text(0.5, 0.955, "", fontsize=22,
                                        ha="center", fontweight="bold",
                                        transform=self.fig.transFigure)
        self.info_text = self.fig.text(0.5, 0.60, "", fontsize=10,
                                       ha="center", color="gray",
                                       transform=self.fig.transFigure)

        self.fig.canvas.mpl_connect("key_press_event", self._on_key)
        self._update()

    # ── data extraction ──────────────────────────────────────

    @staticmethod
    def _extract(steps: list[dict]):
        scores, speeds, dists = [], [], []
        for s in steps:
            action = np.asarray(s.get("action", [0, 0]), dtype=np.float32)
            robot_xy = np.asarray(s["robot_pose"][:2], dtype=np.float32)
            mov = s.get("mov_obs", [])
            if mov and len(mov) > 0:
                d = float(np.min(np.linalg.norm(
                    np.asarray(mov, dtype=np.float32) - robot_xy, axis=1)))
            else:
                d = 10.0

            # Score via rule
            sc = float(np.tanh((d - 1.2) * 2.0))  # avoid-style
            scores.append(sc)
            speeds.append(abs(float(action[0])))
            dists.append(d)
        return scores, speeds, dists

    # ── update ───────────────────────────────────────────────

    def _update(self):
        ep_a, ep_b, label = self.pairs[self.idx]

        # Scores
        sc_a, sp_a, ds_a = self._extract(ep_a["steps"])
        sc_b, sp_b, ds_b = self._extract(ep_b["steps"])

        ra = self.pref_rule._episode_score(ep_a)
        rb = self.pref_rule._episode_score(ep_b)

        # ── BEV ──────────────────────────────────────────
        for ax, color, ep, score in [
            (self.ax_bev_a, "#E74C3C", ep_a, ra),
            (self.ax_bev_b, "#3498DB", ep_b, rb),
        ]:
            ax.cla()
            lbl = f"A" if ax is self.ax_bev_a else "B"
            _draw_bev(ax, ep, color=color, label=f"{lbl}  score={score:.2f}" if score else lbl)
            # Border
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_color(color)
                spine.set_linewidth(3)

        # ── Depth images ─────────────────────────────────
        for ax, color, ep, lbl in [
            (self.ax_depth_a, "#E74C3C", ep_a, "A"),
            (self.ax_depth_b, "#3498DB", ep_b, "B"),
        ]:
            ax.cla()
            _draw_depth(ax, ep, color=color, label=lbl)

        # ── Curves ────────────────────────────────────────
        t_a = np.arange(len(sc_a))
        t_b = np.arange(len(sc_b))

        for ax, va, vb, ylbl in [
            (self.ax_score, (t_a, sc_a), (t_b, sc_b), "Step Score"),
            (self.ax_speed, (t_a, sp_a), (t_b, sp_b), "|Lin Vel|"),
            (self.ax_dist,  (t_a, ds_a), (t_b, ds_b), "Min Dist (m)"),
        ]:
            ax.cla()
            ax.plot(va[0], va[1], color="#E74C3C", lw=1.5, alpha=0.8, label="A")
            ax.plot(vb[0], vb[1], color="#3498DB", lw=1.5, alpha=0.8, label="B")
            ax.set_ylabel(ylbl, fontsize=9)
            ax.grid(True, alpha=0.2)
            ax.legend(loc="upper right", fontsize=7)

            # Proximity shading
            for i, d in enumerate(ds_a):
                if d < 3.0:
                    ax.axvspan(i - 0.5, i + 0.5, color="#E74C3C", alpha=0.08, lw=0)
            for i, d in enumerate(ds_b):
                if d < 3.0:
                    ax.axvspan(i - 0.5, i + 0.5, color="#3498DB", alpha=0.08, lw=0)

        self.ax_score.axhline(0, color="green", lw=0.8, alpha=0.3)
        self.ax_dist.axhline(3.0, color="orange", lw=0.8, ls="--", alpha=0.5)
        self.ax_dist.set_xlabel("Step", fontsize=9)

        # ── Label ──────────────────────────────────────────
        lbl_map = {1: "A > B  (A preferred)", 0: "B > A  (B preferred)", -1: "A ≈ B  (tie)"}
        clr_map = {1: "#E74C3C", 0: "#3498DB", -1: "gray"}
        txt = lbl_map.get(label, f"label={label}")
        self.label_text.set_text(txt)
        self.label_text.set_color(clr_map.get(label, "gray"))
        self.info_text.set_text(
            f"Pair {self.idx + 1} / {self.n}    "
            f"steps: A={len(ep_a['steps'])} B={len(ep_b['steps'])}    "
            f"A score={ra:.2f}  B score={rb:.2f}    "
            f"← → navigate   q quit"
        )

        self.fig.canvas.draw_idle()

    # ── keyboard ────────────────────────────────────────────

    def _on_key(self, event):
        if event.key in ("right", "d", "n"):
            self.idx = min(self.idx + 1, self.n - 1)
            self._update()
        elif event.key in ("left", "a", "p"):
            self.idx = max(self.idx - 1, 0)
            self._update()
        elif event.key in ("q", "escape"):
            plt.close(self.fig)


# ═══════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════

def main():
    matplotlib.use("TkAgg")
    p = argparse.ArgumentParser(description="Interactive preference-pair viewer")
    p.add_argument("--buffer", default="output/pref_data/buffer.pkl")
    p.add_argument("--rule-type", default="avoid", choices=["avoid", "slow", "fast"])
    p.add_argument("--max-show", type=int, default=200,
                   help="Only load first N pairs (large buffers)")
    args = p.parse_args()

    buf = CrowdSimPrefBuffer.load(args.buffer)
    pairs = buf.pairs[:args.max_show]
    if not pairs:
        print("No pairs in buffer.")
        return

    print(f"[CheckPairs] {len(pairs)} pairs, rule={args.rule_type}, dist={buf.label_distribution()}")
    viewer = PairViewer(pairs, args.rule_type)
    plt.show()


if __name__ == "__main__":
    main()
