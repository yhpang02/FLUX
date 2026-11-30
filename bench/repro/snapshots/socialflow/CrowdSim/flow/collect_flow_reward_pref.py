"""Flow-based preference-data collection for CrowdSim reward model training.

Unlike ``pref_collect.py`` (same-route PPO run-A/run-B → compare segments),
this exploits the Flow policy: at **every** state ``s_t`` it generates N=8
candidate trajectories simultaneously.  We store the pair
``{s_t, a^i_{t:t+N}}`` and use the **executed** candidate's safety outcome
to create preference labels in the 28 possible (i, j) pairs.

Data format (per labelled pair)::

    {
        "obs":    np.ndarray(606,),       # full RL observation at s_t
        "depth":  np.ndarray(224, 224),   # depth at s_t
        "traj_a": np.ndarray(H, 2),       # candidate A: a_t, ..., a_{t+H-1}
        "traj_b": np.ndarray(H, 2),       # candidate B: a_t, ..., a_{t+H-1}
        "label":  int,                    # 1 = A safer, 0 = B safer
    }

Label strategy
--------------
At each step we store the N candidates.  The candidate *closest to the
executed action* (the rule-selected candidate in ``flow.act()``) inherits the
observed safety outcome.  Candidates ranking by proximity to executed produce
a total ordering → all N*(N-1)/2 pairs get labels.

Yield: 1 rollout step → 28 pairs (vs PPO: 2 rollouts → 1 pair).

Usage
-----
::

    python CrowdSim/flow/collect_flow_reward_pref.py \\
        --flow-ckpt output/flow_policy/20260704_004354/ckpt/flow_latest.pt \\
        --num-envs 4 --headless \\
        --segment-len 50 \\
        --num-episodes 500 \\
        --save-path output/pref_data/flow_pref_buffer.pkl
"""

from __future__ import annotations

import argparse
import pickle
import time
from datetime import datetime
from pathlib import Path
import sys

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from protomotions.utils.simulator_imports import import_simulator_before_torch  # noqa: E402
AppLauncher = import_simulator_before_torch("isaaclab")

torch.set_float32_matmul_precision("high")

from CrowdSim.flow.flow_policy import (  # noqa: E402
    FlowTrajectoryPolicy,
    apply_flow_checkpoint_to_config,
)
from CrowdSim.utils.config_loader import cfg_path as _cfg_path, load_config  # noqa: E402
from CrowdSim.world.builder import build_env  # noqa: E402


def cfg_path(p: str) -> Path:
    return _cfg_path(p, PROJECT_ROOT)


# ═══════════════════════════════════════════════════════════════════
# Labelled-pair buffer
# ═══════════════════════════════════════════════════════════════════

class FlowPrefBuffer:
    """Accumulates (obs, depth, N candidates, executed_action) per step,
    emits labelled pairs at segment boundaries.
    """

    def __init__(
        self,
        num_envs: int,
        segment_len: int = 50,
        horizon: int = 8,
        n_candidates: int = 8,
        max_pairs: int = 50_000,
    ):
        self.num_envs      = num_envs
        self.segment_len   = segment_len
        self.horizon       = horizon
        self.n_candidates  = n_candidates
        self.max_pairs     = max_pairs

        # Per-env live steps for the current segment
        self._live: list[list[dict]] = [[] for _ in range(num_envs)]

        # St labelled pairs
        self.pairs: list[dict] = []

        # Stats
        self.episode_count  = 0
        self.segment_count  = 0

    def add_step(
        self,
        env_id: int,
        obs: np.ndarray,
        depth: np.ndarray,
        candidates: np.ndarray,
        executed_action: np.ndarray,
        min_dist: float,
    ) -> None:
        self._live[env_id].append({
            "obs":        obs.copy(),
            "depth":      depth.copy(),
            "candidates": candidates.copy(),
            "action":     executed_action.copy(),
            "min_dist":   float(min_dist),
        })

    def end_segment(self, env_id: int) -> None:
        """Finalise current segment → emit pairwise labels."""
        steps = list(self._live[env_id])
        self._live[env_id].clear()
        if len(steps) < 4:
            return

        self.segment_count += 1

        # Rolling safety score over the segment
        dists = np.array([s["min_dist"] for s in steps], dtype=np.float32)
        safety = np.tanh((dists - 1.2) * 2.0)  # higher = safer

        for t, step in enumerate(steps):
            cands = step["candidates"]    # (N, H, 2)
            N = cands.shape[0]
            if N < 2:
                continue

            # Future safety over the horizon window
            future = safety[t: min(t + self.horizon, len(safety))]
            step_safety = float(np.mean(future)) if len(future) > 0 else 0.0

            # Rank candidates by proximity to executed action
            # (executed led to the observed outcome → closer = better)
            executed = step["action"]     # (2,)
            dists_to_executed = np.array([
                np.linalg.norm(cands[i, 0] - executed) for i in range(N)
            ])
            ranking = np.argsort(dists_to_executed)  # 0 = closest = best

            # Emit all N*(N-1)/2 pairs
            for ii in range(N):
                for jj in range(ii + 1, N):
                    i, j = ranking[ii], ranking[jj]
                    self.pairs.append({
                        "obs":    step["obs"],
                        "depth":  step["depth"],
                        "traj_a": cands[i],
                        "traj_b": cands[j],
                        "label":  1,
                    })
                    # Reverse for balance
                    self.pairs.append({
                        "obs":    step["obs"],
                        "depth":  step["depth"],
                        "traj_a": cands[j],
                        "traj_b": cands[i],
                        "label":  0,
                    })

        # Trim to max_pairs (FIFO)
        while len(self.pairs) > self.max_pairs:
            self.pairs.pop(0)

    def end_episode(self, env_id: int) -> None:
        self.end_segment(env_id)
        self.episode_count += 1

    def save(self, path: str) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "num_envs":      self.num_envs,
            "segment_len":   self.segment_len,
            "horizon":       self.horizon,
            "n_candidates":  self.n_candidates,
            "episode_count": self.episode_count,
            "segment_count": self.segment_count,
            "pairs":         self.pairs,
        }
        with open(p, "wb") as f:
            pickle.dump(data, f)
        print(f"[FlowPref] Saved {len(self.pairs):,} pairs from "
              f"{self.segment_count} segments → {p}")

    @classmethod
    def load(cls, path: str) -> "FlowPrefBuffer":
        with open(path, "rb") as f:
            data = pickle.load(f)
        buf = cls(
            num_envs=data["num_envs"],
            segment_len=data["segment_len"],
            horizon=data["horizon"],
            n_candidates=data["n_candidates"],
        )
        buf.episode_count = data["episode_count"]
        buf.segment_count = data["segment_count"]
        buf.pairs = data["pairs"]
        return buf

    def __len__(self) -> int:
        return len(self.pairs)


# ═══════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Flow-based preference data collection for reward model.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--flow-ckpt",    required=True)
    p.add_argument("--env-config",   default="CrowdSim/config/env.yaml")
    p.add_argument("--num-envs",     type=int, default=4)
    p.add_argument("--headless",     action="store_true")
    p.add_argument("--segment-len",  type=int, default=50)
    p.add_argument("--horizon",      type=int, default=8)
    p.add_argument("--n-candidates", type=int, default=8)
    p.add_argument("--num-episodes", type=int, default=500)
    p.add_argument("--max-pairs",    type=int, default=50_000)
    p.add_argument("--save-path",    default="output/pref_data/flow_pref_buffer.pkl")
    return p.parse_args()


# ═══════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════

def main() -> None:
    args = parse_args()
    config = load_config(cfg_path(args.env_config))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt_path = Path(args.flow_ckpt).expanduser().resolve()
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    apply_flow_checkpoint_to_config(config, checkpoint)

    result = build_env(config, num_envs=args.num_envs, headless=args.headless)
    if result is None:
        return
    env, agent, nav_manager, runtime = result

    # Load flow policy
    flow, loaded_step, _ = FlowTrajectoryPolicy.from_checkpoint(
        ckpt_path, device=device, n_samples=args.n_candidates
    )
    flow.eval()
    print(f"[FlowPref] Loaded flow ckpt {ckpt_path.name}  step={loaded_step}")

    buf = FlowPrefBuffer(
        num_envs=nav_manager.config.num_robots,
        segment_len=args.segment_len,
        horizon=args.horizon,
        n_candidates=args.n_candidates,
        max_pairs=args.max_pairs,
    )

    agent.eval()
    done_indices = None
    step = 0
    total_episodes = 0
    t0 = time.time()

    save_path = args.save_path
    p = Path(save_path)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_path_ts = str(p.parent / f"{p.stem}_{ts}{p.suffix}")

    print(f"[FlowPref] Collecting {args.num_episodes} episodes "
          f"({nav_manager.config.num_robots} envs)  "
          f"seg_len={args.segment_len}  N={args.n_candidates}")

    try:
        while total_episodes < args.num_episodes:
            obs, _ = env.reset(done_indices)
            obs = agent.add_agent_info_to_obs(obs)
            obs_td = agent.obs_dict_to_tensordict(obs)

            with torch.no_grad():
                model_outs = agent.model(obs_td)
                humanoid_action = model_outs.get("mean_action", model_outs["action"])

            robot_obs, robot_neighbors, neighbor_mask, robot_depth, _robot_map = nav_manager.get_robot_rl_observations()
            if flow.map_enabled:
                if _robot_map is None:
                    raise ValueError(
                        "CFM checkpoint requires map input, but CrowdSim returned none"
                    )
                robot_obs = torch.cat(
                    (robot_obs, _robot_map.flatten(start_dim=1)), dim=1
                )
            robot_rgb = getattr(nav_manager, "_robot_last_rgb", None)

            with torch.no_grad():
                robot_action, trajs = flow.act(robot_obs, robot_depth, robot_rgb, robot_neighbors, neighbor_mask)

            # Record step
            robot_obs_np = robot_obs.detach().cpu().numpy()
            robot_act_np = robot_action.detach().cpu().numpy()
            robot_depth_np = (
                robot_depth.detach().cpu().numpy()
                if robot_depth is not None
                else np.zeros(
                    (nav_manager.config.num_robots,
                     nav_manager.config.rl_depth_size,
                     nav_manager.config.rl_depth_size),
                    dtype=np.float32,
                )
            )
            trajs_np = trajs.detach().cpu().numpy()

            for i in range(nav_manager.config.num_robots):
                buf.add_step(
                    env_id=i,
                    obs=robot_obs_np[i],
                    depth=robot_depth_np[i],
                    candidates=trajs_np[i],
                    executed_action=robot_act_np[i],
                    min_dist=nav_manager.robot_min_dist(i),
                )

            # Step env
            nav_manager.set_robot_rl_actions(robot_action)
            _, _, dones, _, _ = env.step(humanoid_action)
            _, _, robot_done, _, _, _, _, _ = nav_manager.get_robot_rl_feedback()

            robot_done_np = (
                robot_done.detach().cpu().numpy()
                if hasattr(robot_done, "detach")
                else np.asarray(robot_done)
            )
            total_episodes += int(robot_done_np.sum())

            for i in range(nav_manager.config.num_robots):
                if robot_done_np[i]:
                    buf.end_episode(i)

            nav_manager.reset_robot_rl_episodes(robot_done)
            done_indices = dones.nonzero(as_tuple=False).squeeze(-1)

            # Periodic segment finalisation
            step += 1
            if step % args.segment_len == 0:
                for i in range(nav_manager.config.num_robots):
                    if len(buf._live[i]) > 0:
                        buf.end_segment(i)

            if step % 500 == 0:
                elapsed = time.time() - t0
                print(f"  step {step:,}  episodes={total_episodes}/{args.num_episodes}  "
                      f"pairs={len(buf):,}  {elapsed:.0f}s")

    except KeyboardInterrupt:
        print(f"\n[FlowPref] Interrupted after {total_episodes} episodes.")

    buf.save(save_path_ts)
    elapsed = time.time() - t0
    print(f"[FlowPref] Done. {elapsed:.0f}s elapsed.  Data → {save_path_ts}")


if __name__ == "__main__":
    main()
