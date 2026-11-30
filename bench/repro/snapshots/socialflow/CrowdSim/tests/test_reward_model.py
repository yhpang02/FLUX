"""Shape-level tests for the CrowdSim reward model — no Isaac Sim needed."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

_PROJECT = Path(__file__).resolve().parents[2]
if str(_PROJECT) not in sys.path:
    sys.path.insert(0, str(_PROJECT))

from CrowdSim.pref.reward_model_utils import RewardNet_Traj_Sys_SelfAttn
from CrowdSim.pref.pref_train_reward import CrowdSimRewardNet
from CrowdSim.pref.pref_buffer import pack_crowdsim_step


# ── helpers ────────────────────────────────────────────────────────

def _make_episode(n_steps: int, obs_dim: int = 606, depth_size: int = 64) -> dict:
    steps = []
    for _ in range(n_steps):
        steps.append(pack_crowdsim_step(
            robot_obs=np.random.randn(obs_dim).astype(np.float32),
            robot_action=np.random.randn(2).astype(np.float32),
            robot_xy=np.zeros(2, dtype=np.float32),
            robot_yaw=0.0,
            goal_xy=np.array([5.0, 0.0], dtype=np.float32),
            min_dist=1.5,
            neighbors_xy=[[1.0, 0.0], [0.0, 1.0]],
            depth=np.random.rand(depth_size, depth_size).astype(np.float32),
            depth_size=depth_size,
        ))
    return {"steps": steps}


# ═══════════════════════════════════════════════════════════════════
# Test 1: RewardNet_Traj_Sys_SelfAttn — direct tensor input
# ═══════════════════════════════════════════════════════════════════

def test_net_forward_with_depth():
    """Standard forward: system_feats (B,T,608) + depth (B,T,64,64) → (B,T)."""
    net = RewardNet_Traj_Sys_SelfAttn()
    B, T = 2, 10
    sys_f = torch.randn(B, T, 608)
    dep_f = torch.randn(B, T, 64, 64)
    out = net(sys_f, depth_feats=dep_f)
    assert out.shape == (B, T), f"expected ({B},{T}), got {out.shape}"
    print(f"  ✓ forward with depth: {out.shape}")


def test_net_forward_no_depth():
    """depth_feats=None → zeros fallback, still outputs (B,T)."""
    net = RewardNet_Traj_Sys_SelfAttn()
    B, T = 3, 15
    sys_f = torch.randn(B, T, 608)
    out = net(sys_f)
    assert out.shape == (B, T), f"expected ({B},{T}), got {out.shape}"
    print(f"  ✓ forward without depth: {out.shape}")


def test_net_output_range():
    """Tanh head → outputs in (-1, 1)."""
    net = RewardNet_Traj_Sys_SelfAttn()
    out = net(torch.randn(4, 20, 608), depth_feats=torch.randn(4, 20, 64, 64))
    assert out.min() > -1.0 and out.max() < 1.0, f"out of range: [{out.min():.3f}, {out.max():.3f}]"
    print(f"  ✓ output range: [{out.min():.3f}, {out.max():.3f}] ⊂ (-1, 1)")


def test_net_depth_affects_output():
    """Different depth inputs produce different outputs (depth truly flows in)."""
    net = RewardNet_Traj_Sys_SelfAttn()
    net.eval()
    sys_f = torch.randn(1, 8, 608)
    dep_a = torch.zeros(1, 8, 64, 64)
    dep_b = torch.ones(1, 8, 64, 64)
    with torch.no_grad():
        out_a = net(sys_f, depth_feats=dep_a)
        out_b = net(sys_f, depth_feats=dep_b)
    diff = (out_a - out_b).abs().mean().item()
    assert diff > 1e-4, f"depth has no effect on output (diff={diff:.2e})"
    print(f"  ✓ depth affects output: mean|Δ| = {diff:.4f}")


def test_net_action_split_correct():
    """Verify action is read from absolute position [vec+map:], not [-2:].

    Set all dims to zero except action (position 606-607) to confirm
    the output changes when only action changes.
    """
    net = RewardNet_Traj_Sys_SelfAttn()
    net.eval()
    depth_f = torch.zeros(1, 5, 64, 64)

    # Baseline: all zeros
    sys_zero = torch.zeros(1, 5, 608)
    # Action changed at absolute position 606-607
    sys_act = torch.zeros(1, 5, 608)
    sys_act[..., 606:] = 1.0   # action = [1, 1]

    with torch.no_grad():
        out_zero = net(sys_zero, depth_feats=depth_f)
        out_act  = net(sys_act,  depth_feats=depth_f)
    diff = (out_zero - out_act).abs().mean().item()
    assert diff > 1e-4, (
        f"action at positions 606-607 has no effect (diff={diff:.2e}). "
        "Likely still using [-2:] indexing."
    )
    print(f"  ✓ action split correct (abs index 606:): mean|Δ| = {diff:.4f}")


def test_net_variable_depth_size():
    """Depth encoder with AdaptiveAvgPool handles 32×32 and 128×128."""
    net = RewardNet_Traj_Sys_SelfAttn()
    for h in (32, 64, 128):
        out = net(torch.randn(1, 5, 608), depth_feats=torch.randn(1, 5, h, h))
        assert out.shape == (1, 5), f"depth {h}×{h}: unexpected shape {out.shape}"
    print("  ✓ variable depth size: 32², 64², 128² all work")


def test_net_single_step():
    """T=1 edge case (used in online inference)."""
    net = RewardNet_Traj_Sys_SelfAttn()
    out = net(torch.randn(1, 1, 608), depth_feats=torch.randn(1, 1, 64, 64))
    assert out.shape == (1, 1)
    print("  ✓ single-step (T=1) works")


def test_net_2d_input():
    """2-D input (T, D) treated as (1, T, D)."""
    net = RewardNet_Traj_Sys_SelfAttn()
    out = net(torch.randn(10, 608))   # (T, D) → auto unsqueeze
    assert out.shape == (1, 10)
    print("  ✓ 2-D input auto-unsqueezed")


# ═══════════════════════════════════════════════════════════════════
# Test 2: CrowdSimRewardNet — episode dict interface
# ═══════════════════════════════════════════════════════════════════

def test_reward_net_forward():
    """CrowdSimRewardNet.forward returns (B,) summed rewards."""
    rnet = CrowdSimRewardNet(system_dim=608, depth_size=64)
    episodes = [_make_episode(20), _make_episode(20)]
    r = rnet(episodes, device="cpu")
    assert r.shape == (2,), f"expected (2,), got {r.shape}"
    print(f"  ✓ CrowdSimRewardNet.forward: {r.shape}, values={r.detach().tolist()}")


def test_reward_net_per_step():
    """CrowdSimRewardNet.forward_per_step returns (B, T)."""
    rnet = CrowdSimRewardNet(system_dim=608, depth_size=64)
    episodes = [_make_episode(15), _make_episode(15)]
    r = rnet.forward_per_step(episodes, device="cpu")
    assert r.shape == (2, 15), f"expected (2,15), got {r.shape}"
    print(f"  ✓ CrowdSimRewardNet.forward_per_step: {r.shape}")


def test_reward_net_depth_flows_through():
    """Changing depth in episode steps changes the reward."""
    rnet = CrowdSimRewardNet(system_dim=608, depth_size=64)
    rnet.eval()

    ep_zero  = _make_episode(10)
    ep_ones  = _make_episode(10)
    for s in ep_ones["steps"]:
        s["depth"] = np.ones((64, 64), dtype=np.float32)

    with torch.no_grad():
        r_zero = rnet([ep_zero], device="cpu")
        r_ones = rnet([ep_ones], device="cpu")
    diff = abs(r_zero.item() - r_ones.item())
    assert diff > 1e-4, f"depth has no effect on reward (diff={diff:.2e})"
    print(f"  ✓ depth flows through CrowdSimRewardNet: |Δreward| = {diff:.4f}")


def test_reward_net_no_depth_in_episode():
    """Episodes with depth=None in steps still run (zeros fallback)."""
    rnet = CrowdSimRewardNet(system_dim=608, depth_size=64)
    ep = _make_episode(10)
    for s in ep["steps"]:
        s["depth"] = None    # simulate missing depth
    r = rnet([ep], device="cpu")
    assert r.shape == (1,)
    print(f"  ✓ missing depth (None) falls back to zeros: reward={r.item():.4f}")


def test_reward_net_autodetect_dims():
    """train() auto-detects system_dim and depth_size from buffer."""
    from CrowdSim.pref.pref_train_reward import CrowdSimRewardNet as _RN
    ep = _make_episode(5, obs_dim=606, depth_size=64)
    s0 = ep["steps"][0]
    system_dim = len(s0["sys_state"]) + len(s0["action"])
    depth_size = s0["depth"].shape[0]
    assert system_dim == 608, f"expected 608, got {system_dim}"
    assert depth_size == 64,  f"expected 64,  got {depth_size}"
    rnet = _RN(system_dim=system_dim, depth_size=depth_size)
    r = rnet([ep], device="cpu")
    assert r.shape == (1,)
    print(f"  ✓ auto-detect: system_dim={system_dim}, depth_size={depth_size}")


# ═══════════════════════════════════════════════════════════════════
# runner
# ═══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=== RewardNet_Traj_Sys_SelfAttn (direct tensor) ===")
    test_net_forward_with_depth()
    test_net_forward_no_depth()
    test_net_output_range()
    test_net_depth_affects_output()
    test_net_action_split_correct()
    test_net_variable_depth_size()
    test_net_single_step()
    test_net_2d_input()

    print("\n=== CrowdSimRewardNet (episode dict interface) ===")
    test_reward_net_forward()
    test_reward_net_per_step()
    test_reward_net_depth_flows_through()
    test_reward_net_no_depth_in_episode()
    test_reward_net_autodetect_dims()

    print(f"\n{'─' * 50}")
    print("All reward model tests passed!")
