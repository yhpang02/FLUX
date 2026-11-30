"""Standalone tests for preference collection — no Isaac Sim needed.

Covers:
  - PreferenceRule (avoid only)
  - CrowdSimPrefBuffer: run-A / run-B same-route pairing, segment extraction
  - pack_crowdsim_step format
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import numpy as np

# Ensure CrowdSim is importable
_PROJECT = Path(__file__).resolve().parents[2]
if str(_PROJECT) not in sys.path:
    sys.path.insert(0, str(_PROJECT))

from CrowdSim.pref.pref_buffer import CrowdSimPrefBuffer, PreferenceRule, pack_crowdsim_step


# ═══════════════════════════════════════════════════════════════════
# helpers
# ═══════════════════════════════════════════════════════════════════

def _make_step(dist: float, lin_vel: float = 0.5, ang_vel: float = 0.0,
               goal_xy=(10.0, 0.0), robot_xy=(0.0, 0.0), robot_yaw=0.0,
               n_neighbors=2) -> dict:
    """Synthetic CrowdSim step."""
    obs = np.zeros(30, dtype=np.float32)
    obs[0] = np.linalg.norm(np.array(goal_xy) - np.array(robot_xy)) / 10.0
    obs[3] = lin_vel / 2.0
    obs[4] = ang_vel / 2.0
    obs[5] = dist / 4.0
    action = np.array([lin_vel, ang_vel], dtype=np.float32)
    neighbors = [[robot_xy[0] + dist * np.cos(a),
                  robot_xy[1] + dist * np.sin(a)]
                 for a in np.linspace(0, 2 * np.pi, n_neighbors + 1)[1:]]
    return pack_crowdsim_step(
        robot_obs=obs, robot_action=action,
        robot_xy=np.array(robot_xy, dtype=np.float32),
        robot_yaw=robot_yaw,
        goal_xy=np.array(goal_xy, dtype=np.float32),
        min_dist=dist,
        neighbors_xy=neighbors,
    )


def _run_episode(buf: CrowdSimPrefBuffer, env_id: int, n_steps: int,
                 dist: float, goal_xy=(10.0, 0.0)) -> bool:
    """Add *n_steps* identical steps and call end_episode. Returns should_repeat."""
    for _ in range(n_steps):
        buf.add_step(env_id, _make_step(dist=dist, goal_xy=goal_xy))
    return buf.end_episode(env_id, goal_xy=np.array(goal_xy, dtype=np.float32))


# ═══════════════════════════════════════════════════════════════════
# Test 1: PreferenceRule (avoid only)
# ═══════════════════════════════════════════════════════════════════

def test_rule_avoid_safe_preferred():
    """avoid: higher clearance → higher score → label=1 (A preferred)."""
    rule = PreferenceRule()
    steps_a = [_make_step(dist=3.0)] * 20   # safe
    steps_b = [_make_step(dist=0.5)] * 20   # risky
    label = rule.compute_label({"steps": steps_a}, {"steps": steps_b})
    assert label == 1, f"safe(A) should be preferred, got label={label}"
    print("  ✓ avoid: safe(A) preferred over risky(B)")


def test_rule_avoid_risky_preferred():
    """If B is safer than A, label should be 0."""
    rule = PreferenceRule()
    steps_a = [_make_step(dist=0.5)] * 20   # risky
    steps_b = [_make_step(dist=3.0)] * 20   # safe
    label = rule.compute_label({"steps": steps_a}, {"steps": steps_b})
    assert label == 0, f"safe(B) should be preferred, got label={label}"
    print("  ✓ avoid: safe(B) preferred over risky(A)  → label=0")


def test_rule_tie():
    """Identical episodes → tie (-1)."""
    rule = PreferenceRule(eps=0.1)
    steps = [_make_step(dist=2.0)] * 20
    label = rule.compute_label({"steps": steps}, {"steps": steps})
    assert label == -1, f"identical episodes should tie, got label={label}"
    print("  ✓ tie: identical episodes → -1")


# ═══════════════════════════════════════════════════════════════════
# Test 2: CrowdSimPrefBuffer — run-A / run-B pairing
# ═══════════════════════════════════════════════════════════════════

SEG = 10   # small segment length for fast tests


def test_buffer_run_a_returns_repeat():
    """end_episode after run-A must return True (should_repeat)."""
    buf = CrowdSimPrefBuffer(num_envs=1, segment_len=SEG)
    repeat = _run_episode(buf, 0, n_steps=SEG + 5, dist=2.0)
    assert repeat is True, f"run-A should return should_repeat=True, got {repeat}"
    assert len(buf.pairs) == 0, "no pair yet after run-A"
    print("  ✓ run-A returns should_repeat=True, no pair yet")


def test_buffer_run_b_creates_pair():
    """run-A then run-B → 1 pair, run-B returns False."""
    buf = CrowdSimPrefBuffer(num_envs=1, segment_len=SEG)

    # Run A: safe
    repeat_a = _run_episode(buf, 0, n_steps=SEG + 5, dist=3.0)
    assert repeat_a is True

    # Run B: risky
    repeat_b = _run_episode(buf, 0, n_steps=SEG + 5, dist=0.3)
    assert repeat_b is False, f"run-B should return False, got {repeat_b}"
    assert len(buf.pairs) == 1, f"expected 1 pair, got {len(buf.pairs)}"

    _, _, label = buf.pairs[0]
    assert label == 1, f"safe run-A preferred over risky run-B, got label={label}"
    print(f"  ✓ run-A/run-B: 1 pair created, label={label}")


def test_buffer_multi_env():
    """Multiple envs pair independently."""
    n = 4
    buf = CrowdSimPrefBuffer(num_envs=n, segment_len=SEG, max_pairs=100)

    for env_id in range(n):
        _run_episode(buf, env_id, n_steps=SEG + 5, dist=2.5)   # run A
        _run_episode(buf, env_id, n_steps=SEG + 5, dist=0.4)   # run B

    assert len(buf.pairs) == n, f"expected {n} pairs, got {len(buf.pairs)}"
    print(f"  ✓ multi-env: {n} pairs from {n} envs")


def test_buffer_pair_sequence():
    """Three routes → 3 pairs (each route = 2 episodes)."""
    buf = CrowdSimPrefBuffer(num_envs=1, segment_len=SEG, max_pairs=100)

    for _ in range(3):
        _run_episode(buf, 0, n_steps=SEG + 5, dist=3.0)   # run A
        _run_episode(buf, 0, n_steps=SEG + 5, dist=0.5)   # run B

    assert len(buf.pairs) == 3, f"expected 3 pairs, got {len(buf.pairs)}"
    print(f"  ✓ pair sequence: 3 routes → {len(buf.pairs)} pairs")


def test_buffer_run_a_discarded_if_too_short():
    """run-A shorter than segment_len is discarded; next episode is also run-A."""
    buf = CrowdSimPrefBuffer(num_envs=1, segment_len=SEG)
    # Short run-A → discarded, should NOT request repeat
    repeat = _run_episode(buf, 0, n_steps=SEG - 1, dist=2.0)
    assert repeat is False, "short run-A should be discarded (return False)"
    assert buf._run_idx[0] == 0, "run_idx should stay at 0 after discard"
    assert len(buf.pairs) == 0
    print("  ✓ short run-A discarded → run_idx stays 0, no repeat")


def test_buffer_run_b_discarded_if_too_short():
    """Short run-B is discarded; no pair produced; next episode is run-A."""
    buf = CrowdSimPrefBuffer(num_envs=1, segment_len=SEG)
    _run_episode(buf, 0, n_steps=SEG + 5, dist=2.0)  # run A ok
    # Short run-B → discarded
    repeat = _run_episode(buf, 0, n_steps=SEG - 1, dist=0.5)
    assert repeat is False
    assert len(buf.pairs) == 0
    assert buf._run_idx[0] == 0, "run_idx resets to 0 after failed run-B"
    print("  ✓ short run-B discarded → 0 pairs, run_idx resets to 0")


def test_buffer_save_load():
    """Save and reload preserves pairs and segment_len."""
    buf = CrowdSimPrefBuffer(num_envs=2, segment_len=SEG, max_pairs=100)
    for env_id in range(2):
        _run_episode(buf, env_id, n_steps=SEG + 5, dist=2.5)
        _run_episode(buf, env_id, n_steps=SEG + 5, dist=0.4)

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "test_buffer.pkl")
        buf.save(path)
        loaded = CrowdSimPrefBuffer.load(path)
        assert len(loaded) == len(buf), f"load mismatch: {len(loaded)} vs {len(buf)}"
        assert loaded.segment_len == buf.segment_len
        for (_, _, la), (_, _, lb) in zip(buf.pairs, loaded.pairs):
            assert la == lb, f"label mismatch after reload"
        print(f"  ✓ save/load: {len(loaded)} pairs preserved, segment_len={loaded.segment_len}")


def test_buffer_max_pairs():
    """Old pairs evicted when over max_pairs."""
    buf = CrowdSimPrefBuffer(num_envs=1, segment_len=SEG, max_pairs=3)
    for _ in range(5):                   # 5 complete routes → up to 5 pairs
        _run_episode(buf, 0, n_steps=SEG + 5, dist=3.0)
        _run_episode(buf, 0, n_steps=SEG + 5, dist=0.5)
    assert len(buf.pairs) == 3, f"max_pairs=3 should cap at 3, got {len(buf.pairs)}"
    print(f"  ✓ max_pairs: capped at {len(buf.pairs)}")


def test_buffer_sample_pairs():
    """sample_pairs returns requested batch size with valid format."""
    buf = CrowdSimPrefBuffer(num_envs=2, segment_len=SEG, max_pairs=100)
    for env_id in range(2):
        _run_episode(buf, env_id, n_steps=SEG + 5, dist=3.0)
        _run_episode(buf, env_id, n_steps=SEG + 5, dist=0.4)

    pairs = buf.sample_pairs(8)
    assert len(pairs) == 8
    for a, b, lbl in pairs:
        assert "steps" in a and "steps" in b
        assert lbl in (0, 1)
    print(f"  ✓ sample_pairs: {len(pairs)} samples, valid format")


# ═══════════════════════════════════════════════════════════════════
# Test 3: Segment extraction
# ═══════════════════════════════════════════════════════════════════

def test_segment_equal_length():
    """Both segments in a pair are exactly segment_len steps."""
    buf = CrowdSimPrefBuffer(num_envs=1, segment_len=50, max_pairs=100)
    _run_episode(buf, 0, n_steps=80, dist=3.0)
    _run_episode(buf, 0, n_steps=80, dist=0.3)
    assert len(buf.pairs) == 1
    seg_a, seg_b, _ = buf.pairs[0]
    assert len(seg_a["steps"]) == 50, f"seg_a len={len(seg_a['steps'])}, want 50"
    assert len(seg_b["steps"]) == 50, f"seg_b len={len(seg_b['steps'])}, want 50"
    print("  ✓ segment_equal_length: both segments = 50 steps")


def test_segment_anchor_at_danger():
    """Segment is anchored at the most dangerous moment (min-distance low point)."""
    buf = CrowdSimPrefBuffer(num_envs=1, segment_len=10, max_pairs=100)

    # Run A: safe overall but dips to 0.5 in the middle → segment should be in that zone
    steps_a = (
        [_make_step(dist=4.0)] * 40
        + [_make_step(dist=0.5)] * 20
        + [_make_step(dist=4.0)] * 40
    )
    for s in steps_a:
        buf.add_step(0, s)
    buf.end_episode(0, goal_xy=np.array([10.0, 0.0]))

    # Run B: dangerous throughout (0.3) → clearly worse than run-A, no tie
    steps_b = [_make_step(dist=0.3)] * 100
    for s in steps_b:
        buf.add_step(0, s)
    buf.end_episode(0, goal_xy=np.array([10.0, 0.0]))

    assert len(buf.pairs) == 1, f"expected 1 pair, got {len(buf.pairs)}"
    seg_a, seg_b, _ = buf.pairs[0]

    # run-A segment should be anchored in the danger window (dist ≈ 0.5)
    min_dist_a = min(s["min_dist_mov"] for s in seg_a["steps"])
    assert min_dist_a < 1.0, f"run-A segment should cover the danger zone, min={min_dist_a}"

    # run-B segment should be from the uniformly dangerous episode
    min_dist_b = min(s["min_dist_mov"] for s in seg_b["steps"])
    assert min_dist_b < 0.5, f"run-B segment should be in the dangerous zone, min={min_dist_b}"

    print(f"  ✓ anchor at danger: run-A min={min_dist_a:.2f}, run-B min={min_dist_b:.2f}")


# ═══════════════════════════════════════════════════════════════════
# Test 4: pack_crowdsim_step
# ═══════════════════════════════════════════════════════════════════

def test_pack_step():
    """Format converter produces correct dict."""
    step = pack_crowdsim_step(
        robot_obs=np.ones(30, dtype=np.float32),
        robot_action=np.array([0.5, -0.2], dtype=np.float32),
        robot_xy=np.array([1.0, 2.0], dtype=np.float32),
        robot_yaw=1.57,
        goal_xy=np.array([10.0, 5.0], dtype=np.float32),
        min_dist=2.5,
        neighbors_xy=[[3.0, 4.0]],
    )
    assert step["sys_state"].shape == (30,)
    assert np.allclose(step["action"], [0.5, -0.2], atol=1e-6)
    assert step["robot_pose"] == [1.0, 2.0, 1.57]
    assert step["goal_position"] == [10.0, 5.0]
    assert step["min_dist_mov"] == 2.5
    assert step["mov_obs"] == [[3.0, 4.0]]
    assert step["depth"].shape == (64, 64)
    print("  ✓ pack_crowdsim_step: all fields correct")


def test_pack_step_custom_depth_size():
    """depth_size parameter is respected."""
    step = pack_crowdsim_step(
        robot_obs=np.zeros(30, dtype=np.float32),
        robot_action=np.zeros(2, dtype=np.float32),
        robot_xy=np.zeros(2, dtype=np.float32),
        robot_yaw=0.0,
        goal_xy=np.zeros(2, dtype=np.float32),
        min_dist=1.0,
        neighbors_xy=[],
        depth_size=32,
    )
    assert step["depth"].shape == (32, 32), f"expected (32,32), got {step['depth'].shape}"
    print("  ✓ pack_crowdsim_step: depth_size=32 respected")


def test_buffer_requires_segment_len():
    """CrowdSimPrefBuffer raises if segment_len is not a positive int."""
    try:
        CrowdSimPrefBuffer(num_envs=1, segment_len=0)
        assert False, "should have raised ValueError"
    except ValueError:
        pass
    try:
        CrowdSimPrefBuffer(num_envs=1, segment_len=-5)
        assert False, "should have raised ValueError"
    except ValueError:
        pass
    print("  ✓ ValueError raised for invalid segment_len")


# ═══════════════════════════════════════════════════════════════════
# runner
# ═══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=== PreferenceRule (avoid) ===")
    test_rule_avoid_safe_preferred()
    test_rule_avoid_risky_preferred()
    test_rule_tie()

    print("\n=== CrowdSimPrefBuffer — run-A/run-B pairing ===")
    test_buffer_run_a_returns_repeat()
    test_buffer_run_b_creates_pair()
    test_buffer_multi_env()
    test_buffer_pair_sequence()
    test_buffer_run_a_discarded_if_too_short()
    test_buffer_run_b_discarded_if_too_short()
    test_buffer_save_load()
    test_buffer_max_pairs()
    test_buffer_sample_pairs()

    print("\n=== Segment extraction ===")
    test_segment_equal_length()
    test_segment_anchor_at_danger()

    print("\n=== pack_crowdsim_step ===")
    test_pack_step()
    test_pack_step_custom_depth_size()
    test_buffer_requires_segment_len()

    print(f"\n{'─' * 50}")
    print("All tests passed!")
