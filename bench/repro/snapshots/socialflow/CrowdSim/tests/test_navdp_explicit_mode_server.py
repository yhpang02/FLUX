from __future__ import annotations

import numpy as np
import torch

from CrowdSim.flux.benchmark.navdp_mode_benchmark import (
    NavDPExplicitModeAdapter,
    balanced_mode_schedule,
    cost_navigation_rule_candidates,
    prior_argmax_schedule,
)
from CrowdSim.flux.models.trajectory_modes_k16 import MODE_COUNT


def test_sixteen_candidate_schedule_is_balanced_over_joint_modes():
    cursor = np.zeros(1, dtype=np.int64)
    counts = torch.zeros(MODE_COUNT, dtype=torch.long)
    for _ in range(MODE_COUNT):
        modes, cursor = balanced_mode_schedule(cursor, 16)
        assert modes.shape == (1, 16)
        counts += torch.bincount(modes[0], minlength=MODE_COUNT)
    assert counts.tolist() == [16] * MODE_COUNT


def test_rule_cost_uses_endpoint_goal_distance_not_critic():
    trajectories = torch.zeros(1, 3, 4, 3)
    trajectories[0, 0, :, 0] = torch.linspace(0.5, 2.0, 4)
    trajectories[0, 1, :, 0] = torch.linspace(1.0, 4.0, 4)
    trajectories[0, 2, :, 0] = torch.linspace(1.5, 6.0, 4)
    costs = cost_navigation_rule_candidates(
        torch.tensor([[4.0, 0.0, 0.0]]), trajectories
    )
    assert costs.argmin(dim=1).tolist() == [1]
    assert costs[0, 1] < costs[0, 0]
    assert costs[0, 1] < costs[0, 2]


def test_prior_argmax_schedule_selects_one_maximum_probability_mode():
    logits = torch.full((2, MODE_COUNT), -4.0)
    logits[0, 7] = 3.0
    logits[1, 2] = 5.0
    counts, modes, prior = prior_argmax_schedule(logits)
    assert modes.tolist() == [[7], [2]]
    assert counts.sum(dim=1).tolist() == [1, 1]
    assert counts[0, 7] == counts[1, 2] == 1
    torch.testing.assert_close(
        prior.gather(1, modes), prior.max(dim=1, keepdim=True).values
    )


def test_mode_decision_validation():
    adapter = NavDPExplicitModeAdapter(
        object(), candidates=1, mode_decision="prior_argmax"
    )
    assert adapter.mode_decision == "prior_argmax"
    assert adapter.candidates == 1
    try:
        NavDPExplicitModeAdapter(object(), mode_decision="unknown")
    except ValueError as error:
        assert "mode_decision" in str(error)
    else:
        raise AssertionError("unknown mode decision must be rejected")


def test_depth_preprocessing_preserves_metric_range_and_shape():
    depth = np.ones((2, 480, 640, 1), dtype=np.float32)
    prepared = NavDPExplicitModeAdapter._prepare_depth_meters(depth)
    assert prepared.shape == (2, 224, 224, 1)
    assert prepared.dtype == np.float32
    assert prepared.max() == 1.0
    assert prepared.min() == 0.0  # square letterbox padding


def test_debug_rows_keep_mode_probability_and_selection_fields_aligned():
    mode_ids = [list(range(MODE_COUNT))]
    prior = [1.0 / MODE_COUNT] * MODE_COUNT
    rows = [
        {"index": index, "mode": mode, "prior": prior[mode],
         "selected": index == 7, "final_cost": float(index),
         "selection_state": "SELECTED" if index == 7 else "SCORED"}
        for index, mode in enumerate(mode_ids[0])
    ]
    assert len(rows) == MODE_COUNT
    assert [row["prior"] for row in rows] == [prior[row["mode"]] for row in rows]
    assert sum(row["selected"] for row in rows) == 1
    assert {row["selection_state"] for row in rows} == {"SELECTED", "SCORED"}


def test_history_updates_at_point_three_two_second_sim_intervals():
    adapter = NavDPExplicitModeAdapter(object(), candidates=16, history_interval_s=0.32)
    adapter.reset(2, intrinsic=np.eye(3))
    first = np.zeros((2, 3, 4, 4), dtype=np.uint8)
    second = np.ones_like(first)
    adapter._update_timed_history(first, [0.0, 0.0])
    adapter._update_timed_history(second, [0.16, 0.31])
    assert [len(value) for value in adapter.history.histories] == [1, 1]
    adapter._update_timed_history(second, [0.32, 0.33])
    assert [len(value) for value in adapter.history.histories] == [2, 2]
