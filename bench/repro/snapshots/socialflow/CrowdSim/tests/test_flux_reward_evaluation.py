"""Tests for FLUX reward dataset inference and browser navigation."""

from __future__ import annotations

import numpy as np

from CrowdSim.tools.evaluate_flux_reward import navigation_target, prediction_metrics


def test_prediction_metrics_reports_pair_top1_and_local_accuracy() -> None:
    teacher = np.asarray([[3.0, 2.0, 1.0], [0.0, 2.0, 1.0]])
    pairs = np.asarray(
        [[0, 0, 1, 1, 1.0], [1, 1, 0, 1, 2.0]], dtype=np.float32
    )
    metrics, diagnostics = prediction_metrics(
        teacher * 2.0,
        teacher,
        pairs,
        observation_ids=[0, 1],
        observation_count=2,
    )
    assert metrics["pair_accuracy"] == 1.0
    assert metrics["top1_agreement"] == 1.0
    assert metrics["mean_teacher_regret"] == 0.0
    np.testing.assert_allclose(diagnostics["pair_accuracy"], 1.0)


def test_navigation_target_clamps_and_jumps() -> None:
    assert navigation_target(0, "left", 25) == 0
    assert navigation_target(0, "right", 25) == 1
    assert navigation_target(5, "pageup", 25) == 0
    assert navigation_target(5, "pagedown", 25) == 15
    assert navigation_target(5, "home", 25) == 0
    assert navigation_target(5, "end", 25) == 24
    assert navigation_target(5, "r", 25, random_index=17) == 17
