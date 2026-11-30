"""Tests for the pedestrian-collision FLUX preference teacher."""

from __future__ import annotations

import numpy as np

from CrowdSim.fluxpref.labeling import (
    COMPONENT_NAMES,
    build_preference_pairs,
    score_candidates,
    score_pedestrian_trajectories,
    score_person_trajectory,
    visible_pedestrian_mask,
)


def _label_config() -> dict:
    return {
        "pedestrian_safety_distance": 3.0,
        "pedestrian_risk_weight": 10.0,
        "min_pedestrian_distance_difference": 0.05,
        "min_score_margin": 0.1,
        "max_pairs_per_observation": 32,
    }


def test_person_teacher_predicts_constant_velocity_collision() -> None:
    trajectory = np.stack(
        (np.linspace(0.5, 2.0, 4), np.zeros(4)), axis=-1
    ).astype(np.float32)
    quality, distance = score_person_trajectory(
        np.asarray([2.0, 1.0], np.float32),
        np.asarray([0.0, -1.0], np.float32),
        trajectory,
        prediction_dt=0.25,
        label_config=_label_config(),
    )
    assert distance < 0.7
    assert quality < -20.0


def test_teacher_scores_only_pedestrian_future_separation() -> None:
    trajectories = np.asarray(
        [
            [[0.5, 0.0], [1.0, 0.0], [1.5, 0.0]],
            [[0.5, 1.0], [1.0, 1.0], [1.5, 1.0]],
        ],
        dtype=np.float32,
    )
    quality, components = score_pedestrian_trajectories(
        np.asarray([[1.5, 0.0]], np.float32),
        np.zeros((1, 2), np.float32),
        trajectories,
        prediction_dt=0.1,
        label_config=_label_config(),
    )
    assert tuple(components.shape) == (2, len(COMPONENT_NAMES))
    assert quality[1] > quality[0]


def test_collection_requires_a_valid_teacher_pair() -> None:
    components = np.asarray([[[3.1], [3.2]]], np.float32)
    quality, measured = score_candidates(components, _label_config())
    pairs = build_preference_pairs(
        quality,
        min_score_margin=0.1,
        max_pairs_per_observation=32,
        seed=7,
        world_score_components=measured,
        label_config=_label_config(),
    )
    assert pairs.shape == (0, 5)

    components[0, 0, 0] = 0.5
    quality, measured = score_candidates(components, _label_config())
    pairs = build_preference_pairs(
        quality,
        min_score_margin=0.1,
        max_pairs_per_observation=32,
        seed=7,
        world_score_components=measured,
        label_config=_label_config(),
    )
    assert pairs.shape == (1, 5)


def test_visible_pedestrian_mask_matches_teacher_population() -> None:
    mask = visible_pedestrian_mask(
        np.asarray([0.25, 0.0], np.float32),
        0.0,
        np.asarray([[2.0, 0.0], [-1.0, 0.0], [2.0, 3.0]], np.float32),
        max_distance_m=4.0,
        half_angle_degrees=45.0,
    )
    np.testing.assert_array_equal(mask, [True, False, False])
