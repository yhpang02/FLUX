"""Tests for the independent pedestrian rear-passing preference rule."""

import numpy as np
import torch

from CrowdSim.flux.rewards.teacher_reward import score_rear_passing_numpy
from CrowdSim.fluxpref.preference_registry import (
    get_preference_labeler,
    get_preference_labeler_for_schema,
)
from CrowdSim.fluxpref.rear_passing_labeling import (
    TEACHER_SCHEMA,
    build_preference_pairs,
    score_pedestrian_trajectories,
)
from CrowdSim.fluxpref.relabel import relabel
from CrowdSim.tests.test_fluxpref_visualization import _payload
from CrowdSim.tools.evaluate_flux_reward import FluxRewardBrowser


def _label_config():
    return {
        "type": "rear_passing",
        "rear_passing_interaction_distance": 3.0,
        "rear_passing_minimum_speed": 0.2,
        "rear_passing_path_crossing_lateral_margin": 0.25,
        "rear_passing_longitudinal_margin": 0.25,
        "rear_passing_minimum_candidate_displacement": 0.8,
        "rear_passing_max_pair_clearance_difference": 0.5,
        "rear_passing_max_pair_displacement_difference": 0.75,
        "min_score_margin": 1.0,
        "max_pairs_per_observation": 32,
    }


def test_rear_passing_rule_prefers_behind_over_front_at_equal_clearance():
    people = np.array([[0.0, 0.0]], dtype=np.float32)
    velocity = np.array([[1.0, 0.0]], dtype=np.float32)
    times = np.arange(1, 5, dtype=np.float32)
    crossing_y = np.array([1.0, 0.3, -0.3, -1.0], dtype=np.float32)
    trajectories = np.stack((
        np.stack((times - 1.0, crossing_y), axis=-1),
        np.stack((times + 1.0, crossing_y), axis=-1),
        np.stack((times - 1.0, np.ones_like(times)), axis=-1),
    ))

    score, longitudinal, interaction = score_rear_passing_numpy(
        people, velocity, trajectories, prediction_dt=1.0,
        interaction_distance_m=2.0,
    )

    np.testing.assert_allclose(score, [1.0, -1.0, 0.0], atol=1.0e-6)
    np.testing.assert_allclose(longitudinal[:2, 0], [-1.0, 1.0], atol=1.0e-6)
    assert interaction.tolist() == [True, True, False]


def test_rear_passing_rule_ignores_stationary_or_distant_people():
    trajectories = np.array([[[0.0, 1.0], [1.0, -1.0]]], dtype=np.float32)
    stationary_score, _, stationary_interaction = score_rear_passing_numpy(
        np.array([[2.0, 0.0]], dtype=np.float32),
        np.zeros((1, 2), dtype=np.float32), trajectories,
        prediction_dt=1.0,
    )
    distant_score, _, distant_interaction = score_rear_passing_numpy(
        np.array([[0.0, 10.0]], dtype=np.float32),
        np.array([[1.0, 0.0]], dtype=np.float32), trajectories,
        prediction_dt=1.0, interaction_distance_m=3.0,
    )

    np.testing.assert_allclose(stationary_score, [0.0])
    np.testing.assert_allclose(distant_score, [0.0])
    assert stationary_interaction.tolist() == [False]
    assert distant_interaction.tolist() == [False]


def test_rear_passing_labeler_builds_only_interacting_front_back_pairs():
    people = np.array([[0.0, 0.0]], dtype=np.float32)
    velocity = np.array([[1.0, 0.0]], dtype=np.float32)
    times = np.arange(1, 5, dtype=np.float32)
    crossing_y = np.array([1.0, 0.3, -0.3, -1.0], dtype=np.float32)
    trajectories = np.stack((
        np.stack((times - 1.0, crossing_y), axis=-1),
        np.stack((times + 1.0, crossing_y), axis=-1),
        np.stack((times - 1.0, np.full_like(times, 10.0)), axis=-1),
    ))
    quality, components = score_pedestrian_trajectories(
        people, velocity, trajectories,
        prediction_dt=1.0, label_config=_label_config(),
    )
    pairs = build_preference_pairs(
        quality[None],
        min_score_margin=1.0,
        max_pairs_per_observation=32,
        seed=42,
        world_score_components=components[None],
        label_config=_label_config(),
    )

    assert pairs.shape == (1, 5)
    assert set(pairs[0, 1:3].long().tolist()) == {0, 1}
    preferred = int(pairs[0, 1] if pairs[0, 3] else pairs[0, 2])
    assert preferred == 0


def test_rear_passing_pairs_require_comparable_clearance_and_displacement():
    config = _label_config()
    quality = np.array([[1.0, -1.0]], dtype=np.float32)
    components = np.array([[[1.0, -1.0, 1.0, 2.0, 0.0, 1.0],
                            [-1.0, 2.0, 2.0, 2.0, 0.0, 1.0]]], dtype=np.float32)
    pairs = build_preference_pairs(
        quality,
        min_score_margin=1.0,
        max_pairs_per_observation=32,
        seed=42,
        world_score_components=components,
        label_config=config,
    )
    assert pairs.shape == (0, 5)

    components[0, 1, 2] = 1.2
    components[0, 1, 3] = 3.0
    pairs = build_preference_pairs(
        quality,
        min_score_margin=1.0,
        max_pairs_per_observation=32,
        seed=42,
        world_score_components=components,
        label_config=config,
    )
    assert pairs.shape == (0, 5)


def test_preference_registry_keeps_teacher_schemas_separate():
    proximity = get_preference_labeler({"type": "proximity"})
    rear = get_preference_labeler(_label_config())
    assert proximity.TEACHER_SCHEMA != rear.TEACHER_SCHEMA
    assert rear.TEACHER_SCHEMA == TEACHER_SCHEMA
    assert get_preference_labeler_for_schema(TEACHER_SCHEMA) is rear


def test_relabel_creates_separate_rear_passing_dataset(tmp_path):
    payload = _payload()
    observations, candidates, horizon, _ = payload[
        "world_robot_candidate_trajectories_xy"
    ].shape
    payload["world_pedestrian_xy"] = torch.zeros(observations, 2, 2)
    payload["world_pedestrian_velocity_xy"] = torch.zeros(observations, 2, 2)
    payload["world_pedestrian_velocity_xy"][:, 0, 0] = 1.0
    payload["visible_pedestrian_mask"] = torch.zeros(
        observations, 2, dtype=torch.bool
    )
    payload["visible_pedestrian_mask"][:, 0] = True
    trajectories = torch.zeros(observations, candidates, horizon, 2)
    times = (
        torch.arange(1, horizon + 1, dtype=torch.float32)
        * float(payload["camera_local_trajectory_prediction_dt"])
    )
    crossing_y = torch.linspace(1.0, -1.0, horizon)
    trajectories[:, 0, :, 0] = times - 1.0
    trajectories[:, 0, :, 1] = crossing_y
    trajectories[:, 1, :, 0] = times + 1.0
    trajectories[:, 1, :, 1] = crossing_y
    trajectories[:, 2:, :, 1] = 10.0
    payload["world_robot_candidate_trajectories_xy"] = trajectories

    source = tmp_path / "proximity.pt"
    output = tmp_path / "rear.pt"
    torch.save(payload, source)
    config = {
        "seed": 42,
        "label": _label_config(),
    }
    relabel(config, source, output)

    source_payload = torch.load(source, map_location="cpu", weights_only=False)
    rear_payload = torch.load(output, map_location="cpu", weights_only=False)
    assert source_payload["teacher_schema"] != TEACHER_SCHEMA
    assert rear_payload["teacher_schema"] == TEACHER_SCHEMA
    assert rear_payload["world_score_components"].shape[-1] == 6
    assert len(rear_payload["pairs"]) == observations


def test_rear_passing_browser_draws_motion_axis_and_crossing_markers(tmp_path):
    payload = _payload()
    payload["teacher_schema"] = TEACHER_SCHEMA
    payload["component_names"] = [
        "rear_passing_class", "crossing_longitudinal_m",
        "crossing_clearance_m", "candidate_displacement_m",
        "crossing_pedestrian_index", "crossing_step",
    ]
    observations, candidates = payload["candidate_quality"].shape
    payload["candidate_quality"] = torch.zeros(observations, candidates)
    payload["candidate_quality"][:, 0] = 1.0
    payload["candidate_quality"][:, 1] = -1.0
    payload["world_score_components"] = torch.zeros(
        observations, candidates, 6
    )
    payload["world_score_components"][:, :, 0] = torch.tensor(
        [1.0, -1.0, 0.0, 0.0]
    )
    payload["world_score_components"][:, :2, 4] = 0.0
    payload["world_score_components"][:, :2, 5] = 2.0
    payload["world_pedestrian_velocity_xy"][:, 0, 0] = 1.0
    payload["visible_pedestrian_mask"][:] = False
    payload["visible_pedestrian_mask"][:, 0] = True
    diagnostics = {
        "reward_selected": np.zeros(observations, dtype=np.int64),
        "teacher_selected": np.zeros(observations, dtype=np.int64),
        "teacher_regret": np.zeros(observations),
        "pair_accuracy": np.ones(observations),
    }
    browser = FluxRewardBrowser(
        payload, list(range(observations)),
        payload["candidate_quality"].numpy(),
        payload["candidate_quality"].numpy(),
        {"pair_accuracy": 1.0, "top1_agreement": 1.0}, diagnostics,
        initial_observation=0, input_color="bgr",
    )
    output = tmp_path / "rear_browser.png"
    browser.figure.savefig(output)
    assert output.stat().st_size > 10_000
    labels = [line.get_label() for line in browser.axes[2].lines]
    assert "pedestrian rear" in labels
