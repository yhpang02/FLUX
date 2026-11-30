"""Frame-contract tests for online FLUX preference labeling."""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import torch

from CrowdSim.fluxpref import validate_v2_preference_payload
from CrowdSim.fluxpref import online_collect
from CrowdSim.fluxpref.online_collect import OnlinePreferenceCollector
from CrowdSim.fluxpref.labeling import visible_pedestrian_mask
from CrowdSim.fluxpref.recover import recover


def _config(tmp_path) -> dict:
    return {
        "seed": 7,
        "collect": {
            "observations": 2,
            "checkpoint_every": 0,
            "output_dir": str(tmp_path),
            "num_humanoids": 1,
            "num_robots": 1,
            "pedestrian_visibility": {
                "max_distance_m": 4.0,
                "half_angle_degrees": 45.0,
            },
        },
        "label": {
            "pedestrian_safety_distance": 3.0,
            "pedestrian_risk_weight": 10.0,
            "min_pedestrian_distance_difference": 0.05,
            "min_score_margin": 0.0,
            "max_pairs_per_observation": 1,
        },
    }


class _FakeNavigationManager:
    config = SimpleNamespace(num_humanoids=1)

    def _read_agent_state(self):
        world_agent_positions = np.asarray([[0.0, 0.0]], dtype=np.float32)
        world_agent_velocities = np.asarray([[1.0, 0.0]], dtype=np.float32)
        return world_agent_positions, world_agent_velocities

class _FrontPedestrianNavigationManager(_FakeNavigationManager):
    def _read_agent_state(self):
        return (
            np.asarray([[0.75, 0.0]], dtype=np.float32),
            np.zeros((1, 2), dtype=np.float32),
        )


def test_online_labeling_uses_prediction_dt(tmp_path) -> None:
    collector = OnlinePreferenceCollector(_config(tmp_path))
    collector.prediction_dt = 0.16
    collector.camera_mount_xy = np.asarray([0.25, 0.0], dtype=np.float32)
    world_robot_trajectories = np.asarray(
        [
            [[0.0, 0.0], [1.0, 0.0]],
            [[0.0, 0.0], [2.0, 0.0]],
        ],
        dtype=np.float32,
    )
    candidate_quality, world_score_components = collector._score(
        world_robot_trajectories,
        np.asarray([[0.1, 0.0]], dtype=np.float32),
        np.asarray([[1.0, 0.0]], dtype=np.float32),
    )
    np.testing.assert_allclose(world_score_components[:, 0], [0.26, 0.26])
    np.testing.assert_allclose(candidate_quality[0], candidate_quality[1])


def test_current_pedestrian_gate_uses_camera_front() -> None:
    mask = visible_pedestrian_mask(
        np.asarray([0.25, 0.0], dtype=np.float32),
        0.0,
        np.asarray(
            [[2.0, 0.0], [-0.5, 0.0], [2.0, 3.0]], dtype=np.float32
        ),
        max_distance_m=4.0,
        half_angle_degrees=45.0,
    )
    np.testing.assert_array_equal(mask, [True, False, False])


def test_collector_keeps_only_interaction_and_saves_pedestrian_audit(
    tmp_path,
) -> None:
    collector = OnlinePreferenceCollector(_config(tmp_path))
    collector.prediction_dt = 0.16
    collector.camera_mount_xy = np.asarray([0.25, 0.0], dtype=np.float32)
    adapter = SimpleNamespace(
        memory_size=8,
        histories=[list(range(8))],
        last_camera_images=np.zeros((1, 8, 4, 4, 3), dtype=np.float32),
        last_camera_depths=np.ones((1, 4, 4, 1), dtype=np.float32),
        last_camera_point_goals=np.asarray([[3.0, 0.0, 0.0]], dtype=np.float32),
        last_camera_local_actions=torch.zeros(1, 2, 2, 3),
        last_camera_local_trajectories=torch.tensor(
            [[[[0.5, 0.0, 0.0], [1.0, 0.0, 0.0]],
              [[0.5, 1.0, 0.0], [1.0, 1.0, 0.0]]]],
            dtype=torch.float32,
        ),
    )
    world_camera_trajectories = np.asarray(
        [[
            [[1.0, 0.0], [2.0, 0.0]],
            [[0.0, 1.0], [0.0, 2.0]],
        ]],
        dtype=np.float32,
    )
    collector.record(
        adapter=adapter,
        nav_manager=_FrontPedestrianNavigationManager(),
        world_camera_trajectories=world_camera_trajectories,
        world_camera_position_xy=np.zeros((1, 2), dtype=np.float32),
        world_camera_yaw=np.zeros(1, dtype=np.float32),
        world_robot_xy=np.zeros((1, 2), dtype=np.float32),
        world_goal_xy=np.asarray([[3.0, 0.0]], dtype=np.float32),
    )
    assert len(collector.camera_rgb_histories) == 1
    assert len(collector.pairs) > 0
    payload = collector._payload(0, 1)
    validate_v2_preference_payload(payload)
    assert tuple(payload["world_pedestrian_xy"].shape) == (1, 1, 2)
    assert payload["visible_pedestrian_mask"].tolist() == [[True]]
    assert tuple(payload["world_robot_candidate_trajectories_xy"].shape) == (
        1, 2, 2, 2
    )

    checkpoint_dir = tmp_path / "checkpoints"
    checkpoint_dir.mkdir()
    torch.save(payload, checkpoint_dir / "ckpt_000001.pt")
    torch.save(payload, checkpoint_dir / "ckpt_000002.pt")
    recovered_path = recover(checkpoint_dir, tmp_path / "recovered.pt")
    recovered = torch.load(
        recovered_path, map_location="cpu", weights_only=False
    )
    validate_v2_preference_payload(recovered)
    assert tuple(recovered["world_pedestrian_xy"].shape) == (2, 1, 2)
    assert recovered["collection_stats"]["accepted_observations"] == 2


def test_preference_collection_disables_gif_recording(
    tmp_path, monkeypatch
) -> None:
    output = tmp_path / "preferences.pt"

    class FakeCollector:
        camera_rgb_histories = [object()]
        limit = 1

        @staticmethod
        def save():
            return output

    observer = FakeCollector()
    call = {}

    def fake_run(args, candidate_observer=None, *, record_gif=True):
        call["args"] = args
        call["candidate_observer"] = candidate_observer
        call["record_gif"] = record_gif

    run_flux_policy = ModuleType("CrowdSim.flux.run_flux_policy")
    run_flux_policy._run_monolithic = fake_run
    monkeypatch.setitem(
        sys.modules, "CrowdSim.flux.run_flux_policy", run_flux_policy
    )
    monkeypatch.setattr(
        online_collect, "OnlinePreferenceCollector", lambda config: observer
    )
    monkeypatch.setattr(
        online_collect,
        "load_config",
        lambda path: {
            "model": {
                "flux_root": "FLUX",
                "sample_num": 2,
                "cfm_steps": 1,
            }
        },
    )
    config = {
        "flux_checkpoint": "flux.pt",
        "device": "cpu",
        "collect": {
            "env_config": "env.yaml",
            "num_humanoids": 1,
            "num_robots": 1,
        },
    }

    assert online_collect.collect(config) == output
    assert call["candidate_observer"] is observer
    assert call["record_gif"] is False
    assert call["args"].gif_out is None
    assert call["args"].steps is None
