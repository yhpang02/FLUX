"""CPU-only tests for the FLUX preference visualization tool."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from CrowdSim.fluxpref import (
    PREFERENCE_FRAME_CONTRACT,
    PREFERENCE_SCHEMA,
    validate_v2_preference_payload,
)
from CrowdSim.tools.visualize_flux_preferences import (
    load_dataset,
    select_pair_indices,
    visualize,
)
from CrowdSim.fluxpref.visualization import (
    candidate_colors,
    project_camera_local_trajectory,
)
from CrowdSim.fluxpref.labeling import COMPONENT_NAMES, TEACHER_SCHEMA


def _payload() -> dict:
    observations, candidates, horizon = 3, 4, 6
    quality = torch.tensor(
        [[1.0, 0.0, -1.0, 2.0], [0.2, 0.5, -0.2, 0.1], [-1.0, -0.4, 0.2, 0.9]]
    )
    return {
        "schema": PREFERENCE_SCHEMA,
        "teacher_schema": TEACHER_SCHEMA,
        "frame_contract": dict(PREFERENCE_FRAME_CONTRACT),
        "camera_local_trajectory_prediction_dt": 0.16,
        "camera_rgb_history": torch.zeros(
            observations, 8, 32, 32, 3, dtype=torch.uint8
        ),
        "camera_depth": torch.ones(observations, 32, 32, 1),
        "camera_point_goal": torch.zeros(observations, 3),
        "candidate_quality": quality,
        "world_score_components": torch.zeros(observations, candidates, 1),
        "camera_local_candidate_trajectories": torch.zeros(
            observations, candidates, horizon, 3
        ),
        "camera_local_candidate_actions": torch.zeros(
            observations, candidates, horizon, 3
        ),
        "world_camera_position_xy": torch.zeros(observations, 2),
        "world_camera_yaw": torch.zeros(observations),
        "world_robot_xy": torch.zeros(observations, 2),
        "world_goal_xy": torch.zeros(observations, 2),
        "world_pedestrian_xy": torch.zeros(observations, 2, 2),
        "world_pedestrian_velocity_xy": torch.zeros(observations, 2, 2),
        "visible_pedestrian_mask": torch.ones(
            observations, 2, dtype=torch.bool
        ),
        "world_robot_candidate_trajectories_xy": torch.zeros(
            observations, candidates, horizon, 2
        ),
        "pairs": torch.tensor(
            [[0, 0, 2, 1, 2.0], [0, 1, 3, 0, 2.0], [1, 0, 1, 0, 0.3]],
            dtype=torch.float32,
        ),
        "component_names": list(COMPONENT_NAMES),
    }


def test_select_pair_indices_covers_requested_count() -> None:
    pairs = _payload()["pairs"].numpy()
    selected = select_pair_indices(pairs, 2, seed=7)
    assert selected.shape == (2,)
    assert len(set(selected.tolist())) == 2


def test_v2_payload_rejects_missing_frame_contract() -> None:
    payload = _payload()
    payload.pop("frame_contract")
    try:
        validate_v2_preference_payload(payload)
    except ValueError as error:
        assert "frame_contract mismatch" in str(error)
    else:
        raise AssertionError("v2 preference payload accepted an unknown frame")


def test_candidate_colors_are_stable_and_distinct_for_flux_group() -> None:
    colors = candidate_colors(16)
    assert colors == candidate_colors(16)
    assert len(set(colors)) == 16


def test_camera_projection_uses_forward_left_ros_frame() -> None:
    projected = project_camera_local_trajectory(
        np.asarray(
            [[1.0, 0.0], [2.0, 0.0], [1.0, 0.25], [-1.0, 0.0]],
            dtype=np.float32,
        ),
        (224, 224, 3),
        horizontal_fov_deg=90.0,
        camera_height_m=0.6,
    )
    center = (224 - 1) * 0.5
    np.testing.assert_allclose(projected[:2, 0], center, atol=1e-5)
    assert projected[2, 0] < center  # positive camera-left projects image-left
    assert projected[0, 1] > projected[1, 1]  # nearer ground is lower in image
    assert np.isnan(projected[3]).all()


def test_camera_projection_rejects_letterbox_padding() -> None:
    projected = project_camera_local_trajectory(
        np.asarray([[0.75, 0.0], [1.0, 0.0]], dtype=np.float32),
        (224, 224, 3),
        horizontal_fov_deg=90.0,
        camera_height_m=0.6,
        source_image_shape=(480, 640),
    )
    # 640x480 becomes 224x168 with rows [28,196). The 0.75 m ground
    # point projects below row 196 and must not be drawn into bottom padding.
    assert np.isnan(projected[0]).all()
    assert np.isfinite(projected[1]).all()
    assert projected[1, 1] < 196.0


def test_visualize_flux_preferences_writes_summary_and_pairs(tmp_path: Path) -> None:
    source = tmp_path / "preferences.pt"
    output = tmp_path / "visualization"
    torch.save(_payload(), source)
    payload = load_dataset(source)
    assert payload["candidate_quality"].shape == (3, 4)

    from types import SimpleNamespace

    visualize(
        SimpleNamespace(
            dataset=str(source),
            output_dir=str(output),
            num_pairs=2,
            pair_index=None,
            observation=None,
            seed=42,
            input_color="bgr",
            dpi=60,
        )
    )
    assert (output / "summary.png").is_file()
    assert (output / "summary.json").is_file()
    import json

    summary = json.loads((output / "summary.json").read_text())
    assert summary["visible_pedestrians_mean"] == 2.0
    assert len(list(output.glob("pair_*.png"))) == 2
