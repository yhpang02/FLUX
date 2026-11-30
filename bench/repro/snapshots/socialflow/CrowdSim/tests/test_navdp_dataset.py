import math

import numpy as np
import torch

from CrowdSim.flux.bench_sensor_profile import (
    CAMERA_PITCH_DEGREES,
    CAMERA_PROFILE_ID,
    CAMERA_WORLD_HEIGHT_M,
    HORIZONTAL_FOV_DEGREES,
)
from CrowdSim.navdp.navdp_dataset import infer_terminal_steps

from CrowdSim.navdp.build_navdp_dataset import (
    build_dataset,
    effective_min_far_mean_speed,
    merge_datasets,
    sample_quality_rejection,
    source_file_metadata,
)
from CrowdSim.navdp.navdp_dataset import NavDPDataset
from CrowdSim.tools.panel_render import camera_local_trajectory_to_world


def _raw_episode(length: int = 130) -> dict:
    rgb = torch.zeros(length, 3, 224, 224, dtype=torch.uint8)
    for step in range(length):
        rgb[step, 0] = step       # R
        rgb[step, 1] = step + 20  # G
        rgb[step, 2] = step + 40  # B
    x = np.arange(length, dtype=np.float32) * 0.04
    robot_xy = np.stack((x, np.zeros_like(x)), axis=1)
    return {
        "camera_profile_id": CAMERA_PROFILE_ID,
        "camera_height_m": CAMERA_WORLD_HEIGHT_M,
        "camera_pitch_degrees": CAMERA_PITCH_DEGREES,
        "horizontal_fov_degrees": HORIZONTAL_FOV_DEGREES,
        "obs": torch.zeros(length, 5),
        "neighbors": torch.zeros(length, 4, 5),
        "neighbor_mask": torch.zeros(length, 4, dtype=torch.bool),
        "depth": torch.full((length, 224, 224), 0.5, dtype=torch.float16),
        "rgb": rgb,
        "action": torch.zeros(length, 2),
        "world": {
            "robot_xy": robot_xy,
            "yaw": np.zeros(length, dtype=np.float32),
            "goal_xy": np.tile(np.asarray([[5.0, 1.0]], dtype=np.float32), (length, 1)),
        },
    }


def _raw(length: int = 130) -> dict:
    return {
        "episodes": [_raw_episode(length)],
        "meta": {
            "source_hz": 25.0,
            "depth_max_range": 5.0,
            "camera_mount_pos": [0.0, 0.0, 0.3],
            "camera_convention": "ros",
        },
    }


def _build(raw: dict, **kwargs):
    kwargs.setdefault("max_waypoint_speed", 10.0)
    # Most legacy unit cases isolate non-padding behavior. The offline test
    # suite separately verifies the new default repeat-first contract.
    kwargs.setdefault("require_complete_history", True)
    return build_dataset(raw, **kwargs)


def test_builder_creates_navdp_increment_targets():
    raw = _raw(length=200)
    raw["episodes"][0]["world"]["goal_xy"][:] = np.asarray([7.0, 0.0], dtype=np.float32)
    built = _build(raw)
    assert built["sample_index"][0].tolist() == [0, 56]
    torch.testing.assert_close(
        built["camera_point_goal"][0], torch.tensor([4.76, 0.0, 0.0])
    )
    # Robot advances 0.16 m per sampled point; clean increments are x4.
    expected = torch.tensor([[0.64, 0.0, 0.0]]).expand(24, -1)
    torch.testing.assert_close(built["camera_local_actions"][0], expected, atol=3e-6, rtol=0)


def test_builder_rejects_missing_or_mismatched_camera_profile():
    raw = _raw(length=200)
    raw["episodes"][0].pop("camera_profile_id")
    try:
        _build(raw)
    except ValueError as error:
        assert "camera_profile_id" in str(error)
    else:
        raise AssertionError("missing camera profile was accepted")

    raw = _raw(length=200)
    raw["episodes"][0]["camera_height_m"] = 0.4
    try:
        _build(raw)
    except ValueError as error:
        assert "camera_height_m" in str(error)
        assert "expected 0.6" in str(error)
    else:
        raise AssertionError("mismatched camera height was accepted")


def test_far_speed_quality_floor_respects_nominal_speed_tier():
    assert effective_min_far_mean_speed(0.4, 1.0) == 0.4
    assert effective_min_far_mean_speed(0.4, 2.0 / 3.0) == 0.4
    assert effective_min_far_mean_speed(0.4, 1.0 / 3.0) == 0.25
    assert effective_min_far_mean_speed(0.4, None) == 0.4


def test_dataset_returns_raw_crowdsim_sensor_layout():
    dataset = NavDPDataset(_build(_raw()))
    first = dataset[0]
    assert first["camera_rgb_history"].shape == (8, 3, 224, 224)
    assert first["camera_rgb_history"].dtype == torch.uint8
    assert torch.count_nonzero(first["camera_rgb_history"][:-1]) > 0
    torch.testing.assert_close(
        first["camera_rgb_history"][-1, :, 0, 0],
        torch.tensor([56, 76, 96], dtype=torch.uint8),
    )
    assert first["camera_depth"].shape == (224, 224)
    torch.testing.assert_close(first["camera_depth"][0, 0], torch.tensor(0.5))

    # The first accepted sample is step 56 and contains 2.24 s of history.
    torch.testing.assert_close(
        first["camera_rgb_history"][:, 0, 0, 0],
        torch.arange(0, 57, 8, dtype=torch.uint8),
    )


def test_builder_preserves_visible_pedestrian_future_supervision():
    frames = 40
    robot_xy = torch.stack((
        torch.arange(frames, dtype=torch.float32) * 0.16,
        torch.zeros(frames),
    ), dim=1)
    people_xy = torch.zeros(frames, 2, 2)
    people_xy[:, 0, 0] = robot_xy[:, 0] + 2.0
    people_xy[:, 0, 1] = 0.5
    people_xy[:, 1, 0] = robot_xy[:, 0] - 1.0
    episode = {
        "camera_profile_id": CAMERA_PROFILE_ID,
        "camera_height_m": CAMERA_WORLD_HEIGHT_M,
        "camera_pitch_degrees": CAMERA_PITCH_DEGREES,
        "horizontal_fov_degrees": HORIZONTAL_FOV_DEGREES,
        "rgb": torch.zeros(frames, 3, 224, 224, dtype=torch.uint8),
        "depth": torch.full((frames, 224, 224), 0.5),
        "world_camera_position_xy": robot_xy,
        "world_camera_yaw": torch.zeros(frames),
        "planned_goal_xy": robot_xy[-1],
        "people_xy": people_xy,
        "people_id": torch.tensor([11, 22]),
    }
    built = build_dataset({
        "meta": {
            "source_hz": 6.25,
            "history_stride": 2,
            "trajectory_stride": 1,
            "depth_max_range_m": 5.0,
            "camera_mount_pos": [0.0, 0.0, 0.0],
            "camera_convention": "ros",
            "horizontal_fov_degrees": 69.0,
        },
        "episodes": [episode],
    })
    assert built["metadata"]["pedestrian_supervision_schema"] == "visible_future_xy_v1"
    assert set((
        "people_xy", "people_id", "world_camera_position_xy",
        "world_camera_yaw", "people_visible",
    )).issubset(built["episodes"][0])
    sample = NavDPDataset(built)[0]
    assert sample["gt_ped_future"].shape == (4, 24, 2)
    assert sample["ped_future_mask"].shape == (4, 24)
    assert sample["selected_ped_ids"].tolist() == [11, -1, -1, -1]
    assert bool(sample["ped_future_mask"][0].all())
    assert not bool(sample["ped_future_mask"][1:].any())


def test_builder_expands_static_people_into_visible_future_supervision():
    frames = 40
    robot_xy = torch.stack((
        torch.arange(frames, dtype=torch.float32) * 0.16,
        torch.zeros(frames),
    ), dim=1)
    episode = {
        "camera_profile_id": CAMERA_PROFILE_ID,
        "camera_height_m": CAMERA_WORLD_HEIGHT_M,
        "camera_pitch_degrees": CAMERA_PITCH_DEGREES,
        "horizontal_fov_degrees": HORIZONTAL_FOV_DEGREES,
        "rgb": torch.zeros(frames, 3, 224, 224, dtype=torch.uint8),
        "depth": torch.full((frames, 224, 224), 0.5),
        "world_camera_position_xy": robot_xy,
        "world_camera_yaw": torch.zeros(frames),
        "planned_goal_xy": robot_xy[-1],
        "static_people_xy": torch.tensor([[2.0, 0.5], [1.0, -0.5]]),
    }
    built = build_dataset({
        "meta": {
            "source_hz": 6.25,
            "history_stride": 2,
            "trajectory_stride": 1,
            "depth_max_range_m": 5.0,
            "camera_mount_pos": [0.0, 0.0, 0.0],
            "camera_convention": "ros",
            "horizontal_fov_degrees": 69.0,
        },
        "episodes": [episode],
    })
    compact = built["episodes"][0]
    assert compact["people_xy"].shape == (frames, 2, 2)
    assert compact["people_id"].tolist() == [0, 1]
    torch.testing.assert_close(
        compact["people_xy"],
        episode["static_people_xy"][None].expand(frames, -1, -1),
    )
    sample = NavDPDataset(built)[0]
    assert sample["selected_ped_ids"][0].item() in {0, 1}
    static_future = sample["gt_ped_future"][0]
    torch.testing.assert_close(
        static_future, static_future[:1].expand_as(static_future)
    )


def test_camera_local_and_panel_world_transforms_are_inverse():
    episode = _raw_episode(length=200)
    episode["world"]["robot_xy"][:, 0] = 2.0
    episode["world"]["robot_xy"][:, 1] = np.arange(len(episode["rgb"]), dtype=np.float32) * 0.04
    episode["world"]["yaw"][:] = math.pi / 2
    episode["world"]["goal_xy"][:] = np.asarray([1.0, 7.0], dtype=np.float32)
    raw = _raw()
    raw["episodes"] = [episode]
    built = _build(raw)
    torch.testing.assert_close(
        built["camera_point_goal"][0], torch.tensor([4.76, 1.0, 0.0]),
        atol=1e-5, rtol=0,
    )
    cumulative = torch.cumsum(built["camera_local_actions"][0] / 4.0, dim=0)
    world_camera_trajectory = camera_local_trajectory_to_world(
        cumulative, np.asarray([2.0, 2.24]), math.pi / 2
    )
    expected = np.stack(
        (np.full(24, 2.0), 2.24 + np.arange(1, 25, dtype=np.float32) * 0.16), axis=1
    )
    np.testing.assert_allclose(world_camera_trajectory, expected, atol=1e-5)


def test_builder_uses_camera_origin_for_official_flux_targets():
    raw = _raw()
    raw["meta"]["camera_mount_pos"] = [0.25, 0.0, 0.6]
    raw["episodes"][0]["world"]["goal_xy"][:] = np.asarray(
        [5.0, 0.0], dtype=np.float32
    )
    built = _build(raw)
    torch.testing.assert_close(
        built["camera_point_goal"][0], torch.tensor([2.51, 0.0, 0.0])
    )
    # A rigid forward camera offset cancels between future and current camera
    # positions when heading is constant, so trajectory increments stay 0.16 m.
    torch.testing.assert_close(
        built["camera_local_actions"][0, 0], torch.tensor([0.64, 0.0, 0.0]),
        atol=3e-6, rtol=0,
    )


def test_builder_rejects_old_64_depth():
    raw = _raw()
    raw["episodes"][0]["depth"] = torch.zeros(130, 64, 64)
    try:
        _build(raw)
    except ValueError as error:
        assert "[T,224,224]" in str(error)
    else:
        raise AssertionError("64x64 depth must be rejected")


def test_history_padding_never_crosses_episode_boundary():
    first = _raw_episode()
    second = _raw_episode()
    second["rgb"][:, 0].add_(100)
    raw = _raw()
    raw["episodes"] = [first, second]
    dataset = NavDPDataset(_build(raw))
    second_episode_first_sample = 70
    item = dataset[second_episode_first_sample]
    assert item["episode_id"].item() == 1
    assert item["step_id"].item() == 56
    torch.testing.assert_close(
        item["camera_rgb_history"][:, 0, 0, 0],
        torch.arange(100, 157, 8, dtype=torch.uint8),
    )


def test_multi_raw_merge_offsets_episode_indices_and_records_sources():
    first = _build(_raw())
    second_raw = _raw()
    second_raw["episodes"][0]["rgb"][:, 0].add_(100)
    second = _build(second_raw)
    merged = merge_datasets([first, second], ["slow.pt", "fast.pt"])
    dataset = NavDPDataset(merged)
    assert len(dataset) == 140
    assert merged["sample_index"][70].tolist() == [1, 56]
    assert merged["metadata"]["sources"][0]["samples"] == 70
    assert merged["metadata"]["sources"][1]["path"] == "fast.pt"
    torch.testing.assert_close(
        dataset[70]["camera_rgb_history"][:, 0, 0, 0],
        torch.arange(100, 157, 8, dtype=torch.uint8),
    )


def test_sft_quality_guard_rejects_far_goal_static_windows():
    moving = _raw_episode()
    static = _raw_episode()
    static["world"]["robot_xy"][:] = 0.0
    raw = _raw()
    raw["episodes"] = [moving, static]
    built = _build(raw)
    counts = built["metadata"]["sft_quality_guard"]["counts"]
    assert len(built["sample_index"]) == 70
    assert counts["accepted"] == 70
    assert counts["incomplete_rgb_history"] == 57
    assert counts.get("low_far_goal_speed", 0) == 0


def test_trajectory_yaw_increment_wraps_across_pi():
    episode = _raw_episode()
    episode["world"]["robot_xy"][:, 0] *= -1.0
    episode["world"]["goal_xy"][:] = np.asarray([-5.0, 0.0], dtype=np.float32)
    episode["world"]["yaw"][:] = -math.pi + 0.01
    episode["world"]["yaw"][56] = math.pi - 0.01
    raw = _raw()
    raw["episodes"] = [episode]
    built = _build(raw)
    torch.testing.assert_close(
        built["camera_local_actions"][0, 0, 2], torch.tensor(0.08), atol=1e-5, rtol=0
    )


def test_terminal_waypoints_repeat_and_actions_collapse_to_zero():
    raw = _raw(length=100)
    episode = raw["episodes"][0]
    episode["world"]["robot_xy"][:, 0] = np.arange(100, dtype=np.float32) * 0.04
    episode["world"]["goal_xy"][:] = np.asarray([3.0, 0.0], dtype=np.float32)
    built = _build(raw)

    sample_row = torch.where(built["sample_index"][:, 1] == 72)[0].item()
    actions = built["camera_local_actions"][sample_row] / 4.0
    assert torch.count_nonzero(torch.linalg.vector_norm(actions, dim=1) > 1e-5) == 1
    torch.testing.assert_close(actions[0], torch.tensor([0.12, 0.0, 0.0]))
    torch.testing.assert_close(actions[1:], torch.zeros(23, 3))
    torch.testing.assert_close(
        built["camera_point_goal"][sample_row], torch.tensor([0.12, 0.0, 0.0])
    )


def test_source_file_metadata_records_hash_and_stat(tmp_path):
    source = tmp_path / "raw_buffer.pt"
    source.write_bytes(b"navdp provenance")
    metadata = source_file_metadata(source)
    assert metadata["path"] == str(source)
    assert metadata["size_bytes"] == source.stat().st_size
    assert len(metadata["sha256"]) == 64


def test_goal_behind_camera_windows_are_rejected():
    actions = np.zeros((24, 3), dtype=np.float32)
    assert sample_quality_rejection(
        56, np.zeros(3, dtype=np.float32), actions,
        prediction_dt=0.16, require_complete_history=True,
        far_goal_distance=1.5, min_far_mean_speed=0.4,
        min_far_goal_progress=-0.25, max_waypoint_speed=10.0,
        raw_goal_forward=-0.1,
    ) == "goal_behind_camera"


def test_builder_rejects_non_normalized_depth():
    raw = _raw()
    raw["episodes"][0]["depth"][0, 0, 0] = 2.0
    try:
        _build(raw)
    except ValueError as error:
        assert "in [0,1]" in str(error)
    else:
        raise AssertionError("Metric/out-of-range depth must be rejected")

def test_infer_terminal_steps_only_accepts_contiguous_zero_tail():
    actions = torch.ones(3, 24, 3)
    actions[0, 5] = 0.0
    actions[1, 20:] = 0.0
    actions[2] = 0.0
    assert infer_terminal_steps(actions).tolist() == [24, 20, 0]
