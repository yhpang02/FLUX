"""Geometry and dataset tests for the physics-free NavDP collector."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
import torch

from CrowdSim.flux.bench_sensor_profile import (
    CAMERA_PITCH_DEGREES,
    CAMERA_PROFILE_ID,
    CAMERA_WORLD_HEIGHT_M,
    HORIZONTAL_FOV_DEGREES,
)

from CrowdSim.navdp.navdp_dataset import NavDPDataset
from CrowdSim.navdp.collect_offline_dataset import resample_expert_path
from CrowdSim.navdp.offline_dataset import (
    build_offline_navdp_dataset,
    rendered_path_episode,
)
from CrowdSim.navdp.build_navdp_dataset import build_dataset
from CrowdSim.navdp.offline_environment import (
    preprocess_rgbd,
    world_from_usd_camera_rotation,
)
from CrowdSim.navdp.offline_path_planner import (
    ExpertPath,
    OfflineExpertPathPlanner,
    path_mode_distance,
    path_tangent_yaw,
    maximum_path_turn,
    resample_polyline,
)
from CrowdSim.navdp.offline_static_people import sample_static_people
from CrowdSim.utils.map_metadata import OccupancyMapMetadata


def _metadata(tmp_path: Path) -> OccupancyMapMetadata:
    image = np.full((160, 200), 255, dtype=np.uint8)
    image[50:110, 88:112] = 0
    path = tmp_path / "map.png"
    Image.fromarray(image).save(path)
    return OccupancyMapMetadata(
        image_path=path,
        metadata_path=None,
        resolution=0.05,
        origin_xy=(-5.0, -4.0),
        free_threshold=200,
    )


def test_multimodal_paths_are_safe_smooth_and_distinct(tmp_path):
    planner = OfflineExpertPathPlanner(
        _metadata(tmp_path),
        seed=7,
        minimum_route_length_m=5.0,
        maximum_route_length_m=12.0,
        lateral_offsets_m=(0.0, 1.8, -1.8, 2.8, -2.8),
        minimum_mode_separation_m=0.15,
    )
    modes = planner.plan_modes(
        np.asarray([-4.0, 0.0], dtype=np.float32),
        np.asarray([4.0, 0.0], dtype=np.float32),
        modes=3,
    )
    assert len(modes) == 3
    for mode in modes:
        assert mode.minimum_clearance_m >= 0.25 - 1.0e-6
        spacing = np.linalg.norm(np.diff(mode.xy, axis=0), axis=1)
        # Waypoints are separated by 0.16 m of curve arc length.  Euclidean
        # chords become slightly shorter in high-curvature sections.
        assert float(spacing.max()) <= 0.161
        assert float(spacing.min()) >= 0.145
        assert np.isfinite(mode.yaw).all()
    assert path_mode_distance(modes[0].xy, modes[1].xy) >= 0.15


def test_constant_spacing_resampler_does_not_add_short_terminal_step():
    points = np.asarray([[0.0, 0.0], [1.03, 0.0]], dtype=np.float32)
    sampled = resample_polyline(points, 0.16)
    np.testing.assert_allclose(
        np.linalg.norm(np.diff(sampled, axis=0), axis=1), 0.16, atol=1.0e-6
    )
    assert sampled[-1, 0] == np.float32(0.96)


def test_speed_resampling_preserves_canonical_path_geometry(tmp_path):
    planner = OfflineExpertPathPlanner(_metadata(tmp_path), seed=7)
    xy = np.stack((np.linspace(-3.0, 3.0, 61), np.zeros(61)), axis=1).astype(np.float32)
    canonical = ExpertPath(
        mode_id=2,
        start_xy=xy[0],
        goal_xy=xy[-1],
        xy=xy,
        yaw=np.zeros(len(xy), dtype=np.float32),
        arc_length_m=6.0,
        minimum_clearance_m=1.0,
        used_cubic_spline=False,
        pair_id=4,
    )
    medium = resample_expert_path(canonical, 0.08, planner)
    slow = resample_expert_path(canonical, 0.04, planner)
    assert medium.mode_id == slow.mode_id == canonical.mode_id
    assert medium.pair_id == slow.pair_id == canonical.pair_id
    np.testing.assert_allclose(medium.xy[::2], slow.xy[::4], atol=1.0e-6)
    np.testing.assert_allclose(
        np.linalg.norm(np.diff(medium.xy, axis=0), axis=1), 0.08, atol=1.0e-5
    )
    np.testing.assert_allclose(
        np.linalg.norm(np.diff(slow.xy, axis=0), axis=1), 0.04, atol=1.0e-5
    )


def test_offline_builder_repeats_first_frame_for_early_history_and_uses_final_goal():
    frames = 40
    xy = np.stack(
        (np.arange(frames, dtype=np.float32) * 0.16, np.zeros(frames, dtype=np.float32)),
        axis=1,
    )
    path = ExpertPath(
        mode_id=0,
        start_xy=xy[0],
        goal_xy=xy[-1],
        xy=xy,
        yaw=np.zeros(frames, dtype=np.float32),
        arc_length_m=float((frames - 1) * 0.16),
        minimum_clearance_m=1.0,
        used_cubic_spline=True,
    )
    rgb = torch.zeros(frames, 3, 224, 224, dtype=torch.uint8)
    rgb[:, 0, 0, 0] = torch.arange(frames, dtype=torch.uint8)
    depth = torch.full((frames, 224, 224), 0.5)
    episode = rendered_path_episode(
        path, rgb, depth,
        camera_height_m=CAMERA_WORLD_HEIGHT_M,
        camera_pitch_degrees=CAMERA_PITCH_DEGREES,
        horizontal_fov_degrees=HORIZONTAL_FOV_DEGREES,
    )
    payload = build_offline_navdp_dataset(
        [episode], scene_name="test", scene_usd="scene.usd", scene_map="map.png",
        seed=42,
    )
    assert payload["metadata"]["rgb_history_stride"] == 2
    assert torch.unique(payload["trajectory_speed_id"]).tolist() == [2]
    torch.testing.assert_close(
        torch.unique(payload["nominal_horizon_m"]), torch.tensor([3.84])
    )
    assert payload["metadata"]["point_goal_definition"] == "planned_route_final_goal"
    assert payload["metadata"]["terminal_supervision"]["delta_zero_tail"]
    assert payload["metadata"]["rgb_history_padding"] == "repeat_first"
    assert len(payload["sample_index"]) == frames
    dataset = NavDPDataset(payload)
    first = dataset[0]
    torch.testing.assert_close(
        first["camera_rgb_history"][:, 0, 0, 0],
        torch.zeros(8, dtype=torch.uint8),
    )
    torch.testing.assert_close(
        first["camera_point_goal"], torch.tensor([6.24, 0.0, 0.0]),
        atol=2.0e-5, rtol=0,
    )
    torch.testing.assert_close(
        first["camera_local_actions"],
        torch.tensor([[0.64, 0.0, 0.0]]).expand(24, -1),
        atol=3.0e-5, rtol=0,
    )
    eighth = dataset[7]
    torch.testing.assert_close(
        eighth["camera_rgb_history"][:, 0, 0, 0],
        torch.tensor([0, 0, 0, 0, 1, 3, 5, 7], dtype=torch.uint8),
    )
    assert int(payload["sample_index"][:, 1].max()) == frames - 1


def test_shared_builder_adds_offline_terminal_zero_tail():
    frames = 40
    xy = np.stack(
        (np.arange(frames, dtype=np.float32) * 0.16, np.zeros(frames, dtype=np.float32)),
        axis=1,
    )
    episode = {
        "camera_profile_id": CAMERA_PROFILE_ID,
        "camera_height_m": CAMERA_WORLD_HEIGHT_M,
        "camera_pitch_degrees": CAMERA_PITCH_DEGREES,
        "horizontal_fov_degrees": HORIZONTAL_FOV_DEGREES,
        "rgb": torch.zeros(frames, 3, 224, 224, dtype=torch.uint8),
        "depth": torch.full((frames, 224, 224), 0.5, dtype=torch.float16),
        "world_camera_position_xy": torch.from_numpy(xy),
        "world_camera_yaw": torch.zeros(frames),
        "planned_goal_xy": torch.from_numpy(xy[-1]),
    }
    payload = build_dataset({
        "meta": {
            "source_hz": 6.25,
            "history_stride": 2,
            "trajectory_stride": 1,
            "depth_max_range_m": 5.0,
            "camera_mount_pos": [0.0, 0.0, 0.0],
            "camera_convention": "ros",
        },
        "episodes": [episode],
    })
    assert payload["metadata"]["camera_local_action_stride"] == 1
    assert payload["metadata"]["rgb_history_stride"] == 2
    row = torch.where(payload["sample_index"][:, 1] == 32)[0].item()
    actions = payload["camera_local_actions"][row] / 4.0
    assert int((torch.linalg.vector_norm(actions, dim=1) > 1e-5).sum()) == 7
    torch.testing.assert_close(actions[7:], torch.zeros(17, 3))
    torch.testing.assert_close(
        payload["camera_point_goal"][row], torch.tensor([1.12, 0.0, 0.0]),
        atol=1e-5, rtol=0,
    )


def test_navdp_dataset_reads_shard_directory_without_merged_rgb_copy(tmp_path):
    frames = 40
    xy = np.stack(
        (np.arange(frames, dtype=np.float32) * 0.16, np.zeros(frames, dtype=np.float32)),
        axis=1,
    )
    path = ExpertPath(
        mode_id=0, start_xy=xy[0], goal_xy=xy[-1], xy=xy,
        yaw=np.zeros(frames, dtype=np.float32),
        arc_length_m=float((frames - 1) * 0.16), minimum_clearance_m=1.0,
        used_cubic_spline=True,
    )
    episode = rendered_path_episode(
        path,
        torch.zeros(frames, 3, 224, 224, dtype=torch.uint8),
        torch.full((frames, 224, 224), 0.5),
        camera_height_m=0.6, camera_pitch_degrees=0.0,
        horizontal_fov_degrees=69.0,
    )
    payload = build_offline_navdp_dataset(
        [episode], scene_name="test", scene_usd="scene.usd",
        scene_map="map.png", seed=42,
    )
    torch.save(payload, tmp_path / "navdp_offline_000000.pt")
    torch.save(payload, tmp_path / "navdp_offline_000001.pt")
    dataset = NavDPDataset(tmp_path)
    assert len(dataset) == 2 * len(payload["sample_index"])
    assert dataset.metadata["merged_shards"] == 2
    assert int(dataset[len(payload["sample_index"])]["episode_id"]) == 1


def test_camera_axes_and_rgbd_preprocessing():
    rotation = world_from_usd_camera_rotation(yaw=0.0, pitch=0.0)
    np.testing.assert_allclose(rotation @ np.asarray([0.0, 0.0, -1.0]), [1.0, 0.0, 0.0])
    np.testing.assert_allclose(rotation @ np.asarray([0.0, 1.0, 0.0]), [0.0, 0.0, 1.0])
    rgb, depth = preprocess_rgbd(
        np.full((360, 640, 3), 127, dtype=np.uint8),
        np.full((360, 640), 2.5, dtype=np.float32),
        output_size=224,
        depth_max_range_m=5.0,
    )
    assert rgb.shape == (3, 224, 224) and rgb.dtype == torch.uint8
    assert depth.shape == (224, 224)
    torch.testing.assert_close(depth[112, 112], torch.tensor(0.5))


def test_endpoint_yaw_uses_stable_chord():
    points = np.asarray(
        [[0.0, 0.0], [0.01, 0.0], [0.02, 0.20], [0.03, 0.40], [0.03, 0.60]],
        dtype=np.float32,
    )
    yaw = path_tangent_yaw(points, endpoint_lookahead_points=3)
    assert abs(float(yaw[0])) < 0.2
    assert abs(float(yaw[-1]) - np.pi / 2.0) < 0.2


def test_maximum_path_turn_detects_position_corner():
    smooth = np.asarray([[0.0, 0.0], [0.16, 0.0], [0.32, 0.02]])
    corner = np.asarray([[0.0, 0.0], [0.16, 0.0], [0.16, 0.16]])
    assert maximum_path_turn(smooth) < 0.2
    assert maximum_path_turn(corner) > 1.5


def test_static_people_are_spaced_and_enter_planner_occupancy(tmp_path):
    metadata = _metadata(tmp_path)
    people = sample_static_people(
        metadata,
        count=4,
        radius_m=0.35,
        minimum_spacing_m=1.5,
        minimum_static_clearance_m=0.25,
        seed=11,
    )
    for first_index, first in enumerate(people):
        for second in people[first_index + 1 :]:
            assert np.linalg.norm(first.xy - second.xy) >= 1.5 - 1.0e-6
    planner = OfflineExpertPathPlanner(
        metadata,
        seed=11,
        circular_obstacles=tuple(
            (float(person.xy[0]), float(person.xy[1]), person.radius_m)
            for person in people
        ),
    )
    for person in people:
        assert planner._sample_esdf(person.xy[None])[0] == 0.0
