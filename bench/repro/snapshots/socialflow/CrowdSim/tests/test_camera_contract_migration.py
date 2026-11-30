from types import SimpleNamespace

import torch

from CrowdSim.flux.bench_sensor_profile import (
    CAMERA_PROFILE_ID,
    CAMERA_WORLD_HEIGHT_M,
    HORIZONTAL_APERTURE,
    HORIZONTAL_FOV_DEGREES,
    canonical_offline_camera_config,
    normalized_storage_to_metric,
    preprocess_metric_depth,
    validate_dingo_camera_cfg,
)


def test_canonical_profile_matches_fluxbench_dingo_geometry():
    assert HORIZONTAL_FOV_DEGREES == 69.0
    assert CAMERA_WORLD_HEIGHT_M == 0.6
    values = canonical_offline_camera_config({"device": "cuda:1"})
    assert values == {
        "device": "cuda:1",
        "width": 640,
        "height": 360,
        "output_size": 224,
        "horizontal_fov_degrees": HORIZONTAL_FOV_DEGREES,
        "camera_profile_id": CAMERA_PROFILE_ID,
        "height_range_m": [0.6, 0.6],
        "pitch_range_degrees": [0.0, 0.0],
        "depth_max_range_m": 5.0,
    }
    validate_dingo_camera_cfg(SimpleNamespace(
        width=640,
        height=360,
        spawn=SimpleNamespace(
            focal_length=1.4,
            horizontal_aperture=HORIZONTAL_APERTURE,
        ),
        profile_id=CAMERA_PROFILE_ID,
        world_height_m=0.6,
        offset=SimpleNamespace(pos=[0.0, 0.0, 0.6]),
    ))


def test_metric_depth_contract_matches_bench_units_and_invalid_fill():
    depth = torch.full((1, 224, 224), 2.0)
    depth[0, 0, 0] = float("inf")
    depth[0, 0, 1] = float("nan")
    depth[0, 0, 2] = 0.05
    depth[0, 0, 3] = 6.0
    depth[0, 0, 4] = 0.5
    result = preprocess_metric_depth(depth)
    torch.testing.assert_close(result[0, 0, :5], torch.tensor([0., 0., 0., 0., .5]))
    assert float(result[0, 1, 1]) == 2.0


def test_normalized_dataset_storage_decodes_to_same_metric_contract():
    normalized = torch.tensor([[[0.0, 0.1, 0.4, 1.0]]])
    metric = normalized_storage_to_metric(normalized)
    torch.testing.assert_close(metric, torch.tensor([[[0.0, 0.5, 2.0, 0.0]]]))


def test_camera_contract_rejects_legacy_mount():
    import pytest
    legacy = SimpleNamespace(width=640, height=360,
        spawn=SimpleNamespace(focal_length=1.4, horizontal_aperture=1.88),
        offset=SimpleNamespace(pos=[0., 0., 0.3]))
    with pytest.raises(ValueError, match="mismatch"):
        validate_dingo_camera_cfg(legacy)

def test_builder_rejects_nonfinite_camera_geometry():
    import pytest
    from CrowdSim.navdp.build_navdp_dataset import build_dataset
    for bad in [float("nan"), float("inf"), 0.4]:
        episode = dict(camera_profile_id=CAMERA_PROFILE_ID,
            camera_height_m=bad, camera_pitch_degrees=0., horizontal_fov_degrees=69.)
        with pytest.raises(ValueError, match="camera profile mismatch"):
            build_dataset({"episodes": [episode]})
