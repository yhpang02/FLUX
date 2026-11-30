import numpy as np
import pytest
import torch

from CrowdSim.bev_cfm.bev_cfm_dataset import (
    BEVCFMDataset,
    BEVCFMDatasetCollection,
    TRAJECTORY_HORIZON,
)
from CrowdSim.bev_cfm.build_bev_cfm_dataset import build_dataset


def _raw(length: int = 110) -> dict:
    x = np.arange(length, dtype=np.float32) / 25.0
    return {
        "meta": {"depth_max_range": 5.0},
        "episodes": [{
            "depth": torch.zeros(length, 224, 224),
            "neighbors": torch.zeros(length, 4, 5),
            "neighbor_mask": torch.zeros(length, 4, dtype=torch.bool),
            "world": {
                "robot_xy": np.stack((x, np.zeros_like(x)), axis=-1),
                "yaw": np.zeros(length, dtype=np.float32),
                "goal_xy": np.tile(np.asarray([5.0, 0.0], dtype=np.float32), (length, 1)),
            },
        }],
    }


def test_builder_produces_metric_forward_left_trajectory() -> None:
    built = build_dataset(_raw())
    dataset = BEVCFMDataset(built)
    sample = dataset[0]
    assert sample["trajectory"].shape == (TRAJECTORY_HORIZON, 2)
    assert torch.allclose(
        sample["trajectory"][:, 0],
        torch.arange(1, TRAJECTORY_HORIZON + 1) * 0.16,
    )
    assert torch.count_nonzero(sample["trajectory"][:, 1]) == 0
    assert torch.allclose(sample["point_goal"], torch.tensor([5.0, 0.0]))


def test_recovered_raw_can_supply_depth_range_explicitly() -> None:
    raw = _raw()
    del raw["meta"]["depth_max_range"]
    built = build_dataset(raw, depth_max_range=5.0)
    assert built["meta"]["depth_max_range"] == 5.0


def _small_serialized_dataset() -> dict:
    return {
        "episodes": [{
            "depth": torch.zeros(1, 224, 224),
            "neighbors": torch.zeros(1, 4, 5),
            "neighbor_mask": torch.zeros(1, 4, dtype=torch.bool),
        }],
        "sample_index": torch.tensor([[0, 0]]),
        "point_goal": torch.zeros(1, 2),
        "trajectory": torch.zeros(1, TRAJECTORY_HORIZON, 2),
        "meta": {
            "samples": 1,
            "episodes": 1,
            "image_size": 224,
            "num_neighbors": 4,
            "neighbor_dim": 5,
            "depth_max_range": 5.0,
            "source_hz": 25.0,
            "trajectory_horizon": TRAJECTORY_HORIZON,
            "trajectory_dt": 0.16,
            "trajectory_scale": 5.0,
            "coordinate_frame": "robot_forward_left",
        },
    }


def test_collection_offsets_episode_ids_across_files(tmp_path) -> None:
    first = tmp_path / "first.pt"
    second = tmp_path / "second.pt"
    torch.save(_small_serialized_dataset(), first)
    torch.save(_small_serialized_dataset(), second)

    collection = BEVCFMDatasetCollection([first, second])

    assert len(collection) == 2
    assert collection.num_episodes == 2
    assert collection.sample_index[:, 0].tolist() == [0, 1]
    assert collection[0]["episode_id"].item() == 0
    assert collection[1]["episode_id"].item() == 1


def test_collection_rejects_mismatched_contracts(tmp_path) -> None:
    first_data = _small_serialized_dataset()
    second_data = _small_serialized_dataset()
    second_data["meta"]["trajectory_dt"] = 0.2
    first = tmp_path / "first.pt"
    second = tmp_path / "second.pt"
    torch.save(first_data, first)
    torch.save(second_data, second)

    with pytest.raises(ValueError, match="trajectory_dt"):
        BEVCFMDatasetCollection([first, second])
