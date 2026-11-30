import pytest
import torch

from CrowdSim.flow.build_flow_dataset import build_dataset


def _episode(length: int = 4) -> dict:
    return {
        "obs": torch.zeros(length, 5),
        "action": torch.zeros(length, 2),
        "neighbors": torch.zeros(length, 4, 5),
        "neighbor_mask": torch.ones(length, 4, dtype=torch.bool),
    }


def test_recovered_buffer_without_schema_metadata_uses_actual_fields() -> None:
    dataset = build_dataset({"episodes": [_episode()]}, horizon=3)

    assert dataset["obs"].shape == (2, 5)
    assert dataset["neighbors"].shape == (2, 4, 5)
    assert dataset["meta"]["schema_version"] == 2


def test_missing_neighbor_fields_reports_episode() -> None:
    episode = _episode()
    del episode["neighbor_mask"]

    with pytest.raises(ValueError, match="Episode 0.*neighbor_mask"):
        build_dataset({"episodes": [episode]}, horizon=3)


def test_explicit_depth_range_repairs_recovered_metadata() -> None:
    episode = _episode()
    episode["depth"] = torch.zeros(4, 224, 224)

    dataset = build_dataset(
        {"episodes": [episode], "meta": {}},
        horizon=3,
        depth_max_range=5.0,
    )

    assert dataset["meta"]["depth_max_range"] == 5.0


def test_missing_depth_range_is_rejected_before_building() -> None:
    episode = _episode()
    episode["depth"] = torch.zeros(4, 224, 224)

    with pytest.raises(ValueError, match="--depth-max-range"):
        build_dataset({"episodes": [episode], "meta": {}}, horizon=3)
