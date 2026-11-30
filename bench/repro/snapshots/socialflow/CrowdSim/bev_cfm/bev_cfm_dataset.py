"""Dataset contract for BEV-CFM local trajectory generation."""

from __future__ import annotations

from bisect import bisect_right
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset


IMAGE_SIZE = 224
SOURCE_HZ = 25.0
TRAJECTORY_HORIZON = 24
TRAJECTORY_STRIDE = 4
TRAJECTORY_DT = TRAJECTORY_STRIDE / SOURCE_HZ
TRAJECTORY_SCALE = 5.0


class BEVCFMDataset(Dataset):
    """Lazily expose synchronized sensors and robot-local XY targets."""

    def __init__(self, source: str | Path | dict[str, Any]) -> None:
        if isinstance(source, (str, Path)):
            self.path = Path(source).expanduser().resolve()
            data = torch.load(
                str(self.path),
                map_location="cpu",
                weights_only=False,
                mmap=True,
            )
        else:
            self.path = None
            data = source
        self.meta = dict(data["meta"])
        self.episodes = data["episodes"]
        self.sample_index = data["sample_index"].long()
        self.point_goal = data["point_goal"].float()
        self.trajectory = data["trajectory"].float()
        if self.sample_index.ndim != 2 or self.sample_index.shape[1] != 2:
            raise ValueError("sample_index must be [N,2]")
        if not (len(self.sample_index) == len(self.point_goal) == len(self.trajectory)):
            raise ValueError("Dataset sample fields have inconsistent lengths")
        if tuple(self.trajectory.shape[1:]) != (TRAJECTORY_HORIZON, 2):
            raise ValueError(
                f"trajectory must be [N,{TRAJECTORY_HORIZON},2], "
                f"got {tuple(self.trajectory.shape)}"
            )

    def __len__(self) -> int:
        return len(self.sample_index)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        episode_id, step = self.sample_index[index].tolist()
        episode = self.episodes[episode_id]
        return {
            "depth": episode["depth"][step].float(),
            "neighbors": episode["neighbors"][step].float(),
            "neighbor_mask": episode["neighbor_mask"][step].bool(),
            "point_goal": self.point_goal[index],
            "trajectory": self.trajectory[index],
            "episode_id": torch.tensor(episode_id, dtype=torch.long),
            "step_id": torch.tensor(step, dtype=torch.long),
        }


DATASET_CONTRACT_FIELDS = (
    "image_size",
    "num_neighbors",
    "neighbor_dim",
    "depth_max_range",
    "source_hz",
    "trajectory_horizon",
    "trajectory_dt",
    "trajectory_scale",
    "coordinate_frame",
)


class BEVCFMDatasetCollection(Dataset):
    """Concatenate datasets while assigning globally unique episode IDs."""

    def __init__(self, sources: list[str | Path]) -> None:
        if not sources:
            raise ValueError("At least one BEV-CFM dataset is required")
        self.datasets = [BEVCFMDataset(source) for source in sources]
        self.paths = [dataset.path for dataset in self.datasets]
        self._validate_contracts()

        sample_offsets = [0]
        episode_offset = 0
        global_indices = []
        for dataset in self.datasets:
            index = dataset.sample_index.clone()
            index[:, 0] += episode_offset
            global_indices.append(index)
            episode_offset += len(dataset.episodes)
            sample_offsets.append(sample_offsets[-1] + len(dataset))
        self.sample_index = torch.cat(global_indices, dim=0)
        self.cumulative_sizes = sample_offsets[1:]
        self.episode_offsets = []
        offset = 0
        for dataset in self.datasets:
            self.episode_offsets.append(offset)
            offset += len(dataset.episodes)
        self.num_episodes = offset
        self.meta = dict(self.datasets[0].meta)
        self.meta.update({
            "samples": len(self.sample_index),
            "episodes": self.num_episodes,
            "dataset_count": len(self.datasets),
        })

    def _validate_contracts(self) -> None:
        reference = self.datasets[0]
        missing = [
            field for field in DATASET_CONTRACT_FIELDS
            if field not in reference.meta
        ]
        if missing:
            raise ValueError(f"Dataset {reference.path} metadata is missing {missing}")
        for dataset in self.datasets[1:]:
            for field in DATASET_CONTRACT_FIELDS:
                if field not in dataset.meta:
                    raise ValueError(
                        f"Dataset {dataset.path} metadata is missing {field!r}"
                    )
                expected = reference.meta[field]
                actual = dataset.meta[field]
                if isinstance(expected, float) or isinstance(actual, float):
                    matches = abs(float(expected) - float(actual)) <= 1.0e-6
                else:
                    matches = expected == actual
                if not matches:
                    raise ValueError(
                        f"BEV-CFM dataset contract mismatch for {field}: "
                        f"{reference.path}={expected!r}, {dataset.path}={actual!r}"
                    )

    def __len__(self) -> int:
        return int(self.cumulative_sizes[-1])

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)
        dataset_id = bisect_right(self.cumulative_sizes, index)
        previous_size = 0 if dataset_id == 0 else self.cumulative_sizes[dataset_id - 1]
        local_index = index - previous_size
        sample = self.datasets[dataset_id][local_index]
        sample["episode_id"] = sample["episode_id"] + self.episode_offsets[dataset_id]
        return sample
