"""Dataset contract between CrowdSim PPO rollouts and the official NavDP policy.

The serialized dataset keeps RGB and depth once per episode.  Sample targets
and an ``[episode_id, step_id]`` index are precomputed by
``build_navdp_dataset.py``; eight-frame RGB memories are assembled lazily here
to avoid storing every camera frame up to eight times.

Items retain CrowdSim's sensor convention.  Checkpoint-facing preprocessing is
owned by ``NavDPRGBDBackbone`` so offline training and online inference cannot
silently apply colour/depth conversion twice:

* ``camera_rgb_history``: ``[8, 3, 224, 224]`` uint8 RGB.  Its frame stride is
  read from metadata: four for 25 Hz PPO data and one for the physics-free
  collector that renders directly at 0.16 m / 0.16 s intervals;
* ``camera_depth``: ``[224, 224]`` normalized floating-point depth in ``[0, 1]``;
* ``camera_point_goal``: ``[3]`` float32 ``[forward, left, 0]`` metres;
* ``camera_local_actions``: ``[24, 3]`` local pose increments scaled by four.

The last convention is the inverse of NavDP inference's
``torch.cumsum(action / 4, dim=1)`` operation.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

from CrowdSim.flux.bench_sensor_profile import (
    CAMERA_PITCH_DEGREES, CAMERA_PROFILE_ID, CAMERA_WORLD_HEIGHT_M, HORIZONTAL_FOV_DEGREES,
)


IMAGE_SIZE = 224
MEMORY_SIZE = 8
HISTORY_STRIDE = 8
PREDICT_SIZE = 24
TRAJECTORY_STRIDE = 4
ACTION_SCALE = 4.0
GOAL_LIMIT = 10.0
SOURCE_HZ = 25.0
PEDESTRIAN_QUERY_COUNT = 4

CAMERA_FRAME_METADATA = {
    "schema": "crowdsim_navdp_flux_v2_camera_frame",
    "camera_local_actions_frame": "camera_ros_forward_left_yaw_increment",
    "camera_point_goal_frame": "camera_ros_forward_left",
    "camera_local_trajectory_origin_included": False,
    "camera_local_trajectory_prediction_dt": TRAJECTORY_STRIDE / SOURCE_HZ,
    "camera_convention": "ros",
    "camera_profile_id": CAMERA_PROFILE_ID,
    "camera_world_height_m": CAMERA_WORLD_HEIGHT_M,
    "camera_pitch_degrees": CAMERA_PITCH_DEGREES,
    "camera_horizontal_fov_degrees": HORIZONTAL_FOV_DEGREES,
}


def infer_terminal_steps(actions: torch.Tensor, epsilon: float = 1.0e-5) -> torch.Tensor:
    """Infer the first index of a contiguous zero tail for legacy datasets."""
    zero = torch.linalg.vector_norm(actions.float() / ACTION_SCALE, dim=-1) <= epsilon
    suffix_zero = torch.flip(torch.cumprod(torch.flip(zero.long(), dims=(1,)), dim=1), dims=(1,)).bool()
    steps = torch.full((len(actions),), actions.shape[1], dtype=torch.long)
    has_tail = suffix_zero.any(dim=1)
    steps[has_tail] = suffix_zero[has_tail].long().argmax(dim=1)
    return steps


class NavDPDataset(Dataset):
    """Lazily expose CrowdSim sensor samples and precomputed NavDP targets."""

    def __init__(self, source: str | Path | dict[str, Any]) -> None:
        if isinstance(source, (str, Path)):
            self.path = Path(source).expanduser().resolve()
            if self.path.is_dir():
                shard_paths = sorted(self.path.glob("**/navdp_offline_*.pt"))
                if not shard_paths:
                    raise FileNotFoundError(
                        f"No navdp_offline_*.pt shards under {self.path}"
                    )
                payloads = [
                    torch.load(
                        str(path), map_location="cpu", weights_only=False, mmap=True
                    )
                    for path in shard_paths
                ]
                data = self._join_shards(payloads, shard_paths)
                self._source_payloads = payloads
            else:
                data = torch.load(
                    self.path, map_location="cpu", weights_only=False, mmap=True
                )
                self._source_payloads = [data]
        else:
            self.path = None
            data = source
            self._source_payloads = [data]

        self.metadata = data.get("metadata")
        if self.metadata is None:
            raise ValueError(
                "NavDP/FLUX dataset is missing camera-frame metadata"
            )
        self.pedestrian_visibility_max_distance_m = float(
            self.metadata.get("pedestrian_visibility_max_distance_m", 10.0)
        )
        def metadata_equal(left, right):
            if isinstance(left, (int, float)) and isinstance(right, (int, float)):
                return math.isclose(float(left), float(right), rel_tol=1e-6, abs_tol=1e-6)
            return left == right

        frame_mismatches = {
            key: (self.metadata.get(key), expected)
            for key, expected in CAMERA_FRAME_METADATA.items()
            if not metadata_equal(self.metadata.get(key), expected)
        }
        if frame_mismatches:
            raise ValueError(
                f"NavDP/FLUX camera-frame metadata mismatch: {frame_mismatches}"
            )
        camera_mount_pos = self.metadata.get("camera_mount_pos")
        if not isinstance(camera_mount_pos, (list, tuple)) or len(camera_mount_pos) != 3:
            raise ValueError("camera_mount_pos metadata must be [x,y,z]")
        self.episodes = data["episodes"]
        self.sample_index = data["sample_index"].long()
        self.camera_point_goal = data["camera_point_goal"].float()
        self.camera_local_actions = data["camera_local_actions"].float()
        self.trajectory_speed_id = data.get(
            "trajectory_speed_id", torch.full((len(self.sample_index),), -1)
        ).long()
        self.sample_group_id = data.get(
            "sample_group_id", torch.full((len(self.sample_index), 2), -1)
        ).long()
        self.nominal_speed_mps = data.get(
            "nominal_speed_mps", torch.full((len(self.sample_index),), float("nan"))
        ).float()
        self.nominal_horizon_m = data.get(
            "nominal_horizon_m", torch.full((len(self.sample_index),), float("nan"))
        ).float()
        self.terminal_step = data.get("terminal_step")
        if self.terminal_step is None:
            self.terminal_step = infer_terminal_steps(self.camera_local_actions)
        self.terminal_step = self.terminal_step.long()
        self.terminal_mask = data.get(
            "terminal_mask", self.terminal_step < PREDICT_SIZE
        ).bool()
        self.rgb_history_stride = int(
            self.metadata.get("rgb_history_stride", HISTORY_STRIDE)
        )
        self.rgb_history_padding = str(
            self.metadata.get("rgb_history_padding", "zero")
        )
        if self.rgb_history_stride <= 0:
            raise ValueError("rgb_history_stride must be positive")
        if self.rgb_history_padding not in {"zero", "repeat_first"}:
            raise ValueError(
                "rgb_history_padding must be 'zero' or 'repeat_first'"
            )

        n = len(self.sample_index)
        if self.sample_index.ndim != 2 or self.sample_index.shape[1] != 2:
            raise ValueError("sample_index must be [N,2] episode/step pairs")
        if len(self.camera_point_goal) != n or len(self.camera_local_actions) != n:
            raise ValueError(
                "sample_index, camera_point_goal, and camera_local_actions lengths differ"
            )
        if self.terminal_step.shape != (n,) or self.terminal_mask.shape != (n,):
            raise ValueError("terminal_step and terminal_mask must be [N]")
        if not torch.equal(self.terminal_mask, self.terminal_step < PREDICT_SIZE):
            raise ValueError("terminal_mask disagrees with terminal_step")

    @staticmethod
    def _join_shards(
        payloads: list[dict[str, Any]], paths: list[Path]
    ) -> dict[str, Any]:
        """Join shard views without copying episode RGB-D tensors."""
        reference = payloads[0]["metadata"]
        ignored_metadata = {
            "sources", "merged_shards", "provenance",
            "terminal_supervision", "sft_quality_guard",
        }
        episodes: list[dict[str, Any]] = []
        indices, goals, actions, terminal_stats, terminal_steps, terminal_masks = [], [], [], [], [], []
        speed_ids, group_ids = [], []
        nominal_speeds, nominal_horizons = [], []
        sources = []
        for path, payload in zip(paths, payloads):
            def metadata_equal(left, right):
                if isinstance(left, (int, float)) and isinstance(right, (int, float)):
                    return math.isclose(float(left), float(right), rel_tol=1e-6, abs_tol=1e-6)
                if isinstance(left, list) and isinstance(right, list) and len(left) == len(right):
                    return all(metadata_equal(a, b) for a, b in zip(left, right))
                return left == right

            mismatches = {
                key: (reference.get(key), payload["metadata"].get(key))
                for key in set(reference) | set(payload["metadata"])
                if key not in ignored_metadata
                and not metadata_equal(reference.get(key), payload["metadata"].get(key))
            }
            if mismatches:
                raise ValueError(f"Dataset shard contract mismatch in {path}: {mismatches}")
            episode_offset = len(episodes)
            index = payload["sample_index"].long().clone()
            index[:, 0] += episode_offset
            episodes.extend(payload["episodes"])
            indices.append(index)
            goals.append(payload["camera_point_goal"].float())
            actions.append(payload["camera_local_actions"].float())
            if "terminal_stats" in payload:
                terminal_stats.append(payload["terminal_stats"].float())
            terminal_steps.append(payload.get(
                "terminal_step", infer_terminal_steps(payload["camera_local_actions"])
            ).long())
            terminal_masks.append(payload.get(
                "terminal_mask", terminal_steps[-1] < PREDICT_SIZE
            ).bool())
            speed_ids.append(payload.get(
                "trajectory_speed_id", torch.full((len(index),), -1)
            ).long())
            group_ids.append(payload.get(
                "sample_group_id", torch.full((len(index), 2), -1)
            ).long())
            nominal_speeds.append(payload.get(
                "nominal_speed_mps", torch.full((len(index),), float("nan"))
            ).float())
            nominal_horizons.append(payload.get(
                "nominal_horizon_m", torch.full((len(index),), float("nan"))
            ).float())
            sources.append({
                "path": str(path),
                "episodes": len(payload["episodes"]),
                "samples": len(index),
            })
        metadata = dict(reference)
        metadata["sources"] = sources
        metadata["merged_shards"] = len(payloads)
        joined = {
            "metadata": metadata,
            "episodes": episodes,
            "sample_index": torch.cat(indices),
            "camera_point_goal": torch.cat(goals),
            "camera_local_actions": torch.cat(actions),
            "trajectory_speed_id": torch.cat(speed_ids),
            "sample_group_id": torch.cat(group_ids),
            "nominal_speed_mps": torch.cat(nominal_speeds),
            "nominal_horizon_m": torch.cat(nominal_horizons),
            "terminal_step": torch.cat(terminal_steps),
            "terminal_mask": torch.cat(terminal_masks),
        }
        if terminal_stats:
            if len(terminal_stats) != len(payloads):
                raise ValueError("terminal_stats must be present in every dataset shard")
            joined["terminal_stats"] = torch.cat(terminal_stats)
        return joined

    def __len__(self) -> int:
        return len(self.sample_index)

    def _rgb_history(self, episode: dict[str, Any], step: int) -> torch.Tensor:
        rgb = episode["rgb"]
        if rgb.ndim != 4 or rgb.shape[1] != 3:
            raise ValueError(f"Episode RGB must be [T,3,H,W], got {tuple(rgb.shape)}")
        history = torch.zeros(
            MEMORY_SIZE, 3, IMAGE_SIZE, IMAGE_SIZE, dtype=torch.uint8
        )
        source_steps = [
            step - (MEMORY_SIZE - 1 - slot) * self.rgb_history_stride
            for slot in range(MEMORY_SIZE)
        ]
        for slot, source_step in enumerate(source_steps):
            if source_step >= 0:
                history[slot] = rgb[source_step]
            elif self.rgb_history_padding == "repeat_first":
                history[slot] = rgb[0]
        return history

    def _pedestrian_targets(
        self, episode: dict[str, Any], step: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return nearest-visible pedestrian futures in the current ego frame."""
        target = torch.zeros(
            PEDESTRIAN_QUERY_COUNT, PREDICT_SIZE, 2, dtype=torch.float32
        )
        mask = torch.zeros(
            PEDESTRIAN_QUERY_COUNT, PREDICT_SIZE, dtype=torch.bool
        )
        selected_ids = torch.full(
            (PEDESTRIAN_QUERY_COUNT,), -1, dtype=torch.long
        )
        required = (
            "people_xy", "people_id",
            "world_camera_position_xy", "world_camera_yaw",
        )
        if not all(key in episode for key in required):
            return target, mask, selected_ids

        people = episode["people_xy"]
        people_id = episode["people_id"].long()
        camera_xy = episode["world_camera_position_xy"]
        camera_yaw = episode["world_camera_yaw"]
        relative = people[step] - camera_xy[step]
        distance = torch.linalg.vector_norm(relative, dim=-1)
        order = torch.argsort(distance)
        valid = (
            torch.isfinite(distance[order])
            & (distance[order] <= self.pedestrian_visibility_max_distance_m)
        )
        visible = episode.get("people_visible")
        if visible is not None:
            valid &= visible[step][order].bool()
        order = order[valid][:PEDESTRIAN_QUERY_COUNT]
        cosine = math.cos(float(camera_yaw[step]))
        sine = math.sin(float(camera_yaw[step]))
        for slot, person_index in enumerate(order.tolist()):
            future = people[
                step + 1:step + 1 + PREDICT_SIZE, person_index
            ]
            length = min(PREDICT_SIZE, len(future))
            if length:
                delta = future[:length] - camera_xy[step]
                target[slot, :length] = torch.stack((
                    cosine * delta[:, 0] + sine * delta[:, 1],
                    -sine * delta[:, 0] + cosine * delta[:, 1],
                ), dim=-1)
                mask[slot, :length] = torch.isfinite(
                    target[slot, :length]
                ).all(-1)
                target[slot].nan_to_num_(0.0)
            selected_ids[slot] = people_id[person_index]
        return target, mask, selected_ids

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        episode_id, step = self.sample_index[index].tolist()
        episode = self.episodes[episode_id]
        depth = episode["depth"][step]
        if tuple(depth.shape) != (IMAGE_SIZE, IMAGE_SIZE):
            raise ValueError(
                f"NavDP depth must be [{IMAGE_SIZE},{IMAGE_SIZE}], got {tuple(depth.shape)}"
            )
        pedestrian_target, pedestrian_mask, selected_pedestrian_ids = (
            self._pedestrian_targets(episode, step)
        )
        return {
            "camera_rgb_history": self._rgb_history(episode, step),
            "camera_depth": depth.float(),
            "camera_point_goal": self.camera_point_goal[index],
            "camera_local_actions": self.camera_local_actions[index],
            "episode_id": torch.tensor(episode_id, dtype=torch.long),
            "step_id": torch.tensor(step, dtype=torch.long),
            "trajectory_speed_id": self.trajectory_speed_id[index],
            "sample_group_id": self.sample_group_id[index],
            "nominal_speed_mps": self.nominal_speed_mps[index],
            "nominal_horizon_m": self.nominal_horizon_m[index],
            "terminal_step": self.terminal_step[index],
            "terminal_mask": self.terminal_mask[index],
            "gt_ped_future": pedestrian_target,
            "ped_future_mask": pedestrian_mask,
            "selected_ped_ids": selected_pedestrian_ids,
        }
