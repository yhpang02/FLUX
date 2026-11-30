"""Modeless training data with required, time-aligned pedestrian trajectory GT."""

from __future__ import annotations

import math
from pathlib import Path

import torch

from CrowdSim.navdp.navdp_dataset import PREDICT_SIZE, NavDPDataset


class PedestrianDataset(NavDPDataset):
    """Use embedded episode GT; missing labels fail instead of becoming negatives.

    Select at most four currently FOV/range-visible people. Future positions are
    expressed in the *current* camera frame, not each future camera frame.
    Frames past episode end are masked, never repeated as stationary labels.
    """

    @staticmethod
    def _join_shards(payloads, paths):
        # Provenance is per-shard identity, not a shared sensor contract.
        clean = [
            dict(
                p,
                metadata={
                    k: v
                    for k, v in p["metadata"].items()
                    if k != "camera_provenance_audit"
                },
            )
            for p in payloads
        ]
        joined = NavDPDataset._join_shards(clean, paths)
        # Preserve source scene groups after episodes receive global indices.
        joined["metadata"]["validation_episode_groups"] = [
            Path(path).stem.split("_speed_")[0]
            if "_speed_" in Path(path).stem
            else str(Path(path).parent)
            for payload, path in zip(payloads, paths)
            for _ in payload["episodes"]
        ]
        return joined

    def __init__(self, source, num_queries=4):
        self.num_queries = int(num_queries)
        if self.num_queries <= 0:
            raise ValueError("num_queries must be positive")
        super().__init__(source)
        self.validation_groups = self.metadata.get(
            "validation_episode_groups", ["all"] * len(self.episodes)
        )
        if len(self.validation_groups) != len(self.episodes):
            raise ValueError("Validation groups must identify every episode")
        self.future_stride = int(self.metadata["camera_local_action_stride"])
        if self.future_stride <= 0 or not math.isclose(
            self.future_stride / float(self.metadata["source_hz"]),
            float(self.metadata["camera_local_trajectory_prediction_dt"]),
            rel_tol=1e-6,
        ):
            raise ValueError("Pedestrian and action clocks must agree")
        for i, ep in enumerate(self.episodes):
            required = (
                "people_xy",
                "people_id",
                "world_camera_position_xy",
                "world_camera_yaw",
                "people_visible",
            )
            if not all(k in ep for k in required):
                raise ValueError(
                    f"Episode {i} missing pedestrian GT; unlabeled is not empty"
                )
            people, ids = ep["people_xy"], ep["people_id"]
            T = len(ep["rgb"])
            if (
                people.shape != (T, len(ids), 2)
                or ids.ndim != 1
                or len(ids.unique()) != len(ids)
            ):
                raise ValueError(f"Episode {i}: invalid pedestrian tracks/IDs")
            if (
                ep["people_visible"].shape != (T, len(ids))
                or ep["world_camera_position_xy"].shape != (T, 2)
                or ep["world_camera_yaw"].shape != (T,)
            ):
                raise ValueError(f"Episode {i}: pedestrian/camera clocks differ")
            if not all(
                bool(torch.isfinite(ep[k]).all())
                for k in ("people_xy", "world_camera_position_xy", "world_camera_yaw")
            ):
                raise ValueError(f"Episode {i}: nonfinite pedestrian/camera GT")

    def _pedestrian_targets(self, episode, step):
        people = episode["people_xy"].float()
        origin = episode["world_camera_position_xy"][step].float()
        yaw = episode["world_camera_yaw"][step].float()
        rel = people[step] - origin
        distance = rel.norm(dim=-1)
        forward = yaw.cos() * rel[:, 0] + yaw.sin() * rel[:, 1]
        left = -yaw.sin() * rel[:, 0] + yaw.cos() * rel[:, 1]
        visible = episode["people_visible"][step].bool() & (forward > 0)
        visible &= torch.atan2(left, forward).abs() <= math.radians(
            float(self.metadata["pedestrian_visibility_fov_degrees"]) / 2
        )
        visible &= distance <= self.pedestrian_visibility_max_distance_m
        order = distance.masked_fill(~visible, float("inf")).argsort()
        selected = order[visible[order]][: self.num_queries]
        target = torch.zeros(self.num_queries, PREDICT_SIZE, 2)
        mask = torch.zeros(self.num_queries, PREDICT_SIZE, dtype=torch.bool)
        ids = torch.full((self.num_queries,), -1, dtype=torch.long)
        frames = step + self.future_stride * torch.arange(1, PREDICT_SIZE + 1)
        valid = frames < len(people)
        if len(selected):
            ids[: len(selected)] = episode["people_id"][selected]
            delta = people[frames[valid]][:, selected].transpose(0, 1) - origin
            target[: len(selected), valid] = torch.stack(
                (
                    yaw.cos() * delta[..., 0] + yaw.sin() * delta[..., 1],
                    -yaw.sin() * delta[..., 0] + yaw.cos() * delta[..., 1],
                ),
                -1,
            )
            mask[: len(selected), valid] = True
        return target, mask, ids

    def __getitem__(self, index):
        item = super().__getitem__(index)
        episode, step = self.sample_index[index].tolist()
        # All coordinates use the observation-time camera pose. In particular,
        # future ego motion must NOT enter pedestrian displacement targets.
        ep = self.episodes[episode]
        ids = item["selected_ped_ids"]
        current_mask = ids >= 0
        current = torch.zeros(self.num_queries, 2)
        slots, people = (
            (ids[:, None] == ep["people_id"][None]) & current_mask[:, None]
        ).nonzero(as_tuple=True)
        relative = (
            ep["people_xy"][step, people].float()
            - ep["world_camera_position_xy"][step].float()
        )
        yaw = ep["world_camera_yaw"][step].float()
        current[slots] = torch.stack(
            (
                yaw.cos() * relative[:, 0] + yaw.sin() * relative[:, 1],
                -yaw.sin() * relative[:, 0] + yaw.cos() * relative[:, 1],
            ),
            -1,
        )
        future = item["gt_ped_future"]
        future_mask = item["ped_future_mask"]
        previous = torch.cat((current[:, None], future[:, :-1]), dim=1)
        delta_mask = future_mask & torch.cat(
            (current_mask[:, None], future_mask[:, :-1]), dim=1
        )
        item["gt_ped_current"] = current
        item["ped_current_mask"] = current_mask
        item["gt_ped_delta"] = (future - previous).masked_fill(
            ~delta_mask[..., None], 0.0
        )
        item["ped_delta_mask"] = delta_mask
        # Current position/existence remain observable at the last frame, even
        # when every future step is masked. Missing episode labels fail in init.
        item["ped_label_valid"] = torch.tensor(True)
        for key in (
            "trajectory_speed_id",
            "sample_group_id",
            "nominal_speed_mps",
            "nominal_horizon_m",
        ):
            item.pop(key, None)
        return item
