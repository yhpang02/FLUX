"""CPU rollout storage for mode-conditioned Online FLUX GRPO."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class OnlineModeGRPOBatch:
    camera_rgbd_embedding: torch.Tensor
    camera_point_goal: torch.Tensor
    trajectory_mode_id: torch.Tensor
    generated_cluster_id: torch.Tensor
    latents: torch.Tensor
    next_latents: torch.Tensor
    timesteps: torch.Tensor
    old_log_probs: torch.Tensor
    rewards: torch.Tensor
    advantages: torch.Tensor
    human_clearance_m: torch.Tensor
    human_clearance_reward: torch.Tensor
    selected_human_clearance_m: torch.Tensor
    selected_human_safe: torch.Tensor
    static_obstacle_clearance_m: torch.Tensor
    static_obstacle_penalty: torch.Tensor
    goal_reward: torch.Tensor
    goal_progress_m: torch.Tensor
    stop_penalty: torch.Tensor
    smoothness_penalty: torch.Tensor
    shrink_penalty: torch.Tensor
    arc_length_ratio: torch.Tensor
    goal_progress_ratio: torch.Tensor
    short_mask: torch.Tensor

    def __len__(self) -> int:
        return int(self.camera_point_goal.shape[0])

    def to(self, device: torch.device | str) -> "OnlineModeGRPOBatch":
        return OnlineModeGRPOBatch(**{
            name: value.to(device, non_blocking=True)
            for name, value in self.__dict__.items()
        })


class OnlineModeGRPORolloutBuffer:
    _FIELDS = tuple(OnlineModeGRPOBatch.__dataclass_fields__)

    def __init__(self, capacity: int) -> None:
        self.capacity = int(capacity)
        if self.capacity <= 0:
            raise ValueError("capacity must be positive")
        self.clear()

    def clear(self) -> None:
        self._storage: dict[str, list[torch.Tensor]] = {
            field: [] for field in self._FIELDS
        }
        self._size = 0

    def __len__(self) -> int:
        return self._size

    @property
    def full(self) -> bool:
        return self._size >= self.capacity

    @torch.no_grad()
    def add(
        self,
        *,
        camera_rgbd_embedding: torch.Tensor,
        camera_point_goal: torch.Tensor,
        trajectory_mode_id: torch.Tensor,
        generated_cluster_id: torch.Tensor,
        rollout: dict[str, torch.Tensor],
        rewards: torch.Tensor,
        advantages: torch.Tensor,
        human_clearance_m: torch.Tensor,
        human_clearance_reward: torch.Tensor,
        selected_human_clearance_m: torch.Tensor,
        selected_human_safe: torch.Tensor,
        static_obstacle_clearance_m: torch.Tensor,
        static_obstacle_penalty: torch.Tensor,
        goal_reward: torch.Tensor,
        goal_progress_m: torch.Tensor,
        stop_penalty: torch.Tensor,
        smoothness_penalty: torch.Tensor,
        shrink_penalty: torch.Tensor,
        arc_length_ratio: torch.Tensor,
        goal_progress_ratio: torch.Tensor,
        short_mask: torch.Tensor,
        row_mask: torch.Tensor | None = None,
    ) -> int:
        batch_size = int(camera_point_goal.shape[0])
        if camera_rgbd_embedding.shape[0] != batch_size:
            raise ValueError("embedding and goal batch sizes differ")
        if torch.as_tensor(trajectory_mode_id).shape != (batch_size,):
            raise ValueError("trajectory_mode_id must be [B]")
        if row_mask is None:
            row_mask = torch.ones(
                batch_size, dtype=torch.bool, device=camera_point_goal.device
            )
        if row_mask.shape != (batch_size,):
            raise ValueError("row_mask must be [B]")
        rows = row_mask.nonzero(as_tuple=False).flatten()
        rows = rows[: self.capacity - self._size]
        if not len(rows):
            return 0
        values = {
            "camera_rgbd_embedding": camera_rgbd_embedding[rows],
            "camera_point_goal": camera_point_goal[rows],
            "trajectory_mode_id": trajectory_mode_id[rows],
            "generated_cluster_id": generated_cluster_id[rows],
            "latents": rollout["latents"][rows],
            "next_latents": rollout["next_latents"][rows],
            "timesteps": rollout["timesteps"][rows],
            "old_log_probs": rollout["old_log_probs"][rows],
            "rewards": rewards[rows],
            "advantages": advantages[rows],
            "human_clearance_m": human_clearance_m[rows],
            "human_clearance_reward": human_clearance_reward[rows],
            "selected_human_clearance_m": selected_human_clearance_m[rows],
            "selected_human_safe": selected_human_safe[rows],
            "static_obstacle_clearance_m": static_obstacle_clearance_m[rows],
            "static_obstacle_penalty": static_obstacle_penalty[rows],
            "goal_reward": goal_reward[rows],
            "goal_progress_m": goal_progress_m[rows],
            "stop_penalty": stop_penalty[rows],
            "smoothness_penalty": smoothness_penalty[rows],
            "shrink_penalty": shrink_penalty[rows],
            "arc_length_ratio": arc_length_ratio[rows],
            "goal_progress_ratio": goal_progress_ratio[rows],
            "short_mask": short_mask[rows],
        }
        group_shape = values["rewards"].shape
        if len(group_shape) != 2 or group_shape[1] < 2:
            raise ValueError("rewards must be [B,G] with G >= 2")
        for name in self._FIELDS:
            value = values[name].detach().cpu()
            if name in {"trajectory_mode_id", "generated_cluster_id"}:
                value = value.long()
            elif name in {"short_mask", "selected_human_safe"}:
                value = value.bool()
            else:
                value = value.float()
            self._storage[name].append(value)
        added = int(len(rows))
        self._size += added
        return added

    def drain(self) -> OnlineModeGRPOBatch:
        if not self._size:
            raise ValueError("Cannot drain an empty rollout buffer")
        batch = OnlineModeGRPOBatch(**{
            name: torch.cat(chunks, dim=0)
            for name, chunks in self._storage.items()
        })
        self.clear()
        return batch


__all__ = ["OnlineModeGRPOBatch", "OnlineModeGRPORolloutBuffer"]
