"""Explicit-mode FLUX adapter for the official NavDP HTTP benchmark."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from CrowdSim.flux.models.categorical_mode_conditioning import (
    encode_mode_observation,
    generate_mode_candidates_from_embeddings,
)
from CrowdSim.flux.models.policy_adapter import FluxPolicyAdapter
from CrowdSim.flux.selection.depth_esdf import (
    DepthESDFConfig,
    DepthESDFMap,
    TrajectoryClearance,
)
from CrowdSim.flux.selection.mode_allocator import PriorModeAllocator
from CrowdSim.flux.selection.trajectory_selector import (
    TrajectoryCostSelector,
    SelectorConfig,
)
from CrowdSim.flux.models.trajectory_modes_k16 import MODE_COUNT
from CrowdSim.utils.vision import resize_with_letterbox


def balanced_mode_schedule(
    cursors: np.ndarray,
    candidates: int,
) -> tuple[torch.Tensor, np.ndarray]:
    """Allocate exactly K candidates while balancing all joint modes over calls."""
    cursors = np.asarray(cursors, dtype=np.int64).reshape(-1)
    candidates = int(candidates)
    if candidates < MODE_COUNT:
        raise ValueError(f"candidates must be at least {MODE_COUNT}")
    base, remainder = divmod(candidates, MODE_COUNT)
    rows = []
    next_cursors = cursors.copy()
    for row, cursor in enumerate(cursors):
        values = np.repeat(np.arange(MODE_COUNT, dtype=np.int64), base).tolist()
        values.extend(
            int((cursor + offset) % MODE_COUNT) for offset in range(remainder)
        )
        rows.append(values)
        next_cursors[row] = (cursor + max(remainder, 1)) % MODE_COUNT
    return torch.as_tensor(rows, dtype=torch.long), next_cursors


def cost_navigation_rule_candidates(
    goals: np.ndarray | torch.Tensor,
    trajectories: torch.Tensor,
) -> torch.Tensor:
    """Euclidean distance from each trajectory endpoint to the point goal."""
    goal_xy = torch.as_tensor(
        goals, device=trajectories.device, dtype=torch.float32
    )[:, None, :2]
    return (trajectories[:, :, -1, :2] - goal_xy).norm(dim=2)


def prior_argmax_schedule(
    prior_logits: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Select exactly the maximum-probability mode for every observation."""
    if prior_logits.ndim != 2 or prior_logits.shape[1] != MODE_COUNT:
        raise ValueError(f"prior_logits must be [B,{MODE_COUNT}]")
    prior = prior_logits.float().softmax(dim=1)
    mode_ids = prior.argmax(dim=1, keepdim=True)
    mode_counts = torch.zeros_like(prior, dtype=torch.long)
    mode_counts.scatter_(1, mode_ids, 1)
    return mode_counts, mode_ids, prior


class NavDPExplicitModeAdapter:
    """Maintain NavDP history and return candidates selected by one score."""

    def __init__(
        self,
        policy,
        *,
        candidates: int = MODE_COUNT,
        memory_size: int = 8,
        depth_max_range_m: float = 5.0,
        selection_config: dict[str, Any] | None = None,
        mode_decision: str = "cost",
        history_interval_s: float = 0.32,
    ) -> None:
        self.policy = policy
        self.candidates = int(candidates)
        self.memory_size = int(memory_size)
        self.depth_max_range_m = float(depth_max_range_m)
        self.history_interval_s = float(history_interval_s)
        self.mode_decision = str(mode_decision).lower()
        if self.mode_decision not in {"cost", "prior_argmax"}:
            raise ValueError("mode_decision must be 'cost' or 'prior_argmax'")
        selection_values = dict(selection_config or {})
        allocation = dict(selection_values.get("allocation", {}))
        esdf = dict(selection_values.get("depth_esdf", {}))
        selector = dict(selection_values.get("selector", {}))
        self.esdf_enabled = bool(esdf.pop("enabled", True))
        self.esdf_config = DepthESDFConfig(**esdf)
        self.selector_config = SelectorConfig(**selector)
        self.allocator = PriorModeAllocator(
            total_candidates=self.candidates,
            minimum_per_mode=(
                0 if self.mode_decision == "prior_argmax"
                else int(allocation.get("minimum_per_mode", 1))
            ),
            temperature=float(allocation.get("temperature", 1.0)),
        )
        self.selector = TrajectoryCostSelector(self.selector_config)
        self.history = FluxPolicyAdapter(
            policy,
            1,
            sample_num=self.candidates,
            memory_size=self.memory_size,
            crowd_depth_max_range=self.depth_max_range_m,
            input_color="bgr",
        )
        self.batch_size = 0
        self.stop_threshold = None
        self.mode_cursors = np.zeros(0, dtype=np.int64)
        self.camera_intrinsics = np.empty((0, 3, 3), dtype=np.float64)
        self.last_mode_prior: torch.Tensor | None = None
        self.last_mode_counts: torch.Tensor | None = None
        self.last_mode_ids: torch.Tensor | None = None
        self.last_selected_indices: torch.Tensor | None = None
        self.last_scores: torch.Tensor | None = None
        self.last_diagnostics: list[dict[str, Any]] = []
        self.last_history_time = np.empty(0, dtype=np.float64)

    def reset(
        self,
        batch_size: int,
        stop_threshold: float | None = None,
        intrinsic: np.ndarray | None = None,
    ) -> None:
        batch_size = int(batch_size)
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        self.batch_size = batch_size
        self.stop_threshold = (
            None if stop_threshold is None else float(stop_threshold)
        )
        self.history = FluxPolicyAdapter(
            self.policy,
            batch_size,
            sample_num=self.candidates,
            memory_size=self.memory_size,
            crowd_depth_max_range=self.depth_max_range_m,
            input_color="bgr",
        )
        self.mode_cursors = np.arange(batch_size, dtype=np.int64) % MODE_COUNT
        self.last_history_time = np.full(batch_size, np.nan, dtype=np.float64)
        if intrinsic is None:
            raise ValueError("NavDP benchmark reset requires camera intrinsic")
        intrinsic = np.asarray(intrinsic, dtype=np.float64)
        if intrinsic.shape == (3, 3):
            intrinsic = np.repeat(intrinsic[None], batch_size, axis=0)
        if intrinsic.shape != (batch_size, 3, 3):
            raise ValueError("intrinsic must be [3,3] or [B,3,3]")
        self.camera_intrinsics = intrinsic.copy()
        self.allocator.reset(batch_size)
        self.selector.reset(batch_size)

    def reset_env(self, env_id: int) -> None:
        env_id = int(env_id)
        if not 0 <= env_id < self.batch_size:
            raise IndexError(f"env_id {env_id} outside batch {self.batch_size}")
        self.history.reset([env_id])
        self.last_history_time[env_id] = np.nan
        self.selector.reset_env(env_id)

    def _update_timed_history(
        self, prepared_rgb: np.ndarray, observation_time
    ) -> np.ndarray:
        timestamps = (
            np.full(self.batch_size, np.nan, dtype=np.float64)
            if observation_time is None
            else np.broadcast_to(
                np.asarray(observation_time, dtype=np.float64), (self.batch_size,)
            )
        )
        batches = []
        for robot_id, frame in enumerate(prepared_rgb):
            timestamp = timestamps[robot_id]
            history = self.history.histories[robot_id]
            should_append = not np.isfinite(timestamp) or not np.isfinite(self.last_history_time[robot_id])
            if np.isfinite(timestamp) and np.isfinite(self.last_history_time[robot_id]):
                should_append = timestamp - self.last_history_time[robot_id] >= self.history_interval_s - 1e-6
            if should_append:
                history.append(frame)
                if np.isfinite(timestamp):
                    self.last_history_time[robot_id] = timestamp
            padding = [np.zeros_like(frame)] * (self.memory_size - len(history))
            batches.append(np.stack(padding + list(history)))
        return np.stack(batches)

    @staticmethod
    def _prepare_depth_meters(depths: np.ndarray) -> np.ndarray:
        value = torch.as_tensor(depths).float()
        if value.ndim == 4 and value.shape[-1] == 1:
            value = value[..., 0]
        if value.ndim != 3:
            raise ValueError(f"Expected depth [B,H,W,1], got {tuple(value.shape)}")
        value = torch.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0)
        value = resize_with_letterbox(value[:, None], 224)[:, 0]
        value[(value < 0.1) | (value > 5.0)] = 0.0
        return value[..., None].numpy().astype(np.float32, copy=False)

    @torch.inference_mode()
    def step_pointgoal(
        self,
        goals: np.ndarray,
        bgr_images: np.ndarray,
        depth_meters: np.ndarray,
        observation_time: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self.batch_size <= 0:
            raise RuntimeError("Call reset before step_pointgoal")
        goals = np.asarray(goals, dtype=np.float32).copy()
        if goals.shape != (self.batch_size, 3):
            raise ValueError(
                f"goals must be [{self.batch_size},3], got {goals.shape}"
            )
        goals = np.clip(goals, -10.0, 10.0)
        goals[:, 0] = np.clip(goals[:, 0], 0.0, 10.0)
        prepared_rgb = self.history._prepare_rgb(bgr_images)
        camera_images = self._update_timed_history(prepared_rgb, observation_time)
        camera_depths = self._prepare_depth_meters(depth_meters)
        rgbd, goal_embedding, prior_logits = encode_mode_observation(
            self.policy, camera_images, camera_depths, goals
        )
        if self.mode_decision == "prior_argmax":
            mode_counts, mode_ids, prior = prior_argmax_schedule(prior_logits)
        else:
            mode_counts, mode_ids, prior = self.allocator.allocate_logits(
                prior_logits
            )
        trajectories, _actions = generate_mode_candidates_from_embeddings(
            self.policy,
            rgbd,
            goal_embedding,
            mode_ids,
        )
        short = trajectories[:, :, -1, :2].norm(dim=-1) < 0.5
        trajectories = trajectories.clone()
        trajectories[short] *= trajectories.new_tensor([0.0, 0.0, 1.0])
        goal_costs = cost_navigation_rule_candidates(
            torch.as_tensor(goals, device=trajectories.device),
            trajectories,
        )
        if self.mode_decision == "prior_argmax":
            selected = torch.zeros(
                self.batch_size, dtype=torch.long, device=trajectories.device
            )
            rows = torch.arange(self.batch_size, device=trajectories.device)
            costs = -prior.gather(1, mode_ids).to(trajectories.device)
            self.last_mode_prior = prior.detach().cpu()
            self.last_mode_counts = mode_counts.detach().cpu()
            self.last_mode_ids = mode_ids
            self.last_selected_indices = selected.detach().cpu()
            self.last_scores = costs.detach().cpu()
            self.last_diagnostics = [{
                "selection": "prior_argmax",
                "selected_mode": int(mode_ids[row, 0]),
                "selected_index": 0,
                "prior": float(prior[row, int(mode_ids[row, 0])]),
                "candidate_debug": [{
                    "index": 0,
                    "mode": int(mode_ids[row, 0]),
                    "prior": float(prior[row, int(mode_ids[row, 0])]),
                    "goal_cost": float(goal_costs[row, 0]),
                    "selected": True,
                    "selection_state": "PRIOR_ARGMAX",
                }],
            } for row in range(self.batch_size)]
            return (
                trajectories[rows, selected].float().cpu().numpy(),
                trajectories.float().cpu().numpy(),
                costs.float().cpu().numpy(),
            )
        clearance_results = []
        esdf_maps: list[DepthESDFMap | None] = []
        original_depth = np.asarray(depth_meters, dtype=np.float32)
        for row in range(self.batch_size):
            if self.esdf_enabled:
                esdf = DepthESDFMap.from_depth(
                    original_depth[row], self.camera_intrinsics[row],
                    self.esdf_config,
                )
                clearance = esdf.trajectory_clearance(
                    trajectories[row].float().cpu().numpy(),
                )
                esdf_maps.append(esdf)
            else:
                clearance = TrajectoryClearance(
                    minimum_m=np.full(self.candidates, np.inf, dtype=np.float32),
                )
                esdf_maps.append(None)
            clearance_results.append(clearance)
        selections = self.selector.select_batch(
            trajectories.float().cpu().numpy(),
            mode_ids.cpu().numpy(),
            goal_costs.float().cpu().numpy(),
            clearance_results,
        )
        selected = torch.as_tensor(
            [value.selected_index for value in selections],
            device=trajectories.device,
        )
        costs = torch.as_tensor(
            np.stack([value.final_costs for value in selections]),
            device=trajectories.device,
        )
        rows = torch.arange(self.batch_size, device=trajectories.device)
        self.last_mode_prior = prior.detach().cpu()
        self.last_mode_counts = mode_counts.detach().cpu()
        self.last_mode_ids = mode_ids
        self.last_selected_indices = selected.detach().cpu()
        self.last_scores = costs.detach().cpu()
        self.last_diagnostics = [{
            "selection": "argmin",
            "selected_mode": value.selected_mode,
            "selected_index": value.selected_index,
            "minimum_esdf_clearance_m": value.minimum_clearance_m.tolist(),
            "candidate_debug": [
                {
                    "index": int(index),
                    "mode": int(mode_ids[row, index]),
                    "prior": float(prior[row, int(mode_ids[row, index])]),
                    "goal_cost": float(goal_costs[row, index]),
                    "minimum_esdf_clearance_m": float(value.minimum_clearance_m[index]),
                    "clearance_cost": float(value.clearance_costs[index]),
                    "continuity_cost": float(value.continuity_costs[index]),
                    "selected": index == value.selected_index,
                    "final_cost": float(value.final_costs[index]),
                }
                for index in range(self.candidates)
            ],
        } for value in selections]
        for row, esdf in enumerate(esdf_maps):
            if esdf is not None:
                self.last_diagnostics[row]["esdf_debug"] = {
                    "slice": esdf.debug_slice(
                        maximum_m=self.selector_config.clearance_cap_m,
                    ).tolist(),
                    "display_minimum_m": -0.25,
                    "display_maximum_m": float(
                        self.selector_config.clearance_cap_m
                    ),
                    "grid_origin_right_forward_m": [
                        float(self.esdf_config.grid_origin_m[0]),
                        float(self.esdf_config.grid_origin_m[2]),
                    ],
                    "voxel_size_m": float(self.esdf_config.voxel_size_m),
                    "minimum_obstacle_height_m": float(
                        self.esdf_config.minimum_obstacle_height_m
                    ),
                    "ground_plane_estimated": bool(
                        esdf.ground_plane_estimated
                    ),
                    "ground_plane_coefficients": (
                        None if esdf.ground_plane is None
                        else esdf.ground_plane.tolist()
                    ),
                    "trajectory_start_ignore_distance_m": float(
                        self.esdf_config.trajectory_start_ignore_distance_m
                    ),
                }
        return (
            trajectories[rows, selected].float().cpu().numpy(),
            trajectories.float().cpu().numpy(),
            costs.float().cpu().numpy(),
        )


__all__ = [
    "NavDPExplicitModeAdapter",
    "balanced_mode_schedule",
    "cost_navigation_rule_candidates",
]
