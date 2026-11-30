"""Unified trajectory cost and argmin selection."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from CrowdSim.flux.selection.depth_esdf import TrajectoryClearance


@dataclass(frozen=True)
class SelectorConfig:
    clearance_cap_m: float = 0.60
    goal_cost_weight: float = 1.0
    clearance_cost_weight: float = 4.0
    continuity_cost_weight: float = 1.0

    def validate(self) -> None:
        if self.clearance_cap_m <= 0.0:
            raise ValueError("selector clearance_cap_m must be positive")
        if min(
            self.goal_cost_weight,
            self.clearance_cost_weight,
            self.continuity_cost_weight,
        ) < 0.0:
            raise ValueError("selector weights cannot be negative")


@dataclass(frozen=True)
class SelectionResult:
    selected_index: int
    final_costs: np.ndarray
    clearance_costs: np.ndarray
    continuity_costs: np.ndarray
    minimum_clearance_m: np.ndarray
    selected_mode: int


class TrajectoryCostSelector:
    """Cost every candidate independently and select its argmin."""

    def __init__(self, config: SelectorConfig | None = None) -> None:
        self.config = config or SelectorConfig()
        self.config.validate()
        self._previous_trajectories: list[np.ndarray | None] = []

    def reset(self, batch_size: int) -> None:
        self._previous_trajectories = [None] * int(batch_size)

    def reset_env(self, env_id: int) -> None:
        self._previous_trajectories[int(env_id)] = None

    def select_batch(
        self,
        trajectories: np.ndarray,
        mode_ids: np.ndarray,
        goal_costs: np.ndarray,
        clearances: list[TrajectoryClearance],
    ) -> list[SelectionResult]:
        trajectories = np.asarray(trajectories, dtype=np.float32)
        mode_ids = np.asarray(mode_ids, dtype=np.int64)
        goal_costs = np.asarray(goal_costs, dtype=np.float32)
        batch_size = trajectories.shape[0]
        if trajectories.ndim != 4 or trajectories.shape[-1] < 2:
            raise ValueError("trajectories must be [B,K,H,2+]")
        if mode_ids.shape != trajectories.shape[:2]:
            raise ValueError("mode_ids must be [B,K]")
        if goal_costs.shape != trajectories.shape[:2]:
            raise ValueError("goal_costs must be [B,K]")
        if len(clearances) != batch_size:
            raise ValueError("one clearance result is required per environment")
        if len(self._previous_trajectories) != batch_size:
            self.reset(batch_size)
        results = [
            self._select_one(
                trajectories[row],
                mode_ids[row],
                goal_costs[row],
                clearances[row],
                self._previous_trajectories[row],
            )
            for row in range(batch_size)
        ]
        for row, result in enumerate(results):
            self._previous_trajectories[row] = trajectories[
                row, result.selected_index, :, :2
            ].copy()
        return results

    def _select_one(
        self,
        trajectories: np.ndarray,
        mode_ids: np.ndarray,
        goal_costs: np.ndarray,
        clearance: TrajectoryClearance,
        previous_trajectory: np.ndarray | None,
    ) -> SelectionResult:
        minimum_clearance = np.asarray(clearance.minimum_m, dtype=np.float32)
        finite_goal_cost = np.nan_to_num(
            goal_costs, nan=3.0, posinf=3.0, neginf=0.0
        )
        finite_clearance = np.nan_to_num(
            minimum_clearance,
            nan=0.0,
            posinf=self.config.clearance_cap_m,
            neginf=0.0,
        )
        clearance_cost = 1.0 - np.clip(
            finite_clearance / self.config.clearance_cap_m, 0.0, 1.0
        )
        continuity_cost = np.zeros(len(trajectories), dtype=np.float32)
        if previous_trajectory is not None:
            previous_xy = np.asarray(previous_trajectory, dtype=np.float32)
            current_xy = trajectories[:, :, :2]
            if previous_xy.shape != current_xy.shape[1:]:
                raise ValueError(
                    "previous and current trajectories must have matching "
                    "waypoint shapes"
                )
            continuity_cost = np.linalg.norm(
                current_xy - previous_xy[None], axis=2
            ).mean(axis=1).astype(np.float32)
        costs = (
            self.config.goal_cost_weight * finite_goal_cost
            + self.config.clearance_cost_weight * clearance_cost
            + self.config.continuity_cost_weight * continuity_cost
        ).astype(np.float32)
        best = int(np.argmin(costs))
        return SelectionResult(
            selected_index=best,
            final_costs=costs,
            clearance_costs=clearance_cost.astype(np.float32),
            continuity_costs=continuity_cost,
            minimum_clearance_m=minimum_clearance,
            selected_mode=int(mode_ids[best]),
        )


__all__ = [
    "TrajectoryCostSelector",
    "SelectionResult",
    "SelectorConfig",
]
