"""Shared preference + navigation reward for offline and online FLUX GRPO."""

from __future__ import annotations

from typing import Any, Mapping

import torch

from CrowdSim.flux.rewards.composite_reward import (
    camera_local_actions_to_trajectories,
    composite_flux_rewards,
    resolve_composite_reward_config,
)
from CrowdSim.flux.rewards.teacher_reward import (
    PedestrianTeacherState,
    script_teacher_scores,
)


REWARD_SOURCES = frozenset(("rule", "script_teacher", "reward_model"))


class FluxCombinedReward:
    """Swap preference sources while keeping anti-hacking rules identical."""

    def __init__(
        self,
        *,
        source: str,
        reward_shaping: Mapping[str, Any] | None,
        reward_model=None,
    ) -> None:
        self.source = str(source)
        if self.source not in REWARD_SOURCES:
            raise ValueError(f"Unknown reward source {self.source!r}")
        self.reward_shaping = resolve_composite_reward_config(reward_shaping)
        self.reward_model = reward_model
        if self.source == "reward_model":
            if reward_model is None:
                raise ValueError("reward_model source requires a model")
            reward_model.requires_grad_(False)
            reward_model.eval()

    @torch.no_grad()
    def score(
        self,
        policy,
        camera_point_goal: torch.Tensor,
        camera_local_candidate_actions: torch.Tensor,
        *,
        teacher_state: PedestrianTeacherState | None = None,
        reward_embedding: torch.Tensor | None = None,
        static_obstacle_clearance_m: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        teacher_outputs: dict[str, torch.Tensor] = {}
        if teacher_state is not None:
            teacher_outputs = script_teacher_scores(
                policy, camera_local_candidate_actions, teacher_state
            )
        if self.source == "rule":
            raw_score = camera_local_candidate_actions.new_zeros(
                camera_local_candidate_actions.shape[:2]
            )
        elif self.source == "script_teacher":
            if teacher_state is None:
                raise ValueError("script_teacher source requires Teacher state")
            raw_score = teacher_outputs["raw_preference_score"]
        else:
            if reward_embedding is None:
                raise ValueError("reward_model source requires RGBD embedding")
            self.reward_model.eval()
            raw_score = self.reward_model.score_from_embeddings(
                reward_embedding,
                camera_point_goal,
                camera_local_candidate_actions,
            ).float()

        trajectories = camera_local_actions_to_trajectories(
            policy, camera_local_candidate_actions
        )
        shaped = composite_flux_rewards(
            raw_score,
            camera_point_goal,
            trajectories,
            self.reward_shaping,
            static_obstacle_clearance_m=static_obstacle_clearance_m,
        )
        shaped.update(teacher_outputs)
        shaped["raw_preference_score"] = raw_score
        return shaped


__all__ = [
    "FluxCombinedReward",
    "PedestrianTeacherState",
    "REWARD_SOURCES",
    "script_teacher_scores",
]
