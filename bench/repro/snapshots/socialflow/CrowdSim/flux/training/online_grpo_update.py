"""Pure PyTorch update components for online FLUX GRPO."""

from __future__ import annotations

import copy
from typing import Any

import torch
import torch.nn as nn

from CrowdSim.flux.training.online_grpo_buffer import OnlineGRPOBatch, OnlineGRPORolloutBuffer
from CrowdSim.flux.training.sde_policy import (
    configure_flux_grpo_training,
    flux_grpo_loss,
    freeze_flux_reference,
)


_REWARD_METRICS = {
    "reward_mean": "mean",
    "reward_std": "std",
    "raw_preference_score": "raw_preference_score",
    "preference_reward": "preference",
    "goal_reward": "goal",
    "stop_penalty": "stop_penalty",
    "smoothness_penalty": "smoothness_penalty",
    "static_obstacle_penalty": "static_obstacle_penalty",
}
_BEHAVIOR_METRICS = {
    "goal_progress_m",
    "short_fraction",
    "static_obstacle_clearance_m",
    "teacher_min_distance_m",
}


def group_online_grpo_metrics(metrics: dict[str, float]) -> dict[str, float]:
    """Assign W&B metrics to separate optimization/reward/behavior panels."""
    grouped = {}
    for key, value in metrics.items():
        if key in _REWARD_METRICS:
            grouped[f"reward/{_REWARD_METRICS[key]}"] = value
        elif key in _BEHAVIOR_METRICS:
            grouped[f"behavior/{key}"] = value
        else:
            grouped[f"optimization/{key}"] = value
    return grouped


class OnlineGRPOUpdater:
    def __init__(self, policy, reference_policy, optimizer, trainable, config, *, device):
        self.policy = policy
        self.reference_policy = reference_policy
        self.optimizer = optimizer
        self.trainable = trainable
        self.config = config
        self.device = device

    def update(self, batch: OnlineGRPOBatch) -> dict[str, float]:
        values = self.config
        batch = batch.to(self.device)
        flow_steps = int(values["flow_steps"])
        totals: dict[str, float] = {}
        calls = updates = 0
        self.policy.eval()
        self.reference_policy.eval()
        for _ in range(int(values["inner_epochs"])):
            permutation = torch.randperm(len(batch), device=self.device)
            for start in range(0, len(batch), int(values["minibatch_size"])):
                rows = permutation[start : start + int(values["minibatch_size"])]
                self.optimizer.zero_grad(set_to_none=True)
                for step_index in range(flow_steps):
                    loss, stats = flux_grpo_loss(
                        self.policy,
                        batch.latents[rows, :, step_index],
                        batch.next_latents[rows, :, step_index],
                        batch.timesteps[rows, :, step_index],
                        batch.old_log_probs[rows, :, step_index],
                        batch.advantages[rows],
                        camera_rgbd_embedding=batch.camera_rgbd_embedding[rows],
                        camera_point_goal=batch.camera_point_goal[rows],
                        flow_steps=flow_steps,
                        noise_level=float(values["sde_noise_level"]),
                        clip_range=float(values["clip_range"]),
                        reference_model=self.reference_policy,
                        reference_rgbd_embedding=batch.camera_rgbd_embedding[rows],
                        kl_beta=float(values["kl_beta"]),
                    )
                    (loss / flow_steps).backward()
                    for key, value in stats.items():
                        totals[key] = totals.get(key, 0.0) + value
                    calls += 1
                gradient_norm = nn.utils.clip_grad_norm_(
                    self.trainable, float(values["gradient_clip"])
                )
                self.optimizer.step()
                totals["gradient_norm"] = totals.get("gradient_norm", 0.0) + float(
                    gradient_norm.detach().cpu()
                )
                updates += 1
        metrics = {
            key: value / calls for key, value in totals.items()
            if key != "gradient_norm"
        }
        metrics.update({
            "gradient_norm": totals["gradient_norm"] / updates,
            "updates": float(updates),
            "observations": float(len(batch)),
            "reward_mean": float(batch.rewards.mean().cpu()),
            "reward_std": float(batch.rewards.std(unbiased=False).cpu()),
            "teacher_min_distance_m": float(
                batch.teacher_min_distance_m.nanmean().cpu()
            ),
            "raw_preference_score": float(batch.raw_preference_score.mean().cpu()),
            "preference_reward": float(batch.preference_reward.mean().cpu()),
            "goal_reward": float(batch.goal_reward.mean().cpu()),
            "goal_progress_m": float(batch.goal_progress_m.mean().cpu()),
            "stop_penalty": float(batch.stop_penalty.mean().cpu()),
            "smoothness_penalty": float(batch.smoothness_penalty.mean().cpu()),
            "short_fraction": float(batch.short_mask.mean().cpu()),
            "static_obstacle_clearance_m": float(
                batch.static_obstacle_clearance_m.mean().cpu()
            ),
            "static_obstacle_penalty": float(
                batch.static_obstacle_penalty.mean().cpu()
            ),
        })
        return metrics


def build_online_components(policy, config: dict[str, Any], *, device: torch.device):
    training = config["train"]
    reference = copy.deepcopy(policy).to(device)
    freeze_flux_reference(reference)
    trainable = configure_flux_grpo_training(
        policy, decoder_last_n=int(training["decoder_last_n"])
    )
    optimizer = torch.optim.AdamW(
        trainable,
        lr=float(training["learning_rate"]),
        weight_decay=float(training["weight_decay"]),
    )
    buffer = OnlineGRPORolloutBuffer(int(training["rollout_observations"]))
    updater = OnlineGRPOUpdater(
        policy, reference, optimizer, trainable, training, device=device
    )
    return reference, buffer, updater


__all__ = [
    "OnlineGRPOUpdater",
    "build_online_components",
    "group_online_grpo_metrics",
]
