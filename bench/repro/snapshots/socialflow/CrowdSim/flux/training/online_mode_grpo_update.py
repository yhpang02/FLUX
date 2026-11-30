"""Optimizer and metrics for mode-conditioned Online FLUX GRPO."""

from __future__ import annotations

import copy
from typing import Any

import torch
import torch.nn as nn

from CrowdSim.flux.training.mode_grpo_sde import (
    configure_mode_grpo_training,
    freeze_mode_reference,
    mode_flux_grpo_loss,
)
from CrowdSim.flux.training.online_mode_grpo_buffer import (
    OnlineModeGRPOBatch,
    OnlineModeGRPORolloutBuffer,
)
from CrowdSim.flux.models.trajectory_modes import MODE_COUNT


_REWARD_METRICS = {
    "reward_mean", "reward_std", "human_clearance_reward",
    "goal_reward", "shrink_penalty", "smoothness_penalty",
    "static_obstacle_penalty",
}
_BEHAVIOR_METRICS = {
    "human_clearance_m", "static_obstacle_clearance_m", "goal_progress_m",
    "arc_length_ratio", "goal_progress_ratio", "short_fraction",
    "human_safe_fraction", "selected_human_clearance_m",
    "selected_human_safe_fraction",
}


def group_online_mode_grpo_metrics(metrics: dict[str, float]) -> dict[str, float]:
    grouped = {}
    for key, value in metrics.items():
        if key in _REWARD_METRICS:
            grouped[f"reward/{key}"] = value
        elif key in _BEHAVIOR_METRICS:
            grouped[f"behavior/{key}"] = value
        elif key.startswith("mode_"):
            grouped[f"mode/{key}"] = value
        else:
            grouped[f"optimization/{key}"] = value
    return grouped


class OnlineModeGRPOUpdater:
    def __init__(
        self,
        policy,
        reference_policy,
        optimizer,
        trainable,
        config: dict[str, Any],
        *,
        device: torch.device,
    ) -> None:
        self.policy = policy
        self.reference_policy = reference_policy
        self.optimizer = optimizer
        self.trainable = trainable
        self.config = config
        self.device = device

    def update(self, batch: OnlineModeGRPOBatch) -> dict[str, float]:
        values = self.config
        batch = batch.to(self.device)
        flow_steps = int(values["flow_steps"])
        totals: dict[str, float] = {}
        calls = updates = 0
        self.policy.eval()
        self.reference_policy.eval()
        for _ in range(int(values["inner_epochs"])):
            permutation = torch.randperm(len(batch), device=self.device)
            minibatch_size = int(values["minibatch_size"])
            for start in range(0, len(batch), minibatch_size):
                rows = permutation[start : start + minibatch_size]
                self.optimizer.zero_grad(set_to_none=True)
                for step_index in range(flow_steps):
                    loss, stats = mode_flux_grpo_loss(
                        self.policy,
                        batch.latents[rows, :, step_index],
                        batch.next_latents[rows, :, step_index],
                        batch.timesteps[rows, :, step_index],
                        batch.old_log_probs[rows, :, step_index],
                        batch.advantages[rows],
                        camera_rgbd_embedding=batch.camera_rgbd_embedding[rows],
                        camera_point_goal=batch.camera_point_goal[rows],
                        trajectory_mode_id=batch.trajectory_mode_id[rows],
                        flow_steps=flow_steps,
                        noise_level=float(values["sde_noise_level"]),
                        clip_range=float(values["clip_range"]),
                        reference_model=self.reference_policy,
                        kl_beta=float(values["kl_beta"]),
                    )
                    (loss / flow_steps).backward()
                    for key, value in stats.items():
                        totals[key] = totals.get(key, 0.0) + float(value)
                    calls += 1
                gradient_norm = nn.utils.clip_grad_norm_(
                    self.trainable, float(values["gradient_clip"])
                )
                self.optimizer.step()
                totals["gradient_norm"] = totals.get(
                    "gradient_norm", 0.0
                ) + float(gradient_norm.detach().cpu())
                updates += 1
        if not calls or not updates:
            raise RuntimeError("Online Mode GRPO update produced no optimizer step")
        metrics = {
            key: value / calls for key, value in totals.items()
            if key != "gradient_norm"
        }
        metrics.update({
            "gradient_norm": totals["gradient_norm"] / updates,
            "updates": float(updates),
            "observations": float(len(batch)) / MODE_COUNT,
            "mode_groups": float(len(batch)),
            "reward_mean": float(batch.rewards.mean().cpu()),
            "reward_std": float(batch.rewards.std(unbiased=False).cpu()),
            "human_clearance_m": float(batch.human_clearance_m.nanmean().cpu()),
            "human_safe_fraction": float(
                batch.human_clearance_reward.eq(0.0).float().mean().cpu()
            ),
            "human_clearance_reward": float(
                batch.human_clearance_reward.mean().cpu()
            ),
            "selected_human_clearance_m": float(
                batch.selected_human_clearance_m.nanmean().cpu()
            ),
            "selected_human_safe_fraction": float(
                batch.selected_human_safe.float().mean().cpu()
            ),
            "static_obstacle_clearance_m": float(
                batch.static_obstacle_clearance_m.nanmean().cpu()
            ),
            "static_obstacle_penalty": float(
                batch.static_obstacle_penalty.mean().cpu()
            ),
            "goal_reward": float(batch.goal_reward.mean().cpu()),
            "goal_progress_m": float(batch.goal_progress_m.mean().cpu()),
            "smoothness_penalty": float(batch.smoothness_penalty.mean().cpu()),
            "shrink_penalty": float(batch.shrink_penalty.mean().cpu()),
            "arc_length_ratio": float(batch.arc_length_ratio.mean().cpu()),
            "goal_progress_ratio": float(batch.goal_progress_ratio.mean().cpu()),
            "short_fraction": float(batch.short_mask.float().mean().cpu()),
        })
        for mode in range(MODE_COUNT):
            mask = batch.trajectory_mode_id == mode
            metrics[f"mode_{mode}_count"] = float(mask.sum().cpu())
            metrics[f"mode_{mode}_fraction"] = float(mask.float().mean().cpu())
            if bool(mask.any()):
                metrics[f"mode_{mode}_total_rule_reward"] = float(
                    batch.rewards[mask].mean().cpu()
                )
                metrics[f"mode_{mode}_goal_progress_m"] = float(
                    batch.goal_progress_m[mask].mean().cpu()
                )
                metrics[f"mode_{mode}_arc_length_ratio"] = float(
                    batch.arc_length_ratio[mask].mean().cpu()
                )
                generated = batch.generated_cluster_id[mask]
                diagnostic = generated >= 0
                if bool(diagnostic.any()):
                    metrics[f"mode_{mode}_adherence"] = float(
                        generated[diagnostic].eq(mode).float().mean().cpu()
                    )
                    for predicted in range(MODE_COUNT):
                        metrics[f"mode_confusion_{mode}_{predicted}"] = float(
                            generated[diagnostic].eq(predicted).sum().cpu()
                        )
                else:
                    metrics[f"mode_{mode}_adherence"] = float("nan")
        requested = batch.trajectory_mode_id[:, None].expand_as(
            batch.generated_cluster_id
        )
        diagnostic = batch.generated_cluster_id >= 0
        metrics["mode_adherence"] = (
            float(batch.generated_cluster_id[diagnostic].eq(requested[diagnostic]).float().mean().cpu())
            if bool(diagnostic.any()) else float("nan")
        )
        return metrics


def build_online_mode_components(
    policy,
    config: dict[str, Any],
    *,
    device: torch.device,
):
    training = config["train"]
    reference = copy.deepcopy(policy).to(device)
    freeze_mode_reference(reference)
    trainable = configure_mode_grpo_training(
        policy,
        decoder_last_n=int(training["decoder_last_n"]),
        train_mode_embedding=bool(training.get("train_mode_embedding", True)),
    )
    optimizer = torch.optim.AdamW(
        trainable,
        lr=float(training["learning_rate"]),
        weight_decay=float(training["weight_decay"]),
    )
    buffer = OnlineModeGRPORolloutBuffer(
        int(training["rollout_observations"]) * MODE_COUNT
    )
    updater = OnlineModeGRPOUpdater(
        policy, reference, optimizer, trainable, training, device=device
    )
    return reference, buffer, updater


__all__ = [
    "OnlineModeGRPOUpdater",
    "build_online_mode_components",
    "group_online_mode_grpo_metrics",
]
