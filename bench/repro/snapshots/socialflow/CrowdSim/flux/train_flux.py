# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""FLUX stage-one fine-tuning on CrowdSim RGBD trajectories."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from datetime import datetime
import json
import os
from pathlib import Path
import random
import sys
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from CrowdSim.flux.bench_sensor_profile import (
    CAMERA_PROFILE_ID, CAMERA_WORLD_HEIGHT_M, CAMERA_PITCH_DEGREES, HORIZONTAL_FOV_DEGREES,
)
from CrowdSim.flux.models.mode_conditioning import (  # noqa: E402
    FluxModeDataset,
    configure_mode_generator_training,
    create_mode_conditioned_policy,
    generate_mode_trajectories,
    load_mode_checkpoint,
    mode_balanced_sample_weights,
    mode_generator_losses,
    mode_prior_logits,
    mode_prior_loss,
)
from CrowdSim.flux.models.official_policy import keep_frozen_modules_in_eval  # noqa: E402
from CrowdSim.flux.models.trajectory_modes import (  # noqa: E402
    DIRECTION_COUNT,
    MODE_COUNT,
    SPEED_COUNT,
    direction_shape_features,
    split_mode_id,
)
from CrowdSim.navdp.navdp_dataset import ACTION_SCALE  # noqa: E402
from CrowdSim.navdp.train_navdp import split_episode_indices  # noqa: E402
from CrowdSim.utils.config_loader import cfg_path, load_config  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", default="CrowdSim/config/train/flux_explicit_modes.yaml"
    )
    parser.add_argument("--dataset", default=None)
    parser.add_argument("--pretrained-checkpoint", default=None)
    parser.add_argument(
        "--resume", default=None,
        help="Resume from a flux_*_trainer.pt checkpoint in its existing run directory.",
    )
    parser.add_argument(
        "--no-pretrained", action="store_true",
        help="Ignore configured pretrained_checkpoint and initialize randomly.",
    )
    parser.add_argument("--output-dir", default=None)
    parser.add_argument(
        "--epochs", type=int, default=None,
        help="Override train.epochs (useful for end-to-end smoke runs).",
    )
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=None)
    parser.add_argument(
        "--allow-missing-modes", action="store_true",
        help="Allow single-speed smoke runs; formal training still requires all 15 modes.",
    )
    parser.add_argument("--disable-wandb", action="store_true")
    return parser.parse_args()


def _autocast(device: torch.device):
    if device.type != "cuda":
        return nullcontext()
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.autocast(device_type="cuda", dtype=dtype)


def _grad_scaler(device: torch.device):
    """Create a GradScaler across old and new PyTorch AMP APIs."""
    enabled = device.type == "cuda" and not torch.cuda.is_bf16_supported()
    if hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def _move_targets(batch: dict[str, torch.Tensor], device: torch.device):
    """Keep large sensor tensors on CPU for the official NumPy preprocessor."""
    moved = dict(batch)
    for key in (
        "camera_local_actions",
        "trajectory_length_id",
        "trajectory_direction_id",
        "trajectory_mode_id",
        "terminal_mask",
    ):
        if key in batch:
            moved[key] = batch[key].to(
                device, non_blocking=device.type == "cuda"
            )
    return moved


def metadata_matches(actual: Any, expected: Any) -> bool:
    """Compare serialized numeric metadata without rejecting float32 noise."""
    if isinstance(expected, (list, tuple)):
        try:
            actual_array = np.asarray(actual, dtype=np.float64)
            expected_array = np.asarray(expected, dtype=np.float64)
        except (TypeError, ValueError):
            return actual == expected
        return (
            actual_array.shape == expected_array.shape
            and bool(np.allclose(actual_array, expected_array, rtol=0.0, atol=1e-6))
        )
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        return bool(np.isclose(actual, expected, rtol=0.0, atol=1e-6))
    return actual == expected


def classification_metrics(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    ece_bins: int = 15,
) -> dict[str, Any]:
    """Compute probability, classification, calibration and class metrics."""
    if logits.ndim != 2 or logits.shape[1] != MODE_COUNT:
        raise ValueError(f"Expected logits [N,{MODE_COUNT}], got {logits.shape}")
    targets = targets.long().reshape(-1)
    if len(logits) != len(targets) or not len(targets):
        raise ValueError("Classification logits and targets must be nonempty")
    probabilities = logits.float().softmax(dim=1)
    predictions = probabilities.argmax(dim=1)
    confusion = torch.bincount(
        targets * MODE_COUNT + predictions,
        minlength=MODE_COUNT * MODE_COUNT,
    ).reshape(MODE_COUNT, MODE_COUNT)
    support = confusion.sum(dim=1).float()
    predicted_support = confusion.sum(dim=0).float()
    true_positive = confusion.diag().float()
    recall = torch.where(support > 0, true_positive / support, 0.0)
    precision = torch.where(
        predicted_support > 0, true_positive / predicted_support, 0.0
    )
    f1 = torch.where(
        precision + recall > 0,
        2.0 * precision * recall / (precision + recall),
        0.0,
    )
    present = support > 0
    confidence, _ = probabilities.max(dim=1)
    correct = predictions.eq(targets).float()
    ece = probabilities.new_zeros(())
    if ece_bins <= 0:
        raise ValueError("ece_bins must be positive")
    boundaries = torch.linspace(
        0.0, 1.0, ece_bins + 1, device=confidence.device
    )
    for index in range(ece_bins):
        lower, upper = boundaries[index], boundaries[index + 1]
        mask = confidence.ge(lower) & (
            confidence.le(upper) if index == ece_bins - 1
            else confidence.lt(upper)
        )
        if bool(mask.any()):
            ece += mask.float().mean() * (
                correct[mask].mean() - confidence[mask].mean()
            ).abs()
    one_hot = torch.nn.functional.one_hot(
        targets, num_classes=MODE_COUNT
    ).float()
    entropy = -(
        probabilities * probabilities.clamp_min(1e-12).log()
    ).sum(dim=1)
    target_direction, target_speed = split_mode_id(targets)
    predicted_direction, predicted_speed = split_mode_id(predictions)
    def factor_balanced(target, predicted, count):
        confusion = torch.bincount(
            target * count + predicted, minlength=count * count
        ).reshape(count, count)
        support = confusion.sum(dim=1).float()
        recall = torch.where(support > 0, confusion.diag().float() / support, 0.0)
        return float(recall[support > 0].mean()), confusion.tolist()
    direction_balanced, direction_confusion = factor_balanced(
        target_direction, predicted_direction, DIRECTION_COUNT
    )
    speed_balanced, speed_confusion = factor_balanced(
        target_speed, predicted_speed, SPEED_COUNT
    )
    return {
        "prior_nll": float(torch.nn.functional.cross_entropy(logits, targets)),
        "prior_top1_accuracy": float(correct.mean()),
        "prior_top2_accuracy": float(
            logits.topk(k=min(2, MODE_COUNT), dim=1).indices
            .eq(targets[:, None]).any(dim=1).float().mean()
        ),
        "prior_balanced_accuracy": float(recall[present].mean()),
        "prior_macro_f1": float(f1[present].mean()),
        "prior_recall_per_mode": recall.tolist(),
        "prior_confusion_matrix": confusion.tolist(),
        "prior_brier_score": float(
            (probabilities - one_hot).square().sum(dim=1).mean()
        ),
        "prior_ece": float(ece),
        "prior_mean_entropy": float(entropy.mean()),
        "prior_gt_distribution": (support / support.sum()).tolist(),
        "prior_predicted_distribution": (
            predicted_support / predicted_support.sum()
        ).tolist(),
        "prior_direction_accuracy": float(predicted_direction.eq(target_direction).float().mean()),
        "prior_speed_accuracy": float(predicted_speed.eq(target_speed).float().mean()),
        "prior_direction_balanced_accuracy": direction_balanced,
        "prior_speed_balanced_accuracy": speed_balanced,
        "prior_direction_confusion_matrix": direction_confusion,
        "prior_speed_confusion_matrix": speed_confusion,
    }


def split_group_indices(
    sample_group_id: torch.Tensor,
    sample_index: torch.Tensor,
    validation_ratio: float,
    seed: int,
) -> tuple[list[int], list[int]]:
    """Keep every speed/direction rendering of a route pair in one split."""
    groups = torch.as_tensor(sample_group_id).long()
    if groups.shape != (len(sample_index), 2) or bool((groups < 0).any()):
        return split_episode_indices(sample_index, validation_ratio, seed)
    unique, inverse = torch.unique(groups, dim=0, return_inverse=True)
    generator = torch.Generator().manual_seed(int(seed))
    order = torch.randperm(len(unique), generator=generator)
    val_count = max(1, int(round(len(unique) * float(validation_ratio))))
    val_groups = torch.zeros(len(unique), dtype=torch.bool)
    val_groups[order[:val_count]] = True
    val_mask = val_groups[inverse]
    train_ids = (~val_mask).nonzero(as_tuple=False).flatten().tolist()
    val_ids = val_mask.nonzero(as_tuple=False).flatten().tolist()
    return train_ids, val_ids


def mode_fractions(counts: torch.Tensor) -> list[float]:
    counts = counts.float()
    return (counts / counts.sum().clamp_min(1.0)).tolist()


def preview_balanced_mode_counts(
    train_weights: torch.Tensor,
    train_modes: torch.Tensor,
    *,
    seed: int,
) -> torch.Tensor:
    """Preview the exact first-epoch draws without consuming train_sampler."""
    sampler = WeightedRandomSampler(
        train_weights,
        num_samples=len(train_modes),
        replacement=True,
        generator=torch.Generator().manual_seed(seed),
    )
    offsets = torch.as_tensor(list(sampler), dtype=torch.long)
    return torch.bincount(train_modes[offsets], minlength=MODE_COUNT)


def flux_dataset_contract_mismatches(
    metadata: dict[str, Any], *, depth_max_range_m: float = 5.0
) -> dict[str, tuple[Any, Any]]:
    """Validate model geometry and effective cadence across data sources."""
    required = {
        "schema": "crowdsim_navdp_flux_v2_camera_frame",
        "rgb_history_frames": 8,
        "camera_local_action_steps": 24,
        "action_scale": 4.0,
        "depth_max_range_m": float(depth_max_range_m),
        "camera_local_actions_frame": "camera_ros_forward_left_yaw_increment",
        "camera_point_goal_frame": "camera_ros_forward_left",
        "camera_local_trajectory_origin_included": False,
        "camera_local_trajectory_prediction_dt": 0.16,
        "camera_convention": "ros",
        "camera_profile_id": CAMERA_PROFILE_ID,
        "camera_world_height_m": CAMERA_WORLD_HEIGHT_M,
        "camera_pitch_degrees": CAMERA_PITCH_DEGREES,
        "camera_horizontal_fov_degrees": HORIZONTAL_FOV_DEGREES,
    }
    mismatches = {
        key: (metadata.get(key), expected)
        for key, expected in required.items()
        if not metadata_matches(metadata.get(key), expected)
    }
    try:
        source_hz = float(metadata.get("source_hz"))
    except (TypeError, ValueError):
        source_hz = 0.0
    for stride_key, interval_key in (
        ("rgb_history_stride", "rgb_history_interval_s"),
        ("camera_local_action_stride", "camera_local_action_interval_s"),
    ):
        try:
            stride = int(metadata.get(stride_key))
        except (TypeError, ValueError):
            stride = 0
        interval = stride / source_hz if source_hz > 0.0 and stride > 0 else None
        expected_interval = 0.32 if stride_key == "rgb_history_stride" else 0.16
        if interval is None or not metadata_matches(interval, expected_interval):
            mismatches[interval_key] = (interval, expected_interval)
    mount = metadata.get("camera_mount_pos")
    if not isinstance(mount, (list, tuple)) or len(mount) != 3:
        mismatches["camera_mount_pos"] = (mount, "three values")
    return mismatches


@torch.no_grad()
def validate(
    model, loader, device, *, candidates: int, max_batches: int,
    lambda_direction: float, lambda_speed: float, lambda_prior: float,
    alignment_temperature: float,
    ece_bins: int,
    cluster_feature_mean: torch.Tensor,
    cluster_feature_std: torch.Tensor,
    cluster_centers: torch.Tensor,
):
    model.eval()
    loss_sums = {
        "loss": 0.0,
        "flow_loss": 0.0,
        "direction_alignment_loss": 0.0,
        "speed_alignment_loss": 0.0,
        "oracle_ade": [],
        "oracle_fde": [],
        "direction_cluster_accuracy": [],
    }
    prior_logits_all = []
    prior_targets_all = []
    batches = 0
    samples = 0
    for number, batch in enumerate(loader):
        if max_batches and number >= max_batches:
            break
        batches += 1
        samples += len(batch["camera_local_actions"])
        batch = _move_targets(batch, device)
        with _autocast(device):
            flow_loss, direction_loss, speed_loss = mode_generator_losses(
                model, batch, 5.0,
                alignment_temperature=alignment_temperature,
            )
            prior_logits, prior_targets = mode_prior_logits(model, batch, 5.0)
            regular = ~batch["terminal_mask"].bool()
            prior_loss = (
                torch.nn.functional.cross_entropy(
                    prior_logits[regular], prior_targets[regular]
                )
                if bool(regular.any()) else prior_logits.sum() * 0.0
            )
            loss = (
                flow_loss
                + float(lambda_direction) * direction_loss
                + float(lambda_speed) * speed_loss
                + float(lambda_prior) * prior_loss
            )
            camera_local_generated_trajectories = generate_mode_trajectories(
                model, batch, 5.0, candidates
            )
        loss_sums["loss"] += float(loss) * len(prior_targets)
        loss_sums["flow_loss"] += float(flow_loss) * len(prior_targets)
        loss_sums["direction_alignment_loss"] += float(direction_loss) * len(prior_targets)
        loss_sums["speed_alignment_loss"] += float(speed_loss) * len(prior_targets)
        prior_logits_all.append(prior_logits[regular].float().cpu())
        prior_targets_all.append(prior_targets[regular].cpu())
        camera_local_target_trajectory = torch.cumsum(
            batch["camera_local_actions"] / ACTION_SCALE, dim=1
        )
        camera_local_distance = (
            camera_local_generated_trajectories[..., :2]
            - camera_local_target_trajectory[:, None, :, :2]
        ).norm(dim=-1)
        candidate_ade = camera_local_distance.mean(dim=-1)
        oracle = candidate_ade.argmin(dim=1)
        rows = torch.arange(len(oracle), device=device)
        oracle_ade = candidate_ade[rows, oracle]
        loss_sums["oracle_ade"].extend(oracle_ade.float().cpu().tolist())
        loss_sums["oracle_fde"].extend(
            camera_local_distance[rows, oracle, -1].float().cpu().tolist()
        )
        generated_features = direction_shape_features(
            camera_local_generated_trajectories
        )
        generated_features = (
            generated_features - cluster_feature_mean.to(device)
        ) / cluster_feature_std.to(device)
        generated_cluster = (
            (generated_features[:, :, None] - cluster_centers.to(device)[None, None]) ** 2
        ).sum(-1).argmin(-1)
        if bool(regular.any()):
            loss_sums["direction_cluster_accuracy"].extend(
                (generated_cluster[regular]
                 == batch["trajectory_direction_id"][regular, None])
                .float().flatten().cpu().tolist()
            )
    if not samples:
        raise ValueError("Validation loader produced no batches")
    metrics = {
        "loss": loss_sums["loss"] / samples,
        "flow_loss": loss_sums["flow_loss"] / samples,
        "direction_alignment_loss": loss_sums["direction_alignment_loss"] / samples,
        "speed_alignment_loss": loss_sums["speed_alignment_loss"] / samples,
        "oracle_ade": float(np.mean(loss_sums["oracle_ade"])),
        "oracle_fde": float(np.mean(loss_sums["oracle_fde"])),
        "direction_cluster_accuracy": float(np.mean(
            loss_sums["direction_cluster_accuracy"]
        )),
    }
    metrics.update(classification_metrics(
        torch.cat(prior_logits_all), torch.cat(prior_targets_all),
        ece_bins=ece_bins,
    ))
    metrics["batches"] = batches
    metrics["samples"] = samples
    return metrics


def train(config: dict[str, Any], *, resume: str | Path | None = None) -> Path:
    seed = int(config["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_float32_matmul_precision("high")
    device = torch.device(str(config["device"]))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("FLUX training config requests CUDA but CUDA is unavailable")
    training = config["train"]
    dataset = FluxModeDataset(cfg_path(config["dataset"], PROJECT_ROOT))
    if dataset.metadata is None:
        raise ValueError(
            "FLUX requires a versioned dataset. Rebuild it with "
            "CrowdSim/navdp/build_navdp_dataset.py."
        )
    mismatches = flux_dataset_contract_mismatches(dataset.metadata)
    if mismatches:
        raise ValueError(f"FLUX dataset contract mismatch: {mismatches}")
    train_ids, val_ids = split_group_indices(
        dataset.base.sample_group_id, dataset.sample_index,
        float(training["validation_ratio"]), seed
    )
    workers = int(training["num_workers"])
    options: dict[str, Any] = {
        "num_workers": workers,
        "pin_memory": bool(training["pin_memory"]) and device.type == "cuda",
        "persistent_workers": bool(training["persistent_workers"]) and workers > 0,
    }
    if workers:
        options["prefetch_factor"] = int(training["prefetch_factor"])
    batch_size = int(training["batch_size"])
    train_weights, train_mode_counts = mode_balanced_sample_weights(
        dataset.trajectory_mode_id, train_ids, dataset.terminal_mask
    )
    train_modes = dataset.trajectory_mode_id[
        torch.as_tensor(train_ids, dtype=torch.long)
    ]
    missing_modes = (train_mode_counts == 0).nonzero(
        as_tuple=False
    ).flatten().tolist()
    if missing_modes and not bool(training.get("allow_missing_modes", False)):
        raise ValueError(
            "Explicit-mode FLUX training requires all 15 direction×speed modes; "
            f"training split is missing mode IDs {missing_modes}."
        )
    train_sampler = WeightedRandomSampler(
        train_weights,
        num_samples=len(train_ids),
        replacement=True,
        generator=torch.Generator().manual_seed(seed),
    )
    train_subset = Subset(dataset, train_ids)
    balanced_loader = DataLoader(
        train_subset, batch_size=batch_size,
        sampler=train_sampler, drop_last=True, **options,
    )
    natural_loader = DataLoader(
        train_subset, batch_size=batch_size, shuffle=True, drop_last=True,
        generator=torch.Generator().manual_seed(seed + 1), **options,
    )
    val_loader = DataLoader(
        Subset(dataset, val_ids), batch_size=batch_size,
        shuffle=False, **options,
    )
    if not len(balanced_loader):
        raise ValueError("Training split is smaller than batch_size")
    if len(balanced_loader) != len(natural_loader):
        raise RuntimeError("Balanced and natural train loaders must align")
    preview_balanced_counts = preview_balanced_mode_counts(
        train_weights, train_modes, seed=seed
    )
    print(
        "[FLUX modes] loader_distribution "
        f"balanced_counts={preview_balanced_counts.tolist()} "
        f"balanced_fraction={mode_fractions(preview_balanced_counts)} "
        f"natural_counts={train_mode_counts.tolist()} "
        f"natural_fraction={mode_fractions(train_mode_counts)}"
    )

    model = create_mode_conditioned_policy(
        cfg_path(config["flux_root"], PROJECT_ROOT), device=str(device),
        integration_steps=int(training["flow_integration_steps"]),
        normalization_config=(cfg_path(config["normalization_config"], PROJECT_ROOT)
                              if config.get("normalization_config") else None),
    ).to(device)
    # 如果 config 中指定了 pretrained_checkpoint 则加载（fine-tune），否则随机初始化（从零训练）
    resume_path = (
        cfg_path(resume, PROJECT_ROOT) if resume is not None else None
    )
    pretrained_ckpt = config.get("pretrained_checkpoint")
    if pretrained_ckpt and resume_path is None:
        loaded = load_mode_checkpoint(
            model, cfg_path(pretrained_ckpt, PROJECT_ROOT)
        )
        print(
            f"[FLUX modes] loaded pretrained checkpoint: "
            f"{pretrained_ckpt} {loaded}"
        )
    elif resume_path is None:
        loaded = 0
        print("[FLUX official] training from scratch (no pretrained checkpoint)")
    else:
        loaded = "resume"
    trainable = configure_mode_generator_training(model)
    optimizer = torch.optim.AdamW(trainable, lr=float(training["learning_rate"]), weight_decay=float(training["weight_decay"]))
    scaler = _grad_scaler(device)
    accumulation = int(training["gradient_accumulation_steps"])
    if accumulation <= 0:
        raise ValueError("gradient_accumulation_steps must be positive")
    lambda_direction = float(config["modes"]["lambda_direction_alignment"])
    lambda_speed = float(config["modes"]["lambda_speed_alignment"])
    lambda_prior = float(config["modes"]["lambda_prior"])
    alignment_temperature = float(config["modes"]["alignment_temperature"])
    ece_bins = int(config["modes"].get("ece_bins", 15))
    if min(lambda_direction, lambda_speed, lambda_prior) < 0.0:
        raise ValueError("mode loss weights must be nonnegative")
    start_epoch = 1
    global_step = 0
    resumed_validation = None
    if resume_path is not None:
        if not resume_path.is_file():
            raise FileNotFoundError(f"Trainer checkpoint not found: {resume_path}")
        payload = torch.load(resume_path, map_location=device, weights_only=False)
        required = {"model", "optimizer", "epoch", "global_step", "config"}
        missing = sorted(required.difference(payload))
        if missing:
            raise ValueError(
                f"Resume checkpoint is not a FLUX trainer state; missing {missing}"
            )
        model.load_state_dict(payload["model"], strict=True)
        optimizer.load_state_dict(payload["optimizer"])
        if "scaler" in payload:
            scaler.load_state_dict(payload["scaler"])
        start_epoch = int(payload["epoch"]) + 1
        global_step = int(payload["global_step"])
        resumed_validation = payload.get("validation")
        run_dir = resume_path.parent.parent
        if start_epoch > int(training["epochs"]):
            raise ValueError(
                f"Checkpoint epoch {start_epoch - 1} already reaches configured "
                f"epochs={training['epochs']}"
            )
        print(
            f"[FLUX resume] checkpoint={resume_path} run={run_dir} "
            f"next_epoch={start_epoch} global_step={global_step}",
            flush=True,
        )
    else:
        run_dir = cfg_path(config["output_dir"], PROJECT_ROOT) / datetime.now().strftime("%Y%m%d_%H%M%S")
        (run_dir / "checkpoints").mkdir(parents=True, exist_ok=False)
        (run_dir / "mode_schema.json").write_text(json.dumps({
            "schema": "direction5_speed3_gt_factorized_v1",
            "direction_count": DIRECTION_COUNT,
            "speed_count": SPEED_COUNT,
            "joint_mode_count": MODE_COUNT,
        }, indent=2), encoding="utf-8")
    wandb_run = None
    wandb_config = config["wandb"]
    if bool(wandb_config["enabled"]):
        try:
            import wandb
        except ImportError as error:
            raise RuntimeError(
                "W&B logging is enabled but wandb is not installed"
            ) from error
        init_kwargs: dict[str, Any] = {
            "project": str(wandb_config["project"]),
            "name": wandb_config["name"] or f"flux_train_{run_dir.name}",
            "dir": str(run_dir),
            "config": config,
            "job_type": "train",
            "tags": list(wandb_config["tags"]),
        }
        if wandb_config["entity"]:
            init_kwargs["entity"] = str(wandb_config["entity"])
        wandb_run = wandb.init(**init_kwargs)
        wandb_run.define_metric("epoch")
        wandb_run.define_metric("train/*", step_metric="epoch")
        wandb_run.define_metric("validation/*", step_metric="epoch")
    print(
        f"[FLUX modes] run={run_dir} loaded={loaded} "
        f"train={len(train_ids):,} val={len(val_ids):,} "
        f"train_modes={train_mode_counts.tolist()}"
    )

    best_metric_name = str(training["best_metric"]).lower()
    supported_best_metrics = {"loss", "oracle_ade", "oracle_fde"}
    if best_metric_name not in supported_best_metrics:
        raise ValueError(
            f"train.best_metric must be one of {sorted(supported_best_metrics)}, "
            f"got {training['best_metric']!r}"
        )
    best_metric_value = float("inf")
    best_epoch = 0
    best_state_path = run_dir / "checkpoints" / "flux_best_trainer.pt"
    if resume_path is not None and best_state_path.is_file():
        best_payload = torch.load(
            best_state_path, map_location="cpu", weights_only=False
        )
        best_validation = best_payload.get("validation", {})
        if best_metric_name in best_validation:
            best_metric_value = float(best_validation[best_metric_name])
            best_epoch = int(best_payload.get("epoch", 0))
    elif resumed_validation and best_metric_name in resumed_validation:
        best_metric_value = float(resumed_validation[best_metric_name])
        best_epoch = start_epoch - 1
    for epoch in range(start_epoch, int(training["epochs"]) + 1):
        model.train()
        keep_frozen_modules_in_eval(model)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        optimizer.zero_grad(set_to_none=True)
        totals = {
            "loss": torch.zeros((), device=device),
            "flow_loss": torch.zeros((), device=device),
            "direction_alignment_loss": torch.zeros((), device=device),
            "speed_alignment_loss": torch.zeros((), device=device),
            "prior_loss": torch.zeros((), device=device),
        }
        balanced_seen = torch.zeros(MODE_COUNT, dtype=torch.long)
        natural_seen = torch.zeros(MODE_COUNT, dtype=torch.long)
        paired_batches = zip(balanced_loader, natural_loader)
        for number, (balanced_batch, natural_batch) in enumerate(
            paired_batches, 1
        ):
            balanced_seen += torch.bincount(
                balanced_batch["trajectory_mode_id"], minlength=MODE_COUNT
            )
            natural_seen += torch.bincount(
                natural_batch["trajectory_mode_id"], minlength=MODE_COUNT
            )
            balanced_batch = _move_targets(balanced_batch, device)
            natural_batch = _move_targets(natural_batch, device)
            with _autocast(device):
                # Encode the natural batch before retaining the substantially
                # larger generator graph.  The losses are additive, so this
                # ordering is mathematically identical while avoiding overlap
                # between DINO attention temporaries and decoder activations.
                prior_loss = mode_prior_loss(model, natural_batch, 5.0)
                flow_loss, direction_loss, speed_loss = mode_generator_losses(
                    model, balanced_batch, 5.0,
                    alignment_temperature=alignment_temperature,
                )
                loss = (
                    flow_loss
                    + lambda_direction * direction_loss
                    + lambda_speed * speed_loss
                    + lambda_prior * prior_loss
                )
            scaler.scale(loss / accumulation).backward()
            if number % accumulation == 0 or number == len(balanced_loader):
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(trainable, float(training["gradient_clip"]))
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
            totals["loss"] += loss.detach()
            totals["flow_loss"] += flow_loss.detach()
            totals["direction_alignment_loss"] += direction_loss.detach()
            totals["speed_alignment_loss"] += speed_loss.detach()
            totals["prior_loss"] += prior_loss.detach()
            log_every = int(training.get("log_every_batches", 100))
            if log_every > 0 and (
                number % log_every == 0 or number == len(balanced_loader)
            ):
                peak_gib = (
                    torch.cuda.max_memory_allocated(device) / (1024 ** 3)
                    if device.type == "cuda" else 0.0
                )
                print(
                    f"[FLUX] epoch={epoch:02d}/{training['epochs']} "
                    f"batch={number}/{len(balanced_loader)} "
                    f"loss={float(totals['loss']) / number:.6f} "
                    f"flow={float(totals['flow_loss']) / number:.6f} "
                    f"dir_align={float(totals['direction_alignment_loss']) / number:.6f} "
                    f"speed_align={float(totals['speed_alignment_loss']) / number:.6f} "
                    f"prior={float(totals['prior_loss']) / number:.6f} "
                    f"peak_cuda={peak_gib:.2f}GiB",
                    flush=True,
                )
        train_metrics = {
            key: float(value) / len(balanced_loader)
            for key, value in totals.items()
        }
        balanced_fraction = mode_fractions(balanced_seen)
        natural_fraction = mode_fractions(natural_seen)
        metrics = validate(
            model, val_loader, device,
            candidates=int(training["validation_candidates"]),
            max_batches=int(training["validation_batches"]),
            lambda_direction=lambda_direction,
            lambda_speed=lambda_speed,
            lambda_prior=lambda_prior,
            alignment_temperature=alignment_temperature,
            ece_bins=ece_bins,
            cluster_feature_mean=dataset.cluster_feature_mean,
            cluster_feature_std=dataset.cluster_feature_std,
            cluster_centers=dataset.cluster_centers,
        )
        print(
            f"[FLUX] epoch={epoch:02d}/{training['epochs']} "
            f"train={train_metrics['loss']:.6f} "
            f"flow={train_metrics['flow_loss']:.6f} "
            f"dir_align={train_metrics['direction_alignment_loss']:.6f} "
            f"speed_align={train_metrics['speed_alignment_loss']:.6f} "
            f"prior={train_metrics['prior_loss']:.6f} "
            f"val={metrics['loss']:.6f} "
            f"oracle_ADE={metrics['oracle_ade']:.4f}m "
            f"oracle_FDE={metrics['oracle_fde']:.4f}m "
            f"cluster_acc={metrics['direction_cluster_accuracy']:.3f} "
            f"prior_top1={metrics['prior_top1_accuracy']:.3f} "
            f"prior_top2={metrics['prior_top2_accuracy']:.3f} "
            f"prior_bal_acc={metrics['prior_balanced_accuracy']:.3f} "
            f"prior_macro_f1={metrics['prior_macro_f1']:.3f} "
            f"direction_top1={metrics['prior_direction_accuracy']:.3f} "
            f"speed_top1={metrics['prior_speed_accuracy']:.3f} "
            f"direction_bal_acc={metrics['prior_direction_balanced_accuracy']:.3f} "
            f"speed_bal_acc={metrics['prior_speed_balanced_accuracy']:.3f} "
            f"samples={metrics['samples']}"
        )
        print(
            "[FLUX modes] epoch_loader_distribution "
            f"balanced={balanced_fraction} natural={natural_fraction}"
        )
        print(
            "[FLUX prior] "
            f"nll={metrics['prior_nll']:.6f} "
            f"top1={metrics['prior_top1_accuracy']:.4f} "
            f"top2={metrics['prior_top2_accuracy']:.4f} "
            f"balanced_acc={metrics['prior_balanced_accuracy']:.4f} "
            f"macro_f1={metrics['prior_macro_f1']:.4f} "
            f"brier={metrics['prior_brier_score']:.6f} "
            f"ece={metrics['prior_ece']:.6f} "
            f"entropy={metrics['prior_mean_entropy']:.6f} "
            f"recall={metrics['prior_recall_per_mode']} "
            f"gt={metrics['prior_gt_distribution']} "
            f"pred={metrics['prior_predicted_distribution']} "
            f"confusion={metrics['prior_confusion_matrix']}"
        )
        train_loss = train_metrics["loss"]
        if wandb_run is not None:
            wandb_metrics = {
                "epoch": epoch,
                "global_step": global_step,
                "train/loss": train_loss,
                "train/flow_loss_balanced": train_metrics["flow_loss"],
                "train/direction_alignment_loss_balanced": train_metrics[
                    "direction_alignment_loss"
                ],
                "train/speed_alignment_loss_balanced": train_metrics[
                    "speed_alignment_loss"
                ],
                "train/prior_loss_natural": train_metrics["prior_loss"],
                "train/learning_rate": float(optimizer.param_groups[0]["lr"]),
                "validation/loss": metrics["loss"],
                "validation/flow_loss": metrics["flow_loss"],
                "validation/direction_alignment_loss": metrics[
                    "direction_alignment_loss"
                ],
                "validation/speed_alignment_loss": metrics[
                    "speed_alignment_loss"
                ],
                "validation/prior_nll": metrics["prior_nll"],
                "validation/prior_top1_accuracy": metrics[
                    "prior_top1_accuracy"
                ],
                "validation/prior_top2_accuracy": metrics[
                    "prior_top2_accuracy"
                ],
                "validation/prior_balanced_accuracy": metrics[
                    "prior_balanced_accuracy"
                ],
                "validation/prior_macro_f1": metrics["prior_macro_f1"],
                "validation/prior_direction_accuracy": metrics["prior_direction_accuracy"],
                "validation/prior_speed_accuracy": metrics["prior_speed_accuracy"],
                "validation/prior_direction_balanced_accuracy": metrics["prior_direction_balanced_accuracy"],
                "validation/prior_speed_balanced_accuracy": metrics["prior_speed_balanced_accuracy"],
                "validation/prior_brier_score": metrics[
                    "prior_brier_score"
                ],
                "validation/prior_ece": metrics["prior_ece"],
                "validation/prior_mean_entropy": metrics[
                    "prior_mean_entropy"
                ],
                "validation/oracle_ADE_m": metrics["oracle_ade"],
                "validation/oracle_FDE_m": metrics["oracle_fde"],
                "validation/direction_cluster_accuracy": metrics[
                    "direction_cluster_accuracy"
                ],
                "validation/batches": metrics["batches"],
                "validation/samples": metrics["samples"],
            }
            for mode in range(MODE_COUNT):
                wandb_metrics[f"train/balanced_mode_fraction_{mode}"] = (
                    balanced_fraction[mode]
                )
                wandb_metrics[f"train/natural_mode_fraction_{mode}"] = (
                    natural_fraction[mode]
                )
                wandb_metrics[f"validation/prior_recall_mode_{mode}"] = (
                    metrics["prior_recall_per_mode"][mode]
                )
                wandb_metrics[f"validation/prior_gt_fraction_mode_{mode}"] = (
                    metrics["prior_gt_distribution"][mode]
                )
                wandb_metrics[
                    f"validation/prior_predicted_fraction_mode_{mode}"
                ] = metrics["prior_predicted_distribution"][mode]
                for predicted in range(MODE_COUNT):
                    wandb_metrics[
                        f"validation/confusion_true_{mode}_pred_{predicted}"
                    ] = metrics["prior_confusion_matrix"][mode][predicted]
            wandb_metrics["validation/prior_confusion_matrix_table"] = (
                wandb.Table(
                    columns=["true_mode", "predicted_mode", "count"],
                    data=[
                        [true_mode, predicted_mode,
                         metrics["prior_confusion_matrix"][true_mode][predicted_mode]]
                        for true_mode in range(MODE_COUNT)
                        for predicted_mode in range(MODE_COUNT)
                    ],
                )
            )
            wandb_run.log(wandb_metrics, step=epoch)
        # Keep official-compatible raw weights separate from trainer state.
        checkpoint = model.state_dict()
        trainer_state = {
            "model": checkpoint,
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "epoch": epoch,
            "global_step": global_step,
            "config": config,
            "validation": metrics,
        }
        if metrics[best_metric_name] < best_metric_value:
            best_metric_value = metrics[best_metric_name]
            best_epoch = epoch
            torch.save(checkpoint, run_dir / "checkpoints" / "flux_best.pt")
            torch.save(
                trainer_state,
                run_dir / "checkpoints" / "flux_best_trainer.pt",
            )
        if epoch % int(training["save_every"]) == 0 or epoch == int(training["epochs"]):
            path = run_dir / "checkpoints" / f"flux_epoch{epoch:04d}.pt"
            torch.save(checkpoint, path)
            torch.save(
                trainer_state,
                run_dir / "checkpoints" / f"flux_epoch{epoch:04d}_trainer.pt",
            )
            latest = run_dir / "checkpoints" / "flux_latest.pt"
            temporary = latest.with_suffix(".tmp")
            if temporary.exists() or temporary.is_symlink():
                temporary.unlink()
            temporary.symlink_to(path.name)
            os.replace(temporary, latest)
    if wandb_run is not None:
        wandb_run.summary["final_epoch"] = int(training["epochs"])
        wandb_run.summary["final_global_step"] = global_step
        wandb_run.summary["best_metric"] = best_metric_name
        wandb_run.summary["best_metric_value"] = best_metric_value
        wandb_run.summary["best_validation_epoch"] = best_epoch
        wandb_run.summary["best_checkpoint"] = str(
            run_dir / "checkpoints" / "flux_best.pt"
        )
        wandb_run.finish()
    return run_dir


if __name__ == "__main__":
    args = parse_args()
    config = load_config(cfg_path(args.config, PROJECT_ROOT))
    if args.dataset is not None:
        config["dataset"] = args.dataset
    if args.pretrained_checkpoint is not None:
        config["pretrained_checkpoint"] = args.pretrained_checkpoint
    if args.no_pretrained:
        config["pretrained_checkpoint"] = None
    if args.output_dir is not None:
        config["output_dir"] = args.output_dir
    if args.epochs is not None:
        if args.epochs < 1:
            raise ValueError("--epochs must be positive")
        config.setdefault("train", {})["epochs"] = args.epochs
    if args.batch_size is not None:
        config.setdefault("train", {})["batch_size"] = args.batch_size
    if args.gradient_accumulation_steps is not None:
        config.setdefault("train", {})["gradient_accumulation_steps"] = (
            args.gradient_accumulation_steps
        )
    if args.allow_missing_modes:
        config.setdefault("train", {})["allow_missing_modes"] = True
    if args.disable_wandb:
        config["wandb"]["enabled"] = False
    train(config, resume=args.resume)
