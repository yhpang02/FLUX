"""Offline-observation GRPO fine-tuning for the CrowdSim FLUX generator.

The environment observations come from a v2 FLUX preference payload.  The
current policy still samples fresh stochastic action groups on-policy; a
frozen goal-conditioned reward model scores those groups without running the
CrowdSim simulator.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from datetime import datetime
import json
import os
from pathlib import Path
import random
import sys
from typing import Any, Iterator

import numpy as np
import torch
import torch.nn as nn


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from CrowdSim.flux.models.official_policy import (  # noqa: E402
    create_policy,
    load_strict,
)
from CrowdSim.flux.rewards.composite_reward import (  # noqa: E402
    camera_local_actions_to_trajectories,
    resolve_composite_reward_config,
)
from CrowdSim.flux.rewards.grpo_reward import (  # noqa: E402
    FluxCombinedReward,
)
from CrowdSim.flux.rewards.grpo_motion_constraint import (  # noqa: E402
    frozen_sft_motion_constraint,
    sample_policy_and_reference_groups,
)
from CrowdSim.flux.rewards.teacher_reward import teacher_state_from_payload  # noqa: E402
from CrowdSim.flux.training.sde_policy import (  # noqa: E402
    configure_flux_grpo_training,
    flux_grpo_loss,
    freeze_flux_reference,
    group_relative_advantages,
    grpo_module_provenance,
    sample_flux_sde_group,
)
from CrowdSim.fluxpref import validate_v2_preference_payload  # noqa: E402
from CrowdSim.fluxpref.labeling import (  # noqa: E402
    TEACHER_SCHEMA,
    validate_pedestrian_teacher_payload,
)
from CrowdSim.fluxpref.reward_model import (  # noqa: E402
    load_goal_conditioned_reward_model,
    validate_reward_checkpoint,
)
from CrowdSim.utils.config_loader import cfg_path, load_config  # noqa: E402


GRPO_CHECKPOINT_SCHEMA = "crowdsim_flux_offline_observation_grpo_v4_teacher_reward"
DEFAULT_CONFIG = "CrowdSim/config/train/flux_offline_grpo.yaml"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument(
        "--resume",
        default=None,
        help="trainer checkpoint to resume; overrides train.resume",
    )
    parser.add_argument("--dataset", default=None)
    parser.add_argument("--generator-checkpoint", default=None)
    parser.add_argument("--reward-checkpoint", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--max-observations", type=int, default=None)
    parser.add_argument("--wandb-name", default=None)
    return parser.parse_args()


def _apply_cli_overrides(config: dict[str, Any], args: argparse.Namespace) -> None:
    for argument, key in (
        (args.dataset, "dataset"),
        (args.generator_checkpoint, "generator_checkpoint"),
        (args.reward_checkpoint, "reward_checkpoint"),
    ):
        if argument is not None:
            config[key] = argument
    for argument, key in (
        (args.output_dir, "output_dir"),
        (args.epochs, "epochs"),
        (args.max_observations, "max_observations"),
    ):
        if argument is not None:
            config["train"][key] = argument
    if args.wandb_name is not None:
        config.setdefault("wandb", {})["name"] = args.wandb_name


def _autocast(device: torch.device):
    if device.type != "cuda":
        return nullcontext()
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.autocast(device_type="cuda", dtype=dtype)


def _batches(
    observation_ids: list[int],
    batch_size: int,
    *,
    shuffle: bool,
    seed: int,
) -> Iterator[list[int]]:
    values = list(observation_ids)
    if shuffle:
        random.Random(seed).shuffle(values)
    for start in range(0, len(values), int(batch_size)):
        yield values[start : start + int(batch_size)]


def split_observation_ids(
    observation_count: int,
    *,
    validation_ratio: float,
    seed: int,
    max_observations: int = 0,
) -> tuple[list[int], list[int]]:
    """Make a deterministic observation-level train/validation split."""
    if int(observation_count) < 2:
        raise ValueError("GRPO requires at least two offline observations")
    if not 0.0 < float(validation_ratio) < 1.0:
        raise ValueError("validation_ratio must be in (0,1)")
    ids = list(range(int(observation_count)))
    random.Random(int(seed)).shuffle(ids)
    if int(max_observations) > 0:
        ids = ids[: int(max_observations)]
    if len(ids) < 2:
        raise ValueError("max_observations leaves fewer than two observations")
    validation_count = min(
        len(ids) - 1,
        max(1, round(len(ids) * float(validation_ratio))),
    )
    return ids[validation_count:], ids[:validation_count]


def _camera_sensor_arrays(payload: dict, observation_ids: list[int]):
    index = torch.as_tensor(observation_ids, dtype=torch.long)
    camera_images = payload["camera_rgb_history"][index].float().div(255).numpy()
    camera_depths = payload["camera_depth"][index].float().numpy()
    return camera_images, camera_depths


@torch.no_grad()
def build_rgbd_embedding_caches(
    policy,
    reward_model,
    payload: dict,
    observation_ids: list[int],
    *,
    batch_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Cache the two independently frozen RGBD encoders in fp16 CPU memory."""
    generator_cache = None
    reward_cache = None
    total = len(observation_ids)
    for number, ids in enumerate(
        _batches(observation_ids, batch_size, shuffle=False, seed=0), 1
    ):
        camera_images, camera_depths = _camera_sensor_arrays(payload, ids)
        with _autocast(device):
            generator_embedding = policy.rgbd_encoder(camera_images, camera_depths)
            reward_embedding = (
                None if reward_model is None else
                reward_model.encode_camera_observation(camera_images, camera_depths)
            )
        generator_embedding = generator_embedding.detach().float().cpu().half()
        if reward_embedding is not None:
            reward_embedding = reward_embedding.detach().float().cpu().half()
        if generator_cache is None:
            observations = len(payload["camera_rgb_history"])
            generator_cache = torch.empty(
                (observations, *generator_embedding.shape[1:]), dtype=torch.float16
            )
            if reward_embedding is not None:
                reward_cache = torch.empty(
                    (observations, *reward_embedding.shape[1:]), dtype=torch.float16
                )
        index = torch.as_tensor(ids, dtype=torch.long)
        generator_cache[index] = generator_embedding
        if reward_cache is not None:
            reward_cache[index] = reward_embedding
        completed = min(number * int(batch_size), total)
        if number == 1 or completed == total or number % 100 == 0:
            print(f"[FLUX GRPO] cached RGBD {completed:,}/{total:,}")
    if generator_cache is None:
        raise ValueError("Cannot cache an empty observation set")
    return generator_cache, reward_cache


@torch.no_grad()
def _batch_embeddings(
    policy,
    reward_model,
    payload: dict,
    observation_ids: list[int],
    *,
    generator_cache: torch.Tensor | None,
    reward_cache: torch.Tensor | None,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    index = torch.as_tensor(observation_ids, dtype=torch.long)
    if generator_cache is not None:
        return (
            generator_cache[index].to(
                device=device,
                dtype=torch.float32,
                non_blocking=device.type == "cuda",
            ),
            None if reward_cache is None else reward_cache[index].to(
                device=device,
                dtype=torch.float32,
                non_blocking=device.type == "cuda",
            ),
        )
    camera_images, camera_depths = _camera_sensor_arrays(payload, observation_ids)
    with _autocast(device):
        return (
            policy.rgbd_encoder(camera_images, camera_depths).detach(),
            None if reward_model is None else reward_model.encode_camera_observation(
                camera_images, camera_depths
            ).detach(),
        )


def _validate_training_config(config: dict[str, Any]) -> None:
    required = (
        "dataset",
        "generator_checkpoint",
        "flux_root",
        "device",
        "train",
    )
    missing = [key for key in required if key not in config]
    if missing:
        raise ValueError(f"FLUX GRPO config is missing fields: {missing}")
    reward_source = str(config.get("reward_source", "script_teacher"))
    if reward_source not in {"script_teacher", "reward_model"}:
        raise ValueError("reward_source must be script_teacher or reward_model")
    if reward_source == "reward_model" and not config.get("reward_checkpoint"):
        raise ValueError("reward_model source requires reward_checkpoint")
    training = config["train"]
    training["reward_source"] = str(
        config.get("reward_source", "script_teacher")
    )
    positive_ints = (
        "epochs",
        "observation_batch_size",
        "group_size",
        "flow_steps",
        "inner_epochs",
        "minibatch_size",
        "embedding_batch_size",
        "save_every",
    )
    for key in positive_ints:
        if int(training[key]) <= 0:
            raise ValueError(f"train.{key} must be positive")
    if int(training["group_size"]) < 2:
        raise ValueError("train.group_size must be at least two")
    positive_values = (
        "sde_noise_level",
        "learning_rate",
        "clip_range",
        "adv_clip_max",
        "gradient_clip",
    )
    for key in positive_values:
        if float(training[key]) <= 0.0:
            raise ValueError(f"train.{key} must be positive")
    if float(training["kl_beta"]) < 0.0:
        raise ValueError("train.kl_beta cannot be negative")
    if float(training["weight_decay"]) < 0.0:
        raise ValueError("train.weight_decay cannot be negative")
    resolve_composite_reward_config(training.get("reward_shaping"))
    guard = training.get("checkpoint_guard")
    if not isinstance(guard, dict):
        raise ValueError("train.checkpoint_guard must be a mapping")
    if not 0.0 <= float(guard["max_short_fraction"]) <= 1.0:
        raise ValueError("train.checkpoint_guard.max_short_fraction must be in [0,1]")
    for key in (
        "min_displacement_ratio", "max_goal_distance_ratio",
        "min_endpoint_spread_ratio",
    ):
        if float(guard[key]) <= 0.0:
            raise ValueError(f"train.checkpoint_guard.{key} must be positive")


def _atomic_torch_save(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def _rng_state() -> dict[str, Any]:
    return {
        "python_rng_state": random.getstate(),
        "numpy_rng_state": np.random.get_state(),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state_all": (
            torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        ),
    }


def _restore_rng_state(payload: dict[str, Any]) -> None:
    if "python_rng_state" in payload:
        random.setstate(payload["python_rng_state"])
    if "numpy_rng_state" in payload:
        np.random.set_state(payload["numpy_rng_state"])
    if "torch_rng_state" in payload:
        torch.set_rng_state(payload["torch_rng_state"].cpu())
    cuda_state = payload.get("cuda_rng_state_all")
    if torch.cuda.is_available() and cuda_state is not None:
        torch.cuda.set_rng_state_all(cuda_state)


def _wandb_init_kwargs(
    wandb_config: dict[str, Any],
    config: dict[str, Any],
    run_dir: Path,
    wandb_run_id: str | None,
) -> dict[str, Any]:
    """Build W&B arguments, reconnecting resumed trainer checkpoints."""
    kwargs: dict[str, Any] = {
        "project": str(wandb_config.get("project", "crowdsim-flux-grpo")),
        "entity": wandb_config.get("entity"),
        "name": wandb_config.get("name") or f"flux_offline_grpo_{run_dir.name}",
        "dir": str(run_dir),
        "config": config,
        "job_type": "train",
        "tags": list(wandb_config.get("tags", ["flux", "offline-grpo"])),
    }
    if wandb_config.get("group"):
        kwargs["group"] = str(wandb_config["group"])
    if wandb_run_id:
        kwargs["id"] = wandb_run_id
        kwargs["resume"] = "must"
    return kwargs


def _checkpoint_payload(
    model,
    optimizer,
    *,
    epoch: int,
    global_step: int,
    config: dict[str, Any],
    metrics: dict[str, float],
    baseline_metrics: dict[str, float],
    train_ids: list[int],
    validation_ids: list[int],
    run_dir: Path,
    wandb_run_id: str | None,
) -> dict[str, Any]:
    training = config["train"]
    return {
        "schema": GRPO_CHECKPOINT_SCHEMA,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "epoch": int(epoch),
        "global_step": int(global_step),
        "config": config,
        "metrics": metrics,
        "baseline_metrics": baseline_metrics,
        "train_observation_ids": train_ids,
        "validation_observation_ids": validation_ids,
        "generator_checkpoint": str(
            cfg_path(config["generator_checkpoint"], PROJECT_ROOT)
        ),
        "reward_source": str(config.get("reward_source", "script_teacher")),
        "reward_checkpoint": (
            None if not config.get("reward_checkpoint") else
            str(cfg_path(config["reward_checkpoint"], PROJECT_ROOT))
        ),
        "teacher_schema": TEACHER_SCHEMA,
        "wandb_run_id": wandb_run_id,
        "module_provenance": grpo_module_provenance(
            model, decoder_last_n=int(training["decoder_last_n"])
        ),
        "run_dir": str(run_dir),
        **_rng_state(),
    }


def _accumulate(
    accumulator: dict[str, float],
    values: dict[str, float],
) -> None:
    for key, value in values.items():
        accumulator[key] = accumulator.get(key, 0.0) + float(value)


_SHAPED_METRIC_TENSORS = {
    "reward": "composite_reward",
    "raw_reward": "raw_reward",
    "preference_reward": "preference_reward",
    "goal_reward": "goal_reward",
    "goal_progress_m": "goal_progress_m",
    "goal_distance_m": "goal_distance_m",
    "final_displacement_m": "final_displacement_m",
    "stop_penalty": "stop_penalty",
    "smoothness_penalty": "smoothness_penalty",
}
_SELECTED_METRIC_NAMES = {
    "reward": "selected_reward_mean",
    "raw_reward": "selected_raw_reward_mean",
    "preference_reward": "selected_preference_reward_mean",
    "goal_reward": "selected_goal_reward_mean",
    "goal_progress_m": "selected_goal_progress_m",
    "goal_distance_m": "selected_goal_distance_m",
    "final_displacement_m": "selected_final_displacement_m",
    "stop_penalty": "selected_stop_penalty_mean",
    "smoothness_penalty": "selected_smoothness_penalty_mean",
}


def _candidate_endpoint_spread(
    policy, camera_local_candidate_actions: torch.Tensor
) -> torch.Tensor:
    trajectories = camera_local_actions_to_trajectories(
        policy, camera_local_candidate_actions
    )
    endpoints = trajectories[:, :, -1, :2].float()
    return (endpoints - endpoints.mean(dim=1, keepdim=True)).norm(dim=2).mean(dim=1)


def _accumulate_shaped_metrics(
    accumulator: dict[str, float],
    shaped: dict[str, torch.Tensor],
    selected_indices: torch.Tensor,
) -> None:
    rows = torch.arange(len(selected_indices), device=selected_indices.device)
    for metric, tensor_name in _SHAPED_METRIC_TENSORS.items():
        values = shaped[tensor_name].float()
        accumulator[f"{metric}_sum"] = accumulator.get(
            f"{metric}_sum", 0.0
        ) + float(values.sum().cpu())
        accumulator[f"selected_{metric}_sum"] = accumulator.get(
            f"selected_{metric}_sum", 0.0
        ) + float(values[rows, selected_indices].sum().cpu())
    for metric, selected_metric, tensor_name in (
        ("short_candidate_fraction", "selected_short_fraction", "short_mask"),
    ):
        values = shaped[tensor_name].float()
        accumulator[f"{metric}_sum"] = accumulator.get(
            f"{metric}_sum", 0.0
        ) + float(values.sum().cpu())
        accumulator[f"{selected_metric}_sum"] = accumulator.get(
            f"{selected_metric}_sum", 0.0
        ) + float(values[rows, selected_indices].sum().cpu())


def _finalize_shaped_metrics(
    accumulator: dict[str, float],
    *,
    observations: int,
    candidates: int,
) -> dict[str, float]:
    metrics: dict[str, float] = {}
    for metric in _SHAPED_METRIC_TENSORS:
        metrics[f"{metric}_mean"] = accumulator[f"{metric}_sum"] / candidates
        metrics[_SELECTED_METRIC_NAMES[metric]] = (
            accumulator[f"selected_{metric}_sum"] / observations
        )
    for metric, selected_metric in (
        ("short_candidate_fraction", "selected_short_fraction"),
    ):
        metrics[metric] = accumulator[f"{metric}_sum"] / candidates
        metrics[selected_metric] = (
            accumulator[f"{selected_metric}_sum"] / observations
        )
    return metrics


def checkpoint_behavior_is_eligible(
    metrics: dict[str, float],
    baseline_metrics: dict[str, float],
    guard: dict[str, Any],
) -> bool:
    """Require navigation behavior to remain close to the SFT baseline."""
    return (
        float(metrics["selected_short_fraction"])
        <= float(guard["max_short_fraction"])
        and float(metrics["selected_final_displacement_m"])
        >= float(baseline_metrics["selected_final_displacement_m"])
        * float(guard["min_displacement_ratio"])
        and float(metrics["selected_goal_distance_m"])
        <= float(baseline_metrics["selected_goal_distance_m"])
        * float(guard["max_goal_distance_ratio"])
        and float(metrics["candidate_endpoint_spread_m"])
        >= float(baseline_metrics["candidate_endpoint_spread_m"])
        * float(guard["min_endpoint_spread_ratio"])
    )


@torch.no_grad()
def evaluate_policy(
    policy,
    reward_model,
    combined_reward,
    payload: dict,
    observation_ids: list[int],
    *,
    generator_cache: torch.Tensor | None,
    reward_cache: torch.Tensor | None,
    device: torch.device,
    training: dict[str, Any],
    seed: int,
) -> dict[str, float]:
    """Evaluate fresh policy samples on held-out offline observations."""
    policy.eval()
    if reward_model is not None:
        reward_model.eval()
    reward_source = str(training.get("reward_source", "reward_model"))
    batch_size = int(training["observation_batch_size"])
    maximum_batches = int(training.get("max_validation_batches", 0))
    devices = []
    if device.type == "cuda":
        devices = [device.index if device.index is not None else torch.cuda.current_device()]

    totals: dict[str, float] = {}
    observations = 0
    groups = 0
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(int(seed))
        if device.type == "cuda":
            torch.cuda.manual_seed_all(int(seed))
        for number, ids in enumerate(
            _batches(observation_ids, batch_size, shuffle=False, seed=0)
        ):
            if maximum_batches and number >= maximum_batches:
                break
            index = torch.as_tensor(ids, dtype=torch.long)
            generator_embedding, reward_embedding = _batch_embeddings(
                policy,
                reward_model,
                payload,
                ids,
                generator_cache=generator_cache,
                reward_cache=reward_cache,
                device=device,
            )
            camera_point_goal = payload["camera_point_goal"][index].to(
                device=device, dtype=torch.float32
            )
            with _autocast(device):
                rollout = sample_flux_sde_group(
                    policy,
                    generator_embedding,
                    camera_point_goal,
                    group_size=int(training["group_size"]),
                    flow_steps=int(training["flow_steps"]),
                    noise_level=float(training["sde_noise_level"]),
                )
                teacher_state = (
                    teacher_state_from_payload(payload, ids, device=device)
                    if reward_source == "script_teacher" else None
                )
            camera_local_candidate_actions = rollout[
                "camera_local_candidate_actions"
            ].float()
            shaped = combined_reward.score(
                policy,
                camera_point_goal,
                camera_local_candidate_actions,
                teacher_state=teacher_state,
                reward_embedding=reward_embedding,
            )
            rewards = shaped["composite_reward"]
            best = rewards.argmax(dim=1)
            batch_observations = len(ids)
            observations += batch_observations
            groups += batch_observations * rewards.shape[1]
            _accumulate_shaped_metrics(totals, shaped, best)
            totals["reward_std_mean"] = totals.get(
                "reward_std_mean", 0.0
            ) + float(
                rewards.std(dim=1, unbiased=False).sum().cpu()
            )
            totals["action_abs_mean"] = totals.get("action_abs_mean", 0.0) + float(
                camera_local_candidate_actions.abs().sum().cpu()
            )
            totals["endpoint_spread_sum"] = totals.get(
                "endpoint_spread_sum", 0.0
            ) + float(
                _candidate_endpoint_spread(
                    policy, camera_local_candidate_actions
                ).sum().cpu()
            )

    if observations == 0 or groups == 0:
        raise ValueError("Validation produced no observations")
    action_elements = groups * int(policy.predict_size) * 3
    metrics = {
        "observations": float(observations),
        "reward_std_mean": totals["reward_std_mean"] / observations,
        "action_abs_mean": totals["action_abs_mean"] / action_elements,
        "candidate_endpoint_spread_m": (
            totals["endpoint_spread_sum"] / observations
        ),
    }
    metrics.update(
        _finalize_shaped_metrics(
            totals, observations=observations, candidates=groups
        )
    )
    return metrics


def _train_epoch(
    policy,
    reference_policy,
    reward_model,
    combined_reward,
    optimizer,
    scaler,
    payload: dict,
    train_ids: list[int],
    *,
    generator_cache: torch.Tensor | None,
    reward_cache: torch.Tensor | None,
    device: torch.device,
    training: dict[str, Any],
    epoch: int,
    seed: int,
    trainable: list[torch.nn.Parameter],
    progress_callback=None,
    progress_global_step: int = 0,
) -> tuple[dict[str, float], int]:
    policy.eval()
    reference_policy.eval()
    if reward_model is not None:
        reward_model.eval()
    reward_source = str(training.get("reward_source", "reward_model"))
    flow_steps = int(training["flow_steps"])
    group_size = int(training["group_size"])
    observation_batch_size = int(training["observation_batch_size"])
    minibatch_size = int(training["minibatch_size"])
    inner_epochs = int(training["inner_epochs"])
    stats_sum: dict[str, float] = {}
    loss_calls = 0
    optimizer_updates = 0
    observation_count = 0
    candidate_count = 0
    zero_std_groups = 0

    log_every_batches = int(training.get("wandb_log_every_batches", 25))
    batches = _batches(
        train_ids, observation_batch_size, shuffle=True, seed=seed + epoch
    )
    for batch_index, ids in enumerate(batches, 1):
        index = torch.as_tensor(ids, dtype=torch.long)
        generator_embedding, reward_embedding = _batch_embeddings(
            policy,
            reward_model,
            payload,
            ids,
            generator_cache=generator_cache,
            reward_cache=reward_cache,
            device=device,
        )
        camera_point_goal = payload["camera_point_goal"][index].to(
            device=device, dtype=torch.float32
        )
        with _autocast(device):
            rollout, reference_actions = sample_policy_and_reference_groups(
                policy, reference_policy,
                generator_embedding,
                camera_point_goal,
                group_size=group_size,
                flow_steps=flow_steps,
                noise_level=float(training["sde_noise_level"]),
            )
            with torch.no_grad():
                teacher_state = (
                    teacher_state_from_payload(payload, ids, device=device)
                    if reward_source == "script_teacher" else None
                )
        shaped = combined_reward.score(
            policy,
            camera_point_goal,
            rollout["camera_local_candidate_actions"],
            teacher_state=teacher_state,
            reward_embedding=reward_embedding,
        )
        motion = frozen_sft_motion_constraint(
            policy,
            rollout["camera_local_candidate_actions"],
            reference_policy,
            reference_actions,
            camera_point_goal,
            training.get("motion_constraint"),
        )
        rewards = (
            shaped["composite_reward"]
            - motion["motion_constraint_penalty"]
        )
        advantages = group_relative_advantages(
            rewards, clip_max=float(training["adv_clip_max"])
        )
        reward_std = rewards.std(dim=1, unbiased=False)
        batch_size = len(ids)
        observation_count += batch_size
        candidate_count += batch_size * group_size
        zero_std_groups += int((reward_std <= 1e-8).sum().cpu())
        best = rewards.argmax(dim=1)
        _accumulate_shaped_metrics(stats_sum, shaped, best)
        _accumulate(
            stats_sum,
            {
                "motion_constraint_cost_sum": float(
                    motion["motion_constraint_cost"].sum().cpu()
                ),
                "displacement_ratio_sum": float(
                    motion["displacement_ratio"].sum().cpu()
                ),
                "arc_length_ratio_sum": float(
                    motion["arc_length_ratio"].sum().cpu()
                ),
                "goal_progress_ratio_sum": float(
                    motion["goal_progress_ratio"].sum().cpu()
                ),
            },
        )
        _accumulate(
            stats_sum,
            {
                "reward_std_sum": float(reward_std.sum().cpu()),
                "advantage_abs_sum": float(advantages.abs().sum().cpu()),
                "endpoint_spread_sum": float(
                    _candidate_endpoint_spread(
                        policy, rollout["camera_local_candidate_actions"]
                    ).sum().cpu()
                ),
            },
        )

        batch_step_stats: dict[str, float] = {}
        batch_loss_calls = 0
        batch_gradient_norm = 0.0
        batch_optimizer_updates = 0
        for inner_epoch in range(inner_epochs):
            permutation = torch.randperm(batch_size, device=device)
            for start in range(0, batch_size, minibatch_size):
                rows = permutation[start : start + minibatch_size]
                optimizer.zero_grad(set_to_none=True)
                for step_index in range(flow_steps):
                    with _autocast(device):
                        loss, step_stats = flux_grpo_loss(
                            policy,
                            rollout["latents"][rows, :, step_index],
                            rollout["next_latents"][rows, :, step_index],
                            rollout["timesteps"][rows, :, step_index],
                            rollout["old_log_probs"][rows, :, step_index],
                            advantages[rows],
                            camera_rgbd_embedding=generator_embedding[rows],
                            camera_point_goal=camera_point_goal[rows],
                            flow_steps=flow_steps,
                            noise_level=float(training["sde_noise_level"]),
                            clip_range=float(training["clip_range"]),
                            reference_model=reference_policy,
                            reference_rgbd_embedding=generator_embedding[rows],
                            kl_beta=float(training["kl_beta"]),
                        )
                    scaler.scale(loss / flow_steps).backward()
                    _accumulate(stats_sum, step_stats)
                    _accumulate(batch_step_stats, step_stats)
                    loss_calls += 1
                    batch_loss_calls += 1
                scaler.unscale_(optimizer)
                gradient_norm = nn.utils.clip_grad_norm_(
                    trainable, float(training["gradient_clip"])
                )
                scaler.step(optimizer)
                scaler.update()
                stats_sum["gradient_norm"] = stats_sum.get(
                    "gradient_norm", 0.0
                ) + float(gradient_norm.detach().cpu())
                optimizer_updates += 1
                batch_gradient_norm += float(gradient_norm.detach().cpu())
                batch_optimizer_updates += 1

        if (
            progress_callback is not None
            and log_every_batches > 0
            and batch_index % log_every_batches == 0
        ):
            selected = rewards.argmax(dim=1)
            rows = torch.arange(batch_size, device=rewards.device)
            progress_callback(
                progress_global_step + optimizer_updates,
                {
                    "epoch": float(epoch),
                    "epoch_observations": float(observation_count),
                    "epoch_progress": observation_count / len(train_ids),
                    "reward_mean": float(rewards.mean().detach().cpu()),
                    "selected_reward_mean": float(
                        rewards[rows, selected].mean().detach().cpu()
                    ),
                    "raw_reward_mean": float(
                        shaped["raw_preference_score"].mean().detach().cpu()
                    ),
                    "selected_raw_reward_mean": float(
                        shaped["raw_preference_score"][rows, selected]
                        .mean().detach().cpu()
                    ),
                    "final_displacement_m_mean": float(
                        shaped["final_displacement_m"].mean().detach().cpu()
                    ),
                    "short_candidate_fraction": float(
                        shaped["short_mask"].float().mean().detach().cpu()
                    ),
                    "candidate_endpoint_spread_m": float(
                        _candidate_endpoint_spread(
                            policy, rollout["camera_local_candidate_actions"]
                        ).mean().detach().cpu()
                    ),
                    "gradient_norm": batch_gradient_norm
                    / max(batch_optimizer_updates, 1),
                    **{
                        key: value / max(batch_loss_calls, 1)
                        for key, value in batch_step_stats.items()
                    },
                },
            )

    if observation_count == 0 or loss_calls == 0 or optimizer_updates == 0:
        raise ValueError("Training epoch produced no GRPO updates")
    metrics = {
        "observations": float(observation_count),
        "reward_std_mean": stats_sum["reward_std_sum"] / observation_count,
        "advantage_abs_mean": stats_sum["advantage_abs_sum"] / candidate_count,
        "zero_std_group_fraction": zero_std_groups / observation_count,
        "gradient_norm": stats_sum["gradient_norm"] / optimizer_updates,
        "candidate_endpoint_spread_m": (
            stats_sum["endpoint_spread_sum"] / observation_count
        ),
        "motion_constraint_cost": (
            stats_sum["motion_constraint_cost_sum"] / candidate_count
        ),
        "displacement_ratio": stats_sum["displacement_ratio_sum"] / candidate_count,
        "arc_length_ratio": stats_sum["arc_length_ratio_sum"] / candidate_count,
        "goal_progress_ratio": stats_sum["goal_progress_ratio_sum"] / candidate_count,
    }
    metrics.update(
        _finalize_shaped_metrics(
            stats_sum,
            observations=observation_count,
            candidates=candidate_count,
        )
    )
    for key in (
        "loss",
        "policy_loss",
        "reference_kl",
        "ratio_mean",
        "ratio_std",
        "clip_fraction",
        "approx_kl",
    ):
        metrics[key] = stats_sum[key] / loss_calls
    return metrics, optimizer_updates


def train(config: dict[str, Any], *, resume: str | None = None) -> Path:
    _validate_training_config(config)
    seed = int(config.get("seed", 42))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_float32_matmul_precision("high")

    device = torch.device(str(config["device"]))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("FLUX GRPO config requests CUDA but CUDA is unavailable")
    training = config["train"]
    dataset_path = cfg_path(config["dataset"], PROJECT_ROOT)
    generator_checkpoint = cfg_path(config["generator_checkpoint"], PROJECT_ROOT)
    reward_source = str(config.get("reward_source", "script_teacher"))
    reward_checkpoint = (
        cfg_path(config["reward_checkpoint"], PROJECT_ROOT)
        if config.get("reward_checkpoint") else None
    )
    for path in (dataset_path, generator_checkpoint):
        if not path.is_file():
            raise FileNotFoundError(path)
    if reward_checkpoint is not None and not reward_checkpoint.is_file():
        raise FileNotFoundError(reward_checkpoint)

    payload = torch.load(
        dataset_path, map_location="cpu", weights_only=False, mmap=True
    )
    validate_v2_preference_payload(payload)
    validate_pedestrian_teacher_payload(payload)
    reward_payload = None
    if reward_source == "reward_model":
        reward_payload = torch.load(
            reward_checkpoint, map_location="cpu", weights_only=False
        )
        validate_reward_checkpoint(
            reward_payload, expected_teacher_schema=TEACHER_SCHEMA
        )
        dataset_dt = float(payload["camera_local_trajectory_prediction_dt"])
        reward_dt = float(reward_payload["camera_local_trajectory_prediction_dt"])
        if not np.isclose(dataset_dt, reward_dt, rtol=0.0, atol=1e-8):
            raise ValueError(
                f"Dataset/reward trajectory dt mismatch: {dataset_dt} vs {reward_dt}"
            )

    flux_root = cfg_path(config["flux_root"], PROJECT_ROOT)
    normalization_config = (
        cfg_path(config["normalization_config"], PROJECT_ROOT)
        if config.get("normalization_config")
        else None
    )
    flow_steps = int(training["flow_steps"])
    policy = create_policy(
        flux_root,
        device=str(device),
        integration_steps=flow_steps,
        normalization_config=normalization_config,
    ).to(device)
    loaded = load_strict(policy, generator_checkpoint)
    reference_policy = create_policy(
        flux_root,
        device=str(device),
        integration_steps=flow_steps,
        normalization_config=normalization_config,
    ).to(device)
    load_strict(reference_policy, generator_checkpoint)
    freeze_flux_reference(reference_policy)
    reward_model = None
    if reward_source == "reward_model":
        reward_model, _ = load_goal_conditioned_reward_model(
            reward_payload,
            flux_root=flux_root,
            device=device,
            integration_steps=flow_steps,
            normalization_config=normalization_config,
            expected_teacher_schema=TEACHER_SCHEMA,
        )
    combined_reward = FluxCombinedReward(
        source=reward_source,
        reward_shaping=training.get("reward_shaping"),
        reward_model=reward_model,
    )
    trainable = configure_flux_grpo_training(
        policy, decoder_last_n=int(training["decoder_last_n"])
    )
    optimizer = torch.optim.AdamW(
        trainable,
        lr=float(training["learning_rate"]),
        weight_decay=float(training["weight_decay"]),
    )
    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=device.type == "cuda" and not torch.cuda.is_bf16_supported(),
    )

    resume_value = resume or training.get("resume")
    resume_path = cfg_path(resume_value, PROJECT_ROOT) if resume_value else None
    start_epoch = 1
    global_step = 0
    history: list[dict[str, Any]] = []
    baseline_metrics: dict[str, float] | None = None
    wandb_run_id: str | None = None
    if resume_path is not None:
        if not resume_path.is_file():
            raise FileNotFoundError(resume_path)
        trainer_payload = torch.load(
            resume_path, map_location="cpu", weights_only=False
        )
        if trainer_payload.get("schema") != GRPO_CHECKPOINT_SCHEMA:
            raise ValueError(f"Unsupported GRPO checkpoint: {resume_path}")
        stored_config = trainer_payload.get("config")
        if not isinstance(stored_config, dict):
            raise ValueError("GRPO resume checkpoint is missing its config")
        for key in ("dataset", "generator_checkpoint"):
            stored_path = cfg_path(stored_config[key], PROJECT_ROOT)
            current_path = cfg_path(config[key], PROJECT_ROOT)
            if stored_path != current_path:
                raise ValueError(
                    f"GRPO resume {key} mismatch: {stored_path} vs {current_path}"
                )
        if stored_config.get("reward_source") != config.get("reward_source"):
            raise ValueError("GRPO resume reward_source mismatch")
        if config.get("reward_checkpoint"):
            if cfg_path(stored_config["reward_checkpoint"], PROJECT_ROOT) != reward_checkpoint:
                raise ValueError("GRPO resume reward_checkpoint mismatch")
        policy.load_state_dict(trainer_payload["model"], strict=True)
        optimizer.load_state_dict(trainer_payload["optimizer"])
        start_epoch = int(trainer_payload["epoch"]) + 1
        global_step = int(trainer_payload["global_step"])
        _restore_rng_state(trainer_payload)
        train_ids = [int(value) for value in trainer_payload["train_observation_ids"]]
        validation_ids = [
            int(value) for value in trainer_payload["validation_observation_ids"]
        ]
        baseline_metrics = {
            str(key): float(value)
            for key, value in trainer_payload["baseline_metrics"].items()
        }
        stored_wandb_run_id = trainer_payload.get("wandb_run_id")
        if stored_wandb_run_id is not None and not isinstance(
            stored_wandb_run_id, str
        ):
            raise ValueError("GRPO checkpoint wandb_run_id must be a string")
        wandb_run_id = stored_wandb_run_id
        run_dir = Path(trainer_payload["run_dir"]).expanduser().resolve()
        history_path = run_dir / "history.json"
        if history_path.is_file():
            history = json.loads(history_path.read_text(encoding="utf-8"))
        print(f"[FLUX GRPO] resumed {resume_path} at epoch {start_epoch}")
    else:
        run_dir = (
            cfg_path(training["output_dir"], PROJECT_ROOT)
            / datetime.now().strftime("%Y%m%d_%H%M%S")
        )
        (run_dir / "checkpoints").mkdir(parents=True, exist_ok=False)
        train_ids, validation_ids = split_observation_ids(
            len(payload["camera_rgb_history"]),
            validation_ratio=float(training["validation_ratio"]),
            seed=seed,
            max_observations=int(training.get("max_observations", 0)),
        )

    all_ids = sorted(train_ids + validation_ids)
    if not all_ids or all_ids[0] < 0 or all_ids[-1] >= len(
        payload["camera_rgb_history"]
    ):
        raise ValueError("GRPO checkpoint observation split is outside the dataset")
    generator_cache = None
    reward_cache = None
    if bool(training.get("cache_rgbd_embeddings", True)):
        # Resume weights are restored before cache construction.  The encoder is
        # frozen, but this ordering also protects against an incompatible resume.
        generator_cache, reward_cache = build_rgbd_embedding_caches(
            policy,
            reward_model,
            payload,
            all_ids,
            batch_size=int(training["embedding_batch_size"]),
            device=device,
        )
        if bool(training.get("offload_rgbd_after_cache", True)):
            policy.rgbd_encoder.cpu()
            reference_policy.rgbd_encoder.cpu()
            if reward_model is not None:
                reward_model.rgbd_encoder.cpu()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    total_parameters = sum(parameter.numel() for parameter in policy.parameters())
    trainable_parameters = sum(parameter.numel() for parameter in trainable)
    reward_generator_value = (
        None if reward_payload is None else
        reward_payload.get("generator_checkpoint")
    )
    if isinstance(reward_generator_value, str) and reward_generator_value:
        reward_generator = cfg_path(reward_generator_value, PROJECT_ROOT)
        if reward_generator != generator_checkpoint:
            print(
                "[FLUX GRPO] warning: reward model was initialized from "
                f"{reward_generator}, policy starts from {generator_checkpoint}"
            )
    print(
        f"[FLUX GRPO] run={run_dir} loaded={loaded} "
        f"train={len(train_ids):,} validation={len(validation_ids):,} "
        f"group={training['group_size']} flow_steps={flow_steps} "
        f"trainable={trainable_parameters:,}/{total_parameters:,}"
    )

    if baseline_metrics is None:
        baseline_metrics = evaluate_policy(
            policy,
            reward_model,
            combined_reward,
            payload,
            validation_ids,
            generator_cache=generator_cache,
            reward_cache=reward_cache,
            device=device,
            training=training,
            seed=seed + 10_000,
        )
    print(f"[FLUX GRPO] validation baseline={baseline_metrics}")

    wandb_run = None
    wandb_config = config.get("wandb", {})
    if bool(wandb_config.get("enabled", False)):
        try:
            import wandb
        except ImportError as error:
            raise RuntimeError("W&B is enabled but wandb is not installed") from error
        reconnecting_wandb_run = wandb_run_id is not None
        wandb_run = wandb.init(
            **_wandb_init_kwargs(
                wandb_config, config, run_dir, wandb_run_id
            )
        )
        wandb_run_id = str(wandb_run.id)
        wandb_run.define_metric("global_step")
        wandb_run.define_metric("epoch", step_metric="global_step")
        wandb_run.define_metric("train/*", step_metric="global_step")
        wandb_run.define_metric("train_batch/*", step_metric="global_step")
        wandb_run.define_metric("validation/*", step_metric="global_step")
        wandb_run.define_metric(
            "validation_baseline/*", step_metric="global_step"
        )
        for key, value in baseline_metrics.items():
            wandb_run.summary[f"validation_baseline/{key}"] = value
        wandb_run.summary["dataset"] = str(dataset_path)
        wandb_run.summary["generator_checkpoint"] = str(generator_checkpoint)
        wandb_run.summary["reward_source"] = reward_source
        wandb_run.summary["reward_checkpoint"] = (
            None if reward_checkpoint is None else str(reward_checkpoint)
        )
        wandb_run.summary["run_dir"] = str(run_dir)
        wandb_run.summary["train_observations"] = len(train_ids)
        wandb_run.summary["validation_observations"] = len(validation_ids)
        wandb_run.summary["trainable_parameters"] = trainable_parameters
        wandb_run.summary["total_parameters"] = total_parameters
        if not reconnecting_wandb_run:
            wandb_run.log(
                {
                    "epoch": start_epoch - 1,
                    "global_step": global_step,
                    **{
                        f"validation_baseline/{key}": value
                        for key, value in baseline_metrics.items()
                    },
                },
                step=global_step,
            )

    checkpoint_dir = run_dir / "checkpoints"
    best_reward = float(baseline_metrics["selected_reward_mean"])
    best_epoch = 0
    for row in history:
        validation = row.get("validation", {})
        if float(validation.get("checkpoint_eligible", 0.0)) < 0.5:
            continue
        selected_reward = float(validation["selected_reward_mean"])
        if selected_reward > best_reward:
            best_reward = selected_reward
            best_epoch = int(row["epoch"])
    if resume_path is None:
        baseline_checkpoint = _checkpoint_payload(
            policy,
            optimizer,
            epoch=0,
            global_step=0,
            config=config,
            metrics=baseline_metrics,
            baseline_metrics=baseline_metrics,
            train_ids=train_ids,
            validation_ids=validation_ids,
            run_dir=run_dir,
            wandb_run_id=wandb_run_id,
        )
        _atomic_torch_save(
            policy.state_dict(), checkpoint_dir / "flux_grpo_initial.pt"
        )
        _atomic_torch_save(
            baseline_checkpoint,
            checkpoint_dir / "flux_grpo_initial_trainer.pt",
        )
        _atomic_torch_save(
            policy.state_dict(), checkpoint_dir / "flux_grpo_best.pt"
        )
        _atomic_torch_save(
            baseline_checkpoint,
            checkpoint_dir / "flux_grpo_best_trainer.pt",
        )
    for epoch in range(start_epoch, int(training["epochs"]) + 1):
        def log_train_progress(step: int, metrics: dict[str, float]) -> None:
            if wandb_run is not None:
                wandb_run.log(
                    {
                        "global_step": step,
                        **{f"train_batch/{key}": value for key, value in metrics.items()},
                    },
                    step=step,
                )

        train_metrics, updates = _train_epoch(
            policy,
            reference_policy,
            reward_model,
            combined_reward,
            optimizer,
            scaler,
            payload,
            train_ids,
            generator_cache=generator_cache,
            reward_cache=reward_cache,
            device=device,
            training=training,
            epoch=epoch,
            seed=seed,
            trainable=trainable,
            progress_callback=log_train_progress,
            progress_global_step=global_step,
        )
        global_step += updates
        validation_metrics = evaluate_policy(
            policy,
            reward_model,
            combined_reward,
            payload,
            validation_ids,
            generator_cache=generator_cache,
            reward_cache=reward_cache,
            device=device,
            training=training,
            seed=seed + 10_000,
        )
        checkpoint_eligible = checkpoint_behavior_is_eligible(
            validation_metrics,
            baseline_metrics,
            training["checkpoint_guard"],
        )
        validation_metrics["checkpoint_eligible"] = float(checkpoint_eligible)
        record = {
            "epoch": epoch,
            "global_step": global_step,
            "train": train_metrics,
            "validation": validation_metrics,
        }
        history.append(record)
        print(f"[FLUX GRPO] {record}")
        checkpoint = _checkpoint_payload(
            policy,
            optimizer,
            epoch=epoch,
            global_step=global_step,
            config=config,
            metrics=validation_metrics,
            baseline_metrics=baseline_metrics,
            train_ids=train_ids,
            validation_ids=validation_ids,
            run_dir=run_dir,
            wandb_run_id=wandb_run_id,
        )
        _atomic_torch_save(
            policy.state_dict(), checkpoint_dir / "flux_grpo_latest.pt"
        )
        _atomic_torch_save(
            checkpoint, checkpoint_dir / "flux_grpo_latest_trainer.pt"
        )
        if epoch % int(training["save_every"]) == 0:
            _atomic_torch_save(
                policy.state_dict(),
                checkpoint_dir / f"flux_grpo_epoch{epoch:04d}.pt",
            )
            _atomic_torch_save(
                checkpoint,
                checkpoint_dir / f"flux_grpo_epoch{epoch:04d}_trainer.pt",
            )
        selected_reward = float(validation_metrics["selected_reward_mean"])
        if checkpoint_eligible and selected_reward > best_reward:
            best_reward = selected_reward
            best_epoch = epoch
            _atomic_torch_save(
                policy.state_dict(), checkpoint_dir / "flux_grpo_best.pt"
            )
            _atomic_torch_save(
                checkpoint, checkpoint_dir / "flux_grpo_best_trainer.pt"
            )
        (run_dir / "history.json").write_text(
            json.dumps(history, indent=2), encoding="utf-8"
        )
        if wandb_run is not None:
            wandb_run.log(
                {
                    "epoch": epoch,
                    "global_step": global_step,
                    "train/learning_rate": float(
                        optimizer.param_groups[0]["lr"]
                    ),
                    "train/optimizer_updates": updates,
                    **{f"train/{key}": value for key, value in train_metrics.items()},
                    **{
                        f"validation/{key}": value
                        for key, value in validation_metrics.items()
                    },
                },
                step=global_step,
            )

    if wandb_run is not None:
        wandb_run.summary["best_validation_selected_reward"] = best_reward
        wandb_run.summary["best_epoch"] = best_epoch
        wandb_run.summary["best_checkpoint"] = str(
            run_dir / "checkpoints" / "flux_grpo_best.pt"
        )
        wandb_run.finish()
    print(
        f"[FLUX GRPO] complete best_epoch={best_epoch} "
        f"best_selected_reward={best_reward:.6f} -> {run_dir}"
    )
    return run_dir


def main() -> None:
    args = parse_args()
    config = load_config(cfg_path(args.config, PROJECT_ROOT))
    _apply_cli_overrides(config, args)
    train(config, resume=args.resume)


if __name__ == "__main__":
    main()
