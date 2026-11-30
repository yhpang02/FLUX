"""Train the v2 goal-conditioned FLUX reward model."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from datetime import datetime
import json
from pathlib import Path
import random
import sys
from typing import Any, Iterator

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from CrowdSim.flux.models.official_policy import create_policy, load_strict  # noqa: E402
from CrowdSim.fluxpref import (  # noqa: E402
    DEFAULT_CONFIG,
    PREFERENCE_FRAME_CONTRACT,
    PREFERENCE_SCHEMA,
    validate_v2_preference_payload,
)
from CrowdSim.fluxpref.reward_model import (  # noqa: E402
    GoalConditionedFluxRewardModel,
    REWARD_MODEL_SCHEMA,
)
from CrowdSim.fluxpref.preference_registry import (  # noqa: E402
    get_preference_labeler,
    get_preference_labeler_for_schema,
)
from CrowdSim.utils.config_loader import cfg_path, load_config  # noqa: E402


def _autocast(device: torch.device):
    if device.type != "cuda":
        return nullcontext()
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.autocast(device_type="cuda", dtype=dtype)


def group_preference_pairs(
    pairs: torch.Tensor,
) -> dict[int, torch.Tensor]:
    """Group [observation, first, second, label, margin] rows efficiently."""
    if pairs.ndim != 2 or pairs.shape[1] != 5:
        raise ValueError(f"pairs must be [M,5], got {tuple(pairs.shape)}")
    if not len(pairs):
        return {}
    observation_ids = pairs[:, 0].long()
    order = torch.argsort(observation_ids, stable=True)
    sorted_pairs = pairs[order]
    sorted_observations = observation_ids[order]
    unique, counts = torch.unique_consecutive(
        sorted_observations, return_counts=True
    )
    groups: dict[int, torch.Tensor] = {}
    cursor = 0
    for observation, count in zip(unique.tolist(), counts.tolist()):
        groups[int(observation)] = sorted_pairs[cursor : cursor + count, 1:].clone()
        cursor += count
    return groups


def preference_loss(
    scores: torch.Tensor,
    observation_ids: list[int],
    pairs_by_observation: dict[int, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Compute Bradley-Terry loss after scoring every candidate once."""
    logits, labels = [], []
    candidates = scores.shape[1]
    for local_index, observation in enumerate(observation_ids):
        pairs = pairs_by_observation[observation].to(scores.device)
        first = pairs[:, 0].long()
        second = pairs[:, 1].long()
        if (
            bool((first < 0).any())
            or bool((second < 0).any())
            or bool((first >= candidates).any())
            or bool((second >= candidates).any())
        ):
            raise ValueError(
                f"Observation {observation} references a candidate outside [0,{candidates})"
            )
        logits.append(scores[local_index, first] - scores[local_index, second])
        labels.append(pairs[:, 2].float())
    flat_logits = torch.cat(logits)
    flat_labels = torch.cat(labels)
    loss = F.binary_cross_entropy_with_logits(flat_logits, flat_labels)
    accuracy = (
        (flat_logits > 0.0) == flat_labels.bool()
    ).float().mean()
    return loss, accuracy, len(flat_labels)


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
    for start in range(0, len(values), batch_size):
        yield values[start : start + batch_size]


def _camera_sensor_arrays(payload: dict, observation_ids: list[int]):
    index = torch.as_tensor(observation_ids, dtype=torch.long)
    camera_images = (
        payload["camera_rgb_history"][index].float().div(255).numpy()
    )
    camera_depths = payload["camera_depth"][index].float().numpy()
    return camera_images, camera_depths


@torch.no_grad()
def build_rgbd_embedding_cache(
    model: GoalConditionedFluxRewardModel,
    payload: dict,
    observation_ids: list[int],
    *,
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    """Encode each frozen RGBD observation once and retain fp16 CPU tokens."""
    cache = None
    total = len(observation_ids)
    for number, ids in enumerate(
        _batches(observation_ids, batch_size, shuffle=False, seed=0), 1
    ):
        camera_images, camera_depths = _camera_sensor_arrays(payload, ids)
        with _autocast(device):
            embedding = model.encode_camera_observation(
                camera_images, camera_depths
            )
        embedding = embedding.detach().float().cpu().half()
        if cache is None:
            cache = torch.empty(
                (len(payload["camera_rgb_history"]), *embedding.shape[1:]),
                dtype=torch.float16,
            )
        cache[torch.as_tensor(ids, dtype=torch.long)] = embedding
        if number == 1 or number % 100 == 0 or number * batch_size >= total:
            completed = min(number * batch_size, total)
            print(f"[FLUX reward] encoded RGBD {completed:,}/{total:,}")
    if cache is None:
        raise ValueError("Cannot build an RGBD cache for an empty observation set")
    return cache


def _score_observations(
    model: GoalConditionedFluxRewardModel,
    payload: dict,
    observation_ids: list[int],
    *,
    device: torch.device,
    embedding_cache: torch.Tensor | None,
) -> torch.Tensor:
    index = torch.as_tensor(observation_ids, dtype=torch.long)
    if embedding_cache is None:
        camera_images, camera_depths = _camera_sensor_arrays(payload, observation_ids)
        camera_rgbd_embedding = model.encode_camera_observation(
            camera_images, camera_depths
        )
    else:
        camera_rgbd_embedding = embedding_cache[index].to(
            device=device, dtype=torch.float32, non_blocking=device.type == "cuda"
        )
    camera_point_goal = payload["camera_point_goal"][index].to(
        device=device, dtype=torch.float32, non_blocking=device.type == "cuda"
    )
    camera_local_candidate_actions = payload[
        "camera_local_candidate_actions"
    ][index].to(
        device=device, dtype=torch.float32, non_blocking=device.type == "cuda"
    )
    return model.score_from_embeddings(
        camera_rgbd_embedding,
        camera_point_goal,
        camera_local_candidate_actions,
    )


@torch.no_grad()
def validate(
    model: GoalConditionedFluxRewardModel,
    payload: dict,
    observation_ids: list[int],
    pairs_by_observation: dict[int, torch.Tensor],
    *,
    batch_size: int,
    max_batches: int,
    device: torch.device,
    embedding_cache: torch.Tensor | None,
) -> dict[str, float | int]:
    model.eval()
    loss_sum = 0.0
    correct_sum = 0.0
    pair_count = 0
    batch_count = 0
    for ids in _batches(observation_ids, batch_size, shuffle=False, seed=0):
        if max_batches and batch_count >= max_batches:
            break
        with _autocast(device):
            scores = _score_observations(
                model,
                payload,
                ids,
                device=device,
                embedding_cache=embedding_cache,
            )
            loss, accuracy, count = preference_loss(
                scores, ids, pairs_by_observation
            )
        loss_sum += float(loss) * count
        correct_sum += float(accuracy) * count
        pair_count += count
        batch_count += 1
    if not pair_count:
        raise ValueError("Validation split produced no preference pairs")
    return {
        "loss": loss_sum / pair_count,
        "accuracy": correct_sum / pair_count,
        "pairs": pair_count,
        "batches": batch_count,
    }


def _checkpoint_payload(
    model: GoalConditionedFluxRewardModel,
    *,
    epoch: int,
    metrics: dict[str, Any],
    config: dict[str, Any],
    preference_path: Path,
    generator_checkpoint: Path,
    prediction_dt: float,
    teacher_label_config: dict[str, Any],
    teacher_schema: str,
) -> dict[str, Any]:
    return {
        "reward_model_schema": REWARD_MODEL_SCHEMA,
        "preference_schema": PREFERENCE_SCHEMA,
        "teacher_schema": teacher_schema,
        "teacher_label_config": dict(teacher_label_config),
        "frame_contract": dict(PREFERENCE_FRAME_CONTRACT),
        "camera_local_trajectory_prediction_dt": float(prediction_dt),
        "model": model.state_dict(),
        "model_config": model.model_config(),
        "epoch": int(epoch),
        "metrics": metrics,
        "config": config,
        "preference_data": str(preference_path),
        "generator_checkpoint": str(generator_checkpoint),
        "module_provenance": {
            "generator_loaded_frozen": [
                "rgbd_encoder",
                f"decoder.layers[0:{model.frozen_decoder_layers}]",
            ],
            "generator_loaded_trainable": [
                "point_encoder",
                "input_embed",
                "cond_pos_embed",
                "out_pos_embed",
                f"decoder.layers[{model.frozen_decoder_layers}:{model.decoder_layers}]",
                "layernorm",
            ],
            "new_trainable": ["reward_head"],
        },
    }


def train(config: dict, preference_path: Path) -> Path:
    seed = int(config["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_float32_matmul_precision("high")

    payload = torch.load(preference_path, map_location="cpu", weights_only=False)
    validate_v2_preference_payload(payload)
    labeler = get_preference_labeler_for_schema(payload.get("teacher_schema"))
    labeler.validate_pedestrian_teacher_payload(payload)
    configured_labeler = get_preference_labeler(config["label"])
    if configured_labeler.TEACHER_SCHEMA != labeler.TEACHER_SCHEMA:
        raise ValueError(
            "Training config preference does not match dataset: "
            f"{configured_labeler.TEACHER_SCHEMA!r} vs {labeler.TEACHER_SCHEMA!r}"
        )
    pairs_by_observation = group_preference_pairs(payload["pairs"])
    observation_ids = sorted(pairs_by_observation)
    if len(observation_ids) < 2:
        raise ValueError("Need at least two observations with preference pairs")

    section = config["train"]
    rng = random.Random(seed)
    rng.shuffle(observation_ids)
    validation_count = max(
        1, round(len(observation_ids) * float(section["validation_ratio"]))
    )
    validation_ids = observation_ids[:validation_count]
    training_ids = observation_ids[validation_count:]
    if not training_ids:
        raise ValueError("Preference validation split consumed every observation")

    collect_config = config["collect"]
    environment_config = load_config(
        cfg_path(collect_config["env_config"], PROJECT_ROOT)
    )
    model_config = environment_config["model"]
    device = torch.device(str(config["device"]))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Reward training requests CUDA but CUDA is unavailable")
    generator_checkpoint = cfg_path(config["flux_checkpoint"], PROJECT_ROOT)
    collected_checkpoint_value = payload.get("config", {}).get("flux_checkpoint")
    if collected_checkpoint_value is None:
        raise ValueError("Preference payload is missing its generator checkpoint")
    collected_checkpoint = cfg_path(collected_checkpoint_value, PROJECT_ROOT)
    if collected_checkpoint != generator_checkpoint:
        raise ValueError(
            "Reward Model generator mismatch: preferences were collected with "
            f"{collected_checkpoint}, training requested {generator_checkpoint}"
        )
    generator = create_policy(
        cfg_path(model_config["flux_root"], PROJECT_ROOT),
        device=str(device),
        integration_steps=int(model_config["cfm_steps"]),
        normalization_config=(
            cfg_path(model_config["normalization_config"], PROJECT_ROOT)
            if model_config.get("normalization_config") else None
        ),
    ).to(device)
    loaded = load_strict(generator, generator_checkpoint)
    model = GoalConditionedFluxRewardModel(
        generator,
        frozen_decoder_layers=int(section["frozen_decoder_layers"]),
        reward_head_hidden_dim=int(section["reward_head_hidden_dim"]),
    ).to(device)
    del generator

    parameter_groups = model.optimizer_parameter_groups(
        pretrained_learning_rate=float(section["pretrained_learning_rate"]),
        new_learning_rate=float(section["new_learning_rate"]),
        weight_decay=float(section["weight_decay"]),
    )
    optimizer = torch.optim.AdamW(parameter_groups)
    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=device.type == "cuda" and not torch.cuda.is_bf16_supported(),
    )
    trainable = [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]

    all_used_ids = sorted(set(training_ids) | set(validation_ids))
    embedding_cache = None
    if bool(section["cache_rgbd_embeddings"]):
        embedding_cache = build_rgbd_embedding_cache(
            model,
            payload,
            all_used_ids,
            batch_size=int(section["embedding_batch_size"]),
            device=device,
        )

    output_dir = (
        cfg_path(section["output_dir"], PROJECT_ROOT)
        / datetime.now().strftime("%Y%m%d_%H%M%S")
    )
    output_dir.mkdir(parents=True, exist_ok=False)
    history: list[dict[str, Any]] = []
    best_accuracy = -1.0
    best_loss = float("inf")
    observation_batch_size = int(section["observation_batch_size"])
    if observation_batch_size <= 0:
        raise ValueError("observation_batch_size must be positive")

    total_parameters = sum(parameter.numel() for parameter in model.parameters())
    trainable_parameters = sum(parameter.numel() for parameter in trainable)
    print(
        f"[FLUX reward] generator_tensors={loaded} "
        f"train_observations={len(training_ids):,} "
        f"validation_observations={len(validation_ids):,} "
        f"trainable={trainable_parameters:,}/{total_parameters:,}"
    )

    for epoch in range(1, int(section["epochs"]) + 1):
        model.train()
        loss_sum = 0.0
        correct_sum = 0.0
        pair_count = 0
        for ids in _batches(
            training_ids,
            observation_batch_size,
            shuffle=True,
            seed=seed + epoch,
        ):
            optimizer.zero_grad(set_to_none=True)
            with _autocast(device):
                scores = _score_observations(
                    model,
                    payload,
                    ids,
                    device=device,
                    embedding_cache=embedding_cache,
                )
                loss, accuracy, count = preference_loss(
                    scores, ids, pairs_by_observation
                )
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(trainable, float(section["gradient_clip"]))
            scaler.step(optimizer)
            scaler.update()
            loss_sum += float(loss.detach()) * count
            correct_sum += float(accuracy.detach()) * count
            pair_count += count

        validation = validate(
            model,
            payload,
            validation_ids,
            pairs_by_observation,
            batch_size=observation_batch_size,
            max_batches=int(section["max_validation_batches"]),
            device=device,
            embedding_cache=embedding_cache,
        )
        metrics = {
            "epoch": epoch,
            "train_loss": loss_sum / pair_count,
            "train_accuracy": correct_sum / pair_count,
            "validation_loss": validation["loss"],
            "validation_accuracy": validation["accuracy"],
            "validation_pairs": validation["pairs"],
            "validation_batches": validation["batches"],
        }
        history.append(metrics)
        print(f"[FLUX reward] {metrics}")
        checkpoint = _checkpoint_payload(
            model,
            epoch=epoch,
            metrics=metrics,
            config=config,
            preference_path=preference_path,
            generator_checkpoint=generator_checkpoint,
            prediction_dt=float(
                payload["camera_local_trajectory_prediction_dt"]
            ),
            teacher_label_config=payload["label_config"],
            teacher_schema=payload["teacher_schema"],
        )
        torch.save(checkpoint, output_dir / "reward_latest.pt")
        accuracy_improved = metrics["validation_accuracy"] > best_accuracy
        tied_but_lower_loss = (
            metrics["validation_accuracy"] == best_accuracy
            and metrics["validation_loss"] < best_loss
        )
        if accuracy_improved or tied_but_lower_loss:
            best_accuracy = metrics["validation_accuracy"]
            best_loss = metrics["validation_loss"]
            torch.save(checkpoint, output_dir / "reward_best.pt")

    (output_dir / "history.json").write_text(
        json.dumps(history, indent=2), encoding="utf-8"
    )
    print(
        f"[FLUX reward] best_accuracy={best_accuracy:.4f} "
        f"best_loss={best_loss:.6f} -> {output_dir}"
    )
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--preferences", required=True)
    parser.add_argument("--flux-checkpoint", default=None)
    args = parser.parse_args()
    config = load_config(cfg_path(args.config, PROJECT_ROOT))
    if args.flux_checkpoint is not None:
        config["flux_checkpoint"] = args.flux_checkpoint
    train(
        config,
        cfg_path(args.preferences, PROJECT_ROOT),
    )


if __name__ == "__main__":
    main()
