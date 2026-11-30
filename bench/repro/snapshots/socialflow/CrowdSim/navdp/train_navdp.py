"""Fine-tune the official point-goal NavDP denoiser on CrowdSim episodes."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path
import random
import os
import sys
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from CrowdSim.navdp.navdp_dataset import ACTION_SCALE, NavDPDataset  # noqa: E402
from CrowdSim.navdp.navdp_policy import CrowdNavDPPolicy  # noqa: E402
from CrowdSim.utils.config_loader import cfg_path, load_config  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", default="CrowdSim/config/train/navdp_pretrain.yaml"
    )
    return parser.parse_args()


def split_episode_indices(
    sample_index: torch.Tensor, validation_ratio: float, seed: int
) -> tuple[list[int], list[int]]:
    """Return sample indices with disjoint train/validation episodes."""
    if not 0.0 < validation_ratio < 1.0:
        raise ValueError("validation_ratio must be in (0,1)")
    episode_ids = sample_index[:, 0].long()
    unique = torch.unique(episode_ids, sorted=True)
    if len(unique) < 2:
        raise ValueError("Episode-level validation requires at least two episodes")
    order = unique[torch.randperm(len(unique), generator=torch.Generator().manual_seed(seed))]
    count = max(1, min(len(unique) - 1, round(len(unique) * validation_ratio)))
    validation_episodes = order[:count]
    validation_mask = torch.isin(episode_ids, validation_episodes)
    validation = validation_mask.nonzero(as_tuple=False).flatten().tolist()
    train = (~validation_mask).nonzero(as_tuple=False).flatten().tolist()
    return train, validation


def _move_batch(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {
        key: value.to(device, non_blocking=device.type == "cuda")
        for key, value in batch.items()
    }


def _autocast(device: torch.device):
    if device.type != "cuda":
        return nullcontext()
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.autocast(device_type="cuda", dtype=dtype)


@torch.no_grad()
def validate(
    model: CrowdNavDPPolicy,
    loader: DataLoader,
    device: torch.device,
    *,
    candidates: int,
    max_batches: int,
) -> dict[str, float]:
    model.eval()
    losses: list[float] = []
    ades: list[float] = []
    fdes: list[float] = []
    for batch_number, batch in enumerate(loader):
        if max_batches and batch_number >= max_batches:
            break
        batch = _move_batch(batch, device)
        with _autocast(device):
            losses.append(float(model.diffusion_loss(batch)))
            camera_local_generated_trajectories = (
                model.sample_camera_local_trajectories(
                    batch["camera_rgb_history"],
                    batch["camera_depth"],
                    batch["camera_point_goal"],
                    num_candidates=candidates,
                )
            )
        camera_local_target_trajectory = torch.cumsum(
            batch["camera_local_actions"] / ACTION_SCALE, dim=1
        )
        camera_local_distance = (
            camera_local_generated_trajectories[..., :2]
            - camera_local_target_trajectory[:, None, :, :2]
        ).norm(dim=-1)
        candidate_ade = camera_local_distance.mean(dim=-1)
        best = candidate_ade.argmin(dim=1)
        rows = torch.arange(len(best), device=device)
        ades.extend(candidate_ade[rows, best].float().cpu().tolist())
        fdes.extend(camera_local_distance[rows, best, -1].float().cpu().tolist())
    if not losses:
        raise ValueError("Validation loader produced no batches")
    return {
        "loss": float(np.mean(losses)),
        "best_ade": float(np.mean(ades)),
        "best_fde": float(np.mean(fdes)),
    }


def _make_run_dir(base: Path) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run = base / timestamp
    suffix = 1
    while run.exists():
        run = base / f"{timestamp}_{suffix:02d}"
        suffix += 1
    (run / "checkpoints").mkdir(parents=True)
    return run


def train(config: dict[str, Any]) -> Path:
    seed = int(config["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_float32_matmul_precision("high")

    requested_device = str(config["device"])
    if requested_device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("pretrain_navdp.yaml requests CUDA but CUDA is unavailable")
    device = torch.device(requested_device)
    training = config["train"]
    dataset = NavDPDataset(cfg_path(config["dataset"], PROJECT_ROOT))
    train_indices, validation_indices = split_episode_indices(
        dataset.sample_index, float(training["validation_ratio"]), seed
    )
    workers = int(training["num_workers"])
    loader_options: dict[str, Any] = {
        "num_workers": workers,
        "pin_memory": bool(training["pin_memory"]) and device.type == "cuda",
        "persistent_workers": bool(training["persistent_workers"]) and workers > 0,
    }
    if workers > 0:
        loader_options["prefetch_factor"] = int(training["prefetch_factor"])
    batch_size = int(training["batch_size"])
    train_loader = DataLoader(
        Subset(dataset, train_indices), batch_size=batch_size, shuffle=True,
        drop_last=True, **loader_options,
    )
    validation_loader = DataLoader(
        Subset(dataset, validation_indices), batch_size=batch_size, shuffle=False,
        drop_last=False, **loader_options,
    )
    if len(train_loader) == 0:
        raise ValueError("Training split is smaller than batch_size")

    model = CrowdNavDPPolicy()
    load_report = model.load_pretrained(
        cfg_path(config["pretrained_checkpoint"], PROJECT_ROOT)
    )
    model.to(device)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable,
        lr=float(training["learning_rate"]),
        weight_decay=float(training["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=int(training["epochs"]),
        eta_min=float(training["learning_rate"]) * 0.1,
    )
    scaler = torch.amp.GradScaler(
        "cuda", enabled=device.type == "cuda" and not torch.cuda.is_bf16_supported()
    )
    accumulation = int(training["gradient_accumulation_steps"])
    if accumulation <= 0:
        raise ValueError("gradient_accumulation_steps must be positive")
    run_dir = _make_run_dir(cfg_path(config["output_dir"], PROJECT_ROOT))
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
            "name": wandb_config["name"] or f"navdp_train_{run_dir.name}",
            "dir": str(run_dir),
            "config": config,
            "job_type": "train",
            "tags": list(wandb_config["tags"]),
        }
        if wandb_config["entity"]:
            init_kwargs["entity"] = str(wandb_config["entity"])
        wandb_run = wandb.init(**init_kwargs)
    print(
        f"[NavDP] run={run_dir} checkpoint={load_report} "
        f"train={len(train_indices):,} val={len(validation_indices):,} "
        f"batch={batch_size} accumulation={accumulation}"
    )

    global_step = 0
    epochs = int(training["epochs"])
    best_ade = float("inf")
    best_fde = float("inf")
    best_epoch = 0
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss_sum = torch.zeros((), device=device)
        for batch_number, batch in enumerate(train_loader, 1):
            batch = _move_batch(batch, device)
            with _autocast(device):
                loss = model.diffusion_loss(batch)
                scaled_loss = loss / accumulation
            scaler.scale(scaled_loss).backward()
            should_step = batch_number % accumulation == 0 or batch_number == len(train_loader)
            if should_step:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(trainable, float(training["gradient_clip"]))
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
            loss_sum += loss.detach()
        scheduler.step()

        with torch.random.fork_rng(
            devices=[torch.cuda.current_device()] if device.type == "cuda" else []
        ):
            torch.manual_seed(seed + 1)
            metrics = validate(
                model, validation_loader, device,
                candidates=int(training["validation_candidates"]),
                max_batches=int(training["validation_batches"]),
            )
        train_loss = float(loss_sum) / len(train_loader)
        print(
            f"[NavDP] epoch={epoch:03d}/{epochs} "
            f"train_loss={train_loss:.6f} "
            f"val_loss={metrics['loss']:.6f} "
            f"best_ADE={metrics['best_ade']:.4f}m "
            f"best_FDE={metrics['best_fde']:.4f}m"
        )
        if wandb_run is not None:
            wandb_run.log({
                "epoch": epoch,
                "global_step": global_step,
                "train/loss": train_loss,
                "train/learning_rate": float(optimizer.param_groups[0]["lr"]),
                "validation/loss": metrics["loss"],
                "validation/best_candidate_ADE_m": metrics["best_ade"],
                "validation/best_candidate_FDE_m": metrics["best_fde"],
            }, step=epoch)
        if metrics["best_ade"] < best_ade:
            best_ade = metrics["best_ade"]
            best_fde = metrics["best_fde"]
            best_epoch = epoch
        if epoch % int(training["save_every"]) == 0 or epoch == epochs:
            checkpoint = {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "epoch": epoch,
                "global_step": global_step,
            }
            path = run_dir / "checkpoints" / f"navdp_epoch{epoch:04d}.pt"
            torch.save(checkpoint, path)
            latest = run_dir / "checkpoints" / "navdp_latest.pt"
            temporary = latest.with_suffix(".tmp")
            if temporary.exists() or temporary.is_symlink():
                temporary.unlink()
            temporary.symlink_to(path.name)
            os.replace(temporary, latest)
    if wandb_run is not None:
        wandb_run.summary["final_epoch"] = epochs
        wandb_run.summary["final_global_step"] = global_step
        wandb_run.summary["best_validation_ADE_m"] = best_ade
        wandb_run.summary["best_validation_FDE_m_at_best_ADE"] = best_fde
        wandb_run.summary["best_validation_epoch"] = best_epoch
        wandb_run.finish()
    return run_dir


def main() -> None:
    args = parse_args()
    config_path = cfg_path(args.config, PROJECT_ROOT)
    train(load_config(config_path))


if __name__ == "__main__":
    main()
