"""Train the crowd-aware BEV conditional-flow trajectory generator."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from datetime import datetime
import os
from pathlib import Path
import random
import sys
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from CrowdSim.bev_cfm.bev_cfm_dataset import BEVCFMDatasetCollection  # noqa: E402
from CrowdSim.bev_cfm.bev_cfm_policy import BEVCFMTrajectoryPolicy  # noqa: E402
from CrowdSim.utils.config_loader import cfg_path, load_config  # noqa: E402


def split_episode_indices(index: torch.Tensor, ratio: float, seed: int) -> tuple[list[int], list[int]]:
    episodes = torch.unique(index[:, 0], sorted=True)
    if len(episodes) < 2 or not 0.0 < ratio < 1.0:
        raise ValueError("Episode split requires at least two episodes and ratio in (0,1)")
    order = episodes[torch.randperm(len(episodes), generator=torch.Generator().manual_seed(seed))]
    count = max(1, min(len(episodes) - 1, round(len(episodes) * ratio)))
    mask = torch.isin(index[:, 0], order[:count])
    return (~mask).nonzero().flatten().tolist(), mask.nonzero().flatten().tolist()


def move_batch(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {key: value.to(device, non_blocking=device.type == "cuda") for key, value in batch.items()}


def autocast_context(device: torch.device):
    if device.type != "cuda":
        return nullcontext()
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.autocast("cuda", dtype=dtype)


@torch.no_grad()
def validate(model, loader, device, candidates: int, max_batches: int) -> dict[str, float]:
    model.eval()
    loss_values: dict[str, list[float]] = {}
    ades, fdes, pairwise_ades, pairwise_fdes = [], [], [], []
    for number, batch in enumerate(loader):
        if max_batches and number >= max_batches:
            break
        batch = move_batch(batch, device)
        with autocast_context(device):
            terms = model.loss_terms(batch)
            generated = model.sample_candidates(
                batch["depth"], batch["neighbors"],
                batch["neighbor_mask"], batch["point_goal"],
                num_candidates=candidates,
            )
        for name, value in terms.items():
            loss_values.setdefault(name, []).append(float(value))
        distance = (generated - batch["trajectory"][:, None]).norm(dim=-1)
        candidate_ade = distance.mean(dim=-1)
        best = candidate_ade.argmin(dim=1)
        rows = torch.arange(len(best), device=device)
        ades.extend(candidate_ade[rows, best].float().cpu().tolist())
        fdes.extend(distance[rows, best, -1].float().cpu().tolist())
        pairwise_ade, pairwise_fde = model.pairwise_diversity(generated)
        pairwise_ades.extend(pairwise_ade.float().cpu().tolist())
        pairwise_fdes.extend(pairwise_fde.float().cpu().tolist())
    if not loss_values:
        raise ValueError("Validation loader produced no batches")
    return {
        **{name: float(np.mean(values)) for name, values in loss_values.items()},
        "best_ade": float(np.mean(ades)),
        "best_fde": float(np.mean(fdes)),
        "pairwise_ade": float(np.mean(pairwise_ades)),
        "pairwise_fde": float(np.mean(pairwise_fdes)),
    }


def train(config: dict[str, Any]) -> Path:
    seed = int(config["seed"])
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.set_float32_matmul_precision("high")
    device = torch.device(config["device"] if config["device"] != "cuda" else "cuda:0")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    train_config = config["train"]
    configured_datasets = config["dataset"]
    if isinstance(configured_datasets, (str, Path)):
        configured_datasets = [configured_datasets]
    if not isinstance(configured_datasets, list) or not all(
        isinstance(path, (str, Path)) for path in configured_datasets
    ):
        raise TypeError("dataset must be a path or a list of paths")
    dataset = BEVCFMDatasetCollection([
        cfg_path(path, PROJECT_ROOT) for path in configured_datasets
    ])
    configured_depth_range = float(config["model"]["depth_max_range"])
    dataset_depth_range = float(dataset.meta["depth_max_range"])
    if abs(configured_depth_range - dataset_depth_range) > 1.0e-6:
        raise ValueError(
            f"Model depth_max_range={configured_depth_range} does not match "
            f"datasets={dataset_depth_range}"
        )
    train_ids, validation_ids = split_episode_indices(
        dataset.sample_index, float(train_config["validation_ratio"]), seed
    )
    workers = int(train_config["num_workers"])
    options = {
        "num_workers": workers,
        "pin_memory": bool(train_config["pin_memory"]) and device.type == "cuda",
        "persistent_workers": bool(train_config["persistent_workers"]) and workers > 0,
    }
    if workers: options["prefetch_factor"] = int(train_config["prefetch_factor"])
    batch_size = int(train_config["batch_size"])
    train_loader = DataLoader(Subset(dataset, train_ids), batch_size=batch_size, shuffle=True, drop_last=True, **options)
    val_loader = DataLoader(Subset(dataset, validation_ids), batch_size=batch_size, shuffle=False, **options)
    model = BEVCFMTrajectoryPolicy(**config["model"]).to(device)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=float(train_config["learning_rate"]), weight_decay=float(train_config["weight_decay"]))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=int(train_config["epochs"]), eta_min=float(train_config["learning_rate"]) * 0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and not torch.cuda.is_bf16_supported())
    run_dir = cfg_path(config["output_dir"], PROJECT_ROOT) / f"{datetime.now():%Y%m%d_%H%M%S}"
    (run_dir / "checkpoints").mkdir(parents=True)
    wandb_run = None
    if config["wandb"]["enabled"]:
        import wandb
        wandb_run = wandb.init(project=config["wandb"]["project"], name=config["wandb"]["name"] or f"bev_cfm_{run_dir.name}", dir=str(run_dir), config=config)
    accumulation = int(train_config["gradient_accumulation_steps"])
    best_ade = float("inf")
    print(
        f"[BEV-CFM] run={run_dir} datasets={len(dataset.datasets)} "
        f"episodes={dataset.num_episodes:,} train={len(train_ids):,} "
        f"val={len(validation_ids):,} batch={batch_size} "
        f"accumulation={accumulation} "
        f"training_candidates={model.training_candidates}"
    )
    global_step = 0
    for epoch in range(1, int(train_config["epochs"]) + 1):
        model.train(); optimizer.zero_grad(set_to_none=True)
        train_term_sums: dict[str, float] = {}
        for number, batch in enumerate(train_loader, 1):
            batch = move_batch(batch, device)
            with autocast_context(device):
                terms = model.loss_terms(batch)
                loss = terms["total"]
            scaler.scale(loss / accumulation).backward()
            if number % accumulation == 0 or number == len(train_loader):
                scaler.unscale_(optimizer); nn.utils.clip_grad_norm_(trainable, float(train_config["gradient_clip"]))
                scaler.step(optimizer); scaler.update(); optimizer.zero_grad(set_to_none=True); global_step += 1
            for name, value in terms.items():
                train_term_sums[name] = train_term_sums.get(name, 0.0) + float(
                    value.detach()
                )
        scheduler.step()
        metrics = validate(model, val_loader, device, int(train_config["validation_candidates"]), int(train_config["validation_batches"]))
        train_terms = {
            name: value / len(train_loader)
            for name, value in train_term_sums.items()
        }
        train_loss = train_terms["total"]
        w = model.architecture()
        ws = w["speed_loss_weight"]
        wa = w["angular_loss_weight"]
        wla = w["linear_acceleration_loss_weight"]
        waa = w["angular_acceleration_loss_weight"]
        wsm = w["smoothness_loss_weight"]
        wwta = w["wta_loss_weight"]
        wdiv = w["diversity_loss_weight"]
        wp = w["progress_loss_weight"]
        wb = w["backward_loss_weight"]
        wth = w["terminal_heading_loss_weight"]
        wpt = w["persistent_turn_loss_weight"]
        print(
            f"[BEV-CFM] epoch={epoch:03d} train={train_loss:.6f} "
            f"val={metrics['total']:.6f} flow={metrics['flow']:.6f} "
            f"wta={metrics['wta']:.4f}*{wwta}={metrics['wta']*wwta:.4f} "
            f"div={metrics['diversity']:.4f}*{wdiv}={metrics['diversity']*wdiv:.4f} "
            f"kin(speed={metrics['speed']:.4f}*{ws}={metrics['speed']*ws:.4f}, "
            f"angular={metrics['angular']:.4f}*{wa}={metrics['angular']*wa:.4f}, "
            f"lin_acc={metrics['linear_acceleration']:.4f}*{wla}={metrics['linear_acceleration']*wla:.4f}, "
            f"ang_acc={metrics['angular_acceleration']:.4f}*{waa}={metrics['angular_acceleration']*waa:.4f}, "
            f"smooth={metrics['smoothness']:.4f}*{wsm}={metrics['smoothness']*wsm:.4f}) "
            f"nav(progress={metrics['progress']:.4f}*{wp}={metrics['progress']*wp:.4f}, "
            f"backward={metrics['backward']:.4f}*{wb}={metrics['backward']*wb:.4f}, "
            f"heading={metrics['terminal_heading']:.4f}*{wth}={metrics['terminal_heading']*wth:.4f}, "
            f"turn={metrics['persistent_turn']:.4f}*{wpt}={metrics['persistent_turn']*wpt:.4f}) "
            f"ADE={metrics['best_ade']:.4f}m FDE={metrics['best_fde']:.4f}m "
            f"pairwise_ADE={metrics['pairwise_ade']:.4f}m "
            f"pairwise_FDE={metrics['pairwise_fde']:.4f}m"
        )
        checkpoint = model.checkpoint() | {"epoch": epoch, "global_step": global_step, "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict()}
        path = run_dir / "checkpoints" / f"bev_cfm_epoch{epoch:04d}.pt"
        if epoch % int(train_config["save_every"]) == 0: torch.save(checkpoint, path)
        if metrics["best_ade"] < best_ade:
            best_ade = metrics["best_ade"]
            torch.save(checkpoint, run_dir / "checkpoints" / "bev_cfm_best.pt")
        if wandb_run is not None:
            weighted = {
                "wta": (metrics["wta"] * wwta, train_terms["wta"] * wwta),
                "diversity": (
                    metrics["diversity"] * wdiv,
                    train_terms["diversity"] * wdiv,
                ),
                "speed": (metrics["speed"] * ws, train_terms["speed"] * ws),
                "angular": (metrics["angular"] * wa, train_terms["angular"] * wa),
                "linear_acceleration": (metrics["linear_acceleration"] * wla, train_terms["linear_acceleration"] * wla),
                "angular_acceleration": (metrics["angular_acceleration"] * waa, train_terms["angular_acceleration"] * waa),
                "smoothness": (metrics["smoothness"] * wsm, train_terms["smoothness"] * wsm),
                "progress": (metrics["progress"] * wp, train_terms["progress"] * wp),
                "backward": (metrics["backward"] * wb, train_terms["backward"] * wb),
                "terminal_heading": (metrics["terminal_heading"] * wth, train_terms["terminal_heading"] * wth),
                "persistent_turn": (metrics["persistent_turn"] * wpt, train_terms["persistent_turn"] * wpt),
            }
            wandb_run.log({
                "epoch": epoch,
                **{f"train/{name}": value for name, value in train_terms.items()},
                **{f"train/weighted_{name}": value for name, (_, value) in weighted.items()},
                **{
                    f"validation/{name}": value
                    for name, value in metrics.items()
                    if name not in {
                        "best_ade", "best_fde", "pairwise_ade", "pairwise_fde"
                    }
                },
                **{f"validation/weighted_{name}": value for name, (value, _) in weighted.items()},
                "validation/best_ADE_m": metrics["best_ade"],
                "validation/best_FDE_m": metrics["best_fde"],
                "validation/pairwise_ADE_m": metrics["pairwise_ade"],
                "validation/pairwise_FDE_m": metrics["pairwise_fde"],
                "train/lr": scheduler.get_last_lr()[0],
            }, step=global_step)
    if wandb_run is not None: wandb_run.finish()
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="CrowdSim/config/train/bev_cfm.yaml")
    args = parser.parse_args()
    train(load_config(cfg_path(args.config, PROJECT_ROOT)))


if __name__ == "__main__":
    main()
