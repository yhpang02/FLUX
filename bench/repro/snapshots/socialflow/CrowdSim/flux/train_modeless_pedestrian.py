"""Train a modeless visual action flow with pedestrian-trajectory supervision."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import subprocess
import sys
from collections import Counter, defaultdict
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from CrowdSim.flux.models.modeless_contract import verify_modeless
from CrowdSim.flux.models.modeless_policy import (
    SCHEMA,
    configure_training,
    create_modeless_policy,
    generate_trajectories,
    load_pretrained,
    pedestrian_losses,
    rgbd_tail_modules,
    set_training,
    training_losses,
)
from CrowdSim.flux.pedestrian_diagnostics import (
    collect_diagnostics,
    select_diagnostic_ids,
)
from CrowdSim.flux.pedestrian_metrics import PedestrianMetrics
from CrowdSim.flux.training.staged_checkpoint import EpochSampler, save_checkpoint
from CrowdSim.navdp.navdp_dataset import ACTION_SCALE
from CrowdSim.navdp.pedestrian_dataset import PedestrianDataset
from CrowdSim.utils.config_loader import cfg_path, load_config

TRAINING_CONTRACT = "staged_modeless_training_v5"


def split_episodes(index, ratio, seed, episode_groups=None):
    """Split independently within each scene, without sharing episodes."""
    if not 0 < ratio < 1:
        raise ValueError("validation_ratio must be in (0,1)")
    buckets = defaultdict(list)
    for episode in index[:, 0].unique(sorted=True).tolist():
        buckets[
            episode_groups[episode] if episode_groups is not None else "all"
        ].append(episode)
    rng = torch.Generator().manual_seed(seed)
    held_out = []
    for group, episodes in sorted(buckets.items()):
        if len(episodes) < 2:
            raise ValueError(
                f"Scene {group} needs at least two episodes for train/validation"
            )
        order = torch.randperm(len(episodes), generator=rng).tolist()
        count = max(1, min(len(episodes) - 1, round(len(episodes) * ratio)))
        held_out.extend(episodes[i] for i in order[:count])
    validation = torch.isin(index[:, 0], torch.tensor(held_out, dtype=index.dtype))
    return (
        ~validation
    ).nonzero().flatten().tolist(), validation.nonzero().flatten().tolist()


def validation_subset(index, ids, episode_groups, budget, seed):
    """Fixed scene-balanced subset; zero budget evaluates the entire split."""
    if budget < 0:
        raise ValueError("Validation budget must be nonnegative")
    buckets = defaultdict(list)
    for sample in ids:
        buckets[episode_groups[int(index[sample, 0])]].append(sample)
    if not buckets:
        raise ValueError("Empty validation split")
    if budget and budget < len(buckets):
        raise ValueError("Validation budget must cover every scene")
    if not budget or budget >= len(ids):
        return list(ids)
    rng = torch.Generator().manual_seed(seed)
    queues = [
        [samples[i] for i in torch.randperm(len(samples), generator=rng).tolist()]
        for _, samples in sorted(buckets.items())
    ]
    selected = []
    offset = 0
    while len(selected) < budget:
        for samples in queues:
            if offset < len(samples):
                selected.append(samples[offset])
                if len(selected) == budget:
                    return selected
        offset += 1
    return selected


def autocast(device):
    return (
        torch.autocast(
            "cuda",
            dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
        )
        if device.type == "cuda"
        else nullcontext()
    )


def weighted_loss(losses, config):
    return (
        losses.get("flow", 0.0)
        + config["lambda_exist"] * losses.get("ped_exist", 0.0)
        + config["lambda_current"] * losses.get("ped_current", 0.0)
        + config["lambda_delta"] * losses.get("ped_delta", 0.0)
    )


def dataset_identity(dataset):
    digest = hashlib.sha256(dataset.sample_index.numpy().tobytes())
    if dataset.path is not None:
        paths = (
            sorted(dataset.path.glob("**/navdp_offline_*.pt"))
            if dataset.path.is_dir()
            else [dataset.path]
        )
        for path in paths:
            stat = path.stat()
            digest.update(f"{path}:{stat.st_size}:{stat.st_mtime_ns}".encode())
    return digest.hexdigest()


@torch.no_grad()
def validate(model, loader, config, device):
    model.eval()
    pedestrian_only = bool(config["train"].get("pedestrian_only", False))
    generator_only = bool(config["train"].get("generator_only", False))
    sums = {}
    count = 0
    physical = PedestrianMetrics(float(config["pedestrian"].get("prediction_dt", 0.16)))
    devices = (
        [device.index if device.index is not None else torch.cuda.current_device()]
        if device.type == "cuda"
        else []
    )
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(int(config["seed"]) + 991)
        for batch in loader:
            with autocast(device):
                if pedestrian_only:
                    losses, ped_prediction, exist = pedestrian_losses(
                        model, batch, return_predictions=True
                    )
                else:
                    losses, ped_prediction, exist = training_losses(
                        model,
                        batch,
                        supervise_pedestrians=not generator_only,
                        return_predictions=True,
                    )
                metrics = {
                    **losses,
                    "loss": weighted_loss(losses, config["pedestrian"]),
                }
                if not pedestrian_only:
                    trajectories = generate_trajectories(
                        model,
                        batch,
                        candidates=int(config["train"]["validation_candidates"]),
                    )
                    target = torch.cumsum(
                        batch["camera_local_actions"].to(device) / ACTION_SCALE, dim=1
                    )
                    distances = (
                        (trajectories[..., :2] - target[:, None, :, :2])
                        .float()
                        .norm(dim=-1)
                    )
                    metrics.update(
                        ade=distances[:, 0].mean(),
                        fde=distances[:, 0, -1].mean(),
                        oracle_ade=distances.mean(-1).min(-1).values.mean(),
                        oracle_fde=distances[:, :, -1].min(-1).values.mean(),
                    )
            physical.update(ped_prediction, exist, batch)
            B = len(batch["camera_depth"])
            count += B
            for key, value in metrics.items():
                sums[key] = sums.get(key, 0.0) + float(value) * B
    if not count:
        raise ValueError("Empty validation split")
    result = {k: v / count for k, v in sums.items()}
    result.update(physical.result())
    if not all(v is None or math.isfinite(v) for v in result.values()):
        raise FloatingPointError(result)
    return result


def train(config, resume=None, on_run_start=None):
    seed = int(config["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device(config["device"])
    t = config["train"]
    ped = config["pedestrian"]
    if t.get("pedestrian_only", False) and t.get("generator_only", False):
        raise ValueError("Conflicting training stages")
    accumulation = int(t["gradient_accumulation_steps"])
    if (
        accumulation < 1
        or min(
            ped["lambda_exist"],
            ped["lambda_current"],
            ped["lambda_delta"],
        )
        < 0
    ):
        raise ValueError("Invalid loss/accumulation configuration")
    dataset = PedestrianDataset(
        cfg_path(config["dataset"], PROJECT_ROOT), num_queries=int(ped["num_queries"])
    )
    ped["prediction_dt"] = float(
        dataset.metadata["camera_local_trajectory_prediction_dt"]
    )
    train_ids, val_ids = split_episodes(
        dataset.sample_index,
        float(t["validation_ratio"]),
        seed,
        dataset.validation_groups,
    )
    validation_split_size = len(val_ids)
    val_ids = validation_subset(
        dataset.sample_index,
        val_ids,
        dataset.validation_groups,
        int(
            t.get(
                "validation_samples",
                int(t["validation_batches"]) * int(t["batch_size"]),
            )
        ),
        seed + 991,
    )
    validation_scene_counts = dict(
        Counter(
            dataset.validation_groups[int(dataset.sample_index[i, 0])] for i in val_ids
        )
    )
    diagnostic_interval = int(t.get("diagnostic_every_steps", 0))
    diagnostic_ids = (
        select_diagnostic_ids(dataset, val_ids) if diagnostic_interval else []
    )
    identity = dataset_identity(dataset)
    rng = torch.Generator().manual_seed(seed)
    options = {
        "batch_size": int(t["batch_size"]),
        "num_workers": int(t["num_workers"]),
        "pin_memory": device.type == "cuda",
    }
    if options["num_workers"]:
        options.update(persistent_workers=True, prefetch_factor=2)
    sampler = EpochSampler(len(train_ids), seed)
    train_loader = DataLoader(
        Subset(dataset, train_ids), sampler=sampler, generator=rng, **options
    )
    val_options = dict(
        options, batch_size=int(t.get("validation_batch_size", t["batch_size"]))
    )
    val_loader = DataLoader(
        Subset(dataset, val_ids),
        shuffle=False,
        generator=torch.Generator().manual_seed(seed + 101),
        **val_options,
    )
    model = create_modeless_policy(
        cfg_path(config["flux_root"], PROJECT_ROOT),
        device=str(device),
        integration_steps=int(t["flow_integration_steps"]),
        num_queries=int(ped["num_queries"]),
        normalization_config=cfg_path(config["normalization_config"], PROJECT_ROOT)
        if config.get("normalization_config")
        else None,
    )
    model.pedestrian_interaction.configure_loss(
        delta_units=ped.get("delta_units", "displacement"),
        prediction_dt=float(dataset.metadata["camera_local_trajectory_prediction_dt"]),
        current_beta=float(ped.get("current_beta", 1.0)),
        delta_beta=float(ped.get("delta_beta", 1.0)),
    )
    contract_report = verify_modeless(model, dataset[train_ids[0]])
    print("model_contract " + json.dumps(contract_report), flush=True)
    payload = None
    if resume:
        payload = torch.load(str(resume), map_location="cpu", weights_only=False)
        if payload.get("training_contract") != TRAINING_CONTRACT:
            raise ValueError(
                "Resume training contract changed; start a new run with the corrected losses and validation split"
            )
        if payload["schema"] != SCHEMA or payload["dataset_identity"] != identity:
            raise ValueError("Resume model/data identity mismatch")
        previous = json.loads(json.dumps(payload["config"]))
        current = json.loads(json.dumps(config))
        previous["train"].pop("epochs", None)
        current["train"].pop("epochs", None)
        if previous != current:
            raise ValueError("Resume configuration changed (only epochs may change)")
        model.load_state_dict(payload["model"], strict=True)
    elif config.get("pretrained_checkpoint"):
        print(
            "warm_start",
            load_pretrained(
                model, cfg_path(config["pretrained_checkpoint"], PROJECT_ROOT)
            ),
            flush=True,
        )
    trainable = configure_training(
        model,
        pedestrian_only=bool(t.get("pedestrian_only", False)),
        freeze_pedestrians=bool(t.get("generator_only", False)),
    )
    tail = [
        p
        for module in rgbd_tail_modules(model)
        for p in module.parameters()
        if p.requires_grad
    ]
    ped_params = [
        p for p in model.pedestrian_interaction.parameters() if p.requires_grad
    ]
    special = {id(p) for p in tail + ped_params}
    base = [p for p in trainable if id(p) not in special]
    groups = []
    for name, params, lr in (
        ("generator", base, t["learning_rate"]),
        (
            "pedestrian",
            ped_params,
            t.get("pedestrian_learning_rate", t["learning_rate"]),
        ),
        ("rgbd_tail", tail, t["rgbd_tail_learning_rate"]),
    ):
        if params:
            groups.append({"params": params, "lr": float(lr), "name": name})
    assert {id(p) for g in groups for p in g["params"]} == {id(p) for p in trainable}
    optimizer = torch.optim.AdamW(groups, weight_decay=float(t["weight_decay"]))
    enabled = device.type == "cuda" and not torch.cuda.is_bf16_supported()
    scaler = (
        torch.amp.GradScaler("cuda", enabled=enabled)
        if hasattr(torch.amp, "GradScaler")
        else torch.cuda.amp.GradScaler(enabled=enabled)
    )
    start, global_step, best = 1, 0, float("inf")
    resume_batch = 0
    if payload:
        optimizer.load_state_dict(payload["optimizer"])
        scaler.load_state_dict(payload["scaler"])
        start = payload["epoch"] + int(payload["epoch_complete"])
        resume_batch = 0 if payload["epoch_complete"] else payload["next_batch"]
        global_step = payload["global_step"]
        best = payload["best"]
        torch.set_rng_state(payload["torch_rng"])
        rng.set_state(payload["loader_rng"])
        random.setstate(payload["python_rng"])
        np.random.set_state(payload["numpy_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state_all(payload["cuda_rng"])
        run = Path(resume).resolve().parent
    else:
        run = cfg_path(config["output_dir"], PROJECT_ROOT) / datetime.now(
            timezone.utc
        ).strftime("%Y%m%d_%H%M%S_%f_modeless_pedestrian")
        run.mkdir(parents=True, exist_ok=False)
    manifest = {
        "schema": SCHEMA,
        "model_contract": contract_report,
        "training_contract": TRAINING_CONTRACT,
        "config": config,
        "dataset_identity": identity,
        "train_samples": len(train_ids),
        "validation_samples": len(val_ids),
        "validation_split_samples": validation_split_size,
        "validation_scene_counts": validation_scene_counts,
        "validation_sample_ids": val_ids,
        "torch": torch.__version__,
        "source_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True
        ).strip(),
        "source_status": subprocess.check_output(
            ["git", "status", "--short"], cwd=PROJECT_ROOT, text=True
        ),
    }
    source_paths = [
        "CrowdSim/flux/train_modeless_pedestrian.py",
        "CrowdSim/flux/models/modeless_contract.py",
        "CrowdSim/flux/pedestrian_metrics.py",
        "CrowdSim/flux/training/staged_checkpoint.py",
        "CrowdSim/flux/pedestrian_diagnostics.py",
        "CrowdSim/flux/models/modeless_policy.py",
        "CrowdSim/flux/models/pedestrian_interaction.py",
        "CrowdSim/flux/models/official_policy.py",
        "CrowdSim/navdp/pedestrian_dataset.py",
        "CrowdSim/navdp/navdp_dataset.py",
        "CrowdSim/flux/bench_sensor_profile.py",
        "CrowdSim/utils/config_loader.py",
    ]
    sources = {path: (PROJECT_ROOT / path).read_text() for path in source_paths}
    manifest["source_sha256"] = {
        path: hashlib.sha256(text.encode()).hexdigest()
        for path, text in sources.items()
    }
    suffix = f"resume_epoch_{start}" if payload else "initial"
    (run / f"source_snapshot_{suffix}.json").write_text(json.dumps(sources, indent=2))
    (run / f"manifest_{suffix}.json").write_text(json.dumps(manifest, indent=2))
    print(
        json.dumps(
            {
                "run": str(run),
                "train": len(train_ids),
                "validation": len(val_ids),
                "schema": SCHEMA,
            }
        ),
        flush=True,
    )
    if on_run_start is not None:
        on_run_start(run)
    if diagnostic_ids and not payload:
        diagnostic_dir = run / "pedestrian_diagnostics"
        diagnostic_dir.mkdir(exist_ok=True)
        with autocast(device):
            before = collect_diagnostics(model, dataset, diagnostic_ids, 0)
        (diagnostic_dir / "before.json").write_text(json.dumps(before))
    for epoch in range(start, int(t["epochs"]) + 1):
        set_training(model)
        optimizer.zero_grad(set_to_none=True)
        skip_batches = resume_batch if epoch == start else 0
        sampler.set_epoch(
            epoch, min(len(train_ids), skip_batches * int(t["batch_size"]))
        )
        keys = (
            ["loss"]
            if t.get("generator_only", False)
            else ["ped_exist", "ped_current", "ped_delta", "loss"]
        )
        if not t.get("pedestrian_only", False):
            keys.append("flow")
        totals = {key: 0.0 for key in keys}
        seen = 0
        if skip_batches:
            totals = payload["totals"]
            seen = payload["seen"]
        window_samples = 0
        for relative_i, batch in enumerate(train_loader):
            i = relative_i + skip_batches
            updated = False
            B = len(batch["camera_local_actions"])
            with autocast(device):
                losses = (
                    pedestrian_losses(model, batch)
                    if t.get("pedestrian_only", False)
                    else training_losses(
                        model,
                        batch,
                        supervise_pedestrians=not t.get("generator_only", False),
                    )
                )
                loss = weighted_loss(losses, ped)
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError(f"Nonfinite loss at epoch {epoch}, batch {i}")
            # Sum sample gradients, normalize each complete or partial window.
            scaler.scale(loss * B).backward()
            window_samples += B
            if (i + 1) % accumulation == 0 or relative_i + 1 == len(train_loader):
                scaler.unscale_(optimizer)
                for parameter in trainable:
                    if parameter.grad is not None:
                        parameter.grad.div_(window_samples)
                torch.nn.utils.clip_grad_norm_(
                    trainable, float(t["gradient_clip"]), error_if_nonfinite=True
                )
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                updated = True
                window_samples = 0
                if diagnostic_ids and global_step % diagnostic_interval == 0:
                    diagnostic_dir = run / "pedestrian_diagnostics"
                    diagnostic_dir.mkdir(exist_ok=True)
                    with autocast(device):
                        diagnostic = collect_diagnostics(
                            model, dataset, diagnostic_ids, global_step
                        )
                    (diagnostic_dir / f"step_{global_step:07d}.json").write_text(
                        json.dumps(diagnostic)
                    )
                    temporary = run / "preview.tmp"
                    torch.save(
                        {
                            "schema": SCHEMA,
                            "model": model.state_dict(),
                            "config": config,
                            "global_step": global_step,
                            "epoch": epoch,
                        },
                        str(temporary),
                    )
                    temporary.replace(run / "preview.pt")
                    print(
                        json.dumps(
                            {
                                "diagnostic_step": global_step,
                                "ped_ade_m": diagnostic["mean_ade_m"],
                                "ped_fde_m": diagnostic["mean_fde_m"],
                            }
                        ),
                        flush=True,
                    )
                    set_training(model)
            seen += B
            for key, value in {**losses, "loss": loss}.items():
                totals[key] += float(value.detach()) * B
            if i == 0 or (i + 1) % int(t["log_every_batches"]) == 0:
                print(
                    json.dumps(
                        {
                            "epoch": epoch,
                            "batch": i + 1,
                            "step": global_step,
                            **{k: v / seen for k, v in totals.items()},
                        }
                    ),
                    flush=True,
                )
            interval = int(t.get("checkpoint_every_steps", 0))
            if updated and interval and global_step % interval == 0:
                save_checkpoint(
                    run / "last.pt",
                    model=model,
                    optimizer=optimizer,
                    scaler=scaler,
                    config=config,
                    schema=SCHEMA,
                    contract=TRAINING_CONTRACT,
                    identity=identity,
                    epoch=epoch,
                    step=global_step,
                    best=best,
                    next_batch=i + 1,
                    epoch_complete=False,
                    totals=totals,
                    seen=seen,
                    worker_rng=rng,
                )
        sampler.set_epoch(epoch)
        metrics = validate(model, val_loader, config, device)
        best_key = t.get(
            "best_metric", "loss" if t.get("pedestrian_only", False) else "ade"
        )
        eligible = not t.get("selection_requires_motion_gain", False) or (
            metrics["ped_moving_stationary_gain_m"] is not None
            and metrics["ped_moving_stationary_gain_m"] > 0
        )
        improved = (
            eligible and metrics[best_key] is not None and metrics[best_key] < best
        )
        if improved:
            best = metrics[best_key]
        record = {
            "epoch": epoch,
            "global_step": global_step,
            "train": {k: v / seen for k, v in totals.items()},
            "validation": metrics,
        }
        print(json.dumps(record), flush=True)
        with (run / "metrics.jsonl").open("a") as stream:
            stream.write(json.dumps(record) + "\n")
        save_checkpoint(
            run / "last.pt",
            model=model,
            optimizer=optimizer,
            scaler=scaler,
            config=config,
            schema=SCHEMA,
            contract=TRAINING_CONTRACT,
            identity=identity,
            epoch=epoch,
            step=global_step,
            best=best,
            next_batch=0,
            epoch_complete=True,
            totals=totals,
            seen=seen,
            worker_rng=rng,
        )
        if improved:
            torch.save(
                {
                    "schema": SCHEMA,
                    "model": model.state_dict(),
                    "config": config,
                    "epoch": epoch,
                    "validation": metrics,
                },
                str(run / "best.pt"),
            )
    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default=str(
            PROJECT_ROOT / "CrowdSim/config/train/flux_modeless_pedestrian.yaml"
        ),
    )
    for name in (
        "dataset",
        "flux-root",
        "pretrained-checkpoint",
        "output-dir",
        "device",
        "resume",
    ):
        parser.add_argument("--" + name)
    for name in (
        "epochs",
        "batch-size",
        "num-workers",
        "gradient-accumulation-steps",
        "log-every-batches",
        "diagnostic-every-steps",
    ):
        parser.add_argument("--" + name, type=int)
    parser.add_argument("--pedestrian-only", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.pedestrian_only:
        config["train"]["pedestrian_only"] = True
    for key in (
        "dataset",
        "flux_root",
        "pretrained_checkpoint",
        "output_dir",
        "device",
    ):
        if getattr(args, key) is not None:
            config[key] = getattr(args, key)
    for key in (
        "epochs",
        "batch_size",
        "num_workers",
        "gradient_accumulation_steps",
        "log_every_batches",
        "diagnostic_every_steps",
    ):
        if getattr(args, key) is not None:
            config["train"][key] = getattr(args, key)
    train(config, args.resume)


if __name__ == "__main__":
    main()
