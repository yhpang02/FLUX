"""Controlled short-run loss calibration on common train/held-out samples."""

import argparse
import gc
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from CrowdSim.flux.models.modeless_policy import (
    configure_training,
    create_modeless_policy,
    load_pretrained,
    pedestrian_losses,
    rgbd_tail_modules,
    set_training,
)
from CrowdSim.flux.models.official_policy import prepare_inputs
from CrowdSim.flux.train_modeless_pedestrian import (
    autocast,
    split_episodes,
    validation_subset,
)
from CrowdSim.navdp.pedestrian_dataset import PedestrianDataset

ARMS = [
    {
        "name": "raw_baseline",
        "units": "displacement",
        "current": 0.2,
        "motion": 1.0,
        "exist": 0.075,
        "beta": 1.0,
    },
    {
        "name": "velocity_m05_e03",
        "units": "velocity",
        "current": 1.0,
        "motion": 0.5,
        "exist": 0.3,
        "beta": 0.5,
    },
    {
        "name": "velocity_m1_e03",
        "units": "velocity",
        "current": 1.0,
        "motion": 1.0,
        "exist": 0.3,
        "beta": 0.5,
    },
    {
        "name": "velocity_m2_e03",
        "units": "velocity",
        "current": 1.0,
        "motion": 2.0,
        "exist": 0.3,
        "beta": 0.5,
    },
    {
        "name": "velocity_m1_e01",
        "units": "velocity",
        "current": 1.0,
        "motion": 1.0,
        "exist": 0.1,
        "beta": 0.5,
    },
    {
        "name": "velocity_m1_e1",
        "units": "velocity",
        "current": 1.0,
        "motion": 1.0,
        "exist": 1.0,
        "beta": 0.5,
    },
]


def configure_loss(model, arm, dt):
    model.pedestrian_interaction.configure_loss(
        delta_units=arm["units"],
        prediction_dt=dt,
        current_beta=1.0,
        delta_beta=arm["beta"],
    )


def total(losses, arm):
    return (
        arm["current"] * losses["ped_current"]
        + arm["motion"] * losses["ped_delta"]
        + arm["exist"] * losses["ped_exist"]
    )


def forward(model, batch):
    images, depths, _ = prepare_inputs(batch, 5.0)
    return model.pedestrian_interaction.predict_pedestrians(
        model.rgbd_encoder(images, depths)
    )


def losses_for(model, prediction, exist, batch):
    return model.pedestrian_interaction.matched_losses(
        prediction,
        exist,
        batch["gt_ped_future"],
        batch["ped_future_mask"],
        batch["ped_label_valid"],
        batch["gt_ped_current"],
        batch["ped_current_mask"],
        batch["gt_ped_delta"],
        batch["ped_delta_mask"],
    )


def probe_gradients(model, batches, dt):
    set_training(model)
    ped = model.pedestrian_interaction
    token = (
        [ped.ped_queries]
        + list(ped.ped_cross_attention.parameters())
        + list(ped.ped_norm.parameters())
    )
    tail = [p for m in rgbd_tail_modules(model) for p in m.parameters()]
    records = []
    for batch in batches:
        with autocast(torch.device("cuda")):
            _, prediction, exist = forward(model, batch)
            configure_loss(model, ARMS[0], dt)
            raw = losses_for(model, prediction, exist, batch)
            configure_loss(model, ARMS[2], dt)
            velocity = losses_for(model, prediction, exist, batch)
        record = {}
        vectors = {}
        for key, loss in [
            ("current", raw["ped_current"]),
            ("exist", raw["ped_exist"]),
            ("raw_delta", raw["ped_delta"]),
            ("velocity", velocity["ped_delta"]),
        ]:
            gradients = torch.autograd.grad(
                loss, token + tail, retain_graph=True, allow_unused=True
            )

            def norm(gs):
                return math.sqrt(
                    sum(float(g.float().square().sum()) for g in gs if g is not None)
                )

            record[key] = {
                "loss": float(loss.detach()),
                "token_grad_norm": norm(gradients[: len(token)]),
                "tail_grad_norm": norm(gradients[len(token) :]),
            }
            vectors[key] = torch.cat(
                [
                    g.detach().float().flatten()
                    if g is not None
                    else torch.zeros_like(p).flatten()
                    for g, p in zip(gradients[: len(token)], token)
                ]
            )
        for first, second in [
            ("current", "velocity"),
            ("current", "exist"),
            ("velocity", "exist"),
        ]:
            record[first + "_" + second + "_cosine"] = float(
                torch.nn.functional.cosine_similarity(
                    vectors[first], vectors[second], dim=0
                )
            )
        records.append(record)
    return records


@torch.no_grad()
def evaluate(model, loader, dt):
    model.eval()
    tracks = []
    det = {str(g): {"tp": 0, "fp": 0, "fn": 0} for g in (0.5, 1.0, 2.0)}
    count_errors = []
    empty = 0
    false_empty = 0
    all_gt = 0
    for batch in loader:
        with autocast(torch.device("cuda")):
            _, pred, exist = forward(model, batch)
        cur = pred["current"].float().cpu()
        fut = pred["future"].float().cpu()
        delta = pred["delta"].float().cpu()
        prob = exist.float().sigmoid().cpu()
        gtcur = batch["gt_ped_current"]
        gtfut = batch["gt_ped_future"]
        mask = batch["ped_future_mask"]
        current_mask = batch["ped_current_mask"]
        for b in range(len(cur)):
            ids = current_mask[b].nonzero().flatten()
            present = (prob[b] >= 0.5).nonzero().flatten()
            count_errors.append(abs(len(ids) - len(present)))
            all_gt += len(ids)
            if not len(ids):
                empty += 1
                false_empty += int(len(present) > 0)
            for gate, counts in det.items():
                tp = 0
                if len(ids) and len(present):
                    distances = torch.cdist(cur[b, present], gtcur[b, ids])
                    # Large invalid-edge penalty prioritizes valid match count.
                    costs = distances.numpy().copy()
                    costs[costs > float(gate)] = 1000.0
                    r, c = linear_sum_assignment(costs)
                    tp = int((distances[r, c] <= float(gate)).sum())
                counts["tp"] += tp
                counts["fp"] += len(present) - tp
                counts["fn"] += len(ids) - tp
            if not len(ids):
                continue
            costs = torch.stack(
                [
                    (fut[b, :, mask[b, j]] - gtfut[b, j, mask[b, j]])
                    .abs()
                    .mean((-1, -2))
                    if bool(mask[b, j].any())
                    else torch.zeros(len(cur[b]))
                    for j in ids
                ],
                1,
            )
            costs += (cur[b, :, None] - gtcur[b, ids][None]).abs().mean(-1)
            rows, cols = linear_sum_assignment(costs.numpy())
            for query, column in zip(rows.tolist(), cols.tolist()):
                j = int(ids[column])
                current_error = float((cur[b, query] - gtcur[b, j]).norm())
                valid = mask[b, j]
                if not bool(valid.any()):
                    continue
                errors = (fut[b, query, valid] - gtfut[b, j, valid]).norm(dim=-1)
                stationary = (cur[b, query] - gtfut[b, j, valid]).norm(dim=-1)
                displacement_error = (
                    (fut[b, query, valid] - cur[b, query])
                    - (gtfut[b, j, valid] - gtcur[b, j])
                ).norm(dim=-1)
                motion_mask = batch["ped_delta_mask"][b, j]
                velocity_error = (
                    delta[b, query, motion_mask]
                    - batch["gt_ped_delta"][b, j, motion_mask]
                ) / dt
                path = float(
                    batch["gt_ped_delta"][b, j, motion_mask].norm(dim=-1).sum()
                )
                tracks.append(
                    {
                        "current_m": current_error,
                        "ade_m": float(errors.mean()),
                        "fde_m": float(errors[-1]),
                        "stationary_ade_m": float(stationary.mean()),
                        "motion_ade_m": float(displacement_error.mean()),
                        "velocity_rmse_mps": float(
                            velocity_error.square().mean().sqrt()
                        ),
                        "moving": path >= 0.5,
                    }
                )
    for values in det.values():
        values["precision"] = values["tp"] / max(1, values["tp"] + values["fp"])
        values["recall"] = values["tp"] / max(1, values["tp"] + values["fn"])
        values["f1"] = (
            2 * values["tp"] / max(1, 2 * values["tp"] + values["fp"] + values["fn"])
        )
    keys = [
        "current_m",
        "ade_m",
        "fde_m",
        "stationary_ade_m",
        "motion_ade_m",
        "velocity_rmse_mps",
    ]

    def summary(rows):
        return {k: sum(r[k] for r in rows) / len(rows) if rows else None for k in keys}

    return {
        "all": summary(tracks),
        "moving": summary([r for r in tracks if r["moving"]]),
        "tracks": len(tracks),
        "moving_tracks": sum(r["moving"] for r in tracks),
        "gt_count": all_gt,
        "detection": det,
        "count_mae": sum(count_errors) / len(count_errors),
        "empty_samples": empty,
        "empty_false_positive_rate": false_empty / max(1, empty),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("dataset", "flux-root", "pretrained", "output"):
        parser.add_argument("--" + key, required=True)
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--validation-samples", type=int, default=600)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--arms", default="all")
    parser.add_argument("--skip-probe", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    data = PedestrianDataset(args.dataset)
    dt = float(data.metadata["camera_local_trajectory_prediction_dt"])
    # Fixed split/validation seed across repetitions; only training stream and initialization vary.
    train_ids, val_ids = split_episodes(
        data.sample_index, 0.1, 42, data.validation_groups
    )
    val_ids = validation_subset(
        data.sample_index, val_ids, data.validation_groups, args.validation_samples, 991
    )
    order = torch.randperm(
        len(train_ids), generator=torch.Generator().manual_seed(args.seed + 83)
    ).tolist()
    stream = [train_ids[i] for i in order[: args.steps * args.batch_size]]
    assert not set(data.sample_index[stream, 0].tolist()) & set(
        data.sample_index[val_ids, 0].tolist()
    )
    manifest = {
        "args": vars(args),
        "prediction_dt": dt,
        "train_ids": stream,
        "validation_ids": val_ids,
        "validation_scene_counts": {
            g: sum(
                data.validation_groups[int(data.sample_index[i, 0])] == g
                for i in val_ids
            )
            for g in sorted(set(data.validation_groups))
        },
    }
    manifest["indices_sha256"] = hashlib.sha256(
        json.dumps([stream, val_ids]).encode()
    ).hexdigest()
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    model = create_modeless_policy(args.flux_root, device="cuda")
    load_pretrained(model, args.pretrained)
    params = configure_training(model, pedestrian_only=True)
    initial = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    def loader(ids, batch=args.batch_size):
        return DataLoader(
            Subset(data, ids),
            batch_size=batch,
            shuffle=False,
            num_workers=4,
            pin_memory=True,
            generator=torch.Generator().manual_seed(771),
        )

    val_loader = loader(val_ids, 32)

    def optimizer():
        tail = [p for m in rgbd_tail_modules(model) for p in m.parameters()]
        tid = {id(p) for p in tail}
        return torch.optim.AdamW(
            [
                {"params": [p for p in params if id(p) not in tid], "lr": 5e-5},
                {"params": tail, "lr": 5e-6},
            ],
            weight_decay=1e-4,
        )

    if not args.skip_probe:
        probe_batches = list(loader(stream[: 4 * args.batch_size]))
        velocity = torch.cat(
            [b["gt_ped_delta"][b["ped_delta_mask"]] / dt for b in probe_batches]
        )
        (out / "target_scales.json").write_text(
            json.dumps(
                {
                    "velocity_abs_coordinate_quantiles": torch.quantile(
                        velocity.abs().flatten(), torch.tensor([0.5, 0.9, 0.99])
                    ).tolist(),
                    "speed_quantiles": torch.quantile(
                        velocity.norm(dim=-1), torch.tensor([0.5, 0.9, 0.99])
                    ).tolist(),
                    "zero_fraction": float(
                        (velocity.norm(dim=-1) < 1e-6).float().mean()
                    ),
                },
                indent=2,
            )
        )
        cold = probe_gradients(model, probe_batches[:1], dt)
        configure_loss(model, ARMS[2], dt)
        opt = optimizer()
        set_training(model)
        for batch in loader(stream[: 10 * args.batch_size]):
            opt.zero_grad(set_to_none=True)
            with autocast(torch.device("cuda")):
                losses = pedestrian_losses(model, batch)
                loss = total(losses, ARMS[2])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            opt.step()
        warm = probe_gradients(model, probe_batches, dt)
        (out / "gradient_probe.json").write_text(
            json.dumps({"cold": cold, "after_common_10_step_warmup": warm}, indent=2)
        )
        print("GRADIENT_PROBE_COMPLETE", flush=True)
        del opt, probe_batches
    selected = (
        ARMS
        if args.arms == "all"
        else [a for a in ARMS if a["name"] in args.arms.split(",")]
    )
    results = []
    for arm in selected:
        model.load_state_dict(initial, strict=True)
        model.zero_grad(set_to_none=True)
        configure_loss(model, arm, dt)
        set_training(model)
        torch.manual_seed(args.seed + 123)
        opt = optimizer()
        start = time.monotonic()
        sums = {k: 0.0 for k in ("ped_current", "ped_delta", "ped_exist")}
        for step, batch in enumerate(loader(stream), 1):
            opt.zero_grad(set_to_none=True)
            with autocast(torch.device("cuda")):
                losses = pedestrian_losses(model, batch)
                loss = total(losses, arm)
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError(arm)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            opt.step()
            for k, v in losses.items():
                sums[k] += float(v.detach())
            if step % 40 == 0:
                print(
                    json.dumps(
                        {
                            "arm": arm["name"],
                            "step": step,
                            "mean_losses": {k: v / step for k, v in sums.items()},
                        }
                    ),
                    flush=True,
                )
        model.zero_grad(set_to_none=True)
        metrics = evaluate(model, val_loader, dt)
        result = {
            "arm": arm,
            "seed": args.seed,
            "steps": args.steps,
            "elapsed_s": time.monotonic() - start,
            "metrics": metrics,
        }
        results.append(result)
        (out / "results.json").write_text(json.dumps(results, indent=2))
        torch.save(
            {"model": model.state_dict(), "arm": arm, "metrics": metrics},
            str(out / (arm["name"] + ".pt")),
        )
        print("RESULT " + json.dumps(result), flush=True)
        del opt
        gc.collect()
        torch.cuda.empty_cache()
    print("CALIBRATION_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
