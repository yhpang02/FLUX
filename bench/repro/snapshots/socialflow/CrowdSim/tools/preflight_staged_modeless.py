"""Real-data A/B1/B2 updates and modeless contract checks before long training."""

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import default_collate

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from CrowdSim.flux.models.modeless_contract import verify_modeless
from CrowdSim.flux.models.modeless_policy import (
    configure_training,
    create_modeless_policy,
    generate_trajectories,
    load_pretrained,
    pedestrian_losses,
    rgbd_tail_modules,
    training_losses,
)
from CrowdSim.flux.train_modeless_pedestrian import autocast, weighted_loss
from CrowdSim.navdp.pedestrian_dataset import PedestrianDataset
from CrowdSim.utils.config_loader import load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("dataset", "flux-root", "pretrained", "output"):
        parser.add_argument("--" + key, required=True)
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(42)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    config = load_config(ROOT / "CrowdSim/config/train/flux_staged_training.yaml")
    groups = {}
    for path in sorted(Path(args.dataset).glob("**/navdp_offline_*.pt")):
        groups.setdefault(path.name.split("_speed_")[0], path)
    paths = list(groups.values())
    payloads = [
        torch.load(str(p), map_location="cpu", weights_only=False, mmap=True)
        for p in paths
    ]
    data = PedestrianDataset(PedestrianDataset._join_shards(payloads, paths))
    selected = []
    for ei in range(len(data.episodes)):
        ids = (data.sample_index[:, 0] == ei).nonzero().flatten().tolist()
        selected.extend(ids[:8])
    samples = [data[i] for i in selected]
    batch = default_collate([samples[i % len(samples)] for i in range(args.batch_size)])
    model = create_modeless_policy(args.flux_root, device="cuda")
    load_report = load_pretrained(model, args.pretrained)
    report = {
        "contract": verify_modeless(model, batch),
        "input_keys": sorted(batch),
        "loaded": load_report,
        "batch_size": args.batch_size,
        "torch": torch.__version__,
        "stages": {},
    }
    model.pedestrian_interaction.configure_loss(
        delta_units="velocity",
        prediction_dt=float(data.metadata["camera_local_trajectory_prediction_dt"]),
        current_beta=1.0,
        delta_beta=0.5,
    )
    for stage in ("A", "B1", "B2"):
        settings = config["stages"][stage]
        params = configure_training(
            model,
            pedestrian_only=settings["pedestrian_only"],
            freeze_pedestrians=settings["generator_only"],
        )
        tail = [
            p
            for m in rgbd_tail_modules(model)
            for p in m.parameters()
            if p.requires_grad
        ]
        ped = [p for p in model.pedestrian_interaction.parameters() if p.requires_grad]
        special = {id(p) for p in tail + ped}
        candidates = [
            ([p for p in params if id(p) not in special], settings["learning_rate"]),
            (ped, settings["pedestrian_learning_rate"]),
            (tail, settings["rgbd_tail_learning_rate"]),
        ]
        optimizer = torch.optim.AdamW(
            [{"params": p, "lr": lr} for p, lr in candidates if p], weight_decay=1e-4
        )
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        for step in range(2):
            optimizer.zero_grad(set_to_none=True)
            with autocast(torch.device("cuda")):
                losses = (
                    pedestrian_losses(model, batch)
                    if stage == "A"
                    else training_losses(
                        model, batch, supervise_pedestrians=stage == "B2"
                    )
                )
                loss = weighted_loss(losses, config["pedestrian"])
            assert bool(torch.isfinite(loss))
            loss.backward()
            if stage == "A":
                assert model.action_head.weight.grad is None
            if stage == "B1":
                assert all(
                    p.grad is None for p in model.pedestrian_interaction.parameters()
                )
                assert all(p.grad is None for p in model.rgbd_encoder.parameters())
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optimizer.step()
        model.zero_grad(set_to_none=True)
        checkpoint = out / f"{stage}.pt"
        torch.save({"model": model.state_dict()}, str(checkpoint))
        load_pretrained(model, str(checkpoint))
        report["stages"][stage] = {
            "losses": {k: float(v.detach()) for k, v in losses.items()},
            "trainable_parameters": sum(p.numel() for p in params),
            "peak_allocated_mb": torch.cuda.max_memory_allocated() / 2**20,
            "peak_reserved_mb": torch.cuda.max_memory_reserved() / 2**20,
        }
        print(stage, json.dumps(report["stages"][stage]), flush=True)
        del optimizer, loss, losses
    model.eval()
    with autocast(torch.device("cuda")):
        trajectories = generate_trajectories(
            model, default_collate(samples[:2]), candidates=2
        )
    assert bool(torch.isfinite(trajectories).all())
    report["inference_shape"] = list(trajectories.shape)
    (out / "preflight.json").write_text(json.dumps(report, indent=2))
    print("STAGED_MODELESS_PREFLIGHT_PASSED", flush=True)


if __name__ == "__main__":
    main()
