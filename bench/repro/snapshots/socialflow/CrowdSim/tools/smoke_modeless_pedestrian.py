"""Bounded real-data/model gradient smoke; does not optimize or start training."""

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import default_collate

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from CrowdSim.flux.models.modeless_policy import (
    configure_training,
    create_modeless_policy,
    generate_trajectories,
    load_pretrained,
    training_losses,
)
from CrowdSim.navdp.pedestrian_dataset import PedestrianDataset


def smoke(dataset, flux_root, checkpoint, device="cuda"):
    root = Path(dataset)
    files = sorted(root.glob("**/navdp_offline_*.pt"))
    groups = {}
    for path in files:
        groups.setdefault(path.name.split("_speed_")[0], path)
    paths = list(groups.values())[:8]
    if not paths:
        raise FileNotFoundError(dataset)
    payloads = [
        torch.load(str(p), map_location="cpu", weights_only=False, mmap=True)
        for p in paths
    ]
    data = PedestrianDataset(PedestrianDataset._join_shards(payloads, paths))
    rows = []
    for ei in range(len(data.episodes)):
        for index in (data.sample_index[:, 0] == ei).nonzero().flatten().tolist():
            ep, step = data.sample_index[index].tolist()
            if bool(data.episodes[ep]["people_visible"][step].any()):
                sample = data[index]
                if bool(sample["ped_future_mask"].any()):
                    rows.append(sample)
                    break
    if not rows:
        raise ValueError("No positive pedestrian supervision in smoke shards")
    model = create_modeless_policy(flux_root, device=device, integration_steps=2)
    load_pretrained(model, checkpoint)
    configure_training(model)
    batch = default_collate(rows[:1])
    losses = training_losses(model, batch)
    report = {
        "losses": {k: float(v.detach()) for k, v in losses.items()},
        "positive_scene_samples": len(rows),
    }
    losses["ped_current"].backward()
    report["gt_query_gradient"] = float(
        model.pedestrian_interaction.ped_queries.grad.norm()
    )
    report["gt_visual_projection_gradient"] = float(
        model.rgbd_encoder.project_layer.weight.grad.norm()
    )
    report["gt_visual_tail_gradient"] = float(
        next(model.rgbd_encoder.former_net.layers[-1].parameters()).grad.norm()
    )
    model.zero_grad(set_to_none=True)
    training_losses(model, batch)["flow"].backward()
    report["flow_query_gradient"] = float(
        model.pedestrian_interaction.ped_queries.grad.norm()
    )
    report["frozen_rgb_has_gradient"] = any(
        p.grad is not None for p in model.rgbd_encoder.rgb_model.parameters()
    )
    model.zero_grad(set_to_none=True)
    model.eval()
    trajectories = generate_trajectories(model, batch, candidates=2)
    report["inference_shape"] = list(trajectories.shape)
    assert all(
        v > 0
        for k, v in report.items()
        if k.endswith("_gradient") and k != "frozen_rgb_has_gradient"
    )
    assert not report["frozen_rgb_has_gradient"]
    assert bool(torch.isfinite(trajectories).all())
    assert all(torch.isfinite(torch.tensor(v)) for v in report["losses"].values())
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "flux-root", "checkpoint"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    print(
        json.dumps(
            smoke(args.dataset, args.flux_root, args.checkpoint, args.device), indent=2
        )
    )
