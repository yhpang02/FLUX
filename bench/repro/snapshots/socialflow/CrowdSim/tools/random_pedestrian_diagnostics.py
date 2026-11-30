"""Resample held-out pedestrian cases from saved checkpoints without restarting training."""

import argparse
import io
import json
import sys
import tarfile
import time
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from export_pedestrian_rgb_history import export

from CrowdSim.flux.models.modeless_policy import create_modeless_policy, load_pretrained
from CrowdSim.flux.pedestrian_diagnostics import (
    collect_diagnostics,
    select_diagnostic_ids,
)
from CrowdSim.flux.train_modeless_pedestrian import autocast, split_episodes
from CrowdSim.navdp.pedestrian_dataset import PedestrianDataset


def sample_ids(dataset, held_out, seed, previous):
    previous_episodes = {int(dataset.sample_index[i, 0]) for i in previous}
    eligible = [
        i for i in held_out if int(dataset.sample_index[i, 0]) not in previous_episodes
    ]
    generator = torch.Generator().manual_seed(seed)
    shuffled = [
        eligible[i] for i in torch.randperm(len(eligible), generator=generator).tolist()
    ]
    result = select_diagnostic_ids(dataset, shuffled)
    if not result:
        raise ValueError("No eligible pedestrian validation samples")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--interval", type=float, default=30)
    args = parser.parse_args()
    torch.set_num_threads(2)
    # Bounded evaluator alongside the training process, not a second trainer.
    torch.cuda.set_per_process_memory_fraction(0.08)
    run = Path(args.run)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    config = json.loads((run / "manifest_initial.json").read_text())["config"]
    data = PedestrianDataset(
        config["dataset"], num_queries=config["pedestrian"]["num_queries"]
    )
    _, held_out = split_episodes(
        data.sample_index,
        config["train"]["validation_ratio"],
        config["seed"],
        data.validation_groups,
    )
    torch.manual_seed(config["seed"])
    model = create_modeless_policy(
        config["flux_root"],
        device="cuda",
        num_queries=config["pedestrian"]["num_queries"],
        normalization_config=config.get("normalization_config"),
    )
    load_pretrained(model, config["pretrained_checkpoint"])
    model.pedestrian_only = True
    model.eval()
    model.requires_grad_(False)
    initial = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    last_step = -1
    previous = []
    while True:
        checkpoint = run / ("last.pt" if (run / "last.pt").exists() else "preview.pt")
        if not checkpoint.exists():
            time.sleep(args.interval)
            continue
        stamp = checkpoint.stat().st_mtime_ns
        if getattr(main, "last_stamp", None) == stamp:
            time.sleep(args.interval)
            continue
        payload = torch.load(
            str(checkpoint), map_location="cpu", weights_only=False, mmap=True
        )
        step = int(payload["global_step"])
        if step <= last_step:
            time.sleep(args.interval)
            continue
        seed = int(config["seed"]) + step * 1009
        ids = sample_ids(data, held_out, seed, previous)
        model.load_state_dict(initial, strict=True)
        with autocast(torch.device("cuda")):
            before = collect_diagnostics(model, data, ids, 0)
        model.load_state_dict(payload["model"], strict=True)
        with autocast(torch.device("cuda")):
            after = collect_diagnostics(model, data, ids, step)
        for record in (before, after):
            record["selection"] = (
                "random held-out cases resampled per checkpoint; different episodes from previous preview"
            )
            record["sampling_seed"] = seed
        name = f"step_{step:07d}"
        folder = output / name
        folder.mkdir(exist_ok=True)
        (folder / "before.json").write_text(json.dumps(before))
        (folder / "after.json").write_text(json.dumps(after))
        rgb = io.BytesIO()
        export(config["dataset"], folder / "after.json", rgb, dataset=data)
        with (
            tarfile.open(fileobj=io.BytesIO(rgb.getvalue()), mode="r:gz") as source,
            tarfile.open(output / (name + ".tar.gz.tmp"), "w:gz") as archive,
        ):
            archive.add(folder / "before.json", arcname="before.json")
            archive.add(folder / "after.json", arcname="after.json")
            for item in source:
                stream = source.extractfile(item)
                item.name = "rgb_history/" + item.name
                archive.addfile(item, stream)
        (output / (name + ".tar.gz.tmp")).replace(output / (name + ".tar.gz"))
        print(
            json.dumps(
                {
                    "step": step,
                    "seed": seed,
                    "samples": ids,
                    "groups": [
                        data.validation_groups[int(data.sample_index[i, 0])]
                        for i in ids
                    ],
                    "ade": after["mean_ade_m"],
                    "bundle": str(output / (name + ".tar.gz")),
                }
            ),
            flush=True,
        )
        previous = ids
        last_step = step
        main.last_stamp = stamp
        del payload
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
