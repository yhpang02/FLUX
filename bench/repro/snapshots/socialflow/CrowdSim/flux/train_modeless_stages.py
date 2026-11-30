"""Run A -> B1 -> B2 with explicit checkpoint inheritance and stage recovery."""

import argparse
import copy
import gc
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from CrowdSim.flux.train_modeless_pedestrian import train
from CrowdSim.utils.config_loader import load_config


def write_state(path, state):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2))
    tmp.replace(path)


def run_stages(config, output_root, resume=False):
    output_root = Path(output_root)
    if resume:
        state = json.loads((output_root / "pipeline_state.json").read_text())
        if state["config"] != config:
            raise ValueError("Pipeline configuration changed")
    else:
        output_root.mkdir(parents=True, exist_ok=False)
        state = {
            "config": config,
            "status": "running",
            "stages": {},
            "created_utc": datetime.now(timezone.utc).isoformat(),
        }
    state_path = output_root / "pipeline_state.json"
    previous = config["pretrained_checkpoint"]
    for name in ("A", "B1", "B2"):
        existing = state["stages"].get(name, {})
        if existing.get("status") == "complete":
            previous = existing["best_checkpoint"]
            continue
        stage_config = copy.deepcopy(config)
        stage_config.pop("stages")
        stage_config["train"].update(config["stages"][name])
        stage_config["pretrained_checkpoint"] = str(previous)
        stage_config["output_dir"] = str(output_root / name)
        checkpoint = None
        if (
            resume
            and existing.get("run")
            and (Path(existing["run"]) / "last.pt").exists()
        ):
            checkpoint = Path(existing["run"]) / "last.pt"
        state["active_stage"] = name
        state["status"] = "running"
        state["stages"][name] = {
            "status": "starting",
            "input_checkpoint": str(previous),
        }
        write_state(state_path, state)

        def started(path, stage=name):
            state["stages"][stage].update(status="running", run=str(path))
            state["active_run"] = str(path)
            write_state(state_path, state)

        print(json.dumps({"stage_start": name, "config": stage_config}), flush=True)
        try:
            run = train(stage_config, resume=checkpoint, on_run_start=started)
            best = run / "best.pt"
            if not best.exists():
                raise RuntimeError(
                    f"{name}: no qualified checkpoint; motion improvement gate not met"
                )
            payload = torch.load(
                str(best), map_location="cpu", weights_only=False, mmap=True
            )
            metrics = payload["validation"]
            del payload
            state["stages"][name].update(
                status="complete", best_checkpoint=str(best), validation=metrics
            )
            previous = best
            write_state(state_path, state)
            print(
                json.dumps(
                    {
                        "stage_complete": name,
                        "best_checkpoint": str(best),
                        "validation": metrics,
                    }
                ),
                flush=True,
            )
        except Exception as error:
            state["status"] = "stopped"
            state["stages"][name]["status"] = "stopped"
            state["stages"][name]["error"] = str(error)
            write_state(state_path, state)
            raise
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    state["status"] = "complete"
    state["final_checkpoint"] = str(previous)
    write_state(state_path, state)
    return output_root


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default=str(ROOT / "CrowdSim/config/train/flux_staged_training.yaml"),
    )
    for key in ("dataset", "flux-root", "pretrained-checkpoint", "output-root"):
        parser.add_argument("--" + key, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    for key in ("dataset", "flux_root", "pretrained_checkpoint", "device"):
        config[key] = getattr(args, key)
    if args.batch_size is not None:
        config["train"]["batch_size"] = args.batch_size
    run_stages(config, args.output_root, args.resume)
