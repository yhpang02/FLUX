"""One-shot convenience script: collect → build dataset → train flow policy.

This script chains the three standalone tools in order:

    collect_ppo_buffer.py   →  raw_*.pt
    build_flow_dataset.py   →  dataset_H*_*.pt
    train_flow.py           →  <run>/ckpt/flow_latest.pt

For fine-grained control, run each tool individually.

Usage
-----
    python CrowdSim/train_flow_pretrain.py \\
        --ppo-ckpt output/crowdsim_robot_ppo/latest/robot_ppo_latest.pt \\
        --num-envs 8 --headless \\
        --collect-steps 50000 \\
        --horizon 8 \\
        --epochs 50

Skip collection (re-use an existing raw buffer):
    python CrowdSim/train_flow_pretrain.py \\
        --raw-buffer output/flow_policy/buffers/raw_20260702_130000.pt \\
        --horizon 8 --epochs 50

Skip both collection and dataset build (re-use a processed dataset):
    python CrowdSim/train_flow_pretrain.py \\
        --dataset output/flow_policy/buffers/dataset_H08_20260702.pt \\
        --epochs 50
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Collect + build dataset + train FlowTrajectoryPolicy.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # ── Entry points (use the first one that is provided) ────────
    entry = p.add_mutually_exclusive_group()
    entry.add_argument("--ppo-ckpt",    default=None,
                       help="Start from scratch: PPO ckpt for rollout collection.")
    entry.add_argument("--raw-buffer",  default=None,
                       help="Skip collection: path to existing raw_*.pt.")
    entry.add_argument("--dataset",     default=None,
                       help="Skip collection + build: path to dataset_H*.pt.")
    # ── Shared ───────────────────────────────────────────────────
    p.add_argument("--env-config",    default="CrowdSim/config/collect/ppo.yaml",
                   help="Full simulator config used for PPO data collection.")
    p.add_argument("--train-config",  default="CrowdSim/config/train/flow_spatial.yaml",
                   help="Offline CFM model/training config.")
    p.add_argument("--eval-env-config", default="CrowdSim/config/eval/flow.yaml",
                   help="Full simulator config used by final auto-eval.")
    p.add_argument("--output-dir",    default="output/flow_policy")
    p.add_argument("--horizon",       type=int,   default=8)
    # Collect args
    p.add_argument("--num-envs",      type=int,   default=8)
    p.add_argument("--headless",      action="store_true")
    p.add_argument("--collect-steps", type=int,   default=50_000)
    # Train args
    p.add_argument("--epochs",        type=int,   default=50)
    p.add_argument("--batch-size",    type=int,   default=128)
    p.add_argument("--lr",            type=float, default=3e-4)
    p.add_argument("--save-every",    type=int,   default=10)
    p.add_argument("--load-encoder-from-ppo", action="store_true")
    p.add_argument("--no-wandb",      action="store_true")
    return p.parse_args()


def main() -> None:
    args     = parse_args()
    base_dir = Path(args.output_dir)
    buf_dir  = base_dir / "buffers"
    buf_dir.mkdir(parents=True, exist_ok=True)

    dataset_path = args.dataset

    # ── Step 1: Collect (if needed) ──────────────────────────────
    raw_buffer_path = args.raw_buffer
    if dataset_path is None and raw_buffer_path is None:
        assert args.ppo_ckpt, "Provide --ppo-ckpt, --raw-buffer, or --dataset."

        # Import here so IsaacLab is only loaded when actually needed
        from protomotions.utils.simulator_imports import import_simulator_before_torch
        AppLauncher = import_simulator_before_torch("isaaclab")

        import torch
        from CrowdSim.flow.collect_ppo_buffer import collect
        from CrowdSim.utils.config_loader import cfg_path as _cfg_path, load_config

        def cfg_path(p):
            return _cfg_path(p, PROJECT_ROOT)

        config = load_config(cfg_path(args.env_config))
        device = "cuda" if torch.cuda.is_available() else "cpu"

        data = collect(
            config        = config,
            ppo_ckpt      = args.ppo_ckpt,
            num_envs      = args.num_envs,
            headless      = args.headless,
            collect_steps = args.collect_steps,
            device        = device,
        )
        ts              = datetime.now().strftime("%Y%m%d_%H%M%S")
        raw_buffer_path = str(buf_dir / f"raw_{ts}.pt")
        torch.save(data, raw_buffer_path)
        print(f"[Pretrain] Raw buffer → {raw_buffer_path}")

    # ── Step 2: Build dataset (if needed) ────────────────────────
    if dataset_path is None:
        import torch
        from CrowdSim.flow.build_flow_dataset import build_dataset

        raw = torch.load(raw_buffer_path, map_location="cpu", weights_only=False)
        ds  = build_dataset(raw, horizon=args.horizon)

        ts           = datetime.now().strftime("%Y%m%d_%H%M%S")
        dataset_path = str(buf_dir / f"dataset_H{args.horizon:02d}_{ts}.pt")
        torch.save(ds, dataset_path)
        print(f"[Pretrain] Dataset → {dataset_path}")

    # ── Step 3: Train ─────────────────────────────────────────────
    # Build sys.argv so train_flow.main() parses correctly
    train_argv = [
        "--dataset",    dataset_path,
        "--env-config", args.train_config,
        "--eval-env-config", args.eval_env_config,
        "--output-dir", args.output_dir,
        "--epochs",     str(args.epochs),
        "--batch-size", str(args.batch_size),
        "--lr",         str(args.lr),
        "--save-every", str(args.save_every),
    ]
    if args.load_encoder_from_ppo:
        train_argv.append("--load-encoder-from-ppo")
    if args.ppo_ckpt:
        train_argv += ["--ppo-ckpt", args.ppo_ckpt]
    if args.no_wandb:
        train_argv.append("--no-wandb")

    import sys as _sys
    from CrowdSim.flow.train_flow import main as train_main
    old_argv  = _sys.argv
    _sys.argv = ["train_flow.py"] + train_argv
    try:
        train_main()
    finally:
        _sys.argv = old_argv   # always restore, even if train_main() raises


if __name__ == "__main__":
    main()
