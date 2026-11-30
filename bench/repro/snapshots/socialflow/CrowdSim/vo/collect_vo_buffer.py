"""Collect CrowdSim RGB-D trajectories with a parallel multimodal VO expert.

This reuses the PPO collector's environment, episode, GIF and checkpoint
pipeline. Only the action provider is replaced; the resulting raw buffer stays
compatible with the existing NavDP/FLUX dataset builders.
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import sys
import time


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Import this first: it initializes Isaac before importing the Torch VO policy.
from CrowdSim.flow.collect_ppo_buffer import (  # noqa: E402
    _CKPT_FILENAME,
    _CKPT_PREFIX,
    _atomic_torch_save,
    collect,
    cfg_path,
)
from CrowdSim.utils.config_loader import load_config  # noqa: E402
from CrowdSim.vo.vo_policy import MODE_NAMES, VOMultimodalPolicy  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--env-config", default="CrowdSim/config/collect/vo.yaml",
        help="CrowdSim collection config; output is redirected to the VO folder.",
    )
    parser.add_argument("--collect-steps", type=int, default=None)
    parser.add_argument("--num-robots", type=int, default=None)
    parser.add_argument("--num-humanoids", type=int, default=None)
    parser.add_argument(
        "--keep-failures", action="store_true",
        help="Keep collision/timeout episodes for controller debugging.",
    )
    parser.add_argument(
        "--gif-every-episodes", type=int, default=None,
        help="Override gif.every_episodes for a short visual smoke test.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(cfg_path(args.env_config))
    if args.num_robots is not None:
        config["navigation"]["num_robots"] = int(args.num_robots)
    if args.num_humanoids is not None:
        config["navigation"]["num_humanoids"] = int(args.num_humanoids)
    collection = dict(config.get("collection", {}))
    if args.collect_steps is not None:
        collection["collect_steps"] = int(args.collect_steps)
    if args.keep_failures:
        collection["only_success"] = False
    collection["output_dir"] = "output/collect_buffer/vo"
    config["collection"] = collection

    output_dir = Path(collection["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_every = int(collection.get("checkpoint_every", 0))
    checkpoint_dir = output_dir / "checkpoints" if checkpoint_every > 0 else None
    vo_config = dict(config.get("vo", {}))
    device = str(vo_config.pop("device", "cuda"))
    policy = VOMultimodalPolicy(vo_config, device=device)

    wandb_run = None
    wandb_config = config.get("wandb", {})
    if bool(wandb_config.get("enabled", True)):
        try:
            import wandb
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            wandb_run = wandb.init(
                project=wandb_config.get("project", "crowdsim-flow-data"),
                name=f"collect_vo_{stamp}",
                dir=str(output_dir / "wandb_collect"),
                config={
                    "algorithm": "vo_multimodal",
                    "modes": list(MODE_NAMES),
                    "collect_steps": int(collection.get("collect_steps", 50_000)),
                },
            )
        except ImportError:
            pass

    gif_config = config.get("gif", {})
    gif_every_episodes = (
        int(args.gif_every_episodes)
        if args.gif_every_episodes is not None
        else int(gif_config.get("every_episodes", 50))
    )
    gif_out = gif_config.get("out")
    if gif_out:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        gif_out = str(output_dir / "preview" / stamp / "run.gif")

    started = time.time()
    data = collect(
        config=config,
        ppo_ckpt=None,
        num_envs=None,
        headless=bool(collection.get("headless", True)),
        collect_steps=int(collection.get("collect_steps", 50_000)),
        min_episode_len=int(collection.get("min_episode_len", 16)),
        only_success=bool(collection.get("only_success", False)),
        device=device,
        wandb_run=wandb_run,
        checkpoint_dir=checkpoint_dir,
        checkpoint_every=checkpoint_every,
        gif_out=gif_out,
        gif_fps=float(gif_config.get("fps", 7.5)),
        gif_every_episodes=gif_every_episodes,
        action_provider=policy,
        algorithm="vo_multimodal",
    )
    print(f"[Collect VO] Elapsed: {time.time() - started:.0f}s")
    data["meta"]["vo_modes"] = list(MODE_NAMES)
    data["meta"]["vo_config"] = dict(policy.config.__dict__)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = output_dir / f"raw_vo_{stamp}.pt"
    _atomic_torch_save(data, output_path)
    print(f"[Collect VO] Saved -> {output_path}")
    if checkpoint_dir is not None:
        recovery_files = [checkpoint_dir / _CKPT_FILENAME]
        recovery_files.extend(checkpoint_dir.glob(f"{_CKPT_PREFIX}[0-9]*.pt"))
        for checkpoint_path in recovery_files:
            checkpoint_path.unlink(missing_ok=True)
        try:
            checkpoint_dir.rmdir()
        except OSError:
            pass


if __name__ == "__main__":
    main()
