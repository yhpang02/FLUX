"""Train FLUX Online GRPO as a navigation client."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from CrowdSim.utils.config_loader import cfg_path, load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="CrowdSim/config/train/flux_online_grpo_teacher.yaml")
    parser.add_argument("--env-config", default="CrowdSim/config/eval/flux_policy.yaml")
    parser.add_argument("--generator-checkpoint", default=None)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--flux-root", default=None,
                        help="Official FLUX checkout containing baselines/flux.")
    parser.add_argument("--num-robots", type=int, default=None)
    parser.add_argument("--ipc-host", default="127.0.0.1")
    parser.add_argument("--ipc-port", type=int, default=29571)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--profile-collection", action="store_true",
                        help="Enable rollout stage timing diagnostics.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(cfg_path(args.config, PROJECT_ROOT))
    from CrowdSim.flux.clients.online_grpo_client import run_online_grpo

    run_online_grpo(config, args)


if __name__ == "__main__":
    main()
