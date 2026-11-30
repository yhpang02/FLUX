"""Run same-observation FLUX candidate collection and preference training."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from CrowdSim.fluxpref import DEFAULT_CONFIG
from CrowdSim.utils.config_loader import cfg_path, load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Official FLUX preference-data and reward-model pipeline"
    )
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--skip-collect", action="store_true")
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument(
        "--preferences", default=None,
        help="Existing preference .pt file (required with --skip-collect).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(cfg_path(args.config, PROJECT_ROOT))
    preferences = args.preferences

    if not args.skip_collect:
        from CrowdSim.fluxpref.online_collect import collect

        preferences = str(collect(config))

    if not args.skip_train:
        if not preferences:
            raise ValueError("--preferences is required with --skip-collect")
        from CrowdSim.fluxpref.train import train

        train(config, cfg_path(preferences, PROJECT_ROOT))


if __name__ == "__main__":
    main()
