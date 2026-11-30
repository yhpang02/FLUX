"""Run reproducible two-process closed-loop evaluation for FLUX checkpoints."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys
import time


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", action="append", required=True, metavar="NAME=PATH")
    parser.add_argument("--env-config", default="CrowdSim/config/eval/flux_policy.yaml")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--max-steps", type=int, default=500_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--env-gpu", default="0")
    parser.add_argument("--nav-gpu", default="1")
    parser.add_argument("--port-base", type=int, default=29700)
    parser.add_argument("--output-dir", default="output/flux_closed_loop")
    return parser.parse_args()


def _wait_for_environment(log_path: Path, process: subprocess.Popen, timeout: float = 300.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"Environment exited with code {process.returncode}")
        if log_path.is_file() and "Environment listening on" in log_path.read_text(
            encoding="utf-8", errors="replace"
        ):
            return
        time.sleep(1.0)
    raise TimeoutError(f"Environment did not become ready within {timeout}s")


def main() -> None:
    args = parse_args()
    output_dir = (PROJECT_ROOT / args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    for index, spec in enumerate(args.checkpoint):
        if "=" not in spec:
            raise ValueError(f"checkpoint must be NAME=PATH, got {spec!r}")
        name, checkpoint = spec.split("=", 1)
        checkpoint_path = (PROJECT_ROOT / checkpoint).resolve()
        if not checkpoint_path.is_file():
            raise FileNotFoundError(checkpoint_path)
        port = int(args.port_base) + index
        metrics = output_dir / f"{name}.metrics.json"
        env_log = output_dir / f"{name}.environment.log"
        nav_log = output_dir / f"{name}.navigation.log"
        common = [
            "--env-config", args.env_config,
            "--steps", str(args.max_steps), "--eval-runs", "1",
            "--target-episodes", str(args.episodes),
            "--eval-seed", str(args.seed), "--metrics-out", str(metrics),
            "--ipc-port", str(port), "--exit-on-complete",
        ]
        env_vars = os.environ.copy()
        env_vars["CUDA_VISIBLE_DEVICES"] = str(args.env_gpu)
        env_vars["PYTHONUNBUFFERED"] = "1"
        nav_vars = os.environ.copy()
        nav_vars["CUDA_VISIBLE_DEVICES"] = str(args.nav_gpu)
        nav_vars["PYTHONUNBUFFERED"] = "1"
        print(f"[ClosedLoopSuite] starting {name} seed={args.seed} episodes={args.episodes}")
        with env_log.open("w") as env_stream, nav_log.open("w") as nav_stream:
            environment = subprocess.Popen(
                [sys.executable, "CrowdSim/flux/run_flux_environment.py", *common,
                 "--headless", "--realtime-factor", "0"],
                cwd=PROJECT_ROOT, env=env_vars, stdout=env_stream,
                stderr=subprocess.STDOUT,
            )
            navigation = None
            try:
                _wait_for_environment(env_log, environment)
                navigation = subprocess.Popen(
                    [sys.executable, "CrowdSim/flux/run_flux_navigation.py", *common,
                     "--flux-ckpt", str(checkpoint_path), "--device", "cuda:0",
                     "--selection-mode", "rule"],
                    cwd=PROJECT_ROOT, env=nav_vars, stdout=nav_stream,
                    stderr=subprocess.STDOUT,
                )
                nav_code = navigation.wait()
                env_code = environment.wait(timeout=120.0)
                if nav_code or env_code:
                    raise RuntimeError(
                        f"{name} failed: navigation={nav_code}, environment={env_code}"
                    )
                if not metrics.is_file():
                    raise RuntimeError(f"{name} completed without metrics: {metrics}")
                print(f"[ClosedLoopSuite] completed {name}: {metrics}")
            finally:
                if navigation is not None and navigation.poll() is None:
                    navigation.terminate()
                if environment.poll() is None:
                    environment.terminate()


if __name__ == "__main__":
    main()
