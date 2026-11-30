"""Serve explicit-mode FLUX through the official NavDP benchmark protocol."""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import subprocess
import sys
import threading
import re

import cv2
from flask import Flask, jsonify, request
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
from CrowdSim.flux.models.modeless_policy import create_modeless_policy, SCHEMA
from CrowdSim.flux.benchmark.navdp_modeless_benchmark import NavDPModelessAdapter
MODE_COUNT = 1
MODE_SCHEMA = SCHEMA
from CrowdSim.utils.config_loader import cfg_path, load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--flux-root", default="FLUX")
    parser.add_argument("--normalization-config", default=None)
    parser.add_argument(
        "--selector-config",
        default="CrowdSim/config/eval/navdp_modeless_esdf.yaml",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--port", type=int, default=8890)
    parser.add_argument(
        "--candidates", type=int, default=16,
        help="Total candidate budget; default is exactly one per joint mode.",
    )
    parser.add_argument("--flow-steps", type=int, default=5)
    parser.add_argument("--memory-size", type=int, default=8)
    parser.add_argument(
        "--mode-decision", choices=("cost", "prior_argmax"), default=None,
        help=(
            "cost generates the configured candidate budget and applies the "
            "trajectory selector; prior_argmax directly generates the most "
            "probable mode."
        ),
    )
    parser.add_argument(
        "--algorithm", default="flux_modeless_pedestrian",
        help="Benchmark algorithm name returned by navigator_reset.",
    )
    return parser.parse_args()


def create_app(args: argparse.Namespace) -> Flask:
    algorithm = str(args.algorithm)
    if not re.fullmatch(r"[A-Za-z0-9_-]+", algorithm):
        raise ValueError("algorithm must contain only letters, digits, '_' or '-'")
    git_commit = _git_revision(PROJECT_ROOT)
    checkpoint_path = str(cfg_path(args.checkpoint, PROJECT_ROOT))
    policy = create_modeless_policy(
        cfg_path(args.flux_root, PROJECT_ROOT),
        device=str(args.device),
        integration_steps=int(args.flow_steps),
        normalization_config=(
            cfg_path(args.normalization_config, PROJECT_ROOT)
            if args.normalization_config else None
        ),
    ).to(args.device)
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    policy.load_state_dict(payload["model"], strict=True)
    report = {"strict": True, "schema": SCHEMA, "modeless": True}

    policy.eval()
    selection = load_config(cfg_path(args.selector_config, PROJECT_ROOT))
    mode_decision = str(
        args.mode_decision or selection.get("mode_decision", "cost")
    ).lower()
    adapter = NavDPModelessAdapter(
        policy,
        candidates=int(args.candidates),
        memory_size=int(args.memory_size),
        selection_config=selection,
        mode_decision=mode_decision,
        history_interval_s=0.32,
    )
    lock = threading.Lock()
    app = Flask(__name__)
    app.config["MODE_LOAD_REPORT"] = report
    app.config["MODE_DECISION"] = mode_decision

    @app.get("/health")
    def health():
        return jsonify({
            "ok": True,
            "algorithm": algorithm,
            "candidates": adapter.candidates,
            "flow_steps": int(args.flow_steps),
            "load_report": report,
            "git_commit": git_commit,
            "checkpoint": checkpoint_path,
            "selector_config": str(args.selector_config),
            "memory_size": int(args.memory_size),
            "joint_modes": 0, "modeless": True,
            "mode_schema": MODE_SCHEMA,
            "history_interval_s": adapter.history_interval_s,
            "mode_decision": adapter.mode_decision,
        })

    @app.post("/navigator_reset")
    def reset():
        payload = request.get_json(force=True)
        with lock:
            adapter.reset(
                int(payload["batch_size"]),
                float(payload.get("stop_threshold", -3.0)),
                np.asarray(payload["intrinsic"], dtype=np.float64),
            )
        return jsonify({"algo": algorithm})

    @app.post("/navigator_reset_env")
    def reset_env():
        payload = request.get_json(force=True)
        with lock:
            adapter.reset_env(int(payload["env_id"]))
        return jsonify({"algo": algorithm})

    @app.post("/pointgoal_step")
    def pointgoal_step():
        with lock:
            if adapter.batch_size <= 0:
                raise RuntimeError("Call /navigator_reset before /pointgoal_step")
            goal_data = json.loads(request.form["goal_data"])
            goal_x = np.asarray(goal_data["goal_x"], dtype=np.float32)
            goal_y = np.asarray(goal_data["goal_y"], dtype=np.float32)
            goals = np.stack((goal_x, goal_y, np.zeros_like(goal_x)), axis=1)

            image = np.asarray(
                Image.open(io.BytesIO(request.files["image"].read())).convert("RGB")
            )
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            image = image.reshape(adapter.batch_size, -1, image.shape[1], 3)
            depth = np.asarray(
                Image.open(io.BytesIO(request.files["depth"].read())).convert("I"),
                dtype=np.float32,
            ) / 10000.0
            depth = depth[:, :, None].reshape(
                adapter.batch_size, -1, depth.shape[1], 1
            )
            selected, trajectories, costs = adapter.step_pointgoal(
                goals, image, depth,
                observation_time=json.loads(request.form.get(
                    "observation_time", request.form.get("rgb_time", "NaN")
                )),
            )
            return jsonify({
                "trajectory": selected.tolist(),
                "all_trajectory": trajectories.tolist(),
                "all_values": costs.tolist(),
                "mode_ids": adapter.last_mode_ids.tolist(),
                "mode_prior": adapter.last_mode_prior.tolist(),
                "mode_counts": adapter.last_mode_counts.tolist(),
                "selected_indices": adapter.last_selected_indices.tolist(),
                "selection": (
                    "unified_cost_argmin"
                    if adapter.mode_decision == "cost"
                    else "prior_argmax"
                ),
                "selector_diagnostics": _json_safe(adapter.last_diagnostics),
            })

    return app


def _git_revision(project_root: Path) -> str:
    """Return the exact serving revision without making startup depend on Git."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=project_root,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main() -> None:
    args = parse_args()
    app = create_app(args)
    print(
        f"[NavDP Explicit Mode] port={args.port} candidates={args.candidates} "
        f"flow_steps={args.flow_steps} mode_decision={app.config['MODE_DECISION']} "
        f"checkpoint={args.checkpoint}"
    )
    app.run(host="127.0.0.1", port=int(args.port), threaded=True)


def _json_safe(value):
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return None
    if isinstance(value, np.generic):
        return value.item()
    return value


if __name__ == "__main__":
    main()
