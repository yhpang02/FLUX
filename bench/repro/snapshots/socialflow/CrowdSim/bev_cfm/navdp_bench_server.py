"""Expose BEV-CFM through the official NavDP benchmark HTTP protocol.

The official point-goal benchmark remains the owner of simulation, MPC,
metrics, and video recording.  This process only replaces NavDP's trajectory
server.  The benchmark does not publish privileged pedestrian state, so the
neighbor input is intentionally empty; this measures depth-only static-scene
generalization, not CrowdSim dynamic-pedestrian avoidance.
"""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import sys
import threading
import time
from typing import Any

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

from CrowdSim.bev_cfm.bev_cfm_dataset import TRAJECTORY_DT
from CrowdSim.bev_cfm.bev_cfm_policy import BEVCFMTrajectoryPolicy
from CrowdSim.bev_cfm.bev_cfm_runtime import score_trajectories
from CrowdSim.utils.config_loader import cfg_path, load_config
from CrowdSim.utils.vision import resize_with_letterbox


def decode_batched_depth(
    payload: bytes,
    *,
    batch_size: int,
    image_size: int,
    depth_max_range: float,
    device: torch.device,
) -> torch.Tensor:
    """Decode NavDP's vertically stacked uint16 depth PNG to normalized BCHW.

    This deliberately matches ``NavigationManager._read_camera_depth``:
    invalid metric values become zero, resize preserves aspect ratio, padding
    is black, and the final tensor is normalized by the configured range.
    """
    if batch_size <= 0:
        raise ValueError("navigator_reset must provide a positive batch_size")
    encoded = np.asarray(Image.open(io.BytesIO(payload)).convert("I"))
    if encoded.ndim != 2 or encoded.shape[0] % batch_size:
        raise ValueError(
            f"Stacked depth shape {encoded.shape} is incompatible with batch_size={batch_size}"
        )
    height = encoded.shape[0] // batch_size
    metric = torch.from_numpy(
        encoded.reshape(batch_size, height, encoded.shape[1]).astype(np.float32)
        / 10_000.0
    ).to(device=device)
    valid = torch.isfinite(metric) & (metric >= 0.1) & (metric <= depth_max_range)
    metric = torch.where(valid, metric, torch.zeros_like(metric))
    metric = resize_with_letterbox(metric[:, None], image_size).squeeze(1)
    return metric.div(depth_max_range).clamp_(0.0, 1.0)


class BEVCFMBenchmarkNavigator:
    """Stateful batched policy adapter used by the Flask routes."""

    def __init__(
        self,
        checkpoint_path: Path,
        config: dict[str, Any],
        device: torch.device,
    ) -> None:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        self.policy = BEVCFMTrajectoryPolicy.from_checkpoint(checkpoint).to(device).eval()
        self.device = device
        self.batch_size = 0
        self.stop_threshold = -3.0
        self.candidates = int(config["model"]["candidates"])
        self.selection = config["selection"]
        self.lock = threading.Lock()
        if self.candidates <= 0:
            raise ValueError("model.candidates must be positive")

    def reset(self, *, batch_size: int, stop_threshold: float) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        self.batch_size = int(batch_size)
        self.stop_threshold = float(stop_threshold)

    def reset_env(self, env_id: int) -> None:
        if not 0 <= env_id < self.batch_size:
            raise ValueError(f"env_id={env_id} outside batch of {self.batch_size}")
        # BEV-CFM has no temporal observation cache.

    @torch.inference_mode()
    def step(self, depth_payload: bytes, point_goal: np.ndarray) -> dict[str, list]:
        if self.batch_size <= 0:
            raise RuntimeError("Call /navigator_reset before /pointgoal_step")
        goal = np.asarray(point_goal, dtype=np.float32)
        if goal.shape != (self.batch_size, 2):
            raise ValueError(
                f"Point goals must have shape {(self.batch_size, 2)}, got {goal.shape}"
            )
        with self.lock:
            depth = decode_batched_depth(
                depth_payload,
                batch_size=self.batch_size,
                image_size=224,
                depth_max_range=self.policy.depth_max_range,
                device=self.device,
            )
            point_goal_tensor = torch.from_numpy(goal).to(self.device)
            # The official static-scene benchmark exposes no pedestrian state.
            neighbors = depth.new_zeros((self.batch_size, 1, 5))
            neighbor_mask = torch.zeros(
                (self.batch_size, 1), dtype=torch.bool, device=self.device
            )
            candidates = self.policy.sample_candidates(
                depth,
                neighbors,
                neighbor_mask,
                point_goal_tensor,
                num_candidates=self.candidates,
            )
            geometry_bev = self.policy.bev_encoder.geometry_bev(depth)
            scores = score_trajectories(
                candidates,
                point_goal_tensor,
                neighbors,
                neighbor_mask,
                trajectory_dt=TRAJECTORY_DT,
                neighbor_radius=self.policy.neighbor_radius,
                max_linear_velocity=self.policy.max_linear_velocity,
                safety_distance=float(self.selection["safety_distance"]),
                collision_distance=float(self.selection["collision_distance"]),
                progress_weight=float(self.selection["progress_weight"]),
                safety_weight=float(self.selection["safety_weight"]),
                smoothness_weight=float(self.selection["smoothness_weight"]),
                feasibility_weight=float(self.selection["feasibility_weight"]),
                collision_penalty=float(self.selection["collision_penalty"]),
                geometry_bev=geometry_bev,
                bev_x_range=self.policy.bev_encoder.x_range,
                bev_y_range=self.policy.bev_encoder.y_range,
                static_safety_distance=float(self.selection["static_safety_distance"]),
                static_collision_distance=float(self.selection["static_collision_distance"]),
                static_safety_weight=float(self.selection["static_safety_weight"]),
                static_collision_penalty=float(self.selection["static_collision_penalty"]),
                static_samples_per_segment=int(self.selection["static_samples_per_segment"]),
            )
            selected = candidates[
                torch.arange(self.batch_size, device=self.device), scores.argmax(dim=1)
            ]
            # BEV-CFM predicts in the robot-base frame, while the official
            # client interprets server trajectories in the camera frame and
            # applies the camera world pose.  Both frames share forward/left
            # axes in this setup; compensate the camera translation here.
            camera_xy = candidates.new_tensor(self.policy.camera_position[:2])
            camera_candidates = candidates - camera_xy
            camera_selected = selected - camera_xy
        return {
            "trajectory": camera_selected.cpu().tolist(),
            "all_trajectory": camera_candidates.cpu().tolist(),
            "all_values": scores.cpu().tolist(),
        }


def create_app(navigator: BEVCFMBenchmarkNavigator):
    try:
        from flask import Flask, jsonify, request
    except ImportError as exc:
        raise RuntimeError("Flask is required: pip install flask") from exc

    app = Flask(__name__)

    @app.post("/navigator_reset")
    def navigator_reset():
        data = request.get_json(force=True)
        navigator.reset(
            batch_size=int(data["batch_size"]),
            stop_threshold=float(data.get("stop_threshold", -3.0)),
        )
        return jsonify({"algo": "bev_cfm"})

    @app.post("/navigator_reset_env")
    def navigator_reset_env():
        navigator.reset_env(int(request.get_json(force=True)["env_id"]))
        return jsonify({"algo": "bev_cfm"})

    @app.post("/pointgoal_step")
    def pointgoal_step():
        started = time.perf_counter()
        goal_data = json.loads(request.form["goal_data"])
        point_goal = np.stack((goal_data["goal_x"], goal_data["goal_y"]), axis=1)
        result = navigator.step(request.files["depth"].read(), point_goal)
        print(
            f"[BEV-CFM Bench] batch={navigator.batch_size} "
            f"candidates={navigator.candidates} latency={(time.perf_counter() - started) * 1000:.1f}ms",
            flush=True,
        )
        return jsonify(result)

    return app


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Serve BEV-CFM to the official NavDP point-goal benchmark"
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--config", type=Path,
        default=PROJECT_ROOT / "CrowdSim/config/eval/bev_cfm_bench.yaml",
    )
    parser.add_argument("--device", default=None)
    parser.add_argument("--port", type=int, default=8888)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(cfg_path(str(args.config), PROJECT_ROOT))
    device = torch.device(args.device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    navigator = BEVCFMBenchmarkNavigator(
        cfg_path(str(args.checkpoint), PROJECT_ROOT), config, device
    )
    print(
        f"[BEV-CFM Bench] Loaded {args.checkpoint} on {device}; "
        "official bench supplies no neighbor state",
        flush=True,
    )
    create_app(navigator).run(host="0.0.0.0", port=args.port, threaded=True)


if __name__ == "__main__":
    main()
