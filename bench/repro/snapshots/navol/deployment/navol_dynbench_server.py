#!/usr/bin/env python3
"""HTTP adapter for the official NavOL checkpoint and DynBench client API."""

from __future__ import annotations

import argparse
import io
import json
import os
import threading
import time

import cv2
import numpy as np
import torch
from flask import Flask, jsonify, request
from PIL import Image

from rsl_rl.modules.navdp_policy import NavdpPolicy
from rsl_rl.networks.dp import NavDP_RGBD_Backbone


def resize_letterbox(array: np.ndarray, size: int, is_depth: bool) -> np.ndarray:
    h, w = array.shape[:2]
    scale = size / max(h, w)
    interpolation = cv2.INTER_LINEAR
    resized = cv2.resize(array, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=interpolation)
    if is_depth and resized.ndim == 2:
        resized = resized[..., None]
    dh, dw = size - resized.shape[0], size - resized.shape[1]
    top, bottom = dh // 2, dh - dh // 2
    left, right = dw // 2, dw - dw // 2
    padded = np.pad(resized, ((top, bottom), (left, right), (0, 0)), constant_values=0)
    # Preserve the released preprocessing's final exact 224x224 resize.
    output = cv2.resize(padded, (size, size), interpolation=interpolation)
    if is_depth and output.ndim == 2:
        output = output[..., None]
    return output


class NavOLAgent:
    def __init__(self, checkpoint: str, device: str):
        self.checkpoint = os.path.realpath(checkpoint)
        self.device = torch.device(device)
        self.image_size = 224
        self.memory_size = 8
        self.batch_size = 0
        self.stop_threshold = -2.0

        state = torch.load(self.checkpoint, map_location="cpu", weights_only=True)
        if not isinstance(state, dict):
            raise TypeError(f"expected state dict, got {type(state)!r}")

        self.rgbd = NavDP_RGBD_Backbone(image_size=224, embed_size=384, memory_size=8)
        rgbd_state = {k.removeprefix("rgbd_encoder."): v for k, v in state.items() if k.startswith("rgbd_encoder.")}
        missing, unexpected = self.rgbd.load_state_dict(rgbd_state, strict=False)
        if unexpected:
            raise RuntimeError(f"unexpected RGB-D checkpoint keys: {unexpected}")
        # Missing keys here indicate a broken/incompatible official checkpoint.
        if missing:
            raise RuntimeError(f"missing RGB-D checkpoint keys: {missing}")

        self.policy = NavdpPolicy(
            image_size=224,
            memory_size=8,
            predict_size=24,
            temporal_depth=16,
            heads=8,
            token_dim=384,
            stop_threshold=-2.0,
            pretrained_model_path=self.checkpoint,
            task_name="pointgoal",
            use_critic=True,
        )
        self.rgbd.to(self.device).eval()
        self.policy.to(self.device).eval()
        self.lock = threading.Lock()

    def reset(self, batch_size: int, stop_threshold: float) -> None:
        self.batch_size = int(batch_size)
        self.stop_threshold = float(stop_threshold)
        self.rgbd.memory_queue = None

    def reset_env(self, env_id: int) -> None:
        if self.rgbd.memory_queue is None:
            return
        idx = torch.tensor([int(env_id)], device=self.device, dtype=torch.long)
        # The queue is produced under inference_mode; reset it under the same
        # mode so PyTorch permits the intentional in-place environment slice.
        with torch.inference_mode():
            self.rgbd.reset(idx)

    @staticmethod
    def _decode_inputs(image_bytes: bytes, depth_bytes: bytes, batch_size: int) -> tuple[np.ndarray, np.ndarray]:
        rgb = np.asarray(Image.open(io.BytesIO(image_bytes)).convert("RGB"))
        depth = np.asarray(Image.open(io.BytesIO(depth_bytes)).convert("I"), dtype=np.float32) / 10000.0
        if rgb.shape[0] % batch_size or depth.shape[0] % batch_size:
            raise ValueError(f"stacked image heights are not divisible by batch size {batch_size}")
        rgb = rgb.reshape(batch_size, rgb.shape[0] // batch_size, rgb.shape[1], 3)
        depth = depth.reshape(batch_size, depth.shape[0] // batch_size, depth.shape[1], 1)
        return rgb, depth

    def step(self, image_bytes: bytes, depth_bytes: bytes, goal_x: np.ndarray, goal_y: np.ndarray):
        with self.lock, torch.inference_mode():
            rgb, depth = self._decode_inputs(image_bytes, depth_bytes, self.batch_size)
            rgb_out, depth_out = [], []
            for image, dep in zip(rgb, depth):
                image = resize_letterbox(image, self.image_size, False).astype(np.float32) / 255.0
                dep = resize_letterbox(dep, self.image_size, True).astype(np.float32)
                dep[~np.isfinite(dep)] = 0.0
                dep[(dep > 5.0) | (dep < 0.1)] = 0.0
                rgb_out.append(image)
                depth_out.append(dep)
            rgb_t = torch.from_numpy(np.stack(rgb_out)).permute(0, 3, 1, 2).to(self.device)
            depth_t = torch.from_numpy(np.stack(depth_out)).permute(0, 3, 1, 2).to(self.device)
            tokens = self.rgbd.get_rgbd_token(rgb_t, depth_t)

            goal = np.stack((goal_x, goal_y, np.zeros_like(goal_x)), axis=1).astype(np.float32)
            goal = np.clip(goal, -10.0, 10.0)
            goal[:, 0] = np.clip(goal[:, 0], 0.0, 10.0)
            goal_t = torch.from_numpy(goal).to(self.device)
            obs = torch.cat((tokens.reshape(self.batch_size, -1), goal_t), dim=1)

            increments = self.policy.act_inference(obs).reshape(self.batch_size, 24, 3)
            selected = torch.cumsum(increments / 4.0, dim=1)
            all_xy = self.policy.all_trajectory
            all_trajectory = torch.cat((all_xy, torch.zeros_like(all_xy[..., :1])), dim=-1)
            values = self.policy.critic_values
            if not torch.isfinite(selected).all() or not torch.isfinite(values).all():
                raise FloatingPointError("NavOL produced non-finite trajectory or critic values")
            return selected.cpu().numpy(), all_trajectory.cpu().numpy(), values.cpu().numpy()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8894)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--commit", default="unknown")
    args = parser.parse_args()

    torch.set_num_threads(2)
    agent = NavOLAgent(args.checkpoint, args.device)
    app = Flask(__name__)
    started = time.time()

    @app.get("/health")
    def health():
        return jsonify({
            "status": "ok", "algo": "navol", "model_loaded": True,
            "checkpoint": agent.checkpoint, "commit": args.commit,
            "device": str(agent.device), "candidates": 16,
            "predict_size": 24, "uptime_s": time.time() - started,
        })

    @app.post("/navigator_reset")
    def reset():
        data = request.get_json(force=True)
        threshold = np.asarray(data.get("stop_threshold", -2.0)).reshape(-1)[0]
        agent.reset(int(data["batch_size"]), float(threshold))
        return jsonify({"algo": "navol"})

    @app.post("/navigator_reset_env")
    def reset_env():
        agent.reset_env(int(request.get_json(force=True)["env_id"]))
        return jsonify({"algo": "navol"})

    @app.post("/pointgoal_step")
    def pointgoal_step():
        goal_data = json.loads(request.form["goal_data"])
        trajectory, all_trajectory, values = agent.step(
            request.files["image"].read(), request.files["depth"].read(),
            np.asarray(goal_data["goal_x"], dtype=np.float32),
            np.asarray(goal_data["goal_y"], dtype=np.float32),
        )
        return jsonify({"trajectory": trajectory.tolist(), "all_trajectory": all_trajectory.tolist(), "all_values": values.tolist()})

    @app.post("/shutdown")
    def shutdown():
        threading.Thread(target=lambda: (time.sleep(0.1), os._exit(0)), daemon=True).start()
        return jsonify({"status": "shutting_down"})

    app.run(host=args.host, port=args.port, threaded=False)


if __name__ == "__main__":
    main()
