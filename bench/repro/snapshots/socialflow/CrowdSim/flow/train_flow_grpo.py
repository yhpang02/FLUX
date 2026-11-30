# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""FlowGRPO — RL fine-tuning of CFM flow policy with group-relative PPO.

Online RL fine-tuning. Loads a pretrained CFM checkpoint and optimizes it
with trajectory-level GRPO using a rule reward
(goal-progress + wall-avoidance + smoothness + agent-avoidance).

Pipeline per rollout step:
  1. sample_group → N full Flow-SDE chains + per-timestep old log π
  2. trajectory_reward → rule score per trajectory (constant, non-differentiable)
  3. execute the highest-scoring trajectory's first action; env.step
  4. store cached condition and every Flow-SDE transition in the buffer
After ``rollout_steps`` steps, run the upstream timestep-wise clipped
Flow-GRPO update on minibatches and save.

No GAE / value head needed — the advantage is the group-normalised reward.
"""

from __future__ import annotations

import argparse
from collections import deque
import io
import os
from pathlib import Path
import subprocess
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from protomotions.utils.simulator_imports import import_simulator_before_torch  # noqa: E402
AppLauncher = import_simulator_before_torch("isaaclab")

import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_float32_matmul_precision("high")

from CrowdSim.flow.sde_policy import (  # noqa: E402
    SDEFlowPolicy,
    flatten_grpo_rollout,
)
from CrowdSim.flow.flow_policy import (  # noqa: E402
    apply_flow_checkpoint_to_config,
    flow_checkpoint_architecture,
    print_flow_model_summary,
)
from CrowdSim.utils.config_loader import cfg_path as _cfg_path, load_config  # noqa: E402
from CrowdSim.world.builder import build_env  # noqa: E402


def cfg_path(p: str) -> Path:
    return _cfg_path(p, PROJECT_ROOT)


def _physical_gpu_index(resource_cfg: dict) -> int:
    configured = resource_cfg.get("gpu_index")
    if configured is not None:
        return int(configured)
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0].strip()
    return int(visible) if visible.isdigit() else 0


def query_gpu_status(gpu_index: int) -> dict[str, float | int | str]:
    """Read physical GPU status without creating a CUDA context."""
    fields = (
        "index,name,memory.total,memory.used,memory.free,"
        "utilization.gpu,temperature.gpu"
    )
    command = [
        "nvidia-smi",
        f"--query-gpu={fields}",
        "--format=csv,noheader,nounits",
        "-i",
        str(gpu_index),
    ]
    try:
        output = subprocess.check_output(
            command, text=True, stderr=subprocess.STDOUT, timeout=10
        ).strip()
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(
            f"Unable to query GPU {gpu_index} with nvidia-smi: {exc}"
        ) from exc
    values = [value.strip() for value in output.splitlines()[0].split(",")]
    if len(values) != 7:
        raise RuntimeError(f"Unexpected nvidia-smi output: {output!r}")
    return {
        "index": int(values[0]),
        "name": values[1],
        "total_gb": float(values[2]) / 1024.0,
        "used_gb": float(values[3]) / 1024.0,
        "free_gb": float(values[4]) / 1024.0,
        "utilization": float(values[5]),
        "temperature": float(values[6]),
    }


def estimate_grpo_memory_lower_bound_gb(
    checkpoint_path: Path,
    *,
    rollout_steps: int,
    num_envs: int,
    group_size: int,
) -> dict[str, float]:
    """Estimate persistent tensor memory; activations/Isaac are excluded."""
    checkpoint = torch.load(
        checkpoint_path, map_location="cpu", weights_only=False
    )
    state = checkpoint.get("model")
    if not isinstance(state, dict):
        raise ValueError(f"Checkpoint {checkpoint_path} has no model state.")
    architecture = flow_checkpoint_architecture(checkpoint)
    horizon = int(architecture.get("horizon", state["traj_pos_embed.weight"].shape[0]))
    decoder_dim = int(
        architecture.get("decoder_dim", state["traj_pos_embed.weight"].shape[1])
    )
    flow_steps = int(architecture.get("flow_steps", 5))
    model_bytes = sum(
        tensor.numel() * tensor.element_size()
        for tensor in state.values()
        if isinstance(tensor, torch.Tensor)
    )
    frozen_prefixes = (
        "vector_encoder.", "map_encoder.", "depth_encoder.", "rgb_encoder.",
        "local_bev_encoder.",
        "feature_proj.", "goal_proj.",
    )
    trainable_bytes = sum(
        tensor.numel() * tensor.element_size()
        for name, tensor in state.items()
        if isinstance(tensor, torch.Tensor)
        and not name.startswith(frozen_prefixes)
    )
    T, B, N, K, H = (
        int(rollout_steps), int(num_envs), int(group_size),
        flow_steps, horizon,
    )
    float_bytes = 4
    visual_type = architecture.get("visual_backbone_type", "spatial_tokens")
    if visual_type == "navdp":
        visual_tokens = int(architecture.get("navdp_output_tokens", 128))
    elif visual_type == "pedestrian_bev":
        visual_tokens = int(architecture.get("pedestrian_bev_grid", 8)) ** 2
    else:
        visual_tokens = (
            int(architecture.get("depth_spatial_grid", 0)) ** 2
            + int(architecture.get("rgb_spatial_grid", 0)) ** 2
        )
    condition = T * B * (2 + visual_tokens) * decoder_dim * float_bytes
    chains = 2 * T * B * N * K * H * 2 * float_bytes
    scalar_chain = 2 * T * B * N * K * float_bytes
    reward_advantage = 2 * T * B * N * float_bytes
    rollout_bytes = condition + chains + scalar_chain + reward_advantage
    # Model weights + gradients + Adam first/second moments.
    training_state_bytes = model_bytes + 3 * trainable_bytes
    gib = 1024.0 ** 3
    return {
        "model_gb": model_bytes / gib,
        "optimizer_grad_gb": 3 * trainable_bytes / gib,
        "rollout_buffer_gb": rollout_bytes / gib,
        "lower_bound_gb": (training_state_bytes + rollout_bytes) / gib,
        "horizon": float(horizon),
        "flow_steps": float(flow_steps),
    }


def wait_for_gpu_memory(
    resource_cfg: dict,
    estimate: dict[str, float],
) -> tuple[int, dict[str, float | int | str]]:
    """Wait until the configured physical GPU has enough free memory."""
    gpu_index = _physical_gpu_index(resource_cfg)
    reserve_gb = float(resource_cfg.get("safety_reserve_gb", 16.0))
    configured_min = float(resource_cfg.get("min_free_memory_gb", 0.0))
    required_gb = max(
        configured_min, float(estimate["lower_bound_gb"]) + reserve_gb
    )
    poll_seconds = max(float(resource_cfg.get("poll_interval_seconds", 30)), 1.0)
    max_wait_minutes = float(resource_cfg.get("max_wait_minutes", 0.0))
    deadline = (
        None if max_wait_minutes <= 0
        else time.monotonic() + max_wait_minutes * 60.0
    )
    print(
        "[GRPO][GPU] Static memory lower bound: "
        f"model={estimate['model_gb']:.2f} GiB, "
        f"optimizer+grad={estimate['optimizer_grad_gb']:.2f} GiB, "
        f"rollout={estimate['rollout_buffer_gb']:.2f} GiB, "
        f"total={estimate['lower_bound_gb']:.2f} GiB. "
        f"Waiting for free >= {required_gb:.2f} GiB "
        f"(includes {reserve_gb:.2f} GiB Isaac/activation reserve)."
    )
    while True:
        status = query_gpu_status(gpu_index)
        print(
            "[GRPO][GPU] "
            f"gpu={gpu_index} {status['name']} "
            f"free={status['free_gb']:.2f}/{status['total_gb']:.2f} GiB "
            f"used={status['used_gb']:.2f} GiB util={status['utilization']:.0f}% "
            f"temp={status['temperature']:.0f}C"
        )
        if float(status["free_gb"]) >= required_gb:
            print("[GRPO][GPU] Memory gate passed; starting Isaac Sim.")
            return gpu_index, status
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError(
                f"GPU {gpu_index} did not reach {required_gb:.2f} GiB free "
                f"within {max_wait_minutes:g} minutes."
            )
        time.sleep(poll_seconds)


def render_grpo_trajectory_gif(
    nav_manager,
    output_path: Path,
    *,
    n_frames: int,
    fps: float,
    scale: float,
):
    """Render recent actual trajectories and return a W&B GIF video."""
    try:
        import wandb
        from CrowdSim.tools.render_navigation_fast import render_nav_gif_bytes
    except ImportError:
        return None
    cfg = nav_manager.config
    gif_bytes = render_nav_gif_bytes(
        obstacle_map=nav_manager.obstacle_map,
        resolution=float(cfg.map_resolution),
        origin_xy=tuple(cfg.map_origin_xy),
        num_humanoids=int(cfg.num_humanoids),
        num_robots=int(cfg.num_robots),
        paths_xy=[np.asarray(path) for path in nav_manager.paths_xy],
        goals_xy=np.asarray(nav_manager.goals_xy, dtype=np.float32),
        trajectory_log_path=getattr(nav_manager, "trajectory_log_path", None),
        n_frames=int(n_frames),
        fps=float(fps),
        scale=float(scale),
    )
    if gif_bytes is None:
        return None
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(gif_bytes)
    print(
        f"[GRPO][GIF] Saved {output_path} "
        f"({len(gif_bytes) // 1024} KiB)."
    )
    return wandb.Video(io.BytesIO(gif_bytes), format="gif", fps=int(fps))


def checkpoint_model_shape(path: Path) -> tuple[int, int, int]:
    """Read the trajectory architecture needed before constructing the policy."""
    if not path.is_file():
        raise FileNotFoundError(f"Flow checkpoint not found: {path}")
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    state = ckpt.get("model")
    if not isinstance(state, dict):
        raise ValueError(f"Flow checkpoint has no model state: {path}")

    architecture = flow_checkpoint_architecture(ckpt)
    pos_embed = state.get("traj_pos_embed.weight")
    if pos_embed is None or pos_embed.ndim != 2:
        raise ValueError(
            f"Cannot infer horizon/decoder_dim from checkpoint {path}: "
            "traj_pos_embed.weight is missing"
        )
    horizon = int(architecture.get("horizon", pos_embed.shape[0]))
    decoder_dim = int(architecture.get("decoder_dim", pos_embed.shape[1]))

    layer_ids = {
        int(key.split(".")[2])
        for key in state
        if key.startswith("decoder.layers.")
        and len(key.split(".")) > 2
        and key.split(".")[2].isdigit()
    }
    inferred_layers = max(layer_ids) + 1 if layer_ids else 16
    decoder_layers = int(architecture.get("decoder_layers", inferred_layers))
    return horizon, decoder_dim, decoder_layers


def configure_condition_frozen_finetuning(
    flow: SDEFlowPolicy,
) -> list[torch.nn.Parameter]:
    """Freeze everything producing condition tokens; train the flow model."""
    frozen_prefixes = (
        "vector_encoder.",
        "map_encoder.",
        "depth_encoder.",
        "rgb_encoder.",
        "rgbd_encoder.",
        "navdp_to_cfm.",
        "local_bev_encoder.",
        "feature_proj.",
        "goal_proj.",
    )
    trainable = []
    for name, parameter in flow.named_parameters():
        is_trainable = not name.startswith(frozen_prefixes)
        parameter.requires_grad_(is_trainable)
        if is_trainable:
            trainable.append(parameter)

    if not trainable:
        raise RuntimeError("No post-condition flow parameters were found.")

    # Both ViT wrappers expose ``freeze`` and ``vit``.  Set the runtime flag
    # as well as requires_grad so their forward methods use no_grad().
    for encoder_name in ("depth_encoder", "rgb_encoder"):
        encoder = getattr(flow, encoder_name, None)
        if encoder is not None and hasattr(encoder, "vit"):
            encoder.freeze = True
            encoder.vit.eval()

    # Gradients remain enabled in eval mode.  Keeping the whole policy in
    # eval mode guarantees deterministic cached conditions from both DINO
    # backbones; the flow Transformer is configured with dropout=0.
    flow.eval()
    return trainable


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="FlowGRPO fine-tuning of FlowTrajectoryPolicy (rule reward).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--env-config",   default="CrowdSim/config/train/flow_grpo.yaml")
    p.add_argument("--flow-ckpt", default=None,
                   help="Stage-1/2 flow checkpoint to fine-tune from.")
    p.add_argument(
        "--resume",
        default=None,
        help="Resume a GRPO checkpoint, including optimizer and robot step.",
    )
    p.add_argument("--headless",     action="store_true")
    p.add_argument("--output-dir",   default=None,
                   help="Optional runtime override for grpo.train.output_dir.")
    p.add_argument("--no-wandb",       action="store_true")
    return p.parse_args()


def apply_yaml_training_config(
    args: argparse.Namespace,
    config: dict,
) -> None:
    """Load all GRPO optimization parameters from the environment YAML."""
    grpo_cfg = config.get("grpo")
    if not isinstance(grpo_cfg, dict):
        raise ValueError("Environment config must define a 'grpo' mapping.")
    train_cfg = grpo_cfg.get("train")
    if not isinstance(train_cfg, dict):
        raise ValueError("Environment config must define a 'grpo.train' mapping.")
    navigation_cfg = config.get("navigation")
    if not isinstance(navigation_cfg, dict) or "num_robots" not in navigation_cfg:
        raise ValueError("Environment config must define navigation.num_robots.")
    args.num_envs = int(navigation_cfg["num_robots"])
    if args.num_envs <= 0:
        raise ValueError("navigation.num_robots must be positive")

    typed_fields = {
        "rollout_steps": int,
        "total_steps": int,
        "group_size": int,
        "noise_level": float,
        "clip_range": float,
        "adv_clip_max": float,
        "num_inner_epochs": int,
        "minibatch_size": int,
        "lr": float,
        "weight_decay": float,
        "max_grad_norm": float,
        "save_interval": int,
        "output_dir": str,
        "wandb": bool,
    }
    missing = [key for key in typed_fields if key not in train_cfg]
    if missing:
        raise ValueError(f"Missing grpo.train fields: {missing}")

    output_dir_override = args.output_dir
    no_wandb_override = args.no_wandb
    resume_override = args.resume
    for key, value_type in typed_fields.items():
        setattr(args, key, value_type(train_cfg[key]))

    if output_dir_override is not None:
        args.output_dir = output_dir_override
    args.resume = (
        resume_override
        if resume_override is not None
        else train_cfg.get("resume")
    )
    args.no_wandb = no_wandb_override or not args.wandb

    positive_fields = (
        "rollout_steps", "total_steps", "group_size",
        "num_inner_epochs", "minibatch_size", "lr", "max_grad_norm",
        "noise_level", "adv_clip_max",
    )
    invalid = [key for key in positive_fields if getattr(args, key) <= 0]
    if invalid:
        raise ValueError(f"grpo.train fields must be positive: {invalid}")
    if not 0.0 < args.clip_range < 1.0:
        raise ValueError("grpo.train.clip_range must be in (0, 1)")
    if args.weight_decay < 0.0:
        raise ValueError("grpo.train.weight_decay must be non-negative")
    if args.group_size < 2:
        raise ValueError("grpo.train.group_size must be at least 2")
    if args.save_interval < 0:
        raise ValueError("grpo.train.save_interval must be non-negative")
    if not args.output_dir:
        raise ValueError("grpo.train.output_dir must not be empty")


# ─────────────────────────────────────────────────────────────────────────────
# Training
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    args   = parse_args()
    config = load_config(cfg_path(args.env_config))
    apply_yaml_training_config(args, config)
    resume_path = (
        Path(args.resume).expanduser().resolve() if args.resume else None
    )
    flow_ckpt_path = (
        Path(args.flow_ckpt).expanduser().resolve() if args.flow_ckpt else None
    )
    if resume_path is None and flow_ckpt_path is None:
        raise ValueError("Provide --flow-ckpt for a new run or --resume to continue one.")
    checkpoint_path = resume_path or flow_ckpt_path
    assert checkpoint_path is not None
    checkpoint_payload = torch.load(
        checkpoint_path, map_location="cpu", weights_only=False
    )
    checkpoint_architecture = apply_flow_checkpoint_to_config(
        config, checkpoint_payload
    )
    horizon, decoder_dim, decoder_layers = checkpoint_model_shape(checkpoint_path)
    print(
        "[GRPO] Checkpoint architecture: "
        f"horizon={horizon}, decoder_dim={decoder_dim}, "
        f"decoder_layers={decoder_layers}."
    )
    reward_cfg = config["grpo"].get("reward")
    if not isinstance(reward_cfg, dict):
        raise ValueError("Environment config must define a 'grpo.reward' mapping.")
    reward_fields = {
        "w_goal": "goal_weight",
        "w_wall": "wall_weight",
        "w_smooth": "smooth_weight",
        "w_first_action": "first_action_weight",
        "w_agent": "agent_weight",
        "wall_distance": "wall_distance",
        "agent_distance": "agent_distance",
    }
    missing_reward = [
        yaml_key for yaml_key in reward_fields.values()
        if yaml_key not in reward_cfg
    ]
    if missing_reward:
        raise ValueError(f"Missing grpo.reward fields: {missing_reward}")
    for arg_key, yaml_key in reward_fields.items():
        setattr(args, arg_key, float(reward_cfg[yaml_key]))

    resource_cfg = config["grpo"].get("resource", {})
    if not isinstance(resource_cfg, dict):
        raise ValueError("grpo.resource must be a mapping.")
    visualization_cfg = config["grpo"].get("visualization", {})
    if not isinstance(visualization_cfg, dict):
        raise ValueError("grpo.visualization must be a mapping.")
    metrics_cfg = config["grpo"].get("metrics", {})
    if not isinstance(metrics_cfg, dict):
        raise ValueError("grpo.metrics must be a mapping.")
    args.resource_cfg = resource_cfg
    args.visualization_cfg = visualization_cfg
    args.moving_threshold = float(metrics_cfg.get("moving_threshold", 0.05))
    if not 0.0 <= args.moving_threshold < 1.0:
        raise ValueError("grpo.metrics.moving_threshold must be in [0, 1).")
    memory_estimate = estimate_grpo_memory_lower_bound_gb(
        checkpoint_path,
        rollout_steps=args.rollout_steps,
        num_envs=args.num_envs,
        group_size=args.group_size,
    )
    args.gpu_index, _ = wait_for_gpu_memory(resource_cfg, memory_estimate)

    result = build_env(config, num_envs=args.num_envs, headless=args.headless)
    env, agent, nav_manager, runtime = result
    device = runtime.fabric.device

    if resume_path is not None and resume_path.parent.name == "ckpt":
        run_dir = resume_path.parent.parent
    else:
        run_dir = Path(args.output_dir) / time.strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"[GRPO] Run directory: {run_dir}")

    # ── Build flow policy + load checkpoint ──
    flow, loaded_step, _ = SDEFlowPolicy.from_checkpoint(
        checkpoint_path, device=device
    )
    start_step = loaded_step if resume_path is not None else 0
    mode = "Resumed" if resume_path is not None else "Loaded pretrained"
    print(
        f"[GRPO] {mode} checkpoint {checkpoint_path.name}  "
        f"checkpoint_step={loaded_step}  training_step={start_step}  "
        f"params={sum(p.numel() for p in flow.parameters()):,}"
    )

    trainable_parameters = configure_condition_frozen_finetuning(flow)
    trainable_count = sum(parameter.numel() for parameter in trainable_parameters)
    total_count = sum(parameter.numel() for parameter in flow.parameters())
    print(
        "[GRPO] Frozen condition encoder; fine-tuning post-condition flow: "
        f"trainable={trainable_count:,}/{total_count:,} parameters."
    )
    print_flow_model_summary(flow, title="FlowGRPO")
    optimizer = torch.optim.AdamW(
        trainable_parameters,
        lr=args.lr,
        betas=(0.9, 0.999),
        weight_decay=args.weight_decay,
        eps=1e-8,
    )
    if resume_path is not None:
        resume_checkpoint = torch.load(
            resume_path, map_location=device, weights_only=False
        )
        optimizer_state = resume_checkpoint.get("optimizer")
        if not isinstance(optimizer_state, dict):
            raise ValueError(
                f"Resume checkpoint {resume_path} has no optimizer state."
            )
        stored_noise = resume_checkpoint.get("noise_level")
        if stored_noise is not None and float(stored_noise) != float(args.noise_level):
            raise ValueError(
                f"Resume noise_level mismatch: checkpoint={stored_noise}, "
                f"config={args.noise_level}."
            )
        optimizer.load_state_dict(optimizer_state)
        if "torch_rng_state" in resume_checkpoint:
            torch.set_rng_state(resume_checkpoint["torch_rng_state"].cpu())
        if "numpy_rng_state" in resume_checkpoint:
            np.random.set_state(resume_checkpoint["numpy_rng_state"])
        cuda_rng_state = resume_checkpoint.get("cuda_rng_state_all")
        if torch.cuda.is_available() and cuda_rng_state is not None:
            torch.cuda.set_rng_state_all(cuda_rng_state)
        print(f"[GRPO] Restored optimizer and RNG state from {resume_path}.")

    wandb_run = None
    if not args.no_wandb:
        try:
            import wandb
            resolved_args = {
                key: str(value) if isinstance(value, Path) else value
                for key, value in vars(args).items()
            }
            wandb_run = wandb.init(
                project="crowdsim-flow-grpo",
                name=f"grpo_{run_dir.name}",
                dir=str(run_dir),
                config={
                    # Keep the complete source YAML as well as resolved
                    # argparse values, since the latter include CLI overrides.
                    "source_yaml": str(args.env_config),
                    "yaml_config": config,
                    "args": resolved_args,
                    "navigation": config.get("navigation", {}),
                    "grpo": config.get("grpo", {}),
                    "model": flow.checkpoint_architecture(),
                    "checkpoint": {
                        "path": str(checkpoint_path),
                        "resume": str(resume_path) if resume_path else None,
                        "loaded_step": loaded_step,
                    },
                    "finetuning": {
                        "mode": "post_condition_flow",
                        "total_params": total_count,
                        "trainable_params": trainable_count,
                        "frozen_condition_modules": [
                            "vector_encoder",
                            "depth_encoder",
                            "rgb_encoder",
                            "local_bev_encoder",
                            "feature_proj",
                            "goal_proj",
                        ],
                    },
                    "optimizer": {
                        "name": "AdamW",
                        "lr": args.lr,
                        "betas": [0.9, 0.999],
                        "weight_decay": args.weight_decay,
                        "eps": 1.0e-8,
                        "max_grad_norm": args.max_grad_norm,
                    },
                    "runtime": {
                        "device": str(device),
                        "gpu_index": args.gpu_index,
                        "run_dir": str(run_dir),
                        "memory_lower_bound_gb": memory_estimate,
                    },
                    # Retain existing top-level keys for old dashboards and
                    # run filters while adding the structured config above.
                    **resolved_args,
                },
            )
        except ImportError:
            pass

    train_loop(
        flow, env, agent, nav_manager, optimizer, trainable_parameters,
        args, device, run_dir, wandb_run, start_step,
    )


def train_loop(
    flow, env, agent, nav_manager, optimizer, trainable_parameters,
    args, device, run_dir, wandb_run, start_step,
):
    n_r = nav_manager.config.num_robots
    depth_enabled = nav_manager.config.rl_depth_enabled
    rgb_enabled   = getattr(nav_manager.config, "rl_rgb_enabled", False)
    headless = getattr(getattr(env, "simulator", None), "headless", False)

    print(
        f"[GRPO] Training: robots={n_r}  obs_dim={nav_manager.robot_rl_obs_dim}  "
        f"group={args.group_size}  rollout={args.rollout_steps}  "
        f"flow_steps={flow.flow_steps}  minibatch={args.minibatch_size}  "
        f"inner_epochs={args.num_inner_epochs}  "
        f"noise={args.noise_level:g}  clip={args.clip_range:g}  "
        f"lr={args.lr:g}  total_steps={args.total_steps}."
    )

    robot_steps = start_step
    next_save = ((robot_steps // args.save_interval) + 1) * args.save_interval if args.save_interval > 0 else None
    visualization_cfg = args.visualization_cfg
    visualization_enabled = bool(visualization_cfg.get("enabled", True))
    visualization_interval = int(
        visualization_cfg.get("interval_steps", 20_000)
    )
    next_visualization = (
        ((robot_steps // visualization_interval) + 1) * visualization_interval
        if visualization_enabled and visualization_interval > 0
        else None
    )
    episode_lengths = torch.zeros(n_r, device=device, dtype=torch.long)
    completed_lengths: deque = deque(maxlen=100)
    done_indices = None
    zero_float = torch.zeros(n_r, dtype=torch.float32, device=device)
    zero_bool = torch.zeros(n_r, dtype=torch.bool, device=device)

    while robot_steps < args.total_steps:
        # ── Flat buffers for this rollout ──
        condition_buf = []
        latent_buf, next_latent_buf = [], []
        timestep_buf, logp_buf, rew_buf = [], [], []
        rollout_accum = {
            key: torch.zeros((), device=device)
            for key in (
                "progress", "goal_distance", "reached", "collision",
                "timeout", "stuck", "completed",
            )
        }
        reward_component_accum = {
            f"{scope}_{key}": torch.zeros((), device=device)
            for scope in ("candidate", "selected")
            for key in ("goal", "wall", "agent", "smooth", "first_action")
        }
        candidate_accum = {
            key: torch.zeros((), device=device)
            for key in (
                "first_v_sum", "first_v_low_count", "moving_count_sum",
                "all_stop_group_count", "selected_v_sum", "selected_w_sum",
                "selected_abs_w_sum",
            )
        }

        for _ in range(args.rollout_steps):
            obs, _ = env.reset(done_indices)
            obs = agent.add_agent_info_to_obs(obs)
            obs_td = agent.obs_dict_to_tensordict(obs)
            with torch.no_grad():
                model_outs = agent.model(obs_td)
                humanoid_action = model_outs.get("mean_action", model_outs["action"])

            robot_obs, robot_neighbors, neighbor_mask, robot_depth, _robot_map = nav_manager.get_robot_rl_observations()
            if flow.map_enabled:
                if _robot_map is None:
                    raise ValueError(
                        "CFM checkpoint requires map input, but CrowdSim returned none"
                    )
                robot_obs = torch.cat(
                    (robot_obs, _robot_map.flatten(start_dim=1)), dim=1
                )
            robot_rgb = getattr(nav_manager, "_robot_last_rgb", None) if rgb_enabled else None

            # ── 1. sample a group of N trajectories ──
            with torch.no_grad():
                grp = flow.sample_group(
                    robot_obs, robot_depth, robot_rgb,
                    n_group=args.group_size,
                    noise_level=args.noise_level,
                    neighbors=robot_neighbors, neighbor_mask=neighbor_mask,
                )
                # ── 2. rule-score each trajectory ──
                rewards, reward_components = flow.trajectory_reward(
                    grp["trajectories"], nav_manager,
                    w_goal=args.w_goal, w_wall=args.w_wall,
                    w_smooth=args.w_smooth, w_agent=args.w_agent,
                    w_first_action=args.w_first_action,
                    wall_distance=args.wall_distance,
                    agent_distance=args.agent_distance,
                    return_components=True,
                )
                # ── 3. execute the highest-scoring trajectory's first step ──
                best_n = rewards.argmax(dim=1)                 # (B,)
                robot_rows = torch.arange(n_r, device=device)
                a_t = grp["trajectories"][robot_rows, best_n, 0]  # (B, 2)

                for key, values in reward_components.items():
                    reward_component_accum[f"candidate_{key}"] += values.sum()
                    reward_component_accum[f"selected_{key}"] += (
                        values[robot_rows, best_n].sum()
                    )
                first_v = grp["trajectories"][:, :, 0, 0]
                moving = first_v > args.moving_threshold
                moving_count = moving.sum(dim=1)
                candidate_accum["first_v_sum"] += first_v.sum()
                candidate_accum["first_v_low_count"] += (~moving).sum()
                candidate_accum["moving_count_sum"] += moving_count.sum()
                candidate_accum["all_stop_group_count"] += (
                    moving_count == 0
                ).sum()
                candidate_accum["selected_v_sum"] += a_t[:, 0].sum()
                candidate_accum["selected_w_sum"] += a_t[:, 1].sum()
                candidate_accum["selected_abs_w_sum"] += a_t[:, 1].abs().sum()

            nav_manager.set_robot_rl_actions(a_t)
            _, _, humanoid_dones, _, _ = env.step(humanoid_action)
            if depth_enabled and headless:
                env.simulator._sim.render()
            _, _, robot_done, info, _, _, _, _ = (
                nav_manager.get_robot_rl_feedback()
            )

            # ── 4. store the group data (every group member, not just best) ──
            condition_buf.append(grp["condition"])
            latent_buf.append(grp["latents"])
            next_latent_buf.append(grp["next_latents"])
            timestep_buf.append(grp["timesteps"])
            logp_buf.append(grp["log_probs"])
            rew_buf.append(rewards)

            rollout_accum["progress"] += info.get("progress", zero_float).sum()
            rollout_accum["goal_distance"] += info.get(
                "distance_to_goal", zero_float
            ).sum()
            rollout_accum["reached"] += info.get(
                "reached", zero_bool
            ).float().sum()
            rollout_accum["collision"] += info.get(
                "collision", zero_bool
            ).float().sum()
            rollout_accum["timeout"] += info.get(
                "timeout", zero_bool
            ).float().sum()
            rollout_accum["stuck"] += info.get(
                "stuck", zero_bool
            ).float().sum()
            rollout_accum["completed"] += robot_done.float().sum()

            episode_lengths += 1
            if robot_done.any():
                ids = robot_done.nonzero(as_tuple=False).squeeze(-1)
                lengths = episode_lengths[ids].clamp_min(1)
                completed_lengths.extend(lengths.detach().cpu().tolist())
                episode_lengths[ids] = 0
                nav_manager.reset_robot_rl_episodes(robot_done)
                flow.reset_rgb_history(robot_done)
            done_indices = humanoid_dones.nonzero(as_tuple=False).squeeze(-1)
            robot_steps += n_r

        # ── Update: PPO-clipped GRPO on minibatches ──
        condition_all = torch.stack(condition_buf)       # (T, B, C, D)
        latent_all = torch.stack(latent_buf)             # (T, B, N, K, H, 2)
        next_latent_all = torch.stack(next_latent_buf)   # (T, B, N, K, H, 2)
        timestep_all = torch.stack(timestep_buf)         # (T, B, N, K)
        logp_all = torch.stack(logp_buf)                 # (T, B, N, K)
        rew_all = torch.stack(rew_buf)                   # (T, B, N)
        advantage_all = flow.group_advantages(
            rew_all, adv_clip_max=args.adv_clip_max
        )

        T, B, N, K = logp_all.shape
        flat_rollout = flatten_grpo_rollout(
            condition_all,
            latent_all,
            next_latent_all,
            timestep_all,
            logp_all,
            advantage_all,
        )
        stat_keys = (
            "actor_loss", "ratio_mean", "ratio_std", "ratio_p05", "ratio_p95",
            "ratio_clip_frac", "ratio_clip_low_frac", "ratio_clip_high_frac",
            "log_ratio_abs_mean", "approx_kl",
        )
        stats_acc = {key: 0.0 for key in stat_keys}
        stats_acc.update({"grad_norm": 0.0, "loss_calls": 0, "updates": 0})
        flow.eval()
        for _ in range(args.num_inner_epochs):
            perm = torch.randperm(T * B, device=device)
            for start in range(0, T * B, args.minibatch_size):
                mb = perm[start : start + args.minibatch_size]
                condition_mb = flat_rollout["condition"][mb]
                latent_mb = flat_rollout["latents"][mb]
                next_latent_mb = flat_rollout["next_latents"][mb]
                timestep_mb = flat_rollout["timesteps"][mb]
                logp_mb = flat_rollout["old_log_probs"][mb]
                advantage_mb = flat_rollout["advantages"][mb]

                optimizer.zero_grad(set_to_none=True)
                for timestep_index in range(K):
                    loss, st = flow.flow_grpo_loss(
                        latent_mb[:, :, timestep_index],
                        next_latent_mb[:, :, timestep_index],
                        timestep_mb[:, :, timestep_index],
                        logp_mb[:, :, timestep_index],
                        advantage_mb,
                        condition=condition_mb,
                        clip_range=args.clip_range,
                        noise_level=args.noise_level,
                    )
                    # Match upstream gradient accumulation across the complete
                    # sampled Flow chain while keeping one timestep's graph.
                    (loss / K).backward()
                    for key in stat_keys:
                        stats_acc[key] += st[key]
                    stats_acc["loss_calls"] += 1

                nn_clip = torch.nn.utils.clip_grad_norm_(
                    trainable_parameters, args.max_grad_norm
                )
                optimizer.step()
                stats_acc["grad_norm"] += float(nn_clip.detach().cpu())
                stats_acc["updates"] += 1

        loss_calls = max(stats_acc["loss_calls"], 1)
        updates = max(stats_acc["updates"], 1)
        stats = {key: stats_acc[key] / loss_calls for key in stat_keys}
        stats["grad_norm"] = stats_acc["grad_norm"] / updates
        reward_std = rew_all.std(dim=-1, unbiased=False)
        stats["reward_mean"] = float(rew_all.mean().cpu())
        stats["reward_std"] = float(reward_std.mean().cpu())
        stats["adv_std"] = float(
            advantage_all.std(unbiased=False).cpu()
        )
        stats["zero_std_group_frac"] = float(
            (reward_std <= 1e-8).float().mean().cpu()
        )
        recent_lengths = list(completed_lengths)
        mean_episode_length = sum(recent_lengths) / max(len(recent_lengths), 1)

        rollout_sums = {
            key: float(value.item()) for key, value in rollout_accum.items()
        }
        state_count = max(T * B, 1)
        candidate_count = max(state_count * N, 1)
        reward_component_sums = {
            key: float(value.item())
            for key, value in reward_component_accum.items()
        }
        candidate_sums = {
            key: float(value.item()) for key, value in candidate_accum.items()
        }
        for key in ("goal", "wall", "agent", "smooth", "first_action"):
            stats[f"reward_candidate_{key}"] = (
                reward_component_sums[f"candidate_{key}"] / candidate_count
            )
            stats[f"reward_selected_{key}"] = (
                reward_component_sums[f"selected_{key}"] / state_count
            )
        stats["candidate_first_v_mean"] = (
            candidate_sums["first_v_sum"] / candidate_count
        )
        stats["candidate_first_v_low_frac"] = (
            candidate_sums["first_v_low_count"] / candidate_count
        )
        stats["candidate_moving_count_mean"] = (
            candidate_sums["moving_count_sum"] / state_count
        )
        stats["candidate_all_stop_group_frac"] = (
            candidate_sums["all_stop_group_count"] / state_count
        )
        stats["selected_linear_velocity"] = (
            candidate_sums["selected_v_sum"] / state_count
        )
        stats["selected_angular_velocity"] = (
            candidate_sums["selected_w_sum"] / state_count
        )
        stats["selected_angular_velocity_abs"] = (
            candidate_sums["selected_abs_w_sum"] / state_count
        )
        progress_mean = rollout_sums["progress"] / state_count
        goal_distance_mean = rollout_sums["goal_distance"] / state_count
        completed_count = max(rollout_sums["completed"], 1.0)
        success_rate = rollout_sums["reached"] / completed_count
        collision_rate = rollout_sums["collision"] / completed_count
        timeout_rate = rollout_sums["timeout"] / completed_count
        stuck_rate = rollout_sums["stuck"] / completed_count

        print(
            f"[GRPO] robot_steps={robot_steps}  "
            f"episodes={int(rollout_sums['completed'])}  "
            f"ep_len={mean_episode_length:.1f}  "
            f"success={success_rate:.2f}  collision={collision_rate:.2f}  "
            f"timeout={timeout_rate:.2f}  stuck={stuck_rate:.2f}\n"
            f"       rollout: progress={progress_mean:.3f}  "
            f"goal_dist={goal_distance_mean:.3f}  "
            f"rule_reward={stats['reward_mean']:.3f}±{stats['reward_std']:.3f}\n"
            f"       update: "
            f"actor={stats['actor_loss']:.4f}  "
            f"ratio={stats['ratio_mean']:.3f}±{stats['ratio_std']:.3f} "
            f"[{stats['ratio_p05']:.3f},{stats['ratio_p95']:.3f}]  "
            f"clip={stats['ratio_clip_frac']:.2f}"
            f"(lo={stats['ratio_clip_low_frac']:.2f},"
            f"hi={stats['ratio_clip_high_frac']:.2f})  "
            f"kl={stats['approx_kl']:.4f}  grad={stats['grad_norm']:.3f}"
        )
        print(
            "       reward(candidate): "
            f"goal={stats['reward_candidate_goal']:.3f}  "
            f"wall={stats['reward_candidate_wall']:.3f}  "
            f"agent={stats['reward_candidate_agent']:.3f}  "
            f"smooth={stats['reward_candidate_smooth']:.3f}  "
            f"first={stats['reward_candidate_first_action']:.3f}\n"
            "       reward(selected): "
            f"goal={stats['reward_selected_goal']:.3f}  "
            f"wall={stats['reward_selected_wall']:.3f}  "
            f"agent={stats['reward_selected_agent']:.3f}  "
            f"smooth={stats['reward_selected_smooth']:.3f}  "
            f"first={stats['reward_selected_first_action']:.3f}\n"
            "       candidates: "
            f"first_v={stats['candidate_first_v_mean']:.3f}  "
            f"low={stats['candidate_first_v_low_frac']:.2f}  "
            f"moving/group={stats['candidate_moving_count_mean']:.2f}/{N}  "
            f"all_stop={stats['candidate_all_stop_group_frac']:.2f}  "
            f"selected: v={stats['selected_linear_velocity']:.3f}  "
            f"|w|={stats['selected_angular_velocity_abs']:.3f}"
        )
        if wandb_run is not None:
            wandb_run.log({
                "train/step": robot_steps,
                "episode/length": mean_episode_length,
                "episode/completed_in_rollout": rollout_sums["completed"],
                "rollout/progress_mean": progress_mean,
                "rollout/goal_distance_mean": goal_distance_mean,
                "rollout/success_rate": success_rate,
                "rollout/collision_rate": collision_rate,
                "rollout/timeout_rate": timeout_rate,
                "rollout/stuck_rate": stuck_rate,
                "loss/actor": stats["actor_loss"],
                "loss/grad_norm": stats["grad_norm"],
                "policy/ratio_mean": stats["ratio_mean"],
                "policy/ratio_std": stats["ratio_std"],
                "policy/ratio_p05": stats["ratio_p05"],
                "policy/ratio_p95": stats["ratio_p95"],
                "policy/clip_frac": stats["ratio_clip_frac"],
                "policy/clip_low_frac": stats["ratio_clip_low_frac"],
                "policy/clip_high_frac": stats["ratio_clip_high_frac"],
                "policy/log_ratio_abs_mean": stats["log_ratio_abs_mean"],
                "policy/approx_kl": stats["approx_kl"],
                "reward/rule_mean": stats["reward_mean"],
                "reward/rule_std": stats["reward_std"],
                "reward/zero_std_group_frac": stats["zero_std_group_frac"],
                "advantage/std": stats["adv_std"],
                "reward/goal": stats["reward_candidate_goal"],
                "reward/wall": stats["reward_candidate_wall"],
                "reward/agent": stats["reward_candidate_agent"],
                "reward/smooth": stats["reward_candidate_smooth"],
                "reward/first_action":
                    stats["reward_candidate_first_action"],
                "reward_selected/goal": stats["reward_selected_goal"],
                "reward_selected/wall": stats["reward_selected_wall"],
                "reward_selected/agent": stats["reward_selected_agent"],
                "reward_selected/smooth": stats["reward_selected_smooth"],
                "reward_selected/first_action":
                    stats["reward_selected_first_action"],
                "candidate/first_v_mean": stats["candidate_first_v_mean"],
                "candidate/first_v_low_frac":
                    stats["candidate_first_v_low_frac"],
                "candidate/moving_count_per_group":
                    stats["candidate_moving_count_mean"],
                "candidate/all_stop_group_frac":
                    stats["candidate_all_stop_group_frac"],
                "selected/linear_velocity":
                    stats["selected_linear_velocity"],
                "selected/angular_velocity":
                    stats["selected_angular_velocity"],
                "selected/angular_velocity_abs":
                    stats["selected_angular_velocity_abs"],
            }, step=robot_steps)

            try:
                gpu_status = query_gpu_status(args.gpu_index)
            except RuntimeError as exc:
                print(f"[GRPO][GPU] Runtime monitoring unavailable: {exc}")
            else:
                wandb_run.log({
                    "system/gpu_memory_used_gb": gpu_status["used_gb"],
                    "system/gpu_memory_free_gb": gpu_status["free_gb"],
                    "system/gpu_utilization": gpu_status["utilization"],
                    "system/gpu_temperature_c": gpu_status["temperature"],
                }, step=robot_steps)

        if next_visualization is not None and robot_steps >= next_visualization:
            video = render_grpo_trajectory_gif(
                nav_manager,
                run_dir / "viz" / f"trajectory_{robot_steps:09d}.gif",
                n_frames=int(visualization_cfg.get("frames", 600)),
                fps=float(visualization_cfg.get("fps", 15.0)),
                scale=float(visualization_cfg.get("scale", 1.0)),
            )
            if video is not None and wandb_run is not None:
                wandb_run.log({"viz/trajectory": video}, step=robot_steps)
            next_visualization += visualization_interval

        if next_save is not None and robot_steps >= next_save:
            save_ckpt(flow, optimizer, robot_steps, run_dir, args)
            next_save += args.save_interval

    save_ckpt(flow, optimizer, robot_steps, run_dir, args)
    print("[GRPO] Training complete.")
    import omni.kit.app
    omni.kit.app.get_app().post_quit()


def save_ckpt(flow, optimizer, step, run_dir, args) -> None:
    ckpt_dir = run_dir / "ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model_state = {
        key: value
        for key, value in flow.state_dict().items()
        if not key.startswith((
            "rgb_encoder.vit.",
            "local_bev_encoder.rgb_encoder.vit.",
        ))
    }
    torch.save(
        {
            "schema_version": 7,
            "architecture": flow.checkpoint_architecture(),
            "step": step,
            "model": model_state,
            "optimizer": optimizer.state_dict(),
            "noise_level": args.noise_level,
            "flow_grpo_sampling": "full_sde_chain",
            "torch_rng_state": torch.get_rng_state(),
            "numpy_rng_state": np.random.get_state(),
            "cuda_rng_state_all": (
                torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
            ),
        },
        ckpt_dir / "flow_grpo_latest.pt",
    )
    print(f"[GRPO] Saved checkpoint @ step {step} → {ckpt_dir / 'flow_grpo_latest.pt'}")


if __name__ == "__main__":
    main()
