"""Evaluate a point-goal NavDP checkpoint online in CrowdSim."""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from protomotions.utils.simulator_imports import import_simulator_before_torch  # noqa: E402

import_simulator_before_torch("isaaclab")

import torch  # noqa: E402

from CrowdSim.navdp.navdp_policy import (  # noqa: E402
    CrowdNavDPPolicy,
)
from CrowdSim.navdp.navdp_runtime import (  # noqa: E402
    FixedPeriodControlClock,
    OfficialNavDPMPC,
    RGBHistory,
    camera_pose_from_robot,
    camera_local_trajectories_to_world,
    clear_reset_actions,
    official_stop_trajectory,
    world_goals_to_camera_frame,
)
from CrowdSim.tools.panel_render import (  # noqa: E402
    BirdseyeRenderer,
)
from CrowdSim.utils.config_loader import cfg_path, load_config  # noqa: E402
from CrowdSim.world.builder import build_env  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", default="CrowdSim/config/eval/navdp_policy.yaml"
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(
        "--mode",
        choices=("eval", "gif"),
        default="eval",
        help="eval runs episode metrics; gif runs evaluation.steps and saves only GIF debug output.",
    )
    return parser.parse_args()


def load_policy(checkpoint_path: Path, device: torch.device) -> tuple[CrowdNavDPPolicy, str]:
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    policy = CrowdNavDPPolicy()
    if isinstance(payload, dict) and set(payload) >= {
        "model", "optimizer", "scheduler", "epoch", "global_step"
    }:
        state = payload["model"]
        if not isinstance(state, dict):
            raise ValueError("Training checkpoint field 'model' must be a state_dict")
        policy.load_state_dict(state, strict=True)
        source = f"CrowdSim fine-tuned epoch {int(payload['epoch'])}"
    else:
        report = policy.load_pretrained(payload)
        source = f"official cross-modal ({report['loaded']} tensors loaded)"
    return policy.to(device).eval(), source


@dataclass
class EpisodeMetrics:
    episode: int
    robot: int
    outcome: str
    steps: int
    time_s: float
    path_m: float
    min_distance_m: float
    optimal_m: float
    spl: float


def _latency_summary(values: list[float]) -> dict[str, float | None]:
    steady = np.asarray(values[min(10, len(values)):], dtype=np.float64)
    if not len(steady):
        steady = np.asarray(values, dtype=np.float64)
    if not len(steady):
        return {"mean_ms": None, "median_ms": None, "p95_ms": None}
    return {
        "mean_ms": float(steady.mean()),
        "median_ms": float(np.median(steady)),
        "p95_ms": float(np.percentile(steady, 95)),
    }


def _save_gif(frames: list, path: Path, fps: float) -> None:
    if not frames:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    quantized = [
        frame.convert("P", palette=Image.Palette.ADAPTIVE) for frame in frames
    ]
    quantized[0].save(
        path,
        save_all=True,
        append_images=quantized[1:],
        duration=int(round(1000.0 / max(fps, 1.0))),
        loop=0,
        optimize=False,
    )
    print(f"[NavDP] Candidate GIF saved: {path}")


def _save_metrics(
    path: Path,
    metrics: list[EpisodeMetrics],
    checkpoint: Path,
    source: str,
    latency_ms: list[float],
) -> None:
    if not metrics:
        raise ValueError("Evaluation produced no completed episodes")
    successes = [metric for metric in metrics if metric.outcome == "success"]
    count = len(metrics)
    valid_distances = [
        metric.min_distance_m for metric in metrics if metric.min_distance_m >= 0
    ]
    summary = {
        "episodes": count,
        "success_rate": sum(m.outcome == "success" for m in metrics) / count,
        "collision_rate": sum(m.outcome == "collision" for m in metrics) / count,
        "timeout_rate": sum(m.outcome == "timeout" for m in metrics) / count,
        "spl": float(np.mean([m.spl for m in metrics])),
        "average_success_time_s": (
            float(np.mean([m.time_s for m in successes])) if successes else None
        ),
        "average_success_path_m": (
            float(np.mean([m.path_m for m in successes])) if successes else None
        ),
        "average_min_distance_m": (
            float(np.mean(valid_distances)) if valid_distances else None
        ),
        "inference_latency": _latency_summary(latency_ms),
    }
    result = {
        "checkpoint": str(checkpoint),
        "checkpoint_source": source,
        "summary": summary,
        "episodes": [asdict(metric) for metric in metrics],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"[NavDP] Metrics saved: {path}")


def evaluate(
    config: dict,
    checkpoint_path: Path,
    mode: str,
    *,
    policy_loader=None,
    policy_label: str = "NavDP",
) -> None:
    evaluation = config["evaluation"]
    model_config = config["model"]
    controller_config = config["controller"]
    render_config = config["render"]
    navigation = config["navigation"]
    rl_config = navigation["rl"]
    wandb_config = config["wandb"]

    seed = int(evaluation["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    headless = bool(evaluation["headless"])
    if not headless and "DISPLAY" not in os.environ:
        print("[NavDP] DISPLAY is unavailable; using headless mode")
        headless = True
    result = build_env(config, headless=headless)
    if result is None:
        raise RuntimeError("CrowdSim environment initialization failed")
    env, agent, nav_manager, _ = result

    device_name = model_config["device"] or (
        "cuda:0" if torch.cuda.is_available() else "cpu"
    )
    device = torch.device(device_name)
    loader = policy_loader or (lambda path, dev, _model, _rl: load_policy(path, dev))
    policy, checkpoint_source = loader(
        checkpoint_path, device, model_config, rl_config
    )
    print(f"[{policy_label}] Loaded {checkpoint_source} on {device}")

    num_robots = int(nav_manager.config.num_robots)
    robot_offset = int(nav_manager.config.num_humanoids)
    history = RGBHistory(num_robots)
    controller = OfficialNavDPMPC(
        controller_type=str(controller_config.get("type", "trajectory_trend")),
        horizon=int(controller_config["horizon"]),
        max_linear_velocity=float(controller_config["max_linear_velocity"]),
        max_angular_velocity=float(controller_config["max_angular_velocity"]),
        action_linear_scale=float(rl_config["max_linear_velocity"]),
        action_angular_scale=float(rl_config["max_angular_velocity"]),
        control_index=int(controller_config["control_index"]),
        prediction_dt=float(controller_config["prediction_dt"]),
        trajectory_dt=float(controller_config.get("trajectory_dt", 0.16)),
        position_weight=float(controller_config["position_weight"]),
        heading_weight=float(controller_config["heading_weight"]),
        terminal_position_weight=float(controller_config["terminal_position_weight"]),
        terminal_heading_weight=float(controller_config["terminal_heading_weight"]),
        linear_control_weight=float(controller_config["linear_control_weight"]),
        angular_control_weight=float(controller_config["angular_control_weight"]),
        linear_delta_weight=float(controller_config["linear_delta_weight"]),
        angular_delta_weight=float(controller_config["angular_delta_weight"]),
        desired_velocity=float(controller_config.get("desired_velocity", 0.5)),
        reference_gap=int(controller_config.get("reference_gap", 3)),
        interpolation_ratio=int(controller_config.get("interpolation_ratio", 50)),
        solver_max_iterations=int(controller_config["solver_max_iterations"]),
        solver_acceptable_tolerance=float(
            controller_config["solver_acceptable_tolerance"]
        ),
        solver_acceptable_objective_change=float(
            controller_config["solver_acceptable_objective_change"]
        ),
    )
    candidates_count = int(
        model_config.get("candidates", model_config.get("sample_num", 16))
    )
    planning_period = float(model_config["planning_period"])
    # Controller choice selects the tracking formulation, not its scheduling
    # frequency. Both implementations follow the explicit YAML period.
    mpc_control_period = float(controller_config["control_period"])
    if candidates_count <= 0 or planning_period <= 0.0 or mpc_control_period <= 0.0:
        raise ValueError("candidates and planning/control periods must be positive")

    renderer = BirdseyeRenderer(
        str(getattr(nav_manager.config, "map_path", "")) or None,
        tuple(getattr(nav_manager.config, "map_origin_xy", (0.0, 0.0))),
        float(getattr(nav_manager.config, "map_resolution", 0.05)),
        tile_px=int(render_config["tile_px"]),
        robot_radius=float(navigation["local"]["agent_radius"]),
        goal_tolerance=float(navigation["goal_tolerance"]),
        trail_len=int(render_config["trail_length"]),
    )
    rendered_frames = []
    robot_trails = [
        deque(maxlen=int(render_config["trail_length"]))
        for _ in range(num_robots)
    ]

    episodes_per_robot = int(evaluation["episodes_per_robot"])
    evaluation_enabled = mode == "eval"
    debug_steps = int(evaluation["steps"])
    if not evaluation_enabled and debug_steps <= 0:
        raise ValueError("evaluation.steps must be positive in GIF debug mode")
    timeout_steps = int(evaluation["timeout_steps"])
    hz = float(navigation["update_hz"])
    planning_clock = FixedPeriodControlClock(planning_period, 1.0 / hz)
    history_clock = FixedPeriodControlClock(
        float(model_config.get("history_period", 0.16)), 1.0 / hz
    )
    mpc_clock = FixedPeriodControlClock(mpc_control_period, 1.0 / hz)
    completed = np.zeros(num_robots, dtype=np.int64)
    episode_steps = np.zeros(num_robots, dtype=np.int64)
    path_lengths = np.zeros(num_robots, dtype=np.float64)
    min_distances = np.full(num_robots, np.inf, dtype=np.float64)
    previous_positions: list[np.ndarray | None] = [None] * num_robots
    episode_starts: list[np.ndarray | None] = [None] * num_robots
    metrics: list[EpisodeMetrics] = []
    latency_ms: list[float] = []
    robot_action = torch.zeros(num_robots, 2, device=device)
    latest_camera_local_candidate_trajectories: torch.Tensor | None = None
    latest_selected_indices: torch.Tensor | None = None
    latest_world_camera_trajectories: np.ndarray | None = None
    pending_reset = np.zeros(num_robots, dtype=bool)
    needs_replan = True
    latest_camera_rgb_history: torch.Tensor | None = None
    done_indices = None
    global_step = 0
    agent.eval()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = cfg_path(evaluation["output_dir"], PROJECT_ROOT) / timestamp
    output_dir.mkdir(parents=True, exist_ok=False)
    wandb_run = None
    wandb_module = None
    if bool(wandb_config["enabled"]):
        try:
            import wandb as wandb_module
        except ImportError as error:
            raise RuntimeError(
                "W&B logging is enabled but wandb is not installed"
            ) from error
        init_kwargs = {
            "project": str(wandb_config["project"]),
            "name": wandb_config["name"] or f"navdp_{mode}_{timestamp}",
            "dir": str(output_dir),
            "config": {**config, "run_mode": mode},
            "job_type": "eval",
            "tags": list(wandb_config["tags"]),
        }
        if wandb_config["entity"]:
            init_kwargs["entity"] = str(wandb_config["entity"])
        wandb_run = wandb_module.init(**init_kwargs)

    if evaluation_enabled:
        print(
            f"[NavDP] Evaluating {episodes_per_robot} episodes/robot with "
            f"{num_robots} robots, {candidates_count} candidates, "
            f"planning every {planning_period:.1f}s, MPC at "
            f"{1.0 / mpc_control_period:.1f} Hz"
        )
    else:
        print(
            f"[NavDP] GIF debug for {debug_steps} steps with {num_robots} robots, "
            f"{candidates_count} candidates, planning every {planning_period:.1f}s, "
            f"MPC at {1.0 / mpc_control_period:.1f} Hz"
        )
    try:
        while (
            np.any(completed < episodes_per_robot)
            if evaluation_enabled else global_step < debug_steps
        ):
            observation, _ = env.reset(done_indices)
            observation = agent.add_agent_info_to_obs(observation)
            observation_td = agent.obs_dict_to_tensordict(observation)
            with torch.no_grad():
                output = agent.model(observation_td)
                humanoid_action = output.get("mean_action", output["action"])
                _, neighbors, neighbor_mask, camera_depth, _ = (
                    nav_manager.get_robot_rl_observations()
                )
                camera_rgb = nav_manager._robot_last_rgb
            if camera_rgb is None or camera_depth is None:
                raise RuntimeError("NavDP evaluation requires RGB and depth")

            positions, velocities = nav_manager._read_agent_state()
            world_robot_xy = positions[
                robot_offset:robot_offset + num_robots, :2
            ]
            world_robot_yaw = nav_manager.robot_yaws()
            world_robot_velocity_xy = velocities[
                robot_offset:robot_offset + num_robots, :2
            ]
            actual_actions = np.stack(
                (
                    world_robot_velocity_xy[:, 0] * np.cos(world_robot_yaw)
                    + world_robot_velocity_xy[:, 1] * np.sin(world_robot_yaw),
                    nav_manager._robot_angular_velocities(),
                ),
                axis=-1,
            )
            world_goal_xy = nav_manager.goals_xy[
                robot_offset:robot_offset + num_robots
            ]
            (
                world_camera_position,
                rotation_camera_to_world,
                world_camera_yaw,
            ) = camera_pose_from_robot(
                world_robot_xy,
                world_robot_yaw,
                np.asarray(config["sensors"]["camera"]["pos"], dtype=np.float64),
            )

            force_replan = needs_replan
            if history_clock.step(force=force_replan):
                latest_camera_rgb_history = history.push(camera_rgb)
            planning_tick = planning_clock.step(force=force_replan)
            if planning_tick:
                if latest_camera_rgb_history is None:
                    raise RuntimeError("RGB history has not been initialized")
                camera_rgb_history = latest_camera_rgb_history.to(
                    device, non_blocking=True
                )
                camera_depth_device = camera_depth.to(device, non_blocking=True)
                camera_point_goal = world_goals_to_camera_frame(
                    world_camera_position[:, :2],
                    world_camera_yaw,
                    world_goal_xy,
                ).to(device, non_blocking=True)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                started = time.perf_counter()
                with torch.inference_mode():
                    (
                        latest_camera_local_candidate_trajectories,
                        scores,
                    ) = policy.sample_candidates(
                        camera_rgb_history,
                        camera_depth_device,
                        camera_point_goal,
                        num_candidates=candidates_count,
                    )
                    latest_selected_indices = scores.argmax(dim=1)
                    rows = torch.arange(num_robots, device=device)
                    camera_local_selected_trajectory = (
                        latest_camera_local_candidate_trajectories[
                            rows, latest_selected_indices
                        ]
                    )
                    if bool(model_config.get("apply_stop_trajectory", True)):
                        camera_local_selected_trajectory = official_stop_trajectory(
                            camera_local_selected_trajectory,
                            scores,
                            float(model_config["stop_threshold"]),
                        )
                    reference_world_camera_trajectories = (
                        camera_local_trajectories_to_world(
                            camera_local_selected_trajectory.detach().cpu().numpy(),
                            world_camera_position,
                            rotation_camera_to_world,
                        )
                    )
                    controller.set_reference_world_camera_trajectories(
                        reference_world_camera_trajectories
                    )
                    camera_local_candidate_trajectories_numpy = (
                        latest_camera_local_candidate_trajectories.detach()
                        .cpu()
                        .numpy()
                    )
                    world_camera_trajectories = []
                    for robot_id in range(num_robots):
                        selected_id = int(
                            latest_selected_indices[robot_id].item()
                        )
                        order = [selected_id] + [
                            index for index in range(candidates_count)
                            if index != selected_id
                        ]
                        world_camera_trajectories.append(camera_local_trajectories_to_world(
                            camera_local_candidate_trajectories_numpy[
                                robot_id, order
                            ],
                            np.repeat(
                                world_camera_position[robot_id:robot_id + 1],
                                candidates_count,
                                axis=0,
                            ),
                            np.repeat(
                                rotation_camera_to_world[
                                    robot_id:robot_id + 1
                                ],
                                candidates_count,
                                axis=0,
                            ),
                        ))
                    latest_world_camera_trajectories = np.stack(
                        world_camera_trajectories
                    )
                    needs_replan = False
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                latency_ms.append((time.perf_counter() - started) * 1000.0)

            mpc_tick = mpc_clock.step(force=force_replan)
            if mpc_tick:
                # Close the loop from the latest pose while holding the sampled
                # trajectory fixed for the full three-second macro step.
                robot_action = controller(
                    world_camera_position[:, :2],
                    world_camera_yaw,
                    device=device,
                )

                if (
                    latest_world_camera_trajectories is not None
                    and len(rendered_frames) < int(render_config["max_frames"])
                ):
                    for robot_id in range(num_robots):
                        if pending_reset[robot_id]:
                            robot_trails[robot_id].clear()
                        robot_trails[robot_id].append(
                            renderer._w2p(world_robot_xy[robot_id])
                        )
                    physical_actions = robot_action.detach().cpu().numpy().copy()
                    physical_actions[:, 0] *= float(rl_config["max_linear_velocity"])
                    physical_actions[:, 1] *= float(rl_config["max_angular_velocity"])
                    rendered_frames.append(renderer.render(
                        {
                            "all_robot_xys": world_robot_xy,
                            "all_robot_yaws": world_robot_yaw,
                            "hum_xys": positions[:robot_offset, :2],
                            "all_goal_xys": world_goal_xy,
                            "world_camera_trajectories": latest_world_camera_trajectories,
                            "actual_actions": actual_actions,
                        },
                        physical_actions,
                        [list(trail) for trail in robot_trails],
                        None,
                    ))
                    pending_reset[:] = False

            nav_manager.set_robot_rl_actions(robot_action)
            _, _, dones, _, _ = env.step(humanoid_action)
            _, _, robot_done, info, _, _, _, _ = nav_manager.get_robot_rl_feedback()
            done_indices = dones.nonzero(as_tuple=False).squeeze(-1)

            terminal_positions, _ = nav_manager._read_agent_state()
            starts = nav_manager.starts_xy[robot_offset:robot_offset + num_robots].copy()
            terminal_goals = nav_manager.goals_xy[
                robot_offset:robot_offset + num_robots
            ].copy()
            for robot_id in range(num_robots):
                position = terminal_positions[robot_offset + robot_id, :2].copy()
                if episode_starts[robot_id] is None:
                    episode_starts[robot_id] = starts[robot_id]
                    previous_positions[robot_id] = starts[robot_id]
                path_lengths[robot_id] += float(
                    np.linalg.norm(position - previous_positions[robot_id])
                )
                previous_positions[robot_id] = position
                episode_steps[robot_id] += 1
                if neighbors is not None and neighbor_mask is not None:
                    distances = neighbors[robot_id, :, 0][neighbor_mask[robot_id]]
                    if distances.numel():
                        distance_m = float(distances.min()) * float(
                            nav_manager.config.neighbor_radius
                        )
                        min_distances[robot_id] = min(
                            min_distances[robot_id], distance_m
                        )

            native_done = robot_done.detach().cpu().numpy().astype(bool)
            end_mask = native_done | (episode_steps >= timeout_steps)
            for robot_id in np.flatnonzero(end_mask):
                if evaluation_enabled and completed[robot_id] < episodes_per_robot:
                    reached = bool(info["reached"][robot_id].item())
                    collision = bool(info["collision"][robot_id].item())
                    outcome = "success" if reached else "collision" if collision else "timeout"
                    optimal = float(np.linalg.norm(starts[robot_id] - terminal_goals[robot_id]))
                    path = float(path_lengths[robot_id])
                    spl = float(reached) * optimal / max(optimal, path, 1e-6)
                    metric = EpisodeMetrics(
                        episode=len(metrics), robot=int(robot_id), outcome=outcome,
                        steps=int(episode_steps[robot_id]),
                        time_s=float(episode_steps[robot_id] / hz), path_m=path,
                        min_distance_m=(float(min_distances[robot_id])
                                        if np.isfinite(min_distances[robot_id]) else -1.0),
                        optimal_m=optimal, spl=spl,
                    )
                    metrics.append(metric)
                    completed[robot_id] += 1
                    print(
                        f"[NavDP] episode={metric.episode:04d} robot={robot_id} "
                        f"result={outcome} time={metric.time_s:.1f}s "
                        f"path={path:.2f}m min_dist={metric.min_distance_m:.2f}m "
                        f"SPL={spl:.3f}"
                    )
                    if wandb_run is not None:
                        wandb_run.log({
                            "episode/index": metric.episode,
                            "episode/robot": metric.robot,
                            "episode/success": float(metric.outcome == "success"),
                            "episode/collision": float(metric.outcome == "collision"),
                            "episode/timeout": float(metric.outcome == "timeout"),
                            "episode/steps": metric.steps,
                            "episode/time_s": metric.time_s,
                            "episode/path_m": metric.path_m,
                            "episode/min_distance_m": metric.min_distance_m,
                            "episode/optimal_m": metric.optimal_m,
                            "episode/SPL": metric.spl,
                        }, step=len(metrics))
                episode_steps[robot_id] = 0
                path_lengths[robot_id] = 0.0
                min_distances[robot_id] = np.inf
                previous_positions[robot_id] = None
                episode_starts[robot_id] = None

            if end_mask.any():
                history.reset(end_mask)
                latest_camera_rgb_history = None
                pending_reset |= end_mask
                # A reset invalidates the cached world trajectory. Replan all
                # robots on the next frame so no new episode tracks an old
                # episode's path, even when it resets between periodic ticks.
                needs_replan = True
                robot_action = clear_reset_actions(robot_action, end_mask)
            nav_manager.reset_robot_rl_episodes(end_mask)
            # A camera read may temporarily fail immediately after teleport.
            # Zero only the reset robots' fallback cache so a failure cannot
            # insert the terminal RGB/depth frame from the previous episode.
            if end_mask.any():
                reset_on_sensor = torch.as_tensor(
                    end_mask, dtype=torch.bool,
                    device=nav_manager._robot_last_rgb.device,
                )
                nav_manager._robot_last_rgb[reset_on_sensor] = 0
                nav_manager._robot_last_depth[reset_on_sensor] = 0
            global_step += 1
    except KeyboardInterrupt:
        print("[NavDP] Evaluation interrupted")

    gif_path = output_dir / "candidates.gif"
    _save_gif(
        rendered_frames, gif_path,
        float(render_config["fps"]),
    )
    if evaluation_enabled:
        metrics_path = output_dir / "metrics.json"
        _save_metrics(
            metrics_path, metrics, checkpoint_path,
            checkpoint_source, latency_ms,
        )
        summary = json.loads(
            metrics_path.read_text(encoding="utf-8")
        )["summary"]
        print(
            f"[NavDP] SR={summary['success_rate']:.1%} "
            f"CR={summary['collision_rate']:.1%} "
            f"TO={summary['timeout_rate']:.1%} SPL={summary['spl']:.3f}"
        )
        if wandb_run is not None and wandb_module is not None:
            columns = list(asdict(metrics[0]).keys()) if metrics else []
            table = wandb_module.Table(
                columns=columns,
                data=[list(asdict(metric).values()) for metric in metrics],
            )
            evaluation_log = {
                "evaluation/success_rate": summary["success_rate"],
                "evaluation/collision_rate": summary["collision_rate"],
                "evaluation/timeout_rate": summary["timeout_rate"],
                "evaluation/SPL": summary["spl"],
                "evaluation/episodes": table,
            }
            optional_metrics = {
                "evaluation/average_success_time_s": summary["average_success_time_s"],
                "evaluation/average_success_path_m": summary["average_success_path_m"],
                "evaluation/average_min_distance_m": summary["average_min_distance_m"],
                "evaluation/inference_mean_ms": summary["inference_latency"]["mean_ms"],
                "evaluation/inference_p95_ms": summary["inference_latency"]["p95_ms"],
            }
            evaluation_log.update({
                key: value for key, value in optional_metrics.items()
                if value is not None
            })
            wandb_run.log(evaluation_log)
            artifact = wandb_module.Artifact(
                f"navdp-eval-{timestamp}", type="evaluation"
            )
            artifact.add_file(str(metrics_path))
            if gif_path.exists():
                artifact.add_file(str(gif_path))
            wandb_run.log_artifact(artifact)
    if wandb_run is not None and wandb_module is not None:
        if gif_path.exists():
            wandb_run.log({
                "evaluation/candidates_gif": wandb_module.Video(
                    str(gif_path),
                    fps=max(1, int(round(float(render_config["fps"])))),
                    format="gif",
                )
            })
        wandb_run.finish()


def main() -> None:
    args = parse_args()
    config_path = cfg_path(args.config, PROJECT_ROOT)
    checkpoint_path = cfg_path(args.checkpoint, PROJECT_ROOT)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    evaluate(load_config(config_path), checkpoint_path, args.mode)


if __name__ == "__main__":
    main()
