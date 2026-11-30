"""Deploy and evaluate BEV-CFM trajectory generation with MPC tracking."""

from __future__ import annotations

import argparse
from collections import deque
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

from CrowdSim.bev_cfm.bev_cfm_dataset import TRAJECTORY_DT  # noqa: E402
from CrowdSim.bev_cfm.bev_cfm_policy import BEVCFMTrajectoryPolicy  # noqa: E402
from CrowdSim.bev_cfm.bev_cfm_runtime import (  # noqa: E402
    BEVCFMMPC,
    FixedPeriodControlClock,
    clear_reset_actions,
    robot_trajectories_to_world,
    score_trajectories,
    trajectory_turn_metrics,
    world_goals_to_robot_frame,
)
from CrowdSim.tools.panel_render import BirdseyeRenderer  # noqa: E402
from CrowdSim.utils.config_loader import cfg_path, load_config  # noqa: E402
from CrowdSim.world.builder import build_env  # noqa: E402


def load_policy(path: Path, device: torch.device) -> BEVCFMTrajectoryPolicy:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    policy = BEVCFMTrajectoryPolicy.from_checkpoint(checkpoint)
    return policy.to(device).eval()


def save_gif(frames: list[Image.Image], path: Path, fps: float) -> bool:
    if not frames:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    converted = [frame.convert("P", palette=Image.Palette.ADAPTIVE) for frame in frames]
    converted[0].save(path, save_all=True, append_images=converted[1:], duration=round(1000 / fps), loop=0, optimize=False)
    print(f"[BEV-CFM] Candidate GIF saved: {path}")
    return True


def evaluate(config: dict, checkpoint_path: Path, mode: str) -> None:
    evaluation, model_cfg = config["evaluation"], config["model"]
    controller_cfg, selection = config["controller"], config["selection"]
    navigation, render_cfg = config["navigation"], config["render"]
    seed = int(evaluation["seed"])
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    headless = bool(evaluation["headless"])
    if not headless and "DISPLAY" not in os.environ: headless = True
    result = build_env(config, headless=headless)
    if result is None: raise RuntimeError("CrowdSim environment initialization failed")
    env, agent, nav_manager, _ = result
    device = torch.device(model_cfg["device"] or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    policy = load_policy(checkpoint_path, device)
    robots, offset = int(nav_manager.config.num_robots), int(nav_manager.config.num_humanoids)
    rl = navigation["rl"]
    controller = BEVCFMMPC(
        horizon=int(controller_cfg["horizon"]),
        max_linear_velocity=float(controller_cfg["max_linear_velocity"]), max_angular_velocity=float(controller_cfg["max_angular_velocity"]),
        action_linear_scale=float(rl["max_linear_velocity"]), action_angular_scale=float(rl["max_angular_velocity"]),
        control_index=int(controller_cfg["control_index"]),
        prediction_dt=float(controller_cfg["prediction_dt"]),
        position_weight=float(controller_cfg["position_weight"]), heading_weight=float(controller_cfg["heading_weight"]),
        terminal_position_weight=float(controller_cfg["terminal_position_weight"]),
        terminal_heading_weight=float(controller_cfg["terminal_heading_weight"]),
        linear_control_weight=float(controller_cfg["linear_control_weight"]), angular_control_weight=float(controller_cfg["angular_control_weight"]),
        linear_delta_weight=float(controller_cfg["linear_delta_weight"]),
        angular_delta_weight=float(controller_cfg["angular_delta_weight"]),
        solver_max_iterations=int(controller_cfg["solver_max_iterations"]),
        solver_acceptable_tolerance=float(controller_cfg["solver_acceptable_tolerance"]),
        solver_acceptable_objective_change=float(controller_cfg["solver_acceptable_objective_change"]),
    )
    renderer = BirdseyeRenderer(
        str(getattr(nav_manager.config, "map_path", "")) or None,
        tuple(getattr(nav_manager.config, "map_origin_xy", (0.0, 0.0))),
        float(getattr(nav_manager.config, "map_resolution", 0.05)),
        tile_px=int(render_cfg["tile_px"]), robot_radius=float(navigation["local"]["agent_radius"]),
        goal_tolerance=float(navigation["goal_tolerance"]), trail_len=int(render_cfg["trail_length"]),
        trajectory_selected_width=int(render_cfg["selected_trajectory_width"]),
        trajectory_candidate_width=int(render_cfg["candidate_trajectory_width"]),
        trajectory_selected_alpha=int(render_cfg["selected_trajectory_alpha"]),
        trajectory_candidate_alpha=int(render_cfg["candidate_trajectory_alpha"]),
        trajectory_point_radius=int(render_cfg["trajectory_point_radius"]),
        local_view_size_m=float(render_cfg["local_view_size_m"]),
        local_view_robot=int(render_cfg["local_view_robot"]),
    )
    planning_period = float(model_cfg["planning_period"])
    planning_clock = FixedPeriodControlClock(
        planning_period, 1.0 / float(navigation["update_hz"])
    )
    render_period = float(render_cfg["sample_period"])
    render_clock = FixedPeriodControlClock(
        render_period, 1.0 / float(navigation["update_hz"])
    )
    candidates_count = int(model_cfg["candidates"])
    completed = np.zeros(robots, dtype=np.int64)
    steps = np.zeros(robots, dtype=np.int64)
    path_lengths = np.zeros(robots, dtype=np.float64)
    min_distances = np.full(robots, np.inf, dtype=np.float64)
    previous_positions: list[np.ndarray | None] = [None] * robots
    episode_records: list[dict] = []
    successes = collisions = timeouts = 0
    actions = torch.zeros(robots, 2, device=device)
    trails = [deque(maxlen=int(render_cfg["trail_length"])) for _ in range(robots)]
    frames: list[Image.Image] = []
    planning_latencies: list[float] = []
    mpc_latencies: list[float] = []
    diagnostic_values: dict[str, list[float]] = {
        "planned_near_abs_lateral_m": [],
        "planned_final_abs_lateral_m": [],
        "planned_mean_abs_omega": [],
        "planned_max_abs_omega": [],
        "command_abs_omega": [],
        "actual_abs_omega": [],
    }
    latest_world_candidates: np.ndarray | None = None
    latest_turn: dict[str, torch.Tensor] | None = None
    needs_replan, done_indices, global_step = True, None, 0
    episodes_per_robot = int(evaluation["episodes_per_robot"])
    target_steps = int(evaluation["gif_steps"])
    output_dir = cfg_path(evaluation["output_dir"], PROJECT_ROOT) / f"{datetime.now():%Y%m%d_%H%M%S}"
    output_dir.mkdir(parents=True)
    wandb_run = None
    if config["wandb"]["enabled"]:
        import wandb
        wandb_run = wandb.init(project=config["wandb"]["project"], name=config["wandb"]["name"] or f"bev_cfm_{mode}_{output_dir.name}", dir=str(output_dir), config=config)
    agent.eval()
    try:
        while (np.any(completed < episodes_per_robot) if mode == "eval" else global_step < target_steps):
            observation, _ = env.reset(done_indices)
            observation = agent.add_agent_info_to_obs(observation)
            with torch.no_grad():
                humanoid_output = agent.model(agent.obs_dict_to_tensordict(observation))
                humanoid_action = humanoid_output.get("mean_action", humanoid_output["action"])
                _, neighbors, neighbor_mask, depth, _ = nav_manager.get_robot_rl_observations()
            if depth is None: raise RuntimeError("BEV-CFM requires depth")
            positions, velocities = nav_manager._read_agent_state()
            robot_xy = positions[offset:offset + robots, :2]
            yaw = nav_manager.robot_yaws()
            robot_velocity = velocities[offset:offset + robots, :2]
            actual_actions = np.stack(
                (
                    robot_velocity[:, 0] * np.cos(yaw)
                    + robot_velocity[:, 1] * np.sin(yaw),
                    nav_manager._robot_angular_velocities(),
                ),
                axis=-1,
            )
            goals = nav_manager.goals_xy[offset:offset + robots]
            planned_this_step = planning_clock.step(force=needs_replan)
            if planned_this_step:
                inputs = {
                    "depth": depth.to(device, non_blocking=True),
                    "neighbors": neighbors.to(device, non_blocking=True), "neighbor_mask": neighbor_mask.to(device, non_blocking=True),
                    "point_goal": world_goals_to_robot_frame(robot_xy, yaw, goals).to(device, non_blocking=True),
                }
                if device.type == "cuda": torch.cuda.synchronize(device)
                started = time.perf_counter()
                with torch.inference_mode():
                    candidates = policy.sample_candidates(**inputs, num_candidates=candidates_count)
                    geometry_bev = policy.bev_encoder.geometry_bev(inputs["depth"])
                    scores = score_trajectories(
                        candidates, inputs["point_goal"], inputs["neighbors"], inputs["neighbor_mask"],
                        trajectory_dt=TRAJECTORY_DT, neighbor_radius=float(navigation["local"]["neighbor_radius"]),
                        max_linear_velocity=float(rl["max_linear_velocity"]),
                        geometry_bev=geometry_bev,
                        bev_x_range=policy.bev_encoder.x_range,
                        bev_y_range=policy.bev_encoder.y_range,
                        **selection,
                    )
                    selected_ids = scores.argmax(dim=1)
                    selected = candidates[torch.arange(robots, device=device), selected_ids]
                selected_world = robot_trajectories_to_world(selected.cpu().numpy(), robot_xy, yaw)
                controller.set_trajectories(selected_world)
                needs_replan = False
                if device.type == "cuda": torch.cuda.synchronize(device)
                planning_latencies.append((time.perf_counter() - started) * 1000)
                turn = trajectory_turn_metrics(selected, trajectory_dt=TRAJECTORY_DT)
                latest_turn = turn
                for name, value in turn.items():
                    diagnostic_values[f"planned_{name}"].extend(
                        value.float().cpu().tolist()
                    )
                ordered = []
                candidate_np = candidates.cpu().numpy()
                for robot_id in range(robots):
                    selected_id = int(selected_ids[robot_id])
                    order = [selected_id] + [
                        index for index in range(candidates_count)
                        if index != selected_id
                    ]
                    ordered.append(candidate_np[robot_id, order])
                latest_world_candidates = robot_trajectories_to_world(
                    np.stack(ordered), robot_xy, yaw
                )

            # CFM planning is deliberately slower than the 30 Hz control loop.
            # Track the cached world trajectory from the latest measured pose on
            # every simulation step so the robot can progress into its bend.
            mpc_started = time.perf_counter()
            actions = controller(robot_xy, yaw, device=device)
            mpc_latencies.append((time.perf_counter() - mpc_started) * 1000)
            physical = actions.detach().cpu().numpy() * np.asarray(
                [rl["max_linear_velocity"], rl["max_angular_velocity"]]
            )
            diagnostic_values["command_abs_omega"].extend(
                np.abs(physical[:, 1]).tolist()
            )
            diagnostic_values["actual_abs_omega"].extend(
                np.abs(actual_actions[:, 1]).tolist()
            )
            render_this_step = render_clock.step()
            if wandb_run is not None and render_this_step and latest_turn is not None:
                wandb_run.log(
                    {
                        "control/planned_near_abs_lateral_m": float(
                            latest_turn["near_abs_lateral_m"].mean()
                        ),
                        "control/planned_final_abs_lateral_m": float(
                            latest_turn["final_abs_lateral_m"].mean()
                        ),
                        "control/planned_mean_abs_omega": float(
                            latest_turn["mean_abs_omega"].mean()
                        ),
                        "control/planned_max_abs_omega": float(
                            latest_turn["max_abs_omega"].mean()
                        ),
                        "control/command_abs_omega": float(
                            np.abs(physical[:, 1]).mean()
                        ),
                        "control/actual_abs_omega": float(
                            np.abs(actual_actions[:, 1]).mean()
                        ),
                    },
                    step=global_step,
                )

            if (
                render_this_step
                and latest_world_candidates is not None
                and len(frames) < int(render_cfg["max_frames"])
            ):
                for robot_id in range(robots):
                    trails[robot_id].append(renderer._w2p(robot_xy[robot_id]))
                frames.append(renderer.render({"all_robot_xys": robot_xy, "all_robot_yaws": yaw, "hum_xys": positions[:offset, :2], "all_goal_xys": goals, "navdp_trajectories_world": latest_world_candidates, "actual_actions": actual_actions}, physical, [list(t) for t in trails], None))
            nav_manager.set_robot_rl_actions(actions)
            _, _, dones, _, _ = env.step(humanoid_action)
            _, _, robot_done, info, _, _, _, _ = nav_manager.get_robot_rl_feedback()
            done_indices = dones.nonzero(as_tuple=False).squeeze(-1)
            terminal_positions, _ = nav_manager._read_agent_state()
            terminal_xy = terminal_positions[offset:offset + robots, :2]
            starts = nav_manager.starts_xy[offset:offset + robots].copy()
            terminal_goals = nav_manager.goals_xy[offset:offset + robots].copy()
            for robot_id in range(robots):
                previous = previous_positions[robot_id]
                if previous is None:
                    previous = starts[robot_id]
                path_lengths[robot_id] += float(np.linalg.norm(terminal_xy[robot_id] - previous))
                previous_positions[robot_id] = terminal_xy[robot_id].copy()
                valid_distances = neighbors[robot_id, :, 0][neighbor_mask[robot_id]]
                if valid_distances.numel():
                    distance_m = float(valid_distances.min()) * float(navigation["local"]["neighbor_radius"])
                    min_distances[robot_id] = min(min_distances[robot_id], distance_m)
            steps += 1
            native_done = robot_done.detach().cpu().numpy().astype(bool)
            end_mask = native_done | (steps >= int(evaluation["timeout_steps"]))
            for robot_id in np.flatnonzero(end_mask):
                if mode == "eval" and completed[robot_id] < episodes_per_robot:
                    reached = bool(info["reached"][robot_id])
                    collision = bool(info["collision"][robot_id])
                    successes += int(reached); collisions += int(not reached and collision); timeouts += int(not reached and not collision)
                    optimal = float(np.linalg.norm(starts[robot_id] - terminal_goals[robot_id]))
                    path_length = float(path_lengths[robot_id])
                    episode_records.append({
                        "episode": len(episode_records), "robot": int(robot_id),
                        "result": "success" if reached else "collision" if collision else "timeout",
                        "steps": int(steps[robot_id]),
                        "time_s": float(steps[robot_id] / navigation["update_hz"]),
                        "path_m": path_length,
                        "min_distance_m": float(min_distances[robot_id]) if np.isfinite(min_distances[robot_id]) else -1.0,
                        "optimal_m": optimal,
                        "spl": float(reached) * optimal / max(optimal, path_length, 1e-6),
                    })
                    completed[robot_id] += 1
                steps[robot_id] = 0; path_lengths[robot_id] = 0.0
                min_distances[robot_id] = np.inf; previous_positions[robot_id] = None
                trails[robot_id].clear()
            if end_mask.any():
                actions = clear_reset_actions(actions, end_mask); needs_replan = True
            nav_manager.reset_robot_rl_episodes(end_mask)
            global_step += 1
    finally:
        gif_path = output_dir / "candidates.gif"
        gif_saved = save_gif(frames, gif_path, float(render_cfg["fps"]))
        total = successes + collisions + timeouts
        diagnostic_summary = {
            key: float(np.mean(values)) if values else None
            for key, values in diagnostic_values.items()
        }
        command_omega = diagnostic_summary["command_abs_omega"]
        actual_omega = diagnostic_summary["actual_abs_omega"]
        diagnostic_summary["angular_tracking_ratio"] = (
            actual_omega / max(command_omega, 1.0e-6)
            if command_omega is not None and actual_omega is not None else None
        )
        summary = {"episodes": total, "success_rate": successes / total if total else 0.0, "collision_rate": collisions / total if total else 0.0, "timeout_rate": timeouts / total if total else 0.0, "spl": float(np.mean([record["spl"] for record in episode_records])) if episode_records else 0.0, "mean_planning_ms": float(np.mean(planning_latencies)) if planning_latencies else None, "mean_mpc_ms": float(np.mean(mpc_latencies)) if mpc_latencies else None, **diagnostic_summary}
        (output_dir / "metrics.json").write_text(json.dumps({"summary": summary, "episodes": episode_records}, indent=2), encoding="utf-8")
        if wandb_run is not None:
            try:
                wandb_run.log({f"evaluation/{key}": value for key, value in summary.items() if value is not None})
                if gif_saved and gif_path.is_file():
                    import wandb
                    wandb_run.log({
                        "evaluation/candidates_gif": wandb.Video(
                            str(gif_path),
                            fps=float(render_cfg["fps"]),
                            format="gif",
                            caption=f"BEV-CFM {mode} candidate trajectories",
                        )
                    }, step=global_step)
                    artifact = wandb.Artifact(
                        name=f"bev-cfm-{mode}-gif-{output_dir.name}",
                        type="evaluation-gif",
                        metadata={
                            "checkpoint": str(checkpoint_path),
                            "mode": mode,
                            "frames": len(frames),
                            "fps": float(render_cfg["fps"]),
                        },
                    )
                    artifact.add_file(str(gif_path), name="candidates.gif")
                    wandb_run.log_artifact(artifact)
                    wandb_run.summary["evaluation/gif_path"] = str(gif_path)
                    print("[BEV-CFM] Candidate GIF uploaded to W&B Media and Artifacts")
            finally:
                wandb_run.finish()
        print(f"[BEV-CFM] {summary} output={output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="CrowdSim/config/eval/bev_cfm_policy.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--mode", choices=("eval", "gif"), default="eval")
    args = parser.parse_args()
    evaluate(load_config(cfg_path(args.config, PROJECT_ROOT)), Path(args.checkpoint).expanduser().resolve(), args.mode)


if __name__ == "__main__":
    main()
