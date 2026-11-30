"""Navigation-only Online GRPO client for the persistent FLUX environment."""
from __future__ import annotations

import copy
from datetime import datetime
import os
from pathlib import Path
import time

import numpy as np
import torch

from CrowdSim.flux.rewards.composite_reward import (
    camera_local_actions_to_trajectories,
    navigation_rule_rewards,
)
from CrowdSim.flux.rewards.grpo_motion_constraint import (
    frozen_sft_motion_constraint,
    sample_policy_and_reference_groups,
)
from CrowdSim.flux.rewards.grpo_reward import FluxCombinedReward
from CrowdSim.flux.training.online_grpo_update import (
    build_online_components,
    group_online_grpo_metrics,
)
from CrowdSim.flux.models.policy_adapter import FluxPolicyAdapter, load_flux_policy
from CrowdSim.flux.training.sde_policy import group_relative_advantages
from CrowdSim.flux.rewards.static_obstacle_reward import (
    build_static_clearance_map,
    sample_static_trajectory_clearance,
)
from CrowdSim.flux.rewards.teacher_reward import PedestrianTeacherState
from CrowdSim.flux.models.trajectory_controller import camera_local_trajectories_to_world
from CrowdSim.fluxpref.labeling import TEACHER_SCHEMA, visible_pedestrian_mask
from CrowdSim.flux.runtime.client import EnvironmentClient
from CrowdSim.flux.runtime.protocol import validate_observation
from CrowdSim.navdp.navdp_runtime import OfficialNavDPMPC
from CrowdSim.scene_setup import resolve_repo_path
from CrowdSim.utils.config_loader import cfg_path, load_config
from CrowdSim.utils.map_metadata import load_occupancy_map_metadata


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _teacher_state(message: dict, config: dict, device: torch.device):
    camera_xy = np.asarray(message["world_camera_position_xy"], dtype=np.float32)
    camera_yaw = np.asarray(message["world_camera_yaw"], dtype=np.float32)
    people = np.asarray(message["humanoid_xy"], dtype=np.float32)
    velocities = np.asarray(message["humanoid_velocity"], dtype=np.float32)
    masks = np.stack([
        visible_pedestrian_mask(
            camera_xy[row], float(camera_yaw[row]), people,
            max_distance_m=float(config["visible_distance_m"]),
            half_angle_degrees=float(config["visible_half_angle_degrees"]),
        )
        for row in range(len(camera_xy))
    ])
    return PedestrianTeacherState(
        world_camera_position_xy=torch.as_tensor(camera_xy, device=device).float(),
        world_camera_yaw=torch.as_tensor(camera_yaw, device=device).float(),
        world_robot_xy=torch.as_tensor(message["robot_xy"], device=device).float(),
        world_pedestrian_xy=torch.as_tensor(people, device=device).float()[None].expand(
            len(camera_xy), -1, -1
        ),
        world_pedestrian_velocity_xy=torch.as_tensor(velocities, device=device).float()[None].expand(
            len(camera_xy), -1, -1
        ),
        visible_pedestrian_mask=torch.as_tensor(masks, device=device).bool(),
        prediction_dt=float(config["prediction_dt"]),
        safety_distance=float(config["safety_distance"]),
        risk_weight=float(config["risk_weight"]),
    )


def _world_robot_candidates(
    trajectories: np.ndarray,
    camera_xy: np.ndarray,
    camera_yaw: np.ndarray,
    robot_xy: np.ndarray,
) -> np.ndarray:
    result = []
    for row in range(len(trajectories)):
        world_camera = camera_local_trajectories_to_world(
            trajectories[row], camera_xy[row], float(camera_yaw[row])
        )
        cosine, sine = np.cos(camera_yaw[row]), np.sin(camera_yaw[row])
        mount_delta = camera_xy[row] - robot_xy[row]
        mount_x = cosine * mount_delta[0] + sine * mount_delta[1]
        mount_y = -sine * mount_delta[0] + cosine * mount_delta[1]
        world_yaw = camera_yaw[row] + trajectories[row, ..., 2]
        robot_world = np.empty_like(world_camera)
        robot_world[..., 0] = (
            world_camera[..., 0] - np.cos(world_yaw) * mount_x
            + np.sin(world_yaw) * mount_y
        )
        robot_world[..., 1] = (
            world_camera[..., 1] - np.sin(world_yaw) * mount_x
            - np.cos(world_yaw) * mount_y
        )
        result.append(robot_world)
    return np.stack(result)


def _build_controller(config: dict, device: torch.device):
    control = config["controller"]
    rl = config["navigation"]["rl"]
    return OfficialNavDPMPC(
        controller_type=str(control.get("type", "official_navdp")),
        horizon=int(control["horizon"]),
        max_linear_velocity=float(control["max_linear_velocity"]),
        max_angular_velocity=float(control["max_angular_velocity"]),
        action_linear_scale=float(rl["max_linear_velocity"]),
        action_angular_scale=float(rl["max_angular_velocity"]),
        control_index=int(control["control_index"]),
        prediction_dt=float(control["prediction_dt"]),
        trajectory_dt=float(control.get("trajectory_dt", 0.16)),
        position_weight=float(control["position_weight"]),
        heading_weight=float(control["heading_weight"]),
        terminal_position_weight=float(control.get("terminal_position_weight", 20.0)),
        terminal_heading_weight=float(control.get("terminal_heading_weight", 1.0)),
        linear_control_weight=float(control["linear_control_weight"]),
        angular_control_weight=float(control["angular_control_weight"]),
        linear_delta_weight=float(control.get("linear_delta_weight", 0.1)),
        angular_delta_weight=float(control.get("angular_delta_weight", 1.0)),
        solver_max_iterations=int(control["solver_max_iterations"]),
        solver_acceptable_tolerance=float(control["solver_acceptable_tolerance"]),
        solver_acceptable_objective_change=float(control["solver_acceptable_objective_change"]),
    )


def _load_static_map(config: dict, reward_config: dict):
    if float(reward_config.get("static_obstacle_weight", 0.0)) <= 0.0:
        return None
    scene = config.get("scene", {})
    if not isinstance(scene, dict):
        scene = load_config(
            PROJECT_ROOT / "CrowdSim" / "config" / "scenes" / f"{scene}.yaml"
        )
    try:
        metadata = load_occupancy_map_metadata(resolve_repo_path(scene["scene_map"]))
        from PIL import Image
        grid = np.asarray(Image.open(metadata.image_path).convert("L"), dtype=np.uint8)
        obstacle_map = (grid < metadata.free_threshold).astype(np.uint8)
        clearance = build_static_clearance_map(
            obstacle_map,
            map_resolution=float(metadata.resolution),
            agent_radius=float(config["navigation"]["local"]["agent_radius"]),
        )
        return clearance, tuple(float(value) for value in metadata.origin_xy), float(metadata.resolution)
    except (FileNotFoundError, KeyError, OSError, ValueError):
        print("[Online GRPO][WARN] static map unavailable; static reward disabled")
        return None


def _save_checkpoint(policy, optimizer, config, env_config,
                     output_dir: Path, update: int, accepted: int) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"online_grpo_update_{int(update):04d}.pt"
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    torch.save({
        "schema": "crowdsim_flux_online_grpo_async_v1",
        "model": policy.state_dict(),
        "optimizer": optimizer.state_dict(),
        "update": int(update),
        "planning_observations": int(accepted),
        "config": config,
        "env_config": env_config,
    }, temporary)
    os.replace(temporary, path)
    latest = output_dir / "online_grpo_latest.pt"
    latest_tmp = output_dir / ".online_grpo_latest.pt.tmp"
    latest_tmp.unlink(missing_ok=True)
    try:
        os.link(path, latest_tmp)
    except OSError:
        import shutil
        shutil.copy2(path, latest_tmp)
    os.replace(latest_tmp, latest)
    return path


def run_online_grpo(config: dict, args) -> None:
    config = copy.deepcopy(config)
    env_config = load_config(cfg_path(args.env_config, PROJECT_ROOT))
    if args.num_robots is not None:
        env_config["navigation"]["num_robots"] = int(args.num_robots)
    robots = int(env_config["navigation"]["num_robots"])
    if robots < 1:
        raise ValueError("navigation.num_robots must be positive")
    train = config["train"]
    if args.smoke_test:
        train["rollout_observations"] = min(8, int(train["rollout_observations"]))
        train["total_planning_observations"] = min(
            8, int(train["total_planning_observations"])
        )
    requested = args.device or env_config.get("model", {}).get("device") or "cuda"
    device = torch.device("cuda:0" if requested == "cuda" else str(requested))
    checkpoint = args.generator_checkpoint or config.get("generator_checkpoint")
    if not checkpoint:
        raise ValueError("generator_checkpoint is required")
    model_config = env_config["model"]
    flux_root = args.flux_root or model_config.get("flux_root", "FLUX")
    policy = load_flux_policy(
        cfg_path(checkpoint, PROJECT_ROOT),
        cfg_path(flux_root, PROJECT_ROOT),
        device=str(device), cfm_steps=int(train["flow_steps"]),
        temporal_depth=int(model_config.get("temporal_depth", 16)),
        normalization_config=model_config.get("normalization_config"),
    )
    config["generator_checkpoint"] = str(checkpoint)
    reference, buffer, updater = build_online_components(
        policy, config, device=device
    )
    if args.resume:
        payload = torch.load(cfg_path(args.resume, PROJECT_ROOT), map_location=device,
                             weights_only=False)
        policy.load_state_dict(payload["model"], strict=True)
        updater.optimizer.load_state_dict(payload["optimizer"])
        accepted = int(payload.get("planning_observations", 0))
        updates = int(payload.get("update", 0))
    else:
        accepted = updates = 0
    reward_model = None
    if str(config.get("reward_source", "script_teacher")) == "reward_model":
        from CrowdSim.fluxpref.reward_model import load_goal_conditioned_reward_model
        reward_model, _ = load_goal_conditioned_reward_model(
            cfg_path(config["reward_checkpoint"], PROJECT_ROOT),
            flux_root=cfg_path(flux_root, PROJECT_ROOT),
            device=str(device), integration_steps=int(train["flow_steps"]),
            normalization_config=model_config.get("normalization_config"),
            expected_teacher_schema=TEACHER_SCHEMA,
        )
    reward = FluxCombinedReward(
        source=str(config.get("reward_source", "script_teacher")),
        reward_model=reward_model,
        reward_shaping=train.get("reward_shaping"),
    )
    adapter = FluxPolicyAdapter(
        policy, robots, sample_num=int(train["group_size"]),
        memory_size=int(model_config.get("memory_size", 8)),
        crowd_depth_max_range=float(
            env_config["navigation"]["rl"].get("depth_max_range", 5.0)
        ), input_color=str(model_config.get("camera_color", "rgb")),
    )
    static = _load_static_map(env_config, train.get("reward_shaping", {}))
    controller = _build_controller(env_config, device)
    client = EnvironmentClient(
        str(getattr(args, "ipc_host", "127.0.0.1")),
        int(getattr(args, "ipc_port", 29571)),
    )
    target = int(train["total_planning_observations"])
    simulation_hz = float(env_config["navigation"].get("update_hz", 25.0))
    planning_period = float(model_config.get("planning_period", 1.0))
    requested_steps = int(args.steps) if args.steps is not None else max(
        1000,
        int(np.ceil(target / max(robots, 1) * simulation_hz * planning_period * 2.0)),
    )
    run_dir = cfg_path(train.get("output_dir", "output/flux_online_grpo"), PROJECT_ROOT) / datetime.now().strftime("%Y%m%d_%H%M%S")
    wandb_run = None
    if not args.smoke_test and bool(config.get("wandb", {}).get("enabled", False)):
        try:
            import wandb
            values = config["wandb"]
            wandb_run = wandb.init(
                project=values.get("project", "crowdsim-flux-grpo"),
                entity=values.get("entity"), group=values.get("group"),
                name=values.get("name") or f"flux_online_grpo_{run_dir.name}",
                tags=values.get("tags"), config={**config, "environment": env_config},
                dir=str(run_dir),
            )
        except Exception as error:
            print(f"[Online GRPO][WARN] W&B disabled: {error}")
    last_sequence = -1
    generation = None
    submitted_planning = -1
    active_controller = None
    active_plan_id = 0
    active_world_candidates = None
    active_selected_indices = None
    active_episode_ids = None
    history_count = np.zeros(robots, dtype=np.int64)
    counts = {key: 0 for key in (
        "total_observations", "visible", "rejected_no_visible",
        "rejected_history_incomplete", "teacher_non_varying",
        "rejected_teacher_non_varying", "rejected_buffer_capacity",
    )}
    client.start_eval(
        steps=requested_steps, eval_runs=1,
        eval_seed=int(
            env_config.get("navigation", {}).get("path", {}).get(
                "seed", config.get("seed", 42)
            )
        ),
        metadata={"algorithm": "online_grpo_async", "reward_source": config.get("reward_source")},
    )
    print(
        f"[Online GRPO] async robots={robots} target={target} "
        f"steps={requested_steps} device={device}"
    )

    def send_current_action(message: dict, current_controller, plan_id: int,
                            world_candidates, selected_indices,
                            source_episode_ids) -> None:
        if current_controller is None or source_episode_ids is None:
            return
        current_action = current_controller(
            np.asarray(message["world_camera_position_xy"]),
            np.asarray(message["world_camera_yaw"]),
            device=device,
        )
        client.send_action(
            state_id=int(message["state_id"]),
            episode_generation=int(message["episode_generation"]),
            episode_id=np.asarray(source_episode_ids, dtype=np.int64),
            planning_id=int(plan_id),
            policy_version=updates,
            action=current_action.detach().cpu().numpy(),
            world_camera_trajectories=world_candidates,
            selected_indices=selected_indices,
        )
    try:
        while accepted < target:
            message = client.receive(timeout=60.0)
            if message is None:
                raise TimeoutError("Timed out waiting for environment observation")
            if message.get("type") == "eval_complete":
                break
            if message.get("type") != "observation":
                continue
            validate_observation(message)
            if int(message["num_robots"]) != robots:
                raise RuntimeError("Environment/client robot count mismatch")
            sequence = int(message["sequence_id"])
            if sequence <= last_sequence:
                continue
            last_sequence = sequence
            current_generation = int(message["episode_generation"])
            if generation != current_generation:
                generation = current_generation
                adapter.reset()
                history_count[:] = 0
                submitted_planning = -1
                active_controller = None
                active_episode_ids = None
            done_mask = np.asarray(message["done"], dtype=bool)
            if done_mask.any():
                history_count[done_mask] = 0
            if bool(message.get("history_due", False)):
                history_count[:] = np.minimum(
                    history_count + 1, adapter.memory_size
                )
            planning_id = int(message.get("planning_id", 0))
            history = message.get("camera_rgb_history")
            depth = message.get("camera_depth")
            if planning_id <= submitted_planning or history is None or depth is None:
                send_current_action(
                    message, active_controller, active_plan_id,
                    active_world_candidates, active_selected_indices,
                    active_episode_ids,
                )
                continue
            submitted_planning = planning_id
            history = np.asarray(history)
            adapter.reset()
            for index in range(history.shape[1]):
                adapter.observe_rgb(history[:, index])
            images = adapter._current_history()
            depths = adapter._prepare_depth(depth)
            goals = torch.as_tensor(
                message["camera_point_goal"], device=device
            ).float().clamp(-10.0, 10.0)
            goals[:, 0].clamp_(0.0, 10.0)
            with torch.no_grad():
                embedding = policy.rgbd_encoder(images, depths).detach()
            rollout, reference_actions = sample_policy_and_reference_groups(
                policy, reference, embedding, goals,
                group_size=int(train["group_size"]), flow_steps=int(train["flow_steps"]),
                noise_level=float(train["sde_noise_level"]),
            )
            candidate_actions = rollout["camera_local_candidate_actions"]
            trajectories = camera_local_actions_to_trajectories(policy, candidate_actions)
            candidate_numpy = trajectories.detach().float().cpu().numpy()
            camera_xy = np.asarray(message["world_camera_position_xy"], dtype=np.float64)
            camera_yaw = np.asarray(message["world_camera_yaw"], dtype=np.float64)
            robot_xy = np.asarray(message["robot_xy"], dtype=np.float64)
            if static is None:
                static_clearance = torch.full(trajectories.shape[:2], float("inf"), device=device)
            else:
                world_candidates = _world_robot_candidates(candidate_numpy, camera_xy, camera_yaw, robot_xy)
                static_clearance = torch.as_tensor(
                    sample_static_trajectory_clearance(
                        world_candidates, static[0], map_origin_xy=static[1], map_resolution=static[2]
                    ), device=device
                )
            base_components = navigation_rule_rewards(
                goals, trajectories, train.get("reward_shaping")
            )
            rule = None
            if config.get("reward_source") == "rule":
                rule = reward.score(
                    policy, goals, candidate_actions,
                    static_obstacle_clearance_m=static_clearance,
                )
            scores = (
                rule["composite_reward"].clone()
                if rule is not None else base_components["rule_reward"].clone()
            )
            training_rewards = torch.zeros_like(scores)
            raw_score = torch.zeros_like(scores)
            teacher_distance = torch.full_like(scores, float("nan"))
            components = rule or base_components
            accepted_rows = torch.zeros(robots, dtype=torch.bool, device=device)
            source = str(config.get("reward_source", "script_teacher"))
            if source == "rule":
                motion = frozen_sft_motion_constraint(
                    policy, candidate_actions, reference, reference_actions,
                    goals, train.get("motion_constraint"),
                )
                training_rewards = rule["composite_reward"] - motion["motion_constraint_penalty"]
                accepted_rows = torch.as_tensor(history_count >= adapter.memory_size, device=device)
                counts["rejected_history_incomplete"] += int((~accepted_rows).sum())
            else:
                state = _teacher_state(message, config["teacher"], device)
                visible = state.visible_pedestrian_mask.any(dim=1)
                visible_count = int(visible.sum())
                counts["total_observations"] += robots
                counts["visible"] += visible_count
                counts["rejected_no_visible"] += robots - visible_count
                if visible_count:
                    rows = visible.nonzero(as_tuple=False).flatten()
                    substate = PedestrianTeacherState(**{
                        name: value[rows] if isinstance(value, torch.Tensor) else value
                        for name, value in state.__dict__.items()
                    })
                    reward_embedding = None
                    if reward_model is not None:
                        reward_embedding = reward_model.encode_camera_observation(images, depths)[rows]
                    components = reward.score(
                        policy, goals[rows], candidate_actions[rows],
                        teacher_state=substate, reward_embedding=reward_embedding,
                        static_obstacle_clearance_m=static_clearance[rows],
                    )
                    motion = frozen_sft_motion_constraint(
                        policy, candidate_actions[rows], reference, reference_actions[rows],
                        goals[rows], train.get("motion_constraint"),
                    )
                    row_rewards = components["composite_reward"] - motion["motion_constraint_penalty"]
                    scores[rows] = components["composite_reward"]
                    for key, value in components.items():
                        if isinstance(value, torch.Tensor) and value.shape == (
                            len(rows), int(train["group_size"])
                        ) and key in base_components:
                            base_components[key][rows] = value
                    training_rewards[rows] = row_rewards
                    raw_score[rows] = components["raw_preference_score"]
                    teacher_distance[rows] = components["teacher_min_distance_m"]
                    row_indices = rows.detach().cpu().numpy()
                    complete = torch.as_tensor(
                        history_count[row_indices] >= adapter.memory_size,
                        device=device,
                        dtype=torch.bool,
                    )
                    varying = components["teacher_min_distance_m"].std(dim=1, unbiased=False) > float(
                        config["teacher"].get("minimum_group_score_std", 1.0e-5)
                    )
                    accepted_rows[rows] = complete & varying
                    counts["rejected_history_incomplete"] += int((~complete).sum())
                    counts["teacher_non_varying"] += int((~varying).sum())
                    counts["rejected_teacher_non_varying"] += int((~varying & complete).sum())
            advantages = group_relative_advantages(
                training_rewards, clip_max=float(train["adv_clip_max"])
            )
            components = base_components if config.get("reward_source") != "rule" else components
            added = buffer.add(
                camera_rgbd_embedding=embedding,
                camera_point_goal=goals,
                rollout={key: value for key, value in rollout.items()
                         if key != "camera_local_candidate_actions"},
                rewards=training_rewards, advantages=advantages,
                raw_preference_score=raw_score,
                teacher_min_distance_m=teacher_distance,
                preference_reward=components["preference_reward"],
                goal_reward=components["goal_reward"],
                goal_progress_m=components["goal_progress_m"],
                stop_penalty=components["stop_penalty"],
                smoothness_penalty=components["smoothness_penalty"],
                short_mask=components["short_mask"],
                static_obstacle_clearance_m=static_clearance,
                static_obstacle_penalty=components["static_obstacle_penalty"],
                row_mask=accepted_rows,
            )
            counts["rejected_buffer_capacity"] += int(accepted_rows.sum()) - added
            accepted += added
            selected = scores.argmax(dim=1).cpu().numpy()
            selected_local = candidate_numpy[np.arange(robots), selected]
            selected_world = np.asarray([
                camera_local_trajectories_to_world(
                    selected_local[row], camera_xy[row], float(camera_yaw[row])
                ) for row in range(robots)
            ])
            controller.set_reference_world_camera_trajectories(selected_world)
            active_controller = controller
            active_plan_id = planning_id
            active_selected_indices = selected
            active_world_candidates = _world_robot_candidates(
                candidate_numpy, camera_xy, camera_yaw, robot_xy
            )
            active_episode_ids = np.asarray(
                message["episode_id"], dtype=np.int64
            ).copy()
            send_current_action(
                message, active_controller, active_plan_id,
                active_world_candidates, active_selected_indices,
                active_episode_ids,
            )
            if buffer.full:
                metrics = updater.update(buffer.drain())
                updates += 1
                print(
                    f"[Online GRPO] update={updates} accepted={accepted}/{target} "
                    f"loss={metrics.get('loss', 0.0):.6f} reward={metrics['reward_mean']:.3f}"
                )
                if wandb_run is not None:
                    wandb_run.log(group_online_grpo_metrics(metrics), step=accepted)
                save_every = int(train.get("save_every_updates", 10))
                if save_every > 0 and updates % save_every == 0:
                    _save_checkpoint(policy, updater.optimizer, config, env_config, run_dir, updates, accepted)
            if accepted and accepted % max(1, int(train.get("wandb_log_every_accepted", 16))) == 0:
                print(
                    f"[Online GRPO] accepted={accepted}/{target} "
                    f"visible={counts['visible']} buffer={len(buffer)}"
                )
        if len(buffer) >= 2:
            metrics = updater.update(buffer.drain())
            updates += 1
        path = _save_checkpoint(policy, updater.optimizer, config, env_config, run_dir, updates, accepted)
        print(f"[Online GRPO] complete: {path}")
    finally:
        client.close()
        if wandb_run is not None:
            wandb_run.finish()


__all__ = ["run_online_grpo"]
