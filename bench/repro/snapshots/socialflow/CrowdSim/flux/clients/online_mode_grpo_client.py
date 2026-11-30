"""Dual-node rule-only Online GRPO client for mode-conditioned FLUX."""

from __future__ import annotations

import copy
from datetime import datetime
import os
from pathlib import Path

import numpy as np
import torch

from CrowdSim.flux.rewards.composite_reward import (
    camera_local_actions_to_trajectories,
    navigation_rule_rewards,
)
from CrowdSim.flux.rewards.grpo_motion_constraint import frozen_sft_motion_constraint
from CrowdSim.flux.models.mode_conditioning import (
    create_mode_conditioned_policy,
    load_mode_checkpoint,
)
from CrowdSim.flux.training.mode_grpo_sde import sample_policy_and_reference_mode_groups
from CrowdSim.flux.training.online_mode_grpo_update import (
    build_online_mode_components,
    group_online_mode_grpo_metrics,
)


from CrowdSim.flux.models.policy_adapter import FluxPolicyAdapter
from CrowdSim.flux.training.sde_policy import truncated_group_relative_advantages
from CrowdSim.flux.rewards.static_obstacle_reward import (
    build_static_clearance_map,
    sample_static_trajectory_clearance,
)
from CrowdSim.flux.models.trajectory_controller import camera_local_trajectories_to_world
from CrowdSim.flux.models.trajectory_modes import MODE_COUNT
from CrowdSim.flux.models.trajectory_modes import direction_shape_features
from CrowdSim.flux.runtime.client import EnvironmentClient
from CrowdSim.flux.runtime.protocol import validate_observation
from CrowdSim.navdp.navdp_runtime import OfficialNavDPMPC
from CrowdSim.scene_setup import resolve_repo_path
from CrowdSim.utils.config_loader import cfg_path, load_config
from CrowdSim.utils.map_metadata import load_occupancy_map_metadata


PROJECT_ROOT = Path(__file__).resolve().parents[3]


def mode_navigation_rule_reward(
    reward_cfg: dict,
    human_reward: torch.Tensor,
    components: dict[str, torch.Tensor],
    static_penalty: torch.Tensor,
) -> torch.Tensor:
    """Shared deploy/train score before the training-only motion constraint."""
    return (
        float(reward_cfg["human_clearance_weight"]) * human_reward
        + float(reward_cfg["goal_progress_weight"])
        * components["goal_reward"]
        - float(reward_cfg["stop_weight"]) * components["stop_penalty"]
        - float(reward_cfg["smoothness_weight"])
        * components["smoothness_penalty"]
        - float(reward_cfg["static_obstacle_weight"]) * static_penalty
    )


def _expand_all_mode_conditions(
    camera_rgbd_embedding: torch.Tensor,
    camera_point_goal: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Expand every observation into all K mode-conditioned GRPO groups."""
    if camera_rgbd_embedding.ndim != 3:
        raise ValueError("camera_rgbd_embedding must be [B,N,D]")
    if camera_point_goal.ndim != 2 or camera_point_goal.shape[1] != 3:
        raise ValueError("camera_point_goal must be [B,3]")
    batch_size = len(camera_point_goal)
    if len(camera_rgbd_embedding) != batch_size:
        raise ValueError("RGBD embedding and point-goal batch sizes differ")
    mode_ids = torch.arange(
        MODE_COUNT, device=camera_point_goal.device, dtype=torch.long
    ).expand(batch_size, MODE_COUNT)
    expanded_embedding = camera_rgbd_embedding[:, None].expand(
        batch_size, MODE_COUNT, *camera_rgbd_embedding.shape[1:]
    ).flatten(0, 1)
    expanded_goal = camera_point_goal[:, None].expand(
        batch_size, MODE_COUNT, camera_point_goal.shape[1]
    ).flatten(0, 1)
    return expanded_embedding, expanded_goal, mode_ids


def _human_clearance_components(
    message: dict,
    world_robot_candidates: np.ndarray,
    config: dict,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Geometric human-clearance rule with no Teacher/preference filtering."""
    people = np.asarray(message["humanoid_xy"], dtype=np.float32)
    velocities = np.asarray(message["humanoid_velocity"], dtype=np.float32)
    trajectories = np.asarray(world_robot_candidates, dtype=np.float32)
    batch_size, group_size, horizon = trajectories.shape[:3]
    if people.ndim == 2:
        people = np.broadcast_to(people[None], (batch_size,) + people.shape)
        velocities = np.broadcast_to(
            velocities[None], (batch_size,) + velocities.shape
        )
    elif people.ndim == 3 and people.shape[0] != batch_size:
        if batch_size % people.shape[0]:
            raise ValueError("humanoid batch cannot expand across mode groups")
        repetitions = batch_size // people.shape[0]
        people = np.repeat(people, repetitions, axis=0)
        velocities = np.repeat(velocities, repetitions, axis=0)
    if people.ndim != 3 or people.shape[0] != batch_size or people.shape[2] != 2:
        raise ValueError("humanoid_xy must be [P,2] or [B,P,2]")
    if velocities.shape != people.shape:
        raise ValueError("humanoid_velocity must match humanoid_xy")
    valid = np.isfinite(people).all(axis=2) & np.isfinite(velocities).all(axis=2)
    if people.shape[1] == 0:
        minimum = np.full((batch_size, group_size), np.nan, dtype=np.float32)
    else:
        times = (
            np.arange(1, horizon + 1, dtype=np.float32)
            * float(config["prediction_dt"])
        )
        predicted = people[:, :, None] + velocities[:, :, None] * times[None, None, :, None]
        distance = np.linalg.norm(
            trajectories[:, :, None] - predicted[:, None], axis=-1
        )
        distance = np.where(valid[:, None, :, None], distance, np.inf)
        minimum = distance.min(axis=(2, 3))
        minimum[~valid.any(axis=1)] = np.nan
    safe_minimum = np.nan_to_num(minimum, nan=float(config["safety_distance"]))
    reward = -float(config["risk_weight"]) * np.maximum(
        float(config["safety_distance"]) - safe_minimum, 0.0
    )
    return (
        torch.as_tensor(reward, device=device).float(),
        torch.as_tensor(minimum, device=device).float(),
    )


def _candidate_safe_mask(
    trajectories: torch.Tensor,
    human_clearance: torch.Tensor,
    static_clearance: torch.Tensor,
    *,
    human_collision_distance: float,
) -> torch.Tensor:
    """Apply the absolute collision rules used by training and execution."""
    if trajectories.ndim != 4:
        raise ValueError("trajectories must be [B,G,H,D]")
    group_shape = trajectories.shape[:2]
    if human_clearance.shape != group_shape or static_clearance.shape != group_shape:
        raise ValueError("candidate clearance tensors must be [B,G]")
    if float(human_collision_distance) <= 0.0:
        raise ValueError("human_collision_distance must be positive")
    finite_trajectory = torch.isfinite(trajectories).all(dim=(2, 3))
    human_collision = torch.isfinite(human_clearance) & human_clearance.lt(
        float(human_collision_distance)
    )
    static_collision = static_clearance.le(0.0)
    return finite_trajectory & ~human_collision & ~static_collision


def _select_safe_candidates(
    scores: torch.Tensor,
    safe_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select only safe candidates and return -1 when a group has none."""
    if scores.ndim != 2 or safe_mask.shape != scores.shape:
        raise ValueError("scores and safe_mask must share shape [B,G]")
    selectable = safe_mask & torch.isfinite(scores)
    no_safe_candidate = ~selectable.any(dim=1)
    selected = scores.masked_fill(~selectable, -torch.inf).argmax(dim=1)
    selected = selected.masked_fill(no_safe_candidate, -1)
    return selected, no_safe_candidate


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
    control, rl = config["controller"], config["navigation"]["rl"]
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
        solver_acceptable_objective_change=float(
            control["solver_acceptable_objective_change"]
        ),
    )


def _load_static_map(config: dict, reward: dict):
    if float(reward.get("static_obstacle_weight", 0.0)) <= 0.0:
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
        clearance = build_static_clearance_map(
            (grid < metadata.free_threshold).astype(np.uint8),
            map_resolution=float(metadata.resolution),
            agent_radius=float(config["navigation"]["local"]["agent_radius"]),
        )
        return (
            clearance,
            tuple(map(float, metadata.origin_xy)),
            float(metadata.resolution),
        )
    except (FileNotFoundError, KeyError, OSError, ValueError) as error:
        print(
            "[Online Mode GRPO][WARN] static map unavailable; "
            f"static reward disabled: {error}"
        )
        return None


def _generated_clusters(
    trajectories: torch.Tensor,
    artifact: dict,
) -> torch.Tensor:
    features = direction_shape_features(trajectories)
    mean = artifact["feature_mean"].to(features.device)
    std = artifact["feature_std"].to(features.device).clamp_min(1e-6)
    centers = artifact["cluster_centers"].to(features.device)
    normalized = (features - mean) / std
    return ((normalized[:, :, None] - centers[None, None]) ** 2).sum(-1).argmin(-1)


def _save_checkpoint(
    policy, optimizer, config, env_config, output_dir: Path,
    update: int, accepted: int,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"online_mode_grpo_update_{int(update):04d}.pt"
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    torch.save({
        "schema": "crowdsim_flux_online_mode_grpo_v2",
        "model": policy.state_dict(),
        "optimizer": optimizer.state_dict(),
        "update": int(update),
        "planning_observations": int(accepted),
        "config": config,
        "env_config": env_config,
    }, temporary)
    os.replace(temporary, path)
    latest = output_dir / "online_mode_grpo_latest.pt"
    latest_tmp = output_dir / ".online_mode_grpo_latest.pt.tmp"
    latest_tmp.unlink(missing_ok=True)
    try:
        os.link(path, latest_tmp)
    except OSError:
        import shutil
        shutil.copy2(path, latest_tmp)
    os.replace(latest_tmp, latest)
    return path


def run_online_mode_grpo(config: dict, args) -> None:
    config = copy.deepcopy(config)
    env_config = load_config(cfg_path(args.env_config, PROJECT_ROOT))
    if args.num_robots is not None:
        env_config["navigation"]["num_robots"] = int(args.num_robots)
    robots = int(env_config["navigation"]["num_robots"])
    train, reward_cfg = config["train"], config["reward"]
    human_collision_distance = float(
        config["human_clearance"].get(
            "collision_distance",
            env_config["navigation"]["collision_distance"],
        )
    )
    human_safety_distance = float(config["human_clearance"]["safety_distance"])
    if not 0.0 < human_collision_distance <= human_safety_distance:
        raise ValueError(
            "human_clearance distances must satisfy "
            "0 < collision_distance <= safety_distance"
        )
    if args.smoke_test:
        train["group_size"] = min(4, int(train["group_size"]))
        train["rollout_observations"] = min(8, int(train["rollout_observations"]))
        train["total_planning_observations"] = min(
            8, int(train["total_planning_observations"])
        )
    requested = args.device or env_config.get("model", {}).get("device") or "cuda"
    device = torch.device("cuda:0" if requested == "cuda" else str(requested))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Online Mode GRPO requests CUDA but CUDA is unavailable")
    checkpoint = args.generator_checkpoint or config.get("generator_checkpoint")
    if not checkpoint:
        raise ValueError("generator_checkpoint is required")
    model_cfg = env_config["model"]
    flux_root = args.flux_root or model_cfg.get("flux_root", "FLUX")
    policy = create_mode_conditioned_policy(
        cfg_path(flux_root, PROJECT_ROOT), device=str(device),
        integration_steps=int(train["flow_steps"]),
        normalization_config=(
            cfg_path(model_cfg["normalization_config"], PROJECT_ROOT)
            if model_cfg.get("normalization_config") else None
        ),
    ).to(device)
    load_mode_checkpoint(policy, cfg_path(checkpoint, PROJECT_ROOT))
    config["generator_checkpoint"] = str(checkpoint)
    reference, buffer, updater = build_online_mode_components(
        policy, config, device=device
    )
    accepted = updates = 0
    if args.resume:
        payload = torch.load(
            cfg_path(args.resume, PROJECT_ROOT), map_location=device,
            weights_only=False,
        )
        if payload.get("schema") != "crowdsim_flux_online_mode_grpo_v2":
            raise ValueError(
                "BKG Online Mode GRPO can only resume a v2 checkpoint"
            )
        policy.load_state_dict(payload["model"], strict=True)
        updater.optimizer.load_state_dict(payload["optimizer"])
        accepted = int(payload.get("planning_observations", 0))
        updates = int(payload.get("update", 0))

    adapter = FluxPolicyAdapter(
        policy, robots, sample_num=int(train["group_size"]),
        memory_size=int(model_cfg.get("memory_size", 8)),
        crowd_depth_max_range=float(
            env_config["navigation"]["rl"].get("depth_max_range", 5.0)
        ),
        input_color=str(model_cfg.get("camera_color", "rgb")),
    )
    static = _load_static_map(env_config, reward_cfg)
    artifact = None
    cluster_artifact = config.get("cluster_artifact")
    if cluster_artifact:
        artifact_path = cfg_path(cluster_artifact, PROJECT_ROOT)
        if artifact_path.is_file():
            artifact = torch.load(
                artifact_path, map_location="cpu", weights_only=False,
            )
            if artifact.get("metadata", {}).get("feature_schema") != "endpoint_direction_v3":
                raise ValueError(
                    "Online mode diagnostics require endpoint_direction_v3 clusters"
                )
        else:
            print(
                "[Online Mode GRPO][WARN] cluster artifact unavailable; "
                "mode-adherence diagnostics disabled: "
                f"{artifact_path}"
            )
    controller = _build_controller(env_config, device)
    client = EnvironmentClient(args.ipc_host, int(args.ipc_port))
    target = int(train["total_planning_observations"])
    simulation_hz = float(env_config["navigation"].get("update_hz", 25.0))
    planning_period = float(model_cfg.get("planning_period", 1.0))
    requested_steps = int(args.steps) if args.steps is not None else max(
        1000,
        int(np.ceil(target / max(robots, 1) * simulation_hz * planning_period * 2)),
    )
    run_dir = cfg_path(train["output_dir"], PROJECT_ROOT) / datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )
    run_dir.mkdir(parents=True, exist_ok=False)
    wandb_run = None
    if not args.smoke_test and bool(config.get("wandb", {}).get("enabled", False)):
        try:
            import wandb
            values = config["wandb"]
            wandb_run = wandb.init(
                project=values.get("project", "crowdsim-flux-grpo"),
                entity=values.get("entity"), group=values.get("group"),
                name=values.get("name") or f"flux_online_mode_grpo_{run_dir.name}",
                tags=values.get("tags"), config={**config, "environment": env_config},
                dir=str(run_dir),
            )
        except Exception as error:
            print(f"[Online Mode GRPO][WARN] W&B disabled: {error}")

    last_sequence = -1
    generation = None
    submitted_planning = -1
    active_controller = None
    active_plan_id = 0
    active_world_candidates = None
    active_selected_indices = None
    active_episode_ids = None
    history_count = np.zeros(robots, dtype=np.int64)
    requested_counts = np.zeros(MODE_COUNT, dtype=np.int64)
    client.start_eval(
        steps=requested_steps, eval_runs=1,
        eval_seed=int(env_config.get("navigation", {}).get("path", {}).get(
            "seed", config.get("seed", 42)
        )),
        metadata={"algorithm": "online_mode_grpo", "reward_source": "rule"},
    )
    print(
        f"[Online Mode GRPO] robots={robots} target={target} "
        f"modes={MODE_COUNT} group={train['group_size']} "
        f"candidates={MODE_COUNT * int(train['group_size'])} device={device}"
    )

    def send_current_action(message, current_controller, plan_id,
                            world_candidates, selected_indices,
                            source_episode_ids):
        if current_controller is None or source_episode_ids is None:
            return
        action = current_controller(
            np.asarray(message["world_camera_position_xy"]),
            np.asarray(message["world_camera_yaw"]), device=device,
        )
        client.send_action(
            state_id=int(message["state_id"]),
            episode_generation=int(message["episode_generation"]),
            episode_id=np.asarray(source_episode_ids, dtype=np.int64),
            planning_id=int(plan_id), policy_version=updates,
            action=action.detach().cpu().numpy(),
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
            history, depth = message.get("camera_rgb_history"), message.get("camera_depth")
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
            expanded_embedding, expanded_goals, mode_ids = (
                _expand_all_mode_conditions(embedding, goals)
            )
            flat_mode_ids = mode_ids.reshape(-1)
            rollout, reference_actions = sample_policy_and_reference_mode_groups(
                policy,
                reference,
                expanded_embedding,
                expanded_goals,
                flat_mode_ids,
                group_size=int(train["group_size"]),
                flow_steps=int(train["flow_steps"]),
                noise_level=float(train["sde_noise_level"]),
            )
            group_size = int(train["group_size"])
            candidate_actions = rollout["camera_local_candidate_actions"]
            trajectories = camera_local_actions_to_trajectories(
                policy, candidate_actions
            )
            candidate_numpy = trajectories.detach().float().cpu().numpy()
            camera_xy = np.asarray(message["world_camera_position_xy"], dtype=np.float64)
            camera_yaw = np.asarray(message["world_camera_yaw"], dtype=np.float64)
            robot_xy = np.asarray(message["robot_xy"], dtype=np.float64)
            world_candidates = _world_robot_candidates(
                candidate_numpy,
                np.repeat(camera_xy, MODE_COUNT, axis=0),
                np.repeat(camera_yaw, MODE_COUNT, axis=0),
                np.repeat(robot_xy, MODE_COUNT, axis=0),
            )
            if static is None:
                static_clearance = torch.full(
                    trajectories.shape[:2], float("inf"), device=device
                )
            else:
                static_clearance = torch.as_tensor(
                    sample_static_trajectory_clearance(
                        world_candidates, static[0],
                        map_origin_xy=static[1], map_resolution=static[2],
                    ), device=device,
                )
            human_reward, human_clearance = _human_clearance_components(
                message, world_candidates, config["human_clearance"], device
            )
            components = navigation_rule_rewards(
                expanded_goals,
                trajectories,
                reward_cfg.get("navigation_shaping"),
            )
            static_penalty = (
                (float(reward_cfg["static_obstacle_safety_distance_m"])
                 - static_clearance)
                / float(reward_cfg["static_obstacle_safety_distance_m"])
            ).clamp(0.0, 1.0)
            motion = frozen_sft_motion_constraint(
                policy, candidate_actions, reference, reference_actions,
                expanded_goals, train.get("motion_constraint"),
            )
            base_rule_rewards = mode_navigation_rule_reward(
                reward_cfg, human_reward, components, static_penalty
            )
            training_rewards = (
                base_rule_rewards - motion["motion_constraint_penalty"]
            )
            candidate_safe = _candidate_safe_mask(
                trajectories,
                human_clearance,
                static_clearance,
                human_collision_distance=human_collision_distance,
            )
            advantages = truncated_group_relative_advantages(
                training_rewards,
                ~candidate_safe,
                clip_max=float(train["adv_clip_max"]),
            )
            if artifact is None:
                generated_cluster = torch.full(
                    trajectories.shape[:2], -1, dtype=torch.long,
                    device=trajectories.device,
                )
            else:
                generated_cluster = _generated_clusters(trajectories, artifact)
            accepted_rows = torch.as_tensor(
                history_count >= adapter.memory_size, device=device
            )
            accepted_mode_rows = accepted_rows[:, None].expand(
                robots, MODE_COUNT
            ).reshape(-1)
            # Execute the same collision mask and pedestrian-aware score used
            # by GRPO. The frozen SFT motion constraint remains training-only.
            scores_bkg = base_rule_rewards.reshape(
                robots, MODE_COUNT, group_size
            )
            safe_bkg = candidate_safe.reshape(robots, MODE_COUNT, group_size)
            selected_tensor, no_safe_candidate = _select_safe_candidates(
                scores_bkg.flatten(1), safe_bkg.flatten(1)
            )
            selected = selected_tensor.cpu().numpy()
            gather_indices = selected_tensor.clamp_min(0)
            human_clearance_bkg = human_clearance.reshape(
                robots, MODE_COUNT, group_size
            )
            selected_human_clearance = human_clearance_bkg.flatten(1).gather(
                1, gather_indices[:, None]
            ).squeeze(1)
            selected_human_clearance = selected_human_clearance.masked_fill(
                no_safe_candidate, torch.nan
            )
            selected_human_safe = selected_human_clearance.ge(
                float(config["human_clearance"]["safety_distance"])
            )
            added = buffer.add(
                camera_rgbd_embedding=expanded_embedding,
                camera_point_goal=expanded_goals,
                trajectory_mode_id=flat_mode_ids,
                generated_cluster_id=generated_cluster,
                rollout={key: value for key, value in rollout.items()
                         if key != "camera_local_candidate_actions"},
                rewards=training_rewards,
                advantages=advantages,
                human_clearance_m=human_clearance,
                human_clearance_reward=human_reward,
                selected_human_clearance_m=selected_human_clearance.repeat_interleave(
                    MODE_COUNT
                ),
                selected_human_safe=selected_human_safe.repeat_interleave(
                    MODE_COUNT
                ),
                static_obstacle_clearance_m=static_clearance,
                static_obstacle_penalty=static_penalty,
                goal_reward=components["goal_reward"],
                goal_progress_m=components["goal_progress_m"],
                stop_penalty=components["stop_penalty"],
                smoothness_penalty=components["smoothness_penalty"],
                shrink_penalty=motion["motion_constraint_penalty"],
                arc_length_ratio=motion["arc_length_ratio"],
                goal_progress_ratio=motion["goal_progress_ratio"],
                short_mask=components["short_mask"],
                row_mask=accepted_mode_rows,
            )
            if added % MODE_COUNT:
                raise RuntimeError("BKG rollout buffer split one observation's modes")
            accepted += added // MODE_COUNT
            accepted_modes = flat_mode_ids[accepted_mode_rows][:added].cpu().numpy()
            requested_counts += np.bincount(
                accepted_modes, minlength=MODE_COUNT
            )

            candidate_numpy_bkg = candidate_numpy.reshape(
                robots, MODE_COUNT, group_size, *candidate_numpy.shape[2:]
            )
            candidate_numpy_flat = candidate_numpy_bkg.reshape(
                robots, MODE_COUNT * group_size, *candidate_numpy_bkg.shape[3:]
            )
            selected_local = candidate_numpy_flat[
                np.arange(robots), gather_indices.cpu().numpy()
            ].copy()
            selected_local[no_safe_candidate.cpu().numpy()] = 0.0
            selected_world = np.asarray([
                camera_local_trajectories_to_world(
                    selected_local[row], camera_xy[row], float(camera_yaw[row])
                ) for row in range(robots)
            ])
            controller.set_reference_world_camera_trajectories(selected_world)
            active_controller = controller
            active_plan_id = planning_id
            active_selected_indices = selected
            active_world_candidates = world_candidates.reshape(
                robots,
                MODE_COUNT * group_size,
                *world_candidates.shape[2:],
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
                total_modes = max(int(requested_counts.sum()), 1)
                for mode in range(MODE_COUNT):
                    metrics[f"mode_requested_{mode}_count"] = float(
                        requested_counts[mode]
                    )
                    metrics[f"mode_requested_{mode}_fraction"] = float(
                        requested_counts[mode] / total_modes
                    )
                print(
                    f"[Online Mode GRPO] update={updates} "
                    f"accepted={accepted}/{target} "
                    f"loss={metrics['loss']:.6f} "
                    f"reward={metrics['reward_mean']:.3f} "
                    f"modes={requested_counts.tolist()}"
                )
                if wandb_run is not None:
                    wandb_run.log(
                        group_online_mode_grpo_metrics(metrics), step=accepted
                    )
                save_every = int(train.get("save_every_updates", 10))
                if save_every > 0 and updates % save_every == 0:
                    _save_checkpoint(
                        policy, updater.optimizer, config, env_config,
                        run_dir, updates, accepted,
                    )
        if len(buffer) >= 2:
            updater.update(buffer.drain())
            updates += 1
        path = _save_checkpoint(
            policy, updater.optimizer, config, env_config,
            run_dir, updates, accepted,
        )
        print(f"[Online Mode GRPO] complete: {path}")
    finally:
        client.close()
        if wandb_run is not None:
            wandb_run.finish()


__all__ = ["run_online_mode_grpo"]
