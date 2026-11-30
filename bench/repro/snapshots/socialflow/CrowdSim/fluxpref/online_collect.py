"""Collect same-observation FLUX preferences from a live CrowdSim environment."""

from __future__ import annotations

import argparse
from datetime import datetime
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from CrowdSim.fluxpref import (
    DEFAULT_CONFIG,
    PREFERENCE_FRAME_CONTRACT,
    PREFERENCE_SCHEMA,
    validate_v2_preference_payload,
)
from CrowdSim.fluxpref.labeling import make_observation_pairs, visible_pedestrian_mask
from CrowdSim.fluxpref.preference_registry import get_preference_labeler
from CrowdSim.utils.config_loader import cfg_path, load_config
from CrowdSim.flux.runtime.client import EnvironmentClient
from CrowdSim.flux.runtime.protocol import validate_observation
from CrowdSim.flux.models.policy_adapter import FluxPolicyAdapter, load_flux_policy
from CrowdSim.flux.models.trajectory_controller import camera_local_trajectories_to_world
from CrowdSim.navdp.navdp_runtime import OfficialNavDPMPC


def _atomic_torch_save(payload: dict, path: Path) -> None:
    """Write a checkpoint without exposing a partially written final path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


class OnlinePreferenceCollector:
    def __init__(self, config: dict):
        self.config = config
        self.section = config["collect"]
        self.label_config = config["label"]
        self.labeler = get_preference_labeler(self.label_config)
        self.labeler.validate_label_config(self.label_config)
        self.limit = int(self.section["observations"])
        self.visibility_config = dict(self.section["pedestrian_visibility"])
        if (
            float(self.visibility_config["max_distance_m"]) <= 0.0
            or not 0.0 < float(self.visibility_config["half_angle_degrees"]) <= 90.0
        ):
            raise ValueError("Invalid collect.pedestrian_visibility")
        self.rng = random.Random(int(config["seed"]))
        self.camera_rgb_histories, self.camera_depths = [], []
        self.camera_point_goals = []
        self.camera_local_candidate_actions = []
        self.camera_local_candidate_trajectories = []
        self.world_camera_positions_xy, self.world_camera_yaws = [], []
        self.world_robot_positions_xy, self.world_goal_positions_xy = [], []
        self.world_pedestrian_xy, self.world_pedestrian_velocity_xy = [], []
        self.visible_pedestrian_masks = []
        self.world_robot_candidate_trajectories_xy = []
        self.candidate_quality, self.world_score_components, self.pairs = [], [], []
        self.rejected_counts = {
            "no_visible_pedestrian": 0,
            "no_valid_preference": 0,
            "incomplete_rgb_history": 0,
        }
        self.considered_observations = 0
        self.prediction_dt: float | None = None
        self.checkpoint_every = int(self.section.get("checkpoint_every", 0))
        self.checkpoint_cursor = 0
        self.checkpoint_id = 0
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = cfg_path(self.section["output_dir"], PROJECT_ROOT)
        self.checkpoint_dir = output_dir / "checkpoints" / stamp

    @property
    def full(self) -> bool:
        return len(self.camera_rgb_histories) >= self.limit

    def progress_summary(self) -> str:
        return (
            f"valid_preferences={len(self.camera_rgb_histories):,}/"
            f"{self.limit:,} pairs={len(self.pairs):,}"
        )

    def prepare_environment(self, environment_config: dict) -> None:
        navigation = environment_config["navigation"]
        navigation["num_humanoids"] = int(self.section["num_humanoids"])
        navigation["num_robots"] = int(self.section["num_robots"])
        controller = environment_config["controller"]
        self.prediction_dt = float(
            controller.get("trajectory_dt", controller["prediction_dt"])
        )
        camera_position = environment_config["sensors"]["camera"]["pos"]
        self.camera_mount_xy = np.asarray(camera_position[:2], dtype=np.float32)

    def _score(
        self,
        world_robot_candidate_trajectories_xy,
        world_pedestrian_xy,
        world_pedestrian_velocity_xy,
    ):
        if self.prediction_dt is None:
            raise RuntimeError("Environment configuration was not prepared")
        return self.labeler.score_pedestrian_trajectories(
            world_pedestrian_xy,
            world_pedestrian_velocity_xy,
            world_robot_candidate_trajectories_xy,
            prediction_dt=self.prediction_dt,
            label_config=self.label_config,
        )

    def _world_robot_trajectories(
        self,
        camera_local_trajectories: np.ndarray,
        world_camera_position_xy: np.ndarray,
        world_camera_yaw: float,
    ) -> np.ndarray:
        """Convert predicted camera poses to future robot-center positions."""
        local = np.asarray(camera_local_trajectories, dtype=np.float32)
        cosine, sine = np.cos(world_camera_yaw), np.sin(world_camera_yaw)
        world_camera_xy = np.empty_like(local[..., :2])
        world_camera_xy[..., 0] = (
            world_camera_position_xy[0]
            + cosine * local[..., 0] - sine * local[..., 1]
        )
        world_camera_xy[..., 1] = (
            world_camera_position_xy[1]
            + sine * local[..., 0] + cosine * local[..., 1]
        )
        future_yaw = world_camera_yaw + local[..., 2]
        mount_x, mount_y = self.camera_mount_xy
        offset_x = np.cos(future_yaw) * mount_x - np.sin(future_yaw) * mount_y
        offset_y = np.sin(future_yaw) * mount_x + np.cos(future_yaw) * mount_y
        return np.stack(
            (world_camera_xy[..., 0] - offset_x,
             world_camera_xy[..., 1] - offset_y),
            axis=-1,
        ).astype(np.float32)

    def _build_pairs(
        self,
        observation: int,
        scores: np.ndarray,
        pair_priorities: np.ndarray,
    ) -> list[tuple[int, int, int, int, float]]:
        return make_observation_pairs(
            observation,
            scores,
            min_score_margin=float(self.label_config["min_score_margin"]),
            max_pairs=int(self.label_config["max_pairs_per_observation"]),
            rng=self.rng,
            pair_priorities=pair_priorities,
        )

    def record(
        self, *, adapter, nav_manager, world_camera_trajectories,
        world_camera_position_xy, world_camera_yaw,
        world_robot_xy, world_goal_xy,
    ):
        world_agent_positions, world_agent_velocities = (
            nav_manager._read_agent_state()
        )
        pedestrian_count = nav_manager.config.num_humanoids
        world_pedestrian_xy = np.asarray(
            world_agent_positions[:pedestrian_count], dtype=np.float32
        )
        world_pedestrian_velocity_xy = np.asarray(
            world_agent_velocities[:pedestrian_count], dtype=np.float32
        )
        for robot_id in range(len(world_camera_trajectories)):
            if self.full:
                return
            self.considered_observations += 1
            if len(adapter.histories[robot_id]) < int(adapter.memory_size):
                self.rejected_counts["incomplete_rgb_history"] += 1
                continue
            visible_mask = visible_pedestrian_mask(
                world_camera_position_xy[robot_id],
                float(world_camera_yaw[robot_id]),
                world_pedestrian_xy,
                max_distance_m=float(self.visibility_config["max_distance_m"]),
                half_angle_degrees=float(
                    self.visibility_config["half_angle_degrees"]
                ),
            )
            if not visible_mask.any():
                self.rejected_counts["no_visible_pedestrian"] += 1
                continue
            camera_local_trajectories = (
                adapter.last_camera_local_trajectories[robot_id]
                .detach().cpu().float().numpy()
            )
            world_robot_trajectories = self._world_robot_trajectories(
                camera_local_trajectories,
                world_camera_position_xy[robot_id],
                float(world_camera_yaw[robot_id]),
            )
            candidate_quality, world_score_components = self._score(
                world_robot_trajectories,
                world_pedestrian_xy[visible_mask],
                world_pedestrian_velocity_xy[visible_mask],
            )
            pair_priorities = self.labeler.pedestrian_pair_priorities(
                world_score_components, self.label_config
            )
            observation = len(self.camera_rgb_histories)
            observation_pairs = self._build_pairs(
                observation, candidate_quality, pair_priorities
            )
            if not observation_pairs:
                self.rejected_counts["no_valid_preference"] += 1
                continue
            self.camera_rgb_histories.append(
                np.rint(adapter.last_camera_images[robot_id] * 255).astype(np.uint8)
            )
            self.camera_depths.append(
                adapter.last_camera_depths[robot_id].astype(np.float16)
            )
            self.camera_point_goals.append(
                adapter.last_camera_point_goals[robot_id].astype(np.float32)
            )
            self.camera_local_candidate_actions.append(
                adapter.last_camera_local_actions[robot_id].cpu().half()
            )
            self.camera_local_candidate_trajectories.append(
                adapter.last_camera_local_trajectories[robot_id].cpu().half()
            )
            self.world_camera_positions_xy.append(
                world_camera_position_xy[robot_id].astype(np.float32)
            )
            self.world_camera_yaws.append(np.float32(world_camera_yaw[robot_id]))
            self.world_robot_positions_xy.append(
                world_robot_xy[robot_id].astype(np.float32)
            )
            self.world_goal_positions_xy.append(
                world_goal_xy[robot_id].astype(np.float32)
            )
            self.world_pedestrian_xy.append(world_pedestrian_xy.copy())
            self.world_pedestrian_velocity_xy.append(
                world_pedestrian_velocity_xy.copy()
            )
            self.visible_pedestrian_masks.append(visible_mask.copy())
            self.world_robot_candidate_trajectories_xy.append(
                world_robot_trajectories
            )
            self.candidate_quality.append(candidate_quality)
            self.world_score_components.append(world_score_components)
            self.pairs.extend(observation_pairs)
            self.flush_checkpoint()
            if observation % 100 == 0 or self.full:
                print(f"[FLUXPREF] {self.progress_summary()}")

    def record_message(self, *, adapter: FluxPolicyAdapter, message: dict) -> None:
        """Record candidates from a navigation-node observation.

        This is the IPC counterpart of ``record``.  It intentionally reuses
        the same scoring, visibility, pair construction and checkpoint code.
        """
        if self.prediction_dt is None:
            raise RuntimeError("Environment configuration was not prepared")
        positions = np.asarray(message["humanoid_xy"], dtype=np.float32)
        velocities = np.asarray(message["humanoid_velocity"], dtype=np.float32)
        camera_positions = np.asarray(
            message["world_camera_position_xy"], dtype=np.float32
        )
        camera_yaws = np.asarray(message["world_camera_yaw"], dtype=np.float32)
        robot_xy = np.asarray(message["robot_xy"], dtype=np.float32)
        goal_xy = np.asarray(message["goal_xy"], dtype=np.float32)
        for robot_id in range(len(robot_xy)):
            if self.full:
                return
            self.considered_observations += 1
            if len(adapter.histories[robot_id]) < int(adapter.memory_size):
                self.rejected_counts["incomplete_rgb_history"] += 1
                continue
            visible_mask = visible_pedestrian_mask(
                camera_positions[robot_id], float(camera_yaws[robot_id]), positions,
                max_distance_m=float(self.visibility_config["max_distance_m"]),
                half_angle_degrees=float(self.visibility_config["half_angle_degrees"]),
            )
            if not visible_mask.any():
                self.rejected_counts["no_visible_pedestrian"] += 1
                continue
            local_trajectories = (
                adapter.last_camera_local_trajectories[robot_id]
                .detach().cpu().float().numpy()
            )
            world_trajectories = self._world_robot_trajectories(
                local_trajectories,
                camera_positions[robot_id],
                float(camera_yaws[robot_id]),
            )
            quality, score_components = self._score(
                world_trajectories,
                positions[visible_mask],
                velocities[visible_mask],
            )
            priorities = self.labeler.pedestrian_pair_priorities(
                score_components, self.label_config
            )
            observation = len(self.camera_rgb_histories)
            observation_pairs = self._build_pairs(observation, quality, priorities)
            if not observation_pairs:
                self.rejected_counts["no_valid_preference"] += 1
                continue
            self.camera_rgb_histories.append(
                np.rint(adapter.last_camera_images[robot_id] * 255).astype(np.uint8)
            )
            self.camera_depths.append(
                adapter.last_camera_depths[robot_id].astype(np.float16)
            )
            self.camera_point_goals.append(
                adapter.last_camera_point_goals[robot_id].astype(np.float32)
            )
            self.camera_local_candidate_actions.append(
                adapter.last_camera_local_actions[robot_id].cpu().half()
            )
            self.camera_local_candidate_trajectories.append(
                adapter.last_camera_local_trajectories[robot_id].cpu().half()
            )
            self.world_camera_positions_xy.append(camera_positions[robot_id].copy())
            self.world_camera_yaws.append(np.float32(camera_yaws[robot_id]))
            self.world_robot_positions_xy.append(robot_xy[robot_id].copy())
            self.world_goal_positions_xy.append(goal_xy[robot_id].copy())
            self.world_pedestrian_xy.append(positions.copy())
            self.world_pedestrian_velocity_xy.append(velocities.copy())
            self.visible_pedestrian_masks.append(visible_mask.copy())
            self.world_robot_candidate_trajectories_xy.append(world_trajectories)
            self.candidate_quality.append(quality)
            self.world_score_components.append(score_components)
            self.pairs.extend(observation_pairs)
            self.flush_checkpoint()
            if observation % 100 == 0 or self.full:
                print(f"[FLUXPREF] {self.progress_summary()}")

    def _payload(self, start: int, end: int) -> dict:
        pairs = [pair for pair in self.pairs if start <= pair[0] < end]
        local_pairs = [
            (observation - start, first, second, label, margin)
            for observation, first, second, label, margin in pairs
        ]
        payload = {
            "schema": PREFERENCE_SCHEMA,
            "teacher_schema": self.labeler.TEACHER_SCHEMA,
            "frame_contract": dict(PREFERENCE_FRAME_CONTRACT),
            "camera_local_trajectory_prediction_dt": float(self.prediction_dt),
            "camera_rgb_history": torch.from_numpy(
                np.stack(self.camera_rgb_histories[start:end])
            ),
            "camera_depth": torch.from_numpy(
                np.stack(self.camera_depths[start:end])
            ),
            "camera_point_goal": torch.from_numpy(
                np.stack(self.camera_point_goals[start:end])
            ),
            "camera_local_candidate_actions": torch.stack(
                self.camera_local_candidate_actions[start:end]
            ),
            "camera_local_candidate_trajectories": torch.stack(
                self.camera_local_candidate_trajectories[start:end]
            ),
            "world_camera_position_xy": torch.from_numpy(
                np.stack(self.world_camera_positions_xy[start:end])
            ),
            "world_camera_yaw": torch.from_numpy(
                np.stack(self.world_camera_yaws[start:end])
            ),
            "world_robot_xy": torch.from_numpy(
                np.stack(self.world_robot_positions_xy[start:end])
            ),
            "world_goal_xy": torch.from_numpy(
                np.stack(self.world_goal_positions_xy[start:end])
            ),
            "world_pedestrian_xy": torch.from_numpy(
                np.stack(self.world_pedestrian_xy[start:end])
            ),
            "world_pedestrian_velocity_xy": torch.from_numpy(
                np.stack(self.world_pedestrian_velocity_xy[start:end])
            ),
            "visible_pedestrian_mask": torch.from_numpy(
                np.stack(self.visible_pedestrian_masks[start:end])
            ),
            "world_robot_candidate_trajectories_xy": torch.from_numpy(
                np.stack(self.world_robot_candidate_trajectories_xy[start:end])
            ),
            "candidate_quality": torch.from_numpy(
                np.stack(self.candidate_quality[start:end])
            ),
            "world_score_components": torch.from_numpy(
                np.stack(self.world_score_components[start:end])
            ),
            "pairs": torch.tensor(local_pairs, dtype=torch.float32).reshape(-1, 5),
            "component_names": list(self.labeler.COMPONENT_NAMES),
            "collection_stats": {
                "accepted_observations": end - start,
                "accepted_pairs": len(local_pairs),
            },
            "collection_runtime_stats": {
                "considered_observations": self.considered_observations,
                "rejected_counts": dict(self.rejected_counts),
            },
            "label_config": {
                key: self.label_config[key]
                for key in self.labeler.LABEL_CONFIG_KEYS
            },
            "config": self.config,
        }
        validate_v2_preference_payload(payload)
        self.labeler.validate_pedestrian_teacher_payload(payload)
        return payload

    def flush_checkpoint(self, *, force: bool = False) -> Path | None:
        pending = len(self.camera_rgb_histories) - self.checkpoint_cursor
        if pending <= 0 or self.checkpoint_every <= 0:
            return None
        if not force and pending < self.checkpoint_every:
            return None
        start = self.checkpoint_cursor
        end = len(self.camera_rgb_histories)
        self.checkpoint_id += 1
        path = self.checkpoint_dir / f"ckpt_{self.checkpoint_id:06d}.pt"
        payload = self._payload(start, end)
        payload["checkpoint"] = {
            "index": self.checkpoint_id,
            "observation_start": start,
            "observation_end": end,
        }
        _atomic_torch_save(payload, path)
        self.checkpoint_cursor = end
        print(
            f"[FLUXPREF] checkpoint={path.name} observations={start:,}:{end:,} "
            f"pairs={len(payload['pairs']):,} -> {self.checkpoint_dir}"
        )
        return path

    def save(self) -> Path:
        self.flush_checkpoint(force=True)
        output_dir = cfg_path(self.section["output_dir"], PROJECT_ROOT)
        output_dir.mkdir(parents=True, exist_ok=True)
        output = output_dir / f"online_preferences_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pt"
        _atomic_torch_save(
            self._payload(0, len(self.camera_rgb_histories)), output
        )
        print(
            f"[FLUXPREF] saved {self.progress_summary()} -> {output}"
        )
        return output


def collect(config: dict) -> Path:
    """Collect preferences through a persistent Environment Node."""
    section = config["collect"]
    environment_config = load_config(cfg_path(section["env_config"], PROJECT_ROOT))
    model_config = environment_config["model"]
    observer = OnlinePreferenceCollector(config)
    num_robots = int(section["num_robots"])
    print(
        "[FLUXPREF] async collection; stopping at "
        f"{observer.limit:,} effective pedestrian-interaction observations"
    )
    device = torch.device(str(config.get("device", "cuda")))
    flux_root = config.get("flux_root") or model_config["flux_root"]
    policy = load_flux_policy(
        cfg_path(config["flux_checkpoint"], PROJECT_ROOT),
        cfg_path(flux_root, PROJECT_ROOT),
        device=str(device), cfm_steps=int(model_config["cfm_steps"]),
        temporal_depth=int(model_config.get("temporal_depth", 16)),
    )
    adapter = FluxPolicyAdapter(
        policy, num_robots, sample_num=int(model_config["sample_num"]),
        memory_size=int(model_config.get("memory_size", 8)),
        crowd_depth_max_range=float(
            environment_config["navigation"]["rl"].get("depth_max_range", 5.0)
        ), input_color=str(model_config.get("camera_color", "rgb")),
    )
    controller_config = environment_config["controller"]
    rl_config = environment_config["navigation"]["rl"]
    controller = OfficialNavDPMPC(
        controller_type=str(controller_config.get("type", "official_navdp")),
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
        terminal_position_weight=float(controller_config.get("terminal_position_weight", 20.0)),
        terminal_heading_weight=float(controller_config.get("terminal_heading_weight", 1.0)),
        linear_control_weight=float(controller_config["linear_control_weight"]),
        angular_control_weight=float(controller_config["angular_control_weight"]),
        linear_delta_weight=float(controller_config.get("linear_delta_weight", 0.1)),
        angular_delta_weight=float(controller_config.get("angular_delta_weight", 1.0)),
        solver_max_iterations=int(controller_config["solver_max_iterations"]),
        solver_acceptable_tolerance=float(controller_config["solver_acceptable_tolerance"]),
        solver_acceptable_objective_change=float(controller_config["solver_acceptable_objective_change"]),
    )
    observer.prepare_environment(environment_config)
    client = EnvironmentClient(
        str(section.get("ipc_host", "127.0.0.1")),
        int(section.get("ipc_port", 29571)),
    )
    max_steps = int(section.get("max_steps", 0))
    if max_steps <= 0:
        max_steps = max(1000, int(observer.limit * 25))
    last_planning_id = -1
    generation = None
    active_plan = False
    active_episode_ids = None
    active_planning_id = 0
    started = time.monotonic()
    try:
        client.start_eval(
            steps=max_steps,
            eval_runs=1,
            eval_seed=int(
                environment_config.get("navigation", {}).get("path", {}).get(
                    "seed", config.get("seed", 42)
                )
            ),
            metadata={"algorithm": "flux_preference_async"},
        )
        while not observer.full:
            message = client.receive(timeout=60.0)
            if message is None:
                raise TimeoutError("Timed out waiting for environment observation")
            if message.get("type") == "eval_complete":
                break
            if message.get("type") != "observation":
                continue
            validate_observation(message)
            done_mask = np.asarray(message["done"], dtype=bool)
            if done_mask.any():
                adapter.reset(np.flatnonzero(done_mask))
                # The environment clears the corresponding action by episode
                # ID; the next planning observation installs a fresh reference.
            current_generation = int(message["episode_generation"])
            if generation != current_generation:
                generation = current_generation
                adapter.reset()
                last_planning_id = -1
                active_plan = False
                active_episode_ids = None
            planning_id = int(message.get("planning_id", 0))
            if planning_id > last_planning_id:
                history = message.get("camera_rgb_history")
                depth = message.get("camera_depth")
                if history is None or depth is None:
                    continue
                history = np.asarray(history)
                adapter.reset()
                for history_index in range(history.shape[1]):
                    adapter.observe_rgb(history[:, history_index])
                selected, _ = adapter.act(
                    history[:, -1], depth, message["camera_point_goal"],
                    update_history=False,
                )
                observer.record_message(adapter=adapter, message=message)
                local_selected = selected.detach().cpu().numpy()
                camera_positions = np.asarray(message["world_camera_position_xy"])
                camera_yaws = np.asarray(message["world_camera_yaw"])
                world_selected = np.asarray([
                    camera_local_trajectories_to_world(
                        local_selected[row], camera_positions[row],
                        float(camera_yaws[row]),
                    )
                    for row in range(num_robots)
                ])
                controller.set_reference_world_camera_trajectories(world_selected)
                last_planning_id = planning_id
                active_planning_id = planning_id
                active_plan = True
                active_episode_ids = np.asarray(
                    message["episode_id"], dtype=np.int64
                ).copy()
            if not active_plan:
                continue
            camera_positions = np.asarray(message["world_camera_position_xy"])
            camera_yaws = np.asarray(message["world_camera_yaw"])
            action = controller(
                camera_positions, camera_yaws, device=device
            )
            client.send_action(
                state_id=int(message["state_id"]),
                episode_generation=current_generation,
                episode_id=active_episode_ids,
                planning_id=active_planning_id,
                policy_version=0,
                action=action.detach().cpu().numpy(),
            )
            if observer.considered_observations % 100 == 0:
                print(
                    f"[FLUXPREF] {observer.progress_summary()} "
                    f"elapsed={time.monotonic() - started:.0f}s"
                )
        if observer.full:
            client.stop_eval()
    except BaseException:
        if observer.camera_rgb_histories:
            observer.flush_checkpoint(force=True)
        raise
    finally:
        client.close()
    if not observer.camera_rgb_histories:
        raise RuntimeError("Environment ended without collecting any FLUX observations")
    return observer.save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--flux-checkpoint", default=None)
    parser.add_argument("--observations", type=int, default=None)
    parser.add_argument("--flux-root", default=None,
                        help="Official FLUX checkout containing baselines/flux.")
    args = parser.parse_args()
    config = load_config(cfg_path(args.config, PROJECT_ROOT))
    if args.flux_checkpoint is not None:
        config["flux_checkpoint"] = args.flux_checkpoint
    if args.observations is not None:
        config["collect"]["observations"] = int(args.observations)
    if args.flux_root is not None:
        config["flux_root"] = args.flux_root
    print(f"FLUXPREF_OUTPUT={collect(config)}")


if __name__ == "__main__":
    main()
