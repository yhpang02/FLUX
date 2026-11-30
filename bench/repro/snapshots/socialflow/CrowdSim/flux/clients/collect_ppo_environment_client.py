"""Collect PPO rollouts from a persistent CrowdSim environment process."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import sys
import time

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from CrowdSim.flux.runtime.buffer_io import (  # noqa: E402
    atomic_torch_save,
    flush_episode_shard,
    load_episode_shards,
)
from CrowdSim.flux.runtime.client import EnvironmentClient  # noqa: E402
from CrowdSim.flux.runtime.ppo_buffer import PPOEpisodeBuffer  # noqa: E402
from CrowdSim.flux.runtime.protocol import (  # noqa: E402
    validate_collection_observation,
)
from CrowdSim.flux.runtime.route_guidance import (  # noqa: E402
    MODE_VALUES,
    RouteGuidance,
)
from CrowdSim.ppo.ppo_policy import (  # noqa: E402
    RobotPPOConfig,
    RobotPPOTrainer,
    bounded_robot_action,
    robot_network_kwargs,
)
from CrowdSim.scene_setup import resolve_repo_path  # noqa: E402
from CrowdSim.tools import panel_render  # noqa: E402
from CrowdSim.utils.config_loader import cfg_path, load_config  # noqa: E402
from CrowdSim.utils.map_metadata import load_occupancy_map_metadata  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-config", default="CrowdSim/config/collect/ppo.yaml")
    parser.add_argument("--ppo-ckpt", required=True)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--ipc-host", default="127.0.0.1")
    parser.add_argument("--ipc-port", type=int, default=29571)
    parser.add_argument("--device", default=None)
    parser.add_argument("--num-robots", type=int, default=None)
    parser.add_argument("--stochastic", action="store_true")
    parser.add_argument("--disable-rgb", action="store_true")
    parser.add_argument("--no-gif", action="store_true")
    parser.add_argument("--route-guided", action="store_true")
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument("--random-modes", action="store_true")
    parser.add_argument("--fixed-route-episodes", type=int, default=None)
    parser.add_argument("--route-repeats", type=int, default=None)
    parser.add_argument("--route-count", type=int, default=None)
    return parser.parse_args()


def _build_birdseye(config: dict) -> panel_render.BirdseyeRenderer:
    scene = config["scene"]
    if not isinstance(scene, dict):
        scene = load_config(
            PROJECT_ROOT / "CrowdSim" / "config" / "scenes" / f"{scene}.yaml"
        )
    metadata = load_occupancy_map_metadata(
        resolve_repo_path(scene["scene_map"])
    )
    return panel_render.BirdseyeRenderer(
        metadata.image_path,
        metadata.origin_xy,
        metadata.resolution,
        tile_px=520,
        robot_radius=float(
            config["navigation"].get("local", {}).get("agent_radius", 0.35)
        ),
        goal_tolerance=float(config["navigation"].get("goal_tolerance", 0.75)),
        trail_len=120,
    )


def _build_ppo(
    config: dict, checkpoint: str, device: torch.device
) -> RobotPPOTrainer:
    rl_config = config["navigation"]["rl"]
    trainer = RobotPPOTrainer(
        RobotPPOConfig(
            obs_dim=5,
            vector_obs_dim=5,
            **robot_network_kwargs(
                config.get("network", {}),
                depth_enabled=bool(rl_config.get("depth_enabled", True)),
                depth_size=int(rl_config.get("depth_size", 224)),
                map_enabled=bool(rl_config.get("map_size", 0)),
                map_size=int(rl_config.get("map_size", 0)),
                num_neighbors=int(rl_config.get("num_neighbors", 4)),
            ),
        ),
        device,
    )
    trainer.load(Path(checkpoint).expanduser().resolve())
    trainer.model.eval()
    return trainer


def _collection_settings(config: dict, args: argparse.Namespace) -> dict:
    collection = config.get("collection", {})
    steps = int(
        args.steps
        if args.steps is not None
        else collection.get("collect_steps", 20_000)
    )
    if steps <= 0:
        raise ValueError("--steps/collection.collect_steps must be positive")
    num_robots = int(config["navigation"]["num_robots"])
    target_episodes = int(collection.get("target_episodes", 0))
    repeat_robot_routes = bool(collection.get("repeat_robot_routes", False))
    route_repeats = int(collection.get("route_repeats", 0))
    if args.fixed_route_episodes is not None:
        if args.fixed_route_episodes <= 0:
            raise ValueError("--fixed-route-episodes must be positive")
        target_episodes = int(args.fixed_route_episodes)
        repeat_robot_routes = True
    if args.route_repeats is not None:
        if args.route_repeats <= 0:
            raise ValueError("--route-repeats must be positive")
        route_repeats = int(args.route_repeats)
    route_count = int(collection.get("route_count", 0))
    route_count_argument = getattr(args, "route_count", None)
    if route_count_argument is not None:
        if route_count_argument <= 0:
            raise ValueError("--route-count must be positive")
        route_count = int(route_count_argument)
    if route_count:
        if route_repeats <= 0:
            raise ValueError("route_count requires positive route_repeats")
        target_episodes = route_count * route_repeats
    if args.episodes is not None:
        if not args.route_guided or args.episodes <= 0:
            raise ValueError("--episodes requires --route-guided and a positive value")
        if (
            not args.random_modes
            and args.episodes % (len(MODE_VALUES) * num_robots) != 0
        ):
            raise ValueError(
                "--episodes must be divisible by 5 * num_robots unless "
                "--random-modes is used"
            )
        target_episodes = int(args.episodes)
        repeat_robot_routes = False
        route_repeats = 0
    return {
        "steps": steps,
        "target_episodes": target_episodes,
        "repeat_robot_routes": repeat_robot_routes,
        "route_repeats": route_repeats,
        "route_count": route_count,
    }


def _metadata(
    config: dict,
    args: argparse.Namespace,
    buffer: PPOEpisodeBuffer,
    episodes: list[dict],
    elapsed: float,
    settings: dict,
    route_guidance: RouteGuidance | None,
) -> dict:
    navigation = config["navigation"]
    rl_config = navigation["rl"]
    camera = config.get("sensors", {}).get("camera", {})
    result = {
        "algorithm": (
            "ppo_route_guided_environment_client"
            if route_guidance is not None
            else "ppo_environment_client"
        ),
        "schema_version": 2,
        "num_episodes": len(episodes),
        "total_steps": sum(len(episode["obs"]) for episode in episodes),
        "total_episodes": buffer.total_episodes,
        "discarded": buffer.discarded,
        "goal_rate": 100.0 * buffer.total_goals / max(buffer.total_episodes, 1),
        "source_hz": float(navigation["update_hz"]),
        "ppo_ckpt": str(args.ppo_ckpt),
        "elapsed_s": elapsed,
        "deterministic": not (
            args.stochastic or not rl_config.get("deterministic", True)
        ),
        "rgb_enabled": bool(
            not args.disable_rgb and rl_config.get("rgb_enabled", True)
        ),
        "target_episodes": settings["target_episodes"],
        "repeat_robot_routes": settings["repeat_robot_routes"],
        "route_repeats": settings["route_repeats"],
        "route_count": settings["route_count"],
        "min_episode_len": buffer.min_episode_len,
        "only_success": buffer.only_success,
        "num_envs": max(
            int(navigation.get("num_humanoids", 0)),
            int(navigation.get("num_robots", 0)),
        ),
        "num_humanoids": int(navigation.get("num_humanoids", 0)),
        "num_robots": int(navigation.get("num_robots", 0)),
        "num_neighbors": int(rl_config.get("num_neighbors", 4)),
        "neighbor_dim": 5,
        "depth_size": int(rl_config.get("depth_size", 224)),
        "depth_max_range": float(rl_config.get("depth_max_range", 5.0)),
        "camera_mount_pos": list(camera.get("pos", [0.25, 0.0, 0.6])),
        "camera_horizontal_fov_deg": float(camera.get("horizontal_fov", 90.0)),
        "camera_convention": str(camera.get("convention", "ros")),
        "robot_radius": float(
            navigation.get("local", {}).get("agent_radius", 0.35)
        ),
    }
    scene = config.get("scene", {})
    if not isinstance(scene, dict):
        scene = load_config(
            PROJECT_ROOT / "CrowdSim" / "config" / "scenes" / f"{scene}.yaml"
        )
    if isinstance(scene, dict) and scene.get("scene_map"):
        try:
            map_metadata = load_occupancy_map_metadata(
                resolve_repo_path(scene["scene_map"])
            )
            result.update({
                "map_path": str(map_metadata.image_path),
                "map_resolution": float(map_metadata.resolution),
                "map_origin_xy": [
                    float(value) for value in map_metadata.origin_xy
                ],
            })
        except (FileNotFoundError, KeyError, OSError, ValueError):
            pass
    if route_guidance is not None:
        result["route_guidance"] = route_guidance.metadata()
    return result


def collect(config: dict, args: argparse.Namespace) -> Path:
    if args.num_robots is not None:
        if args.num_robots <= 0:
            raise ValueError("--num-robots must be positive")
        config["navigation"]["num_robots"] = int(args.num_robots)
    settings = _collection_settings(config, args)
    collection = config.get("collection", {})
    output_dir = Path(
        args.output_dir
        or collection.get("output_dir", "output/collect_buffer/ppo")
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    checkpoint_every = int(collection.get("checkpoint_every", 0))
    checkpoint_dir = output_dir / "checkpoints"
    recovered = (
        load_episode_shards(checkpoint_dir)
        if checkpoint_every > 0 else []
    )
    archived_count = len(recovered)

    device_name = args.device or collection.get("device") or (
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    device = torch.device(device_name)
    policy = _build_ppo(config, args.ppo_ckpt, device)
    num_robots = int(config["navigation"]["num_robots"])
    repeats_per_mode = max(
        1,
        settings["target_episodes"]
        // max(len(MODE_VALUES) * num_robots, 1),
    )
    route_guidance = (
        RouteGuidance(
            config,
            num_robots,
            repeats_per_mode=repeats_per_mode,
            random_modes=args.random_modes or args.episodes is None,
        )
        if args.route_guided else None
    )
    if route_guidance is not None and not route_guidance.random_modes:
        for episode in recovered:
            robot_id = episode.get("route_robot_id")
            if robot_id is not None:
                route_guidance.saved_counts[
                    int(torch.as_tensor(robot_id).item())
                ] += 1
    buffer = PPOEpisodeBuffer(
        num_robots,
        min_episode_len=int(collection.get("min_episode_len", 16)),
        only_success=bool(collection.get("only_success", False)),
    )
    rl_config = config["navigation"]["rl"]
    stochastic = bool(args.stochastic or not rl_config.get("deterministic", True))
    record_rgb = bool(not args.disable_rgb and rl_config.get("rgb_enabled", True))
    wandb_run = None
    wandb_config = config.get("wandb", {})
    if wandb_config.get("enabled", True):
        try:
            import wandb
            wandb_run = wandb.init(
                project=wandb_config.get("project", "crowdsim-flow-data"),
                name=f"collect_ppo_client_{run_timestamp}",
                dir=str(output_dir / "wandb_collect"),
                config=config,
            )
        except Exception as error:
            print(f"[PPO Client][WARN] W&B disabled: {error}")
    gif_config = config.get("gif", {})
    gif_path = Path(gif_config["out"]) if gif_config.get("out") else None
    if gif_path is not None:
        gif_path = gif_path.parent / run_timestamp / gif_path.name
    birdseye = (
        _build_birdseye(config)
        if gif_path is not None and not args.no_gif else None
    )
    gif_every = max(1, int(gif_config.get("every_episodes", 50)))

    try:
        from tqdm import tqdm
        progress = tqdm(
            total=settings["target_episodes"] or settings["steps"],
            unit="episode" if settings["target_episodes"] else "step",
            desc="PPO client",
            dynamic_ncols=True,
        )
    except ImportError:
        progress = None

    stop_sent = False
    last_step = -1
    last_episode_count = archived_count
    started = time.monotonic()
    client = EnvironmentClient(args.ipc_host, args.ipc_port)
    print(
        f"[PPO Client] Rolling out {settings['steps']:,} steps "
        f"({num_robots} robots, target_episodes="
        f"{settings['target_episodes'] or 'disabled'})"
    )
    client.start_collection(
        steps=settings["steps"],
        metadata={
            "algorithm": "ppo",
            "route_guided": route_guidance is not None,
        },
        record_rgb=record_rgb,
        record_depth=bool(rl_config.get("depth_enabled", True)),
        repeat_robot_routes=settings["repeat_robot_routes"],
        route_repeats=settings["route_repeats"],
    )
    try:
        while True:
            message = client.receive(timeout=30.0)
            if message is None:
                raise TimeoutError("Timed out waiting for environment observation")
            if message.get("type") == "eval_complete":
                break
            if message.get("type") != "observation":
                continue
            if message.get("robot_obs") is None:
                continue
            validate_collection_observation(message)
            if int(message["num_robots"]) != num_robots:
                raise RuntimeError(
                    "Environment/client num_robots mismatch: "
                    f"{message['num_robots']} vs {num_robots}"
                )
            done = np.asarray(message["done"], dtype=bool)
            reached = np.asarray(message["reached"], dtype=bool)
            saved_before = archived_count + len(buffer.completed)
            newly_saved = buffer.finish_terminals(
                done, reached, route_guidance=route_guidance
            )
            for saved_offset, (_robot_id, episode) in enumerate(
                newly_saved, start=1
            ):
                saved_index = saved_before + saved_offset
                if birdseye is not None and saved_index % gif_every == 0:
                    panel_render.render_episode_gif(
                        episode,
                        birdseye,
                        gif_path,
                        float(gif_config.get("fps", 7.5)),
                        ep_idx=saved_index,
                        wandb_run=wandb_run,
                        wandb_step=int(message["simulation_step"]),
                    )
            accepted_count = archived_count + len(buffer.completed)
            if (
                settings["target_episodes"] > 0
                and accepted_count >= settings["target_episodes"]
                and not stop_sent
            ):
                if progress is not None:
                    progress.update(max(0, accepted_count - last_episode_count))
                    last_episode_count = accepted_count
                client.stop_collection()
                stop_sent = True
                # Terminal feedback belongs to the previous episode. Do not
                # append or act on the freshly reset frame once the requested
                # number of accepted episodes has been reached.
                continue

            observations = torch.as_tensor(
                message["robot_obs"], device=device, dtype=torch.float32
            )
            neighbors = torch.as_tensor(
                message["neighbors"], device=device, dtype=torch.float32
            )
            neighbor_mask = torch.as_tensor(
                message["neighbor_mask"], device=device, dtype=torch.bool
            )
            depth = (
                torch.as_tensor(
                    message["camera_depth"], device=device, dtype=torch.float32
                )
                if message.get("camera_depth") is not None else None
            )
            map_patch = (
                torch.as_tensor(
                    message["map_patch"], device=device, dtype=torch.float32
                )
                if message.get("map_patch") is not None else None
            )
            control_observations = (
                route_guidance.transform(observations, message)
                if route_guidance is not None else observations
            )
            with torch.no_grad():
                if stochastic:
                    actions, *_ = policy.act(
                        control_observations,
                        depth,
                        map_patch,
                        neighbors,
                        neighbor_mask,
                    )
                else:
                    means, *_ = policy.model(
                        control_observations,
                        depth,
                        map_patch,
                        neighbors,
                        neighbor_mask,
                    )
                    actions = bounded_robot_action(means)
            rgb = (
                torch.as_tensor(message["camera_rgb"])
                if record_rgb and message.get("camera_rgb") is not None else None
            )
            buffer.append(
                message,
                observations=observations,
                neighbors=neighbors,
                neighbor_mask=neighbor_mask,
                depth=depth,
                map_patch=map_patch,
                rgb=rgb,
                actions=actions,
                route_guidance=route_guidance,
            )
            client.send_action(
                state_id=int(message["state_id"]),
                episode_generation=int(message["episode_generation"]),
                episode_id=np.asarray(message["episode_id"], dtype=np.int64),
                planning_id=int(message.get("planning_id", 0)),
                action=actions.detach().cpu().numpy(),
            )

            if checkpoint_every > 0 and len(buffer.completed) >= checkpoint_every:
                flush_episode_shard(checkpoint_dir, buffer.completed)
                archived_count += len(buffer.completed)
                buffer.completed.clear()
            saved_count = archived_count + len(buffer.completed)
            simulation_step = max(0, int(message.get("eval_step", 1)) - 1)
            if progress is not None:
                if settings["target_episodes"]:
                    progress.update(max(0, saved_count - last_episode_count))
                    last_episode_count = saved_count
                elif simulation_step > last_step:
                    progress.update(simulation_step - last_step)
                progress.set_postfix(
                    episodes=buffer.total_episodes,
                    saved=saved_count,
                    goal_rate=(
                        f"{100.0 * buffer.total_goals / max(buffer.total_episodes, 1):.1f}%"
                    ),
                    refresh=False,
                )
            last_step = simulation_step
            if wandb_run is not None and (simulation_step + 1) % 100 == 0:
                wandb_run.log(
                    {
                        "collect/samples": (simulation_step + 1) * num_robots,
                        "collect/episodes": buffer.total_episodes,
                        "collect/saved": saved_count,
                        "collect/goal_rate": (
                            100.0 * buffer.total_goals
                            / max(buffer.total_episodes, 1)
                        ),
                    },
                    step=simulation_step + 1,
                )
    finally:
        client.close()
        if progress is not None:
            progress.close()

    buffer.finish_tails()
    if checkpoint_every > 0 and buffer.completed:
        flush_episode_shard(checkpoint_dir, buffer.completed)
        buffer.completed.clear()
    episodes = (
        load_episode_shards(checkpoint_dir)
        if checkpoint_every > 0 else buffer.completed
    )
    prefix = "raw_route_guided" if route_guidance is not None else "raw"
    output_path = output_dir / f"{prefix}_{run_timestamp}.pt"
    payload = {
        "episodes": episodes,
        "meta": _metadata(
            config,
            args,
            buffer,
            episodes,
            time.monotonic() - started,
            settings,
            route_guidance,
        ),
    }
    atomic_torch_save(payload, output_path)
    if wandb_run is not None:
        wandb_run.summary.update(
            {
                "final/episodes": buffer.total_episodes,
                "final/goals": buffer.total_goals,
                "final/saved": len(episodes),
                "final/discarded": buffer.discarded,
                "final/steps": payload["meta"]["total_steps"],
            }
        )
        wandb_run.finish()
    print(
        f"[PPO Client] Saved {output_path}: "
        f"episodes={len(episodes)}, steps={payload['meta']['total_steps']}"
    )
    return output_path


def main() -> None:
    args = parse_args()
    config = load_config(cfg_path(args.env_config, PROJECT_ROOT))
    collect(config, args)


if __name__ == "__main__":
    main()
