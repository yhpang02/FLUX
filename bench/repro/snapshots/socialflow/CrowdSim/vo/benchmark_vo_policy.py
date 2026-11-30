"""Fast 2-D closed-loop benchmark for the production multimodal VO policy."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from CrowdSim.scene_setup import resolve_repo_path  # noqa: E402
from CrowdSim.utils.config_loader import cfg_path, load_config  # noqa: E402
from CrowdSim.utils.map_metadata import load_occupancy_map_metadata  # noqa: E402
from CrowdSim.vo.vo_policy import MODE_NAMES, VOMultimodalPolicy  # noqa: E402
from CrowdSim.world.builder import _make_nav_config, _resolve_scene  # noqa: E402
from CrowdSim.world.map import CollisionDetector, NavigationTask  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="CrowdSim/config/collect/vo.yaml")
    parser.add_argument("--robots", type=int, default=10)
    parser.add_argument("--humanoids", type=int, default=10)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", default=None)
    return parser.parse_args()


class _PolicyNavigationView:
    def __init__(self, config, task, waypoint_ids):
        self.config = config
        self.task = task
        self.obstacle_map = task.obstacle_map
        self.paths_xy = task.paths_xy
        self.waypoint_ids = waypoint_ids


def _advance_waypoint(task, waypoint_ids, agent_id: int, position: np.ndarray, tolerance: float) -> None:
    path = task.paths_xy[agent_id]
    while waypoint_ids[agent_id] < len(path) - 1:
        if np.linalg.norm(position - path[waypoint_ids[agent_id]]) > tolerance:
            break
        waypoint_ids[agent_id] += 1


def _robot_spawn_yaws(nav_config, starts, goals) -> np.ndarray:
    rng = np.random.default_rng(int(nav_config.seed) + 104_729)
    result = []
    minimum = np.deg2rad(nav_config.rl_initial_heading_min_offset_degrees)
    maximum = np.deg2rad(nav_config.rl_initial_heading_max_offset_degrees)
    for start, goal in zip(starts, goals):
        delta = goal - start
        goal_yaw = np.arctan2(delta[1], delta[0])
        magnitude = rng.uniform(minimum, maximum)
        sign = -1.0 if rng.integers(0, 2) == 0 else 1.0
        result.append(np.arctan2(
            np.sin(goal_yaw + sign * magnitude),
            np.cos(goal_yaw + sign * magnitude),
        ))
    return np.asarray(result, dtype=np.float32)


def benchmark(config: dict, *, robots: int, humanoids: int, steps: int, device: str) -> dict:
    scene = _resolve_scene(config["scene"])
    metadata = load_occupancy_map_metadata(resolve_repo_path(scene["scene_map"]))
    num_agents = humanoids + robots
    nav_config = _make_nav_config(
        metadata, max(robots, humanoids, 1), device, config, scene
    )
    nav_config.num_humanoids = humanoids
    nav_config.num_robots = robots
    nav_config.trajectory_recording_enabled = False
    task = NavigationTask(nav_config, num_agents)
    waypoint_ids = np.ones(num_agents, dtype=np.int64)
    view = _PolicyNavigationView(nav_config, task, waypoint_ids)

    vo_config = dict(config.get("vo", {}))
    vo_config.pop("device", None)
    policy = VOMultimodalPolicy(vo_config, device=device)
    policy.initialize(view)

    positions = task.starts_xy.copy()
    goals = task.goals_xy.copy()
    velocities = np.zeros_like(positions)
    robot_slice = slice(humanoids, humanoids + robots)
    robot_yaws = _robot_spawn_yaws(
        nav_config, positions[robot_slice], goals[robot_slice]
    )
    reached = np.zeros(robots, dtype=bool)
    collided = np.zeros(robots, dtype=bool)
    path_lengths = np.zeros(robots, dtype=np.float64)
    mode_counts = np.zeros(len(MODE_NAMES), dtype=np.int64)
    collision_pairs: set[tuple[int, int]] = set()
    collision_causes = {"static": 0, "pedestrian": 0, "robot": 0}
    collision_events: list[dict] = []
    detector = CollisionDetector(
        task.obstacle_map,
        nav_config.map_resolution,
        nav_config.collision_distance,
        nav_config.agent_radius,
        task.world_to_pixel,
        task.height,
        task.width,
    )
    dt = 1.0 / float(nav_config.update_hz)

    for step in range(int(steps)):
        previous_robot_xy = positions[robot_slice].copy()
        actions, modes = policy.act(
            positions=positions,
            velocities=velocities,
            robot_yaws=robot_yaws,
            goals=goals[robot_slice],
            nav_manager=view,
        )
        active = ~(reached | collided)
        normalized = actions.detach().cpu().numpy()
        linear = normalized[:, 0] * nav_config.rl_max_linear_velocity
        angular = normalized[:, 1] * nav_config.rl_max_angular_velocity
        linear[~active] = 0.0
        angular[~active] = 0.0
        robot_yaws = np.arctan2(
            np.sin(robot_yaws + angular * dt),
            np.cos(robot_yaws + angular * dt),
        )
        robot_velocity = np.stack(
            (linear * np.cos(robot_yaws), linear * np.sin(robot_yaws)), axis=1
        )
        velocities[robot_slice] = robot_velocity
        positions[robot_slice] += robot_velocity * dt
        path_lengths += np.linalg.norm(
            positions[robot_slice] - previous_robot_xy, axis=1
        )
        mode_counts += np.bincount(modes[active], minlength=len(MODE_NAMES))

        for agent_id in range(humanoids):
            _advance_waypoint(
                task, waypoint_ids, agent_id, positions[agent_id],
                nav_config.waypoint_tolerance,
            )
            target = task.paths_xy[agent_id][waypoint_ids[agent_id]]
            delta = target - positions[agent_id]
            distance = float(np.linalg.norm(delta))
            velocity = (
                delta / distance * min(nav_config.max_speed, distance / dt)
                if distance > 1.0e-6 else np.zeros(2, dtype=np.float32)
            )
            velocities[agent_id] = velocity
            positions[agent_id] += velocity * dt

        for robot_id in range(robots):
            if not active[robot_id]:
                continue
            agent_id = humanoids + robot_id
            _advance_waypoint(
                task, waypoint_ids, agent_id, positions[agent_id],
                nav_config.waypoint_tolerance,
            )
            if np.linalg.norm(positions[agent_id] - goals[agent_id]) <= nav_config.goal_tolerance:
                reached[robot_id] = True

        new_pairs = detector.detect(
            positions, num_agents, collision_pairs
        )
        for first, second in new_pairs:
            for agent_id in (first, second):
                robot_id = agent_id - humanoids
                if 0 <= robot_id < robots:
                    other = second if agent_id == first else first
                    if other < 0:
                        cause = "static"
                    elif other < humanoids:
                        cause = "pedestrian"
                    else:
                        cause = "robot"
                    collision_causes[cause] += 1
                    collision_events.append({
                        "step": step + 1,
                        "robot": int(robot_id),
                        "cause": cause,
                        "goal_distance_m": float(np.linalg.norm(
                            positions[agent_id] - goals[agent_id]
                        )),
                    })
                    collided[robot_id] = True
        if bool((reached | collided).all()):
            break

    goal_distance = np.linalg.norm(positions[robot_slice] - goals[robot_slice], axis=1)
    result = {
        "steps": step + 1,
        "robots": robots,
        "humanoids": humanoids,
        "successes": int(reached.sum()),
        "collisions": int(collided.sum()),
        "active": int((~(reached | collided)).sum()),
        "success_rate": float(reached.mean()),
        "mean_goal_distance_m": float(goal_distance.mean()),
        "mean_path_length_m": float(path_lengths.mean()),
        "mode_counts": {
            name: int(mode_counts[index]) for index, name in enumerate(MODE_NAMES)
        },
        "collision_causes": collision_causes,
        "collision_events": collision_events,
    }
    return result


def main() -> None:
    args = parse_args()
    config = load_config(cfg_path(args.config, PROJECT_ROOT))
    result = benchmark(
        config,
        robots=int(args.robots),
        humanoids=int(args.humanoids),
        steps=int(args.steps),
        device=str(args.device),
    )
    print(json.dumps(result, indent=2))
    if args.output:
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
