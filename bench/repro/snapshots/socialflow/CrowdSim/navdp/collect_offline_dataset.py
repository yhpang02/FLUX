"""Collect NavDP RGB-D supervision by rendering a camera on expert paths."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import json
import math
import os
from pathlib import Path
import random
import sys
import tempfile
import time
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from CrowdSim.flux.bench_sensor_profile import (
    CAMERA_PROFILE_ID, canonical_offline_camera_config,
)
from CrowdSim.navdp.offline_environment import (  # noqa: E402
    CameraRenderConfig,
    OfflineCameraEnvironment,
)
from CrowdSim.navdp.offline_path_planner import (  # noqa: E402
    ExpertPath,
    OfflineExpertPathPlanner,
    path_tangent_yaw,
    polyline_length,
    resample_polyline,
)
from CrowdSim.navdp.offline_static_people import sample_static_people  # noqa: E402
from CrowdSim.navdp.offline_static_people import sample_initial_people  # noqa: E402
from CrowdSim.navdp.offline_dynamic_people import sample_people_goals, generate_sfm_trajectories  # noqa: E402
from CrowdSim.utils.config_loader import cfg_path, load_config  # noqa: E402
from CrowdSim.utils.map_metadata import load_occupancy_map_metadata  # noqa: E402


def _dynamic_episode_is_valid(path, metrics, config):
    cfg = config.get("dynamic_people", {})
    if not bool(cfg.get("filter_invalid", False)):
        return True, ""
    xy = np.asarray(path.xy, dtype=np.float64)
    if len(xy) < 3:
        return False, "too_few_frames"
    dt = float(metrics.get("dt_s", 0.16))
    velocity = np.diff(xy, axis=0) / max(dt, 1e-6)
    speed = np.linalg.norm(velocity, axis=1)
    goal_distance = float(np.linalg.norm(xy[-1] - path.goal_xy))
    route_distance = max(float(path.arc_length_m), 1e-6)
    robot_travel = float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum())
    if robot_travel < float(cfg.get("minimum_robot_travel_m", 3.0)):
        return False, "short_robot_travel"
    progress = float(np.linalg.norm(xy[-1] - xy[0]) / route_distance)
    success = bool(metrics.get("robot_goal_reached", False)) or (
        goal_distance <= float(cfg.get("success_goal_tolerance_m", 1.0))
    ) or progress >= float(cfg.get("success_min_progress", 0.50))
    if bool(cfg.get("require_success", True)) and not success:
        return False, f"not_successful(goal_distance={goal_distance:.2f}, progress={progress:.2f})"
    window = max(2, int(round(float(cfg.get("stuck_window_s", 5.0)) / dt)))
    displacement = np.linalg.norm(xy[window:] - xy[:-window], axis=1) if len(xy) > window else np.array([])
    if len(displacement) and np.any(displacement < float(cfg.get("stuck_displacement_m", 0.10))):
        return False, "stuck_window"
    headings = np.unwrap(np.arctan2(velocity[:, 1], velocity[:, 0]))
    turns = np.diff(headings)
    angular_speed = np.abs(turns) / max(dt, 1e-6)
    if len(angular_speed):
        if float(angular_speed.max()) > float(cfg.get("max_angular_speed_rps", 3.0)):
            return False, "angular_speed"
        if float(np.percentile(angular_speed, 95)) > float(cfg.get("angular_speed_p95_rps", 2.0)):
            return False, "angular_speed_p95"
        if int(np.sum(turns[:-1] * turns[1:] < 0)) > int(cfg.get("max_heading_reversals", 60)):
            return False, "heading_reversals"
    return True, ""


@dataclass(frozen=True)
class PlannedPeopleLayout:
    """A reusable crowd layout and all route pairs planned within it."""

    layout_id: int
    static_people: list[Any]
    planner: OfflineExpertPathPlanner
    paths: list[ExpertPath]


def _save_static_plan_checkpoint(
    output_dir: Path, layout: PlannedPeopleLayout
) -> None:
    """Atomically persist every static route as soon as its layout is planned."""
    people_xy = np.stack([person.xy for person in layout.static_people])
    people_yaw = np.asarray(
        [person.yaw for person in layout.static_people], dtype=np.float32
    )
    people_radius = np.asarray(
        [person.radius_m for person in layout.static_people], dtype=np.float32
    )
    for path in layout.paths:
        checkpoint_path = (
            output_dir / f"planned_pair_{path.pair_id}_mode_{path.mode_id}.npz"
        )
        temporary_path = checkpoint_path.with_name(
            f".{checkpoint_path.stem}.tmp.npz"
        )
        np.savez_compressed(
            temporary_path,
            robot_xy=path.xy,
            robot_yaw=path.yaw,
            layout_id=np.asarray(layout.layout_id, dtype=np.int64),
            static_people_xy=people_xy,
            static_people_yaw=people_yaw,
            static_people_radius_m=people_radius,
        )
        os.replace(temporary_path, checkpoint_path)


def resolve_repo_path(path_like: str | Path) -> Path:
    """Resolve a project-relative path without importing Torch before Isaac."""
    path = Path(path_like).expanduser()
    if path.is_absolute():
        return path.resolve()
    return (PROJECT_ROOT / path).resolve()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Physics-free NavDP expert-path RGB-D collection.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--config", default="CrowdSim/config/collect/navdp_offline_camera.yaml"
    )
    parser.add_argument("--route-pairs", type=int, default=None)
    parser.add_argument(
        "--pair-id-offset", type=int, default=0,
        help="Start pair IDs at this offset when resuming a partial plan directory.",
    )
    parser.add_argument("--modes-per-pair", type=int, default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--camera-speed-mps", type=float, default=None)
    parser.add_argument("--dynamic-duration-s", type=float, default=None)
    parser.add_argument("--waypoint-spacing-m", type=float, default=None)
    parser.add_argument("--scene-map", default=None)
    parser.add_argument("--occupancy-resolution-m", type=float, default=None)
    parser.add_argument("--coarse-resolution-m", type=float, default=None)
    parser.add_argument("--minimum-route-length-m", type=float, default=None)
    parser.add_argument("--maximum-route-length-m", type=float, default=None)
    parser.add_argument(
        "--plan-only", action="store_true",
        help="Plan and render a 2-D preview without starting Isaac/RTX.",
    )
    return parser.parse_args()


def _resolve_scene(scene: str | dict[str, Any]) -> tuple[str, dict[str, Any]]:
    if isinstance(scene, dict):
        return "custom", scene
    name = str(scene)
    return name, load_config(PROJECT_ROOT / "CrowdSim/config/scenes" / f"{name}.yaml")


def collect(config: dict[str, Any], args: argparse.Namespace) -> list[Path]:
    scene_name, scene = _resolve_scene(config["scene"])
    scene = dict(scene)
    planner_cfg = dict(config["planner"])
    camera_cfg = canonical_offline_camera_config(config["camera"])
    if args.scene_map is not None:
        scene["scene_map"] = str(resolve_repo_path(args.scene_map))
    if args.occupancy_resolution_m is not None:
        planner_cfg["occupancy_resolution_m"] = float(
            args.occupancy_resolution_m
        )
    if args.coarse_resolution_m is not None:
        planner_cfg["coarse_resolution_m"] = float(args.coarse_resolution_m)
    if args.camera_speed_mps is not None:
        camera_cfg["speed_mps"] = float(args.camera_speed_mps)
    if args.waypoint_spacing_m is not None:
        planner_cfg["waypoint_spacing_m"] = float(args.waypoint_spacing_m)
    if args.minimum_route_length_m is not None:
        planner_cfg["minimum_route_length_m"] = float(
            args.minimum_route_length_m
        )
    if args.maximum_route_length_m is not None:
        planner_cfg["maximum_route_length_m"] = float(
            args.maximum_route_length_m
        )
    collection_cfg = config["collection"]
    static_people_cfg = dict(config.get("static_people", {}))
    dynamic_cfg = dict(config.get("dynamic_people", {}))
    if args.dynamic_duration_s is not None:
        dynamic_cfg["duration_s"] = float(args.dynamic_duration_s)
    dynamic_enabled = bool(dynamic_cfg.get("enabled", False))
    if dynamic_enabled:
        if dynamic_cfg.get("method", "sfm") not in {"sfm", "orca"}:
            raise ValueError("dynamic_people.method must be sfm or orca")
        generate_sfm_trajectories.solver = dynamic_cfg.get("method", "sfm")
        static_people_cfg.update(dynamic_cfg)
        if int(static_people_cfg.get("count", 5)) <= 0:
            raise ValueError("dynamic_people.count must be positive")
    dynamic_episodes = {}
    seed = int(args.seed if args.seed is not None else collection_cfg.get("seed", 42))
    route_pairs = int(
        args.route_pairs if args.route_pairs is not None
        else collection_cfg.get("route_pairs", 20)
    )
    modes_per_pair = int(
        args.modes_per_pair if args.modes_per_pair is not None
        else planner_cfg.get("modes_per_pair", 5)
    )
    if route_pairs <= 0 or modes_per_pair <= 0:
        raise ValueError("route_pairs and modes_per_pair must be positive")
    camera_speed_mps = float(camera_cfg.get("speed_mps", 1.0))
    waypoint_spacing_m = float(planner_cfg.get("waypoint_spacing_m", 0.16))
    planning_waypoint_spacing_m = float(
        planner_cfg.get("planning_waypoint_spacing_m", 0.16)
    )
    if (
        camera_speed_mps <= 0.0
        or waypoint_spacing_m <= 0.0
        or planning_waypoint_spacing_m <= 0.0
    ):
        raise ValueError("camera speed and waypoint spacing must be positive")
    source_hz = camera_speed_mps / waypoint_spacing_m
    if not np.isclose(source_hz, 6.25, rtol=0.0, atol=1.0e-6):
        raise ValueError(
            "offline collection must preserve the 6.25 Hz action clock: "
            f"speed/spacing={camera_speed_mps}/{waypoint_spacing_m}={source_hz}"
        )
    output_dir = Path(
        args.output_dir or collection_cfg.get(
            "output_dir", "output/navdp_offline_dataset"
        )
    ).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    map_meta = load_occupancy_map_metadata(resolve_repo_path(scene["scene_map"]))
    configured_resolution = float(
        planner_cfg.get("occupancy_resolution_m", map_meta.resolution)
    )
    if abs(configured_resolution - float(map_meta.resolution)) > 1.0e-6:
        raise ValueError(
            "planner.occupancy_resolution_m does not match scene map metadata: "
            f"{configured_resolution} vs {map_meta.resolution}"
        )
    people_enabled = bool(static_people_cfg.get("enabled", False))
    pairs_per_layout = (
        max(1, int(static_people_cfg.get("route_pairs_per_layout", 5)))
        if people_enabled else route_pairs
    )
    layouts: list[PlannedPeopleLayout] = []
    completed_pairs = 0
    planned_pairs_total = int(args.pair_id_offset)
    layout_attempts = 0
    while completed_pairs < route_pairs:
        layout_attempts += 1
        if layout_attempts > max(100, route_pairs * 20):
            raise RuntimeError(
                f"could not collect {route_pairs} valid episodes after "
                f"{layout_attempts - 1} layouts; accepted={completed_pairs}"
            )
        layout_id = len(layouts)
        # Use the first global pair ID as the stable layout identity and RNG
        # offset. A resumed invocation starts with an empty in-memory layout
        # list, so the local list index would otherwise repeat earlier crowd
        # layouts and routes.
        stable_layout_id = (
            planned_pairs_total
            if args.plan_only and not dynamic_enabled
            else layout_id
        )
        layout_pairs = min(pairs_per_layout, route_pairs - completed_pairs)
        static_people = []
        if people_enabled and not dynamic_enabled:
            static_people = sample_static_people(
                map_meta,
                count=int(static_people_cfg.get("count", 8)),
                radius_m=float(static_people_cfg.get("body_radius_m", 0.35)),
                minimum_spacing_m=float(
                    static_people_cfg.get("minimum_spacing_m", 2.0)
                ),
                minimum_static_clearance_m=float(
                    static_people_cfg.get("minimum_static_clearance_m", 0.35)
                ),
                seed=seed + 73_001 + stable_layout_id,
            )
        canonical_planner_cfg = {
            **planner_cfg,
            "waypoint_spacing_m": planning_waypoint_spacing_m,
        }
        planner = _make_planner(
            map_meta, canonical_planner_cfg,
            seed=seed + 10_007 * stable_layout_id,
            static_people=static_people,
        )
        plan_started = time.perf_counter()
        canonical_paths = _plan_route_set(
            planner, layout_pairs, modes_per_pair,
            pair_id_offset=planned_pairs_total,
            heading_alignment=planner_cfg.get("heading_alignment"),
        )
        global_plan_seconds = time.perf_counter() - plan_started
        layout_paths = [
            resample_expert_path(path, waypoint_spacing_m, planner)
            for path in canonical_paths
        ]
        if dynamic_enabled:
            people_planner = _make_planner(map_meta, {
                **canonical_planner_cfg,
                "robot_radius_m": float(static_people_cfg.get("body_radius_m", 0.35)) + 0.10,
                "minimum_route_length_m": 2.0,
                "maximum_route_length_m": 35.0,
                "maximum_turn_radians": 1.2,
            }, seed=seed + layout_id, static_people=[])
            joint_paths = []
            for route in layout_paths:
                route_started = time.perf_counter()
                route_seed = seed + 1009 * (route.pair_id + 1) + 97 * route.mode_id
                people_count = int(dynamic_cfg.get("count", 3))
                if people_count <= 0:
                    raise ValueError("dynamic_people.count must be positive")
                # The original route endpoint may be farther away than the robot
                # can travel during this episode.  Sampling around that endpoint
                # produced people layouts outside the rendered route corridor in
                # Hospital.  Restrict references to the route prefix that can
                # actually be visited at the configured episode clock.
                duration_s = float(dynamic_cfg.get("duration_s", 10.0))
                executable_frames = max(1, int(np.ceil(duration_s * source_hz)))
                executable_route = route.xy[:executable_frames]
                spawn_start = min(
                    len(executable_route) - 1,
                    int(len(executable_route) * float(
                        dynamic_cfg.get("spawn_route_start_fraction", 0.20)
                    )),
                )
                spawn_end = max(spawn_start + 1, int(len(executable_route) * float(
                    dynamic_cfg.get("spawn_route_end_fraction", 0.80)
                )))
                reference_points = executable_route[spawn_start:spawn_end]
                spawn_started = time.perf_counter()
                try:
                    people = sample_initial_people(
                        map_meta, count=people_count,
                        radius_m=float(static_people_cfg.get("body_radius_m", 0.35)),
                        minimum_spacing_m=float(static_people_cfg.get("minimum_spacing_m", 1.2)),
                        minimum_static_clearance_m=float(static_people_cfg.get("minimum_static_clearance_m", 0.35)),
                        seed=route_seed, reference_xy=reference_points,
                        maximum_reference_distance_m=float(dynamic_cfg.get("spawn_distance_to_route_m", 3.0)),
                        excluded_xy=route.xy[0],
                        exclusion_radius_m=planner.robot_radius_m + float(static_people_cfg.get("body_radius_m", 0.35)) + 0.3,
                    )
                except (RuntimeError, ValueError) as exc:
                    print(f"[NavDP Dynamic] resample pair={route.pair_id} spawn_failure={exc}", flush=True)
                    continue
                spawn_seconds = time.perf_counter() - spawn_started
                oncoming_count = int(round(
                    people_count * float(dynamic_cfg.get("oncoming_fraction", 0.67))
                ))
                if people_count > 1:
                    oncoming_count = min(people_count - 1, max(1, oncoming_count))
                early_count = max(2, int(np.ceil(len(executable_route) * 0.20)))
                early_route = executable_route[:early_count]
                goal_references = []
                interaction_roles = []
                for person_index, person in enumerate(people):
                    if person_index < oncoming_count:
                        goal_references.append(early_route)
                        interaction_roles.append("oncoming")
                        continue
                    nearest = int(np.argmin(np.linalg.norm(
                        executable_route - person.xy[None], axis=1
                    )))
                    lo = max(0, nearest - 2)
                    hi = min(len(executable_route) - 1, nearest + 2)
                    tangent = executable_route[hi] - executable_route[lo]
                    tangent /= max(np.linalg.norm(tangent), 1e-8)
                    normal = np.asarray([-tangent[1], tangent[0]])
                    side = np.sign(np.dot(person.xy - executable_route[nearest], normal))
                    if side == 0:
                        side = 1.0 if person_index % 2 == 0 else -1.0
                    crossing_goal = executable_route[nearest] - side * float(
                        dynamic_cfg.get("crossing_offset_m", 3.0)
                    ) * normal
                    goal_references.append(crossing_goal[None])
                    interaction_roles.append("crossing")
                goal_started = time.perf_counter()
                try:
                    guide_routes = sample_people_goals(
                        people, people_planner, seed=route_seed + 1,
                        maximum_attempts=int(dynamic_cfg.get("goal_sampling_attempts", 300)),
                        minimum_goal_distance_m=float(dynamic_cfg.get("goal_min_distance_m", 3.0)),
                        maximum_goal_distance_m=float(dynamic_cfg.get("goal_max_distance_m", 15.0)),
                        minimum_route_length_m=float(
                            dynamic_cfg.get("goal_min_route_length_m", 0.0)
                        ),
                        minimum_bearing_separation_rad=float(
                            dynamic_cfg.get("minimum_goal_bearing_separation_rad", 0.0)
                        ),
                        goal_reference_xy=goal_references,
                        maximum_goal_reference_distance_m=float(
                            dynamic_cfg.get("goal_reference_distance_m", 3.0)
                        ),
                    )
                except (RuntimeError, ValueError) as exc:
                    print(f"[NavDP Dynamic] resample pair={route.pair_id} goal_failure={exc}", flush=True)
                    continue
                goal_seconds = time.perf_counter() - goal_started
                speed_rng = np.random.default_rng(route_seed + 701)
                speed_min, speed_max = dynamic_cfg.get("speed_range_mps", [0.75, 1.10])
                people_speed_values = speed_rng.uniform(
                    float(speed_min), float(speed_max), size=people_count
                ).astype(np.float64)
                rollout_started = time.perf_counter()
                try:
                    joint, trajectories, metrics = generate_sfm_trajectories(
                        route, people, guide_routes, planner,
                        duration_s=duration_s, dt=1.0 / source_hz,
                        robot_speed_mps=camera_speed_mps,
                        people_speed_mps=float(dynamic_cfg.get("speed_mps", 0.9)),
                        people_speed_values_mps=people_speed_values,
                        substeps=int(dynamic_cfg.get("substeps", 4)),
                        robot_max_angular_speed_rps=float(
                            dynamic_cfg.get("robot_max_angular_speed_rps", 1.0)
                        ),
                        robot_kinematics_before_orca=bool(
                            dynamic_cfg.get("robot_kinematics_before_orca", True)
                        ),
                        robot_route_lookahead_m=float(
                            dynamic_cfg.get("robot_route_lookahead_m", 0.8)
                        ),
                        people_route_lookahead_m=float(
                            dynamic_cfg.get("people_route_lookahead_m", 0.45)
                        ),
                        people_reverse_at_goal=bool(
                            dynamic_cfg.get("people_reverse_at_goal", True)
                        ),
                        robot_smoothing_iterations=int(dynamic_cfg.get("robot_smoothing_iterations", 24)),
                        robot_smoothing_weight=float(dynamic_cfg.get("robot_smoothing_weight", 0.40)),
                        robot_smoothing_max_deviation_m=float(
                            dynamic_cfg.get("robot_smoothing_max_deviation_m", 0.30)
                        ),
                    )
                except (RuntimeError, ValueError) as exc:
                    print(f"[NavDP Dynamic] resample pair={route.pair_id} rollout_failure={exc}", flush=True)
                    continue
                rollout_seconds = time.perf_counter() - rollout_started
                valid, reason = _dynamic_episode_is_valid(joint, metrics, config)
                if not valid:
                    print(f"[NavDP Dynamic] filtered pair={joint.pair_id} reason={reason}", flush=True)
                    continue
                joint_paths.append(joint)
                metrics["interaction_roles"] = interaction_roles
                metrics["people_speed_mps"] = people_speed_values.tolist()
                metrics["timing_s"] = {
                    "global_plan": global_plan_seconds,
                    "route_total": time.perf_counter() - route_started,
                    "spawn_people": spawn_seconds,
                    "sample_people_goals": goal_seconds,
                    "rollout": rollout_seconds,
                }
                dynamic_episodes[(joint.pair_id, joint.mode_id)] = (trajectories, metrics)
                if not static_people:
                    static_people = people
                np.savez_compressed(output_dir / f"dynamic_pair_{joint.pair_id}_mode_{joint.mode_id}.npz",
                    robot_xy=joint.xy, robot_yaw=joint.yaw, time_s=trajectories[0].time_s,
                    people_xy=np.stack([p.xy for p in trajectories], axis=1),
                    people_velocity_xy=np.stack([p.velocity_xy for p in trajectories], axis=1),
                    people_yaw=np.stack([p.yaw for p in trajectories], axis=1),
                    people_radius_m=np.asarray([p.radius_m for p in trajectories]),
                    robot_radius_m=planner.robot_radius_m)
                (output_dir / f"dynamic_pair_{joint.pair_id}_mode_{joint.mode_id}.json").write_text(json.dumps(metrics, indent=2))
                print(f"[NavDP Dynamic] pair={joint.pair_id} {metrics}", flush=True)
            layout_paths = joint_paths
        accepted_layout_pairs = len(layout_paths) if dynamic_enabled else layout_pairs
        layout = PlannedPeopleLayout(
            layout_id=stable_layout_id,
            static_people=static_people,
            planner=planner,
            paths=layout_paths,
        )
        layouts.append(layout)
        if args.plan_only and not dynamic_enabled:
            _save_static_plan_checkpoint(output_dir, layout)
        completed_pairs += accepted_layout_pairs
        planned_pairs_total += layout_pairs
        print(
            f"[NavDP Offline] layout={layout_id + 1} "
            f"pairs={completed_pairs}/{route_pairs} "
            f"routes={completed_pairs * modes_per_pair}",
            flush=True,
        )
    paths = [path for layout in layouts for path in layout.paths]
    planner = layouts[0].planner
    preview_path = output_dir / "expert_paths_preview.png"
    draw_path_preview(
        map_meta.image_path, planner, layouts[0].paths, preview_path,
        static_people=layouts[0].static_people,
    )
    print(
        f"[NavDP Offline] planned {len(paths)} paths from {route_pairs} pairs; "
        f"preview={preview_path}"
    )
    if args.plan_only:
        manifest_path = output_dir / "expert_paths_manifest.json"
        plan_manifest = _path_manifest(layouts, seed)
        plan_manifest.update({
            "scene": scene_name,
            "scene_usd": str(scene_usd) if "scene_usd" in locals() else str(config.get("scene_usd", scene.get("scene_usd", ""))),
            "scene_map": str(map_meta.image_path),
            "camera": camera_cfg,
            "dynamic_people": dynamic_cfg,
            "camera_speed_mps": camera_speed_mps,
            "waypoint_spacing_m": waypoint_spacing_m,
            "planning_waypoint_spacing_m": planning_waypoint_spacing_m,
            "source_hz": source_hz,
        })
        manifest_path.write_text(
            json.dumps(plan_manifest, indent=2),
            encoding="utf-8",
        )
        print(f"[NavDP Offline] plan-only manifest={manifest_path}")
        return [manifest_path, preview_path]

    render_config = CameraRenderConfig(
        width=int(camera_cfg.get("width", 640)),
        height=int(camera_cfg.get("height", 360)),
        output_size=int(camera_cfg.get("output_size", 224)),
        horizontal_fov_degrees=float(camera_cfg.get("horizontal_fov_degrees", 69.0)),
        depth_max_range_m=float(camera_cfg.get("depth_max_range_m", 5.0)),
        render_subframes=int(camera_cfg.get("render_subframes", 2)),
        device=str(camera_cfg.get("device", "cuda:0")),
        headless=bool(camera_cfg.get("headless", True)),
    )
    rng = random.Random(seed + 1_000_003)
    height_range = camera_cfg.get("height_range_m", [0.6, 0.6])
    pitch_range = camera_cfg.get("pitch_range_degrees", [0.0, 0.0])
    scene_usd = resolve_repo_path(
        config.get("scene_usd", scene["scene_usd"])
    )
    shard_routes = max(1, int(collection_cfg.get("routes_per_shard", 50)))
    rendered_episodes: list[dict[str, Any]] = []
    output_paths: list[Path] = []
    shard_id = 0

    environment = OfflineCameraEnvironment(
        scene_usd=scene_usd,
        scene_prim_path=str(scene.get("prim_path", "/World/Scene")),
        scene_z_offset=float(scene.get("z_offset", 0.0)),
        remove_prims=list(scene.get("remove_prims", [])),
        scene_objects=dict(scene.get("objects", {})),
        use_usd_scene=bool(config.get("use_usd_scene", False)),
        config=render_config,
        static_people=layouts[0].static_people,
        static_people_config={
            **static_people_cfg,
            "model_dir": str(resolve_repo_path(
                static_people_cfg.get("model_dir", "data/smpl")
            )),
            "texture_dir": str(resolve_repo_path(
                static_people_cfg.get("texture_dir", "data/smpl")
            )),
        },
    )
    with environment:
        # IsaacLab requires SimulationApp to exist before importing Torch.
        # offline_dataset imports Torch, so keep it behind environment.open().
        import torch

        from CrowdSim.navdp.offline_dataset import rendered_path_episode

        rendered_index = 0
        for layout in layouts:
            environment.set_static_people(layout.static_people)
            for path in layout.paths:
                trajectories, dynamic_metrics = dynamic_episodes.get((path.pair_id, path.mode_id), (None, None))
                rendered_index += 1
                camera_height = rng.uniform(float(height_range[0]), float(height_range[1]))
                camera_pitch = rng.uniform(float(pitch_range[0]), float(pitch_range[1]))
                rgb, depth = environment.render_path(
                    path,
                    camera_height_m=camera_height,
                    camera_pitch_degrees=camera_pitch,
                    people_trajectories=trajectories,
                )
                episode = rendered_path_episode(
                    path, rgb, depth,
                    camera_height_m=camera_height,
                    camera_pitch_degrees=camera_pitch,
                    horizontal_fov_degrees=render_config.horizontal_fov_degrees,
                    camera_profile_id=CAMERA_PROFILE_ID,
                    people_trajectories=trajectories,
                    people_animation=environment.last_people_animation,
                )
                episode["layout_id"] = int(layout.layout_id)
                episode["static_people_xy"] = torch.as_tensor(
                    np.stack([person.xy for person in layout.static_people]),
                    dtype=torch.float32,
                ) if layout.static_people else torch.empty((0, 2), dtype=torch.float32)
                episode["static_people_radius_m"] = float(
                    static_people_cfg.get("body_radius_m", 0.35)
                )
                if trajectories is not None:
                    episode.pop("static_people_xy")
                    episode.pop("static_people_radius_m")
                    episode["dynamic_metrics"] = dynamic_metrics
                    episode["robot_radius_m"] = planner.robot_radius_m
                rendered_episodes.append(episode)
                print(
                    f"[NavDP Offline] render {rendered_index}/{len(paths)} "
                    f"layout={layout.layout_id} mode={path.mode_id} "
                    f"frames={len(path.xy)} length={path.arc_length_m:.2f}m "
                    f"clearance={path.minimum_clearance_m:.2f}m"
                )
                if len(rendered_episodes) >= shard_routes:
                    output_paths.append(_flush_shard(
                        rendered_episodes, output_dir, shard_id,
                        scene_name=scene_name, scene_usd=scene_usd,
                        scene_map=map_meta.image_path, seed=seed,
                        planner=planner, render_config=render_config,
                        camera_speed_mps=camera_speed_mps,
                        waypoint_spacing_m=waypoint_spacing_m,
                    ))
                    shard_id += 1
                    rendered_episodes = []
        # SimulationApp.close() used by the context manager may terminate the
        # standalone process.  Flush a partial final shard while Isaac is
        # still alive, before leaving the context.
        if rendered_episodes:
            output_paths.append(_flush_shard(
                rendered_episodes, output_dir, shard_id,
                scene_name=scene_name, scene_usd=scene_usd,
                scene_map=map_meta.image_path, seed=seed,
                planner=planner, render_config=render_config,
                camera_speed_mps=camera_speed_mps,
                waypoint_spacing_m=waypoint_spacing_m,
            ))
            rendered_episodes = []

        # SimulationApp.close() may terminate the standalone interpreter while
        # leaving the context manager.  Persist the run manifest beforehand so
        # completed shards are always discoverable.
        run_manifest = {
            **_path_manifest(layouts, seed),
            "scene": scene_name,
            "shards": [str(path) for path in output_paths],
            "preview": str(preview_path),
        }
        manifest_path = output_dir / "manifest.json"
        manifest_path.write_text(json.dumps(run_manifest, indent=2), encoding="utf-8")
        print(
            f"[NavDP Offline] complete routes={len(paths)} shards={len(output_paths)} "
            f"manifest={manifest_path}"
        )

    return [*output_paths, manifest_path, preview_path]


def _make_planner(
    map_meta: Any,
    planner_cfg: dict[str, Any],
    *,
    seed: int,
    static_people: list[Any],
) -> OfflineExpertPathPlanner:
    circular_obstacles = tuple(
        (float(person.xy[0]), float(person.xy[1]), float(person.radius_m))
        for person in static_people
    )
    return OfflineExpertPathPlanner(
        map_meta,
        seed=seed,
        robot_radius_m=float(planner_cfg.get("robot_radius_m", 0.25)),
        coarse_resolution_m=float(planner_cfg.get("coarse_resolution_m", 0.20)),
        waypoint_spacing_m=float(planner_cfg.get("waypoint_spacing_m", 0.16)),
        minimum_route_length_m=float(planner_cfg.get("minimum_route_length_m", 5.0)),
        maximum_route_length_m=float(planner_cfg.get("maximum_route_length_m", 12.0)),
        preferred_clearance_max_m=(
            None if planner_cfg.get("preferred_clearance_max_m") is None
            else float(planner_cfg["preferred_clearance_max_m"])
        ),
        lateral_offsets_m=tuple(planner_cfg.get(
            "lateral_offsets_m", [0.0, 1.5, -1.5, 3.0, -3.0]
        )),
        via_fractions=tuple(planner_cfg.get("via_fractions", [0.35, 0.5, 0.65])),
        refinement_radius_m=float(planner_cfg.get("refinement_radius_m", 0.30)),
        refinement_deviation_weight=float(
            planner_cfg.get("refinement_deviation_weight", 0.8)
        ),
        spline_smoothing=float(planner_cfg.get("spline_smoothing", 0.04)),
        minimum_mode_separation_m=float(
            planner_cfg.get("minimum_mode_separation_m", 0.35)
        ),
        yaw_endpoint_lookahead_points=int(
            planner_cfg.get("yaw_endpoint_lookahead_points", 3)
        ),
        global_smoothing_iterations=int(
            planner_cfg.get("global_smoothing_iterations", 160)
        ),
        global_smoothing_step=float(planner_cfg.get("global_smoothing_step", 0.22)),
        global_reference_weight=float(
            planner_cfg.get("global_reference_weight", 0.025)
        ),
        obstacle_influence_m=float(planner_cfg.get("obstacle_influence_m", 0.80)),
        maximum_turn_radians=float(planner_cfg.get("maximum_turn_radians", 0.40)),
        circular_obstacles=circular_obstacles,
    )


def _plan_route_set(
    planner: OfflineExpertPathPlanner,
    route_pairs: int,
    modes_per_pair: int,
    *,
    pair_id_offset: int = 0,
    heading_alignment: dict[str, Any] | None = None,
) -> list[ExpertPath]:
    paths: list[ExpertPath] = []
    completed_pairs = 0
    attempts = 0
    maximum_attempts = max(100, route_pairs * 30)
    while completed_pairs < route_pairs and attempts < maximum_attempts:
        attempts += 1
        start, goal = planner.sample_start_goal()
        modes = planner.plan_modes(start, goal, modes=modes_per_pair)
        if len(modes) >= modes_per_pair and heading_alignment and bool(
            heading_alignment.get("enabled", False)
        ):
            offsets = tuple(float(value) for value in heading_alignment.get(
                "offsets_degrees", [-180, -150, -120, -90, 90, 120, 150, 180]
            ))
            if not offsets:
                raise ValueError("heading_alignment.offsets_degrees cannot be empty")
            offset = offsets[(pair_id_offset + completed_pairs) % len(offsets)]
            goal_bearing = math.atan2(
                float(goal[1] - start[1]), float(goal[0] - start[0])
            )
            aligned = []
            for mode in modes:
                xy = planner.align_initial_heading(
                    mode.xy,
                    goal_bearing + math.radians(offset),
                    join_distances_m=tuple(float(value) for value in heading_alignment.get(
                        "join_distances_m", [2.0, 3.0, 4.0, 5.0]
                    )),
                    control_lengths_m=tuple(float(value) for value in heading_alignment.get(
                        "control_lengths_m", [0.6, 1.0, 1.4, 1.8, 2.2]
                    )),
                )
                if xy is None:
                    aligned = []
                    break
                yaw = path_tangent_yaw(
                    xy,
                    endpoint_lookahead_points=planner.yaw_endpoint_lookahead_points,
                )
                aligned.append(replace(
                    mode,
                    xy=xy,
                    yaw=yaw.astype(np.float32),
                    arc_length_m=float(polyline_length(xy)),
                    minimum_clearance_m=float(planner._sample_esdf(xy).min()),
                    initial_heading_offset_degrees=offset,
                ))
            modes = aligned
        if len(modes) < modes_per_pair:
            if attempts % 25 == 0:
                print(
                    f"[NavDP Offline] planning pairs={completed_pairs}/{route_pairs} "
                    f"attempts={attempts}",
                    flush=True,
                )
            continue
        paths.extend(
            replace(mode, pair_id=pair_id_offset + completed_pairs)
            for mode in modes
        )
        completed_pairs += 1
        if completed_pairs == 1 or completed_pairs % 10 == 0:
            print(
                f"[NavDP Offline] planning pairs={completed_pairs}/{route_pairs} "
                f"routes={len(paths)} attempts={attempts}",
                flush=True,
            )
    if completed_pairs < route_pairs:
        raise RuntimeError(
            f"planned only {completed_pairs}/{route_pairs} complete multimodal pairs "
            f"after {attempts} attempts"
        )
    return paths


def resample_expert_path(
    path: ExpertPath,
    spacing_m: float,
    planner: OfflineExpertPathPlanner,
) -> ExpertPath:
    """Resample canonical path geometry for a speed-specific action clock."""
    sampled_xy = resample_polyline(path.xy, float(spacing_m))
    yaw = path_tangent_yaw(
        sampled_xy,
        endpoint_lookahead_points=planner.yaw_endpoint_lookahead_points,
    )
    clearance = planner._sample_esdf(sampled_xy)
    return replace(
        path,
        xy=sampled_xy.astype(np.float32),
        yaw=yaw.astype(np.float32),
        arc_length_m=float(polyline_length(sampled_xy)),
        minimum_clearance_m=float(clearance.min()),
    )


def _flush_shard(
    episodes: list[dict[str, Any]],
    output_dir: Path,
    shard_id: int,
    *,
    scene_name: str,
    scene_usd: Path,
    scene_map: Path,
    seed: int,
    planner: OfflineExpertPathPlanner,
    render_config: CameraRenderConfig,
    camera_speed_mps: float,
    waypoint_spacing_m: float,
) -> Path:
    source_hz = float(camera_speed_mps / waypoint_spacing_m)
    raw = {
        "meta": {
            "schema": "crowdsim_navdp_raw_camera_v1",
            "source": "physics_free_offline_camera",
            "source_hz": source_hz,
            "history_stride": 2,
            "trajectory_stride": 1,
            "camera_speed_mps": float(camera_speed_mps),
            "frame_spacing_m": float(waypoint_spacing_m),
            "planning_waypoint_spacing_m": float(planner.waypoint_spacing_m),
            "nominal_horizon_m": float(camera_speed_mps * 24 * 0.16),
            "depth_max_range_m": float(render_config.depth_max_range_m),
            "camera_mount_pos": [0.0, 0.0, 0.0],
            "camera_convention": "ros",
            "motion_sampling": "fixed_time_variable_speed" if any("people_xy" in ep for ep in episodes) else "constant_arc_length",
            "scene_name": str(scene_name),
            "scene_usd": str(scene_usd),
            "scene_map": str(scene_map),
            "seed": int(seed),
        },
        "episodes": list(episodes),
    }
    output_path = output_dir / f"navdp_raw_offline_{shard_id:06d}.pt"
    atomic_torch_save(raw, output_path)
    print(
        f"[NavDP Offline] shard={output_path} routes={len(episodes)} "
        f"size={output_path.stat().st_size / 1e9:.2f}GB"
    )
    return output_path


def atomic_torch_save(payload: Any, output_path: Path) -> None:
    import torch

    output_path.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output_path.name}.", suffix=".tmp", dir=output_path.parent
    )
    os.close(file_descriptor)
    temporary_path = Path(temporary_name)
    try:
        torch.save(payload, temporary_path)
        os.replace(temporary_path, output_path)
    finally:
        temporary_path.unlink(missing_ok=True)


def draw_path_preview(
    map_path: Path,
    planner: OfflineExpertPathPlanner,
    paths: list[ExpertPath],
    output_path: Path,
    *,
    static_people: list[Any] | None = None,
) -> None:
    # Keep the preview image in the same mirrored-X convention as the
    # planner's occupancy mask and world_to_pixel conversion.
    raw_image = np.asarray(Image.open(map_path).convert("RGB"))
    image = Image.fromarray(np.fliplr(raw_image).copy())
    draw = ImageDraw.Draw(image, "RGBA")
    for person in static_people or []:
        pixel = planner.world_to_pixel(person.xy)
        x, y = int(pixel[1]), int(pixel[0])
        radius = max(2, int(round(person.radius_m / planner.resolution)))
        draw.ellipse(
            (x - radius, y - radius, x + radius, y + radius),
            fill=(90, 90, 100, 210), outline=(255, 255, 255, 230), width=1,
        )
    palette = (
        (40, 190, 255, 210), (80, 225, 120, 210), (245, 175, 45, 210),
        (225, 80, 190, 210), (150, 105, 245, 210),
    )
    for path in paths:
        pixels = [planner.world_to_pixel(point) for point in path.xy]
        xy_pixels = [(int(pixel[1]), int(pixel[0])) for pixel in pixels]
        color = palette[path.mode_id % len(palette)]
        if len(xy_pixels) > 1:
            draw.line(xy_pixels, fill=color, width=2)
        for point, fill in ((xy_pixels[0], (30, 220, 80, 240)),
                            (xy_pixels[-1], (240, 60, 60, 240))):
            draw.ellipse((point[0] - 3, point[1] - 3, point[0] + 3, point[1] + 3), fill=fill)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)


def _path_manifest(
    layouts: list[PlannedPeopleLayout], seed: int,
) -> dict[str, Any]:
    paths = [path for layout in layouts for path in layout.paths]
    return {
        "seed": int(seed),
        "static_people_layouts": [
            {
                "layout_id": layout.layout_id,
                "pair_ids": sorted({path.pair_id for path in layout.paths}),
                "people": [
                    {
                        "xy": person.xy.tolist(),
                        "yaw": float(person.yaw),
                        "radius_m": float(person.radius_m),
                    }
                    for person in layout.static_people
                ],
            }
            for layout in layouts
        ],
        "paths": [
            {
                "mode_id": path.mode_id,
                "pair_id": path.pair_id,
                "frames": len(path.xy),
                "arc_length_m": path.arc_length_m,
                "minimum_clearance_m": path.minimum_clearance_m,
                "used_cubic_spline": path.used_cubic_spline,
                "start_xy": path.start_xy.tolist(),
                "goal_xy": path.goal_xy.tolist(),
                "rendered_endpoint_xy": path.xy[-1].tolist(),
            }
            for path in paths
        ],
    }


def main() -> None:
    args = parse_args()
    config = load_config(cfg_path(args.config, PROJECT_ROOT))
    collect(config, args)


if __name__ == "__main__":
    main()
