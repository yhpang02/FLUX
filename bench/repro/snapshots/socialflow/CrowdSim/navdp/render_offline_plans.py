"""Render plan-only NPZ files without rerunning A* planning."""
from pathlib import Path
import argparse, json, sys
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
from CrowdSim.flux.bench_sensor_profile import (
    CAMERA_PROFILE_ID, canonical_offline_camera_config, CAMERA_PITCH_DEGREES, CAMERA_WORLD_HEIGHT_M,
)
from CrowdSim.navdp.offline_dynamic_people import DynamicPersonTrajectory
from CrowdSim.navdp.offline_static_people import StaticPerson
from CrowdSim.navdp.offline_environment import CameraRenderConfig, OfflineCameraEnvironment
from CrowdSim.navdp.offline_path_planner import ExpertPath
from CrowdSim.navdp.offline_dataset import rendered_path_episode
from CrowdSim.utils.config_loader import load_config, cfg_path
from CrowdSim.utils.map_metadata import load_occupancy_map_metadata


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan-dir", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    plan_dir = Path(args.plan_dir).resolve()
    manifest = json.loads((plan_dir / "expert_paths_manifest.json").read_text())
    config = load_config(cfg_path(args.config, PROJECT_ROOT))
    scene = config.get("scene", {}) if isinstance(config.get("scene"), dict) else {}
    camera = canonical_offline_camera_config(manifest["camera"])
    render_config = CameraRenderConfig(
        width=int(camera.get("width", 640)), height=int(camera.get("height", 360)),
        output_size=int(camera.get("output_size", 224)),
        horizontal_fov_degrees=float(camera.get("horizontal_fov_degrees", 69.0)),
        depth_max_range_m=float(camera.get("depth_max_range_m", 5.0)),
        render_subframes=int(camera.get("render_subframes", 2)),
        device=str(camera.get("device", "cuda:0")), headless=True,
    )
    meta = load_occupancy_map_metadata(manifest["scene_map"])
    static_cfg = dict(config.get("static_people", {}))
    dynamic_cfg = dict(config.get("dynamic_people", {}))
    dynamic_enabled = bool(dynamic_cfg.get("enabled", False))
    if dynamic_enabled:
        # Dynamic animation lives under dynamic_people in collection configs.
        # Merge it only for dynamic rendering; otherwise count and animation
        # would overwrite the static layout configuration.
        static_cfg.update(dynamic_cfg)
    static_cfg["model_dir"] = str(PROJECT_ROOT / static_cfg.get("model_dir", "data/smpl"))
    static_cfg["texture_dir"] = str(PROJECT_ROOT / static_cfg.get("texture_dir", "data/smpl"))
    scene_usd = Path(manifest["scene_usd"])
    out = Path(args.output_dir).resolve(); out.mkdir(parents=True, exist_ok=True)
    episode_dir = out / "episodes"
    episode_dir.mkdir(parents=True, exist_ok=True)
    static_layouts_by_pair = {}
    for layout in manifest.get("static_people_layouts", []):
        people = [
            StaticPerson(
                np.asarray(person["xy"], dtype=np.float32),
                float(person["yaw"]),
                float(person["radius_m"]),
            )
            for person in layout.get("people", [])
        ]
        for pair_id in layout.get("pair_ids", []):
            static_layouts_by_pair[int(pair_id)] = people
    people_count = int(static_cfg.get("count", 3))
    if not dynamic_enabled and static_layouts_by_pair:
        people_count = max(len(people) for people in static_layouts_by_pair.values())
    if people_count <= 0:
        raise ValueError("render people count must be positive")
    initial_people = [
        StaticPerson(
            np.asarray([0.0, 0.0], dtype=np.float32), 0.0, 0.35
        )
        for _ in range(people_count)
    ]
    with OfflineCameraEnvironment(
        scene_usd=scene_usd, scene_prim_path="/World/Scene", scene_z_offset=0.0,
        remove_prims=[], scene_objects={}, use_usd_scene=True,
        config=render_config, static_people=initial_people, static_people_config=static_cfg,
    ) as environment:
        import torch
        completed_files = []
        total_plans = len(manifest["paths"])
        for plan_index, plan in enumerate(manifest["paths"], start=1):
            pair_id, mode_id = int(plan["pair_id"]), int(plan["mode_id"])
            episode_path = episode_dir / f"episode_{pair_id:06d}_mode_{mode_id}.pt"
            if episode_path.exists():
                cached = torch.load(episode_path, map_location="cpu", weights_only=False)
                cached_episode = cached["episode"] if isinstance(cached, dict) and "episode" in cached else cached
                metrics_path = plan_dir / f"dynamic_pair_{pair_id}_mode_{mode_id}.json"
                if "dynamic_metrics" not in cached_episode and metrics_path.exists():
                    cached_episode["dynamic_metrics"] = json.loads(metrics_path.read_text())
                completed_files.append(str(episode_path.name))
                print(
                    f"[NavDP Render] progress={plan_index}/{total_plans} "
                    f"percent={100.0 * plan_index / max(total_plans, 1):.1f} cached=1",
                    flush=True,
                )
                continue
            dynamic_path = plan_dir / f"dynamic_pair_{pair_id}_mode_{mode_id}.npz"
            planned_path = plan_dir / f"planned_pair_{pair_id}_mode_{mode_id}.npz"
            npz_path = dynamic_path if dynamic_path.exists() else planned_path
            if not npz_path.exists():
                raise FileNotFoundError(
                    f"missing planned trajectory for pair={pair_id} mode={mode_id}"
                )
            data = np.load(npz_path)
            robot = np.asarray(data["robot_xy"], dtype=np.float32)
            yaw = np.asarray(data["robot_yaw"], dtype=np.float32)
            path = ExpertPath(mode_id, robot[0], robot[-1], robot, yaw,
                              float(np.linalg.norm(np.diff(robot, axis=0), axis=1).sum()),
                              float(plan.get("minimum_clearance_m", 0.0)), False, pair_id)
            people = []
            if dynamic_path.exists():
                time_s = np.asarray(data["time_s"], dtype=np.float64)
                for i in range(data["people_xy"].shape[1]):
                    people.append(DynamicPersonTrajectory(
                        i, time_s, data["people_xy"][:, i], data["people_velocity_xy"][:, i],
                        data["people_yaw"][:, i], float(data["people_radius_m"][i]),
                        data["people_xy"][-1, i],
                    ))
                people_trajectories = people
            else:
                static_people = static_layouts_by_pair.get(pair_id)
                if static_people is None:
                    raise KeyError(f"missing static layout for pair={pair_id}")
                if len(static_people) != people_count:
                    raise ValueError(
                        f"static layout for pair={pair_id} has {len(static_people)} "
                        f"people, expected {people_count}"
                    )
                environment.set_static_people(static_people)
                people_trajectories = None
            rgb, depth = environment.render_path(
                path, camera_height_m=CAMERA_WORLD_HEIGHT_M, camera_pitch_degrees=CAMERA_PITCH_DEGREES,
                people_trajectories=people_trajectories,
            )
            episode = rendered_path_episode(
                path, rgb, depth, camera_height_m=CAMERA_WORLD_HEIGHT_M,
                camera_pitch_degrees=CAMERA_PITCH_DEGREES,
                horizontal_fov_degrees=render_config.horizontal_fov_degrees,
                camera_profile_id=CAMERA_PROFILE_ID,
                people_trajectories=people_trajectories,
                people_animation=environment.last_people_animation,
            )
            metrics_path = plan_dir / f"dynamic_pair_{pair_id}_mode_{mode_id}.json"
            if metrics_path.exists():
                episode["dynamic_metrics"] = json.loads(metrics_path.read_text())
            if dynamic_path.exists():
                episode["robot_radius_m"] = float(data["robot_radius_m"])
            else:
                episode["static_people_xy"] = torch.as_tensor(
                    np.stack([person.xy for person in static_people]),
                    dtype=torch.float32,
                )
                episode["static_people_yaw"] = torch.as_tensor(
                    [person.yaw for person in static_people], dtype=torch.float32
                )
                episode["static_people_radius_m"] = float(
                    static_cfg.get("body_radius_m", 0.35)
                )
            episode_tmp = episode_path.with_suffix(".tmp")
            torch.save({"episode": episode, "pair_id": pair_id, "mode_id": mode_id, "meta": manifest}, episode_tmp)
            episode_tmp.replace(episode_path)
            completed_files.append(str(episode_path.name))
            print(
                f"[NavDP Render] progress={plan_index}/{total_plans} "
                f"percent={100.0 * plan_index / max(total_plans, 1):.1f}",
                flush=True,
            )
        manifest_path = episode_dir / "render_manifest.json"
        manifest_payload = {
            "schema": "crowdsim_dynamic_episode_files_v1",
            "complete": len(completed_files) == total_plans,
            "expected_episodes": total_plans,
            "completed_episodes": len(completed_files),
            "episode_files": sorted(completed_files),
            "plan_manifest": manifest,
            "meta": {
                "schema": "crowdsim_navdp_raw_camera_v1",
                "source": "physics_free_offline_camera",
                "source_hz": float(manifest.get("source_hz", 6.25)),
                "history_stride": 2,
                "trajectory_stride": 1,
                "camera_speed_mps": float(manifest.get("camera_speed_mps", 1.0)),
                "frame_spacing_m": float(manifest.get("waypoint_spacing_m", 0.16)),
                "planning_waypoint_spacing_m": float(manifest.get("planning_waypoint_spacing_m", 0.16)),
                "nominal_horizon_m": float(manifest.get("camera_speed_mps", 1.0)) * 24 * 0.16,
                "depth_max_range_m": float(manifest.get("camera", {}).get("depth_max_range_m", 5.0)),
                "camera_mount_pos": [0.0, 0.0, 0.0],
                "camera_convention": "ros",
                "scene_name": str(manifest.get("scene", "unknown")),
                "scene_usd": str(manifest.get("scene_usd", "")),
                "scene_map": str(manifest.get("scene_map", "")),
                "seed": int(manifest.get("seed", 42)),
            },
        }
        manifest_tmp = manifest_path.with_suffix(".tmp")
        manifest_tmp.write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")
        manifest_tmp.replace(manifest_path)
        print(manifest_path)


if __name__ == "__main__":
    main()
