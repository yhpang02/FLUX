"""Rendered offline episodes and compatibility wrappers for the shared builder."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from CrowdSim.flux.bench_sensor_profile import (
    CAMERA_PROFILE_ID,
)
from CrowdSim.navdp.build_navdp_dataset import build_dataset
from CrowdSim.navdp.offline_path_planner import ExpertPath


def rendered_path_episode(
    path: ExpertPath,
    rgb: np.ndarray | torch.Tensor,
    depth: np.ndarray | torch.Tensor,
    *,
    camera_height_m: float,
    camera_pitch_degrees: float,
    horizontal_fov_degrees: float,
    camera_profile_id: str = CAMERA_PROFILE_ID,
    people_trajectories=None,
    people_animation=None,
) -> dict[str, Any]:
    """Create one compact raw camera episode; no labels are generated here."""
    rgb_tensor = torch.as_tensor(rgb).cpu()
    depth_tensor = torch.as_tensor(depth).cpu()
    if rgb_tensor.ndim != 4 or rgb_tensor.shape[1:] != (3, 224, 224):
        raise ValueError(f"RGB must be [T,3,224,224], got {tuple(rgb_tensor.shape)}")
    if rgb_tensor.dtype != torch.uint8:
        raise ValueError("RGB must be uint8")
    if depth_tensor.ndim != 3 or depth_tensor.shape[1:] != (224, 224):
        raise ValueError(f"depth must be [T,224,224], got {tuple(depth_tensor.shape)}")
    if len(rgb_tensor) != len(path.xy) or len(depth_tensor) != len(path.xy):
        raise ValueError("rendered frame count does not match path poses")
    if depth_tensor.numel() and (
        float(depth_tensor.min()) < 0.0 or float(depth_tensor.max()) > 1.0
    ):
        raise ValueError("normalized depth must be in [0,1]")
    episode = {
        "rgb": rgb_tensor.contiguous(),
        "depth": depth_tensor.to(torch.float16).contiguous(),
        "world_camera_position_xy": torch.from_numpy(path.xy.copy()),
        "world_camera_yaw": torch.from_numpy(path.yaw.copy()),
        "planned_start_xy": torch.from_numpy(path.start_xy.copy()),
        "planned_goal_xy": torch.from_numpy(path.goal_xy.copy()),
        "camera_height_m": float(camera_height_m),
        "camera_pitch_degrees": float(camera_pitch_degrees),
        "horizontal_fov_degrees": float(horizontal_fov_degrees),
        "camera_profile_id": str(camera_profile_id),
        "mode_id": int(path.mode_id),
        "pair_id": int(path.pair_id),
        "initial_heading_offset_degrees": float(
            path.initial_heading_offset_degrees
        ),
        "arc_length_m": float(path.arc_length_m),
        "minimum_clearance_m": float(path.minimum_clearance_m),
        "used_cubic_spline": bool(path.used_cubic_spline),
    }
    if people_trajectories is not None:
        from CrowdSim.navdp.offline_dynamic_people import validate_people_trajectories
        validate_people_trajectories(people_trajectories, len(path.xy))
        if not people_trajectories:
            raise ValueError("dynamic episodes require at least one pedestrian")
        for key, attribute in (("people_xy", "xy"), ("people_velocity_xy", "velocity_xy"), ("people_yaw", "yaw")):
            episode[key] = torch.as_tensor(np.stack([getattr(p, attribute) for p in people_trajectories], axis=1)).float()
        robot_xy = np.asarray(path.xy, dtype=np.float32)
        robot_yaw = np.asarray(path.yaw, dtype=np.float32)
        time_s = np.asarray(people_trajectories[0].time_s, dtype=np.float32)
        dt = float(time_s[1] - time_s[0])
        robot_velocity = np.diff(robot_xy, axis=0, prepend=robot_xy[:1]) / max(dt, 1e-6)
        robot_velocity = robot_velocity[:, None, :]
        relative_world = episode["people_xy"].numpy() - robot_xy[:, None, :]
        relative_velocity_world = episode["people_velocity_xy"].numpy() - robot_velocity
        cos_yaw = np.cos(robot_yaw)[:, None]
        sin_yaw = np.sin(robot_yaw)[:, None]
        episode["people_relative_xy"] = torch.from_numpy(relative_world.copy())
        episode["people_relative_velocity_xy"] = torch.from_numpy(relative_velocity_world.copy())
        episode["people_relative_xy_robot"] = torch.from_numpy(np.stack((
            cos_yaw * relative_world[..., 0] + sin_yaw * relative_world[..., 1],
            -sin_yaw * relative_world[..., 0] + cos_yaw * relative_world[..., 1],
        ), axis=-1).astype(np.float32))
        episode["people_relative_velocity_xy_robot"] = torch.from_numpy(np.stack((
            cos_yaw * relative_velocity_world[..., 0] + sin_yaw * relative_velocity_world[..., 1],
            -sin_yaw * relative_velocity_world[..., 0] + cos_yaw * relative_velocity_world[..., 1],
        ), axis=-1).astype(np.float32))
        episode["people_id"] = torch.tensor([p.person_id for p in people_trajectories])
        episode["people_radius_m"] = torch.tensor([p.radius_m for p in people_trajectories])
        episode["people_speed_mps"] = torch.linalg.vector_norm(
            episode["people_velocity_xy"], dim=-1
        ).amax(dim=0)
        episode["people_goal_xy"] = torch.as_tensor(np.stack([p.goal_xy for p in people_trajectories])).float()
        episode["time_s"] = torch.as_tensor(people_trajectories[0].time_s.copy())
        episode["people_motion_model"] = "sfm"
        episode["people_pose_animation"] = "root_only"
    if people_animation is not None:
        if not people_trajectories:
            raise ValueError("body animation requires dynamic trajectories")
        count = len(people_trajectories)
        expected = {
            "people_body_pose": (len(path.xy), count, 69),
            "people_root_z": (len(path.xy), count),
            "people_gait_phase": (len(path.xy), count),
            "people_walk_weight": (len(path.xy), count),
            "people_motion_id": (count,),
        }
        for name, shape in expected.items():
            value = np.asarray(people_animation[name])
            if value.shape != shape or not np.isfinite(value).all():
                raise ValueError(f"invalid animation field {name}, expected {shape}")
            episode[name] = torch.from_numpy(value.copy())
        episode["people_motion_clip"] = dict(people_animation["people_motion_clip"])
        episode["people_pose_animation"] = "amass_walking"
    return episode


def build_offline_navdp_dataset(
    episodes: list[dict[str, Any]],
    *,
    scene_name: str,
    scene_usd: str,
    scene_map: str,
    seed: int,
    waypoint_spacing_m: float = 0.16,
    speed_mps: float = 1.0,
    depth_max_range_m: float = 5.0,
) -> dict[str, Any]:
    """Compatibility entry point delegating all labels to the shared builder."""
    source_hz = float(speed_mps / waypoint_spacing_m)
    payload = build_dataset({
        "meta": {
            "schema": "crowdsim_navdp_raw_camera_v1",
            "source": "physics_free_offline_camera",
            "source_hz": source_hz,
            "history_stride": 2,
            "trajectory_stride": 1,
            "camera_speed_mps": float(speed_mps),
            "frame_spacing_m": float(waypoint_spacing_m),
            "nominal_horizon_m": float(speed_mps * 24 * 0.16),
            "depth_max_range_m": float(depth_max_range_m),
            "camera_mount_pos": [0.0, 0.0, 0.0],
            "camera_convention": "ros",
        },
        "episodes": episodes,
    })
    payload["metadata"].update({
        "scene_name": str(scene_name),
        "scene_usd": str(scene_usd),
        "scene_map": str(scene_map),
        "seed": int(seed),
        "frame_spacing_m": float(waypoint_spacing_m),
        "camera_speed_mps": float(speed_mps),
        "point_goal_definition": "planned_route_final_goal",
    })
    return payload


__all__ = ["build_offline_navdp_dataset", "rendered_path_episode"]
