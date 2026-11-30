"""Minimal Isaac/RTX renderer that moves only a camera through a static scene.

This module deliberately has no CrowdSim environment, robot articulation,
humanoid policy, physics step or termination logic.  Isaac imports are delayed
until :meth:`OfflineCameraEnvironment.open` so geometry tests stay lightweight.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from CrowdSim.flux.bench_sensor_profile import (
    DEPTH_MAX_M, HORIZONTAL_FOV_DEGREES, MODEL_IMAGE_SIZE, RAW_HEIGHT, RAW_WIDTH,
)
from CrowdSim.navdp.offline_path_planner import ExpertPath


@dataclass(frozen=True)
class CameraRenderConfig:
    width: int = RAW_WIDTH
    height: int = RAW_HEIGHT
    output_size: int = MODEL_IMAGE_SIZE
    horizontal_fov_degrees: float = HORIZONTAL_FOV_DEGREES
    depth_max_range_m: float = DEPTH_MAX_M
    render_subframes: int = 2
    device: str = "cuda:0"
    headless: bool = True


def world_from_usd_camera_rotation(yaw: float, pitch: float) -> np.ndarray:
    """Return world-from-camera rotation for USD's +X right,+Y up,-Z view."""
    forward = np.asarray(
        [math.cos(pitch) * math.cos(yaw),
         math.cos(pitch) * math.sin(yaw),
         math.sin(pitch)],
        dtype=np.float64,
    )
    world_up = np.asarray([0.0, 0.0, 1.0], dtype=np.float64)
    right = np.cross(forward, world_up)
    right /= max(float(np.linalg.norm(right)), 1.0e-9)
    up = np.cross(right, forward)
    up /= max(float(np.linalg.norm(up)), 1.0e-9)
    return np.stack((right, up, -forward), axis=1)


class OfflineCameraEnvironment:
    """Static USD scene + one RTX camera; rendering advances no physics."""

    CAMERA_PATH = "/World/NavDPOfflineCamera"

    def __init__(
        self,
        *,
        scene_usd: str | Path,
        scene_prim_path: str,
        scene_z_offset: float,
        remove_prims: list[str],
        scene_objects: dict[str, list[Any]],
        use_usd_scene: bool,
        config: CameraRenderConfig,
        static_people: list[Any] | None = None,
        static_people_config: dict[str, Any] | None = None,
    ) -> None:
        self.scene_usd = Path(scene_usd).expanduser().resolve()
        self.scene_prim_path = str(scene_prim_path)
        self.scene_z_offset = float(scene_z_offset)
        self.remove_prims = list(remove_prims)
        self.scene_objects = dict(scene_objects)
        self.use_usd_scene = bool(use_usd_scene)
        self.config = config
        self.static_people = list(static_people or [])
        self.static_people_config = dict(static_people_config or {})
        self._app = None
        self._sim = None
        self._camera = None
        self._static_people_visualizer = None
        self._static_people_body_pose = None
        self._static_people_root_z = None
        self._walking_clip = None
        self.last_people_animation = None

    def __enter__(self) -> "OfflineCameraEnvironment":
        self.open()
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()

    def open(self) -> None:
        if self._app is not None:
            return
        if not self.scene_usd.exists():
            raise FileNotFoundError(self.scene_usd)
        # Isaac/Kit modules must be imported only after AppLauncher starts.
        from isaaclab.app import AppLauncher

        launcher = AppLauncher({
            "headless": bool(self.config.headless),
            "enable_cameras": True,
            "device": str(self.config.device),
        })
        self._app = launcher.app

        import isaaclab.sim as sim_utils
        from isaaclab.sensors import Camera, CameraCfg
        from pxr import Gf, Sdf, UsdGeom

        sim_utils.create_new_stage()
        self._sim = sim_utils.SimulationContext(
            sim_utils.SimulationCfg(dt=0.01, render_interval=1)
        )
        stage = sim_utils.get_current_stage()
        scene = UsdGeom.Xform.Define(stage, self.scene_prim_path)
        if self.use_usd_scene:
            scene.GetPrim().GetReferences().AddReference(str(self.scene_usd))
            UsdGeom.XformCommonAPI(scene.GetPrim()).SetTranslate(
                Gf.Vec3d(0.0, 0.0, self.scene_z_offset)
            )
        if self.use_usd_scene and self.remove_prims:
            from CrowdSim.scene_setup import remove_scene_prims
            remove_scene_prims(self.remove_prims)
        if not self.use_usd_scene or self.scene_objects:
            from CrowdSim.scene_setup import spawn_scene_objects
            positions, sizes, shapes, colors = [], [], [], []
            if not self.use_usd_scene:
                positions.append((0.0, 0.0, -0.05))
                sizes.append((40.0, 40.0, 0.1))
                shapes.append("box")
                colors.append((0.18, 0.18, 0.18))
            for value in self.scene_objects.values():
                positions.append(tuple(float(item) for item in value[:3]))
                sizes.append(tuple(float(item) for item in value[3:6]))
                shapes.append(str(value[6]) if len(value) > 6 else "box")
                colors.append(
                    tuple(float(item) for item in value[7:10])
                    if len(value) >= 10 else None
                )
            spawn_scene_objects(
                positions, sizes, shapes=shapes, colors=colors,
                static=True, parent_path="/World/SceneObjects",
            )

        if not self.use_usd_scene:
            dome = stage.DefinePrim("/World/OfflineDomeLight", "DomeLight")
            dome.CreateAttribute("inputs:intensity", Sdf.ValueTypeNames.Float).Set(800.0)
            distant = stage.DefinePrim("/World/OfflineDistantLight", "DistantLight")
            distant.CreateAttribute("inputs:intensity", Sdf.ValueTypeNames.Float).Set(1200.0)
        if self.static_people:
            self._spawn_static_people()
        sim_utils.update_stage()
        camera_cfg = CameraCfg(
            prim_path=self.CAMERA_PATH,
            height=int(self.config.height),
            width=int(self.config.width),
            update_period=0.0,
            data_types=["rgb", "distance_to_image_plane"],
            update_latest_camera_pose=True,
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=24.0,
                focus_distance=400.0,
                horizontal_aperture=(
                    2.0 * 24.0
                    * math.tan(math.radians(self.config.horizontal_fov_degrees) / 2.0)
                ),
                clipping_range=(0.05, 100.0),
            ),
        )
        self._camera = Camera(camera_cfg)
        self._sim.reset()
        self._sim.play()
        # IsaacLab documents a short warmup after Camera construction so
        # textures and render products are ready before reading ``data``.
        for _ in range(5):
            self._sim.step()
        self._camera.update(self._sim.cfg.dt)

    def close(self) -> None:
        if self._app is None:
            return
        try:
            if self._sim is not None:
                self._sim._timeline.stop()
                self._sim.clear_all_callbacks()
                self._sim.clear_instance()
        finally:
            self._app.close()
            self._app = None
            self._sim = None
            self._camera = None
            self._static_people_visualizer = None
            self._static_people_body_pose = None
            self._static_people_root_z = None

    def _spawn_static_people(self) -> None:
        """Create neutral-pose SMPL meshes once; no policy or physics needed."""
        import torch

        from CrowdSim.tools.smpl_mesh_visualizer import (
            HumanMeshConfig,
            SMPL_JOINT_NAMES,
            SMPLMeshVisualizer,
            smpl_to_robot_matrix,
        )

        model_dir = Path(self.static_people_config["model_dir"]).resolve()
        texture_dir = Path(self.static_people_config["texture_dir"]).resolve()
        texture_paths = tuple(
            str(path)
            for path in sorted(texture_dir.rglob("*"))
            if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg"}
        )
        mesh_config = HumanMeshConfig(
            model_dir=str(model_dir),
            num_envs=len(self.static_people),
            device=str(self.config.device),
            prim_root="/World/NavDPOfflineStaticPeople",
            texture_paths=texture_paths,
            appearance_seed=int(self.static_people_config.get("appearance_seed", 142)),
            shape_std=float(self.static_people_config.get("shape_std", 0.55)),
            shape_clip=float(self.static_people_config.get("shape_clip", 1.25)),
        )
        visualizer = SMPLMeshVisualizer.from_config(mesh_config)
        visualizer.create()
        count = len(self.static_people)
        body_pose = torch.zeros(
            (count, 3 * (len(SMPL_JOINT_NAMES) - 1)),
            device=self.config.device,
        )
        # Static people have no ProtoMotions articulation supplying a pelvis
        # height. Compute it from each shaped SMPL mesh so its lowest vertex is
        # placed just above the warehouse floor instead of centering the pelvis
        # at z=0 and burying half the body.
        with torch.no_grad():
            zeros_orient = torch.zeros((count, 3), device=self.config.device)
            neutral_output = visualizer.smpl_model(
                betas=visualizer.betas,
                global_orient=zeros_orient,
                body_pose=body_pose,
                transl=zeros_orient,
                return_verts=True,
            )
            local_vertices = (
                neutral_output.vertices - neutral_output.joints[:, 0:1, :]
            )
            local_vertices = torch.matmul(
                local_vertices,
                smpl_to_robot_matrix(
                    torch.device(self.config.device), local_vertices.dtype
                ).T,
            )
            local_vertices[..., 2] += (
                visualizer.shape_floor_offsets.to(local_vertices.dtype)[:, None]
            )
            local_floor_z = local_vertices[..., 2].amin(dim=1)
            root_z = (
                -local_floor_z
                + float(self.static_people_config.get("ground_offset_m", 0.05))
            )
        self._static_people_visualizer = visualizer
        self._static_people_body_pose = body_pose
        self._static_people_root_z = root_z
        self.set_static_people(self.static_people)
        print(f"[NavDP Offline] Spawned {count} static SMPL people")

    def set_static_people(self, people: list[Any]) -> None:
        """Relocate existing SMPL meshes without recreating render assets."""
        people = list(people)
        if self._static_people_visualizer is None:
            if people:
                raise RuntimeError("static people meshes are not initialized")
            self.static_people = people
            return
        if len(people) != len(self.static_people):
            raise ValueError(
                "static people layouts must keep a fixed mesh count: "
                f"expected {len(self.static_people)}, got {len(people)}"
            )
        import torch

        count = len(people)
        root_pos = torch.zeros((count, 3), device=self.config.device)
        root_pos[:, :2] = torch.as_tensor(
            np.stack([person.xy for person in people]),
            device=self.config.device,
        )
        root_pos[:, 2] = self._static_people_root_z
        yaw = torch.as_tensor(
            [person.yaw for person in people], device=self.config.device,
        )
        root_quat = torch.zeros((count, 4), device=self.config.device)
        root_quat[:, 0] = torch.cos(0.5 * yaw)
        root_quat[:, 3] = torch.sin(0.5 * yaw)
        self._static_people_visualizer.update(
            self._static_people_body_pose, root_pos, root_quat
        )
        self.static_people = people

    def set_dynamic_people(self, people_trajectories, frame_index: int = 0) -> None:
        """Replay world-space crowd poses using the already allocated SMPL meshes."""
        from CrowdSim.navdp.offline_static_people import StaticPerson
        animation = getattr(self, "last_people_animation", None)
        if animation is not None:
            import torch
            self._static_people_body_pose = torch.as_tensor(
                animation["people_body_pose"][frame_index], device=self.config.device)
            self._static_people_root_z = torch.as_tensor(
                animation["people_root_z"][frame_index], device=self.config.device)
        self.set_static_people([
            StaticPerson(p.xy[frame_index], float(p.yaw[frame_index]), p.radius_m)
            for p in people_trajectories
        ])

    def _prepare_people_animation(self, trajectories) -> None:
        """Precompute replayable body poses and shape-aware flat-floor heights."""
        self.last_people_animation = None
        cfg = self.static_people_config.get("animation", {})
        if not cfg.get("enabled", False):
            return
        import torch
        from CrowdSim.navdp.offline_people_animation import load_walking_clip, animate_people
        from CrowdSim.tools.smpl_mesh_visualizer import smpl_to_robot_matrix
        if self._walking_clip is None:
            path = Path(cfg["motion_file"]).expanduser()
            if not path.is_absolute():
                path = Path(__file__).resolve().parents[2] / path
            self._walking_clip = load_walking_clip(path, up_axis=str(cfg.get("up_axis", "z")))
        animation = animate_people(
            trajectories, self._walking_clip,
            seed=int(cfg.get("seed", 142)),
            blend_time_s=float(cfg.get("blend_time_s", .25)))
        visualizer = self._static_people_visualizer
        if visualizer is None or len(trajectories) != visualizer.cfg.num_envs:
            raise ValueError("walking animation must match the allocated SMPL meshes")
        heights = []
        with torch.no_grad():
            zeros = torch.zeros((len(trajectories), 3), device=self.config.device)
            transform = smpl_to_robot_matrix(zeros.device, zeros.dtype)
            for frame in animation["people_body_pose"]:
                output = visualizer.smpl_model(
                    betas=visualizer.betas, global_orient=zeros,
                    body_pose=torch.as_tensor(frame, device=zeros.device),
                    transl=zeros, return_verts=True)
                vertices = (output.vertices - output.joints[:, :1]) @ transform.T
                floor = vertices[..., 2].amin(dim=1) + visualizer.shape_floor_offsets
                heights.append((-floor + float(self.static_people_config.get("ground_offset_m", .05))).cpu().numpy())
        animation["people_root_z"] = np.asarray(heights, dtype=np.float32)
        animation["people_motion_clip"]["grounding"] = "per_frame_mesh_minimum_flat_floor"
        animation["people_motion_clip"]["source_up_axis"] = str(cfg.get("up_axis", "z"))
        self.last_people_animation = animation

    def render_path(
        self,
        path: ExpertPath,
        *,
        camera_height_m: float,
        camera_pitch_degrees: float,
        people_trajectories=None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self._app is None:
            raise RuntimeError("OfflineCameraEnvironment is not open")
        if people_trajectories is not None:
            from CrowdSim.navdp.offline_dynamic_people import validate_people_trajectories
            validate_people_trajectories(people_trajectories, len(path.xy))
            if getattr(self, "static_people_config", {}).get("animation", {}).get("enabled", False):
                self._prepare_people_animation(people_trajectories)
            else:
                self.last_people_animation = None
        rgb_frames, depth_frames = [], []
        for frame_index, (xy, yaw) in enumerate(zip(path.xy, path.yaw)):
            if people_trajectories is not None:
                self.set_dynamic_people(people_trajectories, frame_index)
            self._set_camera_pose(
                float(xy[0]), float(xy[1]),
                float(camera_height_m), float(yaw),
                math.radians(float(camera_pitch_degrees)),
            )
            rgb_raw, depth_raw = self._render()
            rgb, depth = preprocess_rgbd(
                rgb_raw,
                depth_raw,
                output_size=int(self.config.output_size),
                depth_max_range_m=float(self.config.depth_max_range_m),
            )
            rgb_frames.append(rgb)
            depth_frames.append(depth)
        # Keep aggregation in NumPy while Kit is alive.  Torch's C++ stack on
        # tensors produced during RTX callbacks can terminate the standalone
        # app without a Python exception; dataset packaging converts these
        # CPU arrays back to tensors after each route.
        rgb_result = np.stack([frame.numpy() for frame in rgb_frames], axis=0)
        depth_result = np.stack([frame.numpy() for frame in depth_frames], axis=0)
        return rgb_result, depth_result

    def _set_camera_pose(
        self, x: float, y: float, z: float, yaw: float, pitch: float
    ) -> None:
        rotation = world_from_usd_camera_rotation(yaw, pitch)
        quaternion = _xyzw_to_wxyz(Rotation.from_matrix(rotation).as_quat())
        # Use the sensor API so its internal pose cache and render product are
        # updated together.  Direct USD edits leave Camera.data stale.
        import torch

        device = torch.device(self.config.device)
        position = torch.from_numpy(
            np.asarray([[float(x), float(y), float(z)]], dtype=np.float32)
        ).to(device=device)
        orientation = torch.from_numpy(
            np.asarray(quaternion, dtype=np.float32)[None]
        ).to(device=device)
        # ``world_from_usd_camera_rotation`` constructs an OpenGL/USD camera
        # basis (+X right, +Y up, -Z forward), so the quaternion must not be
        # converted from the navigation ``world`` camera convention again.
        self._camera.set_world_poses(position, orientation, convention="opengl")

    def _render(self) -> tuple[np.ndarray, np.ndarray]:
        for _ in range(max(1, int(self.config.render_subframes))):
            # This collector has no dynamics.  Rendering directly avoids
            # advancing the standalone timeline, which Isaac closes when a
            # physics step is requested after a camera pose-only update.
            self._sim.render()
            self._camera.update(self._sim.cfg.dt)
        # CameraSensor's public data property is the supported synchronization
        # point used by IsaacLab's own camera tests.  SimulationContext.step()
        # already pumps Kit/Hydra, so do not issue a second app.update here.
        output = self._camera.data.output
        rgb = _annotator_array(output.get("rgb"))
        depth = _annotator_array(output.get("distance_to_image_plane"))
        if rgb.ndim == 4 and rgb.shape[0] == 1:
            rgb = rgb[0]
        if depth.ndim == 4 and depth.shape[0] == 1:
            depth = depth[0]
        if rgb.ndim != 3 or rgb.shape[-1] < 3:
            raise RuntimeError(f"RTX RGB has unexpected shape {rgb.shape}")
        if depth.ndim == 3 and depth.shape[-1] == 1:
            depth = depth[..., 0]
        if depth.ndim != 2:
            raise RuntimeError(f"RTX depth has unexpected shape {depth.shape}")
        return np.asarray(rgb[..., :3]), np.asarray(depth)


def _annotator_array(value: Any) -> np.ndarray:
    if isinstance(value, dict):
        value = value.get("data", value)
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


def _xyzw_to_wxyz(quaternion: np.ndarray) -> np.ndarray:
    quaternion = np.asarray(quaternion, dtype=np.float32)
    return np.asarray(
        [quaternion[3], quaternion[0], quaternion[1], quaternion[2]],
        dtype=np.float32,
    )


def preprocess_rgbd(
    rgb: np.ndarray,
    depth_m: np.ndarray,
    *,
    output_size: int,
    depth_max_range_m: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Match the deployed FLUX/NavDP 224-square letterbox convention."""
    import torch

    from CrowdSim.utils.vision import resize_with_letterbox

    rgb_array = np.asarray(rgb)
    if rgb_array.dtype != np.uint8:
        maximum = float(np.nanmax(rgb_array, initial=0.0))
        if maximum <= 1.0:
            rgb_array = rgb_array * 255.0
        rgb_array = np.clip(rgb_array, 0.0, 255.0).astype(np.uint8)
    rgb_tensor = torch.from_numpy(rgb_array[..., :3].copy()).permute(2, 0, 1)[None]
    rgb_tensor = resize_with_letterbox(
        rgb_tensor.float(), output_size, mode="bilinear", pad_value=0.0
    ).round().clamp(0, 255).to(torch.uint8)[0]

    depth_array = np.asarray(depth_m, dtype=np.float32)
    depth_array = np.nan_to_num(
        depth_array,
        nan=depth_max_range_m,
        posinf=depth_max_range_m,
        neginf=0.0,
    )
    depth_tensor = torch.from_numpy(
        np.clip(depth_array / depth_max_range_m, 0.0, 1.0)
    )[None, None]
    depth_tensor = resize_with_letterbox(
        depth_tensor, output_size, mode="bilinear", pad_value=0.0
    )[0, 0]
    return rgb_tensor.contiguous(), depth_tensor.contiguous()


__all__ = [
    "CameraRenderConfig",
    "OfflineCameraEnvironment",
    "preprocess_rgbd",
    "world_from_usd_camera_rotation",
]
