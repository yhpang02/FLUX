"""Streaming RGB-only MP4 recording for the CrowdSim overview camera."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import numpy as np


def camera_look_at_pose(
    target_xyz: np.ndarray, offset_xyz: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return an OpenGL camera position and WXYZ quaternion looking at a target."""
    target = np.asarray(target_xyz, dtype=np.float64)
    offset = np.asarray(offset_xyz, dtype=np.float64)
    if target.shape != (3,) or offset.shape != (3,):
        raise ValueError("camera target and offset must each contain three values")
    eye = target + offset
    forward = target - eye
    norm = float(np.linalg.norm(forward))
    if norm <= 1.0e-6:
        raise ValueError("follow camera offset must be non-zero")
    forward /= norm
    world_up = np.asarray([0.0, 0.0, 1.0], dtype=np.float64)
    right = np.cross(forward, world_up)
    if float(np.linalg.norm(right)) <= 1.0e-6:
        world_up = np.asarray([0.0, 1.0, 0.0], dtype=np.float64)
        right = np.cross(forward, world_up)
    right /= float(np.linalg.norm(right))
    up = np.cross(right, forward)
    up /= float(np.linalg.norm(up))
    rotation = np.stack((right, up, -forward), axis=1)

    # Rotation matrix to quaternion in XYZW order, then expose Isaac's WXYZ.
    from scipy.spatial.transform import Rotation

    xyzw = Rotation.from_matrix(rotation).as_quat()
    wxyz = np.asarray([xyzw[3], xyzw[0], xyzw[1], xyzw[2]], dtype=np.float32)
    return eye.astype(np.float32), wxyz


def set_follow_camera_pose(
    camera: Any, target_xyz: np.ndarray, offset_xyz: np.ndarray
) -> None:
    """Move an Isaac camera while keeping its optical axis on ``target_xyz``."""
    import torch

    position, orientation = camera_look_at_pose(target_xyz, offset_xyz)
    output = getattr(getattr(camera, "data", None), "output", {})
    rgb = output.get("rgb") if isinstance(output, dict) else None
    device = getattr(rgb, "device", None) or getattr(camera, "device", "cpu")
    camera.set_world_poses(
        torch.as_tensor(position[None], dtype=torch.float32, device=device),
        torch.as_tensor(orientation[None], dtype=torch.float32, device=device),
        convention="opengl",
    )


class TopDownRgbVideoRecorder:
    """Capture a batched Isaac camera's first RGB view directly into MP4."""

    def __init__(
        self,
        camera: Any,
        output_path: str | Path,
        *,
        fps: float,
        simulation_hz: float,
        quality: int = 8,
        writer_factory: Callable[..., Any] | None = None,
    ) -> None:
        if fps <= 0.0 or simulation_hz <= 0.0:
            raise ValueError("top-down video fps and simulation_hz must be positive")
        if fps > simulation_hz:
            raise ValueError("top-down video fps cannot exceed simulation_hz")
        self.camera = camera
        self.output_path = Path(output_path)
        self.fps = float(fps)
        self.simulation_hz = float(simulation_hz)
        self.quality = min(10, max(0, int(quality)))
        self.writer_factory = writer_factory or self._imageio_writer
        self.writer = None
        self.frame_count = 0
        self.next_capture_time = 0.0

    @staticmethod
    def _imageio_writer(path: Path, *, fps: float, quality: int):
        import imageio.v2 as imageio

        return imageio.get_writer(
            str(path), fps=fps, codec="libx264", quality=quality,
            pixelformat="yuv420p", macro_block_size=None,
        )

    def capture_if_due(
        self, simulation_step: int, render_callback: Callable[[], None]
    ) -> bool:
        simulation_time = float(simulation_step) / self.simulation_hz
        if simulation_time + 1.0e-9 < self.next_capture_time:
            return False
        render_callback()
        frame = self._rgb_frame()
        if self.writer is None:
            self.output_path.parent.mkdir(parents=True, exist_ok=True)
            self.writer = self.writer_factory(
                self.output_path, fps=self.fps, quality=self.quality
            )
        self.writer.append_data(frame)
        self.frame_count += 1
        self.next_capture_time += 1.0 / self.fps
        return True

    def _rgb_frame(self) -> np.ndarray:
        output = self.camera.data.output
        if "rgb" not in output:
            raise RuntimeError("CrowdSim top-down camera has no RGB output")
        value = output["rgb"]
        if hasattr(value, "detach"):
            value = value.detach().cpu().numpy()
        frame = np.asarray(value)
        if frame.ndim == 4:
            frame = frame[0]
        if frame.ndim != 3 or frame.shape[-1] < 3:
            raise RuntimeError(
                f"Top-down RGB has unexpected shape {frame.shape}"
            )
        frame = frame[..., :3]
        if frame.dtype != np.uint8:
            frame = np.clip(frame, 0, 255).astype(np.uint8)
        return np.ascontiguousarray(frame)

    def close(self) -> int:
        if self.writer is not None:
            self.writer.close()
            self.writer = None
        return self.frame_count


__all__ = [
    "TopDownRgbVideoRecorder",
    "camera_look_at_pose",
    "set_follow_camera_pose",
]
