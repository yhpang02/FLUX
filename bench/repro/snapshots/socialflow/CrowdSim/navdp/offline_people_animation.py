"""Distance-driven AMASS walking replay, independent of Isaac and Torch."""
from dataclasses import dataclass
from pathlib import Path
import hashlib

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


@dataclass
class WalkingClip:
    body_pose: np.ndarray
    fps: float
    reference_speed_mps: float
    source: str
    sha256: str
    start_frame: int
    end_frame: int

    @property
    def period_s(self):
        return len(self.body_pose) / self.fps

    def sample(self, phase):
        """Interpolate rotations, including the last-to-first seam."""
        query = np.remainder(np.asarray(phase), 1.0) * len(self.body_pose)
        frames = np.concatenate([self.body_pose, self.body_pose[:1]], axis=0)
        result = np.empty(query.shape + (69,), dtype=np.float32)
        for joint in range(23):
            rotations = Rotation.from_rotvec(frames[:, joint * 3:joint * 3 + 3])
            result[..., joint * 3:joint * 3 + 3] = Slerp(np.arange(len(frames)), rotations)(query.ravel()).as_rotvec().reshape(query.shape + (3,))
        return result


def load_walking_clip(path, *, up_axis="z"):
    """Use AMASS SMPL/SMPL-X's shared 21 body joints; keep SMPL hands neutral.

    Root translation/orientation and SMPL-X face/finger joints are not replayed.
    World XY and heading belong exclusively to the planned trajectories.
    """
    path = Path(path)
    if up_axis not in ("y", "z"):
        raise ValueError("motion up_axis must be y or z")
    horizontal_axes = [0, 2] if up_axis == "y" else [0, 1]
    with np.load(path, allow_pickle=False) as data:
        model = str(data["surface_model_type"]).lower()
        if model not in ("smpl", "smplh", "smplx"):
            raise ValueError(f"unsupported AMASS skeleton: {model}")
        pose = np.asarray(data["pose_body"], dtype=np.float64)
        trans = np.asarray(data["trans"], dtype=np.float64)
        fps = float(data["mocap_frame_rate"])
    if pose.ndim != 2 or pose.shape[1] not in (63, 69) or trans.shape != (len(pose), 3):
        raise ValueError("AMASS pose_body/trans shape mismatch")
    if not np.isfinite(pose).all() or not np.isfinite(trans).all() or not np.isfinite(fps) or fps <= 0:
        raise ValueError("invalid walking clip values")
    full_pose = np.zeros((len(pose), 69), dtype=np.float64)
    full_pose[:, :pose.shape[1]] = pose
    # Find a full stride: avoid a short trivial segment or a half-stride.
    best = None
    rotations = Rotation.from_rotvec(full_pose.reshape(-1, 3)).as_quat().reshape(-1, 23, 4)
    for span in range(max(2, round(.8 * fps)), round(1.6 * fps) + 1):
        for start in range(1, len(pose) - span - 1):
            end = start + span
            speed = np.linalg.norm(trans[end, horizontal_axes] - trans[start, horizontal_axes]) / (span / fps)
            if speed < .2 or np.std(full_pose[start:end, :15]) < .02:
                continue
            dots = np.abs(np.sum(rotations[start] * rotations[end], axis=1))
            angles = 2 * np.arccos(np.clip(dots, 0, 1))
            velocity_seam = (full_pose[start+1] - full_pose[start]) - (full_pose[end+1] - full_pose[end])
            score = np.mean(angles ** 2) + .2 * np.mean(velocity_seam ** 2)
            if best is None or score < best[0]:
                best = (score, start, end, speed)
    if best is None:
        raise ValueError("clip contains no moving walking cycle; idle clips are not valid")
    _, start, end, speed = best
    cycle = full_pose[start:end].copy()
    # Distribute a small closing correction over the cycle, then use SLERP
    # for sampling. This prevents a single-frame jump at each repetition.
    for joint in range(23):
        section = slice(joint*3, joint*3+3)
        first = Rotation.from_rotvec(full_pose[start, section])
        last = Rotation.from_rotvec(full_pose[end, section])
        correction = (last.inv() * first).as_rotvec()
        for k in range(len(cycle)):
            weight = k / len(cycle)
            cycle[k, section] = (Rotation.from_rotvec(cycle[k, section]) * Rotation.from_rotvec(weight * correction)).as_rotvec()
    return WalkingClip(cycle.astype(np.float32), fps, float(speed), str(path.resolve()),
                       hashlib.sha256(path.read_bytes()).hexdigest(), start, end)


def standing_pose():
    """Relaxed arms-down SMPL pose, shared by stopped and starting pedestrians."""
    pose = np.zeros(69, dtype=np.float32)
    # SMPL body indices: L_Shoulder=16, R_Shoulder=17 (root excluded here).
    pose[(16-1)*3 + 2] = -1.25
    pose[(17-1)*3 + 2] = 1.25
    return pose


def animate_people(trajectories, clip, *, seed=142, blend_time_s=.25):
    """Generate poses on the exact saved clock, with independent seeded phases."""
    if not trajectories or not np.isfinite(blend_time_s) or blend_time_s <= 0:
        raise ValueError("animation requires people and a positive blend time")
    from CrowdSim.navdp.offline_dynamic_people import validate_people_trajectories
    times = trajectories[0].time_s
    validate_people_trajectories(trajectories, len(times))
    positions = np.stack([person.xy for person in trajectories], axis=1)
    distances = np.linalg.norm(np.diff(positions, axis=0), axis=-1)
    speeds = distances / np.diff(times)[:, None]
    speeds = np.concatenate([speeds, speeds[-1:]], axis=0)
    rng = np.random.default_rng(seed)
    phase = np.empty(positions.shape[:2], dtype=np.float64)
    phase[0] = rng.uniform(0, 1, len(trajectories))
    stride_m = clip.reference_speed_mps * clip.period_s
    phase[1:] = phase[0] + np.cumsum(distances / stride_m, axis=0)
    desired = np.clip((speeds - .04) / .30, 0, 1)
    weights = desired.copy()
    for k in range(1, len(times)):
        alpha = 1 - np.exp(-(times[k] - times[k-1]) / blend_time_s)
        weights[k] = weights[k-1] + alpha * (desired[k] - weights[k-1])
    walking = clip.sample(phase)
    idle = standing_pose().reshape(23, 3)
    # Quaternion interpolation avoids blending axis-angle discontinuities.
    poses = np.empty_like(walking)
    for joint in range(23):
        base = Rotation.from_rotvec(idle[joint])
        walk = Rotation.from_rotvec(walking[..., joint*3:joint*3+3].reshape(-1, 3))
        delta = (base.inv() * walk).as_rotvec() * weights.reshape(-1, 1)
        poses[..., joint*3:joint*3+3] = (base * Rotation.from_rotvec(delta)).as_rotvec().reshape(weights.shape + (3,))
    return {"people_body_pose": poses, "people_gait_phase": np.remainder(phase, 1).astype(np.float32),
            "people_walk_weight": weights.astype(np.float32),
            "people_motion_id": np.zeros(len(trajectories), dtype=np.int64),
            "people_motion_clip": {"source": clip.source, "sha256": clip.sha256,
                                   "start_frame": clip.start_frame, "end_frame": clip.end_frame,
                                   "reference_speed_mps": clip.reference_speed_mps,
                                   "period_s": clip.period_s, "seed": seed,
                                   "skeleton_adapter": "amass_shared_body21_to_smpl"}}
