"""Compare FLUX generators on fixed pedestrian-interaction observations.

Each ``--checkpoint NAME=PATH`` generates fresh candidates with identical
observation ids and random seeds. The interactive browser shows first-person
projection and camera-local 2-D trajectories for every model.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import random
import sys

import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from CrowdSim.flux.models.policy_adapter import load_flux_policy  # noqa: E402
from CrowdSim.flux.models.mode_conditioning import (  # noqa: E402
    create_mode_conditioned_policy,
    generate_all_modes_from_inputs,
    load_mode_checkpoint,
)
from CrowdSim.flux.models.trajectory_modes import MODE_COUNT, mode_name  # noqa: E402
from CrowdSim.flux.rewards.teacher_reward import score_pedestrian_proximity_numpy  # noqa: E402
from CrowdSim.fluxpref import validate_v2_preference_payload  # noqa: E402
from CrowdSim.fluxpref.visualization import (  # noqa: E402
    candidate_colors,
    draw_camera_candidate_overlay,
)
from CrowdSim.utils.config_loader import cfg_path  # noqa: E402
from CrowdSim.utils.map_metadata import load_occupancy_map_metadata  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument(
        "--checkpoint", action="append", default=[], metavar="NAME=PATH",
        help="Repeat for official, SFT and GRPO checkpoints.",
    )
    parser.add_argument(
        "--explicit-mode-checkpoint", action="append", default=[],
        metavar="NAME=PATH",
        help="Repeat for explicit models; generates one candidate per mode.",
    )
    parser.add_argument(
        "--explicit-candidates-per-mode", type=int, default=1,
        help="Number of candidates generated for each explicit mode.",
    )
    parser.add_argument("--flux-root", default="FLUX")
    parser.add_argument("--normalization-config", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--candidates", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--max-observations", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--observation", type=int, default=0)
    parser.add_argument("--input-color", choices=("bgr", "rgb"), default="bgr")
    parser.add_argument("--safety-distance", type=float, default=3.0)
    parser.add_argument("--output-dir", default="output/flux_generation_eval")
    parser.add_argument("--horizontal-fov-deg", type=float, default=90.0)
    parser.add_argument("--camera-height-m", type=float, default=0.6)
    parser.add_argument(
        "--map-path", default="CrowdSim/maps/newmap.yaml",
        help="Occupancy-map YAML or image drawn behind the local 2-D trajectories.",
    )
    parser.add_argument(
        "--map-stride", type=int, default=2,
        help="Draw every Nth occupied map pixel to keep the interactive browser fast.",
    )
    return parser.parse_args()


def _checkpoints(
    values: list[str], *, existing_names: set[str] | None = None,
) -> list[tuple[str, Path]]:
    parsed = []
    names = set(existing_names or ())
    for value in values:
        if "=" not in value:
            raise ValueError(f"Checkpoint must be NAME=PATH, got {value!r}")
        name, raw_path = value.split("=", 1)
        name = name.strip()
        if not name or name in names:
            raise ValueError(f"Invalid or duplicate checkpoint name {name!r}")
        path = cfg_path(raw_path, PROJECT_ROOT)
        if not path.is_file():
            raise FileNotFoundError(path)
        names.add(name)
        parsed.append((name, path))
    return parsed


def _autocast(device: torch.device):
    if device.type != "cuda":
        return nullcontext()
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.autocast(device_type="cuda", dtype=dtype)


def _world_robot_trajectories(payload: dict, observation: int, trajectories: np.ndarray):
    camera_xy = payload["world_camera_position_xy"][observation].float().numpy()
    camera_yaw = float(payload["world_camera_yaw"][observation])
    robot_xy = payload["world_robot_xy"][observation].float().numpy()
    cosine, sine = np.cos(camera_yaw), np.sin(camera_yaw)
    delta = camera_xy - robot_xy
    mount_x = cosine * delta[0] + sine * delta[1]
    mount_y = -sine * delta[0] + cosine * delta[1]
    local_x, local_y = trajectories[..., 0], trajectories[..., 1]
    camera_world_x = camera_xy[0] + cosine * local_x - sine * local_y
    camera_world_y = camera_xy[1] + sine * local_x + cosine * local_y
    yaw = camera_yaw + trajectories[..., 2]
    return np.stack((
        camera_world_x - np.cos(yaw) * mount_x + np.sin(yaw) * mount_y,
        camera_world_y - np.sin(yaw) * mount_x - np.cos(yaw) * mount_y,
    ), axis=-1).astype(np.float32)


def _score_observation(payload, observation, trajectories, safety_distance):
    visible = payload["visible_pedestrian_mask"][observation].bool().numpy()
    people = payload["world_pedestrian_xy"][observation].float().numpy()[visible]
    velocities = payload["world_pedestrian_velocity_xy"][observation].float().numpy()[visible]
    world_robot = _world_robot_trajectories(payload, observation, trajectories)
    quality, clearance = score_pedestrian_proximity_numpy(
        people, velocities, world_robot,
        prediction_dt=float(payload["camera_local_trajectory_prediction_dt"]),
        safety_distance=float(safety_distance), risk_weight=10.0,
    )
    return quality, clearance


@torch.inference_mode()
def generate_model(policy, payload, observation_ids, args, device):
    trajectory_chunks = []
    clearance_chunks = []
    for start in range(0, len(observation_ids), args.batch_size):
        ids = observation_ids[start : start + args.batch_size]
        index = torch.as_tensor(ids, dtype=torch.long)
        camera_images = payload["camera_rgb_history"][index].float().div(255).numpy()
        camera_depths = payload["camera_depth"][index].float().numpy()
        camera_goals = payload["camera_point_goal"][index].float().numpy()
        with _autocast(device):
            rgbd = policy.rgbd_encoder(camera_images, camera_depths)
            goal_embedding = policy.point_encoder(
                torch.as_tensor(camera_goals, device=device)
            ).unsqueeze(1)
            repeated_rgbd = torch.repeat_interleave(rgbd, args.candidates, dim=0)
            repeated_goal = torch.repeat_interleave(
                goal_embedding, args.candidates, dim=0
            )
            actions = policy._sample_ode_euler_grad(
                repeated_goal, repeated_rgbd, num_steps=policy.cfm_num_steps
            )
            trajectories_tensor = torch.cumsum(
                policy.denormalize_action_tensor(actions) / 4.0, dim=1
            ).reshape(len(ids), args.candidates, policy.predict_size, 3)
            short = trajectories_tensor[:, :, -1, :2].norm(dim=-1) < 0.5
            trajectories_tensor[short] *= trajectories_tensor.new_tensor(
                [0.0, 0.0, 1.0]
            )
            trajectories = trajectories_tensor.float().cpu().numpy()
        clearances = []
        for local, observation in enumerate(ids):
            _, clearance = _score_observation(
                payload, observation, trajectories[local], args.safety_distance
            )
            clearances.append(clearance)
        trajectory_chunks.append(trajectories)
        clearance_chunks.append(np.stack(clearances))
        completed = min(start + len(ids), len(observation_ids))
        if start == 0 or completed == len(observation_ids) or completed % 20 == 0:
            print(f"[FluxGeneration] generated {completed:,}/{len(observation_ids):,}")
    return np.concatenate(trajectory_chunks), np.concatenate(clearance_chunks)


@torch.inference_mode()
def generate_explicit_modes(model, payload, observation_ids, args, device):
    trajectory_chunks, clearance_chunks = [], []
    for start in range(0, len(observation_ids), args.batch_size):
        ids = observation_ids[start : start + args.batch_size]
        index = torch.as_tensor(ids, dtype=torch.long)
        images = payload["camera_rgb_history"][index].float().div(255).numpy()
        depths = payload["camera_depth"][index].float().numpy()
        goals = payload["camera_point_goal"][index].float().numpy()
        with _autocast(device):
            candidates_per_mode = int(args.explicit_candidates_per_mode)
            if candidates_per_mode <= 0:
                raise ValueError("explicit-candidates-per-mode must be positive")
            trajectories_tensor = generate_all_modes_from_inputs(
                model, images, depths, goals,
                candidates_per_mode=candidates_per_mode,
            ).reshape(
                len(ids), MODE_COUNT * candidates_per_mode,
                model.predict_size, 3,
            )
            short = trajectories_tensor[:, :, -1, :2].norm(dim=-1) < 0.5
            trajectories_tensor[short] *= trajectories_tensor.new_tensor(
                [0.0, 0.0, 1.0]
            )
            trajectories = trajectories_tensor.float().cpu().numpy()
        clearances = []
        for local, observation in enumerate(ids):
            _, clearance = _score_observation(
                payload, observation, trajectories[local], args.safety_distance
            )
            clearances.append(clearance)
        trajectory_chunks.append(trajectories)
        clearance_chunks.append(np.stack(clearances))
        completed = min(start + len(ids), len(observation_ids))
        if start == 0 or completed == len(observation_ids) or completed % 20 == 0:
            print(f"[FluxGeneration] generated {completed:,}/{len(observation_ids):,}")
    return np.concatenate(trajectory_chunks), np.concatenate(clearance_chunks)


def generation_metrics(trajectories, clearance, goals):
    endpoint = trajectories[:, :, -1, :2]
    displacement = np.linalg.norm(endpoint, axis=-1)
    increments = np.diff(
        trajectories[..., :2], axis=2,
        prepend=np.zeros_like(trajectories[:, :, :1, :2]),
    )
    arc_length = np.linalg.norm(increments, axis=-1).sum(axis=2)
    start_distance = np.linalg.norm(goals[:, None, :2], axis=-1)
    final_goal_distance = np.linalg.norm(goals[:, None, :2] - endpoint, axis=-1)
    progress = start_distance - final_goal_distance
    centered = endpoint - endpoint.mean(axis=1, keepdims=True)
    spread = np.linalg.norm(centered, axis=-1).mean(axis=1)
    return {
        "observations": int(len(trajectories)),
        "candidates": int(trajectories.shape[1]),
        "mean_candidate_clearance_m": float(clearance.mean()),
        "mean_best_of_n_clearance_m": float(clearance.max(axis=1).mean()),
        "mean_final_displacement_m": float(displacement.mean()),
        "mean_arc_length_m": float(arc_length.mean()),
        "mean_goal_progress_m": float(progress.mean()),
        "candidate_endpoint_spread_m": float(spread.mean()),
    }


def _camera_people(payload, observation):
    visible = payload["visible_pedestrian_mask"][observation].bool().numpy()
    people = payload["world_pedestrian_xy"][observation].float().numpy()[visible]
    velocity = payload["world_pedestrian_velocity_xy"][observation].float().numpy()[visible]
    camera_xy = payload["world_camera_position_xy"][observation].float().numpy()
    yaw = float(payload["world_camera_yaw"][observation])
    cosine, sine = np.cos(yaw), np.sin(yaw)
    delta = people - camera_xy[None]
    local = np.stack((cosine * delta[:, 0] + sine * delta[:, 1],
                      -sine * delta[:, 0] + cosine * delta[:, 1]), axis=-1)
    local_velocity = np.stack((cosine * velocity[:, 0] + sine * velocity[:, 1],
                               -sine * velocity[:, 0] + cosine * velocity[:, 1]), axis=-1)
    return local, local_velocity


def _load_world_obstacles(map_path: str | None, stride: int) -> np.ndarray:
    """Return occupied map-cell centers in world XY coordinates."""
    if not map_path:
        return np.empty((0, 2), dtype=np.float32)
    metadata = load_occupancy_map_metadata(cfg_path(map_path, PROJECT_ROOT))
    image = np.asarray(Image.open(metadata.image_path).convert("L"), dtype=np.uint8)
    occupied_y, occupied_x = np.nonzero(image < metadata.free_threshold)
    step = max(1, int(stride))
    occupied_x, occupied_y = occupied_x[::step], occupied_y[::step]
    height = image.shape[0]
    world_x = metadata.origin_xy[0] + occupied_x * metadata.resolution
    world_y = metadata.origin_xy[1] + (height - 1 - occupied_y) * metadata.resolution
    points = np.stack((world_x, world_y), axis=-1).astype(np.float32)
    print(
        f"[FluxGeneration] map={metadata.image_path} "
        f"occupied_points={len(points):,} stride={step}"
    )
    return points


def _world_points_to_camera_local(
    world_points: np.ndarray, camera_xy: np.ndarray, camera_yaw: float,
) -> np.ndarray:
    """Transform world XY points into camera-local forward-left coordinates."""
    delta = world_points - np.asarray(camera_xy, dtype=np.float32)[None]
    cosine, sine = np.cos(camera_yaw), np.sin(camera_yaw)
    return np.stack(
        (
            cosine * delta[:, 0] + sine * delta[:, 1],
            -sine * delta[:, 0] + cosine * delta[:, 1],
        ),
        axis=-1,
    )


class GenerationBrowser:
    def __init__(self, payload, observation_ids, results, metrics, args):
        import matplotlib.pyplot as plt
        self.plt, self.payload, self.ids = plt, payload, observation_ids
        self.results, self.metrics, self.args = results, metrics, args
        self.world_obstacles = _load_world_obstacles(args.map_path, args.map_stride)
        self.index = min(max(int(args.observation), 0), len(observation_ids) - 1)
        self.figure, axes = plt.subplots(
            len(results), 2, figsize=(15, 5 * len(results)), squeeze=False,
            constrained_layout=True,
        )
        self.axes = axes
        self.figure.canvas.mpl_connect("key_press_event", self._key)
        self.draw()

    def _rgb(self, observation):
        image = self.payload["camera_rgb_history"][observation, -1].numpy()[..., :3]
        return image[..., ::-1] if self.args.input_color == "bgr" else image

    def draw(self):
        observation = self.ids[self.index]
        goal = self.payload["camera_point_goal"][observation].float().numpy()
        people, velocity = _camera_people(self.payload, observation)
        camera_xy = self.payload["world_camera_position_xy"][observation].float().numpy()
        camera_yaw = float(self.payload["world_camera_yaw"][observation])
        local_obstacles = _world_points_to_camera_local(
            self.world_obstacles, camera_xy, camera_yaw
        )
        prediction_dt = float(self.payload["camera_local_trajectory_prediction_dt"])
        times = np.arange(1, 25, dtype=np.float32) * prediction_dt
        for row, (name, result) in enumerate(self.results.items()):
            ax_rgb, ax_xy = self.axes[row]
            ax_rgb.clear(); ax_xy.clear()
            trajectories = result["trajectories"][self.index]
            clearance = result["clearance"][self.index]
            best = int(clearance.argmax())
            plot_x = np.concatenate((trajectories[..., 0].reshape(-1), [0.0, goal[0]]))
            plot_y = np.concatenate((trajectories[..., 1].reshape(-1), [0.0, goal[1]]))
            x_margin = max(1.0, 0.08 * float(np.ptp(plot_x)))
            y_margin = max(1.0, 0.08 * float(np.ptp(plot_y)))
            x_limits = (float(plot_x.min() - x_margin), float(plot_x.max() + x_margin))
            y_limits = (float(plot_y.min() - y_margin), float(plot_y.max() + y_margin))
            obstacle_mask = (
                (local_obstacles[:, 0] >= x_limits[0])
                & (local_obstacles[:, 0] <= x_limits[1])
                & (local_obstacles[:, 1] >= y_limits[0])
                & (local_obstacles[:, 1] <= y_limits[1])
            )
            visible_obstacles = local_obstacles[obstacle_mask]
            ax_xy.scatter(
                visible_obstacles[:, 0], visible_obstacles[:, 1],
                s=5, marker="s", color="#566573", alpha=0.42,
                linewidths=0, label="static obstacle", zorder=0,
            )
            draw_camera_candidate_overlay(
                ax_rgb, self._rgb(observation), trajectories,
                emphasized_candidates=(best,), candidate_tags={best: "SAFEST"},
                horizontal_fov_deg=self.args.horizontal_fov_deg,
                camera_height_m=self.args.camera_height_m,
            )
            if result.get("candidate_labels"):
                labels = ", ".join(
                    f"c{index}={label}"
                    for index, label in enumerate(result["candidate_labels"])
                )
                ax_rgb.text(
                    0.01, 0.01, labels, transform=ax_rgb.transAxes,
                    fontsize=7, color="white", backgroundcolor="black",
                    verticalalignment="bottom", wrap=True,
                )
            ax_rgb.set_title(f"{name}: candidates projected onto RGB")
            colors = candidate_colors(len(trajectories))
            for candidate, path in enumerate(trajectories):
                ax_xy.plot(path[:, 0], path[:, 1], color=colors[candidate],
                           linewidth=3.0 if candidate == best else 1.2,
                           alpha=1.0 if candidate == best else 0.7)
            ax_xy.scatter([0], [0], marker="s", color="black", label="camera")
            ax_xy.scatter([goal[0]], [goal[1]], marker="*", s=130,
                          color="#f1c40f", edgecolor="black", label="goal")
            for person, person_velocity in zip(people, velocity):
                future = person[None] + times[:, None] * person_velocity[None]
                ax_xy.scatter([person[0]], [person[1]], color="#c0392b", s=55)
                ax_xy.plot(future[:, 0], future[:, 1], "--", color="#c0392b", alpha=0.8)
            ax_xy.set_aspect("equal", adjustable="box")
            ax_xy.set_xlim(*x_limits); ax_xy.set_ylim(*y_limits)
            ax_xy.grid(alpha=0.25)
            ax_xy.set_xlabel("forward x [m]"); ax_xy.set_ylabel("left y [m]")
            ax_xy.set_title(
                f"{name}: 2-D local trajectories | safest={clearance[best]:.2f}m\n"
                f"safe rate={(clearance >= self.args.safety_distance).mean():.1%}, "
                f"dataset observation={observation}"
            )
        self.figure.suptitle(
            f"Fixed FLUX generation benchmark {self.index + 1}/{len(self.ids)} | "
            "Left/Right, PgUp/PgDn, Home/End, R, Q",
            fontsize=14,
        )
        self.figure.canvas.draw_idle()

    def _key(self, event):
        key = str(event.key).lower()
        if key in ("q", "escape"):
            self.plt.close(self.figure); return
        if key in ("right", "d", "n"): self.index = min(len(self.ids) - 1, self.index + 1)
        elif key in ("left", "a", "p"): self.index = max(0, self.index - 1)
        elif key == "pagedown": self.index = min(len(self.ids) - 1, self.index + 10)
        elif key == "pageup": self.index = max(0, self.index - 10)
        elif key == "home": self.index = 0
        elif key == "end": self.index = len(self.ids) - 1
        elif key == "r": self.index = random.randrange(len(self.ids))
        else: return
        self.draw()


def main() -> None:
    args = parse_args()
    checkpoints = _checkpoints(args.checkpoint)
    explicit_checkpoints = _checkpoints(
        args.explicit_mode_checkpoint,
        existing_names={name for name, _ in checkpoints},
    )
    if not checkpoints and not explicit_checkpoints:
        raise ValueError(
            "Provide --checkpoint or --explicit-mode-checkpoint"
        )
    dataset_path = cfg_path(args.dataset, PROJECT_ROOT)
    payload = torch.load(
        str(dataset_path), map_location="cpu", weights_only=False, mmap=True
    )
    validate_v2_preference_payload(payload)
    count = len(payload["camera_point_goal"])
    maximum = count if args.max_observations <= 0 else min(count, args.max_observations)
    rng = np.random.default_rng(args.seed)
    observation_ids = sorted(rng.choice(count, size=maximum, replace=False).tolist())
    device = torch.device(args.device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    results, all_metrics = {}, {}
    for name, checkpoint in checkpoints:
        print(f"[FluxGeneration] loading {name}: {checkpoint}")
        policy = load_flux_policy(
            checkpoint, cfg_path(args.flux_root, PROJECT_ROOT), device=str(device),
            cfm_steps=5, temporal_depth=16,
            normalization_config=args.normalization_config,
        )
        torch.manual_seed(args.seed)
        if device.type == "cuda": torch.cuda.manual_seed_all(args.seed)
        trajectories, clearance = generate_model(
            policy, payload, observation_ids, args, device
        )
        metrics = generation_metrics(
            trajectories, clearance,
            payload["camera_point_goal"][observation_ids].float().numpy(),
        )
        results[name] = {"trajectories": trajectories, "clearance": clearance}
        all_metrics[name] = metrics
        print(f"[FluxGeneration] {name}: {metrics}")
        del policy
        if device.type == "cuda": torch.cuda.empty_cache()
    mode_labels = [
        mode_name(mode)
        for mode in range(MODE_COUNT)
        for _ in range(int(args.explicit_candidates_per_mode))
    ]
    for name, checkpoint in explicit_checkpoints:
        print(f"[FluxGeneration] loading explicit {name}: {checkpoint}")
        model = create_mode_conditioned_policy(
            cfg_path(args.flux_root, PROJECT_ROOT), device=str(device),
            integration_steps=5,
            normalization_config=args.normalization_config,
        ).to(device)
        report = load_mode_checkpoint(model, checkpoint)
        print(f"[FluxGeneration] explicit load report: {report}")
        model.eval()
        torch.manual_seed(args.seed)
        if device.type == "cuda": torch.cuda.manual_seed_all(args.seed)
        trajectories, clearance = generate_explicit_modes(
            model, payload, observation_ids, args, device
        )
        metrics = generation_metrics(
            trajectories, clearance,
            payload["camera_point_goal"][observation_ids].float().numpy(),
        )
        results[name] = {
            "trajectories": trajectories,
            "clearance": clearance,
            "candidate_labels": mode_labels,
        }
        all_metrics[name] = metrics
        print(f"[FluxGeneration] {name}: {metrics}")
        del model
        if device.type == "cuda": torch.cuda.empty_cache()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics.json").write_text(
        json.dumps(all_metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    torch.save({
        "dataset": str(dataset_path), "observation_ids": observation_ids,
        "models": {name: {
            "trajectories": torch.from_numpy(value["trajectories"]),
            "clearance": torch.from_numpy(value["clearance"]),
        } for name, value in results.items()}, "metrics": all_metrics,
    }, output_dir / "generation_results.pt")
    print(f"[FluxGeneration] saved {output_dir}")
    browser = GenerationBrowser(payload, observation_ids, results, all_metrics, args)
    browser.plt.show()


if __name__ == "__main__":
    main()
