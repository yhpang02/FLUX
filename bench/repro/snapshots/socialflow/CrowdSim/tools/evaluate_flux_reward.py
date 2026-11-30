"""Interactively inspect a trained FLUX reward model on preference data.

The reward model first scores the selected dataset observations. A Matplotlib
window then shows RGB, depth, camera-local candidates, teacher quality, learned
reward scores, and the teacher/reward selections.

Keyboard
--------
Left/Right or A/D: previous/next observation.
PageUp/PageDown: jump 10 observations. Home/End: first/last observation.
R: random observation. Q or Escape: quit.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path
import random
import sys
from typing import Any

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from CrowdSim.fluxpref import validate_v2_preference_payload  # noqa: E402
from CrowdSim.fluxpref.reward_model import (  # noqa: E402
    load_goal_conditioned_reward_model,
    validate_reward_checkpoint,
)
from CrowdSim.fluxpref.visualization import (  # noqa: E402
    candidate_colors,
    draw_camera_candidate_overlay,
    style_candidate_tick_labels,
)
from CrowdSim.utils.config_loader import cfg_path, load_config  # noqa: E402


DEFAULT_COMPONENT_NAMES = (
    "world_pedestrian_min_distance",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--dataset", required=True, help="preference .pt")
    parser.add_argument("--checkpoint", required=True, help="reward_best.pt")
    parser.add_argument("--device", default=None)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument(
        "--max-observations",
        type=int,
        default=0,
        help="score only the first N observations; 0 scores the whole dataset",
    )
    parser.add_argument(
        "--observation",
        type=int,
        default=0,
        help="initial zero-based observation",
    )
    parser.add_argument("--input-color", choices=("bgr", "rgb"), default="bgr")
    parser.add_argument("--flux-root", default=None)
    parser.add_argument("--integration-steps", type=int, default=None)
    parser.add_argument("--normalization-config", default=None)
    parser.add_argument(
        "--horizontal-fov-deg", type=float, default=90.0,
        help="horizontal FOV used to project camera-local trajectories onto RGB",
    )
    parser.add_argument(
        "--camera-height-m", type=float, default=0.6,
        help="camera height above the trajectory ground plane",
    )
    parser.add_argument("--source-image-height", type=int, default=480)
    parser.add_argument("--source-image-width", type=int, default=640)
    return parser.parse_args()


def _autocast(device: torch.device):
    if device.type != "cuda":
        return nullcontext()
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.autocast(device_type="cuda", dtype=dtype)


def prediction_metrics(
    reward_scores: np.ndarray,
    teacher_quality: np.ndarray,
    pairs: np.ndarray,
    observation_ids: list[int],
    observation_count: int,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Compute direct pair and top-1 agreement for the scored observations."""
    reward_scores = np.asarray(reward_scores, dtype=np.float64)
    teacher_quality = np.asarray(teacher_quality, dtype=np.float64)
    if reward_scores.shape != teacher_quality.shape:
        raise ValueError(
            f"reward/teacher shapes differ: {reward_scores.shape} vs "
            f"{teacher_quality.shape}"
        )

    mapping = np.full(int(observation_count), -1, dtype=np.int64)
    mapping[np.asarray(observation_ids, dtype=np.int64)] = np.arange(
        len(observation_ids), dtype=np.int64
    )
    local_pair_observations = mapping[pairs[:, 0].astype(np.int64)]
    pair_mask = local_pair_observations >= 0
    selected_pairs = pairs[pair_mask]
    local_pair_observations = local_pair_observations[pair_mask]
    pair_accuracy_by_observation = np.full(len(observation_ids), np.nan)
    if len(selected_pairs):
        first = selected_pairs[:, 1].astype(np.int64)
        second = selected_pairs[:, 2].astype(np.int64)
        labels = selected_pairs[:, 3].astype(bool)
        logits = (
            reward_scores[local_pair_observations, first]
            - reward_scores[local_pair_observations, second]
        )
        pair_correct = (logits > 0.0) == labels
        pair_accuracy = float(pair_correct.mean())
        for local_observation in np.unique(local_pair_observations):
            rows = local_pair_observations == local_observation
            pair_accuracy_by_observation[local_observation] = pair_correct[rows].mean()
    else:
        pair_accuracy = None

    reward_selected = reward_scores.argmax(axis=1)
    teacher_selected = teacher_quality.argmax(axis=1)
    rows = np.arange(len(reward_scores))
    teacher_regret = (
        teacher_quality[rows, teacher_selected]
        - teacher_quality[rows, reward_selected]
    )
    metrics = {
        "observations": int(len(observation_ids)),
        "candidates_per_observation": int(reward_scores.shape[1]),
        "pairs": int(len(selected_pairs)),
        "pair_accuracy": pair_accuracy,
        "top1_agreement": float((reward_selected == teacher_selected).mean()),
        "mean_teacher_regret": float(teacher_regret.mean()),
    }
    diagnostics = {
        "reward_selected": reward_selected,
        "teacher_selected": teacher_selected,
        "teacher_regret": teacher_regret,
        "pair_accuracy": pair_accuracy_by_observation,
    }
    return metrics, diagnostics


def navigation_target(
    current: int, key: str, count: int, *, random_index: int | None = None
) -> int:
    """Resolve a browser key into a clamped local observation index."""
    if count <= 0:
        raise ValueError("count must be positive")
    if key in ("left", "a", "p"):
        return max(0, current - 1)
    if key in ("right", "d", "n"):
        return min(count - 1, current + 1)
    if key == "pageup":
        return max(0, current - 10)
    if key == "pagedown":
        return min(count - 1, current + 10)
    if key == "home":
        return 0
    if key == "end":
        return count - 1
    if key == "r" and random_index is not None:
        return min(max(int(random_index), 0), count - 1)
    return current


def _camera_arrays(payload: dict, observation_ids: list[int]):
    index = torch.as_tensor(observation_ids, dtype=torch.long)
    camera_images = payload["camera_rgb_history"][index].float().div(255).numpy()
    camera_depths = payload["camera_depth"][index].float().numpy()
    return camera_images, camera_depths


@torch.inference_mode()
def score_dataset(
    model,
    payload: dict,
    observation_ids: list[int],
    *,
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    chunks = []
    total = len(observation_ids)
    for start in range(0, total, batch_size):
        ids = observation_ids[start : start + batch_size]
        index = torch.as_tensor(ids, dtype=torch.long)
        camera_images, camera_depths = _camera_arrays(payload, ids)
        with _autocast(device):
            scores = model.score_candidates(
                camera_images,
                camera_depths,
                payload["camera_point_goal"][index],
                payload["camera_local_candidate_actions"][index],
            )
        chunks.append(scores.detach().float().cpu())
        completed = min(start + len(ids), total)
        if start == 0 or completed == total or completed % 100 == 0:
            print(f"[FluxRewardBrowser] scored {completed:,}/{total:,}")
    return torch.cat(chunks)


def _resolve_model_settings(args: argparse.Namespace, checkpoint: dict[str, Any]):
    training_config = checkpoint.get("config")
    if not isinstance(training_config, dict):
        raise ValueError("Reward checkpoint is missing its training config")
    environment_path = training_config.get("collect", {}).get("env_config")
    environment_config = (
        load_config(cfg_path(environment_path, PROJECT_ROOT))
        if environment_path is not None
        else {}
    )
    model_config = environment_config.get("model", {})
    flux_root = cfg_path(
        args.flux_root or model_config.get("flux_root", "FLUX"), PROJECT_ROOT
    )
    integration_steps = int(
        args.integration_steps
        if args.integration_steps is not None
        else model_config.get("cfm_steps", model_config.get("integration_steps", 5))
    )
    normalization_value = (
        args.normalization_config
        if args.normalization_config is not None
        else model_config.get("normalization_config")
    )
    normalization_config = (
        cfg_path(normalization_value, PROJECT_ROOT) if normalization_value else None
    )
    return flux_root, integration_steps, normalization_config


class FluxRewardBrowser:
    def __init__(
        self,
        payload: dict,
        observation_ids: list[int],
        reward_scores: np.ndarray,
        teacher_quality: np.ndarray,
        metrics: dict[str, Any],
        diagnostics: dict[str, np.ndarray],
        *,
        initial_observation: int,
        input_color: str,
        horizontal_fov_deg: float = 90.0,
        camera_height_m: float = 0.6,
        source_image_shape: tuple[int, int] = (480, 640),
    ) -> None:
        import matplotlib.pyplot as plt

        self.plt = plt
        self.payload = payload
        self.observation_ids = observation_ids
        self.reward_scores = reward_scores
        self.teacher_quality = teacher_quality
        self.metrics = metrics
        self.diagnostics = diagnostics
        self.input_color = input_color
        self.horizontal_fov_deg = float(horizontal_fov_deg)
        self.camera_height_m = float(camera_height_m)
        self.source_image_shape = tuple(map(int, source_image_shape))
        self.local_index = observation_ids.index(initial_observation)

        self.figure = plt.figure(figsize=(18, 10), constrained_layout=True)
        grid = self.figure.add_gridspec(2, 3, height_ratios=(1.0, 1.1))
        self.axes = [
            self.figure.add_subplot(grid[row, column])
            for row in range(2)
            for column in range(3)
        ]
        self.figure.canvas.mpl_connect("key_press_event", self._on_key)
        self._draw()

    def _rgb(self, observation: int) -> np.ndarray:
        image = self.payload["camera_rgb_history"][
            observation, -1
        ].cpu().numpy()[..., :3]
        return image[..., ::-1] if self.input_color == "bgr" else image

    def _depth(self, observation: int) -> np.ndarray:
        depth = self.payload["camera_depth"][observation].float().cpu().numpy()
        return depth[..., 0] if depth.ndim == 3 and depth.shape[-1] == 1 else depth

    def _interaction_audit(self, observation: int) -> str | None:
        if "visible_pedestrian_mask" not in self.payload:
            return None
        visible_count = int(
            self.payload["visible_pedestrian_mask"][observation].sum()
        )
        components = self.payload["world_score_components"][observation].float()
        if "rear_passing_class" in self.payload.get("component_names", ()):
            classes = components[:, 0]
            rear = int((classes > 0).sum())
            front = int((classes < 0).sum())
            invalid = int((classes == 0).sum())
            return (
                f"visible pedestrians={visible_count} active crossings: "
                f"rear={rear} front={front} invalid={invalid}"
            )
        teacher_min = float(components[:, 0].min())
        return (
            f"visible pedestrians={visible_count} "
            f"closest predicted candidate interaction={teacher_min:.2f}m"
        )

    def _world_to_camera(self, points: np.ndarray, observation: int) -> np.ndarray:
        camera_xy = self.payload["world_camera_position_xy"][
            observation
        ].float().cpu().numpy()
        yaw = float(self.payload["world_camera_yaw"][observation])
        delta = np.asarray(points, dtype=np.float32) - camera_xy
        cosine, sine = np.cos(yaw), np.sin(yaw)
        return np.stack((
            cosine * delta[..., 0] + sine * delta[..., 1],
            -sine * delta[..., 0] + cosine * delta[..., 1],
        ), axis=-1)

    def _draw_rear_passing_geometry(
        self,
        axis,
        observation: int,
        components: np.ndarray,
        selected_candidates: set[int],
        colors: list,
    ) -> None:
        if "rear_passing_class" not in self.payload.get("component_names", ()):
            return
        visible = self.payload["visible_pedestrian_mask"][
            observation
        ].bool().cpu().numpy()
        people = self.payload["world_pedestrian_xy"][
            observation
        ].float().cpu().numpy()
        velocity = self.payload["world_pedestrian_velocity_xy"][
            observation
        ].float().cpu().numpy()
        horizon = self.payload["world_robot_candidate_trajectories_xy"].shape[2]
        dt = float(self.payload["camera_local_trajectory_prediction_dt"])
        for person in np.flatnonzero(visible):
            speed = float(np.linalg.norm(velocity[person]))
            if speed < 0.2:
                continue
            forward = velocity[person] / speed
            current = people[person]
            rear_end = current - 2.0 * forward
            front_end = current + velocity[person] * (horizon * dt) + 2.0 * forward
            rear_local, current_local, front_local = self._world_to_camera(
                np.stack((rear_end, current, front_end)), observation
            )
            axis.plot(
                [rear_local[0], current_local[0]],
                [rear_local[1], current_local[1]],
                color="#1b9e77", linestyle="--", linewidth=2.0,
                label="pedestrian rear" if person == np.flatnonzero(visible)[0] else None,
                zorder=1,
            )
            axis.plot(
                [current_local[0], front_local[0]],
                [current_local[1], front_local[1]],
                color="#d95f02", linestyle="--", linewidth=2.0,
                label="pedestrian front" if person == np.flatnonzero(visible)[0] else None,
                zorder=1,
            )
            axis.annotate(
                "", xy=front_local, xytext=current_local,
                arrowprops={"arrowstyle": "->", "color": "#d95f02", "lw": 1.8},
            )
            axis.scatter(
                current_local[0], current_local[1], marker="P", s=65,
                color="#6a3d9a", edgecolor="black", linewidth=0.6, zorder=5,
            )
            axis.annotate(
                f"p{person}", current_local, color="#6a3d9a",
                fontsize=8, fontweight="bold",
            )

        world_paths = self.payload["world_robot_candidate_trajectories_xy"][
            observation
        ].float().cpu().numpy()
        for candidate in selected_candidates:
            crossing_class = int(np.sign(components[candidate, 0]))
            if crossing_class == 0:
                continue
            step = int(round(float(components[candidate, 5])))
            step = min(max(step, 0), world_paths.shape[1] - 1)
            point = self._world_to_camera(world_paths[candidate, step], observation)
            label = "REAR" if crossing_class > 0 else "FRONT"
            marker_color = "#1b9e77" if crossing_class > 0 else "#d95f02"
            axis.scatter(
                point[0], point[1], marker="X", s=95, color=marker_color,
                edgecolor="black", linewidth=0.8, zorder=7,
            )
            axis.annotate(
                f"c{candidate} {label}", point, color=colors[candidate],
                fontsize=8, fontweight="bold",
            )

    def _draw(self) -> None:
        for axis in self.axes:
            axis.clear()
        ax_rgb, ax_depth, ax_trajectory, ax_teacher, ax_reward, ax_components = (
            self.axes
        )
        local = self.local_index
        observation = self.observation_ids[local]
        reward_scores = self.reward_scores[local]
        teacher_quality = self.teacher_quality[local]
        reward_selected = int(self.diagnostics["reward_selected"][local])
        teacher_selected = int(self.diagnostics["teacher_selected"][local])
        trajectories = self.payload["camera_local_candidate_trajectories"][
            observation
        ].float().cpu().numpy()
        components = self.payload["world_score_components"][
            observation
        ].float().cpu().numpy()
        component_names = [
            str(value)
            for value in self.payload.get("component_names", DEFAULT_COMPONENT_NAMES)
        ]
        if len(component_names) != components.shape[-1]:
            component_names = list(DEFAULT_COMPONENT_NAMES)
        goal = self.payload["camera_point_goal"][observation].float().cpu().numpy()
        colors = candidate_colors(len(reward_scores))
        emphasized = {teacher_selected, reward_selected}
        if teacher_selected == reward_selected:
            candidate_tags = {teacher_selected: "T/R BEST"}
            candidate_linestyles = {}
        else:
            candidate_tags = {
                teacher_selected: "T BEST",
                reward_selected: "R BEST",
            }
            candidate_linestyles = {teacher_selected: "--"}

        draw_camera_candidate_overlay(
            ax_rgb,
            self._rgb(observation),
            trajectories,
            emphasized_candidates=emphasized,
            candidate_tags=candidate_tags,
            candidate_linestyles=candidate_linestyles,
            horizontal_fov_deg=self.horizontal_fov_deg,
            camera_height_m=self.camera_height_m,
            source_image_shape=self.source_image_shape,
        )
        ax_rgb.set_title("Candidates projected onto RGB | colors match charts")

        depth = self._depth(observation)
        valid_depth = depth[np.isfinite(depth) & (depth > 0)]
        vmax = (
            max(float(np.percentile(valid_depth, 98)), 1e-6)
            if len(valid_depth)
            else 1.0
        )
        ax_depth.imshow(depth, cmap="magma", vmin=0.0, vmax=vmax)
        ax_depth.set_title(f"Camera depth (display max {vmax:.2f} m)")
        ax_depth.axis("off")

        for candidate, path in enumerate(trajectories):
            if candidate in emphasized:
                ax_trajectory.plot(
                    path[:, 0], path[:, 1], color="black", alpha=0.8,
                    linewidth=5.2,
                    linestyle=candidate_linestyles.get(candidate, "-"),
                    zorder=3,
                )
            ax_trajectory.plot(
                path[:, 0], path[:, 1], color=colors[candidate],
                alpha=1.0 if candidate in emphasized else 0.68,
                linewidth=3.0 if candidate in emphasized else 1.25,
                linestyle=candidate_linestyles.get(candidate, "-"),
                zorder=4 if candidate in emphasized else 2,
            )
            ax_trajectory.annotate(
                f"c{candidate}", path[-1, :2], color=colors[candidate],
                fontsize=7,
                fontweight="bold" if candidate in emphasized else "normal",
            )
        for candidate, marker, label in (
            (teacher_selected, "s", "teacher"),
            (reward_selected, "o", "reward"),
        ):
            path = trajectories[candidate]
            ax_trajectory.scatter(
                path[-1, 0], path[-1, 1], color=colors[candidate],
                marker=marker, s=65, edgecolor="black", linewidth=1.0,
                label=f"{label}: c{candidate}", zorder=5,
            )
        ax_trajectory.scatter(0.0, 0.0, color="black", s=38, label="camera")
        ax_trajectory.scatter(
            goal[0], goal[1], color="#d4ac0d", marker="*", s=150, label="goal"
        )
        self._draw_rear_passing_geometry(
            ax_trajectory, observation, components, emphasized, colors
        )
        ax_trajectory.set_aspect("equal", adjustable="datalim")
        ax_trajectory.set_xlabel("camera forward (m)")
        ax_trajectory.set_ylabel("camera left (m)")
        ax_trajectory.set_title(
            "Candidate trajectories | green=rear, orange=front motion axis"
            if "rear_passing_class" in component_names
            else "Candidate trajectories"
        )
        ax_trajectory.grid(alpha=0.2)
        ax_trajectory.legend(fontsize=8)

        candidates = np.arange(len(teacher_quality))
        teacher_bars = ax_teacher.bar(
            candidates, teacher_quality, color=colors, alpha=0.9
        )
        teacher_bars[teacher_selected].set_edgecolor("black")
        teacher_bars[teacher_selected].set_linewidth(2.8)
        if reward_selected != teacher_selected:
            teacher_bars[reward_selected].set_edgecolor("black")
            teacher_bars[reward_selected].set_linewidth(1.2)
            teacher_bars[reward_selected].set_hatch("//")
        ax_teacher.bar_label(
            teacher_bars,
            labels=[f"{value:+.2f}" for value in teacher_quality],
            padding=2, rotation=90, fontsize=7,
        )
        ax_teacher.set_xticks(candidates)
        ax_teacher.set_xticklabels([f"c{candidate}" for candidate in candidates])
        style_candidate_tick_labels(
            ax_teacher, candidates, emphasized_candidates=(teacher_selected,)
        )
        ax_teacher.set_title(
            f"Teacher quality | BEST c{teacher_selected} bold"
        )
        ax_teacher.set_xlabel("candidate")
        ax_teacher.margins(y=0.15)
        ax_teacher.grid(axis="y", alpha=0.2)

        reward_bars = ax_reward.bar(
            candidates, reward_scores, color=colors, alpha=0.9
        )
        reward_bars[reward_selected].set_edgecolor("black")
        reward_bars[reward_selected].set_linewidth(2.8)
        if teacher_selected != reward_selected:
            reward_bars[teacher_selected].set_edgecolor("black")
            reward_bars[teacher_selected].set_linewidth(1.2)
            reward_bars[teacher_selected].set_hatch("//")
        ax_reward.bar_label(
            reward_bars,
            labels=[f"{value:+.2f}" for value in reward_scores],
            padding=2, rotation=90, fontsize=7,
        )
        ax_reward.set_xticks(candidates)
        ax_reward.set_xticklabels([f"c{candidate}" for candidate in candidates])
        style_candidate_tick_labels(
            ax_reward, candidates, emphasized_candidates=(reward_selected,)
        )
        ax_reward.set_title(
            f"Learned reward score | BEST c{reward_selected} bold"
        )
        ax_reward.set_xlabel("candidate")
        ax_reward.margins(y=0.15)
        ax_reward.grid(axis="y", alpha=0.2)

        positions = np.arange(len(component_names))
        width = 0.38
        ax_components.bar(
            positions - width / 2, components[teacher_selected], width,
            color=colors[teacher_selected], label=f"teacher c{teacher_selected}",
            hatch="//",
        )
        ax_components.bar(
            positions + width / 2, components[reward_selected], width,
            color=colors[reward_selected], label=f"reward c{reward_selected}",
        )
        ax_components.set_xticks(positions)
        ax_components.set_xticklabels(component_names, rotation=30, ha="right")
        ax_components.set_title("Selected trajectory components")
        ax_components.grid(axis="y", alpha=0.2)
        ax_components.legend(fontsize=8)

        local_pair_accuracy = self.diagnostics["pair_accuracy"][local]
        local_pair_text = (
            "n/a" if not np.isfinite(local_pair_accuracy)
            else f"{local_pair_accuracy:.1%}"
        )
        total_pair_accuracy = self.metrics["pair_accuracy"]
        total_pair_text = (
            "n/a" if total_pair_accuracy is None else f"{total_pair_accuracy:.1%}"
        )
        regret = self.diagnostics["teacher_regret"][local]
        interaction_audit = self._interaction_audit(observation)
        self.figure.suptitle(
            f"Observation {observation} ({local + 1}/{len(self.observation_ids)}) | "
            f"teacher=c{teacher_selected} reward=c{reward_selected} "
            f"regret={regret:.3f} local_pair_acc={local_pair_text} | "
            f"all_pair_acc={total_pair_text} top1={self.metrics['top1_agreement']:.1%}"
            + (f"\n{interaction_audit}" if interaction_audit else "")
            + "\n"
            "Left/Right or A/D browse   PgUp/PgDn +/-10   Home/End   "
            "R random   Q quit",
            fontsize=12,
        )
        self.figure.canvas.draw_idle()

    def _on_key(self, event) -> None:
        if event.key in ("q", "escape"):
            self.plt.close(self.figure)
            return
        supported = {
            "left", "right", "a", "d", "p", "n", "pageup", "pagedown",
            "home", "end", "r",
        }
        if event.key not in supported:
            return
        random_index = (
            random.randrange(len(self.observation_ids)) if event.key == "r" else None
        )
        self.local_index = navigation_target(
            self.local_index,
            event.key,
            len(self.observation_ids),
            random_index=random_index,
        )
        self._draw()

    def show(self) -> None:
        self.plt.show()


def evaluate(args: argparse.Namespace) -> None:
    if int(args.batch_size) <= 0:
        raise ValueError("batch-size must be positive")
    if int(args.max_observations) < 0:
        raise ValueError("max-observations cannot be negative")
    if not 0.0 < float(args.horizontal_fov_deg) < 180.0:
        raise ValueError("horizontal-fov-deg must be in (0, 180)")
    if float(args.camera_height_m) <= 0.0:
        raise ValueError("camera-height-m must be positive")
    if int(args.source_image_height) <= 0 or int(args.source_image_width) <= 0:
        raise ValueError("source image dimensions must be positive")

    dataset_path = Path(args.dataset).expanduser().resolve()
    checkpoint_path = Path(args.checkpoint).expanduser().resolve()
    payload = torch.load(
        dataset_path, map_location="cpu", weights_only=False, mmap=True
    )
    validate_v2_preference_payload(payload)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    validate_reward_checkpoint(checkpoint)
    dataset_teacher_schema = payload.get("teacher_schema")
    checkpoint_teacher_schema = checkpoint.get("teacher_schema")
    if dataset_teacher_schema != checkpoint_teacher_schema:
        raise ValueError(
            "Dataset/reward teacher_schema mismatch: "
            f"{dataset_teacher_schema!r} vs {checkpoint_teacher_schema!r}. "
            "Relabel the dataset or select the matching reward checkpoint."
        )
    dataset_dt = float(payload["camera_local_trajectory_prediction_dt"])
    checkpoint_dt = float(checkpoint["camera_local_trajectory_prediction_dt"])
    if not np.isclose(dataset_dt, checkpoint_dt, rtol=0.0, atol=1e-8):
        raise ValueError(
            f"Trajectory dt mismatch: dataset={dataset_dt}, checkpoint={checkpoint_dt}"
        )

    total_observations = len(payload["camera_rgb_history"])
    limit = int(args.max_observations) or total_observations
    observation_ids = list(range(min(limit, total_observations)))
    initial_observation = int(args.observation)
    if initial_observation not in observation_ids:
        raise ValueError(
            f"initial observation {initial_observation} is not in the scored range "
            f"[0,{len(observation_ids)})"
        )

    device = torch.device(
        args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    )
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    flux_root, integration_steps, normalization_config = _resolve_model_settings(
        args, checkpoint
    )
    model, _ = load_goal_conditioned_reward_model(
        checkpoint,
        flux_root=flux_root,
        device=device,
        integration_steps=integration_steps,
        normalization_config=normalization_config,
    )
    reward_scores = score_dataset(
        model,
        payload,
        observation_ids,
        batch_size=int(args.batch_size),
        device=device,
    ).numpy()
    index = torch.as_tensor(observation_ids, dtype=torch.long)
    teacher_quality = payload["candidate_quality"][index].float().numpy()
    metrics, diagnostics = prediction_metrics(
        reward_scores,
        teacher_quality,
        payload["pairs"].float().numpy(),
        observation_ids,
        total_observations,
    )
    print(
        f"[FluxRewardBrowser] observations={metrics['observations']:,} "
        f"pairs={metrics['pairs']:,} pair_accuracy={metrics['pair_accuracy']} "
        f"top1={metrics['top1_agreement']:.4f} "
        f"mean_regret={metrics['mean_teacher_regret']:.4f}"
    )
    FluxRewardBrowser(
        payload,
        observation_ids,
        reward_scores,
        teacher_quality,
        metrics,
        diagnostics,
        initial_observation=initial_observation,
        input_color=str(args.input_color),
        horizontal_fov_deg=float(args.horizontal_fov_deg),
        camera_height_m=float(args.camera_height_m),
        source_image_shape=(
            int(args.source_image_height), int(args.source_image_width)
        ),
    ).show()


def main() -> None:
    evaluate(parse_args())


if __name__ == "__main__":
    main()
