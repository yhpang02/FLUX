"""Visualize FLUX same-observation preference data collected by fluxpref.

Example::

    python CrowdSim/tools/visualize_flux_preferences.py \\
        --dataset output/fluxpref/data/online_preferences_YYYYMMDD_HHMMSS.pt \\
        --output-dir output/fluxpref/visualizations

The tool only reads the serialized preference payload. Isaac Sim and a FLUX
checkpoint are not required.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from CrowdSim.fluxpref import (  # noqa: E402
    PREFERENCE_SCHEMA,
    SUPPORTED_PREFERENCE_SCHEMAS,
    validate_v2_preference_payload,
)
from CrowdSim.fluxpref.visualization import (  # noqa: E402
    candidate_colors,
    draw_camera_candidate_overlay,
    style_candidate_tick_labels,
)


DEFAULT_COMPONENT_NAMES = (
    "world_pedestrian_min_distance",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, help="fluxpref preference .pt file")
    parser.add_argument(
        "--output-dir", default="output/fluxpref/visualizations",
        help="directory for PNGs and summary.json",
    )
    parser.add_argument(
        "--num-pairs", type=int, default=12,
        help="number of preference pairs to render; use 0 to render none",
    )
    parser.add_argument(
        "--pair-index", type=int, default=None,
        help="render one zero-based pair index instead of sampling pairs",
    )
    parser.add_argument(
        "--observation", type=int, default=None,
        help="render one observation without requiring a preference pair",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--input-color", choices=("bgr", "rgb"), default="bgr",
        help="channel order stored in rgb_history (online_collect defaults to BGR)",
    )
    parser.add_argument("--dpi", type=int, default=150)
    parser.add_argument(
        "--horizontal-fov-deg", type=float, default=90.0,
        help="horizontal FOV used to project camera-local trajectories onto RGB",
    )
    parser.add_argument(
        "--camera-height-m", type=float, default=0.6,
        help="camera height above the trajectory ground plane",
    )
    return parser.parse_args()


def _as_numpy(value) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def load_dataset(path: Path) -> dict:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a dictionary payload, got {type(payload).__name__}")
    if payload.get("schema") not in SUPPORTED_PREFERENCE_SCHEMAS:
        raise ValueError(
            f"Unsupported schema {payload.get('schema')!r}; "
            f"expected one of {sorted(SUPPORTED_PREFERENCE_SCHEMAS)!r}"
        )
    if payload.get("schema") == PREFERENCE_SCHEMA:
        validate_v2_preference_payload(payload)
    rgb_key = "camera_rgb_history" if "camera_rgb_history" in payload else "rgb_history"
    depth_key = "camera_depth" if "camera_depth" in payload else "depth"
    camera_point_goal_key = (
        "camera_point_goal" if "camera_point_goal" in payload else "point_goal"
    )
    camera_local_trajectory_key = (
        "camera_local_candidate_trajectories"
        if "camera_local_candidate_trajectories" in payload
        else "candidate_trajectories"
    )
    world_score_component_key = (
        "world_score_components"
        if "world_score_components" in payload else "score_components"
    )
    required = (
        rgb_key,
        depth_key,
        camera_point_goal_key,
        "candidate_quality",
        world_score_component_key,
        "pairs",
    )
    missing = [key for key in required if key not in payload]
    if missing:
        raise ValueError(f"Preference payload is missing fields: {missing}")

    payload["_viz_rgb_key"] = rgb_key
    payload["_viz_depth_key"] = depth_key
    payload["_viz_camera_point_goal_key"] = camera_point_goal_key
    payload["_viz_camera_local_trajectory_key"] = camera_local_trajectory_key
    payload["_viz_world_score_component_key"] = world_score_component_key
    observations = len(payload[rgb_key])
    quality = _as_numpy(payload["candidate_quality"])
    world_score_components = _as_numpy(payload[world_score_component_key])
    pairs = _as_numpy(payload["pairs"])
    if quality.ndim != 2 or quality.shape[0] != observations:
        raise ValueError(
            "candidate_quality must have shape [observations, candidates], "
            f"got {quality.shape} for {observations} observations"
        )
    component_count = len(payload.get("component_names", ()))
    if (
        world_score_components.shape[:2] != quality.shape
        or world_score_components.shape[-1] != component_count
    ):
        raise ValueError(
            "world_score_components must match candidate quality and component_names, "
            f"got {world_score_components.shape} versus quality {quality.shape}"
        )
    if pairs.size == 0:
        pairs = np.empty((0, 5), dtype=np.float32)
    if pairs.ndim != 2 or pairs.shape[1] != 5:
        raise ValueError(f"pairs must have shape [M, 5], got {pairs.shape}")
    if len(pairs):
        pair_ids = pairs[:, 0].astype(np.int64)
        candidate_ids = pairs[:, 1:3].astype(np.int64)
        if (
            pair_ids.min() < 0
            or pair_ids.max() >= observations
            or candidate_ids.min() < 0
            or candidate_ids.max() >= quality.shape[1]
        ):
            raise ValueError("pairs contain an out-of-range observation or candidate index")

    camera_local_candidate_trajectories = payload.get(
        camera_local_trajectory_key
    )
    if camera_local_candidate_trajectories is None:
        camera_local_candidate_actions = payload.get(
            "camera_local_candidate_actions", payload.get("candidate_raw_actions")
        )
        if camera_local_candidate_actions is None:
            raise ValueError("Payload needs candidate_trajectories or candidate_raw_actions")
        camera_local_candidate_trajectories = torch.cumsum(
            camera_local_candidate_actions.float() / 4.0, dim=-2
        )
        payload[camera_local_trajectory_key] = camera_local_candidate_trajectories

    trajectory_shape = tuple(
        _as_numpy(camera_local_candidate_trajectories).shape[:2]
    )
    if trajectory_shape != tuple(quality.shape):
        raise ValueError(
            "candidate_trajectories and candidate_quality disagree: "
            f"{trajectory_shape} versus {tuple(quality.shape)}"
        )
    return payload


def select_pair_indices(pairs: np.ndarray, count: int, seed: int) -> np.ndarray:
    """Select pairs across the margin distribution, deterministically."""
    if count <= 0 or len(pairs) == 0:
        return np.empty((0,), dtype=np.int64)
    if count >= len(pairs):
        return np.arange(len(pairs), dtype=np.int64)
    rng = np.random.default_rng(int(seed))
    order = np.argsort(pairs[:, 4])
    groups = np.array_split(order, min(4, len(order)))
    selected: list[int] = []
    for group in groups:
        if len(group):
            selected.append(int(rng.choice(group)))
    remaining = np.setdiff1d(order, np.asarray(selected, dtype=np.int64), assume_unique=False)
    if len(selected) < count:
        selected.extend(
            int(value)
            for value in rng.choice(remaining, size=count - len(selected), replace=False)
        )
    return np.asarray(selected[:count], dtype=np.int64)


def _image(payload: dict, observation: int, input_color: str) -> np.ndarray:
    image = _as_numpy(payload[payload["_viz_rgb_key"]])[observation, -1]
    if image.ndim != 3 or image.shape[-1] not in (3, 4):
        raise ValueError(f"Expected last RGB frame [H,W,3/4], got {image.shape}")
    image = image[..., :3]
    if input_color == "bgr":
        image = image[..., ::-1]
    return image.astype(np.float32) / (255.0 if image.max() > 1.0 else 1.0)


def _depth(payload: dict, observation: int) -> np.ndarray:
    depth = _as_numpy(payload[payload["_viz_depth_key"]])[observation]
    if depth.ndim == 3 and depth.shape[-1] == 1:
        depth = depth[..., 0]
    if depth.ndim != 2:
        raise ValueError(f"Expected depth [H,W] or [H,W,1], got {depth.shape}")
    return depth.astype(np.float32)


def _component_names(payload: dict) -> list[str]:
    names = payload.get("component_names", DEFAULT_COMPONENT_NAMES)
    names = [str(value) for value in names]
    return names if names else list(DEFAULT_COMPONENT_NAMES)


def _format_label(label: int) -> tuple[str, str]:
    if label == 1:
        return "A preferred over B", "#c0392b"
    if label == 0:
        return "B preferred over A", "#2471a3"
    return "tie / invalid label", "#616a6b"


def _interaction_audit_text(payload: dict, observation: int) -> str | None:
    if "visible_pedestrian_mask" not in payload:
        return None
    visible_count = int(
        _as_numpy(payload["visible_pedestrian_mask"])[observation].sum()
    )
    teacher_min = float(
        _as_numpy(payload["world_score_components"])[observation, :, 0].min()
    )
    return (
        f"visible pedestrians={visible_count} | "
        f"closest predicted candidate interaction={teacher_min:.2f}m"
    )


def render_pair(
    payload: dict,
    pair_index: int,
    output: Path,
    *,
    input_color: str,
    dpi: int,
    horizontal_fov_deg: float = 90.0,
    camera_height_m: float = 0.6,
) -> None:
    pairs = _as_numpy(payload["pairs"])
    quality = _as_numpy(payload["candidate_quality"]).astype(np.float32)
    world_score_components = _as_numpy(
        payload[payload["_viz_world_score_component_key"]]
    ).astype(np.float32)
    camera_local_candidate_trajectories = _as_numpy(
        payload[payload["_viz_camera_local_trajectory_key"]]
    ).astype(np.float32)
    camera_point_goals = _as_numpy(
        payload[payload["_viz_camera_point_goal_key"]]
    ).astype(np.float32)
    component_names = _component_names(payload)

    observation, first, second, label, margin = pairs[pair_index]
    observation = int(observation)
    first, second = int(first), int(second)
    label = int(label)
    margin = float(margin)
    values = quality[observation]
    order = np.argsort(-values)
    best = int(order[0])
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order)) + 1
    label_text, _ = _format_label(label)
    interaction_audit = _interaction_audit_text(payload, observation)
    colors = candidate_colors(len(values))
    preferred = first if label == 1 else second
    label_color = colors[preferred] if label in (0, 1) else "#616a6b"
    candidate_tags: dict[int, str] = {}
    for candidate, tag in ((first, "A"), (second, "B"), (best, "BEST")):
        existing = candidate_tags.get(candidate)
        candidate_tags[candidate] = f"{existing}/{tag}" if existing else tag

    fig = plt.figure(figsize=(18, 10), constrained_layout=True)
    grid = fig.add_gridspec(2, 3, width_ratios=(1.0, 1.0, 1.35), height_ratios=(1.0, 1.2))
    ax_rgb = fig.add_subplot(grid[0, 0])
    ax_depth = fig.add_subplot(grid[0, 1])
    ax_traj = fig.add_subplot(grid[0, 2])
    ax_quality = fig.add_subplot(grid[1, :2])
    ax_components = fig.add_subplot(grid[1, 2])

    draw_camera_candidate_overlay(
        ax_rgb,
        _image(payload, observation, input_color),
        camera_local_candidate_trajectories[observation],
        emphasized_candidates=(best,),
        candidate_tags=candidate_tags,
        horizontal_fov_deg=horizontal_fov_deg,
        camera_height_m=camera_height_m,
    )
    ax_rgb.set_title(
        f"Observation {observation}: candidates projected onto RGB\n"
        "candidate colors match every chart"
    )

    depth = _depth(payload, observation)
    valid_depth = depth[np.isfinite(depth) & (depth > 0)]
    vmax = float(np.percentile(valid_depth, 98)) if len(valid_depth) else 1.0
    vmax = max(vmax, 1e-6)
    ax_depth.imshow(depth, cmap="magma", vmin=0.0, vmax=vmax)
    ax_depth.set_title(f"Depth (max display {vmax:.2f})")
    ax_depth.axis("off")

    # Candidate trajectories are camera-local: x=forward, y=left.
    for candidate in range(len(values)):
        camera_local_path = camera_local_candidate_trajectories[
            observation, candidate
        ]
        if candidate == best:
            ax_traj.plot(
                camera_local_path[:, 0], camera_local_path[:, 1],
                color="black", alpha=0.8, linewidth=5.0, zorder=3,
            )
        ax_traj.plot(
            camera_local_path[:, 0], camera_local_path[:, 1],
            color=colors[candidate],
            alpha=1.0 if candidate == best else 0.72,
            linewidth=3.0 if candidate == best else 1.35,
            zorder=4 if candidate == best else 2,
        )
        ax_traj.annotate(
            f"c{candidate}",
            camera_local_path[-1, :2],
            color=colors[candidate], fontsize=7,
            fontweight="bold" if candidate == best else "normal",
        )
    for candidate, marker, name in (
        (first, "o", "A"),
        (second, "s", "B"),
    ):
        camera_local_path = camera_local_candidate_trajectories[
            observation, candidate
        ]
        ax_traj.scatter(
            camera_local_path[-1, 0], camera_local_path[-1, 1],
            color=colors[candidate], marker=marker, s=65, zorder=5,
            edgecolor="black", linewidth=1.0, label=f"{name} c{candidate}",
        )
    ax_traj.scatter(
        0.0, 0.0, color="black", marker="o", s=42, label="camera origin"
    )
    ax_traj.scatter(
        camera_point_goals[observation, 0],
        camera_point_goals[observation, 1],
        color="#d4ac0d", marker="*", s=150, label="camera point goal",
    )
    ax_traj.axhline(0.0, color="#d5dbdb", linewidth=0.8)
    ax_traj.axvline(0.0, color="#d5dbdb", linewidth=0.8)
    ax_traj.set_aspect("equal", adjustable="datalim")
    ax_traj.set_xlabel("forward (m)")
    ax_traj.set_ylabel("left (m)")
    ax_traj.set_title("Camera-local candidate trajectories")
    ax_traj.legend(fontsize=8, loc="best")
    ax_traj.grid(alpha=0.2)

    bars = ax_quality.bar(
        np.arange(len(values)), values[order],
        color=[colors[int(candidate)] for candidate in order], alpha=0.9,
    )
    best_position = int(np.where(order == best)[0][0])
    bars[best_position].set_edgecolor("black")
    bars[best_position].set_linewidth(2.8)
    for candidate, hatch in ((first, "//"), (second, "\\\\")):
        position = int(np.where(order == candidate)[0][0])
        bars[position].set_edgecolor("black")
        bars[position].set_linewidth(max(bars[position].get_linewidth(), 1.2))
        bars[position].set_hatch(hatch)
    ax_quality.bar_label(
        bars,
        labels=[f"{value:+.2f}" for value in values[order]],
        padding=2, rotation=90, fontsize=7,
    )
    ax_quality.axhline(0.0, color="#566573", linewidth=0.8)
    ax_quality.set_xticks(np.arange(len(values)))
    ax_quality.set_xticklabels([f"c{candidate}" for candidate in order], rotation=60, ha="right", fontsize=8)
    style_candidate_tick_labels(
        ax_quality, order, emphasized_candidates=(best,)
    )
    ax_quality.set_ylabel("teacher quality")
    ax_quality.set_title(
        f"Teacher quality ranked by score | BEST c{best} bold | A/B hatched"
    )
    ax_quality.margins(y=0.15)
    ax_quality.grid(axis="y", alpha=0.2)

    component_values = np.stack(
        (
            world_score_components[observation, first],
            world_score_components[observation, second],
        )
    )
    positions = np.arange(len(component_names))
    width = 0.38
    ax_components.bar(positions - width / 2, component_values[0], width, label=f"A c{first}", color=colors[first])
    ax_components.bar(positions + width / 2, component_values[1], width, label=f"B c{second}", color=colors[second])
    ax_components.set_xticks(positions)
    ax_components.set_xticklabels(component_names, rotation=35, ha="right")
    ax_components.set_ylabel("stored component")
    ax_components.set_title("World-geometry score components")
    ax_components.legend(fontsize=8)
    ax_components.grid(axis="y", alpha=0.2)

    fig.suptitle(
        f"FLUX preference pair {pair_index} | observation={observation} | "
        f"{label_text} | margin={margin:.3f}\n"
        f"A quality={values[first]:+.3f} (rank {rank[first]})   "
        f"B quality={values[second]:+.3f} (rank {rank[second]})   "
        f"BEST=c{best} ({values[best]:+.3f})"
        + (f"\n{interaction_audit}" if interaction_audit else ""),
        color=label_color,
        fontsize=15,
        fontweight="bold",
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=int(dpi), bbox_inches="tight")
    plt.close(fig)


def render_summary(payload: dict, output: Path, *, dpi: int) -> None:
    quality = _as_numpy(payload["candidate_quality"]).astype(np.float32)
    world_score_components = _as_numpy(
        payload[payload["_viz_world_score_component_key"]]
    ).astype(np.float32)
    pairs = _as_numpy(payload["pairs"])
    labels = pairs[:, 3].astype(np.int64) if len(pairs) else np.empty(0, dtype=np.int64)
    margins = pairs[:, 4].astype(np.float32) if len(pairs) else np.empty(0, dtype=np.float32)
    names = _component_names(payload)

    columns = 3
    fig, axes = plt.subplots(
        1, columns, figsize=(5.2 * columns, 4.8), constrained_layout=True
    )
    axes[0].hist(quality.reshape(-1), bins=40, color="#5dade2", alpha=0.9)
    axes[0].set_title("Candidate quality")
    axes[0].set_xlabel("quality")
    axes[0].set_ylabel("count")
    axes[1].hist(margins, bins=30, color="#58d68d", alpha=0.9)
    axes[1].set_title("Preference margins")
    axes[1].set_xlabel("|quality A - quality B|")
    axes[1].set_ylabel("count")
    label_counts = [int((labels == 0).sum()), int((labels == 1).sum())]
    axes[2].bar(["B preferred", "A preferred"], label_counts, color=["#2471a3", "#c0392b"])
    axes[2].set_title("Pair labels")
    axes[2].set_ylabel("count")
    axes[2].grid(axis="y", alpha=0.2)
    fig.suptitle("FLUX preference dataset summary", fontsize=15, fontweight="bold")
    fig.savefig(output, dpi=int(dpi), bbox_inches="tight")
    plt.close(fig)

    summary = {
        "teacher_schema": payload.get("teacher_schema"),
        "label_config": payload.get("label_config"),
        "observations": int(quality.shape[0]),
        "candidates_per_observation": int(quality.shape[1]),
        "pairs": int(len(pairs)),
        "a_preferred_fraction": float((labels == 1).mean()) if len(labels) else None,
        "b_preferred_fraction": float((labels == 0).mean()) if len(labels) else None,
        "quality_mean": float(quality.mean()),
        "quality_std": float(quality.std()),
        "margin_mean": float(margins.mean()) if len(margins) else None,
        "margin_std": float(margins.std()) if len(margins) else None,
        "component_names": names,
        "component_mean": world_score_components.mean(axis=(0, 1)).tolist(),
    }
    if "visible_pedestrian_mask" in payload:
        summary["visible_pedestrians_mean"] = float(
            _as_numpy(payload["visible_pedestrian_mask"]).sum(axis=1).mean()
        )
    (output.parent / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def visualize(args: argparse.Namespace) -> Path:
    dataset_path = Path(args.dataset).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    payload = load_dataset(dataset_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    render_summary(payload, output_dir / "summary.png", dpi=int(args.dpi))

    pairs = _as_numpy(payload["pairs"])
    rendered: list[int] = []
    if args.pair_index is not None:
        pair_index = int(args.pair_index)
        if pair_index < 0 or pair_index >= len(pairs):
            raise ValueError(f"pair-index {pair_index} is outside [0, {len(pairs)})")
        rendered = [pair_index]
    elif args.observation is not None:
        observation = int(args.observation)
        if observation < 0 or observation >= len(payload[payload["_viz_rgb_key"]]):
            raise ValueError(f"observation {observation} is out of range")
        matches = np.flatnonzero(pairs[:, 0].astype(np.int64) == observation)
        if len(matches):
            rendered = [int(matches[0])]
        else:
            # Make an observation-only pseudo pair from its best and worst candidates.
            quality = _as_numpy(payload["candidate_quality"])[observation]
            first, second = int(np.argmax(quality)), int(np.argmin(quality))
            pseudo = np.asarray([[observation, first, second, 1, abs(float(quality[first] - quality[second]))]], dtype=np.float32)
            original_pairs = payload["pairs"]
            payload["pairs"] = torch.as_tensor(pseudo)
            render_pair(
                payload,
                0,
                output_dir / f"observation_{observation:06d}.png",
                input_color=args.input_color,
                dpi=int(args.dpi),
                horizontal_fov_deg=float(
                    getattr(args, "horizontal_fov_deg", 90.0)
                ),
                camera_height_m=float(getattr(args, "camera_height_m", 0.6)),
            )
            payload["pairs"] = original_pairs
            print(f"[FluxPrefViz] rendered observation-only view -> {output_dir}")
            return output_dir
    else:
        rendered = select_pair_indices(pairs, int(args.num_pairs), int(args.seed)).tolist()

    for rank, pair_index in enumerate(rendered):
        observation = int(pairs[pair_index, 0])
        output = output_dir / f"pair_{rank:03d}_idx{pair_index:06d}_obs{observation:06d}.png"
        render_pair(
            payload,
            pair_index,
            output,
            input_color=args.input_color,
            dpi=int(args.dpi),
            horizontal_fov_deg=float(
                getattr(args, "horizontal_fov_deg", 90.0)
            ),
            camera_height_m=float(getattr(args, "camera_height_m", 0.6)),
        )
    print(
        f"[FluxPrefViz] observations={len(payload[payload['_viz_rgb_key']]):,} "
        f"pairs={len(pairs):,} rendered={len(rendered):,} -> {output_dir}"
    )
    return output_dir


def main() -> None:
    visualize(parse_args())


if __name__ == "__main__":
    main()
