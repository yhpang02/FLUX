# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Visualize offline interaction preferences and optional reward predictions."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from CrowdSim.pref.build_offline_preferences import SCHEMA  # noqa: E402
from CrowdSim.pref.offline_reward_model import load_offline_reward_model  # noqa: E402
from CrowdSim.pref.script_teacher import (  # noqa: E402
    ViewClearanceTeacher,
    ViewClearanceTeacherConfig,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--output-dir", default="output/pref_visualization")
    parser.add_argument("--num-pairs", type=int, default=12)
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument("--view-size-m", type=float, default=10.0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _font(size: int):
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def _histogram_image(values: np.ndarray, title: str, width=800, height=360):
    values = np.asarray(values, dtype=np.float32)
    image = Image.new("RGB", (width, height), (245, 246, 250))
    draw = ImageDraw.Draw(image)
    draw.text((24, 16), title, fill=(20, 24, 32), font=_font(22))
    if len(values) == 0:
        return image
    counts, edges = np.histogram(values, bins=min(30, max(5, int(math.sqrt(len(values))))))
    left, top, right, bottom = 55, 60, width - 25, height - 45
    draw.line((left, bottom, right, bottom), fill=(40, 45, 55), width=2)
    draw.line((left, top, left, bottom), fill=(40, 45, 55), width=2)
    peak = max(int(counts.max()), 1)
    bar_width = (right - left) / len(counts)
    for index, count in enumerate(counts):
        x0 = left + index * bar_width + 1
        x1 = left + (index + 1) * bar_width - 1
        y0 = bottom - (bottom - top) * int(count) / peak
        draw.rectangle((x0, y0, x1, bottom), fill=(70, 130, 210))
    draw.text((left, bottom + 8), f"{edges[0]:.3f}", fill=(30, 35, 45), font=_font(14))
    right_text = f"{edges[-1]:.3f}"
    draw.text((right - 70, bottom + 8), right_text, fill=(30, 35, 45), font=_font(14))
    draw.text(
        (right - 250, 18),
        f"n={len(values):,} mean={values.mean():.3f}",
        fill=(65, 70, 80), font=_font(15),
    )
    return image


def _source_teacher(dataset, clip_id: int) -> ViewClearanceTeacher:
    source_id = int(dataset["clips"]["source_id"][clip_id])
    source = dataset["metadata"]["sources"][source_id]
    config = dict(source.get("teacher_config", dataset["metadata"]["teacher"]))
    if isinstance(config.get("camera_mount_pos"), list):
        config["camera_mount_pos"] = tuple(config["camera_mount_pos"])
    return ViewClearanceTeacher(ViewClearanceTeacherConfig(**config))


def _tile(dataset, clip_id: int, step: int, reward_score: float | None, size=480):
    clips = dataset["clips"]
    robot = clips["robot_xy"][clip_id].numpy()
    yaw = clips["yaw"][clip_id].numpy()
    humans = clips["human_xy"][clip_id].numpy()
    human_mask = clips["human_mask"][clip_id].numpy()
    teacher = _source_teacher(dataset, clip_id)
    _, visible, _ = teacher.visible_geometry(robot, yaw, humans, human_mask)

    image = Image.new("RGB", (size, size), (248, 249, 252))
    draw = ImageDraw.Draw(image)
    center = np.asarray([size / 2, size / 2 + 25], dtype=np.float32)
    scale = (size - 90) / float(dataset["metadata"].get("visual_view_size_m", 10.0))
    c, s = math.cos(float(yaw[step])), math.sin(float(yaw[step]))

    def pixel(points):
        delta = np.asarray(points, dtype=np.float32) - robot[step]
        forward = c * delta[..., 0] + s * delta[..., 1]
        left = -s * delta[..., 0] + c * delta[..., 1]
        return np.stack((center[0] - left * scale, center[1] - forward * scale), axis=-1)

    max_view = teacher.config.max_view_distance_m * scale
    half = math.radians(teacher.config.horizontal_fov_deg / 2)
    for sign in (-1, 1):
        endpoint = (
            center[0] - sign * math.sin(half) * max_view,
            center[1] - math.cos(half) * max_view,
        )
        draw.line((*center, *endpoint), fill=(170, 190, 215), width=2)

    trail = pixel(robot[:step + 1])
    if len(trail) > 1:
        draw.line([tuple(point) for point in trail], fill=(40, 130, 220), width=3)
    for human_id, point in enumerate(pixel(humans[step])):
        if not human_mask[step, human_id]:
            continue
        x, y = point
        color = (225, 65, 60) if visible[step, human_id] else (155, 158, 168)
        draw.ellipse((x - 7, y - 7, x + 7, y + 7), fill=color, outline=(30, 30, 35))

    cx, cy = center
    draw.polygon(
        [(cx, cy - 13), (cx - 9, cy + 10), (cx + 9, cy + 10)],
        fill=(35, 125, 220), outline=(15, 45, 80),
    )
    teacher_score = float(clips["teacher_score"][clip_id])
    distance = float(clips["teacher_distance"][clip_id, step])
    text = (
        f"clip {clip_id}  t={step:02d}  teacher={teacher_score:+.3f}\n"
        f"nearest visible={distance:.2f} m"
    )
    if reward_score is not None:
        text += f"  model={reward_score:+.3f}"
    draw.rectangle((0, 0, size, 55), fill=(20, 25, 34))
    draw.multiline_text((10, 8), text, fill=(245, 247, 250), font=_font(15), spacing=3)
    return image


@torch.no_grad()
def _model_scores(dataset, checkpoint: str, device: torch.device, batch_size=64):
    model, payload = load_offline_reward_model(checkpoint, device=device)
    clips = dataset["clips"]
    scores = []
    for start in range(0, len(clips["obs"]), batch_size):
        stop = min(len(clips["obs"]), start + batch_size)
        depth = clips.get("depth")
        scores.append(model(
            clips["obs"][start:stop].to(device),
            clips["action"][start:stop].to(device),
            None if depth is None else depth[start:stop].to(device),
        ).float().cpu())
    return torch.cat(scores).numpy(), payload


def _select_pairs(dataset, count: int, seed: int) -> np.ndarray:
    margins = dataset["pair_margin"].numpy()
    order = np.argsort(margins)
    if count >= len(order):
        return order
    rng = np.random.default_rng(seed)
    thirds = np.array_split(order, 3)
    selected = []
    for group in thirds:
        take = max(1, count // 3)
        selected.extend(rng.choice(group, size=min(take, len(group)), replace=False).tolist())
    remaining = np.setdiff1d(order, np.asarray(selected), assume_unique=False)
    if len(selected) < count:
        selected.extend(rng.choice(remaining, size=count - len(selected), replace=False).tolist())
    return np.asarray(selected[:count], dtype=np.int64)


def visualize(args: argparse.Namespace) -> Path:
    dataset_path = Path(args.dataset).expanduser().resolve()
    dataset = torch.load(dataset_path, map_location="cpu", weights_only=False)
    if dataset.get("metadata", {}).get("schema") != SCHEMA:
        raise ValueError(f"Not an {SCHEMA} dataset")
    dataset["metadata"]["visual_view_size_m"] = float(args.view_size_m)
    output = Path(args.output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)

    teacher_scores = dataset["clips"]["teacher_score"].float().numpy()
    pair_margins = dataset["pair_margin"].float().numpy()
    _histogram_image(teacher_scores, "Script-teacher clip scores").save(
        output / "teacher_score_hist.png"
    )
    _histogram_image(pair_margins, "Preference-pair teacher margins").save(
        output / "pair_margin_hist.png"
    )

    model_scores = None
    checkpoint_payload = None
    if args.checkpoint:
        model_scores, checkpoint_payload = _model_scores(
            dataset, args.checkpoint, torch.device(args.device)
        )
        _histogram_image(model_scores, "Learned reward-model clip scores").save(
            output / "model_score_hist.png"
        )

    selected = _select_pairs(dataset, min(args.num_pairs, len(dataset["pairs"])), args.seed)
    for rank, pair_id in enumerate(selected):
        clip_a, clip_b = dataset["pairs"][pair_id].tolist()
        label = int(dataset["labels"][pair_id])
        frames = []
        steps = dataset["clips"]["obs"].shape[1]
        for step in range(steps):
            tile_a = _tile(
                dataset, clip_a, step,
                None if model_scores is None else float(model_scores[clip_a]),
            )
            tile_b = _tile(
                dataset, clip_b, step,
                None if model_scores is None else float(model_scores[clip_b]),
            )
            frame = Image.new("RGB", (tile_a.width + tile_b.width, tile_a.height + 35), (20, 25, 34))
            frame.paste(tile_a, (0, 35))
            frame.paste(tile_b, (tile_a.width, 35))
            winner = "A" if label == 1 else "B"
            ImageDraw.Draw(frame).text(
                (12, 8), f"pair {pair_id}   script-teacher prefers {winner}",
                fill=(245, 247, 250), font=_font(17),
            )
            frames.append(frame)
        path = output / f"pair_{rank:03d}_id{pair_id}.gif"
        frames[0].save(
            path, save_all=True, append_images=frames[1:], loop=0,
            duration=max(20, int(round(1000.0 / args.fps))), optimize=False,
        )

    summary = {
        "dataset": str(dataset_path),
        "checkpoint": str(Path(args.checkpoint).resolve()) if args.checkpoint else None,
        "clips": int(len(teacher_scores)),
        "pairs": int(len(pair_margins)),
        "train_pairs": int((dataset["pair_split"] == 0).sum()),
        "validation_pairs": int((dataset["pair_split"] == 1).sum()),
        "teacher_score_mean": float(teacher_scores.mean()),
        "teacher_score_std": float(teacher_scores.std()),
        "pair_margin_mean": float(pair_margins.mean()),
        "label_a_preferred_fraction": float(dataset["labels"].float().mean()),
        "collision_clip_fraction": float(
            (dataset["clips"]["collision_fraction"] > 0).float().mean()
        ),
        "rendered_pair_ids": selected.tolist(),
    }
    if model_scores is not None:
        pairs = dataset["pairs"].numpy()
        labels = dataset["labels"].numpy().astype(bool)
        agreement = (model_scores[pairs[:, 0]] > model_scores[pairs[:, 1]]) == labels
        pair_split = dataset["pair_split"].numpy()
        correlation = (
            float(np.corrcoef(model_scores, teacher_scores)[0, 1])
            if model_scores.std() > 1e-8 and teacher_scores.std() > 1e-8 else 0.0
        )
        summary.update({
            "model_teacher_pair_accuracy": float(agreement.mean()),
            "model_teacher_train_accuracy": float(agreement[pair_split == 0].mean()),
            "model_teacher_validation_accuracy": float(
                agreement[pair_split == 1].mean()
            ),
            "model_teacher_score_correlation": correlation,
            "checkpoint_epoch": checkpoint_payload.get("epoch"),
        })
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"[OfflinePrefViz] output={output} pairs_rendered={len(selected)}")
    return output


def main() -> None:
    visualize(parse_args())


if __name__ == "__main__":
    main()
