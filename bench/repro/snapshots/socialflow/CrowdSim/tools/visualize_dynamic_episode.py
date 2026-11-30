"""Render synchronized RGB and map replay from a dynamic offline raw shard."""
from pathlib import Path
import argparse
import json
import sys
import numpy as np
from PIL import Image, ImageDraw
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from CrowdSim.utils.map_metadata import load_occupancy_map_metadata


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("shard")
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--scene-map", default=None)
    args = parser.parse_args()
    payload = torch.load(args.shard, map_location="cpu", weights_only=False)
    if "episode" in payload:
        episode = payload["episode"]
        episode_meta = payload.get("meta", {})
    else:
        episode = payload["episodes"][args.episode]
        episode_meta = payload.get("meta", {})
    scene_map = args.scene_map or episode_meta.get("scene_map")
    if not scene_map:
        raise ValueError("scene map is required for dynamic visualization")
    meta = load_occupancy_map_metadata(scene_map)
    background = Image.fromarray(np.fliplr(np.asarray(Image.open(meta.image_path).convert("RGB"))).copy())
    robot = episode["world_camera_position_xy"].numpy()
    dynamic_people = "people_xy" in episode
    if dynamic_people:
        people = episode["people_xy"].numpy()
        people_radius = episode["people_radius_m"].numpy()
        people_yaw = episode["people_yaw"].numpy()
    else:
        static_people = episode.get("static_people_xy", torch.empty((0, 2))).numpy()
        people = np.broadcast_to(
            static_people[None], (len(robot), *static_people.shape)
        ).copy()
        people_radius = np.full(
            len(static_people), float(episode.get("static_people_radius_m", 0.35))
        )
        static_yaw = episode.get(
            "static_people_yaw", torch.zeros(len(static_people))
        ).numpy()
        people_yaw = np.broadcast_to(
            static_yaw[None], (len(robot), len(static_people))
        )
    if "time_s" in episode:
        times = episode["time_s"].numpy()
    else:
        source_hz = float(
            episode_meta.get("source_hz", episode_meta.get("meta", {}).get(
                "source_hz", 6.25
            ))
        )
        times = np.arange(len(robot), dtype=np.float64) / source_hz
    colors = ["#e66101", "#5e3c99", "#1b9e77", "#d01c8b", "#b89a00"]
    def pixel(point):
        return ((point[0] - meta.origin_xy[0]) / meta.resolution,
                background.height - 1 - (point[1] - meta.origin_xy[1]) / meta.resolution)
    all_points = np.asarray([pixel(p) for p in np.concatenate([robot, people.reshape(-1, 2)])])
    lo = np.floor(all_points.min(axis=0) - 40).astype(int)
    hi = np.ceil(all_points.max(axis=0) + 40).astype(int)
    box = (max(0, lo[0]), max(0, lo[1]), min(background.width, hi[0]), min(background.height, hi[1]))
    frames, rgb_frames = [], []
    for t in range(len(robot)):
        chart = background.copy()
        draw = ImageDraw.Draw(chart)
        tracks = [(robot, "#0077dd", float(episode.get("robot_radius_m", .55)), episode["world_camera_yaw"][t].item())]
        tracks += [
            (
                people[:, i], colors[i % len(colors)], float(people_radius[i]),
                float(people_yaw[t, i]),
            )
            for i in range(people.shape[1])
        ]
        for track, color, radius, yaw in tracks:
            if t:
                draw.line([pixel(p) for p in track[:t+1]], fill=color, width=3)
            x, y = pixel(track[t])
            r = radius / meta.resolution
            draw.ellipse((x-r, y-r, x+r, y+r), fill=color)
            arrow = max(10.0, r * 1.8)
            end = (x + arrow * np.cos(yaw), y - arrow * np.sin(yaw))
            draw.line((x, y, *end), fill="white", width=3)
        chart = chart.crop(box)
        chart.thumbnail((560, 520))
        rgb = Image.fromarray(episode["rgb"][t].permute(1, 2, 0).numpy()).resize((448, 448))
        canvas = Image.new("RGB", (1024, 560), "white")
        canvas.paste(rgb, (0, 50))
        canvas.paste(chart, (460, 35))
        animation = episode.get("people_pose_animation", "root_only")
        crowd_type = "dynamic" if dynamic_people else "static"
        ImageDraw.Draw(canvas).text(
            (10, 12),
            f"t={times[t]:.2f}s | blue=robot | people={people.shape[1]} | "
            f"{crowd_type} / {animation}",
            fill="black",
        )
        frames.append(canvas)
        rgb_frames.append(rgb)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    duration = int(round(float(np.diff(times).mean()) * 1000))
    for name, images in (("episode_dynamic_rgb_map.gif", frames),):
        images[0].save(output / name, save_all=True, append_images=images[1:], duration=duration, loop=0)
    metrics = dict(episode.get("dynamic_metrics", {}))
    metrics["people_travel_m"] = np.linalg.norm(np.diff(people, axis=0), axis=-1).sum(axis=0).tolist()
    metrics["robot_travel_m"] = float(np.linalg.norm(np.diff(robot, axis=0), axis=-1).sum())
    metrics["frames"] = len(robot)
    metrics["rgb_mean"] = float(episode["rgb"].float().mean())
    metrics["people_pose_animation"] = episode.get("people_pose_animation", "root_only")
    if "people_body_pose" in episode:
        metrics["body_pose_std_rad"] = episode["people_body_pose"].std(dim=0).mean(dim=1).tolist()
        metrics["root_height_range_m"] = [float(episode["people_root_z"].min()), float(episode["people_root_z"].max())]
    (output / "validation.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
