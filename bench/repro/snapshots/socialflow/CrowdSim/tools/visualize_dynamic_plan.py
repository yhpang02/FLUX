"""Render a fast 2-D GIF from a planned robot/pedestrian NPZ."""
from pathlib import Path
import argparse
import math
import sys

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from CrowdSim.utils.map_metadata import load_occupancy_map_metadata


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("plan")
    parser.add_argument("--scene-map", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--size", type=int, default=720)
    args = parser.parse_args()

    data = np.load(args.plan)
    robot = np.asarray(data["robot_xy"])
    robot_yaw = np.asarray(data["robot_yaw"])
    people = np.asarray(data["people_xy"])
    people_yaw = np.asarray(data["people_yaw"])
    time_s = np.asarray(data["time_s"])
    meta = load_occupancy_map_metadata(args.scene_map)
    background = Image.fromarray(
        np.fliplr(np.asarray(Image.open(meta.image_path).convert("RGB"))).copy()
    )

    def pixel(point):
        return np.asarray([
            (point[0] - meta.origin_xy[0]) / meta.resolution,
            background.height - 1 - (point[1] - meta.origin_xy[1]) / meta.resolution,
        ])

    tracks = [robot] + [people[:, i] for i in range(people.shape[1])]
    all_pixels = np.concatenate([[pixel(p) for p in track] for track in tracks])
    lo = np.floor(all_pixels.min(axis=0) - 50).astype(int)
    hi = np.ceil(all_pixels.max(axis=0) + 50).astype(int)
    box = (max(0, lo[0]), max(0, lo[1]), min(background.width, hi[0]), min(background.height, hi[1]))
    colors = ["#0077dd", "#e66101", "#5e3c99", "#1b9e77", "#d01c8b"]
    radii = [float(data.get("robot_radius_m", .55))] + list(np.asarray(data["people_radius_m"], dtype=float))
    frames = []
    for frame_index in range(len(robot)):
        frame = background.copy()
        draw = ImageDraw.Draw(frame)
        for agent_index, track in enumerate(tracks):
            color = colors[agent_index % len(colors)]
            if frame_index:
                draw.line([tuple(pixel(p)) for p in track[:frame_index + 1]], fill=color, width=3)
            point = pixel(track[frame_index])
            radius_px = radii[agent_index] / meta.resolution
            draw.ellipse((*tuple(point - radius_px), *tuple(point + radius_px)), fill=color, outline="white", width=2)
            yaw = robot_yaw[frame_index] if agent_index == 0 else people_yaw[frame_index, agent_index - 1]
            arrow_length = max(radius_px * 2.2, 12)
            end = point + arrow_length * np.asarray([math.cos(yaw), -math.sin(yaw)])
            draw.line([tuple(point), tuple(end)], fill="white", width=4)
            direction = end - point
            direction /= max(np.linalg.norm(direction), 1e-8)
            normal = np.asarray([-direction[1], direction[0]])
            draw.polygon([tuple(end), tuple(end - 7 * direction + 4 * normal), tuple(end - 7 * direction - 4 * normal)], fill="white")
        frame = frame.crop(box)
        frame.thumbnail((args.size, args.size))
        canvas = Image.new("RGB", (args.size, args.size + 32), "white")
        canvas.paste(frame, ((args.size - frame.width) // 2, 32))
        ImageDraw.Draw(canvas).text((8, 8), f"t={time_s[frame_index]:.2f}s | blue=robot | arrows=heading", fill="black")
        frames.append(canvas)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    duration_ms = int(round(float(np.diff(time_s).mean()) * 1000))
    frames[0].save(output, save_all=True, append_images=frames[1:], duration=duration_ms, loop=0)
    print(output)


if __name__ == "__main__":
    main()
