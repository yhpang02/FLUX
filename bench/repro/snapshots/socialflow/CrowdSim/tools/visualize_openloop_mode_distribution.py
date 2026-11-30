"""Fixed-set open-loop browser for five directions by three speeds."""
from __future__ import annotations
import argparse, gc, hashlib, json, math
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import sys
import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.widgets import Button

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from CrowdSim.flux.models.mode_conditioning import FluxModeDataset, create_mode_conditioned_policy, load_mode_checkpoint, generate_all_modes, mode_prior_logits
from CrowdSim.flux.models.trajectory_modes import (
    DIRECTION_COUNT,
    MODE_COUNT,
    SPEED_COUNT,
    SPEED_VALUES_MPS,
    compose_mode_id,
    direction_shape_features,
    mode_name,
    split_mode_id,
)
from CrowdSim.fluxpref.visualization import candidate_colors, draw_camera_candidate_overlay, project_camera_local_trajectory

def annotate_in_slots(axis, endpoints, labels, colors, *, image_shape=None):
    """Place labels in non-overlapping vertical slots and connect endpoints."""
    endpoints = np.asarray(endpoints, dtype=np.float32)
    valid = np.isfinite(endpoints).all(axis=1)
    ids = np.flatnonzero(valid)
    if not len(ids):
        return
    order = ids[np.argsort(endpoints[ids, 1])]
    if image_shape is None:
        x0, x1 = axis.get_xlim(); y0, y1 = axis.get_ylim()
        label_x = x1 - 0.03 * (x1 - x0)
        slots = np.linspace(min(y0, y1) + 0.12 * abs(y1-y0), max(y0, y1) - 0.12 * abs(y1-y0), len(order))
    else:
        height, width = image_shape[:2]
        label_x = width - 12
        slots = np.linspace(30, height - 30, len(order))
    for slot, candidate in zip(slots, order):
        axis.annotate(
            labels[candidate], xy=endpoints[candidate], xytext=(label_x, slot),
            textcoords="data", ha="right", va="center", fontsize=8,
            color="white", bbox=dict(boxstyle="round,pad=.22", fc=colors[candidate], ec="white", alpha=.92),
            arrowprops=dict(arrowstyle="-", color=colors[candidate], lw=1.0, alpha=.9), zorder=10,
        )

class Browser:
    def __init__(self, records, *, controls=True):
        self.records, self.index = records, 0
        self.fig = plt.figure(figsize=(18, 14))
        grid = self.fig.add_gridspec(DIRECTION_COUNT, SPEED_COUNT + 1, width_ratios=[1.8, 1, 1, 1])
        self.ax_rgb = self.fig.add_subplot(grid[:, 0])
        self.mode_axes = [[self.fig.add_subplot(grid[d, s + 1]) for s in range(SPEED_COUNT)] for d in range(DIRECTION_COUNT)]
        self.fig.subplots_adjust(bottom=0.08 if controls else 0.04, top=0.91, wspace=0.28, hspace=0.38)
        self.buttons = []
        if controls:
            for position, label, callback in [
                ((0.25, 0.02, 0.12, 0.05), "Prev", self.previous),
                ((0.40, 0.02, 0.12, 0.05), "Next", self.next),
                ((0.55, 0.02, 0.12, 0.05), "Random", self.random),
            ]:
                button = Button(self.fig.add_axes(position), label)
                button.on_clicked(callback)
                self.buttons.append(button)
            self.fig.canvas.mpl_connect("key_press_event", self.on_key)
        self.draw()
    def previous(self, _event=None):
        self.index = max(0, self.index - 1); self.draw()
    def next(self, _event=None):
        self.index = min(len(self.records) - 1, self.index + 1); self.draw()
    def random(self, _event=None):
        self.index = int(np.random.default_rng().integers(len(self.records))); self.draw()
    def on_key(self, event):
        key = str(event.key).lower()
        if key in ("right", "d", "n"): self.index = min(len(self.records)-1, self.index+1)
        elif key in ("left", "a", "p"): self.index = max(0, self.index-1)
        elif key == "home": self.index = 0
        elif key == "end": self.index = len(self.records)-1
        elif key == "r": self.index = int(np.random.default_rng().integers(len(self.records)))
        elif key in ("q", "escape"): plt.close(self.fig); return
        else: return
        self.draw()
    def draw(self):
        self.ax_rgb.clear(); rec = self.records[self.index]
        for row in self.mode_axes:
            for axis in row: axis.clear()
        colors = candidate_colors(MODE_COUNT)
        trajectories = np.asarray(rec["trajectories"], dtype=np.float32)
        goal = np.asarray(rec["goal"], dtype=np.float32)[:2]
        prior = np.asarray(rec["observation_prior"], dtype=np.float32)
        image = np.asarray(rec["rgb"], dtype=np.uint8)
        draw_camera_candidate_overlay(
            self.ax_rgb, image, trajectories,
            horizontal_fov_deg=90.0, camera_height_m=0.6,
        )
        projected_goal = project_camera_local_trajectory(
            goal[None], image.shape, horizontal_fov_deg=90.0, camera_height_m=0.6,
        )[0]
        if np.isfinite(projected_goal).all():
            self.ax_rgb.scatter(
                [projected_goal[0]], [projected_goal[1]], marker="*", s=190,
                color="#f1c40f", edgecolor="black", linewidth=1.0, zorder=12,
            )
            self.ax_rgb.annotate(
                "GOAL", xy=projected_goal, xytext=(0, -18),
                textcoords="offset points", ha="center", va="top", fontsize=9,
                fontweight="bold", color="black",
                bbox=dict(boxstyle="round,pad=.2", fc="#f1c40f", ec="black", alpha=.95),
                zorder=13,
            )
        else:
            self.ax_rgb.text(
                0.5, 0.02, "GOAL outside camera FOV", transform=self.ax_rgb.transAxes,
                ha="center", va="bottom", fontsize=9, fontweight="bold",
                color="black", bbox=dict(boxstyle="round,pad=.25", fc="#f1c40f", ec="black", alpha=.95),
                zorder=13,
            )
        self.ax_rgb.set_title("All 15 candidates projected in first-person view")
        x_limit = max(1.5, float(np.nanmax(trajectories[..., 0])) * 1.1)
        y_limit = max(1.0, float(np.nanmax(np.abs(trajectories[..., 1]))) * 1.1)
        for direction in range(DIRECTION_COUNT):
            for speed in range(SPEED_COUNT):
                mode = int(compose_mode_id(direction, speed))
                axis = self.mode_axes[direction][speed]
                path = trajectories[mode]
                axis.plot(path[:, 0], path[:, 1], color=colors[mode], lw=2)
                axis.scatter([0], [0], c="black", s=14)
                axis.scatter([goal[0]], [goal[1]], marker="*", s=45, color="#f1c40f", edgecolor="black")
                axis.set(xlim=(-0.1, x_limit), ylim=(-y_limit, y_limit),
                         title=f"D{direction} S{speed}={SPEED_VALUES_MPS[speed]:.2f}m/s  P={prior[mode]:.2f}")
                axis.set_aspect("equal", adjustable="box"); axis.grid(alpha=.2)
                if direction == DIRECTION_COUNT - 1: axis.set_xlabel("forward m")
                if speed == 0: axis.set_ylabel("left m")
        self.fig.suptitle(f"sample {rec['index']}  true={mode_name(rec['true_mode'])}  [{self.index+1}/{len(self.records)}]\n"
                          "Probability labels are P(mode | RGB history, depth, goal) | arrows: prev/next, r: random", fontsize=11)
        self.fig.canvas.draw_idle()

def render_static_viewer(records, output_dir):
    """Render each sample once and build a zero-redraw HTML pager."""
    output_dir = Path(output_dir)
    pages_dir = output_dir / "pages"
    pages_dir.mkdir(parents=True, exist_ok=True)
    browser = Browser(records, controls=False)
    page_names = []
    for index in range(len(records)):
        browser.index = index
        browser.draw()
        name = f"sample_{index:03d}.png"
        browser.fig.savefig(pages_dir / name, dpi=100, bbox_inches="tight")
        page_names.append(f"pages/{name}")
    plt.close(browser.fig)
    images_json = json.dumps(page_names)
    (output_dir / "index.html").write_text(f"""<!doctype html>
<html><head><meta charset="utf-8"><title>FLUX mode browser</title>
<style>
body {{ margin:0; background:#171717; color:#eee; font:15px sans-serif; text-align:center; }}
#viewer {{ display:block; max-width:98vw; max-height:88vh; margin:8px auto; background:white; }}
#bar {{ position:sticky; bottom:0; padding:10px; background:#252525; }}
button {{ font-size:16px; margin:0 8px; padding:7px 24px; cursor:pointer; }}
#counter {{ display:inline-block; min-width:90px; }}
</style></head><body>
<img id="viewer" alt="open-loop mode visualization">
<div id="bar"><button onclick="move(-1)">Prev</button><span id="counter"></span>
<button onclick="move(1)">Next</button><button onclick="randomPage()">Random</button>
<span> &nbsp; keys: ←/→, R</span></div>
<script>
const images={images_json}; let index=0;
const viewer=document.getElementById('viewer'), counter=document.getElementById('counter');
function preload(i) {{ if(i>=0 && i<images.length) {{ const x=new Image(); x.src=images[i]; }} }}
function show() {{ viewer.src=images[index]; counter.textContent=`${{index+1}} / ${{images.length}}`; preload(index-1); preload(index+1); }}
function move(delta) {{ index=Math.max(0,Math.min(images.length-1,index+delta)); show(); }}
function randomPage() {{ index=Math.floor(Math.random()*images.length); show(); }}
document.addEventListener('keydown', e => {{ if(e.key==='ArrowLeft') move(-1); else if(e.key==='ArrowRight') move(1); else if(e.key.toLowerCase()==='r') randomPage(); }});
show();
</script></body></html>""", encoding="utf-8")
    return output_dir / "index.html"


def render_2d_overlay_pages(records, output_dir):
    """Render all 15 trajectories together with factorized visual encoding."""
    output_dir = Path(output_dir)
    pages_dir = output_dir / "pages"
    pages_dir.mkdir(parents=True, exist_ok=True)
    direction_colors = plt.get_cmap("tab10")(np.arange(DIRECTION_COUNT))
    speed_styles = (":", "--", "-")
    figure, axis = plt.subplots(figsize=(11, 9), constrained_layout=True)
    page_names = []
    for page, rec in enumerate(records):
        axis.clear()
        trajectories = np.asarray(rec["trajectories"], dtype=np.float32)
        goal = np.asarray(rec["goal"], dtype=np.float32)[:2]
        prior = np.asarray(rec["observation_prior"], dtype=np.float32)
        for mode, path in enumerate(trajectories):
            direction, speed = split_mode_id(mode)
            axis.plot(
                path[:, 0], path[:, 1],
                color=direction_colors[int(direction)],
                linestyle=speed_styles[int(speed)],
                linewidth=1.4 + 2.8 * float(prior[mode]),
                alpha=0.85,
            )
            axis.scatter(
                [path[-1, 0]], [path[-1, 1]], s=18,
                color=direction_colors[int(direction)], alpha=0.9,
            )
        axis.scatter([0], [0], marker="s", s=60, color="black", label="robot")
        axis.scatter(
            [goal[0]], [goal[1]], marker="*", s=190,
            color="#f1c40f", edgecolor="black", label="Goal", zorder=10,
        )
        all_x = np.concatenate((trajectories[..., 0].reshape(-1), [0.0, goal[0]]))
        all_y = np.concatenate((trajectories[..., 1].reshape(-1), [0.0, goal[1]]))
        x_margin = max(0.4, 0.08 * float(np.ptp(all_x)))
        y_margin = max(0.4, 0.08 * float(np.ptp(all_y)))
        axis.set(
            xlim=(float(all_x.min() - x_margin), float(all_x.max() + x_margin)),
            ylim=(float(all_y.min() - y_margin), float(all_y.max() + y_margin)),
            xlabel="forward [m]", ylabel="left [m]",
            title=(
                f"All 15 trajectories | dataset row={rec['index']} | "
                f"GT={mode_name(rec['true_mode'])}"
            ),
        )
        axis.set_aspect("equal", adjustable="box")
        axis.grid(alpha=0.25)
        direction_legend = [
            Line2D([0], [0], color=direction_colors[d], lw=3, label=f"D{d}")
            for d in range(DIRECTION_COUNT)
        ]
        speed_legend = [
            Line2D(
                [0], [0], color="black", linestyle=speed_styles[s], lw=2,
                label=f"S{s}={SPEED_VALUES_MPS[s]:.2f}m/s",
            )
            for s in range(SPEED_COUNT)
        ]
        first_legend = axis.legend(
            handles=direction_legend, title="Direction (color)", loc="upper left",
        )
        axis.add_artist(first_legend)
        axis.legend(
            handles=speed_legend, title="Speed (line style)", loc="upper right",
        )
        name = f"overlay_2d_sample_{page:03d}.png"
        figure.savefig(pages_dir / name, dpi=130, bbox_inches="tight")
        page_names.append(f"pages/{name}")
    plt.close(figure)
    images_json = json.dumps(page_names)
    (output_dir / "index.html").write_text(f"""<!doctype html><meta charset="utf-8">
<title>FLUX 2-D overlay</title><style>body{{margin:0;background:#171717;color:#eee;text-align:center;font:15px sans-serif}}img{{max-width:98vw;max-height:90vh}}button{{font-size:16px;margin:8px;padding:7px 24px}}</style>
<img id="v"><div><button onclick="move(-1)">Prev</button><span id="c"></span><button onclick="move(1)">Next</button><button onclick="randomPage()">Random</button></div>
<script>const a={images_json};let i=0;const v=document.getElementById('v'),c=document.getElementById('c');function show(){{v.src=a[i];c.textContent=`${{i+1}} / ${{a.length}}`;}}function move(d){{i=Math.max(0,Math.min(a.length-1,i+d));show();}}function randomPage(){{i=Math.floor(Math.random()*a.length);show();}}document.addEventListener('keydown',e=>{{if(e.key==='ArrowLeft')move(-1);if(e.key==='ArrowRight')move(1);if(e.key.toLowerCase()==='r')randomPage();}});show();</script>""", encoding="utf-8")
    return output_dir / "index.html"


def render_combined_pages(records, output_dir):
    """Render a large first-person panel beside one all-mode 2-D overlay."""
    output_dir = Path(output_dir)
    pages_dir = output_dir / "pages"
    pages_dir.mkdir(parents=True, exist_ok=True)
    direction_colors = plt.get_cmap("tab10")(np.arange(DIRECTION_COUNT))
    speed_styles = (":", "--", "-")
    figure, (camera_axis, trajectory_axis) = plt.subplots(
        1, 2, figsize=(18, 8.5),
        gridspec_kw={"width_ratios": [1.9, 1.0]}, constrained_layout=True,
    )
    page_names = []
    for page, rec in enumerate(records):
        camera_axis.clear(); trajectory_axis.clear()
        trajectories = np.asarray(rec["trajectories"], dtype=np.float32)
        goal = np.asarray(rec["goal"], dtype=np.float32)[:2]
        prior = np.asarray(rec["observation_prior"], dtype=np.float32)
        image = np.asarray(rec["rgb"], dtype=np.uint8)
        draw_camera_candidate_overlay(
            camera_axis, image, trajectories,
            horizontal_fov_deg=90.0, camera_height_m=0.6,
        )
        projected_goal = project_camera_local_trajectory(
            goal[None], image.shape,
            horizontal_fov_deg=90.0, camera_height_m=0.6,
        )[0]
        if np.isfinite(projected_goal).all():
            camera_axis.scatter(
                [projected_goal[0]], [projected_goal[1]], marker="*", s=210,
                color="#f1c40f", edgecolor="black", zorder=12,
            )
        camera_axis.set_title("First-person projection of all 15 trajectories", fontsize=13)

        for mode, path in enumerate(trajectories):
            direction, speed = split_mode_id(mode)
            trajectory_axis.plot(
                path[:, 0], path[:, 1],
                color=direction_colors[int(direction)],
                linestyle=speed_styles[int(speed)],
                linewidth=1.5 + 2.8 * float(prior[mode]), alpha=0.88,
            )
            trajectory_axis.scatter(
                [path[-1, 0]], [path[-1, 1]], s=16,
                color=direction_colors[int(direction)], alpha=0.9,
            )
        trajectory_axis.scatter([0], [0], marker="s", s=55, color="black")
        trajectory_axis.scatter(
            [goal[0]], [goal[1]], marker="*", s=170,
            color="#f1c40f", edgecolor="black", zorder=10,
        )
        all_x = np.concatenate((trajectories[..., 0].reshape(-1), [0.0, goal[0]]))
        all_y = np.concatenate((trajectories[..., 1].reshape(-1), [0.0, goal[1]]))
        x_margin = max(0.4, 0.08 * float(np.ptp(all_x)))
        y_margin = max(0.4, 0.08 * float(np.ptp(all_y)))
        trajectory_axis.set(
            xlim=(float(all_x.min() - x_margin), float(all_x.max() + x_margin)),
            ylim=(float(all_y.min() - y_margin), float(all_y.max() + y_margin)),
            xlabel="forward [m]", ylabel="left [m]", title="Unified 2-D overlay",
        )
        trajectory_axis.set_aspect("equal", adjustable="box")
        trajectory_axis.grid(alpha=0.25)
        handles = [
            Line2D([0], [0], color=direction_colors[d], lw=3, label=f"D{d}")
            for d in range(DIRECTION_COUNT)
        ] + [
            Line2D([0], [0], color="black", linestyle=speed_styles[s], lw=2,
                   label=f"S{s}={SPEED_VALUES_MPS[s]:.2f}m/s")
            for s in range(SPEED_COUNT)
        ]
        trajectory_axis.legend(handles=handles, ncol=2, fontsize=8, loc="best")
        figure.suptitle(
            f"dataset row={rec['index']} | GT={mode_name(rec['true_mode'])} | "
            f"prior top-1={mode_name(int(prior.argmax()))}", fontsize=14,
        )
        name = f"combined_sample_{page:03d}.png"
        figure.savefig(pages_dir / name, dpi=120, bbox_inches="tight")
        page_names.append(f"pages/{name}")
    plt.close(figure)
    images_json = json.dumps(page_names)
    (output_dir / "index.html").write_text(f"""<!doctype html><meta charset="utf-8">
<title>FLUX combined open-loop viewer</title><style>body{{margin:0;background:#171717;color:#eee;text-align:center;font:15px sans-serif}}img{{max-width:99vw;max-height:90vh}}button{{font-size:16px;margin:8px;padding:7px 24px}}</style>
<img id="v"><div><button onclick="move(-1)">Prev</button><span id="c"></span><button onclick="move(1)">Next</button><button onclick="randomPage()">Random</button></div>
<script>const a={images_json};let i=0;const v=document.getElementById('v'),c=document.getElementById('c');function show(){{v.src=a[i];c.textContent=`${{i+1}} / ${{a.length}}`;}}function move(d){{i=Math.max(0,Math.min(a.length-1,i+d));show();}}function randomPage(){{i=Math.floor(Math.random()*a.length);show();}}document.addEventListener('keydown',e=>{{if(e.key==='ArrowLeft')move(-1);if(e.key==='ArrowRight')move(1);if(e.key.toLowerCase()==='r')randomPage();}});show();</script>""", encoding="utf-8")
    return output_dir / "index.html"

def serve_static(output_dir, port):
    handler = partial(SimpleHTTPRequestHandler, directory=str(output_dir))
    server = ThreadingHTTPServer(("127.0.0.1", int(port)), handler)
    print(f"Static viewer ready: http://127.0.0.1:{port}", flush=True)
    server.serve_forever()

def dataset_fingerprint(dataset):
    payload = json.dumps(dataset.metadata, sort_keys=True, default=str).encode()
    return hashlib.sha256(payload + str(len(dataset)).encode()).hexdigest()

def fixed_eval_indices(dataset, count, seed):
    modes = dataset.trajectory_mode_id.numpy()
    goals = dataset.base.camera_point_goal[:, :2].norm(dim=1).numpy()
    edges = np.quantile(goals, [1 / 3, 2 / 3])
    bins = np.digitize(goals, edges)
    rng = np.random.default_rng(seed)
    buckets = []
    per_bucket = max(1, math.ceil(count / (MODE_COUNT * 3)))
    for mode in range(MODE_COUNT):
        for distance_bin in range(3):
            rows = np.flatnonzero((modes == mode) & (bins == distance_bin))
            if len(rows):
                buckets.extend(rng.choice(rows, min(per_bucket, len(rows)), replace=False).tolist())
    if len(buckets) < count:
        remaining = np.setdiff1d(np.arange(len(dataset)), np.asarray(buckets), assume_unique=False)
        buckets.extend(rng.choice(remaining, min(count - len(buckets), len(remaining)), replace=False).tolist())
    return buckets[:count]

def load_or_create_fixed_set(dataset, path, count, seed):
    path = Path(path)
    fingerprint = dataset_fingerprint(dataset)
    if path.exists():
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if manifest.get("dataset_fingerprint") != fingerprint:
            raise ValueError("fixed-set dataset fingerprint mismatch")
        rows = [int(item["index"]) for item in manifest["samples"]]
    else:
        rows = fixed_eval_indices(dataset, count, seed)
        samples = []
        for index in rows:
            episode, step = dataset.sample_index[index].tolist()
            group = dataset.base.sample_group_id[index].tolist()
            samples.append({"index": index, "episode_id": episode, "step_id": step,
                            "group_id": group, "mode_id": int(dataset.trajectory_mode_id[index])})
        manifest = {"schema": "fixed_openloop_direction5_speed3_v1",
                    "dataset_fingerprint": fingerprint, "seed": seed, "samples": samples}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    for item, index in zip(manifest["samples"], rows):
        episode, step = dataset.sample_index[index].tolist()
        if [episode, step] != [item["episode_id"], item["step_id"]]:
            raise ValueError(f"fixed-set row {index} no longer resolves to the recorded sample")
    return rows

def openloop_metrics(records):
    true_mode = np.asarray([item["true_mode"] for item in records], dtype=np.int64)
    prior = np.asarray([item["observation_prior"] for item in records], dtype=np.float32)
    predicted = prior.argmax(axis=1)
    trajectories = np.asarray([item["trajectories"] for item in records], dtype=np.float32)
    increments = np.diff(
        np.concatenate((np.zeros((*trajectories.shape[:2], 1, 3), dtype=np.float32), trajectories), axis=2),
        axis=2,
    )
    true_direction, true_speed = split_mode_id(true_mode)
    pred_direction, pred_speed = split_mode_id(predicted)
    per_speed = {}
    for speed in range(SPEED_COUNT):
        mode_rows = [int(compose_mode_id(direction, speed)) for direction in range(DIRECTION_COUNT)]
        values = trajectories[:, mode_rows]
        deltas = increments[:, mode_rows]
        per_speed[str(speed)] = {
            "nominal_speed_mps": float(SPEED_VALUES_MPS[speed]),
            "trajectory_length_mean_m": float(np.linalg.norm(deltas[..., :2], axis=-1).sum(axis=-1).mean()),
            "nonzero_steps_mean": float((np.linalg.norm(deltas, axis=-1) > 1e-5).sum(axis=-1).mean()),
            "tail_action_norm_mean": float(np.linalg.norm(deltas[..., -4:, :], axis=(-2, -1)).mean()),
        }
    return {
        "schema": "openloop_direction5_speed3_metrics_v1",
        "samples": len(records),
        "joint_prior_top1": float((predicted == true_mode).mean()),
        "direction_prior_top1": float((pred_direction == true_direction).mean()),
        "speed_prior_top1": float((pred_speed == true_speed).mean()),
        "per_speed": per_speed,
    }

def main():
    p=argparse.ArgumentParser(); p.add_argument("--dataset"); p.add_argument("--checkpoint"); p.add_argument("--cluster-labels"); p.add_argument("--records-json"); p.add_argument("--fixed-set"); p.add_argument("--flux-root", default="FLUX"); p.add_argument("--output-dir",required=True); p.add_argument("--count",type=int,default=100); p.add_argument("--seed",type=int,default=42); p.add_argument("--static-port",type=int,default=0); p.add_argument("--overlay-2d", action="store_true"); p.add_argument("--combined-view", action="store_true"); a=p.parse_args()
    out=Path(a.output_dir); out.mkdir(parents=True,exist_ok=True)
    if a.records_json:
        records=json.loads(Path(a.records_json).read_text(encoding="utf-8"))
    else:
        if not all((a.dataset, a.checkpoint, a.cluster_labels)):
            p.error("--dataset, --checkpoint and --cluster-labels are required unless --records-json is used")
        ds=FluxModeDataset(a.dataset); artifact=torch.load(a.cluster_labels,map_location="cpu",weights_only=False); centers=artifact["cluster_centers"].float().cuda(); feature_mean=artifact["feature_mean"].float().cuda(); feature_std=artifact["feature_std"].float().clamp_min(1e-6).cuda()
        model=create_mode_conditioned_policy(a.flux_root,device="cuda:0",integration_steps=5).cuda(); load_mode_checkpoint(model,a.checkpoint); model.eval(); records=[]
        fixed_path = Path(a.fixed_set) if a.fixed_set else out / "fixed_openloop_eval_v1.json"
        for index in load_or_create_fixed_set(ds, fixed_path, min(a.count, len(ds)), a.seed):
            item = ds[int(index)]
            batch = {
                key: value.unsqueeze(0)
                for key, value in item.items()
                if isinstance(value, torch.Tensor)
            }
            with torch.no_grad():
                prior_logits, _ = mode_prior_logits(model, batch, 5.0)
                prior = prior_logits.softmax(-1)[0]
                trajectories = generate_all_modes(
                    model, batch, 5.0, candidates_per_mode=1
                )[0, :, 0].cuda()
                feature = direction_shape_features(trajectories)
                feature = (feature - feature_mean) / feature_std
                generated = (
                    ((feature[:, None] - centers) ** 2).sum(-1)
                ).argmin(-1)
            rgb = item["camera_rgb_history"][-1].permute(1, 2, 0).cpu().numpy()[..., :3]
            records.append({"index":int(index),"true_mode":int(item["trajectory_mode_id"]),"observation_prior":prior.cpu().tolist(),"generated_modes":generated.cpu().tolist(),"trajectories":trajectories.cpu().tolist(),"goal":item["camera_point_goal"].cpu().tolist(),"rgb":rgb.tolist()})
        (out/"openloop_mode_labels.json").write_text(json.dumps(records,separators=(",",":")),encoding="utf-8")
        (out/"openloop_metrics.json").write_text(json.dumps(openloop_metrics(records), indent=2), encoding="utf-8")
        del ds, artifact, centers, feature_mean, feature_std, model
        torch.cuda.empty_cache(); gc.collect()
    if a.static_port or a.overlay_2d or a.combined_view:
        page = (
            render_combined_pages(records, out) if a.combined_view
            else render_2d_overlay_pages(records, out) if a.overlay_2d
            else render_static_viewer(records, out)
        )
        print(f"Rendered {len(records)} pages -> {page}", flush=True)
        if a.static_port:
            del records; gc.collect()
            serve_static(out, a.static_port)
    else:
        Browser(records); plt.show()
if __name__=="__main__": main()
