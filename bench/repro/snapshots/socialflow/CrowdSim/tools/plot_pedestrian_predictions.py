"""Plot matched pedestrian predictions versus GT before and after training."""

import argparse
import html
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

PALETTE = ("#0072B2", "#D55E00", "#009E73", "#CC79A7")


def trajectory_points(match, prediction=False):
    key = "prediction" if prediction else "gt"
    current_key = "current_prediction" if prediction else "current_gt"
    points = np.asarray(match[key], dtype=float)
    if current_key in match:
        points = np.concatenate((np.asarray(match[current_key])[None], points))
    return points


def draw_trajectory(ax, points, color, label, predicted=False, lane=0):
    """Arrows follow actual segments; stationary tracks get no fake direction."""
    ax.plot(
        points[:, 0],
        points[:, 1],
        "--" if predicted else "-",
        color=color,
        lw=1.9 if predicted else 2.7,
        alpha=0.9,
        zorder=3 if predicted else 2,
    )
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    total = lengths.sum()
    # Hollow predictions surround filled GT markers when endpoints coincide.
    for point, marker in ((points[0], "o"), (points[-1], "s")):
        ax.scatter(
            *point,
            marker=marker,
            s=80 if predicted else 38,
            facecolors="white" if predicted else color,
            edgecolors=color,
            linewidths=1.8,
            zorder=5 if predicted else 6,
        )
    kind = "Pred" if predicted else "GT"
    offset = (-16 - 13 * lane) if predicted else (10 + 10 * lane)

    def tag(point, suffix, dy):
        if not label:
            return
        right = point[0] > sum(ax.get_xlim()) / 2
        ax.annotate(
            f"{label} {kind} {suffix}",
            point,
            xytext=(-8 if right else 8, dy),
            textcoords="offset points",
            ha="right" if right else "left",
            fontsize=7,
            color=color,
            arrowprops={"arrowstyle": "-", "color": color, "lw": 0.6, "alpha": 0.6},
        )

    if total < 1e-5:
        tag(points[0], "S=E", offset)
        return
    tag(points[0], "S", offset)
    tag(points[-1], "E", -offset)
    distance = np.concatenate(([0.0], np.cumsum(lengths)))

    # Arclength interpolation keeps short/nonuniform trajectories legible.
    def at(fraction):
        value = total * fraction
        i = min(np.searchsorted(distance, value, side="right") - 1, len(lengths) - 1)
        return points[i] + (points[i + 1] - points[i]) * (value - distance[i]) / max(
            lengths[i], 1e-12
        )

    for fraction in (0.35, 0.72):
        ax.annotate(
            "",
            xy=at(fraction + 0.07),
            xytext=at(fraction - 0.07),
            arrowprops={
                "arrowstyle": "-|>",
                "edgecolor": color,
                "facecolor": "white" if predicted else color,
                "lw": 1.6,
                "mutation_scale": 15,
            },
            zorder=7,
        )


def render(before_path, after_path, output):
    before = json.loads(Path(before_path).read_text())
    after = json.loads(Path(after_path).read_text())
    previous = {row["sample_id"]: row for row in before["samples"]}
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    history_path = output / "rgb_history" / "manifest.json"
    history_prefix = "rgb_history/"
    if not history_path.exists():
        history_path = output.parent / "rgb_history" / "manifest.json"
        history_prefix = "../rgb_history/"
    history_manifest = (
        json.loads(history_path.read_text()) if history_path.exists() else {}
    )
    histories = {row["sample_id"]: row for row in history_manifest.get("samples", [])}
    cards = []
    for index, row in enumerate(after["samples"]):
        old = previous[row["sample_id"]]
        fig, axes = plt.subplots(1, 2, figsize=(14, 6), layout="constrained")
        points = [np.zeros((1, 2))]
        for sample in (old, row):
            for match in sample["matches"]:
                points.extend(
                    [trajectory_points(match), trajectory_points(match, True)]
                )
            matched = {m["query"] for m in sample["matches"]}
            points.extend(
                np.asarray(q)
                for i, q in enumerate(sample["queries"])
                if i not in matched and sample["probabilities"][i] >= 0.5
            )
        points = np.concatenate(points)
        padding = np.maximum(0.7, (points.max(0) - points.min(0)) * 0.12)
        low = points.min(0) - padding
        high = points.max(0) + padding
        fig.set_size_inches(
            14, max(4.4, min(9.0, 6.0 * (high[1] - low[1]) / (high[0] - low[0]) + 2.3))
        )
        people = sorted({m["person_id"] for m in row["matches"]})
        colors = {person: PALETTE[i % len(PALETTE)] for i, person in enumerate(people)}
        for ax, sample, label in zip(
            axes, (old, row), ("Before training", f"Step {after['step']}")
        ):
            ax.set_xlim(low[0], high[0])
            ax.set_ylim(low[1], high[1])
            for match in sample["matches"]:
                color = colors[match["person_id"]]
                person = f"P{match['person_id']}"
                draw_trajectory(
                    ax,
                    trajectory_points(match),
                    color,
                    person,
                    lane=people.index(match["person_id"]),
                )
                draw_trajectory(
                    ax,
                    trajectory_points(match, True),
                    color,
                    person,
                    True,
                    lane=people.index(match["person_id"]),
                )
            matched = {m["query"] for m in sample["matches"]}
            for q, (pred, prob) in enumerate(
                zip(sample["queries"], sample["probabilities"])
            ):
                if q not in matched and prob >= 0.5:
                    draw_trajectory(ax, np.asarray(pred), "#888888", "", True)
            ax.scatter([0], [0], marker=">", s=80, color="#111827", zorder=9)
            ax.annotate(
                "Camera",
                (0, 0),
                xytext=(5, -15),
                textcoords="offset points",
                fontsize=8,
            )
            ax.set(
                xlim=(low[0], high[0]),
                ylim=(low[1], high[1]),
                xlabel="Forward (m)",
                ylabel="Left (m)",
                title=label,
            )
            ax.set_aspect("equal", adjustable="box")
            ax.grid(alpha=0.2)
            handles = [
                Line2D(
                    [0],
                    [0],
                    color=colors[m["person_id"]],
                    lw=3,
                    label=f"P{m['person_id']} / Q{m['query']} / p={m['probability']:.2f} / ADE={m['ade_m']:.2f}m",
                )
                for m in sample["matches"]
            ]
            ax.legend(
                handles=handles,
                loc="upper center",
                bbox_to_anchor=(0.5, -0.20),
                ncol=2,
                fontsize=7,
                frameon=False,
            )
        title = f"{row['group'].replace('navdp_offline_', '')} | episode {row['episode']}, frame {row['frame']}"
        fig.suptitle(
            title
            + "\nGT: solid + filled markers    |    Prediction: dashed + hollow markers\n"
            "Circle = START (S)    Square = END (E)    Arrows = motion direction",
            fontsize=11,
        )
        name = f"sample_{index:02d}.png"
        fig.savefig(output / name, dpi=145, bbox_inches="tight", pad_inches=0.2)
        plt.close(fig)
        history_html = ""
        history = histories.get(row["sample_id"])
        if history:
            tiles = []
            for frame in history["frames"]:
                current = frame["current"]
                offset = frame["requested_offset_s"]
                caption = "当前 t=0" if current else f"t{offset:+.2f}s"
                if frame["padding"]:
                    caption += (
                        " · 首帧填充"
                        if frame["padding"] == "repeat_first"
                        else " · 零填充"
                    )
                else:
                    caption += f" · 帧 {frame['source_frame']}"
                path = history_prefix + frame["file"]
                actual = frame["actual_offset_s"]
                tooltip = (
                    f"实际来源帧：{frame['source_frame']}；实际相对时间：{actual}s"
                )
                tiles.append(
                    f'<figure class="rgb-item {"rgb-current" if current else ""}">'
                    f'<a href="{html.escape(path)}" title="{html.escape(tooltip)}"><img loading="lazy" src="{html.escape(path)}"></a>'
                    f"<figcaption>{html.escape(caption)}</figcaption></figure>"
                )
            history_html = (
                '<h3>模型实际输入的 RGB 历史（从旧到新）</h3><div class="rgb-grid">'
                + "".join(tiles)
                + "</div>"
            )
            if any(f["padding"] for f in history["frames"]):
                history_html += '<p class="rgb-note">标注“填充”的槽位没有更早的真实图像；这里展示的重复帧或黑帧与模型输入一致，不代表额外的运动观测。</p>'
        cards.append(
            f'<article><h2>{html.escape(title)}</h2>{history_html}<a href="{name}"><img src="{name}"></a></article>'
        )
    motion_html = ""
    if "motion_metrics" in after:
        mm = after["motion_metrics"]
        rows = []
        for label, key in (
            ("全部匹配行人", "all"),
            ("运动行人（GT路程≥0.5m）", "moving"),
        ):
            m = mm[key]
            if m["stationary_ade_m"] is None:
                continue
            rows.append(
                f"<tr><td>{label}</td><td>{m['stationary_ade_m']:.3f}</td>"
                f"<td>{m['ade_gain_over_stationary_m']:+.3f}</td>"
                f"<td>{m['motion_ade_m']:.3f}</td><td>{m['zero_motion_ade_m']:.3f}</td>"
                f"<td>{m['velocity_rmse_mps']:.3f}</td></tr>"
            )
        motion_html = (
            '<h2>运动预测是否优于不动？</h2><table cellpadding="8"><tr>'
            "<th>样本</th><th>同起点静止 ADE /m</th><th>ADE 改善 /m（正为好）</th>"
            "<th>去定位误差的运动 ADE /m</th><th>零运动 ADE /m</th><th>速度 RMSE /m/s</th>"
            "</tr>"
            + "".join(rows)
            + "</table><p>静止基线使用模型自己的预测当前位置，保持所有未来位置不动；"
            "与模型使用同一次匹配，不用 GT 起点替换它。运动 ADE 分别减去各自起点，单独衡量未来运动。</p>"
        )
    random_samples = "random" in after.get("selection", "")
    sample_label = "随机验证样本" if random_samples else "固定验证样本"
    sampling_note = (
        "每个训练快照重新随机抽样，并避开上一批的 episode；不同快照的平均误差不宜直接比较。"
        if random_samples
        else "使用固定样本，可以比较不同快照。"
    )
    title = f"Pedestrian GT supervision — step {after['step']}"
    text = f"""<!doctype html><meta charset="utf-8"><title>{title}</title>
<style>body{{font:16px system-ui;background:#f1f4f8;color:#172331;margin:30px auto;max-width:1300px;padding:0 16px}}article{{background:white;border-radius:12px;padding:12px;margin:20px 0}}img{{width:100%}}h2{{font-size:17px}}.metrics{{background:#fff;padding:20px;border-radius:12px}}.rgb-grid{{display:grid;grid-template-columns:repeat(8,minmax(130px,1fr));gap:8px;overflow-x:auto;padding:5px 0}}.rgb-item{{margin:0;background:#eef2f6;border:2px solid transparent;border-radius:6px;overflow:hidden}}.rgb-item img{{display:block;width:100%;height:auto}}.rgb-item figcaption{{font-size:12px;padding:6px}}.rgb-current{{border-color:#159566}}.rgb-note{{font-size:13px;color:#5a6470}}h3{{font-size:15px}}
</style>
<h1>行人预测轨迹与 GT 对照 · step {after["step"]}</h1>
<div class="metrics">{sample_label}上的平均 ADE：<b>{before["mean_ade_m"]:.3f} → {after["mean_ade_m"]:.3f} m</b>；FDE：<b>{before["mean_fde_m"]:.3f} → {after["mean_fde_m"]:.3f} m</b>。
{motion_html}
<p>{sampling_note}</p>
<p>共 {len(after["samples"])} 个未参与训练的固定样本。实线为 GT，虚线为匹配后的预测；同色代表同一个 GT 行人。p 为存在概率。每个人独立配色，GT 与对应预测同色。圆圈是起点 S，方块是终点 E；GT 标记实心、预测标记空心，箭头表示运动方向。静止轨迹标为 S=E，不画虚假方向。横轴向前、纵轴向左，单位米。</p>
<p>即使存在概率低于 0.5，也展示匹配预测，避免只看高置信预测。当前位置包含在轨迹起点中，未匹配的高置信 query 用灰色显示。该小样本预览不代表全量验证结果，也不衡量闭环避障表现。</p></div>
{"".join(cards)}"""
    (output / "index.html").write_text(text)
    (output / "summary.json").write_text(
        json.dumps(
            {
                "step": after["step"],
                "before_ade_m": before["mean_ade_m"],
                "after_ade_m": after["mean_ade_m"],
                "before_fde_m": before["mean_fde_m"],
                "after_fde_m": after["mean_fde_m"],
                "samples": len(after["samples"]),
            },
            indent=2,
        )
    )
    print(output / "index.html")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", required=True)
    parser.add_argument("--after", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    render(args.before, args.after, args.output)
