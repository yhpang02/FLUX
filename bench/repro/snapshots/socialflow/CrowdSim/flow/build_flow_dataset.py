"""Build a flow-policy training dataset from a raw PPO rollout buffer.

Reads raw_*.pt (produced by collect_ppo_buffer.py) and applies a
sliding window of length H to produce (obs, depth, traj) training
samples.  The raw buffer stores per-episode data (no interleaving),
so each episode is a contiguous trajectory.

Output saved as:
    output/dataset_H{H}_YYYYMMDD_HHMMSS.pt

Dataset schema
--------------
    obs   : (N, obs_dim)         robot observation (vector only) at window start
    depth : (N, depth_h, w)      depth image at window start (or None)
    map   : (N, map_h, w)        ego-centric occupancy patch at window start (or None)
    rgb   : (N, 3, rgb_h, w)     RGB image at window start (or None, uint8)
    traj  : (N, H, 2)            H consecutive actions in the window
    meta  : dict                 dataset hyper-parameters

Usage
-----
    python CrowdSim/flow/build_flow_dataset.py \\
        --raw-buffer output/raw_20260702_130000.pt \\
        --horizon    8

Multiple horizons from the same raw buffer:
    for H in 4 8 16; do
        python CrowdSim/flow/build_flow_dataset.py --raw-buffer raw.pt --horizon $H
    done
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import sys

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ─────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Build sliding-window flow dataset from raw PPO buffer.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--raw-buffer", required=True,
                   help="Path to raw_*.pt produced by collect_ppo_buffer.py")
    p.add_argument("--horizon",    type=int, default=8,
                   help="Sliding window length H (number of actions per sample).")
    p.add_argument("--output-dir", default=None,
                   help="Output directory. Defaults to same directory as --raw-buffer.")
    p.add_argument(
        "--depth-max-range",
        type=float,
        default=None,
        help=(
            "Metric range used to normalize depth. Required only when recovered "
            "raw-buffer metadata does not contain depth_max_range."
        ),
    )
    return p.parse_args()


def build_dataset(
    raw: dict,
    horizon: int,
    depth_max_range: float | None = None,
) -> dict:
    """Apply sliding window to per-episode raw rollout data.

    The raw buffer now stores a list of episodes (no interleaving):
        raw["episodes"] = [
            {"obs": (T_i, D), "depth": (T_i, d, d), "action": (T_i, 2)},
            ...
        ]

    Each episode is a contiguous trajectory.  We apply the sliding window
    within each episode — no cross-episode windows are possible.

    Parameters
    ----------
    raw:
        Dict with key "episodes" (list of episode dicts).
    horizon:
        Window length H.

    Returns
    -------
    Dataset dict with obs (N, D), depth (N, d, d), traj (N, H, 2).
    """
    episodes = raw["episodes"]  # list of {"obs": (T, D), "depth": (T, d, d), "map": (T, m, m), "rgb": (T, 3, R, R), "action": (T, 2)}

    obs_out:  list[torch.Tensor] = []
    traj_out: list[torch.Tensor] = []
    neighbor_out: list[torch.Tensor] = []
    neighbor_mask_out: list[torch.Tensor] = []
    episode_id_out: list[int] = []

    discarded_episodes = 0

    has_depth = episodes[0].get("depth") is not None if episodes else False
    dep_out: list[torch.Tensor] | None = [] if has_depth else None
    has_map = episodes[0].get("map") is not None if episodes else False
    map_out: list[torch.Tensor] | None = [] if has_map else None
    has_rgb = episodes[0].get("rgb") is not None if episodes else False
    rgb_out: list[torch.Tensor] | None = [] if has_rgb else None

    meta_in = raw.get("meta", {})
    stored_depth_range = float(meta_in.get("depth_max_range", -1.0))
    if depth_max_range is not None and depth_max_range <= 0.0:
        raise ValueError("depth_max_range must be positive")
    if has_depth and stored_depth_range <= 0.0 and depth_max_range is None:
        raise ValueError(
            "Raw buffer has normalized depth but no depth_max_range metadata. "
            "Pass --depth-max-range with the value used during collection "
            "(5.0 for CrowdSim/config/collect/ppo.yaml)."
        )
    resolved_depth_range = (
        float(depth_max_range) if depth_max_range is not None else stored_depth_range
    )
    if (
        has_depth
        and depth_max_range is not None
        and stored_depth_range > 0.0
        and abs(stored_depth_range - depth_max_range) > 1e-6
    ):
        raise ValueError(
            f"Explicit depth_max_range={depth_max_range} conflicts with raw "
            f"buffer metadata depth_max_range={stored_depth_range}."
        )

    for episode_id, ep in enumerate(episodes):
        e_obs = ep["obs"]     # (T, D) — vector only now
        missing = {"neighbors", "neighbor_mask"} - ep.keys()
        if missing:
            raise ValueError(
                f"Episode {episode_id} is missing required fields: {sorted(missing)}. "
                "The flow dataset requires independent neighbor channels."
            )
        e_neighbors = ep["neighbors"]
        e_neighbor_mask = ep["neighbor_mask"]
        e_dep = ep.get("depth")  # (T, d, d) or None
        e_map = ep.get("map")    # (T, m, m) or None
        e_rgb = ep.get("rgb")    # (T, 3, R, R) or None
        e_act = ep["action"]  # (T, 2)
        lengths = {
            "obs": len(e_obs), "neighbors": len(e_neighbors),
            "neighbor_mask": len(e_neighbor_mask), "action": len(e_act),
        }
        for name, value in (("depth", e_dep), ("map", e_map), ("rgb", e_rgb)):
            if value is not None:
                lengths[name] = len(value)
        if len(set(lengths.values())) != 1:
            raise ValueError(f"Episode fields have inconsistent lengths: {lengths}")
        if e_neighbors.ndim != 3 or e_neighbors.shape[-1] != 5:
            raise ValueError(f"Expected neighbors [T,K,5], got {tuple(e_neighbors.shape)}")
        if tuple(e_neighbor_mask.shape) != tuple(e_neighbors.shape[:2]):
            raise ValueError(
                f"neighbor_mask {tuple(e_neighbor_mask.shape)} does not match "
                f"neighbors {tuple(e_neighbors.shape)}"
            )
        if (e_dep is not None) != has_depth or (e_map is not None) != has_map or (e_rgb is not None) != has_rgb:
            raise ValueError("All episodes must use the same depth/map/rgb modalities")
        if e_dep is not None and (
            e_dep.ndim != 3 or tuple(e_dep.shape[-2:]) != (224, 224)
        ):
            raise ValueError(
                f"Flow depth must be [T,224,224], got {tuple(e_dep.shape)}. "
                "Recollect with a 224x224 depth configuration."
            )
        # Final clip: v_lin ∈ [0, 1], v_ang ∈ [-1, 1].
        # Guards against any upstream pipeline that stored unclamped values.
        e_act = e_act.clone()
        e_act[:, 0] = e_act[:, 0].clamp(0.0, 1.0)
        e_act[:, 1] = e_act[:, 1].clamp(-1.0, 1.0)
        T = e_obs.shape[0]

        if T < horizon:
            discarded_episodes += 1
            continue

        # Sliding window within this episode (stride=1)
        for start in range(T - horizon + 1):
            obs_out.append(e_obs[start])          # (D,)
            neighbor_out.append(e_neighbors[start])
            neighbor_mask_out.append(e_neighbor_mask[start])
            episode_id_out.append(episode_id)
            if has_depth and e_dep is not None and dep_out is not None:
                dep_out.append(e_dep[start])      # (d, d)
            if has_map and e_map is not None and map_out is not None:
                map_out.append(e_map[start])      # (m, m)
            if has_rgb and e_rgb is not None and rgb_out is not None:
                # Keep uint8 [0,255] in the dataset — saves 4× disk vs float32.
                # Conversion to float32 [0,1] happens in the training DataLoader
                # collate_fn (see train_flow.py).
                rgb_out.append(e_rgb[start])
            traj_out.append(e_act[start: start + horizon])  # (H, 2)

    if not obs_out:
        raise RuntimeError(
            f"No valid windows found for horizon={horizon}. "
            f"Got {len(episodes)} episodes, all shorter than {horizon}."
        )

    print(f"[Build]  episodes={len(episodes)}  "
          f"discarded_episodes={discarded_episodes}  "
          f"horizon={horizon}  windows={len(obs_out):,}")

    depth_data = torch.stack(dep_out) if has_depth and dep_out else None
    depth_size = depth_data.shape[-1] if depth_data is not None else 0
    map_data = torch.stack(map_out) if has_map and map_out else None
    map_size = map_data.shape[-1] if map_data is not None else 0
    rgb_data = torch.stack(rgb_out) if has_rgb and rgb_out else None
    rgb_size = rgb_data.shape[-1] if rgb_data is not None else 0

    return {
        "obs":   torch.stack(obs_out),
        "neighbors": torch.stack(neighbor_out),
        "neighbor_mask": torch.stack(neighbor_mask_out),
        "episode_id": torch.as_tensor(episode_id_out, dtype=torch.long),
        "depth": depth_data,
        "map":   map_data,
        "rgb":   rgb_data,
        "traj":  torch.stack(traj_out),
        "meta": {
            "horizon":      horizon,
            "n_samples":    len(obs_out),
            "obs_dim":      obs_out[0].shape[0],
            "num_neighbors": neighbor_out[0].shape[0],
            "neighbor_dim": neighbor_out[0].shape[1],
            "schema_version": 2,
            "depth_size":   depth_size,
            "depth_max_range": resolved_depth_range if has_depth else -1.0,
            "has_depth":    has_depth,
            "map_size":     map_size,
            "has_map":      has_map,
            "rgb_size":     rgb_size,
            "has_rgb":      has_rgb,
            "num_episodes": len(episodes),
            "source":       str(meta_in.get("ppo_ckpt", meta_in.get("algorithm", "unknown"))),
        },
    }


def main() -> None:
    args = parse_args()

    print(f"[Build] Loading raw buffer: {args.raw_buffer}")
    raw = torch.load(args.raw_buffer, map_location="cpu", weights_only=False)
    n_episodes = len(raw.get("episodes", []))
    total_steps = sum(ep["obs"].shape[0] for ep in raw.get("episodes", []))
    obs_dim = raw["episodes"][0]["obs"].shape[1] if n_episodes > 0 else 0
    print(f"  episodes={n_episodes:,}  total_steps={total_steps:,}  obs_dim={obs_dim}")

    dataset = build_dataset(
        raw,
        horizon=args.horizon,
        depth_max_range=args.depth_max_range,
    )

    # Save to same directory as raw buffer by default
    buf_dir  = Path(args.output_dir) if args.output_dir else Path(args.raw_buffer).parent
    ts       = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = buf_dir / f"dataset_H{args.horizon:02d}_{ts}.pt"
    torch.save(dataset, out_path)
    size_mb  = out_path.stat().st_size / 1e6
    print(f"[Build] Saved → {out_path}  ({size_mb:.1f} MB)  "
          f"samples={dataset['meta']['n_samples']:,}")


if __name__ == "__main__":
    main()
