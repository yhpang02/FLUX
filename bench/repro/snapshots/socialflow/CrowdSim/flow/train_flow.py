"""Train FlowTrajectoryPolicy via Conditional Flow Matching (CFM).

Reads dataset_H*.pt produced by build_flow_dataset.py and trains
FlowTrajectoryPolicy with the CFM imitation loss.

Output layout (one timestamped run per invocation):
    output/flow_policy/
    ├── latest  →  YYYYMMDD_HHMMSS/
    └── YYYYMMDD_HHMMSS/
        ├── ckpt/
        │   ├── flow_epoch0010.pt
        │   └── flow_latest.pt
        └── eval/       ← populated by eval_flow_policy.py

Usage
-----
    python CrowdSim/train_flow.py \\
        --dataset   output/flow_policy/buffers/dataset_H08_20260702.pt \\
        --output-dir output/flow_policy

Optional warm-start from PPO encoder:
    python CrowdSim/train_flow.py \\
        --dataset  ... \\
        --ppo-ckpt output/crowdsim_robot_ppo/latest/robot_ppo_latest.pt \\
        --load-encoder-from-ppo
"""

from __future__ import annotations

import argparse
import math
from datetime import datetime
from pathlib import Path
import subprocess, sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch  # noqa: E402
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, TensorDataset

torch.set_float32_matmul_precision("high")

from CrowdSim.flow.flow_policy import (  # noqa: E402
    FlowTrajectoryPolicy,
    integrate_normalized_actions_midpoint,
    print_flow_model_summary,
)
from CrowdSim.utils.config_loader import cfg_path as _cfg_path, load_config  # noqa: E402


def cfg_path(p: str) -> Path:
    return _cfg_path(p, PROJECT_ROOT)


# ─────────────────────────────────────────────────────────────────
# Directory helpers
# ─────────────────────────────────────────────────────────────────

def make_run_dir(base: Path) -> Path:
    """Create <base>/YYYYMMDD_HHMMSS/{ckpt,eval}/ and update latest symlink."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir   = base / timestamp
    suffix    = 1
    while run_dir.exists():
        run_dir = base / f"{timestamp}_{suffix:02d}"
        suffix += 1
    (run_dir / "ckpt").mkdir(parents=True)
    (run_dir / "eval").mkdir(parents=True)
    latest = base / "latest"
    if latest.is_symlink() or latest.exists():
        latest.unlink()
    latest.symlink_to(run_dir.name, target_is_directory=True)
    return run_dir


# ─────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Train FlowTrajectoryPolicy from a pre-built dataset.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--dataset",      required=True, nargs="+",
                   help="One or more dataset_H*.pt files.")
    p.add_argument("--env-config",   default="CrowdSim/config/train/flow_spatial.yaml")
    p.add_argument("--eval-env-config", default="CrowdSim/config/eval/flow.yaml",
                   help="Full simulator config used only by the final auto-eval.")
    p.add_argument("--output-dir",   default="output/flow_policy")
    # The remaining flags default to None so the yaml ``train:`` section in
    # --env-config wins; CLI flags still override when passed explicitly.
    p.add_argument("--epochs",       type=int,   default=None)
    p.add_argument("--batch-size",   type=int,   default=None)
    p.add_argument("--lr",           type=float, default=None)
    p.add_argument("--save-every",   type=int,   default=None)
    p.add_argument("--val-ratio",    type=float, default=None)
    p.add_argument("--val-samples",  type=int,   default=None,
                   help="Generated candidates per validation state for Best-of-N ADE.")
    p.add_argument("--val-batches",  type=int,   default=None,
                   help="Maximum validation batches per epoch. 0 evaluates all.")
    p.add_argument("--val-every", type=int, default=None,
                   help="Run validation every N epochs (and always on the final epoch).")
    p.add_argument("--num-workers", type=int, default=None,
                   help="DataLoader worker processes.")
    p.add_argument("--prefetch-factor", type=int, default=None,
                   help="Batches prefetched by each DataLoader worker.")
    # Model capacity
    p.add_argument("--decoder-dim",    type=int, default=None)
    p.add_argument("--decoder-layers", type=int, default=None)
    # Encoder warm-start
    p.add_argument("--ppo-ckpt",     default=None)
    p.add_argument("--load-encoder-from-ppo", action="store_true", default=None)
    p.add_argument("--navdp-pretrained", default=None,
                   help="FLUX checkpoint used to initialize the complete RGBD backbone")
    # WTA
    p.add_argument("--wta-K",  type=int, default=None,
                   help="K noise candidates for WTA. 0 = standard CFM.")
    # Misc
    p.add_argument("--no-wandb",     action="store_true", default=None)
    p.add_argument("--no-auto-eval", action="store_true", default=None)
    return p.parse_args()


def _cfg_value(cli_val, yaml_val, fallback):
    """CLI override > yaml value > hard-coded fallback.

    ``cli_val`` is None when the flag was not passed (argparse defaults are
    None so we can tell "user did not specify" apart from "user passed
    False/0").  ``yaml_val`` is read from the ``train:`` section of the
    env-config; ``fallback`` is the original hard-coded default.
    """
    if cli_val is not None:
        return cli_val
    if yaml_val is not None:
        return yaml_val
    return fallback


# ─────────────────────────────────────────────────────────────────
# Training loop
# ─────────────────────────────────────────────────────────────────

class TemporalFlowDataset(Dataset):
    """Build episode-safe RGB histories lazily without duplicating images."""

    def __init__(
        self,
        obs: torch.Tensor,
        neighbors: torch.Tensor,
        neighbor_mask: torch.Tensor,
        depth: torch.Tensor,
        rgb: torch.Tensor,
        trajectory: torch.Tensor,
        episode_ids: torch.Tensor,
        memory_size: int = 8,
    ) -> None:
        if episode_ids is None or len(episode_ids) != len(rgb):
            raise ValueError("NavDP training requires an episode_id for every RGB frame")
        self.tensors = (obs, neighbors, neighbor_mask, depth, trajectory)
        self.rgb = rgb
        self.history_indices = torch.empty(
            len(rgb), memory_size, dtype=torch.long
        )
        episode_start = 0
        for index in range(len(rgb)):
            if index == 0 or episode_ids[index] != episode_ids[index - 1]:
                episode_start = index
            first = max(episode_start, index - memory_size + 1)
            valid = torch.arange(first, index + 1, dtype=torch.long)
            # -1 denotes FLUX's official black-frame padding at episode start.
            padding = valid.new_full((memory_size - len(valid),), -1)
            self.history_indices[index] = torch.cat((padding, valid))

    def __len__(self) -> int:
        return len(self.rgb)

    def __getitem__(self, index: int):
        obs, neighbors, neighbor_mask, depth, trajectory = (
            tensor[index] for tensor in self.tensors
        )
        history_indices = self.history_indices[index]
        rgb_history = self.rgb[history_indices.clamp_min(0)].clone()
        rgb_history[history_indices < 0] = 0
        return obs, neighbors, neighbor_mask, depth, rgb_history, trajectory

def _actions_to_positions(
    actions: torch.Tensor,
    max_linear_velocity: float,
    max_angular_velocity: float,
    dt: float,
) -> torch.Tensor:
    """Integrate commands with the same midpoint rule as the real vehicle."""
    return integrate_normalized_actions_midpoint(
        actions,
        max_linear_velocity,
        max_angular_velocity,
        dt,
    )


@torch.no_grad()
def evaluate_validation(
    flow: FlowTrajectoryPolicy,
    loader: DataLoader,
    *,
    device: str,
    has_rgb: bool,
    n_samples: int,
    max_batches: int,
    max_linear_velocity: float,
    max_angular_velocity: float,
    dt: float,
) -> dict[str, float]:
    """Evaluate validation CFM loss and Best-of-N action/trajectory ADE."""
    flow.eval()
    totals = {
        key: torch.zeros((), device=device)
        for key in ("cfm_loss", "action_ade", "traj_ade")
    }
    non_blocking = device == "cuda"
    count = 0
    for batch_idx, batch in enumerate(loader):
        if max_batches > 0 and batch_idx >= max_batches:
            break
        if has_rgb:
            obs, neighbors, mask, depth, rgb, target = batch
            # The policy owns the single train/eval/deployment RGB contract.
            rgb = rgb.to(device, non_blocking=non_blocking)
        else:
            obs, neighbors, mask, depth, target = batch
            rgb = None
        obs = obs.to(device, non_blocking=non_blocking)
        neighbors = neighbors.to(device, non_blocking=non_blocking)
        mask = mask.to(device, non_blocking=non_blocking)
        depth = depth.to(device, non_blocking=non_blocking)
        target = target.to(device, non_blocking=non_blocking)

        # The frozen NavDP encoder dominates visual compute.  Encode it once
        # and reuse the exact same condition for loss and trajectory sampling.
        condition = flow._build_cond(obs, depth, rgb, neighbors, mask)
        cfm = flow.cfm_loss(obs, depth, target, condition=condition)
        generated = flow.sample(
            obs, n_samples=n_samples, condition=condition
        )
        action_errors = torch.linalg.vector_norm(
            generated - target.unsqueeze(1), dim=-1
        ).mean(dim=-1)
        best_idx = action_errors.argmin(dim=1)
        rows = torch.arange(generated.shape[0], device=generated.device)
        best_actions = generated[rows, best_idx]

        pred_xy = _actions_to_positions(
            best_actions, max_linear_velocity, max_angular_velocity, dt
        )
        target_xy = _actions_to_positions(
            target, max_linear_velocity, max_angular_velocity, dt
        )
        traj_ade = torch.linalg.vector_norm(pred_xy - target_xy, dim=-1).mean(dim=-1)
        batch_size = obs.shape[0]
        totals["cfm_loss"] += cfm * batch_size
        totals["action_ade"] += action_errors[rows, best_idx].sum()
        totals["traj_ade"] += traj_ade.sum()
        count += batch_size

    if count == 0:
        raise RuntimeError("Validation loader produced no batches")
    return {key: float(value.item()) / count for key, value in totals.items()}


def train(
    flow: FlowTrajectoryPolicy,
    obs_data: torch.Tensor,
    dep_data: torch.Tensor,
    traj_data: torch.Tensor,
    neighbor_data: torch.Tensor,
    neighbor_mask_data: torch.Tensor,
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    run_dir: Path,
    save_every: int,
    device: str,
    wta_K: int = 0,
    wandb_run=None,
    rgb_data: torch.Tensor | None = None,
    val_ratio: float = 0.1,
    val_samples: int = 8,
    val_batches: int = 0,
    val_every: int = 1,
    num_workers: int = 4,
    prefetch_factor: int = 2,
    max_linear_velocity: float = 1.0,
    max_angular_velocity: float = 1.0,
    control_hz: float = 25.0,
    episode_ids: torch.Tensor | None = None,
) -> None:
    has_rgb = flow.rgb_enabled and rgb_data is not None
    if not 0.0 < val_ratio < 1.0:
        raise ValueError(f"val_ratio must be in (0,1), got {val_ratio}")
    if val_every <= 0:
        raise ValueError(f"val_every must be positive, got {val_every}")
    if num_workers < 0:
        raise ValueError(f"num_workers must be non-negative, got {num_workers}")
    if prefetch_factor <= 0:
        raise ValueError(f"prefetch_factor must be positive, got {prefetch_factor}")
    if len(obs_data) < 2:
        raise ValueError("At least two samples are required for train/validation split")
    if has_rgb and flow.visual_backbone_type == "navdp":
        full_dataset = TemporalFlowDataset(
            obs_data, neighbor_data, neighbor_mask_data, dep_data,
            rgb_data, traj_data, episode_ids, memory_size=8,
        )
    elif has_rgb:
        full_dataset = TensorDataset(
            obs_data, neighbor_data, neighbor_mask_data, dep_data, rgb_data, traj_data
        )
    else:
        full_dataset = TensorDataset(
            obs_data, neighbor_data, neighbor_mask_data, dep_data, traj_data
        )

    split_generator = torch.Generator().manual_seed(42)
    if episode_ids is not None and torch.unique(episode_ids).numel() >= 2:
        unique_episodes = torch.unique(episode_ids, sorted=True)
        episode_order = unique_episodes[
            torch.randperm(len(unique_episodes), generator=split_generator)
        ]
        n_val_episodes = max(
            1, min(len(episode_order) - 1, round(len(episode_order) * val_ratio))
        )
        val_episode_ids = episode_order[:n_val_episodes]
        val_selector = torch.isin(episode_ids, val_episode_ids)
        val_indices = val_selector.nonzero(as_tuple=False).squeeze(-1)
        train_indices = (~val_selector).nonzero(as_tuple=False).squeeze(-1)
        split_kind = (
            f"episode-level ({n_val_episodes}/{len(unique_episodes)} validation episodes)"
        )
    else:
        val_size = max(1, min(len(full_dataset) - 1, round(len(full_dataset) * val_ratio)))
        indices = torch.randperm(len(full_dataset), generator=split_generator)
        val_indices, train_indices = indices[:val_size], indices[val_size:]
        split_kind = "sample-level fallback (dataset has no episode_id)"

    loader_kwargs = {
        "num_workers": num_workers,
        "pin_memory": device == "cuda",
        "persistent_workers": num_workers > 0,
    }
    if num_workers > 0:
        loader_kwargs["prefetch_factor"] = prefetch_factor

    loader = DataLoader(
        torch.utils.data.Subset(full_dataset, train_indices.tolist()),
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        **loader_kwargs,
    )
    val_loader = DataLoader(
        torch.utils.data.Subset(full_dataset, val_indices.tolist()),
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        **loader_kwargs,
    )
    if len(loader) == 0:
        raise ValueError("Training split is smaller than batch_size; reduce batch_size")
    # Only optimize trainable params; the complete FLUX RGBD backbone is frozen.
    trainable_params = [p for p in flow.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=lr * 0.1,
    )
    ckpt_dir  = run_dir / "ckpt"
    use_amp   = (device == "cuda")
    scaler    = torch.amp.GradScaler("cuda", enabled=use_amp)

    print(f"\n[Train] train={len(train_indices):,}  val={len(val_indices):,}  "
          f"split={split_kind}  batch={batch_size}  epochs={epochs}  lr={lr}  "
          f"wta_K={wta_K}  "
          f"workers={num_workers}  prefetch={prefetch_factor if num_workers else 0}  "
          f"val_every={val_every}  amp={'on' if use_amp else 'off'}")

    for epoch in range(1, epochs + 1):
        flow.train()
        # Accumulate detached losses on-device. Calling .item() every batch
        # would serialize CPU and GPU tens of thousands of times per epoch.
        total_cfm = torch.zeros((), device=device)

        for batch in loader:
            if has_rgb:
                obs_b, neighbor_b, neighbor_mask_b, dep_b, rgb_b, traj_b = batch
                # Keep uint8 [0,255]; the policy normalizes identically in all
                # execution paths.
                rgb_b = rgb_b.to(device, non_blocking=use_amp)
            else:
                obs_b, neighbor_b, neighbor_mask_b, dep_b, traj_b = batch
                rgb_b = None
            obs_b  = obs_b.to(device, non_blocking=use_amp)
            dep_b  = dep_b.to(device, non_blocking=use_amp)
            traj_b = traj_b.to(device, non_blocking=use_amp)
            neighbor_b = neighbor_b.to(device, non_blocking=use_amp)
            neighbor_mask_b = neighbor_mask_b.to(device, non_blocking=use_amp)

            with torch.amp.autocast('cuda', enabled=use_amp):
                if wta_K > 0:
                    loss_cfm = flow.cfm_loss_wta(obs_b, dep_b, traj_b, K=wta_K, rgb=rgb_b,
                                                 neighbors=neighbor_b, neighbor_mask=neighbor_mask_b)
                else:
                    loss_cfm = flow.cfm_loss(obs_b, dep_b, traj_b, rgb=rgb_b,
                                             neighbors=neighbor_b, neighbor_mask=neighbor_mask_b)

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss_cfm).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(trainable_params, 1.0)
            scaler.step(optimizer)
            scaler.update()
            total_cfm += loss_cfm.detach()

        scheduler.step()
        n       = len(loader)
        avg_cfm = float(total_cfm.item()) / n
        cur_lr  = scheduler.get_last_lr()[0]
        should_validate = epoch % val_every == 0 or epoch == epochs
        val = None
        if should_validate:
            fork_devices = [torch.cuda.current_device()] if device == "cuda" else []
            with torch.random.fork_rng(devices=fork_devices):
                torch.manual_seed(12345)
                val = evaluate_validation(
                    flow,
                    val_loader,
                    device=device,
                    has_rgb=has_rgb,
                    n_samples=val_samples,
                    max_batches=val_batches,
                    max_linear_velocity=max_linear_velocity,
                    max_angular_velocity=max_angular_velocity,
                    dt=1.0 / max(control_hz, 1.0e-6),
                )
            print(f"  epoch {epoch:3d}/{epochs}  train_cfm={avg_cfm:.5f}  "
                  f"val_cfm={val['cfm_loss']:.5f}  "
                  f"action_ADE={val['action_ade']:.5f}  "
                  f"traj_ADE={val['traj_ade']:.4f}m  "
                  f"lr={cur_lr:.2e}")
        else:
            print(f"  epoch {epoch:3d}/{epochs}  train_cfm={avg_cfm:.5f}  "
                  f"lr={cur_lr:.2e}")

        if wandb_run is not None:
            metrics = {
                "train/step":           epoch,
                "train/cfm_loss":       avg_cfm,
                "train/lr":             cur_lr,
            }
            if val is not None:
                metrics.update({
                    "val/cfm_loss":   val["cfm_loss"],
                    "val/action_ADE": val["action_ade"],
                    "val/traj_ADE_m": val["traj_ade"],
                })
            wandb_run.log(metrics, step=epoch)

        if epoch % save_every == 0:
            ckpt = ckpt_dir / f"flow_epoch{epoch:04d}.pt"
            flow.save(ckpt, step=epoch)
            print(f"    → saved {ckpt}")

    flow.save(ckpt_dir / "flow_latest.pt", step=epochs)
    print(f"[Train] Done → {ckpt_dir / 'flow_latest.pt'}")


# ─────────────────────────────────────────────────────────────────
# Auto-eval helper
# ─────────────────────────────────────────────────────────────────

def run_auto_eval(
    flow_ckpt: Path,
    eval_dir: Path,
    env_config: str,
    device: str,
) -> None:
    """Run run_flow_policy.py as a subprocess to generate a GIF."""
    run_flow = PROJECT_ROOT / "CrowdSim/flow/run_flow_policy.py"
    cmd = [
        sys.executable, str(run_flow),
        "--flow-ckpt", str(flow_ckpt),
        "--env-config", env_config,
        "--no-eval",
        "--gif-out", str(eval_dir / "run.gif"),
        "--num-envs", "4",
        "--headless",
        "--steps", "600",
        "--n-samples", "8",
        "--gif-fps", "7.5",
        "--gif-every", "4",
    ]
    env = dict(**__import__('os').environ)
    # Inherit CUDA_VISIBLE_DEVICES from the training process (don't override).
    print(f"\n[Eval] Running: {' '.join(cmd)}")
    subprocess.run(cmd, cwd=str(PROJECT_ROOT), env=env)
    gif_path = eval_dir / "run.gif"
    if gif_path.exists():
        print(f"[Eval] GIF saved → {gif_path}  "
              f"({gif_path.stat().st_size // 1024} KB)")
    else:
        print("[Eval] WARNING: GIF was not generated.")


# ─────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────

def main() -> None:
    args   = parse_args()
    config = load_config(cfg_path(args.env_config))
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ── Resolve training params: CLI > yaml ``train:`` > fallback ──
    train_cfg = config.get("train", {})
    if not isinstance(train_cfg, dict):
        train_cfg = {}
    epochs            = _cfg_value(args.epochs,            train_cfg.get("epochs"),            50)
    batch_size        = _cfg_value(args.batch_size,        train_cfg.get("batch_size"),        256)
    lr                = _cfg_value(args.lr,                train_cfg.get("lr"),                3e-4)
    save_every        = _cfg_value(args.save_every,        train_cfg.get("save_every"),        10)
    val_ratio         = _cfg_value(args.val_ratio,         train_cfg.get("val_ratio"),         0.1)
    val_samples       = _cfg_value(args.val_samples,       train_cfg.get("val_samples"),       8)
    val_batches       = _cfg_value(args.val_batches,       train_cfg.get("val_batches"),       0)
    val_every         = _cfg_value(args.val_every,         train_cfg.get("val_every"),         1)
    num_workers       = _cfg_value(args.num_workers,       train_cfg.get("num_workers"),       4)
    prefetch_factor   = _cfg_value(args.prefetch_factor,   train_cfg.get("prefetch_factor"),   2)
    decoder_dim       = _cfg_value(args.decoder_dim,       train_cfg.get("decoder_dim"),       256)
    decoder_layers    = _cfg_value(args.decoder_layers,    train_cfg.get("decoder_layers"),    16)
    ppo_ckpt          = _cfg_value(args.ppo_ckpt,          train_cfg.get("ppo_ckpt"),          None)
    load_encoder_from_ppo = _cfg_value(args.load_encoder_from_ppo, train_cfg.get("load_encoder_from_ppo"), False)
    navdp_pretrained = _cfg_value(
        args.navdp_pretrained, train_cfg.get("navdp_pretrained"), None
    )
    visual_backbone_type = str(train_cfg.get("visual_backbone_type", "spatial_tokens"))
    pedestrian_bev_size = int(train_cfg.get("pedestrian_bev_size", 64))
    pedestrian_bev_grid = int(train_cfg.get("pedestrian_bev_grid", 8))
    pedestrian_bev_future_times = tuple(
        float(value)
        for value in train_cfg.get(
            "pedestrian_bev_future_times", (0.5, 1.0, 1.5, 2.0)
        )
    )
    pedestrian_bev_x_range = tuple(
        float(value) for value in train_cfg.get("pedestrian_bev_x_range", (-2.0, 6.0))
    )
    pedestrian_bev_y_range = tuple(
        float(value) for value in train_cfg.get("pedestrian_bev_y_range", (-4.0, 4.0))
    )
    pedestrian_bev_depth_weight = float(
        train_cfg.get("pedestrian_bev_depth_weight", 0.8)
    )
    pedestrian_bev_rgb_weight = float(
        train_cfg.get("pedestrian_bev_rgb_weight", 0.2)
    )
    wta_K             = _cfg_value(args.wta_K,             train_cfg.get("wta_K"),             0)
    no_wandb          = _cfg_value(args.no_wandb,          train_cfg.get("no_wandb"),          False)
    no_auto_eval      = _cfg_value(args.no_auto_eval,      train_cfg.get("no_auto_eval"),      False)


    # ── Load dataset(s) ──────────────────────────────────────────
    dataset_paths = args.dataset if isinstance(args.dataset, list) else [args.dataset]
    all_obs, all_neighbors, all_neighbor_masks = [], [], []
    all_dep, all_map, all_rgb, all_traj = [], [], [], []
    all_episode_ids: list[torch.Tensor] = []
    dataset_depth_ranges: list[tuple[Path, float]] = []
    episode_id_offset = 0
    episode_ids_available = True
    meta = {}
    # Per-dataset signature for homogeneity check before merging.
    # All datasets must agree on obs_dim, horizon, and the presence+size of
    # depth/rgb — otherwise torch.cat would either crash (shape mismatch) or
    # silently drop a modality (the old `all(... is not None)` guard returned
    # None, discarding every dataset's depth/rgb if even one lacked it).
    signatures: list[tuple] = []
    for ds_path in dataset_paths:
        print(f"[Main] Loading dataset: {ds_path}")
        ds = torch.load(ds_path, map_location="cpu", weights_only=False)
        d_obs = ds["obs"]
        schema_version = int(ds.get("meta", {}).get("schema_version", 1))
        if schema_version < 2 or "neighbors" not in ds or "neighbor_mask" not in ds:
            raise ValueError(
                f"Dataset {ds_path} must use schema v2 with independent "
                "neighbors and neighbor_mask tensors."
            )
        d_neighbors = ds["neighbors"]
        d_neighbor_mask = ds["neighbor_mask"]
        d_dep = ds.get("depth")
        d_map = ds.get("map")
        d_rgb = ds.get("rgb")
        d_traj = ds["traj"]
        if d_dep is not None:
            dataset_depth_ranges.append((
                ds_path,
                float(ds.get("meta", {}).get("depth_max_range", -1.0)),
            ))
        if d_neighbors.ndim != 3 or d_neighbors.shape[-1] != 5:
            raise ValueError(
                f"Dataset {ds_path} has neighbors shape {tuple(d_neighbors.shape)}; "
                "expected [N,K,5]."
            )
        if tuple(d_neighbor_mask.shape) != tuple(d_neighbors.shape[:2]):
            raise ValueError(
                f"Dataset {ds_path} has neighbor_mask shape "
                f"{tuple(d_neighbor_mask.shape)}, expected {tuple(d_neighbors.shape[:2])}."
            )
        sample_counts = {len(d_obs), len(d_neighbors), len(d_neighbor_mask), len(d_traj)}
        if d_map is not None:
            sample_counts.add(len(d_map))
        if len(sample_counts) != 1:
            raise ValueError(f"Dataset {ds_path} has inconsistent sample counts.")
        all_obs.append(d_obs)
        all_neighbors.append(d_neighbors)
        all_neighbor_masks.append(d_neighbor_mask)
        all_dep.append(d_dep)
        all_map.append(d_map)
        all_rgb.append(d_rgb)
        all_traj.append(d_traj)
        d_episode_ids = ds.get("episode_id")
        if d_episode_ids is None:
            episode_ids_available = False
        else:
            d_episode_ids = d_episode_ids.long()
            if len(d_episode_ids) != len(d_obs):
                raise ValueError(
                    f"Dataset {ds_path} episode_id length does not match obs length"
                )
            normalized_ids = torch.unique(
                d_episode_ids, sorted=True, return_inverse=True
            )[1]
            all_episode_ids.append(normalized_ids + episode_id_offset)
            episode_id_offset += int(normalized_ids.max().item()) + 1
        if not meta:
            meta = ds.get("meta", {})
        sig = (
            int(d_obs.shape[1]),                                   # obs_dim
            int(d_traj.shape[1]),                                  # horizon
            int(d_dep.shape[-1]) if d_dep is not None else 0,      # depth_size (0 = none)
            int(d_map.shape[-1]) if d_map is not None else 0,      # map_size (0 = none)
            int(d_rgb.shape[-1]) if d_rgb is not None else 0,      # rgb_size  (0 = none)
            int(d_neighbors.shape[1]),
            int(d_neighbors.shape[2]),
        )
        signatures.append(sig)
        print(f"  samples={len(d_obs):,}  "
              f"obs_dim={sig[0]}  horizon={sig[1]}  "
              f"depth={sig[2]}  map={sig[3]}  rgb={sig[4]}")

    # ── Homogeneity check: merged datasets must share the same signature ──
    if len(signatures) > 1:
        first = signatures[0]
        bad = [(str(dataset_paths[i]), signatures[i])
               for i in range(1, len(signatures)) if signatures[i] != first]
        if bad:
            detail = ", ".join(f"{p}: {s}" for p, s in bad)
            raise ValueError(
                "Cannot merge datasets with mismatched dimensions. "
                f"First dataset {dataset_paths[0]} has "
                f"obs_dim={first[0]}, horizon={first[1]}, "
                f"depth_size={first[2]}, map_size={first[3]}, "
                f"rgb_size={first[4]}. "
                f"Mismatched: {detail}. "
                "Rebuild the datasets with the same config (obs_dim/map_size, "
                "horizon, depth_enabled, rgb_enabled) before merging."
            )

    obs_data  = torch.cat(all_obs,  dim=0)
    neighbor_data = torch.cat(all_neighbors, dim=0)
    neighbor_mask_data = torch.cat(all_neighbor_masks, dim=0)
    traj_data = torch.cat(all_traj, dim=0)
    # Safe to cat directly now — the homogeneity check guarantees every dataset
    # has depth (or none does), and likewise for rgb.
    dep_data  = torch.cat(all_dep, dim=0) if all(d is not None for d in all_dep) else None
    map_data  = torch.cat(all_map, dim=0) if all(m is not None for m in all_map) else None
    rgb_data  = torch.cat(all_rgb, dim=0) if all(r is not None for r in all_rgb) else None
    episode_ids = (
        torch.cat(all_episode_ids, dim=0)
        if episode_ids_available and len(all_episode_ids) == len(dataset_paths)
        else None
    )
    if visual_backbone_type == "navdp":
        if dep_data is None or rgb_data is None:
            raise ValueError("NavDP training requires both depth and RGB tensors")
        if episode_ids is None:
            raise ValueError(
                "NavDP training requires episode_id metadata to build eight-frame "
                "RGB histories without crossing episode boundaries"
            )
        if not navdp_pretrained:
            raise ValueError(
                "visual_backbone_type=navdp requires train.navdp_pretrained"
            )
    elif visual_backbone_type == "pedestrian_bev":
        if dep_data is None or rgb_data is None:
            raise ValueError(
                "visual_backbone_type=pedestrian_bev requires both depth and RGB tensors"
            )
        if rgb_data.ndim != 4 or tuple(rgb_data.shape[1:]) != (3, 224, 224):
            raise ValueError(
                "pedestrian_bev datasets must contain RGB [N,3,224,224], got "
                f"{tuple(rgb_data.shape)}"
            )


    vector_obs_dim = obs_data.shape[1]
    dep_sz  = dep_data.shape[-1] if dep_data is not None else 0
    map_sz  = map_data.shape[-1] if map_data is not None else 0
    rgb_sz  = rgb_data.shape[-1] if rgb_data is not None else 0
    rl_cfg = config.get("navigation", {}).get("rl", {})
    configured_depth_size = int(rl_cfg.get("depth_size", 224))
    if configured_depth_size != 224:
        raise ValueError(
            f"Flow depth_size is fixed at 224 for ViT compatibility, got "
            f"{configured_depth_size}"
        )
    if dep_data is not None and (dep_data.ndim != 3 or dep_data.shape[-2:] != (224, 224)):
        raise ValueError(
            f"Flow datasets must contain depth [N,224,224], got {tuple(dep_data.shape)}. "
            "Recollect the raw buffer with depth_size=224 and rebuild the dataset."
        )
    expected_depth_range = float(rl_cfg.get("depth_max_range", 5.0))
    bad_depth_ranges = [
        (str(path), value)
        for path, value in dataset_depth_ranges
        if not math.isclose(value, expected_depth_range, rel_tol=0.0, abs_tol=1e-6)
    ]
    if bad_depth_ranges:
        raise ValueError(
            "Depth normalization mismatch: training expects depth_max_range="
            f"{expected_depth_range}, datasets={bad_depth_ranges}. Recollect raw "
            "buffers and rebuild datasets; normalized depth cannot be safely "
            "reinterpreted without its original range metadata."
        )
    map_enabled = bool(rl_cfg.get("map_enabled", False))
    configured_map_size = int(rl_cfg.get("map_size", map_sz if map_enabled else 0))
    if map_enabled:
        if map_data is None:
            raise ValueError("map_enabled=true but the training dataset has no map tensor")
        if configured_map_size != map_sz:
            raise ValueError(
                f"Configured map_size={configured_map_size}, dataset map_size={map_sz}"
            )
        obs_data = torch.cat((obs_data, map_data.flatten(start_dim=1)), dim=1)
    else:
        configured_map_size = 0
    obs_dim = obs_data.shape[1]
    horizon = traj_data.shape[1]
    print(f"[Main] Total after merge: samples={len(obs_data):,}  "
          f"obs_dim={obs_dim} (vector={vector_obs_dim})  depth={dep_sz}  "
          f"map={configured_map_size}  rgb={rgb_sz}  horizon={horizon}")

    # ── Run directory ─────────────────────────────────────────────
    run_dir = make_run_dir(Path(args.output_dir))
    print(f"[Main] Run directory: {run_dir}")

    # ── Build model ───────────────────────────────────────────────
    flow = FlowTrajectoryPolicy(
        obs_dim        = obs_dim,
        vector_obs_dim = int(rl_cfg.get("vector_obs_dim", vector_obs_dim)),
        map_enabled    = map_enabled,
        map_size       = configured_map_size,
        depth_enabled  = bool(rl_cfg.get("depth_enabled", True)),
        depth_size       = configured_depth_size,
        depth_max_range = float(rl_cfg.get("depth_max_range", 5.0)),
        depth_use_vit  = bool(rl_cfg.get("depth_use_vit", False)),
        rgb_enabled    = bool(rl_cfg.get("rgb_enabled", False)),
        rgb_size       = rgb_sz,
        rgb_use_vit    = bool(rl_cfg.get("rgb_use_vit", False)),
        visual_backbone_type = visual_backbone_type,
        pedestrian_bev_size = pedestrian_bev_size,
        pedestrian_bev_grid = pedestrian_bev_grid,
        pedestrian_bev_future_times = pedestrian_bev_future_times,
        pedestrian_bev_x_range = pedestrian_bev_x_range,
        pedestrian_bev_y_range = pedestrian_bev_y_range,
        pedestrian_bev_depth_weight = pedestrian_bev_depth_weight,
        pedestrian_bev_rgb_weight = pedestrian_bev_rgb_weight,
        camera_horizontal_fov = float(
            config.get("sensors", {}).get("camera", {}).get("horizontal_fov", 90.0)
        ),
        camera_position = tuple(
            float(value)
            for value in config.get("sensors", {}).get("camera", {}).get(
                "pos", (0.25, 0.0, 0.6)
            )
        ),
        neighbor_radius = float(
            config.get("navigation", {}).get("local", {}).get("neighbor_radius", 4.0)
        ),
        max_linear_velocity = float(rl_cfg.get("max_linear_velocity", 1.0)),
        horizon        = horizon,
        decoder_dim    = decoder_dim,
        decoder_layers = decoder_layers,
        num_neighbors  = neighbor_data.shape[1],
        neighbor_dim   = neighbor_data.shape[2],
        use_neighbors  = bool(rl_cfg.get("use_neighbors", True)),
    ).to(device)

    n_params = sum(p.numel() for p in flow.parameters())
    n_trainable_params = sum(
        p.numel() for p in flow.parameters() if p.requires_grad
    )
    print(f"[Main] FlowTrajectoryPolicy  params={n_params:,}")

    if navdp_pretrained:
        report = flow.load_navdp_pretrained(cfg_path(str(navdp_pretrained)))
        print(f"[NavDP] FLUX pretrained load: {report}")
    if load_encoder_from_ppo and ppo_ckpt:
        if visual_backbone_type == "navdp":
            raise ValueError("NavDP backbone cannot also warm-start PPO encoders")
        ppo_state = torch.load(
            ppo_ckpt, map_location=device, weights_only=False
        )
        flow.load_encoder_from_ppo(ppo_state["model"])

    print_flow_model_summary(flow, title="CFM")

    # ── Wandb ────────────────────────────────────────────────────
    wandb_run = None
    if not no_wandb:
        try:
            import wandb
            dataset_config = {
                "paths": [str(path) for path in dataset_paths],
                "count": len(dataset_paths),
                "samples": len(obs_data),
                "obs_dim": obs_dim,
                "horizon": horizon,
                "depth_size": dep_sz,
                "rgb_size": rgb_sz,
                "num_neighbors": int(neighbor_data.shape[1]),
                "neighbor_dim": int(neighbor_data.shape[2]),
                "episode_ids_available": episode_ids is not None,
            }
            effective_train_config = {
                "epochs": epochs,
                "batch_size": batch_size,
                "lr": lr,
                "save_every": save_every,
                "val_ratio": val_ratio,
                "val_samples": val_samples,
                "val_batches": val_batches,
                "val_every": val_every,
                "num_workers": num_workers,
                "prefetch_factor": prefetch_factor,
                "decoder_dim": decoder_dim,
                "decoder_layers": decoder_layers,
                "ppo_ckpt": str(ppo_ckpt) if ppo_ckpt is not None else None,
                "load_encoder_from_ppo": load_encoder_from_ppo,
                "visual_backbone_type": visual_backbone_type,
                "pedestrian_bev_size": pedestrian_bev_size,
                "pedestrian_bev_grid": pedestrian_bev_grid,
                "pedestrian_bev_future_times": pedestrian_bev_future_times,
                "pedestrian_bev_x_range": pedestrian_bev_x_range,
                "pedestrian_bev_y_range": pedestrian_bev_y_range,
                "pedestrian_bev_depth_weight": pedestrian_bev_depth_weight,
                "pedestrian_bev_rgb_weight": pedestrian_bev_rgb_weight,
                "navdp_pretrained": str(navdp_pretrained) if navdp_pretrained else None,
                "wta_K": wta_K,
                "no_wandb": no_wandb,
                "no_auto_eval": no_auto_eval,
            }
            wandb_run = wandb.init(
                project="crowdsim-flow",
                name=f"flow_{run_dir.name}",
                dir=str(run_dir),
                config={
                    # Preserve the source YAML and separately record all
                    # resolved values after CLI overrides.
                    "source_yaml":       str(args.env_config),
                    "yaml_config":       config,
                    "train":             effective_train_config,
                    "navigation":        config.get("navigation", {}),
                    "dataset_info":      dataset_config,
                    "model":             flow.checkpoint_architecture(),
                    "runtime": {
                        "device": device,
                        "output_dir": str(run_dir),
                        "amp": device == "cuda",
                    },
                    "optimizer": {
                        "name": "AdamW",
                        "grad_clip_norm": 1.0,
                        "scheduler": "CosineAnnealingLR",
                        "scheduler_t_max": epochs,
                        "scheduler_eta_min": lr * 0.1,
                    },
                    # Retain frequently queried scalar keys at the top level.
                    "obs_dim":           obs_dim,
                    "depth_size":        dep_sz,
                    "rgb_size":          rgb_sz,
                    "horizon":           horizon,
                    "n_samples":         len(obs_data),
                    "epochs":            epochs,
                    "batch_size":        batch_size,
                    "lr":                lr,
                    "val_ratio":         val_ratio,
                    "val_samples":       val_samples,
                    "val_batches":       val_batches,
                    "val_every":         val_every,
                    "num_workers":       num_workers,
                    "prefetch_factor":   prefetch_factor,
                    "wta_K":             wta_K,
                    "model_params":      n_params,
                    "trainable_params":  n_trainable_params,
                    "dataset":           (
                        [str(path) for path in dataset_paths]
                        if len(dataset_paths) > 1
                        else str(dataset_paths[0])
                    ),
                    "n_datasets":        len(dataset_paths),
                    "encoder_warmstart": load_encoder_from_ppo,
                },
            )
        except ImportError:
            pass

    # ── Train ────────────────────────────────────────────────────
    train(
        flow,
        obs_data, dep_data, traj_data, neighbor_data, neighbor_mask_data,
        epochs            = epochs,
        batch_size        = batch_size,
        lr                = lr,
        run_dir           = run_dir,
        save_every        = save_every,
        device            = device,
        wta_K             = wta_K,
        wandb_run         = wandb_run,
        rgb_data          = rgb_data,
        val_ratio         = float(val_ratio),
        val_samples       = int(val_samples),
        val_batches       = int(val_batches),
        val_every         = int(val_every),
        num_workers       = int(num_workers),
        prefetch_factor   = int(prefetch_factor),
        max_linear_velocity = float(rl_cfg.get("max_linear_velocity", 1.0)),
        max_angular_velocity = float(rl_cfg.get("max_angular_velocity", 1.0)),
        control_hz        = float(config.get("navigation", {}).get("update_hz", 25.0)),
        episode_ids       = episode_ids,
    )

    # ── Final eval (train once, eval once) ───────────────────────
    final_ckpt = run_dir / "ckpt" / "flow_latest.pt"

    if not no_auto_eval:
        final_eval_dir = run_dir / "eval" / "final"
        final_eval_dir.mkdir(parents=True, exist_ok=True)
        run_auto_eval(
            flow_ckpt  = final_ckpt,
            eval_dir   = final_eval_dir,
            env_config = args.eval_env_config,
            device     = device,
        )

    if wandb_run is not None:
        gif_path = run_dir / "eval" / "final" / "run.gif"
        if gif_path.exists():
            import wandb as _wandb
            wandb_run.log({"eval/final_video": _wandb.Video(str(gif_path), fps=7.5, format="gif")})
            print(f"[W&B] Uploaded final GIF → {gif_path.name}")
        wandb_run.finish()


if __name__ == "__main__":
    main()
