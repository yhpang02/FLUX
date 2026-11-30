"""Crash-safe append-only storage for client-collected episode buffers."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
from typing import Any

import numpy as np
import torch


_SHARD_PREFIX = "ckpt_"


def _payload_bytes(value: Any) -> int:
    if isinstance(value, torch.Tensor):
        return value.numel() * value.element_size()
    if isinstance(value, np.ndarray):
        return value.nbytes
    if isinstance(value, dict):
        return sum(_payload_bytes(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return sum(_payload_bytes(item) for item in value)
    return 0


def atomic_torch_save(payload: Any, path: Path) -> None:
    """Write beside the destination, then atomically replace it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    required = max(int(_payload_bytes(payload) * 1.1), 64 * 1024**2)
    available = shutil.disk_usage(path.parent).free
    if available < required:
        raise RuntimeError(
            f"Insufficient disk space for {path}: need about "
            f"{required / 1024**3:.2f} GiB, have {available / 1024**3:.2f} GiB"
        )
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def flush_episode_shard(directory: Path, episodes: list[dict]) -> Path | None:
    if not episodes:
        return None
    directory.mkdir(parents=True, exist_ok=True)
    existing_ids = [
        int(path.stem.removeprefix(_SHARD_PREFIX))
        for path in directory.glob(f"{_SHARD_PREFIX}[0-9]*.pt")
        if path.stem.removeprefix(_SHARD_PREFIX).isdigit()
    ]
    shard_id = max(existing_ids, default=0) + 1
    path = directory / f"{_SHARD_PREFIX}{shard_id:06d}.pt"
    atomic_torch_save(episodes, path)
    print(f"[PPO Client] Checkpoint -> {path} ({len(episodes)} episodes)")
    return path


def load_episode_shards(directory: Path) -> list[dict]:
    episodes: list[dict] = []
    legacy = directory / "ckpt_latest.pt"
    if legacy.is_file():
        episodes.extend(torch.load(legacy, map_location="cpu", weights_only=False))
    for path in sorted(directory.glob(f"{_SHARD_PREFIX}[0-9]*.pt")):
        episodes.extend(torch.load(path, map_location="cpu", weights_only=False))
    return episodes


__all__ = ["atomic_torch_save", "flush_episode_shard", "load_episode_shards"]
