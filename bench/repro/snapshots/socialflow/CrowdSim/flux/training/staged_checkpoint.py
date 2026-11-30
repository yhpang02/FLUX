"""Epoch-addressable sampling and optimizer-boundary recovery."""

import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Sampler


class EpochSampler(Sampler):
    def __init__(self, size, seed):
        self.size = size
        self.seed = seed
        self.epoch = 1
        self.start = 0

    def set_epoch(self, epoch, start=0):
        if not 0 <= start <= self.size:
            raise ValueError("Invalid sampler offset")
        self.epoch = epoch
        self.start = start

    def __iter__(self):
        order = torch.randperm(
            self.size, generator=torch.Generator().manual_seed(self.seed + self.epoch)
        )
        return iter(order[self.start :].tolist())

    def __len__(self):
        return self.size - self.start


def save_checkpoint(
    path,
    *,
    model,
    optimizer,
    scaler,
    config,
    schema,
    contract,
    identity,
    epoch,
    step,
    best,
    next_batch,
    epoch_complete,
    totals,
    seen,
    worker_rng,
):
    state = {
        "schema": schema,
        "training_contract": contract,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict(),
        "config": config,
        "dataset_identity": identity,
        "epoch": epoch,
        "global_step": step,
        "best": best,
        "next_batch": next_batch,
        "epoch_complete": epoch_complete,
        "totals": totals,
        "seen": seen,
        "torch_rng": torch.get_rng_state(),
        "loader_rng": worker_rng.get_state(),
        "python_rng": random.getstate(),
        "numpy_rng": np.random.get_state(),
        "cuda_rng": torch.cuda.get_rng_state_all()
        if next(model.parameters()).is_cuda
        else [],
    }
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    torch.save(state, str(tmp))
    tmp.replace(path)
