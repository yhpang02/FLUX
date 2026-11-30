"""Deterministic softmax-prior candidate allocation for explicit modes."""

from __future__ import annotations

import numpy as np
import torch

from CrowdSim.flux.models.trajectory_modes import MODE_COUNT


class PriorModeAllocator:
    """Allocate a fixed budget with a per-mode floor and largest remainders."""

    def __init__(
        self,
        *,
        total_candidates: int = 16,
        minimum_per_mode: int = 1,
        temperature: float = 1.0,
    ) -> None:
        self.total_candidates = int(total_candidates)
        self.minimum_per_mode = int(minimum_per_mode)
        self.temperature = float(temperature)
        if self.minimum_per_mode < 0:
            raise ValueError("minimum_per_mode cannot be negative")
        if self.total_candidates < self.minimum_per_mode * MODE_COUNT:
            raise ValueError(
                "total_candidates is smaller than the per-mode minimum budget"
            )
        if self.temperature <= 0.0:
            raise ValueError("temperature must be positive")
        self._tie_cursor = np.zeros(0, dtype=np.int64)

    def reset(self, batch_size: int) -> None:
        self._tie_cursor = np.arange(int(batch_size), dtype=np.int64) % MODE_COUNT

    def allocate_logits(
        self, logits: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = torch.as_tensor(logits).float()
        if logits.ndim != 2 or logits.shape[1] != MODE_COUNT:
            raise ValueError(f"mode logits must be [B,{MODE_COUNT}]")
        probabilities = torch.softmax(logits / self.temperature, dim=1)
        counts, schedule = self.allocate_probabilities(probabilities)
        return counts, schedule, probabilities

    def allocate_probabilities(
        self, probabilities: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        probabilities = torch.as_tensor(probabilities).float()
        if probabilities.ndim != 2 or probabilities.shape[1] != MODE_COUNT:
            raise ValueError(f"mode probabilities must be [B,{MODE_COUNT}]")
        if not bool(torch.isfinite(probabilities).all()):
            raise ValueError("mode probabilities contain non-finite values")
        if bool((probabilities < 0.0).any()):
            raise ValueError("mode probabilities cannot be negative")
        row_sum = probabilities.sum(dim=1, keepdim=True)
        if bool((row_sum <= 0.0).any()):
            raise ValueError("each probability row must have positive mass")
        probabilities = probabilities / row_sum
        batch_size = len(probabilities)
        if len(self._tie_cursor) != batch_size:
            self.reset(batch_size)

        remainder_budget = (
            self.total_candidates - self.minimum_per_mode * MODE_COUNT
        )
        raw_extra = probabilities * remainder_budget
        extra = torch.floor(raw_extra).long()
        leftover = remainder_budget - extra.sum(dim=1)
        fractional = (raw_extra - extra).cpu().numpy()
        for row in range(batch_size):
            amount = int(leftover[row])
            cursor = int(self._tie_cursor[row])
            # Stable deterministic tie-breaking rotates over modes per request.
            order = sorted(
                range(MODE_COUNT),
                key=lambda mode: (
                    -float(fractional[row, mode]),
                    (mode - cursor) % MODE_COUNT,
                ),
            )
            for mode in order[:amount]:
                extra[row, mode] += 1
            self._tie_cursor[row] = (cursor + max(amount, 1)) % MODE_COUNT

        counts = extra + self.minimum_per_mode
        if not bool((counts.sum(dim=1) == self.total_candidates).all()):
            raise RuntimeError("candidate allocation failed to preserve total budget")
        if not bool((counts >= self.minimum_per_mode).all()):
            raise RuntimeError("candidate allocation violated minimum mode budget")
        schedules = []
        for row in counts.cpu().tolist():
            schedules.append([
                mode for mode, count in enumerate(row) for _ in range(int(count))
            ])
        return counts, torch.as_tensor(schedules, dtype=torch.long)


__all__ = ["PriorModeAllocator"]
