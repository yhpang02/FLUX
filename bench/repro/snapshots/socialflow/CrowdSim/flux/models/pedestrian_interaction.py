"""Visual pedestrian latents and auxiliary future prediction for FLUX."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from torch import nn


class VisualPedestrianInteraction(nn.Module):
    def __init__(
        self,
        token_dim: int = 384,
        num_queries: int = 4,
        future_steps: int = 24,
        heads: int = 8,
    ):
        super().__init__()
        self.token_dim, self.num_queries, self.future_steps = (
            token_dim,
            num_queries,
            future_steps,
        )
        self.ped_queries = nn.Parameter(torch.randn(num_queries, token_dim) * 0.02)
        self.ped_cross_attention = nn.MultiheadAttention(
            token_dim, heads, batch_first=True
        )
        self.ped_norm = nn.LayerNorm(token_dim)
        self.ped_delta_head = nn.Sequential(
            nn.Linear(token_dim, 256), nn.GELU(), nn.Linear(256, future_steps * 2)
        )
        self.ped_current_head = nn.Sequential(
            nn.Linear(token_dim, 256), nn.GELU(), nn.Linear(256, 2)
        )
        # A stationary initial trajectory avoids random-walk growth from
        # summing randomly initialized per-step displacements.
        nn.init.zeros_(self.ped_delta_head[-1].weight)
        nn.init.zeros_(self.ped_delta_head[-1].bias)
        self.ped_exist_head = nn.Linear(token_dim, 1)
        self.configure_loss()

    def configure_loss(
        self,
        delta_units="displacement",
        prediction_dt=0.16,
        current_beta=1.0,
        delta_beta=1.0,
    ):
        if delta_units not in {"displacement", "velocity"}:
            raise ValueError("delta_units must be displacement or velocity")
        if not all(
            math.isfinite(v) and v > 0
            for v in (prediction_dt, current_beta, delta_beta)
        ):
            raise ValueError(
                "Prediction dt and Smooth L1 beta must be finite and positive"
            )
        self.delta_loss_scale = prediction_dt if delta_units == "velocity" else 1.0
        self.current_loss_beta = current_beta
        self.delta_loss_beta = delta_beta

    def predict_pedestrians(self, visual_tokens):
        q = self.ped_queries.unsqueeze(0).expand(visual_tokens.size(0), -1, -1)
        ped, _ = self.ped_cross_attention(q, visual_tokens, visual_tokens)
        ped = self.ped_norm(ped + q)
        current = self.ped_current_head(ped).float()
        delta = (
            self.ped_delta_head(ped)
            .view(-1, self.num_queries, self.future_steps, 2)
            .float()
        )
        pred = {
            "current": current,
            "delta": delta,
            "future": current[:, :, None] + delta.cumsum(dim=2),
        }
        exist = self.ped_exist_head(ped).squeeze(-1)
        return ped, pred, exist

    def forward(self, visual_tokens):
        ped, pred, exist = self.predict_pedestrians(visual_tokens)
        # Direct decoder conditioning: no goal projection or interaction block.
        # Existence is an auxiliary prediction, not a gate or attention mask.
        return ped, pred, exist, ped

    def matched_losses(
        self,
        prediction,
        exist,
        target,
        mask,
        label_valid,
        current_target,
        current_mask,
        delta_target,
        delta_mask,
    ):
        """One assignment for current position, integrated future and increments.

        Targets are metres in the fixed observation-time camera frame. Delta k
        connects current->future[0] or future[k-1]->future[k], not ego-frame poses.
        """
        pred = prediction["future"].float()
        current = prediction["current"].float()
        delta = prediction["delta"].float()
        exist = exist.float()
        target = target.to(pred.device, torch.float32)
        current_target = current_target.to(pred.device, torch.float32)
        delta_target = delta_target.to(pred.device, torch.float32)
        mask = mask.to(pred.device, torch.bool)
        current_mask = current_mask.to(pred.device, torch.bool)
        delta_mask = delta_mask.to(pred.device, torch.bool)
        label_valid = label_valid.to(pred.device, torch.bool)
        B = len(pred)
        expected = (B, self.num_queries, self.future_steps, 2)
        if (
            pred.shape != expected
            or target.shape != expected
            or delta.shape != expected
            or delta_target.shape != expected
            or mask.shape != expected[:-1]
            or delta_mask.shape != mask.shape
            or current.shape != (B, self.num_queries, 2)
            or current_target.shape != current.shape
            or current_mask.shape != current.shape[:-1]
            or label_valid.shape != (B,)
        ):
            raise ValueError("Pedestrian prediction/target/mask shape mismatch")
        if not (
            torch.isfinite(target[mask]).all()
            and torch.isfinite(current_target[current_mask]).all()
            and torch.isfinite(delta_target[delta_mask]).all()
        ):
            raise ValueError("Nonfinite pedestrian targets")
        target = target.masked_fill(~mask[..., None], 0.0)
        current_target = current_target.masked_fill(~current_mask[..., None], 0.0)
        delta_target = delta_target.masked_fill(~delta_mask[..., None], 0.0)
        valid_slots = current_mask & label_valid[:, None]
        error = (pred[:, :, None] - target[:, None]).abs()
        cost = (error * mask[:, None, :, :, None]).sum((-1, -2)) / (
            2 * mask.sum(-1).clamp_min(1)
        )[:, None]
        cost = cost + (current[:, :, None] - current_target[:, None]).abs().mean(-1)
        cost_cpu = cost.detach().cpu().numpy()
        valid_cpu = valid_slots.cpu().numpy()
        batch_ids, query_ids, target_ids = [], [], []
        for b in range(B):
            valid = valid_cpu[b].nonzero()[0]
            if not len(valid):
                continue
            rows, cols = linear_sum_assignment(cost_cpu[b][:, valid])
            batch_ids.extend([b] * len(rows))
            query_ids.extend(rows.tolist())
            target_ids.extend(valid[cols].tolist())
        exist_target = torch.zeros_like(exist)
        losses = {
            "ped_current": current.sum() * 0.0,
            "ped_delta": delta.sum() * 0.0,
        }
        if batch_ids:
            batches = torch.tensor(batch_ids, device=pred.device)
            queries = torch.tensor(query_ids, device=pred.device)
            targets = torch.tensor(target_ids, device=pred.device)

            def masked_regression(values, truth, validity, scale=1.0, beta=1.0):
                values = values[batches, queries].reshape(len(batches), -1, 2)
                truth = truth[batches, targets].reshape(len(batches), -1, 2)
                validity = validity[batches, targets].reshape(len(batches), -1)
                error = F.smooth_l1_loss(
                    values / scale, truth / scale, reduction="none", beta=beta
                )
                per_track = (error * validity[..., None]).sum((-1, -2)) / (
                    2 * validity.sum(-1).clamp_min(1)
                )
                counts = (
                    torch.zeros(B, device=pred.device)
                    .scatter_add(0, batches, validity.any(-1).float())
                    .clamp_min(1)
                )
                per_sample = (
                    torch.zeros(B, device=pred.device).scatter_add(
                        0, batches, per_track
                    )
                    / counts
                )
                return per_sample.mean()

            losses["ped_current"] = masked_regression(
                current, current_target, current_mask, beta=self.current_loss_beta
            )
            losses["ped_delta"] = masked_regression(
                delta,
                delta_target,
                delta_mask,
                scale=self.delta_loss_scale,
                beta=self.delta_loss_beta,
            )
            exist_target[batches, queries] = 1.0
        existence = F.binary_cross_entropy_with_logits(
            exist, exist_target, reduction="none"
        ).mean(1)
        losses["ped_exist"] = (existence * label_valid.float()).mean()
        return losses
