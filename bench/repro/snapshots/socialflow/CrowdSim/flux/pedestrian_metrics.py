"""Held-out localization, motion and thresholded detection metrics."""

import torch
from scipy.optimize import linear_sum_assignment

from CrowdSim.flux.pedestrian_diagnostics import motion_metrics


class PedestrianMetrics:
    def __init__(self, dt, threshold=0.5, distance_gate=1.0):
        self.dt = dt
        self.threshold = threshold
        self.gate = distance_gate
        self.samples = 0
        self.tp = 0
        self.fp = 0
        self.fn = 0
        self.empty = 0
        self.empty_fp = 0
        self.count_error = 0
        self.current = []
        self.tracks = []

    def update(self, prediction, logits, batch):
        cur = prediction["current"].detach().float().cpu()
        future = prediction["future"].detach().float().cpu()
        probabilities = logits.detach().float().sigmoid().cpu()
        for b in range(len(cur)):
            if not bool(batch["ped_label_valid"][b]):
                continue
            ids = batch["ped_current_mask"][b].nonzero().flatten()
            predicted = (probabilities[b] >= self.threshold).nonzero().flatten()
            self.samples += 1
            self.count_error += abs(len(predicted) - len(ids))
            if not len(ids):
                self.empty += 1
                self.empty_fp += int(len(predicted) > 0)
            gtcur = batch["gt_ped_current"][b].float().cpu()
            tp = 0
            if len(ids) and len(predicted):
                distance = torch.cdist(cur[b, predicted], gtcur[ids])
                costs = distance.numpy().copy()
                costs[costs > self.gate] = 1000.0
                r, c = linear_sum_assignment(costs)
                tp = int((distance[r, c] <= self.gate).sum())
            self.tp += tp
            self.fp += len(predicted) - tp
            self.fn += len(ids) - tp
            if not len(ids):
                continue
            gt = batch["gt_ped_future"][b].float().cpu()
            mask = batch["ped_future_mask"][b].bool().cpu()
            costs = torch.stack(
                [
                    (future[b, :, mask[j]] - gt[j, mask[j]]).abs().mean((-1, -2))
                    if bool(mask[j].any())
                    else torch.zeros(len(cur[b]))
                    for j in ids
                ],
                1,
            )
            costs += (cur[b, :, None] - gtcur[ids][None]).abs().mean(-1)
            rows, cols = linear_sum_assignment(costs.numpy())
            for q, jj in zip(rows.tolist(), cols.tolist()):
                j = int(ids[jj])
                self.current.append(float((cur[b, q] - gtcur[j]).norm()))
                valid = mask[j]
                if not bool(valid.any()):
                    continue
                gt_track = gt[j, valid]
                pred_track = future[b, q, valid]
                errors = (pred_track - gt_track).norm(dim=-1)
                self.tracks.append(
                    {
                        "ade": float(errors.mean()),
                        "fde": float(errors[-1]),
                        **motion_metrics(
                            cur[b, q], pred_track, gtcur[j], gt_track, self.dt
                        ),
                    }
                )

    def result(self):
        moving = [r for r in self.tracks if r["moving"]]
        avg = lambda rows, k: sum(r[k] for r in rows) / len(rows) if rows else None
        return {
            "ped_current_error_m": sum(self.current) / len(self.current)
            if self.current
            else None,
            "ped_future_ade_m": avg(self.tracks, "ade"),
            "ped_future_fde_m": avg(self.tracks, "fde"),
            "ped_motion_ade_m": avg(self.tracks, "motion_ade_m"),
            "ped_velocity_rmse_mps": avg(self.tracks, "velocity_rmse_mps"),
            "ped_stationary_gain_m": avg(self.tracks, "ade_gain_over_stationary_m"),
            "ped_moving_stationary_gain_m": avg(moving, "ade_gain_over_stationary_m"),
            "ped_moving_velocity_rmse_mps": avg(moving, "velocity_rmse_mps"),
            "ped_tracks": len(self.current),
            "ped_moving_tracks": len(moving),
            "ped_detection_precision": self.tp / max(1, self.tp + self.fp),
            "ped_detection_recall": self.tp / max(1, self.tp + self.fn),
            "ped_detection_f1": 2 * self.tp / max(1, 2 * self.tp + self.fp + self.fn),
            "ped_count_mae": self.count_error / max(1, self.samples),
            "ped_empty_samples": self.empty,
            "ped_empty_false_positive_rate": self.empty_fp / self.empty
            if self.empty
            else None,
        }
