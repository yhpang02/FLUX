"""Fixed held-out pedestrian prediction records, independent of robot sampling."""

from collections import defaultdict

import torch
from scipy.optimize import linear_sum_assignment
from torch.utils.data import default_collate

from CrowdSim.flux.models.modeless_policy import encode_observation
from CrowdSim.flux.models.official_policy import prepare_inputs


def motion_metrics(current, future, gt_current, gt_future, dt):
    """Compare motion with a stationary prediction at the SAME predicted origin.

    No rematching or GT substitution in the stationary baseline. Motion-only
    metrics remove each trajectory's own origin to separate motion from location.
    """
    predicted_delta = torch.diff(torch.cat((current[None], future)), dim=0)
    gt_delta = torch.diff(torch.cat((gt_current[None], gt_future)), dim=0)
    stationary_dist = (gt_future - current).norm(dim=-1)
    model_dist = (gt_future - future).norm(dim=-1)
    displacement_error = ((future - current) - (gt_future - gt_current)).norm(dim=-1)
    zero_motion_error = (gt_future - gt_current).norm(dim=-1)
    delta_rmse = (predicted_delta - gt_delta).square().mean().sqrt()
    return {
        "stationary_ade_m": float(stationary_dist.mean()),
        "stationary_fde_m": float(stationary_dist[-1]),
        "ade_gain_over_stationary_m": float(stationary_dist.mean() - model_dist.mean()),
        "motion_ade_m": float(displacement_error.mean()),
        "zero_motion_ade_m": float(zero_motion_error.mean()),
        "delta_rmse_m": float(delta_rmse),
        "velocity_rmse_mps": float(delta_rmse / dt),
        "gt_path_length_m": float(gt_delta.norm(dim=-1).sum()),
        "moving": bool(gt_delta.norm(dim=-1).sum() >= 0.5),
    }


def select_diagnostic_ids(dataset, validation_ids, per_group=2):
    selected = defaultdict(list)
    for index in validation_ids:
        episode, step = dataset.sample_index[index].tolist()
        group = dataset.validation_groups[episode]
        if len(selected[group]) >= per_group:
            continue
        # Different episodes make the small visual probe less redundant.
        if any(int(dataset.sample_index[i, 0]) == episode for i in selected[group]):
            continue
        _, mask, _ = dataset._pedestrian_targets(dataset.episodes[episode], step)
        if bool(mask.any()):
            selected[group].append(index)
    return [index for group in sorted(selected) for index in selected[group]]


@torch.no_grad()
def collect_diagnostics(model, dataset, indices, step):
    model.eval()
    records = []
    # Small batches keep previews cheap even when training fills available VRAM.
    for start in range(0, len(indices), 4):
        ids = indices[start : start + 4]
        batch = default_collate([dataset[i] for i in ids])
        if getattr(model, "pedestrian_only", False):
            images, depths, _ = prepare_inputs(batch, 5.0)
            _, future, exist = model.pedestrian_interaction.predict_pedestrians(
                model.rgbd_encoder(images, depths)
            )
        else:
            _, _, _, future, exist = encode_observation(
                model, *prepare_inputs(batch, 5.0)
            )
        current_prediction = future["current"].float().cpu()
        future = future["future"].float().cpu()
        probabilities = exist.float().sigmoid().cpu()
        for b, index in enumerate(ids):
            mask = batch["ped_future_mask"][b]
            target = batch["gt_ped_future"][b]
            valid = mask.any(-1).nonzero().flatten().tolist()
            costs = torch.stack(
                [
                    (future[b, :, mask[j]] - target[j, mask[j]]).abs().mean((-1, -2))
                    for j in valid
                ],
                1,
            )
            costs = costs + (
                current_prediction[b, :, None] - batch["gt_ped_current"][b, valid][None]
            ).abs().mean(-1)
            rows, cols = linear_sum_assignment(costs.numpy())
            matches = []
            for query, column in zip(rows.tolist(), cols.tolist()):
                j = valid[column]
                gt = target[j, mask[j]]
                prediction = future[b, query, mask[j]]
                distance = (prediction - gt).norm(dim=-1)
                matches.append(
                    {
                        **motion_metrics(
                            current_prediction[b, query],
                            prediction,
                            batch["gt_ped_current"][b, j],
                            gt,
                            float(
                                dataset.metadata[
                                    "camera_local_trajectory_prediction_dt"
                                ]
                            ),
                        ),
                        "current_gt": batch["gt_ped_current"][b, j].tolist(),
                        "current_prediction": current_prediction[b, query].tolist(),
                        "current_error_m": float(
                            (
                                current_prediction[b, query]
                                - batch["gt_ped_current"][b, j]
                            ).norm()
                        ),
                        "query": query,
                        "person_id": int(batch["selected_ped_ids"][b, j]),
                        "probability": float(probabilities[b, query]),
                        "gt": gt.tolist(),
                        "prediction": prediction.tolist(),
                        "ade_m": float(distance.mean()),
                        "fde_m": float(distance[-1]),
                        "valid_steps": len(gt),
                    }
                )
            episode, frame = dataset.sample_index[index].tolist()
            records.append(
                {
                    "sample_id": index,
                    "episode": episode,
                    "frame": frame,
                    "group": dataset.validation_groups[episode],
                    "queries": future[b].tolist(),
                    "probabilities": probabilities[b].tolist(),
                    "matches": matches,
                }
            )
    all_matches = [match for row in records for match in row["matches"]]
    moving = [m for m in all_matches if m["moving"]]
    metric_names = (
        "stationary_ade_m",
        "stationary_fde_m",
        "ade_gain_over_stationary_m",
        "motion_ade_m",
        "zero_motion_ade_m",
        "delta_rmse_m",
        "velocity_rmse_mps",
    )
    averages = lambda matches: {
        key: sum(m[key] for m in matches) / len(matches) if matches else None
        for key in metric_names
    }
    return {
        "motion_metrics": {
            "all": averages(all_matches),
            "moving": averages(moving),
            "tracks": len(all_matches),
            "moving_tracks": len(moving),
            "moving_definition": "GT path length >= 0.5m over available horizon",
        },
        "step": step,
        "split": "held_out_validation",
        "coordinate_frame": "current camera forward/left in metres",
        "selection": "fixed positive pedestrian samples; not full validation metrics",
        "mean_current_error_m": sum(m["current_error_m"] for m in all_matches)
        / max(1, len(all_matches)),
        "mean_ade_m": sum(m["ade_m"] for m in all_matches) / max(1, len(all_matches)),
        "mean_fde_m": sum(m["fde_m"] for m in all_matches) / max(1, len(all_matches)),
        "samples": records,
    }
