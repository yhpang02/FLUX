"""Factorized five-direction by three-speed conditioning for official FLUX."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
from torch.utils.checkpoint import checkpoint

from CrowdSim.flux.models.official_policy import (
    checkpoint_state,
    create_policy,
    prepare_inputs,
)
from CrowdSim.navdp.navdp_dataset import ACTION_SCALE, NavDPDataset
from CrowdSim.flux.models.trajectory_modes import (
    DIRECTION_COUNT, MODE_COUNT, SPEED_COUNT, compose_mode_id, split_mode_id,
)


class FluxModeDataset(Dataset):
    """Attach a fixed direction5×speed3 sidecar to a NavDP dataset."""

    def __init__(
        self,
        source: str | Path | dict[str, Any],
    ) -> None:
        self.base = NavDPDataset(source)
        if not isinstance(source, (str, Path)):
            raise ValueError("Direction-speed mode training requires a dataset path")
        source_path = Path(source)
        labels_path = (
            source_path / "direction5_speed3.pt" if source_path.is_dir()
            else source_path.with_suffix(".direction5_speed3.pt")
        )
        if not labels_path.is_file():
            raise FileNotFoundError(
                f"Missing fixed cluster labels: {labels_path}. Run "
                "CrowdSim/tools/fit_direction_clusters.py first."
            )
        payload = torch.load(labels_path, map_location="cpu", weights_only=False)
        self.trajectory_direction_id = payload["direction_id"].long()
        self.trajectory_length_id = payload["speed_id"].long()
        self.trajectory_mode_id = payload["composite_mode_id"].long()
        self.terminal_mask = payload.get("terminal_mask", self.base.terminal_mask).bool()
        self.terminal_step = self.base.terminal_step
        self.cluster_feature_mean = payload["feature_mean"].float()
        self.cluster_feature_std = payload["feature_std"].float().clamp_min(1e-6)
        self.cluster_centers = payload["cluster_centers"].float()
        if len(self.trajectory_mode_id) != len(self.base):
            raise ValueError(
                "Cluster label count does not match dataset: "
                f"{len(self.trajectory_mode_id)} != {len(self.base)}"
            )
        if len(self.terminal_mask) != len(self.base):
            raise ValueError("Terminal mask count does not match dataset")
        sidecar_schema = payload.get("metadata", {}).get("schema")
        if sidecar_schema not in {
            "direction5_speed3_v1", "direction5_speed3_v2",
        }:
            raise ValueError(
                "Explicit-mode training requires endpoint_direction_v3 clusters; "
                "rerun CrowdSim/tools/fit_direction_clusters.py."
            )
        if sidecar_schema == "direction5_speed3_v2" and not torch.equal(
            self.terminal_mask, self.base.terminal_mask
        ):
            raise ValueError(
                "Cluster terminal_mask disagrees with the dataset contract; "
                "rerun CrowdSim/tools/fit_direction_clusters.py."
            )
        expected_feature_size = 2
        if self.cluster_centers.shape != (DIRECTION_COUNT, expected_feature_size):
            raise ValueError(
                "cluster_centers must have shape "
                f"{(DIRECTION_COUNT, expected_feature_size)}, got "
                f"{tuple(self.cluster_centers.shape)}"
            )
        if int(self.trajectory_mode_id.min()) < 0 or int(
            self.trajectory_mode_id.max()
        ) >= MODE_COUNT:
            raise ValueError("Composite mode IDs must be in [0,14]")
        if int(self.trajectory_direction_id.min()) < 0 or int(
            self.trajectory_direction_id.max()
        ) >= DIRECTION_COUNT:
            raise ValueError("Direction IDs must be in [0,4]")
        if int(self.trajectory_length_id.min()) < 0 or int(
            self.trajectory_length_id.max()
        ) >= SPEED_COUNT:
            raise ValueError("Speed IDs must be in [0,2]")
        if not torch.equal(
            compose_mode_id(self.trajectory_direction_id, self.trajectory_length_id),
            self.trajectory_mode_id,
        ):
            raise ValueError("Composite mode IDs do not match direction×speed IDs")
        self.mode_counts = torch.bincount(
            self.trajectory_mode_id, minlength=MODE_COUNT
        )
        self.metadata = self.base.metadata
        self.sample_index = self.base.sample_index

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        item = self.base[index]
        item["trajectory_length_id"] = self.trajectory_length_id[index]
        item["trajectory_direction_id"] = self.trajectory_direction_id[index]
        item["trajectory_mode_id"] = self.trajectory_mode_id[index]
        item["terminal_mask"] = self.terminal_mask[index]
        return item


def mode_balanced_sample_weights(
    trajectory_mode_id: torch.Tensor,
    sample_ids: list[int],
    terminal_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    ids = torch.as_tensor(sample_ids, dtype=torch.long)
    modes = trajectory_mode_id[ids]
    has_terminal_contract = terminal_mask is not None
    terminal = (
        torch.zeros(len(ids), dtype=torch.bool)
        if terminal_mask is None else terminal_mask[ids].bool()
    )
    counts = torch.bincount(modes[~terminal], minlength=MODE_COUNT)
    inverse = torch.zeros(MODE_COUNT, dtype=torch.double)
    present = counts > 0
    inverse[present] = counts[present].double().reciprocal()
    weights = inverse[modes]
    if has_terminal_contract and bool((~terminal).any()):
        weights[~terminal] /= weights[~terminal].mean()
    weights[terminal] = 1.0
    return weights, counts


def attach_mode_embeddings(model) -> None:
    if hasattr(model, "length_embedding") or hasattr(model, "direction_embedding"):
        raise ValueError("FLUX model already has explicit mode embeddings")
    model.length_embedding = nn.Embedding(SPEED_COUNT, model.token_dim)
    model.direction_embedding = nn.Embedding(DIRECTION_COUNT, model.token_dim)
    model.trajectory_mode_projection = nn.Sequential(
        nn.Linear(model.predict_size * 3, 256),
        nn.GELU(),
        nn.Linear(256, 128),
    )
    model.direction_mode_projection = nn.Linear(model.token_dim, 128)
    model.speed_mode_projection = nn.Linear(model.token_dim, 128)
    # Predict the mode prior from observation only; mode embeddings and
    # generated trajectories must not leak into this classifier.
    model.observation_mode_classifier = nn.Sequential(
        nn.Linear(model.token_dim * 2, model.token_dim),
        nn.GELU(),
        nn.Linear(model.token_dim, MODE_COUNT),
    )


def create_mode_conditioned_policy(
    flux_root: str | Path,
    *,
    device: str,
    integration_steps: int = 5,
    normalization_config=None,
):
    model = create_policy(
        flux_root,
        device=device,
        integration_steps=integration_steps,
        normalization_config=normalization_config,
    )
    attach_mode_embeddings(model)
    return model


def encode_modes(
    model,
    trajectory_length_id: torch.Tensor,
    trajectory_direction_id: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    length_id = trajectory_length_id.long().reshape(-1)
    direction_id = trajectory_direction_id.long().reshape(-1)
    if length_id.shape != direction_id.shape:
        raise ValueError("trajectory length/direction mode shapes differ")
    if not bool(((length_id >= 0) & (length_id < SPEED_COUNT)).all()):
        raise ValueError("trajectory_length_id must be in [0,2]")
    if not bool(((direction_id >= 0) & (direction_id < DIRECTION_COUNT)).all()):
        raise ValueError("trajectory_direction_id must be in [0,4]")
    return (
        model.length_embedding(length_id).unsqueeze(1),
        model.direction_embedding(direction_id).unsqueeze(1),
    )


def predict_mode_velocity(
    model,
    x_t: torch.Tensor,
    timestep: torch.Tensor,
    goal_embedding: torch.Tensor,
    length_embedding: torch.Tensor,
    direction_embedding: torch.Tensor,
    rgbd_embedding: torch.Tensor,
) -> torch.Tensor:
    action_embedding = model.input_embed(x_t)
    time_embedding = model.time_emb(timestep.to(x_t.device))
    time_embedding = time_embedding.unsqueeze(1).tile((len(x_t), 1, 1))
    condition = torch.cat((
        time_embedding,
        goal_embedding,
        length_embedding,
        direction_embedding,
        rgbd_embedding,
    ), dim=1)
    condition = condition + model.cond_pos_embed(condition)
    action_embedding = action_embedding + model.out_pos_embed(action_embedding)
    output = model.decoder(
        tgt=action_embedding,
        memory=condition,
        tgt_mask=model.tgt_mask.to(x_t.device),
    )
    return model.action_head(model.layernorm(output))


def load_mode_checkpoint(model, source: str | Path | dict[str, Any]) -> dict[str, Any]:
    payload = (
        torch.load(source, map_location="cpu", weights_only=False)
        if isinstance(source, (str, Path)) else source
    )
    state = checkpoint_state(payload)
    migrated = []
    old_length = state.get("length_embedding.weight")
    old_direction = state.get("direction_embedding.weight")
    if (
        old_length is not None
        and tuple(old_length.shape) == tuple(model.direction_embedding.weight.shape)
        and old_direction is not None
        and old_direction.shape[0] == 1
    ):
        state["direction_embedding.weight"] = old_length
        state.pop("length_embedding.weight", None)
        migrated.append("five_mode_length_embedding_to_direction_embedding")
    legacy_mode_keys = {
        key for key in state
        if key.startswith(("mode_projection.", "mode_prototypes."))
    }
    for key in legacy_mode_keys:
        state.pop(key)
        migrated.append(f"dropped_legacy:{key}")
    for key in (
        "observation_mode_classifier.2.weight",
        "observation_mode_classifier.2.bias",
    ):
        if key in state and key in model.state_dict() and state[key].shape != model.state_dict()[key].shape:
            state.pop(key)
            migrated.append(f"reinitialized:{key}")
    auxiliary = {
        "pixel_aux_head.weight", "pixel_aux_head.bias",
        "image_aux_head.weight", "image_aux_head.bias",
    }
    model_keys = set(model.state_dict())
    state = {
        key: value for key, value in state.items()
        if key in model_keys or key not in auxiliary
    }
    result = model.load_state_dict(state, strict=False)
    allowed_missing = {
        key for key in model.state_dict()
        if key.startswith((
            "length_embedding.", "direction_embedding.",
            "trajectory_mode_projection.",
            "direction_mode_projection.", "speed_mode_projection.",
            "observation_mode_classifier.",
        ))
    }
    if not set(result.missing_keys).issubset(allowed_missing) or result.unexpected_keys:
        raise ValueError(f"Invalid explicit-mode FLUX checkpoint: {result}")
    return {
        "loaded": len(state),
        "initialized": sorted(result.missing_keys),
        "migrated": migrated,
        "mode_schema": "direction5_speed3_gt_factorized_v1",
    }


def configure_mode_generator_training(model) -> list[nn.Parameter]:
    model.requires_grad_(False)
    modules = (
        model.point_encoder,
        model.length_embedding,
        model.direction_embedding,
        model.trajectory_mode_projection,
        model.direction_mode_projection,
        model.speed_mode_projection,
        model.observation_mode_classifier,
        model.decoder,
        model.input_embed,
        model.cond_pos_embed,
        model.out_pos_embed,
        model.time_emb,
        model.layernorm,
        model.action_head,
    )
    for module in modules:
        module.requires_grad_(True)
    model.rgbd_encoder.eval()
    model.critic_head.eval()
    return [parameter for parameter in model.parameters() if parameter.requires_grad]


def mode_generator_losses(
    model,
    batch: dict[str, torch.Tensor],
    depth_max_range: float,
    *,
    alignment_temperature: float = 0.1,
    terminal_mode_chunk_size: int = 3,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return flow and factorized GT-trajectory alignment losses."""
    target_actions = batch["camera_local_actions"].float()
    clean = target_actions
    if model.action_norm_scales is not None:
        clean = clean / model.action_norm_scales.to(clean.device)
    images, depths, goals = prepare_inputs(batch, depth_max_range)
    # The encoder is frozen, but its output feeds trainable layers that may save
    # it for their weight gradients.  no_grad avoids an encoder graph without
    # producing inference tensors that autograd is forbidden to save.
    with torch.no_grad():
        rgbd_embedding = model.rgbd_encoder(images, depths)
    goal_embedding = model.point_encoder(
        torch.as_tensor(goals, device=clean.device)
    ).unsqueeze(1)
    mode_id = batch["trajectory_mode_id"].to(clean.device).long()
    terminal_mask = batch.get(
        "terminal_mask",
        torch.zeros(len(clean), dtype=torch.bool, device=clean.device),
    ).to(clean.device).bool()
    regular_rows = (~terminal_mask).nonzero(as_tuple=False).flatten()
    terminal_rows = terminal_mask.nonzero(as_tuple=False).flatten()
    time = torch.rand((), device=clean.device, dtype=clean.dtype)
    if terminal_mode_chunk_size <= 0:
        raise ValueError("terminal_mode_chunk_size must be positive")
    last_scheduler_step = model.noise_scheduler.config.num_train_timesteps - 1
    scheduler_time = torch.clamp(
        torch.round(time * last_scheduler_step), 1, last_scheduler_step
    ).reshape(1)
    if alignment_temperature <= 0.0:
        raise ValueError("alignment_temperature must be positive")
    terminal_step = batch.get(
        "terminal_step",
        torch.full((len(clean),), clean.shape[1], device=clean.device),
    ).to(clean.device).long()
    if terminal_step.shape != (len(clean),) or not torch.equal(
        terminal_mask, terminal_step < clean.shape[1]
    ):
        raise ValueError("terminal_mask must agree with terminal_step")
    flow_terms = []
    terminal_modes = torch.arange(MODE_COUNT, device=clean.device).repeat(len(terminal_rows))
    expanded_modes = torch.cat((mode_id, terminal_modes))
    expanded_direction, expanded_speed = split_mode_id(expanded_modes)
    all_length, all_direction = encode_modes(model, expanded_speed, expanded_direction)
    noise = torch.randn_like(clean)
    interpolated = time * noise + (1.0 - time) * clean
    prediction = predict_mode_velocity(
        model, interpolated, scheduler_time, goal_embedding,
        all_length[:len(clean)], all_direction[:len(clean)], rgbd_embedding,
    )
    step_ids = torch.arange(clean.shape[1], device=clean.device)[None]
    # A terminal sample keeps its mode-specific approach path.  Its zero tail
    # is handled below by an all-mode loss instead of collapsing all approach
    # paths onto the sample's single expert trajectory.
    primary_mask = step_ids < terminal_step[:, None]
    primary_mask[~terminal_mask] = True
    primary_error = F.mse_loss(
        prediction, clean - noise, reduction="none"
    ).mean(dim=2)
    flow_terms.append(
        (primary_error * primary_mask).sum(dim=1).div(clean.shape[1]).sum()
    )
    direction_logits = speed_logits = None
    if len(regular_rows):
        trajectory_embedding = F.normalize(
            model.trajectory_mode_projection(
                target_actions[regular_rows].flatten(1)
            ), dim=-1
        )
        direction_prototypes = F.normalize(
            model.direction_mode_projection(model.direction_embedding.weight), dim=-1
        )
        speed_prototypes = F.normalize(
            model.speed_mode_projection(model.length_embedding.weight), dim=-1
        )
        direction_logits = (
            trajectory_embedding @ direction_prototypes.T / alignment_temperature
        )
        speed_logits = trajectory_embedding @ speed_prototypes.T / alignment_temperature
    for start in range(0, len(terminal_rows), terminal_mode_chunk_size):
        rows = terminal_rows[start:start + terminal_mode_chunk_size]
        repeated_clean = clean[rows].repeat_interleave(MODE_COUNT, dim=0)
        repeated_noise = torch.randn_like(clean[rows]).repeat_interleave(MODE_COUNT, dim=0)
        repeated_interpolated = time * repeated_noise + (1.0 - time) * repeated_clean
        mode_start = start * MODE_COUNT
        mode_end = (start + len(rows)) * MODE_COUNT
        length_embedding = all_length[len(clean) + mode_start:len(clean) + mode_end]
        direction_embedding = all_direction[len(clean) + mode_start:len(clean) + mode_end]
        repeated_goal = goal_embedding[rows].repeat_interleave(MODE_COUNT, dim=0)
        repeated_rgbd = rgbd_embedding[rows].repeat_interleave(MODE_COUNT, dim=0)
        prediction = checkpoint(
            lambda x, g, l, d, r: predict_mode_velocity(
                model, x, scheduler_time, g, l, d, r,
            ), repeated_interpolated, repeated_goal, length_embedding, direction_embedding,
            repeated_rgbd, use_reentrant=False,
        )
        tail_mask = step_ids >= terminal_step[rows, None]
        tail_mask = tail_mask.repeat_interleave(MODE_COUNT, dim=0)
        tail_error = F.mse_loss(
            prediction, repeated_clean - repeated_noise, reduction="none"
        ).mean(dim=2)
        per_mode_tail = (tail_error * tail_mask).sum(dim=1).div(clean.shape[1])
        flow_terms.append(per_mode_tail.reshape(len(rows), MODE_COUNT).mean(dim=1).sum())
    flow = torch.stack(flow_terms).sum() / max(len(mode_id), 1) if flow_terms else clean.sum() * 0.0
    if len(regular_rows):
        regular_direction, regular_speed = split_mode_id(mode_id[regular_rows])
        direction_alignment = F.cross_entropy(
            direction_logits, regular_direction
        )
        speed_alignment = F.cross_entropy(speed_logits, regular_speed)
    else:
        direction_alignment = clean.sum() * 0.0
        speed_alignment = clean.sum() * 0.0
    return flow, direction_alignment, speed_alignment


def mode_prior_logits(
    model,
    batch: dict[str, torch.Tensor],
    depth_max_range: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Predict the expert mode prior from observation and goal only."""
    images, depths, goals = prepare_inputs(batch, depth_max_range)
    device = next(model.parameters()).device
    with torch.no_grad():
        rgbd_embedding = model.rgbd_encoder(images, depths)
    goal_embedding = model.point_encoder(
        torch.as_tensor(goals, device=device)
    )
    observation_summary = torch.cat(
        (rgbd_embedding.mean(dim=1), goal_embedding), dim=1
    )
    prior_logits = model.observation_mode_classifier(observation_summary)
    mode_id = batch["trajectory_mode_id"].to(device).long()
    return prior_logits, mode_id


def mode_prior_loss(
    model,
    batch: dict[str, torch.Tensor],
    depth_max_range: float,
) -> torch.Tensor:
    """Return prior NLL for one naturally distributed batch."""
    logits, mode_id = mode_prior_logits(model, batch, depth_max_range)
    terminal_mask = batch.get("terminal_mask")
    if terminal_mask is None:
        return F.cross_entropy(logits, mode_id)
    regular = ~terminal_mask.to(logits.device).bool()
    if bool(regular.any()):
        return F.cross_entropy(logits[regular], mode_id[regular])
    return logits.sum() * 0.0


def _sample_mode_actions(
    model,
    goal_embedding: torch.Tensor,
    length_embedding: torch.Tensor,
    direction_embedding: torch.Tensor,
    rgbd_embedding: torch.Tensor,
    *,
    num_steps: int,
) -> torch.Tensor:
    x = torch.randn(
        len(goal_embedding), model.predict_size, 3,
        device=goal_embedding.device,
    )
    total_steps = model.noise_scheduler.config.num_train_timesteps
    times = torch.linspace(1.0, 0.0, num_steps + 1, device=x.device)
    for index in range(num_steps):
        current = times[index]
        dt = current - times[index + 1]
        scheduler_time = torch.clamp(
            torch.round(current * (total_steps - 1)), 1, total_steps - 1
        ).reshape(1)
        velocity = predict_mode_velocity(
            model, x, scheduler_time, goal_embedding,
            length_embedding, direction_embedding, rgbd_embedding,
        )
        x = x + velocity * dt
    return x


@torch.no_grad()
def generate_mode_trajectories(
    model,
    batch: dict[str, torch.Tensor],
    depth_max_range: float,
    candidates: int,
) -> torch.Tensor:
    images, depths, goals = prepare_inputs(batch, depth_max_range)
    device = next(model.parameters()).device
    rgbd = model.rgbd_encoder(images, depths)
    goal = model.point_encoder(torch.as_tensor(goals, device=device)).unsqueeze(1)
    length, direction = encode_modes(
        model,
        batch["trajectory_length_id"].to(device),
        batch["trajectory_direction_id"].to(device),
    )
    repeat = lambda value: torch.repeat_interleave(value, int(candidates), dim=0)
    actions = _sample_mode_actions(
        model, repeat(goal), repeat(length), repeat(direction), repeat(rgbd),
        num_steps=model.cfm_num_steps,
    )
    trajectories = torch.cumsum(
        model.denormalize_action_tensor(actions) / ACTION_SCALE, dim=1
    ).reshape(len(goals), int(candidates), model.predict_size, 3)
    return trajectories


@torch.no_grad()
def encode_mode_observation(
    model,
    camera_images,
    camera_depths,
    camera_point_goals,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode RGB-D/goal once and return the expert-prior logits."""
    device = next(model.parameters()).device
    rgbd = model.rgbd_encoder(camera_images, camera_depths)
    goals = torch.as_tensor(
        camera_point_goals, device=device, dtype=torch.float32
    )
    if goals.ndim != 2 or goals.shape[1] != 3:
        raise ValueError("camera_point_goals must be [B,3]")
    goal_embedding = model.point_encoder(goals).unsqueeze(1)
    prior_summary = torch.cat(
        (rgbd.mean(dim=1), goal_embedding.squeeze(1)), dim=1
    )
    prior_logits = model.observation_mode_classifier(prior_summary)
    return rgbd, goal_embedding, prior_logits


@torch.no_grad()
def generate_mode_candidates_from_embeddings(
    model,
    rgbd_embedding: torch.Tensor,
    goal_embedding: torch.Tensor,
    trajectory_mode_ids,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate scheduled candidates from already encoded observations."""
    device = next(model.parameters()).device
    rgbd = torch.as_tensor(rgbd_embedding, device=device)
    goal = torch.as_tensor(goal_embedding, device=device)
    if rgbd.ndim != 3:
        raise ValueError("rgbd_embedding must be [B,N,D]")
    if goal.ndim != 3 or goal.shape[1] != 1 or len(goal) != len(rgbd):
        raise ValueError("goal_embedding must be [B,1,D]")
    mode_ids = torch.as_tensor(
        trajectory_mode_ids, device=device, dtype=torch.long
    )
    if mode_ids.ndim != 2 or mode_ids.shape[0] != len(goal):
        raise ValueError("trajectory_mode_ids must be [B,K]")
    if not bool(((mode_ids >= 0) & (mode_ids < MODE_COUNT)).all()):
        raise ValueError("trajectory_mode_ids must be in [0,14]")
    batch_size, candidates = mode_ids.shape
    flat_modes = mode_ids.reshape(-1)
    flat_direction, flat_speed = split_mode_id(flat_modes)
    speed_embedding, direction_embedding = encode_modes(
        model, flat_speed, flat_direction
    )
    repeated_rgbd = rgbd[:, None].expand(
        -1, candidates, -1, -1
    ).reshape(batch_size * candidates, rgbd.shape[1], rgbd.shape[2])
    repeated_goal = goal[:, None].expand(
        -1, candidates, -1, -1
    ).reshape(batch_size * candidates, 1, goal.shape[-1])
    actions = _sample_mode_actions(
        model,
        repeated_goal,
        speed_embedding,
        direction_embedding,
        repeated_rgbd,
        num_steps=model.cfm_num_steps,
    ).reshape(batch_size, candidates, model.predict_size, 3)
    trajectories = torch.cumsum(
        model.denormalize_action_tensor(actions) / ACTION_SCALE, dim=2
    )
    return trajectories, actions


@torch.no_grad()
def generate_mode_candidates_from_inputs(
    model,
    camera_images,
    camera_depths,
    camera_point_goals,
    trajectory_mode_ids,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate candidates for an explicit per-observation mode schedule.

    Returns metric cumulative trajectories and normalized FLUX action deltas,
    both shaped ``[B,K,24,3]``.
    """
    rgbd, goal_embedding, _prior_logits = encode_mode_observation(
        model, camera_images, camera_depths, camera_point_goals
    )
    return generate_mode_candidates_from_embeddings(
        model, rgbd, goal_embedding, trajectory_mode_ids
    )


@torch.no_grad()
def generate_all_modes_from_inputs(
    model,
    camera_images,
    camera_depths,
    camera_point_goals,
    candidates_per_mode: int = 1,
) -> torch.Tensor:
    batch_size = len(camera_point_goals)
    modes = torch.arange(MODE_COUNT).repeat_interleave(
        int(candidates_per_mode)
    )[None].expand(batch_size, -1)
    trajectories, _ = generate_mode_candidates_from_inputs(
        model,
        camera_images,
        camera_depths,
        camera_point_goals,
        modes,
    )
    return trajectories.reshape(
        batch_size, MODE_COUNT, int(candidates_per_mode), model.predict_size, 3
    )


@torch.no_grad()
def generate_all_modes(
    model,
    batch: dict[str, torch.Tensor],
    depth_max_range: float,
    candidates_per_mode: int = 1,
) -> torch.Tensor:
    images, depths, goals = prepare_inputs(batch, depth_max_range)
    return generate_all_modes_from_inputs(
        model, images, depths, goals,
        candidates_per_mode=candidates_per_mode,
    )


__all__ = [
    "FluxModeDataset", "MODE_COUNT", "configure_mode_generator_training",
    "create_mode_conditioned_policy", "encode_mode_observation",
    "generate_all_modes",
    "generate_all_modes_from_inputs",
    "generate_mode_candidates_from_embeddings",
    "generate_mode_candidates_from_inputs",
    "generate_mode_trajectories", "load_mode_checkpoint",
    "mode_balanced_sample_weights", "mode_generator_losses",
    "mode_prior_logits", "mode_prior_loss", "predict_mode_velocity",
]
