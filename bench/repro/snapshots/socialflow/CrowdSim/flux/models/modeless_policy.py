"""Observation-conditioned action flow with supervised visual pedestrian tokens."""

from __future__ import annotations

from itertools import pairwise
from pathlib import Path
from types import MethodType

import torch
import torch.nn.functional as F
from torch import nn

from CrowdSim.flux.models.official_policy import (
    checkpoint_state,
    create_policy,
    prepare_inputs,
)
from CrowdSim.flux.models.pedestrian_interaction import VisualPedestrianInteraction
from CrowdSim.navdp.navdp_dataset import ACTION_SCALE

SCHEMA = "modeless_pedestrian_ungated_memory_v4"


def attach_pedestrian_modules(model, num_queries=4):
    model.pedestrian_interaction = VisualPedestrianInteraction(
        token_dim=model.token_dim,
        num_queries=num_queries,
        future_steps=model.predict_size,
        heads=model.attention_heads,
    )
    # Keep the pretrained observation position table intact. Pedestrian tokens
    # get independent positions instead of clamping to its last entry.
    model.pedestrian_position = nn.Parameter(
        torch.zeros(1, num_queries, model.token_dim)
    )
    nn.init.normal_(model.pedestrian_position, std=0.02)
    return model


def create_modeless_policy(
    flux_root, *, device, integration_steps=5, normalization_config=None, num_queries=4
):
    model = create_policy(
        flux_root,
        device=device,
        integration_steps=integration_steps,
        normalization_config=normalization_config,
    )
    return attach_pedestrian_modules(model, num_queries).to(device)


def load_pretrained(model, source):
    """Warm start from official weights; categorical checkpoints are unsupported."""
    payload = (
        torch.load(str(source), map_location="cpu", weights_only=False)
        if isinstance(source, (str, Path))
        else source
    )
    state = checkpoint_state(payload)
    removed_position_head = []
    if payload.get("schema") == "modeless_pedestrian_flow_v1":
        removed_position_head = [
            k for k in state if k.startswith("pedestrian_interaction.ped_future_head.")
        ]
        state = {k: v for k, v in state.items() if k not in removed_position_head}

    legacy = (
        "mode_embedding.",
        "mode_projection.",
        "trajectory_mode_projection.",
        "observation_mode_classifier.",
        "length_embedding.",
        "direction_embedding.",
        "direction_mode_projection.",
        "speed_mode_projection.",
        "mode_prototypes.",
    )
    if any(k.startswith(legacy) for k in state):
        raise ValueError(
            "Categorical/K1 checkpoints are unsupported; use original FLUX/NavDP weights"
        )
    dropped = sorted(
        k for k in state if k.startswith(("pixel_aux_head.", "image_aux_head."))
    )
    state = {k: v for k, v in state.items() if k not in dropped}
    result = model.load_state_dict(state, strict=False)
    allowed = {
        k
        for k in model.state_dict()
        if k.startswith("pedestrian_interaction.") or k == "pedestrian_position"
    }
    if set(result.missing_keys) - allowed or result.unexpected_keys:
        raise ValueError(f"Invalid pretrained checkpoint: {result}")
    return {
        "removed_legacy": dropped + removed_position_head,
        "initialized": result.missing_keys,
    }


def _enable_grad_forward(module):
    # Upstream wraps RGB-D processing in no_grad. Re-enable just the selected
    # tail, not the frozen image backbone; eval/inference remains no_grad.
    if getattr(module, "_modeless_grad_forward", False):
        return
    original = module.forward

    def forward(self, *args, **kwargs):
        if self.training:
            with torch.enable_grad():
                return original(*args, **kwargs)
        return original(*args, **kwargs)

    module.forward = MethodType(forward, module)
    module._modeless_grad_forward = True


def rgbd_tail_modules(model):
    modules = (
        model.rgbd_encoder.former_net.layers[-1],
        model.rgbd_encoder.project_layer,
    )
    for module in modules:
        _enable_grad_forward(module)
    return modules


def configure_training(model, pedestrian_only=False, freeze_pedestrians=False):
    model.pedestrian_only = pedestrian_only
    model.freeze_pedestrians = freeze_pedestrians
    if pedestrian_only and freeze_pedestrians:
        raise ValueError("Pedestrian-only and frozen-pedestrian stages conflict")
    model.requires_grad_(False)
    if pedestrian_only:
        model.pedestrian_interaction.ped_queries.requires_grad_(True)
        for module in pedestrian_modules(model):
            module.requires_grad_(True)
        for module in rgbd_tail_modules(model):
            module.requires_grad_(True)
        set_training(model)
        return [p for p in model.parameters() if p.requires_grad]
    for name in (
        "point_encoder",
        "decoder",
        "input_embed",
        "cond_pos_embed",
        "out_pos_embed",
        "time_emb",
        "layernorm",
        "action_head",
        "pedestrian_interaction",
    ):
        if name != "pedestrian_interaction" or not freeze_pedestrians:
            getattr(model, name).requires_grad_(True)
    model.pedestrian_position.requires_grad_(True)
    if not freeze_pedestrians:
        for module in rgbd_tail_modules(model):
            module.requires_grad_(True)
    set_training(model)
    return [p for p in model.parameters() if p.requires_grad]


def pedestrian_modules(model):
    ped = model.pedestrian_interaction
    return (
        ped.ped_cross_attention,
        ped.ped_norm,
        ped.ped_current_head,
        ped.ped_delta_head,
        ped.ped_exist_head,
    )


def set_training(model):
    if getattr(model, "pedestrian_only", False):
        model.eval()
        model.pedestrian_interaction.ped_queries.requires_grad_(True)
        for module in pedestrian_modules(model):
            module.train()
        for module in rgbd_tail_modules(model):
            module.train()
        return
    model.train()
    model.rgbd_encoder.eval()
    model.critic_head.eval()
    if getattr(model, "freeze_pedestrians", False):
        model.pedestrian_interaction.eval()
        return
    for module in rgbd_tail_modules(model):
        module.train()


def encode_observation(model, images, depths, goals):
    device = next(model.parameters()).device
    rgbd = model.rgbd_encoder(images, depths)
    goal = model.point_encoder(
        torch.as_tensor(goals, device=device, dtype=torch.float32)
    ).unsqueeze(1)
    _, future, exist, ped_memory = model.pedestrian_interaction(rgbd)
    return rgbd, goal, ped_memory, future, exist


def predict_velocity(model, x, timestep, rgbd, goal, ped_memory):
    time = model.time_emb(timestep.to(x.device)).reshape(1, 1, -1).expand(len(x), 1, -1)
    # Preserve FLUX's three goal slots and RGB-D position indices (4 onward).
    observation = torch.cat((time, goal, goal, goal, rgbd), dim=1)
    observation = observation + model.cond_pos_embed(observation)
    condition = torch.cat((observation, ped_memory + model.pedestrian_position), dim=1)
    action = model.input_embed(x)
    action = action + model.out_pos_embed(action)
    output = model.decoder(
        tgt=action, memory=condition, tgt_mask=model.tgt_mask.to(x.device)
    )
    return model.action_head(model.layernorm(output))


def pedestrian_losses(model, batch, depth_max_range=5.0, return_predictions=False):
    """Only perception and pedestrian heads: no goal conditioning or robot flow."""
    images, depths, _ = prepare_inputs(batch, depth_max_range)
    rgbd = model.rgbd_encoder(images, depths)
    _, prediction, exist = model.pedestrian_interaction.predict_pedestrians(rgbd)
    losses = model.pedestrian_interaction.matched_losses(
        prediction,
        exist,
        batch["gt_ped_future"],
        batch["ped_future_mask"],
        batch["ped_label_valid"],
        batch["gt_ped_current"],
        batch["ped_current_mask"],
        batch["gt_ped_delta"],
        batch["ped_delta_mask"],
    )
    return (losses, prediction, exist) if return_predictions else losses


def training_losses(
    model,
    batch,
    depth_max_range=5.0,
    supervise_pedestrians=True,
    return_predictions=False,
):
    device = next(model.parameters()).device
    clean = batch["camera_local_actions"].to(device).float()
    if model.action_norm_scales is not None:
        clean = clean / model.action_norm_scales.to(device)
    rgbd, goal, ped_memory, future, exist = encode_observation(
        model, *prepare_inputs(batch, depth_max_range)
    )
    noise = torch.randn_like(clean)
    t = torch.rand((), device=device)
    last = model.noise_scheduler.config.num_train_timesteps - 1
    timestep = (t * last).round().clamp(1, last).reshape(1)
    velocity = predict_velocity(
        model, t * noise + (1 - t) * clean, timestep, rgbd, goal, ped_memory
    )
    # Includes the endpoint's zero-action tail directly, once per sample.
    flow = F.mse_loss(velocity.float(), clean - noise)
    if not supervise_pedestrians:
        losses = {"flow": flow}
        return (losses, future, exist) if return_predictions else losses
    ped_losses = model.pedestrian_interaction.matched_losses(
        future,
        exist,
        batch["gt_ped_future"],
        batch["ped_future_mask"],
        batch["ped_label_valid"],
        batch["gt_ped_current"],
        batch["ped_current_mask"],
        batch["gt_ped_delta"],
        batch["ped_delta_mask"],
    )
    losses = {"flow": flow, **ped_losses}
    return (losses, future, exist) if return_predictions else losses


@torch.no_grad()
def generate_from_inputs(
    model, images, depths, goals, candidates=1, initial_noise=None
):
    """Pure visual inference. GT and categorical labels are not inputs.

    Returns metric trajectories [B,C,H,3] and normalized action increments.
    """
    if candidates < 1 or model.cfm_num_steps < 1:
        raise ValueError("Positive candidates/steps required")
    rgbd, goal, ped_memory, _, _ = encode_observation(model, images, depths, goals)
    B = len(goal)
    repeat = lambda x: x.repeat_interleave(candidates, dim=0)
    rgbd, goal, ped_memory = map(repeat, (rgbd, goal, ped_memory))
    shape = (B * candidates, model.predict_size, 3)
    x = (
        torch.randn(shape, device=goal.device)
        if initial_noise is None
        else initial_noise.to(goal.device).clone()
    )
    if tuple(x.shape) != shape:
        raise ValueError(f"initial_noise must be {shape}")
    times = torch.linspace(1, 0, model.cfm_num_steps + 1, device=x.device)
    last = model.noise_scheduler.config.num_train_timesteps - 1
    for t, next_t in pairwise(times):
        timestep = (t * last).round().clamp(1, last).reshape(1)
        x = x + (t - next_t) * predict_velocity(
            model, x, timestep, rgbd, goal, ped_memory
        )
    actions = x.reshape(B, candidates, model.predict_size, 3)
    trajectories = torch.cumsum(
        model.denormalize_action_tensor(actions) / ACTION_SCALE, dim=2
    )
    return trajectories, actions


@torch.no_grad()
def generate_trajectories(model, batch, depth_max_range=5.0, candidates=1):
    return generate_from_inputs(
        model, *prepare_inputs(batch, depth_max_range), candidates=candidates
    )[0]
