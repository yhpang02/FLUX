"""Mode-conditioned stochastic FLUX sampling and clipped GRPO objectives."""

from __future__ import annotations

import torch

from CrowdSim.flux.models.mode_conditioning import encode_modes, predict_mode_velocity
from CrowdSim.flux.models.trajectory_modes import split_mode_id
from CrowdSim.flux.training.sde_policy import (
    flux_sde_step_with_logprob,
    official_flux_timestep,
)


def _num_train_timesteps(model: torch.nn.Module) -> int:
    value = getattr(
        getattr(getattr(model, "noise_scheduler", None), "config", None),
        "num_train_timesteps",
        None,
    )
    if value is None:
        raise ValueError("FLUX model does not expose noise_scheduler timesteps")
    return int(value)


def _same_flow_step_tau(tau: torch.Tensor, batch_size: int) -> torch.Tensor:
    tau = torch.as_tensor(tau, dtype=torch.float32)
    if tau.numel() != batch_size:
        raise ValueError(f"Expected {batch_size} tau values, got {tau.numel()}")
    flat = tau.reshape(-1)
    if not torch.allclose(flat, flat[:1].expand_as(flat), rtol=0.0, atol=1e-7):
        raise ValueError(
            "Official FLUX broadcasts one time token; replay one Flow step at a time"
        )
    return flat


def _validate_mode_ids(mode_ids: torch.Tensor, batch_size: int) -> torch.Tensor:
    values = torch.as_tensor(mode_ids, dtype=torch.long).reshape(-1)
    if values.shape != (batch_size,):
        raise ValueError(
            f"trajectory_mode_id must be [{batch_size}], got {tuple(values.shape)}"
        )
    return values


def _predict_mode_grpo_velocity(
    model: torch.nn.Module,
    sample: torch.Tensor,
    tau: torch.Tensor,
    goal_embedding: torch.Tensor,
    mode_embedding: torch.Tensor,
    dummy_embedding: torch.Tensor,
    rgbd_embedding: torch.Tensor,
) -> torch.Tensor:
    tau = _same_flow_step_tau(tau, len(sample)).to(sample.device)
    timestep = official_flux_timestep(
        tau[0], num_train_timesteps=_num_train_timesteps(model)
    ).to(sample.device)
    return predict_mode_velocity(
        model,
        sample,
        timestep.reshape(1),
        goal_embedding,
        mode_embedding,
        dummy_embedding,
        rgbd_embedding,
    )


def configure_mode_grpo_training(
    model: torch.nn.Module,
    *,
    decoder_last_n: int,
    train_mode_embedding: bool = True,
) -> list[torch.nn.Parameter]:
    """Freeze perception/prior and train only the conditional Flow generator."""
    decoder_layers = len(model.decoder.layers)
    decoder_last_n = int(decoder_last_n)
    if not 0 <= decoder_last_n <= decoder_layers:
        raise ValueError(
            f"decoder_last_n must be in [0,{decoder_layers}], got {decoder_last_n}"
        )
    model.requires_grad_(False)
    modules = (
        model.input_embed,
        model.cond_pos_embed,
        model.out_pos_embed,
        model.time_emb,
        model.layernorm,
        model.action_head,
    )
    for module in modules:
        module.requires_grad_(True)
    if bool(train_mode_embedding):
        model.length_embedding.requires_grad_(True)
    if decoder_last_n:
        for layer in model.decoder.layers[-decoder_last_n:]:
            layer.requires_grad_(True)
    # eval mode keeps dropout disabled while preserving gradients.
    model.eval()
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not trainable:
        raise RuntimeError("Mode GRPO has no trainable parameters")
    return trainable


def freeze_mode_reference(model: torch.nn.Module) -> None:
    model.requires_grad_(False)
    model.eval()


@torch.no_grad()
def sample_mode_flux_sde_group(
    model: torch.nn.Module,
    camera_rgbd_embedding: torch.Tensor,
    camera_point_goal: torch.Tensor,
    trajectory_mode_id: torch.Tensor,
    *,
    group_size: int,
    flow_steps: int,
    noise_level: float,
) -> dict[str, torch.Tensor]:
    """Sample one same-mode candidate group per observation."""
    group_size, flow_steps = int(group_size), int(flow_steps)
    if group_size < 2:
        raise ValueError("group_size must be at least two")
    if flow_steps <= 0:
        raise ValueError("flow_steps must be positive")
    if camera_rgbd_embedding.ndim != 3:
        raise ValueError("camera_rgbd_embedding must be [B,N,D]")
    if camera_point_goal.ndim != 2 or camera_point_goal.shape[1] != 3:
        raise ValueError("camera_point_goal must be [B,3]")
    batch_size = len(camera_point_goal)
    if len(camera_rgbd_embedding) != batch_size:
        raise ValueError("RGBD embedding and point-goal batch sizes differ")
    mode_ids = _validate_mode_ids(trajectory_mode_id, batch_size)

    device = model.input_embed.weight.device
    dtype = model.input_embed.weight.dtype
    rgbd = camera_rgbd_embedding.to(device=device, dtype=dtype)
    goals = camera_point_goal.to(device=device, dtype=dtype)
    mode_ids = mode_ids.to(device)
    goal_embedding = model.point_encoder(goals).unsqueeze(1)
    direction_ids, speed_ids = split_mode_id(mode_ids)
    mode_embedding, dummy_embedding = encode_modes(
        model, speed_ids, direction_ids
    )
    repeated_rgbd = torch.repeat_interleave(rgbd, group_size, dim=0)
    repeated_goal = torch.repeat_interleave(goal_embedding, group_size, dim=0)
    repeated_mode = torch.repeat_interleave(mode_embedding, group_size, dim=0)
    repeated_dummy = torch.repeat_interleave(dummy_embedding, group_size, dim=0)
    flat_batch = batch_size * group_size
    sample = torch.randn(
        flat_batch, int(model.predict_size), 3, device=device, dtype=dtype
    )

    latents, next_latents, log_probs, timesteps = [], [], [], []
    for step_index in range(flow_steps):
        tau = sample.new_full((flat_batch,), step_index / float(flow_steps))
        velocity = _predict_mode_grpo_velocity(
            model, sample, tau, repeated_goal, repeated_mode, repeated_dummy,
            repeated_rgbd,
        )
        next_sample, log_prob, _, _ = flux_sde_step_with_logprob(
            velocity, tau, sample,
            num_steps=flow_steps, noise_level=noise_level,
        )
        latents.append(sample)
        next_latents.append(next_sample)
        log_probs.append(log_prob)
        timesteps.append(tau)
        sample = next_sample

    horizon = int(model.predict_size)
    transition_shape = (batch_size, group_size, flow_steps, horizon, 3)
    scalar_shape = (batch_size, group_size, flow_steps)
    return {
        "camera_local_candidate_actions": sample.reshape(
            batch_size, group_size, horizon, 3
        ),
        "latents": torch.stack(latents, dim=1).reshape(transition_shape),
        "next_latents": torch.stack(next_latents, dim=1).reshape(transition_shape),
        "old_log_probs": torch.stack(log_probs, dim=1).reshape(scalar_shape),
        "timesteps": torch.stack(timesteps, dim=1).reshape(scalar_shape),
    }


def replay_mode_flux_transition(
    model: torch.nn.Module,
    latents: torch.Tensor,
    next_latents: torch.Tensor,
    timesteps: torch.Tensor,
    *,
    camera_rgbd_embedding: torch.Tensor,
    camera_point_goal: torch.Tensor,
    trajectory_mode_id: torch.Tensor,
    flow_steps: int,
    noise_level: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Replay one stored transition under the identical mode condition."""
    if latents.ndim != 4 or latents.shape[-2:] != (int(model.predict_size), 3):
        raise ValueError("latents must be [B,G,H,3]")
    if next_latents.shape != latents.shape:
        raise ValueError("next_latents must match latents")
    batch_size, group_size = latents.shape[:2]
    if timesteps.shape != (batch_size, group_size):
        raise ValueError("timesteps must be [B,G]")
    if camera_rgbd_embedding.shape[0] != batch_size:
        raise ValueError("camera_rgbd_embedding batch mismatch")
    if camera_point_goal.shape != (batch_size, 3):
        raise ValueError("camera_point_goal must be [B,3]")
    mode_ids = _validate_mode_ids(trajectory_mode_id, batch_size)

    device = model.input_embed.weight.device
    dtype = model.input_embed.weight.dtype
    rgbd = camera_rgbd_embedding.to(device=device, dtype=dtype)
    goals = camera_point_goal.to(device=device, dtype=dtype)
    mode_ids = mode_ids.to(device)
    goal_embedding = model.point_encoder(goals).unsqueeze(1)
    direction_ids, speed_ids = split_mode_id(mode_ids)
    mode_embedding, dummy_embedding = encode_modes(
        model, speed_ids, direction_ids
    )
    repeated_rgbd = torch.repeat_interleave(rgbd, group_size, dim=0)
    repeated_goal = torch.repeat_interleave(goal_embedding, group_size, dim=0)
    repeated_mode = torch.repeat_interleave(mode_embedding, group_size, dim=0)
    repeated_dummy = torch.repeat_interleave(dummy_embedding, group_size, dim=0)
    flat_latents = latents.to(device=device, dtype=dtype).reshape(
        batch_size * group_size, int(model.predict_size), 3
    )
    flat_next = next_latents.to(device=device, dtype=torch.float32).reshape_as(
        flat_latents
    )
    flat_timesteps = timesteps.to(device=device, dtype=torch.float32).reshape(-1)
    velocity = _predict_mode_grpo_velocity(
        model, flat_latents, flat_timesteps, repeated_goal, repeated_mode,
        repeated_dummy, repeated_rgbd,
    )
    _, log_prob, transition_mean, transition_std = flux_sde_step_with_logprob(
        velocity, flat_timesteps, flat_latents,
        num_steps=int(flow_steps), noise_level=float(noise_level),
        next_sample=flat_next,
    )
    return (
        log_prob.reshape(batch_size, group_size),
        transition_mean.reshape_as(latents),
        transition_std.reshape(batch_size, group_size, 1, 1),
    )


def mode_flux_grpo_loss(
    model: torch.nn.Module,
    latents: torch.Tensor,
    next_latents: torch.Tensor,
    timesteps: torch.Tensor,
    old_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    *,
    camera_rgbd_embedding: torch.Tensor,
    camera_point_goal: torch.Tensor,
    trajectory_mode_id: torch.Tensor,
    flow_steps: int,
    noise_level: float,
    clip_range: float,
    reference_model: torch.nn.Module | None = None,
    kl_beta: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    if old_log_probs.shape != advantages.shape:
        raise ValueError("old_log_probs and advantages must both be [B,G]")
    if float(clip_range) <= 0.0:
        raise ValueError("clip_range must be positive")
    if float(kl_beta) < 0.0:
        raise ValueError("kl_beta cannot be negative")
    if float(kl_beta) > 0.0 and reference_model is None:
        raise ValueError("reference_model is required when kl_beta is positive")

    new_log_probs, current_mean, transition_std = replay_mode_flux_transition(
        model, latents, next_latents, timesteps,
        camera_rgbd_embedding=camera_rgbd_embedding,
        camera_point_goal=camera_point_goal,
        trajectory_mode_id=trajectory_mode_id,
        flow_steps=flow_steps,
        noise_level=noise_level,
    )
    log_ratio = new_log_probs - old_log_probs
    ratio = torch.exp(log_ratio)
    unclipped = -advantages * ratio
    clipped = -advantages * ratio.clamp(
        1.0 - float(clip_range), 1.0 + float(clip_range)
    )
    policy_loss = torch.maximum(unclipped, clipped).mean()

    reference_kl = policy_loss.new_zeros(())
    if reference_model is not None and float(kl_beta) > 0.0:
        with torch.no_grad():
            _, reference_mean, _ = replay_mode_flux_transition(
                reference_model, latents, next_latents, timesteps,
                camera_rgbd_embedding=camera_rgbd_embedding,
                camera_point_goal=camera_point_goal,
                trajectory_mode_id=trajectory_mode_id,
                flow_steps=flow_steps,
                noise_level=noise_level,
            )
        reference_kl = (
            (current_mean - reference_mean).square()
            / (2.0 * transition_std.square())
        ).mean()
    loss = policy_loss + float(kl_beta) * reference_kl
    ratio_stats = ratio.detach()
    log_ratio_stats = log_ratio.detach()
    return loss, {
        "loss": float(loss.detach().cpu()),
        "policy_loss": float(policy_loss.detach().cpu()),
        "reference_kl": float(reference_kl.detach().cpu()),
        "ratio_mean": float(ratio_stats.mean().cpu()),
        "ratio_std": float(ratio_stats.std(unbiased=False).cpu()),
        "clip_fraction": float(
            ((ratio_stats - 1.0).abs() > float(clip_range)).float().mean().cpu()
        ),
        "approx_kl": float((0.5 * log_ratio_stats.square()).mean().cpu()),
    }


@torch.no_grad()
def sample_policy_and_reference_mode_groups(
    policy,
    reference_policy,
    camera_rgbd_embedding: torch.Tensor,
    camera_point_goal: torch.Tensor,
    trajectory_mode_id: torch.Tensor,
    *,
    group_size: int,
    flow_steps: int,
    noise_level: float,
):
    """Sample policy/reference from identical draws under the same mode."""
    cpu_state = torch.random.get_rng_state()
    cuda_state = (
        torch.cuda.get_rng_state(camera_rgbd_embedding.device)
        if camera_rgbd_embedding.device.type == "cuda" else None
    )
    rollout = sample_mode_flux_sde_group(
        policy, camera_rgbd_embedding, camera_point_goal, trajectory_mode_id,
        group_size=group_size, flow_steps=flow_steps, noise_level=noise_level,
    )
    torch.random.set_rng_state(cpu_state)
    if cuda_state is not None:
        torch.cuda.set_rng_state(cuda_state, camera_rgbd_embedding.device)
    reference_rollout = sample_mode_flux_sde_group(
        reference_policy, camera_rgbd_embedding, camera_point_goal,
        trajectory_mode_id,
        group_size=group_size, flow_steps=flow_steps, noise_level=noise_level,
    )
    return rollout, reference_rollout["camera_local_candidate_actions"]


__all__ = [
    "configure_mode_grpo_training",
    "freeze_mode_reference",
    "mode_flux_grpo_loss",
    "replay_mode_flux_transition",
    "sample_mode_flux_sde_group",
    "sample_policy_and_reference_mode_groups",
]
