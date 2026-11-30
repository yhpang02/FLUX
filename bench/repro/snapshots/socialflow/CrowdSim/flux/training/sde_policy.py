"""Stochastic FLUX sampling and clipped GRPO objectives.

The official navigation FLUX model is trained with ``t=1`` at noise and
``t=0`` at clean actions.  This module exposes the equivalent GRPO clock
``tau=0 -> 1`` (noise -> actions), then applies the same reverse-SDE equation
used by CrowdSim's generic Flow-GRPO implementation.
"""

from __future__ import annotations

import math

import torch


def official_flux_timestep(
    tau: torch.Tensor | float,
    *,
    num_train_timesteps: int,
) -> torch.Tensor:
    """Map GRPO ``tau=0->1`` to official FLUX's descending time index."""
    if int(num_train_timesteps) < 2:
        raise ValueError("num_train_timesteps must be at least two")
    value = torch.as_tensor(tau, dtype=torch.float32)
    if bool(((value < 0.0) | (value >= 1.0)).any()):
        raise ValueError("GRPO tau must be in [0, 1)")
    maximum = int(num_train_timesteps) - 1
    return torch.clamp(torch.round((1.0 - value) * maximum), 1, maximum)


def flux_sde_step_with_logprob(
    velocity: torch.Tensor,
    tau: torch.Tensor | float,
    sample: torch.Tensor,
    *,
    num_steps: int,
    noise_level: float,
    next_sample: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Take one Gaussian Flow-GRPO transition in noise-to-action time.

    Returns ``(next_sample, log_prob, transition_mean, transition_std)``.
    The log density is averaged over horizon and action dimensions, matching
    the upstream Flow-GRPO implementation and its small PPO clip range.
    """
    if int(num_steps) <= 0:
        raise ValueError("num_steps must be positive")
    if float(noise_level) <= 0.0:
        raise ValueError("noise_level must be positive")
    if velocity.shape != sample.shape:
        raise ValueError(
            f"velocity/sample shapes differ: {velocity.shape} vs {sample.shape}"
        )

    velocity = velocity.float()
    sample = sample.float()
    if next_sample is not None:
        if next_sample.shape != sample.shape:
            raise ValueError(
                "next_sample must match sample, got "
                f"{next_sample.shape} vs {sample.shape}"
            )
        next_sample = next_sample.float()

    batch_size = sample.shape[0]
    tau_tensor = torch.as_tensor(
        tau, device=sample.device, dtype=torch.float32
    )
    if tau_tensor.ndim == 0:
        tau_tensor = tau_tensor.expand(batch_size)
    if tau_tensor.shape != (batch_size,):
        raise ValueError(
            f"tau must have shape ({batch_size},), got {tuple(tau_tensor.shape)}"
        )
    if bool(((tau_tensor < 0.0) | (tau_tensor >= 1.0)).any()):
        raise ValueError("GRPO tau must be in [0, 1)")

    expand_shape = (batch_size,) + (1,) * (sample.ndim - 1)
    sigma = (1.0 - tau_tensor).reshape(expand_shape)
    delta_sigma = sample.new_full(expand_shape, -1.0 / float(num_steps))
    sigma_next = (sigma + delta_sigma).clamp_min(0.0)
    delta_sigma = sigma_next - sigma

    sigma_max = sample.new_tensor(1.0 - 1.0 / float(num_steps))
    denominator_sigma = torch.where(
        torch.isclose(sigma, torch.ones_like(sigma)), sigma_max, sigma
    )
    diffusion_std = (
        sigma / (1.0 - denominator_sigma).clamp_min(1e-12)
    ).sqrt() * float(noise_level)

    # The upstream scheduler runs sigma=1->0 with model_output=-velocity.
    transition_mean = (
        sample
        * (1.0 + diffusion_std.square() / (2.0 * sigma) * delta_sigma)
        + (-velocity)
        * (
            1.0
            + diffusion_std.square() * (1.0 - sigma) / (2.0 * sigma)
        )
        * delta_sigma
    )
    transition_std = diffusion_std * (-delta_sigma).sqrt()
    if next_sample is None:
        next_sample = transition_mean + transition_std * torch.randn_like(sample)

    log_prob = (
        -((next_sample.detach() - transition_mean) ** 2)
        / (2.0 * transition_std.square())
        - torch.log(transition_std)
        - 0.5 * math.log(2.0 * math.pi)
    )
    log_prob = log_prob.mean(dim=tuple(range(1, log_prob.ndim)))
    return next_sample, log_prob, transition_mean, transition_std


def configure_flux_grpo_training(
    model: torch.nn.Module,
    *,
    decoder_last_n: int,
) -> list[torch.nn.Parameter]:
    """Freeze perception/critic and expose the selected generator parameters."""
    decoder_layers = len(model.decoder.layers)
    decoder_last_n = int(decoder_last_n)
    if not 0 <= decoder_last_n <= decoder_layers:
        raise ValueError(
            f"decoder_last_n must be in [0,{decoder_layers}], got {decoder_last_n}"
        )

    model.requires_grad_(False)
    generator_modules = (
        model.point_encoder,
        model.input_embed,
        model.cond_pos_embed,
        model.out_pos_embed,
        model.time_emb,
        model.layernorm,
        model.action_head,
    )
    for module in generator_modules:
        module.requires_grad_(True)
    if decoder_last_n:
        for layer in model.decoder.layers[-decoder_last_n:]:
            layer.requires_grad_(True)

    # Gradients remain enabled in eval mode.  This is required because the
    # official TransformerDecoderLayer has dropout, which would otherwise make
    # rollout log probabilities impossible to replay exactly.
    model.eval()
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not trainable:
        raise RuntimeError("FLUX GRPO has no trainable parameters")
    return trainable


def freeze_flux_reference(model: torch.nn.Module) -> None:
    """Freeze a fixed initial-policy reference used by the analytic KL."""
    model.requires_grad_(False)
    model.eval()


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


def _predict_flux_velocity(
    model: torch.nn.Module,
    sample: torch.Tensor,
    tau: torch.Tensor,
    camera_point_goal_embedding: torch.Tensor,
    camera_rgbd_embedding: torch.Tensor,
) -> torch.Tensor:
    tau = _same_flow_step_tau(tau, len(sample)).to(sample.device)
    timestep = official_flux_timestep(
        tau[0], num_train_timesteps=_num_train_timesteps(model)
    ).to(device=sample.device)
    # The official implementation accepts one scheduler index and tiles it
    # over the complete batch.
    return model.predict_velocity(
        sample,
        timestep.reshape(1),
        camera_point_goal_embedding,
        camera_rgbd_embedding,
    )


@torch.no_grad()
def sample_flux_sde_group(
    model: torch.nn.Module,
    camera_rgbd_embedding: torch.Tensor,
    camera_point_goal: torch.Tensor,
    *,
    group_size: int,
    flow_steps: int,
    noise_level: float,
) -> dict[str, torch.Tensor]:
    """Sample a same-observation group and retain every stochastic transition."""
    group_size = int(group_size)
    flow_steps = int(flow_steps)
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

    device = model.input_embed.weight.device
    dtype = model.input_embed.weight.dtype
    camera_rgbd_embedding = camera_rgbd_embedding.to(device=device, dtype=dtype)
    camera_point_goal = camera_point_goal.to(device=device, dtype=dtype)
    camera_point_goal_embedding = model.point_encoder(camera_point_goal).unsqueeze(1)
    repeated_rgbd = torch.repeat_interleave(
        camera_rgbd_embedding, group_size, dim=0
    )
    repeated_goal = torch.repeat_interleave(
        camera_point_goal_embedding, group_size, dim=0
    )
    flat_batch = batch_size * group_size
    sample = torch.randn(
        flat_batch,
        int(model.predict_size),
        3,
        device=device,
        dtype=dtype,
    )

    latents = []
    next_latents = []
    log_probs = []
    timesteps = []
    for step_index in range(flow_steps):
        tau = sample.new_full((flat_batch,), step_index / float(flow_steps))
        velocity = _predict_flux_velocity(
            model, sample, tau, repeated_goal, repeated_rgbd
        )
        next_sample, log_prob, _, _ = flux_sde_step_with_logprob(
            velocity,
            tau,
            sample,
            num_steps=flow_steps,
            noise_level=noise_level,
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
        "next_latents": torch.stack(next_latents, dim=1).reshape(
            transition_shape
        ),
        "old_log_probs": torch.stack(log_probs, dim=1).reshape(scalar_shape),
        "timesteps": torch.stack(timesteps, dim=1).reshape(scalar_shape),
    }


def replay_flux_transition(
    model: torch.nn.Module,
    latents: torch.Tensor,
    next_latents: torch.Tensor,
    timesteps: torch.Tensor,
    *,
    camera_rgbd_embedding: torch.Tensor,
    camera_point_goal: torch.Tensor,
    flow_steps: int,
    noise_level: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Recompute log-probability and Gaussian parameters for one Flow step."""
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

    device = model.input_embed.weight.device
    dtype = model.input_embed.weight.dtype
    camera_rgbd_embedding = camera_rgbd_embedding.to(device=device, dtype=dtype)
    camera_point_goal = camera_point_goal.to(device=device, dtype=dtype)
    goal_embedding = model.point_encoder(camera_point_goal).unsqueeze(1)
    repeated_rgbd = torch.repeat_interleave(
        camera_rgbd_embedding, group_size, dim=0
    )
    repeated_goal = torch.repeat_interleave(goal_embedding, group_size, dim=0)
    flat_latents = latents.to(device=device, dtype=dtype).reshape(
        batch_size * group_size, int(model.predict_size), 3
    )
    flat_next_latents = next_latents.to(device=device, dtype=torch.float32).reshape(
        batch_size * group_size, int(model.predict_size), 3
    )
    flat_timesteps = timesteps.to(device=device, dtype=torch.float32).reshape(-1)
    velocity = _predict_flux_velocity(
        model, flat_latents, flat_timesteps, repeated_goal, repeated_rgbd
    )
    _, log_prob, transition_mean, transition_std = flux_sde_step_with_logprob(
        velocity,
        flat_timesteps,
        flat_latents,
        num_steps=int(flow_steps),
        noise_level=float(noise_level),
        next_sample=flat_next_latents,
    )
    return (
        log_prob.reshape(batch_size, group_size),
        transition_mean.reshape_as(latents),
        transition_std.reshape(batch_size, group_size, 1, 1),
    )


def group_relative_advantages(
    rewards: torch.Tensor,
    *,
    clip_max: float,
) -> torch.Tensor:
    """Normalize reward independently inside every observation group."""
    if rewards.ndim != 2 or rewards.shape[1] < 2:
        raise ValueError("rewards must be [B,G] with G >= 2")
    rewards = rewards.detach().float()
    mean = rewards.mean(dim=1, keepdim=True)
    std = rewards.std(dim=1, keepdim=True, unbiased=False)
    return ((rewards - mean) / (std + 1e-4)).clamp(
        -float(clip_max), float(clip_max)
    )


def truncated_group_relative_advantages(
    rewards: torch.Tensor,
    unsafe_mask: torch.Tensor,
    *,
    clip_max: float,
) -> torch.Tensor:
    """Keep only positive relative advantages and override unsafe samples."""
    if rewards.ndim != 2 or rewards.shape[1] < 2:
        raise ValueError("rewards must be [B,G] with G >= 2")
    if unsafe_mask.shape != rewards.shape:
        raise ValueError("unsafe_mask must match rewards")
    rewards = rewards.detach().float()
    unsafe_mask = unsafe_mask.to(device=rewards.device, dtype=torch.bool)
    finite = torch.isfinite(rewards)
    count = finite.sum(dim=1, keepdim=True).clamp_min(1)
    finite_rewards = torch.where(finite, rewards, torch.zeros_like(rewards))
    mean = finite_rewards.sum(dim=1, keepdim=True) / count
    centered = torch.where(finite, rewards - mean, torch.zeros_like(rewards))
    std = (centered.square().sum(dim=1, keepdim=True) / count).sqrt()
    relative = (centered / (std + 1e-4)).clamp(
        -float(clip_max), float(clip_max)
    )
    invalid = unsafe_mask | ~finite
    return torch.where(
        invalid,
        -torch.ones_like(relative),
        relative.clamp_min(0.0),
    )


def flux_grpo_loss(
    model: torch.nn.Module,
    latents: torch.Tensor,
    next_latents: torch.Tensor,
    timesteps: torch.Tensor,
    old_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    *,
    camera_rgbd_embedding: torch.Tensor,
    camera_point_goal: torch.Tensor,
    flow_steps: int,
    noise_level: float,
    clip_range: float,
    reference_model: torch.nn.Module | None = None,
    reference_rgbd_embedding: torch.Tensor | None = None,
    kl_beta: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute the clipped policy loss and optional fixed-reference Gaussian KL."""
    if old_log_probs.shape != advantages.shape:
        raise ValueError("old_log_probs and advantages must both be [B,G]")
    if float(clip_range) <= 0.0:
        raise ValueError("clip_range must be positive")
    if float(kl_beta) < 0.0:
        raise ValueError("kl_beta cannot be negative")
    if float(kl_beta) > 0.0 and reference_model is None:
        raise ValueError("reference_model is required when kl_beta is positive")

    new_log_probs, current_mean, transition_std = replay_flux_transition(
        model,
        latents,
        next_latents,
        timesteps,
        camera_rgbd_embedding=camera_rgbd_embedding,
        camera_point_goal=camera_point_goal,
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

    kl_loss = policy_loss.new_zeros(())
    if reference_model is not None and float(kl_beta) > 0.0:
        reference_embedding = (
            camera_rgbd_embedding
            if reference_rgbd_embedding is None
            else reference_rgbd_embedding
        )
        with torch.no_grad():
            _, reference_mean, _ = replay_flux_transition(
                reference_model,
                latents,
                next_latents,
                timesteps,
                camera_rgbd_embedding=reference_embedding,
                camera_point_goal=camera_point_goal,
                flow_steps=flow_steps,
                noise_level=noise_level,
            )
        kl_loss = (
            (current_mean - reference_mean).square()
            / (2.0 * transition_std.square())
        ).mean()
    loss = policy_loss + float(kl_beta) * kl_loss

    ratio_stats = ratio.detach()
    log_ratio_stats = log_ratio.detach()
    return loss, {
        "loss": float(loss.detach().cpu()),
        "policy_loss": float(policy_loss.detach().cpu()),
        "reference_kl": float(kl_loss.detach().cpu()),
        "ratio_mean": float(ratio_stats.mean().cpu()),
        "ratio_std": float(ratio_stats.std(unbiased=False).cpu()),
        "clip_fraction": float(
            ((ratio_stats - 1.0).abs() > float(clip_range)).float().mean().cpu()
        ),
        "approx_kl": float((0.5 * log_ratio_stats.square()).mean().cpu()),
    }


def grpo_module_provenance(
    model: torch.nn.Module,
    *,
    decoder_last_n: int,
) -> dict[str, list[str]]:
    """Describe the checkpoint initialization and freeze boundary."""
    layers = len(model.decoder.layers)
    start = layers - int(decoder_last_n)
    return {
        "generator_loaded_frozen": [
            "rgbd_encoder",
            "pixel_encoder",
            "image_encoder",
            "critic_head",
            f"decoder.layers[0:{start}]",
        ],
        "generator_loaded_trainable": [
            "point_encoder",
            "input_embed",
            "cond_pos_embed",
            "out_pos_embed",
            "time_emb",
            f"decoder.layers[{start}:{layers}]",
            "layernorm",
            "action_head",
        ],
        "frozen_external": ["reward_model", "reference_policy"],
        "new_trainable": [],
    }


__all__ = [
    "configure_flux_grpo_training",
    "flux_grpo_loss",
    "flux_sde_step_with_logprob",
    "freeze_flux_reference",
    "group_relative_advantages",
    "truncated_group_relative_advantages",
    "grpo_module_provenance",
    "official_flux_timestep",
    "replay_flux_transition",
    "sample_flux_sde_group",
]
