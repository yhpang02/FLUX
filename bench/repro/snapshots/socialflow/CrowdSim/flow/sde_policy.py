"""Flow-SDE policy for navigation Flow-GRPO.

Every sampling timestep is a stochastic transition with a tractable log
probability, following the upstream Flow-GRPO implementation.
"""

from __future__ import annotations

import math
import numpy as np
import torch

from CrowdSim.flow.flow_policy import (
    FlowTrajectoryPolicy,
    integrate_normalized_actions_midpoint_numpy,
)


def flatten_grpo_rollout(
    condition: torch.Tensor,
    latents: torch.Tensor,
    next_latents: torch.Tensor,
    timesteps: torch.Tensor,
    old_log_probs: torch.Tensor,
    advantages: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Flatten only the rollout-time/state axes while preserving each group.

    Input layout is ``(T, B, ...)``.  The returned tensors use ``T*B`` as
    their first axis and retain the candidate (N), Flow-step (K), horizon
    (H), and action axes.  Keeping this operation in one shared function
    makes the production update path directly testable by the GRPO debugger.
    """
    if old_log_probs.ndim != 4:
        raise ValueError(
            "old_log_probs must have shape (T, B, N, K), got "
            f"{tuple(old_log_probs.shape)}"
        )
    T, B, N, K = old_log_probs.shape
    if condition.shape[:2] != (T, B):
        raise ValueError(
            f"condition must start with (T, B)=({T}, {B}), got "
            f"{tuple(condition.shape)}"
        )
    if latents.ndim != 6 or latents.shape[:4] != (T, B, N, K):
        raise ValueError(
            "latents must have shape (T, B, N, K, H, A), got "
            f"{tuple(latents.shape)}"
        )
    if next_latents.shape != latents.shape:
        raise ValueError(
            "next_latents must match latents, got "
            f"{tuple(next_latents.shape)} versus {tuple(latents.shape)}"
        )
    if timesteps.shape != (T, B, N, K):
        raise ValueError(
            f"timesteps must have shape {(T, B, N, K)}, got "
            f"{tuple(timesteps.shape)}"
        )
    if advantages.shape != (T, B, N):
        raise ValueError(
            f"advantages must have shape {(T, B, N)}, got "
            f"{tuple(advantages.shape)}"
        )

    return {
        "condition": condition.reshape(T * B, *condition.shape[2:]),
        "latents": latents.reshape(T * B, N, *latents.shape[3:]),
        "next_latents": next_latents.reshape(
            T * B, N, *next_latents.shape[3:]
        ),
        "timesteps": timesteps.reshape(T * B, N, K),
        "old_log_probs": old_log_probs.reshape(T * B, N, K),
        "advantages": advantages.reshape(T * B, N),
    }


# SDE transition adapted from yifan123/flow_grpo (MIT License,
# Copyright (c) 2025 Jie Liu).
def flow_sde_step_with_logprob(
    model_output: torch.Tensor,
    timestep: torch.Tensor | float,
    sample: torch.Tensor,
    *,
    num_steps: int,
    noise_level: float,
    next_sample: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Flow-GRPO SDE transition adapted to the navigation CFM direction.

    Adapted directly from ``flow_grpo/diffusers_patch/
    sd3_sde_with_logprob.py`` in https://github.com/yifan123/flow_grpo.
    Upstream integrates scheduler sigma from 1 to 0,
    whereas this policy is trained with CFM time from 0 (noise) to 1 (action).
    Consequently ``sigma = 1 - timestep`` and the upstream scheduler
    ``model_output`` is ``-model_output`` here.

    Log probability follows upstream exactly: elementwise Gaussian log
    densities are averaged over every non-batch dimension.
    """
    if num_steps <= 0:
        raise ValueError("num_steps must be positive")
    if noise_level <= 0.0:
        raise ValueError("noise_level must be positive")

    # Kept from upstream: bf16/fp16 can overflow while forming the corrected
    # SDE mean and Gaussian density.
    model_output = model_output.float()
    sample = sample.float()
    if next_sample is not None:
        next_sample = next_sample.float()

    batch_size = sample.shape[0]
    tau = torch.as_tensor(timestep, device=sample.device, dtype=torch.float32)
    if tau.ndim == 0:
        tau = tau.expand(batch_size)
    if tau.shape != (batch_size,):
        raise ValueError(
            f"timestep must have shape ({batch_size},), got {tuple(tau.shape)}"
        )

    expand_shape = (batch_size,) + (1,) * (sample.ndim - 1)
    sigma = (1.0 - tau).reshape(expand_shape)
    delta_sigma = sample.new_full(expand_shape, -1.0 / float(num_steps))
    sigma_next = (sigma + delta_sigma).clamp_min(0.0)
    delta_sigma = sigma_next - sigma

    # Upstream substitutes the second scheduler sigma at the singular first
    # step (sigma == 1).  For a uniform navigation schedule that value is
    # exactly 1 - 1 / num_steps.
    sigma_max = sample.new_tensor(1.0 - 1.0 / float(num_steps))
    denominator_sigma = torch.where(
        torch.isclose(sigma, torch.ones_like(sigma)),
        sigma_max,
        sigma,
    )
    std_dev_t = (
        sigma / (1.0 - denominator_sigma).clamp_min(1e-12)
    ).sqrt() * float(noise_level)

    # This is the upstream corrected reverse-SDE mean after applying the
    # direction mapping model_output_upstream = -v_navigation.
    prev_sample_mean = (
        sample * (1.0 + std_dev_t.square() / (2.0 * sigma) * delta_sigma)
        + (-model_output)
        * (
            1.0
            + std_dev_t.square() * (1.0 - sigma) / (2.0 * sigma)
        )
        * delta_sigma
    )

    transition_std = std_dev_t * (-delta_sigma).sqrt()
    if next_sample is None:
        next_sample = prev_sample_mean + transition_std * torch.randn_like(sample)

    log_prob = (
        -((next_sample.detach() - prev_sample_mean) ** 2)
        / (2.0 * transition_std.square())
        - torch.log(transition_std)
        - 0.5 * math.log(2.0 * math.pi)
    )
    log_prob = log_prob.mean(dim=tuple(range(1, log_prob.ndim)))
    return next_sample, log_prob, prev_sample_mean, std_dev_t


class SDEFlowPolicy(FlowTrajectoryPolicy):
    """Flow policy with the complete Flow-GRPO SDE sampling chain."""

    @torch.no_grad()
    def sample_flow_sde_chain(
        self,
        obs: torch.Tensor | None,
        depth: torch.Tensor | None = None,
        *,
        noise_level: float = 0.7,
        rgb: torch.Tensor | None = None,
        neighbors: torch.Tensor | None = None,
        neighbor_mask: torch.Tensor | None = None,
        condition: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Sample the complete stochastic Flow-GRPO chain.

        Every Flow timestep is an SDE transition and therefore contributes an
        exact old log probability to the rollout buffer.
        """
        if condition is None:
            if obs is None:
                raise ValueError("obs is required when condition is not provided")
            condition = self._build_cond(
                obs, depth, rgb, neighbors, neighbor_mask
            )

        batch_size = condition.shape[0]
        x = torch.randn(
            batch_size,
            self.horizon,
            2,
            device=condition.device,
            dtype=condition.dtype,
        )
        latents = []
        next_latents = []
        log_probs = []
        timesteps = []

        for step_index in range(self.flow_steps):
            timestep = x.new_full(
                (batch_size,), step_index / float(self.flow_steps)
            )
            velocity = self._velocity(x, timestep, condition)
            x_next, log_prob, _, _ = flow_sde_step_with_logprob(
                velocity,
                timestep,
                x,
                num_steps=self.flow_steps,
                noise_level=noise_level,
            )
            latents.append(x)
            next_latents.append(x_next)
            log_probs.append(log_prob)
            timesteps.append(timestep)
            x = x_next

        return {
            "trajectory": self.clamp_action(x),
            "latents": torch.stack(latents, dim=1),
            "next_latents": torch.stack(next_latents, dim=1),
            "log_probs": torch.stack(log_probs, dim=1),
            "timesteps": torch.stack(timesteps, dim=1),
        }

    # ─────────────────────────────────────────────────────────────
    # GRPO: trajectory-level group sampling + rule reward + GRPO loss
    # (FlowGRPO Stage-3 RL fine-tuning)
    # ─────────────────────────────────────────────────────────────

    @torch.no_grad()
    def sample_group(
        self,
        obs: torch.Tensor,
        depth: torch.Tensor | None = None,
        rgb: torch.Tensor | None = None,
        n_group: int = 8,
        noise_level: float = 0.7,
        neighbors: torch.Tensor | None = None,
        neighbor_mask: torch.Tensor | None = None,
    ) -> dict:
        """Sample N complete Flow-SDE chains for one navigation state.

        The returned buffer fields contain every transition input/output,
        timestep and old log probability, plus the final clamped trajectory
        and the frozen condition shared by all group members.
        """
        B = obs.shape[0]
        condition = self._build_cond(
            obs, depth, rgb, neighbors, neighbor_mask
        )
        repeated_condition = condition.repeat_interleave(n_group, dim=0)
        chain = self.sample_flow_sde_chain(
            None,
            noise_level=noise_level,
            condition=repeated_condition,
        )
        H2 = chain["trajectory"].shape[-2:]
        K_H2 = chain["latents"].shape[-3:]
        return {
            "trajectories": chain["trajectory"].reshape(B, n_group, *H2),
            "latents": chain["latents"].reshape(B, n_group, *K_H2),
            "next_latents": chain["next_latents"].reshape(
                B, n_group, *K_H2
            ),
            "log_probs": chain["log_probs"].reshape(
                B, n_group, self.flow_steps
            ),
            "timesteps": chain["timesteps"].reshape(
                B, n_group, self.flow_steps
            ),
            "condition": condition,
        }

    def trajectory_reward(
        self,
        trajectories: torch.Tensor,   # (B, N, H, 2)
        nav_manager,
        *,
        w_goal: float = 1.0,
        w_wall: float = 1.0,
        w_smooth: float = 0.1,
        w_first_action: float = 0.02,
        w_agent: float = 1.0,
        wall_distance: float = 1.5,
        agent_distance: float = 1.0,
        dt: float | None = None,
        return_components: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Score each trajectory with a rule reward (B, N).

        Five components, combined additively (weights from yaml):
          * goal   — negative distance from the trajectory endpoint to the goal
          * wall   — penalty for trajectory steps near / on a wall cell
          * smooth — penalty for action changes inside the predicted trajectory
          * first  — small penalty for jumping from the currently executed action
          * agent  — penalty against linearly predicted dynamic-agent positions

        The reward is detached (constant w.r.t. θ); GRPO gradients flow only
        through the log-prob ratio.  Non-differentiable queries (hits_wall,
        occupancy pixels) are therefore fine.
        """
        B, N, H, _ = trajectories.shape
        dev = trajectories.device
        # Pull current robot state + goals from nav_manager (numpy world frame).
        positions, velocities = nav_manager._read_agent_state()
        n_h = nav_manager.config.num_humanoids
        n_r = nav_manager.config.num_robots
        robot_offset = n_h
        robot_pos = positions[robot_offset : robot_offset + n_r, :2]  # (n_r, 2)
        yaws = nav_manager._robot_yaws()                               # (n_r,)
        goals = nav_manager.goals_xy[robot_offset : robot_offset + n_r]  # (n_r, 2)
        # Other agents (humanoids + other robots) for agent-avoidance.
        other_positions = positions.copy()                             # (n_h+n_r, 2)
        other_velocities = velocities.copy()
        previous_actions = np.asarray(
            getattr(nav_manager, "_robot_rl_actions", np.zeros((n_r, 2))),
            dtype=np.float32,
        )
        step_dt = float(dt if dt is not None else nav_manager._dt())
        max_linear = float(nav_manager.config.rl_max_linear_velocity)
        max_angular = float(nav_manager.config.rl_max_angular_velocity)

        trajs_np = trajectories.detach().cpu().numpy()                # (B, N, H, 2)
        # NOTE: B == n_r here (one robot per env row).  Guard if mismatch.
        rewards = np.zeros((B, N), dtype=np.float32)
        component_values = {
            key: np.zeros((B, N), dtype=np.float32)
            for key in ("goal", "wall", "smooth", "first_action", "agent")
        }

        for b in range(B):
            x0, y0, yaw0 = float(robot_pos[b, 0]), float(robot_pos[b, 1]), float(yaws[b])
            gx, gy = float(goals[b, 0]), float(goals[b, 1])
            for n in range(N):
                # ── Unicycle integration of the trajectory (world frame) ──
                actions = trajs_np[b, n].copy()
                actions[:, 0] = np.clip(actions[:, 0], 0.0, 1.0)
                actions[:, 1] = np.clip(actions[:, 1], -1.0, 1.0)
                path = integrate_normalized_actions_midpoint_numpy(
                    actions,
                    max_linear,
                    max_angular,
                    step_dt,
                    initial_xy=(x0, y0),
                    initial_yaw=yaw0,
                )
                xs, ys = path[:, 0], path[:, 1]
                x, y = float(xs[-1]), float(ys[-1])
                smooth = float(np.abs(np.diff(actions, axis=0)).sum())
                first_action_jump = float(
                    np.abs(actions[0] - previous_actions[b]).sum()
                )
                # ── goal: negative endpoint→goal distance ──
                goal_score = -math.hypot(x - gx, y - gy)
                # ── smooth: penalise action jitter ──
                smooth_score = -smooth
                # ── wall: sum of penalties over the H steps ──
                wall_score = 0.0
                for k in range(H):
                    d = nav_manager._min_static_obstacle_dist(
                        np.array([xs[k], ys[k]]), radius=wall_distance
                    )
                    # d=0 (on/inside wall) → heavy penalty; d large → 0.
                    wall_score += -max(wall_distance - max(d, 0.0), 0.0)
                # ── agent: min distance to other agents over the H steps ──
                agent_score = 0.0
                if other_positions.shape[0] > 1:
                    for k in range(H):
                        prediction_time = (k + 1) * step_dt
                        predicted_positions = (
                            other_positions + other_velocities * prediction_time
                        )
                        dvec = predicted_positions - np.array([xs[k], ys[k]])
                        # exclude self (agent index robot_offset+b)
                        dvec[robot_offset + b] = 1e9
                        da = np.linalg.norm(dvec, axis=1).min()
                        agent_score += -max(agent_distance - max(da, 0.0), 0.0)
                component_values["goal"][b, n] = w_goal * goal_score
                component_values["wall"][b, n] = w_wall * wall_score
                component_values["smooth"][b, n] = w_smooth * smooth_score
                component_values["first_action"][b, n] = (
                    -w_first_action * first_action_jump
                )
                component_values["agent"][b, n] = w_agent * agent_score
                rewards[b, n] = sum(
                    values[b, n] for values in component_values.values()
                )

        reward_tensor = torch.as_tensor(
            rewards, dtype=torch.float32, device=dev
        )
        if not return_components:
            return reward_tensor
        components = {
            key: torch.as_tensor(values, dtype=torch.float32, device=dev)
            for key, values in component_values.items()
        }
        return reward_tensor, components

    @staticmethod
    def group_advantages(
        rewards: torch.Tensor,
        adv_clip_max: float = 5.0,
    ) -> torch.Tensor:
        """Normalize each observation's group reward as in Flow-GRPO."""
        rewards = rewards.detach()
        mean = rewards.mean(dim=-1, keepdim=True)
        std = rewards.std(dim=-1, keepdim=True, unbiased=False)
        advantages = (rewards - mean) / (std + 1e-4)
        return advantages.clamp(-adv_clip_max, adv_clip_max)

    def flow_grpo_loss(
        self,
        latents: torch.Tensor,
        next_latents: torch.Tensor,
        timesteps: torch.Tensor,
        old_log_probs: torch.Tensor,
        advantages: torch.Tensor,
        *,
        condition: torch.Tensor,
        clip_range: float,
        noise_level: float,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Upstream Flow-GRPO clipped policy loss for one Flow timestep."""
        B, N = old_log_probs.shape
        if condition.shape[0] != B:
            raise ValueError(
                f"condition batch {condition.shape[0]} does not match "
                f"GRPO batch {B}"
            )

        repeated_condition = condition.repeat_interleave(N, dim=0)
        flat_latents = latents.reshape(B * N, *latents.shape[2:])
        flat_next_latents = next_latents.reshape(
            B * N, *next_latents.shape[2:]
        )
        flat_timesteps = timesteps.reshape(B * N)
        velocity = self._velocity(
            flat_latents,
            flat_timesteps,
            repeated_condition,
        )
        _, logp_new, _, _ = flow_sde_step_with_logprob(
            velocity,
            flat_timesteps,
            flat_latents,
            num_steps=self.flow_steps,
            noise_level=noise_level,
            next_sample=flat_next_latents,
        )
        logp_new = logp_new.reshape(B, N)

        log_ratio = logp_new - old_log_probs
        ratio = torch.exp(log_ratio)
        unclipped_loss = -advantages * ratio
        clipped_loss = -advantages * ratio.clamp(
            1.0 - clip_range,
            1.0 + clip_range,
        )
        policy_loss = torch.maximum(unclipped_loss, clipped_loss).mean()

        ratio_stats = ratio.detach()
        log_ratio_stats = log_ratio.detach()
        stats = {
            "actor_loss": float(policy_loss.detach().cpu()),
            "ratio_mean": float(ratio_stats.mean().cpu()),
            "ratio_std": float(ratio_stats.std(unbiased=False).cpu()),
            "ratio_p05": float(torch.quantile(ratio_stats, 0.05).cpu()),
            "ratio_p95": float(torch.quantile(ratio_stats, 0.95).cpu()),
            "ratio_clip_frac": float(
                ((ratio_stats - 1.0).abs() > clip_range).float().mean().cpu()
            ),
            "ratio_clip_low_frac": float(
                (ratio_stats < 1.0 - clip_range).float().mean().cpu()
            ),
            "ratio_clip_high_frac": float(
                (ratio_stats > 1.0 + clip_range).float().mean().cpu()
            ),
            "log_ratio_abs_mean": float(log_ratio_stats.abs().mean().cpu()),
            "approx_kl": float(
                (0.5 * log_ratio_stats.square()).mean().cpu()
            ),
        }
        return policy_loss, stats
