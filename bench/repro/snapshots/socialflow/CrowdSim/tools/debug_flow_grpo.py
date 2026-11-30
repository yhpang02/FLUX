"""Offline consistency checks for the navigation Flow-GRPO implementation.

This script does not launch Isaac Sim and does not need a trained checkpoint.
It uses a small deterministic Flow model to validate the algorithmic plumbing
shared by real training:

1. Navigation-time SDE mean/log-prob against the upstream Flow-GRPO equation.
2. Exact old-log-prob replay for every transition in a complete SDE chain.
3. Per-state group advantage normalization.
4. Full K-step storage and condition sharing across N candidates.
5. (T, B) flattening/minibatch bookkeeping with all N/K axes preserved.
6. Pre-update ratio=1, KL=0, and clip-fraction=0.

Run:
    python CrowdSim/tools/debug_flow_grpo.py
    python CrowdSim/tools/debug_flow_grpo.py --device cuda
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
from typing import Callable

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

from CrowdSim.flow.sde_policy import (
    SDEFlowPolicy,
    flatten_grpo_rollout,
    flow_sde_step_with_logprob,
)


class DebugFailure(AssertionError):
    """A failed Flow-GRPO invariant with a user-facing explanation."""


class CheckRunner:
    def __init__(self) -> None:
        self.passed = 0
        self.failures: list[tuple[str, str]] = []

    def run(self, name: str, check: Callable[[], None]) -> None:
        try:
            check()
        except Exception as exc:  # report all independent checks in one run
            self.failures.append((name, f"{type(exc).__name__}: {exc}"))
            print(f"[FAIL] {name}\n       {type(exc).__name__}: {exc}")
        else:
            self.passed += 1
            print(f"[PASS] {name}")

    def finish(self) -> None:
        total = self.passed + len(self.failures)
        print(f"\n[FlowGRPO debug] {self.passed}/{total} checks passed.")
        if self.failures:
            print("[FlowGRPO debug] Failed invariants:")
            for name, detail in self.failures:
                print(f"  - {name}: {detail}")
            raise SystemExit(1)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise DebugFailure(message)


def max_abs_error(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return float((actual.detach() - expected.detach()).abs().max().cpu())


def require_close(
    name: str,
    actual: torch.Tensor,
    expected: torch.Tensor,
    *,
    atol: float,
    rtol: float,
) -> None:
    try:
        torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
    except AssertionError as exc:
        raise DebugFailure(
            f"{name} mismatch; max_abs_error={max_abs_error(actual, expected):.3e}"
        ) from exc


def upstream_reference_with_navigation_mapping(
    navigation_velocity: torch.Tensor,
    navigation_time: torch.Tensor,
    sample: torch.Tensor,
    next_sample: torch.Tensor,
    *,
    num_steps: int,
    noise_level: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Literal upstream equation after sigma=1-tau and output=-velocity."""
    batch_size = sample.shape[0]
    expand_shape = (batch_size,) + (1,) * (sample.ndim - 1)
    sigma = (1.0 - navigation_time).reshape(expand_shape)
    sigma_next = (sigma - 1.0 / float(num_steps)).clamp_min(0.0)
    delta_sigma = sigma_next - sigma
    sigma_max = sample.new_tensor(1.0 - 1.0 / float(num_steps))
    denominator_sigma = torch.where(
        torch.isclose(sigma, torch.ones_like(sigma)),
        sigma_max,
        sigma,
    )
    std_dev_t = (
        sigma / (1.0 - denominator_sigma).clamp_min(1e-12)
    ).sqrt() * float(noise_level)

    upstream_model_output = -navigation_velocity
    transition_mean = (
        sample
        * (1.0 + std_dev_t.square() / (2.0 * sigma) * delta_sigma)
        + upstream_model_output
        * (
            1.0
            + std_dev_t.square() * (1.0 - sigma) / (2.0 * sigma)
        )
        * delta_sigma
    )
    transition_std = std_dev_t * (-delta_sigma).sqrt()
    element_log_prob = (
        -((next_sample - transition_mean) ** 2)
        / (2.0 * transition_std.square())
        - torch.log(transition_std)
        - 0.5 * math.log(2.0 * math.pi)
    )
    log_prob = element_log_prob.mean(
        dim=tuple(range(1, element_log_prob.ndim))
    )
    return transition_mean, std_dev_t, log_prob


def check_upstream_equation(device: torch.device, atol: float, rtol: float) -> None:
    generator = torch.Generator(device=device).manual_seed(101)
    sample = torch.randn(3, 4, 2, generator=generator, device=device)
    velocity = torch.randn(3, 4, 2, generator=generator, device=device)
    next_sample = torch.randn(3, 4, 2, generator=generator, device=device)
    tau = torch.tensor([0.0, 0.2, 0.6], device=device)

    _, actual_logp, actual_mean, actual_std = flow_sde_step_with_logprob(
        velocity,
        tau,
        sample,
        num_steps=5,
        noise_level=0.7,
        next_sample=next_sample,
    )
    expected_mean, expected_std, expected_logp = (
        upstream_reference_with_navigation_mapping(
            velocity,
            tau,
            sample,
            next_sample,
            num_steps=5,
            noise_level=0.7,
        )
    )
    require_close(
        "SDE transition mean", actual_mean, expected_mean, atol=atol, rtol=rtol
    )
    require_close(
        "SDE noise scale", actual_std, expected_std, atol=atol, rtol=rtol
    )
    require_close(
        "SDE log probability", actual_logp, expected_logp, atol=atol, rtol=rtol
    )
    print(
        "       errors: "
        f"mean={max_abs_error(actual_mean, expected_mean):.3e}, "
        f"std={max_abs_error(actual_std, expected_std):.3e}, "
        f"logp={max_abs_error(actual_logp, expected_logp):.3e}"
    )


def check_time_direction(device: torch.device) -> None:
    K = 5
    tau = torch.arange(K, device=device, dtype=torch.float32) / K
    sigma = 1.0 - tau
    sigma_next = (sigma - 1.0 / K).clamp_min(0.0)
    require(float(tau[0]) == 0.0, "navigation flow must start at tau=0")
    require(float(sigma[0]) == 1.0, "upstream sigma must start at 1")
    require(
        bool(torch.all(sigma_next < sigma)),
        "mapped upstream sigma must decrease at every Flow step",
    )
    require(
        abs(float(sigma_next[-1])) < 1e-7,
        "the final SDE transition must arrive at sigma=0",
    )


def check_group_advantages(device: torch.device, atol: float) -> None:
    base = torch.tensor([-4.0, -1.0, 2.0, 7.0], device=device)
    rewards = torch.stack((base, base + 100.0, base * 3.0 - 11.0))
    actual = SDEFlowPolicy.group_advantages(rewards, adv_clip_max=5.0)
    expected = (
        rewards - rewards.mean(dim=-1, keepdim=True)
    ) / (rewards.std(dim=-1, keepdim=True, unbiased=False) + 1e-4)
    expected = expected.clamp(-5.0, 5.0)
    require_close(
        "per-state group advantages",
        actual,
        expected,
        atol=atol,
        rtol=1e-6,
    )
    require(
        float(actual.mean(dim=-1).abs().max()) < 1e-6,
        "each state group must have zero-mean advantages",
    )
    global_advantage = (
        rewards - rewards.mean()
    ) / (rewards.std(unbiased=False) + 1e-4)
    require(
        not torch.allclose(actual, global_advantage),
        "advantages accidentally match global rather than per-state normalization",
    )
    print(
        "       group stats: "
        f"max_abs_mean={float(actual.mean(dim=-1).abs().max()):.3e}, "
        f"std={actual.std(dim=-1, unbiased=False).detach().cpu().tolist()}"
    )


def build_debug_flow(device: torch.device) -> SDEFlowPolicy:
    flow = SDEFlowPolicy(
        obs_dim=5,
        vector_obs_dim=5,
        depth_enabled=False,
        rgb_enabled=False,
        horizon=4,
        flow_steps=5,
        decoder_dim=32,
        decoder_layers=2,
        num_neighbors=2,
        neighbor_dim=5,
    ).to(device)
    flow.eval()
    return flow


def sample_debug_group(
    flow: SDEFlowPolicy,
    device: torch.device,
    *,
    B: int = 3,
    N: int = 4,
) -> tuple[dict[str, torch.Tensor], list[torch.Tensor]]:
    obs = torch.randn(B, 5, device=device)
    neighbors = torch.randn(B, flow.num_neighbors, flow.neighbor_dim, device=device)
    neighbor_mask = torch.tensor(
        [[True, True], [True, False], [False, False]],
        device=device,
    )[:B]

    captured_conditions: list[torch.Tensor] = []

    def capture_condition(_module, inputs, kwargs) -> None:
        condition = kwargs.get("memory")
        if condition is None:
            if len(inputs) < 2:
                raise RuntimeError("Transformer decoder hook did not receive memory")
            condition = inputs[1]
        # FlowTrajectoryPolicy prepends the per-step time token immediately
        # before calling the decoder.  The stored rollout condition excludes it.
        captured_conditions.append(condition[:, 1:].detach().clone())

    handle = flow.decoder.register_forward_pre_hook(
        capture_condition, with_kwargs=True
    )
    try:
        with torch.no_grad():
            group = flow.sample_group(
                obs,
                n_group=N,
                noise_level=0.7,
                neighbors=neighbors,
                neighbor_mask=neighbor_mask,
            )
    finally:
        handle.remove()
    return group, captured_conditions


def check_complete_chain_and_condition(
    device: torch.device,
    atol: float,
    rtol: float,
) -> None:
    torch.manual_seed(202)
    flow = build_debug_flow(device)
    group, captured_conditions = sample_debug_group(flow, device)
    B, N, K, H, A = group["latents"].shape

    require(K == flow.flow_steps, f"stored K={K}, expected {flow.flow_steps}")
    require(H == flow.horizon, f"stored H={H}, expected {flow.horizon}")
    require(A == 2, f"stored action dimension={A}, expected 2")
    require(
        group["next_latents"].shape == group["latents"].shape,
        "next_latents shape does not match latents",
    )
    require(
        group["log_probs"].shape == (B, N, K),
        "old_log_probs does not store every (B,N,K) transition",
    )
    require(
        group["timesteps"].shape == (B, N, K),
        "timesteps does not store every (B,N,K) transition",
    )

    require_close(
        "SDE chain continuity",
        group["next_latents"][:, :, :-1],
        group["latents"][:, :, 1:],
        atol=atol,
        rtol=rtol,
    )
    expected_t = (
        torch.arange(K, device=device, dtype=group["timesteps"].dtype) / K
    ).view(1, 1, K).expand(B, N, K)
    require_close(
        "stored Flow timesteps",
        group["timesteps"],
        expected_t,
        atol=atol,
        rtol=rtol,
    )

    expected_condition = group["condition"].repeat_interleave(N, dim=0)
    placeholder_time = torch.zeros_like(expected_condition[:, :1])
    expected_memory = torch.cat((placeholder_time, expected_condition), dim=1)
    expected_memory = expected_memory + flow.cond_pos_embed(expected_memory)
    expected_condition = expected_memory[:, 1:]
    require(
        len(captured_conditions) == K,
        f"decoder ran {len(captured_conditions)} times, expected K={K}",
    )
    for k, condition_k in enumerate(captured_conditions):
        require_close(
            f"shared condition at Flow step {k}",
            condition_k,
            expected_condition,
            atol=atol,
            rtol=rtol,
        )
    print(
        "       shapes: "
        f"condition={tuple(group['condition'].shape)}, "
        f"latents={tuple(group['latents'].shape)}, "
        f"log_probs={tuple(group['log_probs'].shape)}"
    )


def check_old_logp_replay_and_preupdate_ratio(
    device: torch.device,
    atol: float,
    rtol: float,
) -> None:
    torch.manual_seed(303)
    flow = build_debug_flow(device)
    groups = [sample_debug_group(flow, device)[0] for _ in range(2)]
    condition_all = torch.stack([group["condition"] for group in groups])
    latent_all = torch.stack([group["latents"] for group in groups])
    next_latent_all = torch.stack(
        [group["next_latents"] for group in groups]
    )
    timestep_all = torch.stack([group["timesteps"] for group in groups])
    logp_all = torch.stack([group["log_probs"] for group in groups])
    T, B, N, K = logp_all.shape
    H, A = latent_all.shape[-2:]
    rewards = (
        torch.arange(N, device=device, dtype=torch.float32)
        .view(1, 1, N)
        .expand(T, B, N)
        + torch.arange(T * B, device=device).reshape(T, B, 1) * 10.0
    )
    advantages = flow.group_advantages(rewards, adv_clip_max=5.0)
    flat = flatten_grpo_rollout(
        condition_all,
        latent_all,
        next_latent_all,
        timestep_all,
        logp_all,
        advantages,
    )
    permutation = torch.randperm(T * B, device=device)

    maximum_logp_error = 0.0
    maximum_ratio_error = 0.0
    maximum_ratio_std = 0.0
    maximum_kl = 0.0
    maximum_clip_fraction = 0.0
    for start in range(0, T * B, 2):
        indices = permutation[start : start + 2]
        condition = flat["condition"][indices]
        latents = flat["latents"][indices]
        next_latents = flat["next_latents"][indices]
        timesteps = flat["timesteps"][indices]
        old_log_probs = flat["old_log_probs"][indices]
        advantage_mb = flat["advantages"][indices]
        mb_size = len(indices)
        repeated_condition = condition.repeat_interleave(N, dim=0)

        for k in range(K):
            x_k = latents[:, :, k].reshape(mb_size * N, H, A)
            x_next = next_latents[:, :, k].reshape(mb_size * N, H, A)
            tau_k = timesteps[:, :, k].reshape(mb_size * N)
            with torch.no_grad():
                velocity = flow._velocity(x_k, tau_k, repeated_condition)
                _, replay_logp, _, _ = flow_sde_step_with_logprob(
                    velocity,
                    tau_k,
                    x_k,
                    num_steps=K,
                    noise_level=0.7,
                    next_sample=x_next,
                )
            old_logp = old_log_probs[:, :, k].reshape(mb_size * N)
            maximum_logp_error = max(
                maximum_logp_error,
                max_abs_error(replay_logp, old_logp),
            )
            loss, stats = flow.flow_grpo_loss(
                latents[:, :, k],
                next_latents[:, :, k],
                timesteps[:, :, k],
                old_log_probs[:, :, k],
                advantage_mb,
                condition=condition,
                clip_range=1e-4,
                noise_level=0.7,
            )
            require(
                bool(torch.isfinite(loss)),
                f"non-finite loss at minibatch {start // 2}, Flow step {k}",
            )
            require(
                abs(stats["ratio_mean"] - 1.0) <= atol,
                "pre-update ratio_mean="
                f"{stats['ratio_mean']:.9f} at minibatch {start // 2}, "
                f"Flow step {k}",
            )
            require(
                stats["ratio_std"] <= atol,
                "pre-update ratio_std="
                f"{stats['ratio_std']:.3e} at minibatch {start // 2}, "
                f"Flow step {k}",
            )
            require(
                stats["approx_kl"] <= atol * atol,
                f"pre-update KL={stats['approx_kl']:.3e} at "
                f"minibatch {start // 2}, Flow step {k}",
            )
            require(
                stats["ratio_clip_frac"] == 0.0,
                f"pre-update clip_frac={stats['ratio_clip_frac']} at "
                f"minibatch {start // 2}, Flow step {k}",
            )
            maximum_ratio_error = max(
                maximum_ratio_error, abs(stats["ratio_mean"] - 1.0)
            )
            maximum_ratio_std = max(maximum_ratio_std, stats["ratio_std"])
            maximum_kl = max(maximum_kl, stats["approx_kl"])
            maximum_clip_fraction = max(
                maximum_clip_fraction, stats["ratio_clip_frac"]
            )

    require(
        maximum_logp_error <= atol,
        "old log probability is not exactly replayable after stack/reshape; "
        f"max_abs_error={maximum_logp_error:.3e}",
    )
    print(
        "       pre-update: "
        f"max_logp_error={maximum_logp_error:.3e}, "
        f"max_ratio_error={maximum_ratio_error:.3e}, "
        f"max_ratio_std={maximum_ratio_std:.3e}, "
        f"max_kl={maximum_kl:.3e}, "
        f"max_clip_frac={maximum_clip_fraction:.3e}"
    )


def check_flatten_and_minibatch_bookkeeping(device: torch.device) -> None:
    T, B, N, K, H, A, C, D = 3, 2, 4, 5, 3, 2, 2, 8
    state_ids = torch.arange(T * B, device=device).reshape(T, B)
    candidate = torch.arange(N, device=device)
    flow_step = torch.arange(K, device=device)
    horizon_step = torch.arange(H, device=device)
    action_dim = torch.arange(A, device=device)

    condition = state_ids[:, :, None, None].expand(T, B, C, D).float()
    timesteps = (
        state_ids[:, :, None, None] * 100
        + candidate[None, None, :, None] * 10
        + flow_step[None, None, None, :]
    ).float()
    old_log_probs = timesteps + 0.25
    advantages = (
        state_ids[:, :, None] * 100 + candidate[None, None, :]
    ).float()
    latents = (
        state_ids[:, :, None, None, None, None] * 100_000
        + candidate[None, None, :, None, None, None] * 10_000
        + flow_step[None, None, None, :, None, None] * 1_000
        + horizon_step[None, None, None, None, :, None] * 10
        + action_dim[None, None, None, None, None, :]
    ).float()
    next_latents = latents + 0.5

    flat = flatten_grpo_rollout(
        condition,
        latents,
        next_latents,
        timesteps,
        old_log_probs,
        advantages,
    )
    permutation = torch.tensor([4, 1, 5, 0, 3, 2], device=device)
    minibatch_size = 2

    for start in range(0, T * B, minibatch_size):
        indices = permutation[start : start + minibatch_size]
        minibatch = {key: value[indices] for key, value in flat.items()}
        for row, flat_state_id in enumerate(indices.tolist()):
            sid = float(flat_state_id)
            require(
                float(minibatch["condition"][row, 0, 0]) == sid,
                "condition moved to the wrong (T,B) state",
            )
            for n in range(N):
                require(
                    float(minibatch["advantages"][row, n]) == sid * 100 + n,
                    "advantage moved to a different state/candidate",
                )
                for k in range(K):
                    expected_tag = sid * 100 + n * 10 + k
                    require(
                        float(minibatch["timesteps"][row, n, k])
                        == expected_tag,
                        "timestep moved to a different state/candidate/Flow step",
                    )
                    require(
                        float(minibatch["old_log_probs"][row, n, k])
                        == expected_tag + 0.25,
                        "old_logp no longer matches its timestep",
                    )
                    expected_latent = sid * 100_000 + n * 10_000 + k * 1_000
                    require(
                        float(minibatch["latents"][row, n, k, 0, 0])
                        == expected_latent,
                        "x_k moved to a different state/candidate/Flow step",
                    )
                    require(
                        float(minibatch["next_latents"][row, n, k, 0, 0])
                        == expected_latent + 0.5,
                        "x_{k+1} no longer matches x_k",
                    )
    print(
        "       flattened shapes: "
        + ", ".join(f"{key}={tuple(value.shape)}" for key, value in flat.items())
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run offline Flow-GRPO formula and buffer invariants."
    )
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--atol", type=float, default=1e-6)
    parser.add_argument("--rtol", type=float, default=1e-6)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda requested, but CUDA is unavailable")
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    print(
        "[FlowGRPO debug] "
        f"device={device}, seed={args.seed}, atol={args.atol:g}, rtol={args.rtol:g}"
    )
    runner = CheckRunner()
    runner.run(
        "SDE mean/std/log-prob match upstream equation",
        lambda: check_upstream_equation(device, args.atol, args.rtol),
    )
    runner.run(
        "navigation tau=0->1 maps to upstream sigma=1->0",
        lambda: check_time_direction(device),
    )
    runner.run(
        "advantages are normalized only within each state group",
        lambda: check_group_advantages(device, args.atol),
    )
    runner.run(
        "all K transitions are stored and N candidates share condition",
        lambda: check_complete_chain_and_condition(
            device, args.atol, args.rtol
        ),
    )
    runner.run(
        "old log-probs replay exactly and pre-update ratio is one",
        lambda: check_old_logp_replay_and_preupdate_ratio(
            device, args.atol, args.rtol
        ),
    )
    runner.run(
        "reshape/minibatch preserves state, candidate, and Flow-step identity",
        lambda: check_flatten_and_minibatch_bookkeeping(device),
    )
    runner.finish()


if __name__ == "__main__":
    main()
