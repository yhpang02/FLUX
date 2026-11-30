from __future__ import annotations

import copy
from types import SimpleNamespace

import torch
import torch.nn as nn

from CrowdSim.flux.training.sde_policy import (
    configure_flux_grpo_training,
    flux_grpo_loss,
    freeze_flux_reference,
    group_relative_advantages,
    official_flux_timestep,
    replay_flux_transition,
    sample_flux_sde_group,
)
from CrowdSim.flux.rewards.grpo_reward import FluxCombinedReward
from CrowdSim.flux.rewards.teacher_reward import (
    PedestrianTeacherState,
    script_teacher_scores,
)
from CrowdSim.flux.train_offline_grpo import (
    _checkpoint_payload,
    _train_epoch,
    _wandb_init_kwargs,
    checkpoint_behavior_is_eligible,
    split_observation_ids,
)


class _PositionEmbedding(nn.Module):
    def __init__(self, length: int, width: int) -> None:
        super().__init__()
        self.position_embedding = nn.Embedding(length, width)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        positions = torch.arange(value.shape[1], device=value.device)
        return self.position_embedding(positions).unsqueeze(0).expand(
            len(value), -1, -1
        )


class _TimeEmbedding(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.projection = nn.Linear(1, width)

    def forward(self, timestep: torch.Tensor) -> torch.Tensor:
        return self.projection(timestep.float().reshape(-1, 1) / 9.0)


class _TinyFlux(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.token_dim = 16
        self.predict_size = 4
        self.rgbd_encoder = nn.Linear(1, self.token_dim)
        self.pixel_encoder = nn.Linear(1, self.token_dim)
        self.image_encoder = nn.Linear(1, self.token_dim)
        self.point_encoder = nn.Linear(3, self.token_dim)
        self.input_embed = nn.Linear(3, self.token_dim)
        self.cond_pos_embed = _PositionEmbedding(8, self.token_dim)
        self.out_pos_embed = _PositionEmbedding(self.predict_size, self.token_dim)
        self.time_emb = _TimeEmbedding(self.token_dim)
        layer = nn.TransformerDecoderLayer(
            self.token_dim,
            nhead=4,
            dim_feedforward=32,
            dropout=0.2,
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(layer, num_layers=4)
        self.layernorm = nn.LayerNorm(self.token_dim)
        self.action_head = nn.Linear(self.token_dim, 3)
        self.critic_head = nn.Linear(self.token_dim, 1)
        self.noise_scheduler = SimpleNamespace(
            config=SimpleNamespace(num_train_timesteps=10)
        )

    def predict_velocity(
        self,
        actions: torch.Tensor,
        timestep: torch.Tensor,
        goal_embedding: torch.Tensor,
        rgbd_embedding: torch.Tensor,
    ) -> torch.Tensor:
        time = self.time_emb(timestep).unsqueeze(1).expand(len(actions), -1, -1)
        memory = torch.cat((time, goal_embedding, rgbd_embedding), dim=1)
        memory = memory + self.cond_pos_embed(memory)
        target = self.input_embed(actions)
        target = target + self.out_pos_embed(target)
        hidden = self.decoder(tgt=target, memory=memory)
        return self.action_head(self.layernorm(hidden))

    @staticmethod
    def denormalize_action_tensor(actions: torch.Tensor) -> torch.Tensor:
        return actions


class _TinyReward(nn.Module):
    def score_from_embeddings(
        self,
        _embedding: torch.Tensor,
        goal: torch.Tensor,
        actions: torch.Tensor,
    ) -> torch.Tensor:
        progress = actions[..., 0].mean(dim=-1)
        smoothness = actions.diff(dim=2).square().mean(dim=(-2, -1))
        return progress - 0.1 * smoothness + 0.01 * goal[:, None, 0]


def _inputs() -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(9)
    return torch.randn(2, 5, 16), torch.randn(2, 3)


def test_official_flux_time_mapping_descends_from_noise_to_actions() -> None:
    tau = torch.arange(5, dtype=torch.float32) / 5.0
    actual = official_flux_timestep(tau, num_train_timesteps=10)
    torch.testing.assert_close(actual, torch.tensor([9.0, 7.0, 5.0, 4.0, 2.0]))


def test_sde_group_stores_and_replays_every_flux_transition() -> None:
    torch.manual_seed(10)
    model = _TinyFlux().eval()
    rgbd, goal = _inputs()
    rollout = sample_flux_sde_group(
        model,
        rgbd,
        goal,
        group_size=3,
        flow_steps=5,
        noise_level=0.7,
    )
    assert rollout["camera_local_candidate_actions"].shape == (2, 3, 4, 3)
    assert rollout["latents"].shape == (2, 3, 5, 4, 3)
    assert rollout["old_log_probs"].shape == (2, 3, 5)
    torch.testing.assert_close(
        rollout["next_latents"][:, :, :-1],
        rollout["latents"][:, :, 1:],
        rtol=0.0,
        atol=0.0,
    )
    for step in range(5):
        replayed, _, _ = replay_flux_transition(
            model,
            rollout["latents"][:, :, step],
            rollout["next_latents"][:, :, step],
            rollout["timesteps"][:, :, step],
            camera_rgbd_embedding=rgbd,
            camera_point_goal=goal,
            flow_steps=5,
            noise_level=0.7,
        )
        torch.testing.assert_close(
            replayed,
            rollout["old_log_probs"][:, :, step],
            rtol=0.0,
            atol=5e-7,
        )


def test_grpo_preupdate_ratio_and_reference_kl_are_exact() -> None:
    torch.manual_seed(11)
    model = _TinyFlux()
    reference = copy.deepcopy(model)
    trainable = configure_flux_grpo_training(model, decoder_last_n=2)
    freeze_flux_reference(reference)
    rgbd, goal = _inputs()
    rollout = sample_flux_sde_group(
        model,
        rgbd,
        goal,
        group_size=4,
        flow_steps=3,
        noise_level=0.7,
    )
    rewards = rollout["camera_local_candidate_actions"].mean(dim=(-2, -1))
    advantages = group_relative_advantages(rewards, clip_max=5.0)
    loss, stats = flux_grpo_loss(
        model,
        rollout["latents"][:, :, 1],
        rollout["next_latents"][:, :, 1],
        rollout["timesteps"][:, :, 1],
        rollout["old_log_probs"][:, :, 1],
        advantages,
        camera_rgbd_embedding=rgbd,
        camera_point_goal=goal,
        flow_steps=3,
        noise_level=0.7,
        clip_range=5e-4,
        reference_model=reference,
        kl_beta=0.01,
    )
    assert abs(stats["ratio_mean"] - 1.0) < 5e-7
    assert stats["ratio_std"] < 5e-7
    assert stats["clip_fraction"] == 0.0
    assert stats["reference_kl"] < 1e-10
    loss.backward()
    assert any(parameter.grad is not None for parameter in trainable)
    assert model.decoder.layers[-1].self_attn.in_proj_weight.grad is not None
    assert model.decoder.layers[0].self_attn.in_proj_weight.grad is None


def test_flux_grpo_freeze_boundary_and_group_normalization() -> None:
    model = _TinyFlux()
    configure_flux_grpo_training(model, decoder_last_n=2)
    assert not model.training
    assert not any(parameter.requires_grad for parameter in model.rgbd_encoder.parameters())
    assert not any(parameter.requires_grad for parameter in model.critic_head.parameters())
    assert not any(
        parameter.requires_grad
        for layer in model.decoder.layers[:2]
        for parameter in layer.parameters()
    )
    assert all(
        parameter.requires_grad
        for layer in model.decoder.layers[2:]
        for parameter in layer.parameters()
    )
    rewards = torch.tensor([[1.0, 2.0, 4.0], [8.0, 8.0, 8.0]])
    advantages = group_relative_advantages(rewards, clip_max=5.0)
    assert float(advantages[0].mean().abs()) < 1e-6
    torch.testing.assert_close(advantages[1], torch.zeros(3))


def test_script_teacher_scores_fresh_grpo_candidates() -> None:
    policy = _TinyFlux()
    actions = torch.zeros(1, 2, 4, 3)
    actions[0, 0, :, 0] = 1.0
    actions[0, 1, :, 0] = 1.0
    actions[0, 1, :, 1] = 1.0
    state = PedestrianTeacherState(
        world_camera_position_xy=torch.tensor([[0.25, 0.0]]),
        world_camera_yaw=torch.zeros(1),
        world_robot_xy=torch.zeros(1, 2),
        world_pedestrian_xy=torch.tensor([[[1.0, 0.0]]]),
        world_pedestrian_velocity_xy=torch.zeros(1, 1, 2),
        visible_pedestrian_mask=torch.ones(1, 1, dtype=torch.bool),
        prediction_dt=0.1,
        safety_distance=3.0,
        risk_weight=10.0,
    )
    scores = script_teacher_scores(policy, actions, state)["raw_preference_score"]
    assert scores.shape == (1, 2)
    assert scores[0, 1] > scores[0, 0]


def test_combined_reward_swaps_only_the_preference_source() -> None:
    policy = _TinyFlux()
    actions = torch.zeros(1, 2, 4, 3)
    actions[0, 0, :, 0] = 0.5
    actions[0, 1, :, 0] = 1.0
    goal = torch.tensor([[2.0, 0.0, 0.0]])
    reward_model = _TinyReward()
    teacher_state = PedestrianTeacherState(
        world_camera_position_xy=torch.tensor([[0.25, 0.0]]),
        world_camera_yaw=torch.zeros(1),
        world_robot_xy=torch.zeros(1, 2),
        world_pedestrian_xy=torch.tensor([[[1.0, 0.0]]]),
        world_pedestrian_velocity_xy=torch.zeros(1, 1, 2),
        visible_pedestrian_mask=torch.ones(1, 1, dtype=torch.bool),
        prediction_dt=0.1,
        safety_distance=3.0,
        risk_weight=10.0,
    )
    scorer = FluxCombinedReward(
        source="reward_model", reward_shaping={}, reward_model=reward_model
    )
    shaped = scorer.score(
        policy,
        goal,
        actions,
        teacher_state=teacher_state,
        reward_embedding=torch.zeros(1, 1, 1),
    )
    assert not reward_model.training
    assert shaped["composite_reward"].shape == (1, 2)
    assert shaped["goal_reward"].shape == (1, 2)
    assert shaped["stop_penalty"].shape == (1, 2)
    assert shaped["smoothness_penalty"].shape == (1, 2)
    assert shaped["raw_preference_score"].shape == (1, 2)
    assert shaped["teacher_min_distance_m"].shape == (1, 2)


def test_offline_observation_split_is_disjoint_and_stable() -> None:
    first = split_observation_ids(
        20, validation_ratio=0.2, seed=7, max_observations=12
    )
    second = split_observation_ids(
        20, validation_ratio=0.2, seed=7, max_observations=12
    )
    assert first == second
    train_ids, validation_ids = first
    assert len(train_ids) == 10
    assert len(validation_ids) == 2
    assert not set(train_ids).intersection(validation_ids)


def test_grpo_wandb_resume_metadata_is_checkpointed(tmp_path) -> None:
    config = {
        "generator_checkpoint": "generator.pt",
        "reward_checkpoint": "reward.pt",
        "train": {"decoder_last_n": 2},
    }
    model = _TinyFlux()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    checkpoint = _checkpoint_payload(
        model,
        optimizer,
        epoch=3,
        global_step=17,
        config=config,
        metrics={"selected_reward_mean": 1.0},
        baseline_metrics={"selected_reward_mean": 0.5},
        train_ids=[0, 1],
        validation_ids=[2],
        run_dir=tmp_path,
        wandb_run_id="wandb-run-123",
    )
    assert checkpoint["wandb_run_id"] == "wandb-run-123"

    kwargs = _wandb_init_kwargs(
        {
            "project": "crowdsim-flux-grpo",
            "group": "flux-offline-grpo",
            "tags": ["grpo"],
        },
        config,
        tmp_path,
        checkpoint["wandb_run_id"],
    )
    assert kwargs["id"] == "wandb-run-123"
    assert kwargs["resume"] == "must"
    assert kwargs["project"] == "crowdsim-flux-grpo"
    assert kwargs["group"] == "flux-offline-grpo"

    default_kwargs = _wandb_init_kwargs({}, config, tmp_path, None)
    assert default_kwargs["project"] == "crowdsim-flux-grpo"


def test_grpo_checkpoint_guard_rejects_stopped_policy() -> None:
    baseline = {
        "selected_short_fraction": 0.03,
        "selected_final_displacement_m": 1.6,
        "selected_goal_distance_m": 3.4,
        "candidate_endpoint_spread_m": 0.2,
    }
    stopped = {
        "selected_short_fraction": 0.3,
        "selected_final_displacement_m": 0.7,
        "selected_goal_distance_m": 5.0,
        "candidate_endpoint_spread_m": 0.05,
    }
    guard = {
        "max_short_fraction": 0.08,
        "min_displacement_ratio": 0.8,
        "max_goal_distance_ratio": 1.1,
        "min_endpoint_spread_ratio": 0.8,
    }
    assert not checkpoint_behavior_is_eligible(stopped, baseline, guard)
    assert checkpoint_behavior_is_eligible(baseline, baseline, guard)


def test_complete_offline_grpo_epoch_updates_generator() -> None:
    torch.manual_seed(12)
    policy = _TinyFlux()
    reference = copy.deepcopy(policy)
    freeze_flux_reference(reference)
    trainable = configure_flux_grpo_training(policy, decoder_last_n=2)
    optimizer = torch.optim.AdamW(trainable, lr=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    payload = {"camera_point_goal": torch.randn(3, 3)}
    generator_cache = torch.randn(3, 5, 16)
    reward_cache = torch.randn(3, 5, 16)
    training = {
        "flow_steps": 3,
        "group_size": 4,
        "observation_batch_size": 2,
        "minibatch_size": 2,
        "inner_epochs": 1,
        "sde_noise_level": 0.7,
        "adv_clip_max": 5.0,
        "clip_range": 5e-4,
        "kl_beta": 0.01,
        "gradient_clip": 1.0,
    }
    before = policy.action_head.weight.detach().clone()
    reward_model = _TinyReward()
    combined_reward = FluxCombinedReward(
        source="reward_model", reward_shaping={}, reward_model=reward_model
    )
    metrics, updates = _train_epoch(
        policy,
        reference,
        reward_model,
        combined_reward,
        optimizer,
        scaler,
        payload,
        [0, 1, 2],
        generator_cache=generator_cache,
        reward_cache=reward_cache,
        device=torch.device("cpu"),
        training=training,
        epoch=1,
        seed=42,
        trainable=trainable,
    )
    assert updates == 2
    assert not torch.equal(before, policy.action_head.weight)
    assert all(torch.isfinite(torch.tensor(value)) for value in metrics.values())
