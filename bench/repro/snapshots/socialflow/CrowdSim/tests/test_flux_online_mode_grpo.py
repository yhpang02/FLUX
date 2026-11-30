from __future__ import annotations

import torch
import torch.nn as nn

from CrowdSim.flux.models.mode_conditioning import attach_mode_embeddings
from CrowdSim.flux.training.mode_grpo_sde import (
    configure_mode_grpo_training,
    replay_mode_flux_transition,
    sample_mode_flux_sde_group,
    sample_policy_and_reference_mode_groups,
)
from CrowdSim.flux.training.online_mode_grpo_buffer import OnlineModeGRPORolloutBuffer
from CrowdSim.flux.clients.online_mode_grpo_client import (
    PROJECT_ROOT,
    _candidate_safe_mask,
    _expand_all_mode_conditions,
    _human_clearance_components,
    _select_safe_candidates,
    mode_navigation_rule_reward,
)
from CrowdSim.flux.training.online_mode_grpo_update import build_online_mode_components
from CrowdSim.flux.training.sde_policy import (
    group_relative_advantages,
    truncated_group_relative_advantages,
)
from CrowdSim.flux.models.trajectory_modes import MODE_COUNT


def test_online_mode_client_project_root_is_repository_root():
    assert (PROJECT_ROOT / "CrowdSim/config").is_dir()


class _TimeEmbedding(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.embedding = nn.Embedding(10, width)

    def forward(self, timestep):
        return self.embedding(timestep.long().reshape(-1))


class _Decoder(nn.Module):
    def __init__(self, width: int, layers: int = 3):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(width, width) for _ in range(layers)])

    def forward(self, *, tgt, memory, tgt_mask=None):
        context = memory.mean(dim=1, keepdim=True)
        value = tgt
        for layer in self.layers:
            value = torch.tanh(layer(value + context))
        return value


class _TinyModeFlux(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_dim = 16
        self.predict_size = 6
        self.input_embed = nn.Linear(3, 16)
        self.time_emb = _TimeEmbedding(16)
        self.cond_pos_embed = nn.Identity()
        self.out_pos_embed = nn.Identity()
        self.decoder = _Decoder(16)
        self.layernorm = nn.LayerNorm(16)
        self.action_head = nn.Linear(16, 3)
        self.point_encoder = nn.Linear(3, 16)
        self.rgbd_encoder = nn.Linear(2, 16)
        self.critic_head = nn.Linear(16, 1)
        self.tgt_mask = torch.zeros(self.predict_size, self.predict_size)
        self.noise_scheduler = type(
            "Scheduler", (), {
                "config": type("Config", (), {"num_train_timesteps": 10})()
            }
        )()
        attach_mode_embeddings(self)

    @staticmethod
    def denormalize_action_tensor(actions):
        return actions * 4.0


def _inputs(batch=2):
    return (
        torch.randn(batch, 8, 16),
        torch.randn(batch, 3),
        torch.arange(batch) % MODE_COUNT,
    )


def test_every_observation_expands_to_every_mode():
    rgbd = torch.randn(2, 8, 16)
    goals = torch.randn(2, 3)
    expanded_rgbd, expanded_goals, mode_ids = _expand_all_mode_conditions(
        rgbd, goals
    )
    assert expanded_rgbd.shape == (2 * MODE_COUNT, 8, 16)
    assert expanded_goals.shape == (2 * MODE_COUNT, 3)
    assert mode_ids.tolist() == [list(range(MODE_COUNT))] * 2
    for row in range(2):
        start = row * MODE_COUNT
        torch.testing.assert_close(
            expanded_rgbd[start : start + MODE_COUNT],
            rgbd[row : row + 1].expand(MODE_COUNT, -1, -1),
        )
        torch.testing.assert_close(
            expanded_goals[start : start + MODE_COUNT],
            goals[row : row + 1].expand(MODE_COUNT, -1),
        )


def test_all_mode_expansion_produces_logical_bkg_rollout():
    torch.manual_seed(5)
    model = _TinyModeFlux().eval()
    rgbd, goals, _ = _inputs(batch=2)
    expanded_rgbd, expanded_goals, mode_ids = _expand_all_mode_conditions(
        rgbd, goals
    )
    rollout = sample_mode_flux_sde_group(
        model,
        expanded_rgbd,
        expanded_goals,
        mode_ids.reshape(-1),
        group_size=3,
        flow_steps=2,
        noise_level=0.7,
    )
    actions_bkg = rollout["camera_local_candidate_actions"].reshape(
        2, MODE_COUNT, 3, model.predict_size, 3
    )
    assert actions_bkg.shape == (2, MODE_COUNT, 3, model.predict_size, 3)


def test_human_clearance_rule_uses_geometry_without_preference_filter():
    trajectories = torch.tensor([[[[1.0, 0.0], [2.0, 0.0]],
                                  [[1.0, 4.0], [2.0, 4.0]]]]).numpy()
    reward, clearance = _human_clearance_components(
        {
            "humanoid_xy": torch.tensor([[2.0, 0.0]]).numpy(),
            "humanoid_velocity": torch.zeros(1, 2).numpy(),
        },
        trajectories,
        {"prediction_dt": 1.0, "safety_distance": 3.0, "risk_weight": 1.0},
        torch.device("cpu"),
    )
    torch.testing.assert_close(clearance, torch.tensor([[0.0, 4.0]]))
    torch.testing.assert_close(reward, torch.tensor([[-3.0, 0.0]]))


def test_human_soft_penalty_and_hard_collision_threshold_are_distinct():
    trajectories = torch.tensor([[[[0.6, 0.0]],
                                  [[0.8, 0.0]],
                                  [[3.1, 0.0]]]]).numpy()
    reward, clearance = _human_clearance_components(
        {
            "humanoid_xy": torch.zeros(1, 2).numpy(),
            "humanoid_velocity": torch.zeros(1, 2).numpy(),
        },
        trajectories,
        {"prediction_dt": 1.0, "safety_distance": 3.0, "risk_weight": 1.0},
        torch.device("cpu"),
    )
    safe = _candidate_safe_mask(
        torch.as_tensor(trajectories),
        clearance,
        torch.ones_like(clearance),
        human_collision_distance=0.7,
    )
    torch.testing.assert_close(reward, torch.tensor([[-2.4, -2.2, 0.0]]))
    assert safe.tolist() == [[False, True, True]]


def test_bkg_advantages_are_independent_for_each_observation_mode():
    offsets = torch.arange(2 * MODE_COUNT).reshape(2, MODE_COUNT, 1) * 100.0
    rewards_bkg = offsets + torch.tensor([1.0, 2.0, 3.0])
    flat_rewards = rewards_bkg.flatten(0, 1)
    advantages = truncated_group_relative_advantages(
        flat_rewards,
        torch.zeros_like(flat_rewards, dtype=torch.bool),
        clip_max=5.0,
    ).reshape_as(rewards_bkg)
    expected = torch.tensor([0.0, 0.0, 1.2246])
    for batch_index in range(2):
        for mode_index in range(MODE_COUNT):
            torch.testing.assert_close(
                advantages[batch_index, mode_index], expected, atol=1e-4, rtol=0.0
            )


def test_absolute_collision_mask_and_truncated_advantages():
    trajectories = torch.zeros(1, 4, 2, 3)
    trajectories[0, 3, 0, 0] = torch.nan
    human_clearance = torch.tensor([[0.6, 1.0, 1.0, 1.0]])
    static_clearance = torch.tensor([[1.0, 0.0, 1.0, 1.0]])
    safe = _candidate_safe_mask(
        trajectories,
        human_clearance,
        static_clearance,
        human_collision_distance=0.7,
    )
    assert safe.tolist() == [[False, False, True, False]]
    advantages = truncated_group_relative_advantages(
        torch.tensor([[-10.0, -9.0, -8.0, float("nan")]]),
        ~safe,
        clip_max=5.0,
    )
    torch.testing.assert_close(
        advantages, torch.tensor([[-1.0, -1.0, 1.2246, -1.0]])
    )

    all_colliding = truncated_group_relative_advantages(
        torch.tensor([[-10.0, -9.0, -8.0]]),
        torch.ones(1, 3, dtype=torch.bool),
        clip_max=5.0,
    )
    torch.testing.assert_close(all_colliding, -torch.ones(1, 3))


def test_safe_selection_filters_collisions_and_stops_if_none_are_safe():
    scores = torch.tensor([[10.0, 2.0, 1.0], [3.0, 2.0, 1.0]])
    safe = torch.tensor([[False, True, True], [False, False, False]])
    selected, no_safe = _select_safe_candidates(scores, safe)
    assert selected.tolist() == [1, -1]
    assert no_safe.tolist() == [False, True]


def test_mode_sde_rollout_replays_identical_log_probabilities():
    torch.manual_seed(7)
    model = _TinyModeFlux().eval()
    rgbd, goals, modes = _inputs()
    rollout = sample_mode_flux_sde_group(
        model, rgbd, goals, modes,
        group_size=4, flow_steps=2, noise_level=0.7,
    )
    assert rollout["latents"].shape == (2, 4, 2, 6, 3)
    for step in range(2):
        log_prob, _, _ = replay_mode_flux_transition(
            model,
            rollout["latents"][:, :, step],
            rollout["next_latents"][:, :, step],
            rollout["timesteps"][:, :, step],
            camera_rgbd_embedding=rgbd,
            camera_point_goal=goals,
            trajectory_mode_id=modes,
            flow_steps=2,
            noise_level=0.7,
        )
        torch.testing.assert_close(
            log_prob, rollout["old_log_probs"][:, :, step],
            rtol=1e-5, atol=1e-6,
        )


def test_policy_and_reference_use_same_mode_and_random_draws():
    torch.manual_seed(11)
    policy = _TinyModeFlux().eval()
    reference = _TinyModeFlux().eval()
    reference.load_state_dict(policy.state_dict())
    rgbd, goals, modes = _inputs()
    rollout, reference_actions = sample_policy_and_reference_mode_groups(
        policy, reference, rgbd, goals, modes,
        group_size=3, flow_steps=2, noise_level=0.7,
    )
    torch.testing.assert_close(
        rollout["camera_local_candidate_actions"], reference_actions
    )


def test_mode_condition_changes_rollout_under_same_noise():
    model = _TinyModeFlux().eval()
    rgbd, goals, _ = _inputs(batch=1)
    torch.manual_seed(19)
    left = sample_mode_flux_sde_group(
        model, rgbd, goals, torch.tensor([0]),
        group_size=2, flow_steps=2, noise_level=0.7,
    )["camera_local_candidate_actions"]
    torch.manual_seed(19)
    right = sample_mode_flux_sde_group(
        model, rgbd, goals, torch.tensor([4]),
        group_size=2, flow_steps=2, noise_level=0.7,
    )["camera_local_candidate_actions"]
    assert not torch.allclose(left, right)


def test_mode_grpo_freezes_prior_and_perception():
    model = _TinyModeFlux()
    configure_mode_grpo_training(
        model, decoder_last_n=2, train_mode_embedding=True
    )
    assert not any(p.requires_grad for p in model.rgbd_encoder.parameters())
    assert not any(p.requires_grad for p in model.point_encoder.parameters())
    assert not any(
        p.requires_grad for p in model.observation_mode_classifier.parameters()
    )
    assert all(p.requires_grad for p in model.length_embedding.parameters())
    assert not any(p.requires_grad for p in model.direction_embedding.parameters())
    assert not any(p.requires_grad for p in model.decoder.layers[0].parameters())
    assert all(p.requires_grad for p in model.decoder.layers[-1].parameters())


def test_mode_buffer_preserves_group_mode_and_diagnostics():
    batch, group, steps, horizon = 3, 4, 2, 6
    rollout = {
        "latents": torch.randn(batch, group, steps, horizon, 3),
        "next_latents": torch.randn(batch, group, steps, horizon, 3),
        "timesteps": torch.rand(batch, group, steps),
        "old_log_probs": torch.rand(batch, group, steps),
    }
    zeros = torch.zeros(batch, group)
    buffer = OnlineModeGRPORolloutBuffer(capacity=2)
    added = buffer.add(
        camera_rgbd_embedding=torch.randn(batch, 8, 16),
        camera_point_goal=torch.randn(batch, 3),
        trajectory_mode_id=torch.tensor([0, 2, 4]),
        generated_cluster_id=torch.randint(0, 5, (batch, group)),
        rollout=rollout,
        rewards=torch.randn(batch, group),
        advantages=torch.randn(batch, group),
        human_clearance_m=zeros,
        human_clearance_reward=zeros,
        selected_human_clearance_m=torch.zeros(batch),
        selected_human_safe=torch.ones(batch, dtype=torch.bool),
        static_obstacle_clearance_m=zeros,
        static_obstacle_penalty=zeros,
        goal_reward=zeros,
        goal_progress_m=zeros,
        stop_penalty=zeros,
        smoothness_penalty=zeros,
        shrink_penalty=zeros,
        arc_length_ratio=torch.ones_like(zeros),
        goal_progress_ratio=torch.ones_like(zeros),
        short_mask=zeros.bool(),
        row_mask=torch.tensor([True, False, True]),
    )
    assert added == 2 and buffer.full
    value = buffer.drain()
    assert value.trajectory_mode_id.tolist() == [0, 4]
    assert value.generated_cluster_id.shape == (2, group)
    assert value.latents.shape == (2, group, steps, horizon, 3)


def test_pedestrian_aware_rule_score_is_shared_by_training_and_selection():
    human = torch.tensor([[0.0, -1.0]])
    components = {
        "goal_reward": torch.tensor([[0.0, 1.0]]),
        "stop_penalty": torch.zeros(1, 2),
        "smoothness_penalty": torch.zeros(1, 2),
    }
    score = mode_navigation_rule_reward(
        {
            "human_clearance_weight": 3.0,
            "goal_progress_weight": 0.25,
            "stop_weight": 1.0,
            "smoothness_weight": 0.1,
            "static_obstacle_weight": 1.0,
        },
        human,
        components,
        torch.zeros(1, 2),
    )
    assert score.argmax(dim=1).item() == 0


def test_mode_updater_runs_finite_optimizer_step():
    torch.manual_seed(23)
    policy = _TinyModeFlux().eval()
    config = {"train": {
        "rollout_observations": 2,
        "flow_steps": 2,
        "sde_noise_level": 0.7,
        "inner_epochs": 1,
        "minibatch_size": 2,
        "learning_rate": 1e-5,
        "weight_decay": 0.0,
        "clip_range": 5e-4,
        "kl_beta": 0.01,
        "gradient_clip": 1.0,
        "decoder_last_n": 2,
        "train_mode_embedding": True,
    }}
    reference, buffer, updater = build_online_mode_components(
        policy, config, device=torch.device("cpu")
    )
    assert buffer.capacity == 2 * MODE_COUNT
    rgbd, goals, modes = _inputs()
    rollout, _ = sample_policy_and_reference_mode_groups(
        policy, reference, rgbd, goals, modes,
        group_size=4, flow_steps=2, noise_level=0.7,
    )
    rewards = torch.randn(2, 4)
    advantages = group_relative_advantages(rewards, clip_max=5.0)
    zeros = torch.zeros_like(rewards)
    buffer.add(
        camera_rgbd_embedding=rgbd,
        camera_point_goal=goals,
        trajectory_mode_id=modes,
        generated_cluster_id=modes[:, None].expand(-1, 4),
        rollout={key: value for key, value in rollout.items()
                 if key != "camera_local_candidate_actions"},
        rewards=rewards,
        advantages=advantages,
        human_clearance_m=zeros,
        human_clearance_reward=zeros,
        selected_human_clearance_m=torch.zeros(2),
        selected_human_safe=torch.ones(2, dtype=torch.bool),
        static_obstacle_clearance_m=zeros,
        static_obstacle_penalty=zeros,
        goal_reward=zeros,
        goal_progress_m=zeros,
        stop_penalty=zeros,
        smoothness_penalty=zeros,
        shrink_penalty=zeros,
        arc_length_ratio=torch.ones_like(zeros),
        goal_progress_ratio=torch.ones_like(zeros),
        short_mask=zeros.bool(),
    )
    metrics = updater.update(buffer.drain())
    assert torch.isfinite(torch.tensor(metrics["loss"]))
    assert torch.isfinite(torch.tensor(metrics["gradient_norm"]))
    assert metrics["mode_adherence"] == 1.0
