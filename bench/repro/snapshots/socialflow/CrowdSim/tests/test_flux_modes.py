from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

import CrowdSim.flux.models.mode_conditioning as mode_conditioning
from CrowdSim.flux.models.mode_conditioning import (
    attach_mode_embeddings,
    encode_modes,
    generate_all_modes_from_inputs,
    load_mode_checkpoint,
    mode_balanced_sample_weights,
    mode_generator_losses,
    mode_prior_loss,
    predict_mode_velocity,
)
from CrowdSim.flux.models.trajectory_modes import (
    DIRECTION_COUNT,
    MODE_COUNT,
    SPEED_COUNT,
    compose_mode_id,
    direction_shape_features,
    split_mode_id,
)
from CrowdSim.flux.train_flux import (
    _grad_scaler,
    _move_targets,
    classification_metrics,
    preview_balanced_mode_counts,
    split_group_indices,
)
from CrowdSim.tools.fit_direction_clusters import fit_clusters
from CrowdSim.tools.visualize_trajectory_clusters import kmeans_direction_rays


def test_grad_scaler_uses_legacy_cuda_amp_fallback(monkeypatch):
    sentinel = object()
    monkeypatch.delattr(torch.amp, "GradScaler", raising=False)
    monkeypatch.setattr(
        torch.cuda.amp, "GradScaler", lambda *, enabled: (sentinel, enabled)
    )
    assert _grad_scaler(torch.device("cpu")) == (sentinel, False)


def test_mode_targets_move_with_actions_for_validation():
    batch = {
        "camera_rgb_history": torch.zeros(2, 8, 3, 4, 4, dtype=torch.uint8),
        "camera_local_actions": torch.zeros(2, 24, 3),
        "trajectory_length_id": torch.tensor([0, 4]),
        "trajectory_direction_id": torch.zeros(2, dtype=torch.long),
        "trajectory_mode_id": torch.tensor([0, 4]),
    }
    moved = _move_targets(batch, torch.device("cpu"))
    assert moved["camera_rgb_history"] is batch["camera_rgb_history"]
    for key in (
        "camera_local_actions", "trajectory_length_id",
        "trajectory_direction_id", "trajectory_mode_id",
    ):
        assert moved[key].device.type == "cpu"


class _TimeEmbedding(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.embedding = nn.Embedding(10, width)

    def forward(self, timestep):
        return self.embedding(timestep.long().reshape(-1))


class _Decoder(nn.Module):
    def forward(self, *, tgt, memory, tgt_mask=None):
        return tgt + memory.mean(dim=1, keepdim=True)


class _TinyFlux(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_dim = 16
        self.predict_size = 24
        self.device = "cpu"
        self.input_embed = nn.Linear(3, 16)
        self.time_emb = _TimeEmbedding(16)
        self.cond_pos_embed = nn.Identity()
        self.out_pos_embed = nn.Identity()
        self.decoder = _Decoder()
        self.layernorm = nn.LayerNorm(16)
        self.action_head = nn.Linear(16, 3)
        self.point_encoder = nn.Linear(3, 16)
        self.rgbd_encoder = nn.Linear(2, 16)
        self.critic_head = nn.Linear(16, 1)
        self.tgt_mask = torch.zeros(24, 24)

    def denormalize_action_tensor(self, actions):
        return actions


def test_direction_and_speed_embeddings_are_factorized():
    model = _TinyFlux()
    attach_mode_embeddings(model)
    modes = torch.arange(MODE_COUNT)
    directions, speeds = split_mode_id(modes)
    mode_tokens, direction_tokens = encode_modes(
        model, speeds, directions
    )
    assert mode_tokens.shape == (MODE_COUNT, 1, model.token_dim)
    assert direction_tokens.shape == (MODE_COUNT, 1, model.token_dim)
    assert torch.unique(mode_tokens.squeeze(1), dim=0).shape[0] == SPEED_COUNT
    assert torch.unique(direction_tokens.squeeze(1), dim=0).shape[0] == DIRECTION_COUNT


def test_generate_all_modes_requests_each_direction_speed_pair(monkeypatch):
    model = _TinyFlux()
    attach_mode_embeddings(model)
    captured = {}

    class _Rgbd(nn.Module):
        def forward(self, images, depths):
            return torch.zeros(len(images), 128, model.token_dim)

    model.rgbd_encoder = _Rgbd()
    model.cfm_num_steps = 5

    def fake_sample(
        _model, goal, mode_tokens, direction_tokens, rgbd, *, num_steps
    ):
        captured["mode_tokens"] = mode_tokens.detach().clone()
        captured["direction_tokens"] = direction_tokens.detach().clone()
        return torch.zeros(len(goal), model.predict_size, 3)

    monkeypatch.setattr(mode_conditioning, "_sample_mode_actions", fake_sample)
    result = generate_all_modes_from_inputs(
        model,
        torch.zeros(2, 8, 3, 4, 4),
        torch.zeros(2, 4, 4, 1),
        torch.zeros(2, 3),
        candidates_per_mode=1,
    )
    directions, speeds = split_mode_id(torch.arange(MODE_COUNT))
    expected = model.length_embedding(speeds).repeat(2, 1)
    torch.testing.assert_close(
        captured["mode_tokens"].squeeze(1), expected
    )
    assert torch.unique(
        captured["direction_tokens"].squeeze(1), dim=0
    ).shape[0] == DIRECTION_COUNT
    assert result.shape == (2, MODE_COUNT, 1, model.predict_size, 3)


def test_direction_features_ignore_trajectory_length_scale():
    trajectory = torch.cumsum(torch.randn(3, 24, 2), dim=1)
    torch.testing.assert_close(
        direction_shape_features(trajectory),
        direction_shape_features(trajectory * 4.5),
        atol=1e-6, rtol=1e-6,
    )


def test_direction_features_ignore_terminal_arrival_time():
    full = torch.zeros(2, 24, 2)
    full[0, :, 0] = torch.linspace(0.1, 2.4, 24)
    full[1, :6, 0] = torch.linspace(0.4, 2.4, 6)
    full[1, 6:, 0] = 2.4
    torch.testing.assert_close(
        direction_shape_features(full[0:1]),
        direction_shape_features(full[1:2]),
    )


def test_joint_mode_mapping_is_reversible():
    modes = torch.arange(MODE_COUNT)
    direction, speed = split_mode_id(modes)
    torch.testing.assert_close(compose_mode_id(direction, speed), modes)
    assert torch.unique(direction).numel() == DIRECTION_COUNT
    assert torch.unique(speed).numel() == SPEED_COUNT


def test_kmeans_direction_rays_use_center_direction_and_speed_horizon():
    artifact = {
        "cluster_centers": torch.tensor([
            [1.0, -2.0], [1.0, -1.0], [1.0, 0.0], [1.0, 1.0], [1.0, 2.0]
        ]),
        "feature_mean": torch.zeros(2),
        "feature_std": torch.ones(2),
    }
    rays = kmeans_direction_rays(artifact)
    assert rays.shape == (MODE_COUNT, 25, 2)
    np.testing.assert_allclose(rays[:, 0], 0.0)
    # The three speed variants of one direction share an angle and end at
    # 1.28m, 2.56m, and 3.84m respectively.
    endpoints = rays[6:9, -1]
    lengths = np.linalg.norm(endpoints, axis=1)
    np.testing.assert_allclose(lengths, [1.28, 2.56, 3.84], atol=1e-6)
    np.testing.assert_allclose(
        endpoints / lengths[:, None], np.repeat([[1.0, 0.0]], 3, axis=0),
        atol=1e-6,
    )


def test_direction_clustering_ignores_per_sample_speed_scale():
    generator = torch.Generator().manual_seed(17)
    actions = torch.randn(30, 24, 3, generator=generator)
    actions[..., 2] = 0.0
    scales = torch.linspace(0.5, 3.0, len(actions))[:, None, None]
    original = fit_clusters(actions.numpy(), seed=42)
    scaled = fit_clusters((actions * scales).numpy(), seed=42)
    torch.testing.assert_close(
        original["direction_cluster_id"], scaled["direction_cluster_id"]
    )


def test_direction_speed_sidecar_uses_nominal_speed_not_terminal_length():
    actions = torch.zeros(30, 24, 3)
    for row in range(30):
        actions[row, :, 0] = 0.02 + row * 0.002
        actions[row, :, 1] = (row % 5 - 2) * 0.002
    speed_ids = np.repeat(np.arange(SPEED_COUNT), 10)
    result = fit_clusters(actions.numpy(), seed=42, speed_ids=speed_ids)
    torch.testing.assert_close(result["speed_id"], torch.from_numpy(speed_ids))
    expected = compose_mode_id(result["direction_id"], result["speed_id"])
    torch.testing.assert_close(result["composite_mode_id"], expected)


def test_mode_embeddings_extend_velocity_condition():
    model = _TinyFlux()
    attach_mode_embeddings(model)
    modes = torch.tensor([0, 1, 3, 4])
    directions, speeds = split_mode_id(modes)
    output = predict_mode_velocity(
        model,
        torch.randn(len(modes), 24, 3),
        torch.tensor([3]),
        torch.randn(len(modes), 1, 16),
        *encode_modes(model, speeds, directions),
        torch.randn(len(modes), 128, 16),
    )
    assert output.shape == (len(modes), 24, 3)
    assert torch.isfinite(output).all()


def test_official_checkpoint_initializes_only_mode_modules():
    model = _TinyFlux()
    attach_mode_embeddings(model)
    prefixes = (
        "length_embedding.", "direction_embedding.",
        "trajectory_mode_projection.", "direction_mode_projection.",
        "speed_mode_projection.", "observation_mode_classifier.",
    )
    state = {
        key: value for key, value in model.state_dict().items()
        if not key.startswith(prefixes)
    }
    report = load_mode_checkpoint(model, state)
    assert set(report["initialized"]) == {
        key for key in model.state_dict() if key.startswith(prefixes)
    }


def test_old_five_mode_checkpoint_migrates_direction_embedding():
    model = _TinyFlux()
    attach_mode_embeddings(model)
    state = dict(model.state_dict())
    old_direction_weights = torch.randn(DIRECTION_COUNT, model.token_dim)
    state["length_embedding.weight"] = old_direction_weights.clone()
    state["direction_embedding.weight"] = torch.randn(1, model.token_dim)
    state["mode_prototypes.weight"] = torch.randn(DIRECTION_COUNT, 128)
    state["observation_mode_classifier.2.weight"] = torch.randn(DIRECTION_COUNT, model.token_dim)
    state["observation_mode_classifier.2.bias"] = torch.randn(DIRECTION_COUNT)
    report = load_mode_checkpoint(model, state)
    torch.testing.assert_close(model.direction_embedding.weight, old_direction_weights)
    assert "five_mode_length_embedding_to_direction_embedding" in report["migrated"]


def test_group_split_keeps_speed_variants_together():
    groups = torch.tensor([[0, 0], [0, 0], [0, 1], [0, 1], [1, 0], [1, 0]])
    sample_index = torch.tensor([[0, i] for i in range(len(groups))])
    train, val = split_group_indices(groups, sample_index, 0.34, 42)
    train_groups = {tuple(value.tolist()) for value in groups[train]}
    val_groups = {tuple(value.tolist()) for value in groups[val]}
    assert train_groups.isdisjoint(val_groups)


def test_balanced_sampler_uses_inverse_joint_mode_frequency():
    modes = torch.tensor([0, 0, 0, 1, 1, 4])
    weights, counts = mode_balanced_sample_weights(modes, list(range(6)))
    assert counts[:5].tolist() == [3, 2, 0, 0, 1]
    assert counts[5:].sum() == 0
    torch.testing.assert_close(
        weights,
        torch.tensor([1/3, 1/3, 1/3, 1/2, 1/2, 1], dtype=torch.double),
    )


def test_balanced_sampler_ignores_terminal_pseudo_mode_counts():
    modes = torch.tensor([0, 0, 1, 14, 14])
    terminal = torch.tensor([False, False, False, True, True])
    weights, counts = mode_balanced_sample_weights(
        modes, list(range(5)), terminal
    )
    assert counts.tolist() == [2, 1] + [0] * 13
    torch.testing.assert_close(weights[terminal], torch.ones(2, dtype=torch.double))
    assert torch.isclose(weights[~terminal].mean(), torch.tensor(1.0, dtype=torch.double))


def test_generator_and_prior_losses_use_separate_heads(monkeypatch):
    model = _TinyFlux()
    attach_mode_embeddings(model)
    model.action_norm_scales = None
    model.noise_scheduler = type(
        "Scheduler", (), {"config": type("Config", (), {
            "num_train_timesteps": 10
        })()}
    )()

    class _Rgbd(nn.Module):
        def forward(self, images, depths):
            return torch.zeros(len(images), 128, model.token_dim)

    class _Fail(nn.Module):
        def forward(self, *args, **kwargs):
            raise AssertionError("unrelated head was called")

    model.rgbd_encoder = _Rgbd()
    monkeypatch.setattr(
        mode_conditioning,
        "prepare_inputs",
        lambda batch, depth: (
            torch.zeros(len(batch["trajectory_mode_id"]), 1),
            torch.zeros(len(batch["trajectory_mode_id"]), 1),
            torch.zeros(len(batch["trajectory_mode_id"]), 3),
        ),
    )
    batch = {
        "camera_local_actions": torch.randn(5, 24, 3),
        "trajectory_length_id": split_mode_id(torch.arange(5))[1],
        "trajectory_direction_id": split_mode_id(torch.arange(5))[0],
        "trajectory_mode_id": torch.arange(5),
    }

    classifier = model.observation_mode_classifier
    model.observation_mode_classifier = _Fail()
    flow, direction_alignment, speed_alignment = mode_generator_losses(
        model, batch, 5.0
    )
    assert flow.ndim == direction_alignment.ndim == speed_alignment.ndim == 0

    model.observation_mode_classifier = classifier
    decoder = model.decoder
    model.decoder = _Fail()
    prior = mode_prior_loss(model, batch, 5.0)
    assert prior.ndim == 0
    model.decoder = decoder


def test_terminal_flow_supervision_expands_to_every_mode(monkeypatch):
    model = _TinyFlux()
    attach_mode_embeddings(model)
    model.action_norm_scales = None
    model.noise_scheduler = type(
        "Scheduler", (), {"config": type("Config", (), {
            "num_train_timesteps": 10
        })()}
    )()

    class _Rgbd(nn.Module):
        def forward(self, images, depths):
            return torch.zeros(len(images), 128, model.token_dim)

    model.rgbd_encoder = _Rgbd()
    monkeypatch.setattr(
        mode_conditioning,
        "prepare_inputs",
        lambda batch, depth: (
            torch.zeros(len(batch["trajectory_mode_id"]), 1),
            torch.zeros(len(batch["trajectory_mode_id"]), 1),
            torch.zeros(len(batch["trajectory_mode_id"]), 3),
        ),
    )
    captured = {}
    original = mode_conditioning.encode_modes

    def capture_modes(_model, speed_ids, direction_ids):
        captured["speed_ids"] = speed_ids.detach().clone()
        captured["direction_ids"] = direction_ids.detach().clone()
        return original(_model, speed_ids, direction_ids)

    monkeypatch.setattr(mode_conditioning, "encode_modes", capture_modes)
    batch = {
        "camera_local_actions": torch.randn(2, 24, 3),
        "trajectory_length_id": torch.tensor([1, 0]),
        "trajectory_direction_id": torch.tensor([0, 1]),
        "trajectory_mode_id": torch.tensor([1, 3]),
        "terminal_mask": torch.tensor([False, True]),
        "terminal_step": torch.tensor([24, 12]),
    }
    mode_generator_losses(model, batch, 5.0)
    expanded = torch.cat((torch.tensor([1, 3]), torch.arange(MODE_COUNT)))
    expected_direction, expected_speed = split_mode_id(expanded)
    torch.testing.assert_close(captured["speed_ids"], expected_speed)
    torch.testing.assert_close(captured["direction_ids"], expected_direction)


def test_terminal_flow_keeps_prefix_mode_specific_and_shares_only_zero_tail(monkeypatch):
    model = _TinyFlux()
    attach_mode_embeddings(model)
    model.action_norm_scales = None
    model.noise_scheduler = type(
        "Scheduler", (), {"config": type("Config", (), {
            "num_train_timesteps": 10
        })()}
    )()

    class _Rgbd(nn.Module):
        def forward(self, images, depths):
            return torch.zeros(len(images), 128, model.token_dim)

    model.rgbd_encoder = _Rgbd()
    monkeypatch.setattr(
        mode_conditioning, "prepare_inputs",
        lambda batch, depth: (
            torch.zeros(len(batch["trajectory_mode_id"]), 1),
            torch.zeros(len(batch["trajectory_mode_id"]), 1),
            torch.zeros(len(batch["trajectory_mode_id"]), 3),
        ),
    )
    monkeypatch.setattr(
        mode_conditioning, "predict_mode_velocity",
        lambda _model, action, *_args: torch.zeros_like(action),
    )
    monkeypatch.setattr(
        mode_conditioning.torch, "randn_like", torch.zeros_like,
    )
    actions = torch.ones(2, 24, 3)
    actions[1, 12:] = 0.0
    batch = {
        "camera_local_actions": actions,
        "trajectory_mode_id": torch.tensor([1, 3]),
        "terminal_mask": torch.tensor([False, True]),
        "terminal_step": torch.tensor([24, 12]),
    }
    flow, _, _ = mode_generator_losses(model, batch, 5.0)
    # One complete regular target plus half of the terminal target, averaged
    # over two source samples.  The shared zero tail contributes zero here.
    torch.testing.assert_close(flow, torch.tensor(0.75))


def test_classification_metrics_report_probability_and_class_metrics():
    logits = torch.eye(MODE_COUNT) * 5.0
    metrics = classification_metrics(logits, torch.arange(MODE_COUNT))
    assert metrics["prior_top1_accuracy"] == 1.0
    assert metrics["prior_top2_accuracy"] == 1.0
    assert metrics["prior_balanced_accuracy"] == 1.0
    assert metrics["prior_macro_f1"] == 1.0
    assert metrics["prior_confusion_matrix"] == torch.eye(
        MODE_COUNT, dtype=torch.long
    ).tolist()
    assert len(metrics["prior_recall_per_mode"]) == MODE_COUNT


def test_balanced_preview_is_near_uniform_while_natural_is_not():
    counts = [500, 400, 300, 250, 200, 160, 130, 100, 80, 65, 50, 40, 30, 25, 20]
    modes = torch.cat([torch.full((count,), mode) for mode, count in enumerate(counts)])
    ids = list(range(len(modes)))
    weights, natural_counts = mode_balanced_sample_weights(modes, ids)
    balanced_counts = preview_balanced_mode_counts(
        weights, modes, seed=42
    )
    assert natural_counts.tolist() == counts
    fractions = balanced_counts.float() / balanced_counts.sum()
    assert bool((fractions - 1.0 / MODE_COUNT).abs().max() < 0.025)
