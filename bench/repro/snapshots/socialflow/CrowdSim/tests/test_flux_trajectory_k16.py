from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

import CrowdSim.flux.models.categorical_mode_conditioning as conditioning
from CrowdSim.flux.models.categorical_mode_conditioning import (
    attach_mode_embeddings, encode_modes, generate_all_modes_from_inputs,
    load_mode_checkpoint, mode_balanced_sample_weights, predict_mode_velocity,
)
from CrowdSim.flux.models.trajectory_modes_k16 import (
    FEATURE_SIZE, MODE_COUNT, trajectory_cluster_features,
)
from CrowdSim.tools.fit_trajectory_k16 import fit_trajectory_clusters


class _TimeEmbedding(nn.Module):
    def __init__(self, width):
        super().__init__(); self.embedding = nn.Embedding(10, width)
    def forward(self, value):
        return self.embedding(value.long().reshape(-1))


class _Decoder(nn.Module):
    def forward(self, *, tgt, memory, tgt_mask=None):
        return tgt + memory.mean(1, keepdim=True)


class _TinyFlux(nn.Module):
    def __init__(self):
        super().__init__(); self.token_dim = 16; self.predict_size = 24
        self.input_embed = nn.Linear(3, 16); self.time_emb = _TimeEmbedding(16)
        self.cond_pos_embed = nn.Identity(); self.out_pos_embed = nn.Identity()
        self.decoder = _Decoder(); self.layernorm = nn.LayerNorm(16)
        self.action_head = nn.Linear(16, 3); self.point_encoder = nn.Linear(3, 16)
        self.rgbd_encoder = nn.Linear(2, 16); self.critic_head = nn.Linear(16, 1)
        self.tgt_mask = torch.zeros(24, 24); self.cfm_num_steps = 2
    def denormalize_action_tensor(self, value): return value


def test_single_embedding_has_sixteen_distinct_tokens():
    model = _TinyFlux(); attach_mode_embeddings(model)
    tokens = encode_modes(model, torch.arange(MODE_COUNT))
    assert tokens.shape == (MODE_COUNT, 1, model.token_dim)
    assert torch.unique(tokens.squeeze(1), dim=0).shape[0] == MODE_COUNT
    assert not hasattr(model, "direction_embedding")
    assert not hasattr(model, "length_embedding")


def test_mode_token_extends_velocity_condition():
    model = _TinyFlux(); attach_mode_embeddings(model)
    output = predict_mode_velocity(
        model, torch.randn(4, 24, 3), torch.tensor([3]),
        torch.randn(4, 1, 16), encode_modes(model, torch.arange(4)),
        torch.randn(4, 128, 16),
    )
    assert output.shape == (4, 24, 3)


def test_generate_all_modes_requests_every_categorical_mode(monkeypatch):
    model = _TinyFlux(); attach_mode_embeddings(model)
    class _Rgbd(nn.Module):
        def forward(self, images, depths): return torch.zeros(len(images), 8, 16)
    model.rgbd_encoder = _Rgbd(); captured = {}
    def sample(_model, goal, modes, rgbd, *, num_steps):
        captured["modes"] = modes
        return torch.zeros(len(goal), 24, 3)
    monkeypatch.setattr(conditioning, "_sample_mode_actions", sample)
    result = generate_all_modes_from_inputs(
        model, torch.zeros(2, 8, 3, 4, 4), torch.zeros(2, 4, 4, 1),
        torch.zeros(2, 3), candidates_per_mode=1,
    )
    expected = model.mode_embedding(torch.arange(MODE_COUNT)).repeat(2, 1)
    torch.testing.assert_close(captured["modes"].squeeze(1), expected)
    assert result.shape == (2, MODE_COUNT, 1, 24, 3)


def test_balanced_sampler_covers_sixteen_modes():
    modes = torch.arange(MODE_COUNT).repeat_interleave(torch.arange(1, MODE_COUNT + 1))
    weights, counts = mode_balanced_sample_weights(modes, list(range(len(modes))))
    assert counts.tolist() == list(range(1, MODE_COUNT + 1))
    for mode in range(MODE_COUNT):
        assert torch.unique(weights[modes == mode]).numel() == 1


def test_categorical_checkpoint_preserves_trained_mode_weights():
    source = _TinyFlux(); attach_mode_embeddings(source)
    with torch.no_grad():
        source.mode_embedding.weight.fill_(0.25)
        source.mode_projection.weight.fill_(0.50)
        source.mode_projection.bias.fill_(0.75)
    target = _TinyFlux(); attach_mode_embeddings(target)
    report = load_mode_checkpoint(target, source.state_dict())
    assert report["initialized"] == []
    assert report["migrated"] == []
    torch.testing.assert_close(
        target.mode_embedding.weight, source.mode_embedding.weight
    )
    torch.testing.assert_close(
        target.mode_projection.weight, source.mode_projection.weight
    )
    torch.testing.assert_close(
        target.mode_projection.bias, source.mode_projection.bias
    )


def test_direct_trajectory_clustering_returns_k16_contract():
    rng = np.random.default_rng(7)
    actions = rng.normal(size=(160, 24, 3)).astype(np.float32)
    terminal = np.zeros(160, dtype=bool)
    terminal[-8:] = True
    train = np.ones(160, dtype=bool)
    train[-16:-8] = False
    result = fit_trajectory_clusters(actions, terminal, train, seed=42)
    assert result["cluster_id"].shape == (160,)
    assert result["cluster_centers_trajectory"].shape == (16, 24, 2)
    assert result["feature_mean"].shape == (FEATURE_SIZE,)
    np.testing.assert_array_equal(
        result["fit_mask"].numpy(), train & ~terminal
    )
    trajectories = np.cumsum(actions[..., :2] / 4.0, axis=1)
    endpoint_angle = np.arctan2(
        trajectories[terminal, -1, 1], trajectories[terminal, -1, 0]
    )
    centers = result["cluster_centers_trajectory"].numpy()
    center_angle = np.arctan2(centers[:, -1, 1], centers[:, -1, 0])
    cost = np.abs(np.arctan2(
        np.sin(endpoint_angle[:, None] - center_angle[None]),
        np.cos(endpoint_angle[:, None] - center_angle[None]),
    ))
    np.testing.assert_array_equal(
        result["cluster_id"].numpy()[terminal], cost.argmin(1)
    )


def test_cluster_features_emphasize_shape_over_metric_length():
    trajectory = torch.cumsum(torch.randn(3, 24, 2), dim=1)
    original = trajectory_cluster_features(trajectory)
    scaled = trajectory_cluster_features(trajectory * 3.0)
    torch.testing.assert_close(original, scaled, atol=2e-6, rtol=2e-6)
    assert original.shape == (3, FEATURE_SIZE)
