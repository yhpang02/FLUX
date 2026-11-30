from pathlib import Path

import pytest
import torch
import torch.nn as nn

from CrowdSim.navdp.navdp_policy import CrowdNavDPPolicy, NavDPDenoiser
from CrowdSim.navdp.train_navdp import split_episode_indices


class _TinyRGBDEncoder(nn.Module):
    def __init__(self, tokens: int = 4, width: int = 32) -> None:
        super().__init__()
        self.tokens = tokens
        self.width = width
        self.projection = nn.Linear(1, width)

    def forward(self, rgb: torch.Tensor, depth: torch.Tensor) -> torch.Tensor:
        pooled = depth.float().mean(dim=(-2, -1), keepdim=True).reshape(len(depth), 1)
        return self.projection(pooled).unsqueeze(1).expand(-1, self.tokens, -1)


def _tiny_policy() -> CrowdNavDPPolicy:
    return CrowdNavDPPolicy(
        _TinyRGBDEncoder(), token_dim=32, heads=4, layers=2,
        predict_size=6, rgbd_tokens=4, dropout=0.0,
    )


def _batch(batch_size: int = 2) -> dict[str, torch.Tensor]:
    return {
        "camera_rgb_history": torch.zeros(batch_size, 8, 3, 8, 8, dtype=torch.uint8),
        "camera_depth": torch.full((batch_size, 8, 8), 0.5),
        "camera_point_goal": torch.randn(batch_size, 3),
        "camera_local_actions": torch.randn(batch_size, 6, 3).clamp(-1, 1),
    }


def test_causal_decoder_cannot_see_future_actions():
    torch.manual_seed(3)
    denoiser = NavDPDenoiser(
        token_dim=32, heads=4, layers=2, predict_size=6,
        rgbd_tokens=4, dropout=0.0,
    ).eval()
    action = torch.randn(2, 6, 3)
    changed = action.clone()
    changed[:, 4:] += 100.0
    timestep = torch.tensor([2, 2])
    goal = torch.randn(2, 1, 32)
    rgbd = torch.randn(2, 4, 32)
    original = denoiser.predict_noise(action, timestep, goal, rgbd)
    modified = denoiser.predict_noise(changed, timestep, goal, rgbd)
    torch.testing.assert_close(original[:, :4], modified[:, :4])


def test_diffusion_step_trains_denoiser_but_not_rgbd_encoder():
    torch.manual_seed(4)
    model = _tiny_policy().train()
    assert not model.rgbd_encoder.training
    assert not any(parameter.requires_grad for parameter in model.rgbd_encoder.parameters())
    before = model.action_head.weight.detach().clone()
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=1e-3,
    )
    loss = model.diffusion_loss(_batch())
    assert loss.ndim == 0 and torch.isfinite(loss)
    loss.backward()
    assert model.action_head.weight.grad is not None
    assert all(parameter.grad is None for parameter in model.rgbd_encoder.parameters())
    optimizer.step()
    assert not torch.equal(before, model.action_head.weight)


def test_sampling_returns_candidate_trajectories():
    model = _tiny_policy().eval()
    batch = _batch()
    camera_local_trajectories = model.sample_camera_local_trajectories(
        batch["camera_rgb_history"], batch["camera_depth"],
        batch["camera_point_goal"],
        num_candidates=3,
    )
    assert camera_local_trajectories.shape == (2, 3, 6, 3)
    assert torch.isfinite(camera_local_trajectories).all()


def test_critic_returns_one_finite_score_per_candidate():
    model = _tiny_policy().eval()
    action = torch.randn(6, 6, 3)
    rgbd = torch.randn(6, 4, 32)
    scores = model.predict_critic(action, rgbd)
    assert scores.shape == (6,)
    assert torch.isfinite(scores).all()


def test_checkpoint_loader_is_strict_and_ignores_declared_official_branches(tmp_path: Path):
    model = _tiny_policy()
    state = dict(model.state_dict())
    state["image_encoder.unused"] = torch.ones(1)
    good = tmp_path / "good.ckpt"
    torch.save(state, good)
    report = model.load_pretrained(good)
    assert report["loaded"] == len(model.state_dict())
    assert report["ignored"] == 1

    state.pop("action_head.weight")
    bad = tmp_path / "bad.ckpt"
    torch.save(state, bad)
    with pytest.raises(ValueError, match="missing=.*action_head.weight"):
        model.load_pretrained(bad)


def test_episode_split_has_no_overlap():
    sample_index = torch.tensor(
        [[episode, step] for episode in range(5) for step in range(3)]
    )
    train, validation = split_episode_indices(sample_index, 0.2, seed=42)
    train_episodes = set(sample_index[train, 0].tolist())
    validation_episodes = set(sample_index[validation, 0].tolist())
    assert train_episodes
    assert validation_episodes
    assert train_episodes.isdisjoint(validation_episodes)


@pytest.mark.skipif(
    not Path("CrowdSim/navdp/navdp-cross-modal.ckpt").is_file(),
    reason="official checkpoint was not downloaded",
)
def test_official_checkpoint_has_required_pointgoal_layout():
    """Cheap integrity check without constructing the two full ViTs."""
    state = torch.load(
        "CrowdSim/navdp/navdp-cross-modal.ckpt", map_location="cpu", weights_only=True
    )
    assert state["rgbd_encoder.rgb_model.patch_embed.proj.weight"].shape == (384, 3, 14, 14)
    assert state["point_encoder.weight"].shape == (384, 3)
    assert state["cond_pos_embed.position_embedding.weight"].shape == (132, 384)
    assert state["out_pos_embed.position_embedding.weight"].shape == (24, 384)
    assert state["decoder.layers.15.self_attn.in_proj_weight"].shape == (1152, 384)
    assert state["action_head.weight"].shape == (3, 384)
