import pytest
import torch
import torch.nn as nn

from CrowdSim.flow.flow_policy import FlowTrajectoryPolicy


def _model() -> FlowTrajectoryPolicy:
    return FlowTrajectoryPolicy(
        obs_dim=8,
        vector_obs_dim=8,
        use_neighbors=False,
        depth_enabled=True,
        depth_size=224,
        depth_use_vit=False,
        rgb_enabled=True,
        rgb_size=32,
        rgb_use_vit=False,
        horizon=4,
        decoder_dim=32,
        decoder_layers=1,
    )


def test_uint8_and_normalized_float_rgb_are_identical():
    model = _model().eval()
    rgb_uint8 = torch.randint(0, 256, (2, 3, 32, 32), dtype=torch.uint8)

    with torch.no_grad():
        from_uint8 = model._rgb_tokens(rgb_uint8)
        from_float = model._rgb_tokens(rgb_uint8.float() / 255.0)

    torch.testing.assert_close(from_uint8, from_float)


def test_visual_input_contract_rejects_wrong_ranges():
    model = _model()
    with pytest.raises(ValueError, match="RGB input must be in"):
        model._rgb_tokens(torch.full((1, 3, 32, 32), 255.0))
    with pytest.raises(ValueError, match="depth input must be normalized"):
        model._depth_tokens(torch.full((1, 224, 224), 2.0))


def test_depth_and_rgb_remain_spatial_and_receive_gradients():
    model = _model()
    obs = torch.rand(2, 8)
    depth = torch.rand(2, 224, 224)
    rgb = torch.randint(0, 256, (2, 3, 32, 32), dtype=torch.uint8)
    target = torch.rand(2, 4, 2)

    # goal + scene + 4x4 depth + 4x4 RGB tokens
    condition = model._build_cond(obs, depth, rgb)
    assert condition.shape == (2, 34, 32)

    # Validation reuses the already encoded condition instead of running both
    # visual encoders again for loss and sampling.
    loss = model.cfm_loss(obs, depth, target, condition=condition)
    loss.backward()

    assert model.depth_encoder.cnn[0].weight.grad is not None
    assert model.rgb_encoder.cnn[0].weight.grad is not None
    assert model.depth_token_proj.weight.grad is not None
    assert model.rgb_token_proj.weight.grad is not None

    samples = model.sample(
        obs, n_samples=2, condition=condition.detach()
    )
    assert samples.shape == (2, 2, 4, 2)


def test_vit_patch_grid_is_spatially_compressed_not_globally_pooled():
    tokens = torch.rand(2, 16 * 16, 17)
    pooled = FlowTrajectoryPolicy._pool_spatial_tokens(tokens, target_grid=8)
    assert pooled.shape == (2, 8 * 8, 17)


def test_navdp_backend_uses_the_same_condition_contract():
    class DummyNavDP(nn.Module):
        def forward(self, rgb_history, depth):
            assert rgb_history.shape[1] == 8
            return depth.new_zeros((depth.shape[0], 6, 32))

    model = _model()
    # Isolate condition routing here; the real NavDP backbone tensor contract
    # is covered separately by test_navdp_rgbd_backbone.py.
    model.visual_backbone_type = "navdp"
    model.rgbd_encoder = DummyNavDP()
    model.navdp_to_cfm = nn.Identity()
    condition = model._build_cond(
        torch.rand(2, 8),
        torch.rand(2, 224, 224),
        torch.randint(0, 256, (2, 8, 3, 32, 32), dtype=torch.uint8),
    )
    assert condition.shape == (2, 8, 32)  # goal + scene + six method tokens
