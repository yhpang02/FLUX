import pytest
import torch

from CrowdSim.flow.flow_policy import FlowTrajectoryPolicy
from CrowdSim.flow.local_bev_encoder import LocalBEVEncoder


def _neighbors() -> tuple[torch.Tensor, torch.Tensor]:
    # One pedestrian two metres ahead in a four-metre neighborhood, moving
    # laterally in the positive robot-y direction.
    neighbors = torch.tensor([[[0.5, 0.0, 1.0, 0.0, 0.5], [0, 0, 0, 0, 0]]])
    mask = torch.tensor([[True, False]])
    return neighbors, mask


def test_pedestrian_bev_rasterizes_position_velocity_and_future_motion():
    encoder = LocalBEVEncoder(
        decoder_dim=16, bev_size=32, output_grid=4,
        future_times=(0.5, 1.0, 1.5, 2.0),
        neighbor_radius=4.0, max_linear_velocity=1.0,
    )
    neighbors, mask = _neighbors()
    bev = encoder.dynamic_bev(neighbors, mask)

    assert bev.shape == (1, 7, 32, 32)
    current_peak = torch.nonzero(bev[0, 0] == bev[0, 0].max())[0]
    future_peak = torch.nonzero(bev[0, 4] == bev[0, 4].max())[0]
    assert future_peak[1] > current_peak[1]
    assert bev[0, 2, current_peak[0], current_peak[1]] > 0.0


def test_pedestrian_bev_condition_contract_and_gradients():
    model = FlowTrajectoryPolicy(
        obs_dim=5,
        vector_obs_dim=5,
        use_neighbors=False,
        depth_enabled=True,
        depth_size=224,
        depth_use_vit=False,
        rgb_enabled=True,
        rgb_size=224,
        visual_backbone_type="pedestrian_bev",
        pedestrian_bev_size=16,
        pedestrian_bev_grid=4,
        horizon=4,
        decoder_dim=32,
        decoder_layers=1,
        num_neighbors=2,
    )
    obs = torch.rand(1, 5)
    depth = torch.rand(1, 224, 224)
    rgb = torch.randint(0, 256, (1, 3, 224, 224), dtype=torch.uint8)
    neighbors, mask = _neighbors()
    condition = model._build_cond(
        obs, depth, rgb, neighbors=neighbors, neighbor_mask=mask
    )

    # goal + scene + 4x4 fused local-BEV tokens
    assert condition.shape == (1, 18, 32)
    loss = model.cfm_loss(
        obs, depth, torch.rand(1, 4, 2), rgb=rgb,
        neighbors=neighbors, neighbor_mask=mask,
    )
    loss.backward()
    assert model.local_bev_encoder.geometry_stem[0].weight.grad is not None
    assert all(
        not parameter.requires_grad
        for parameter in model.local_bev_encoder.rgb_encoder.vit.parameters()
    )
    assert model.local_bev_encoder.rgb_encoder.projection.weight.grad is not None
    assert model.local_bev_encoder.dynamic_stem[0].weight.grad is not None


def test_pedestrian_bev_rejects_missing_inputs():
    with pytest.raises(ValueError, match="requires both RGB and depth"):
        FlowTrajectoryPolicy(
            obs_dim=5, vector_obs_dim=5, use_neighbors=False,
            depth_enabled=True, rgb_enabled=False,
            visual_backbone_type="pedestrian_bev",
        )

    model = FlowTrajectoryPolicy(
        obs_dim=5, vector_obs_dim=5, use_neighbors=False,
        depth_enabled=True, rgb_enabled=True,
        visual_backbone_type="pedestrian_bev",
        decoder_dim=32, decoder_layers=1,
    )
    with pytest.raises(ValueError, match="requires neighbors"):
        model._build_cond(torch.rand(1, 5), torch.rand(1, 224, 224))
