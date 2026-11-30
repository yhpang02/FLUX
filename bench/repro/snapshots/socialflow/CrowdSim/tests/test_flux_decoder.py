import torch
import torch.nn as nn

from CrowdSim.flow.flow_policy import FlowTrajectoryPolicy
from CrowdSim.utils.vision import resize_with_letterbox


def _model(**kwargs) -> FlowTrajectoryPolicy:
    return FlowTrajectoryPolicy(
        obs_dim=5,
        vector_obs_dim=5,
        use_neighbors=False,
        depth_enabled=False,
        rgb_enabled=False,
        horizon=4,
        decoder_dim=32,
        decoder_layers=1,
        **kwargs,
    )


def test_flux_decoder_geometry_and_causal_mask():
    model = _model()
    layer = model.decoder.layers[0]

    assert isinstance(model.decoder, nn.TransformerDecoder)
    assert layer.self_attn.num_heads == 8
    assert layer.multihead_attn.num_heads == 8
    assert model.checkpoint_architecture()["decoder_causal"] is True
    torch.testing.assert_close(
        model.causal_mask,
        torch.tensor(
            [
                [False, True, True, True],
                [False, False, True, True],
                [False, False, False, True],
                [False, False, False, False],
            ]
        ),
    )


def test_future_noisy_actions_do_not_change_causal_prefix():
    torch.manual_seed(7)
    model = _model().eval()
    obs = torch.randn(1, 5)
    cond = model._build_cond(obs)
    first = torch.randn(1, 4, 2)
    second = first.clone()
    second[:, 2:] = torch.randn_like(second[:, 2:]) * 20.0

    with torch.no_grad():
        velocity_first = model._velocity(first, 0.5, cond)
        velocity_second = model._velocity(second, 0.5, cond)

    torch.testing.assert_close(
        velocity_first[:, :2], velocity_second[:, :2], atol=1e-5, rtol=1e-5
    )


def test_letterbox_preserves_aspect_ratio_and_zero_pads():
    image = torch.ones(1, 1, 2, 4)
    resized = resize_with_letterbox(image, 4)

    assert resized.shape == (1, 1, 4, 4)
    assert torch.count_nonzero(resized[:, :, 0]) == 0
    assert torch.count_nonzero(resized[:, :, -1]) == 0
    torch.testing.assert_close(resized[:, :, 1:3], torch.ones(1, 1, 2, 4))
