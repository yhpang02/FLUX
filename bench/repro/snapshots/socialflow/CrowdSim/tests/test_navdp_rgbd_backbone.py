import torch
import torch.nn as nn

from CrowdSim.models.navdp_rgbd_backbone import NavDPRGBDBackbone


class _FakeViT(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(3, 384)

    def get_intermediate_layers(self, images, **_kwargs):
        pooled = images.mean(dim=(-2, -1))
        token = self.proj(pooled).unsqueeze(1).expand(-1, 256, -1)
        return (token,)


def _backbone(image_size=224):
    return NavDPRGBDBackbone(image_size=image_size, vit_factory=_FakeViT)


def test_navdp_shapes_and_full_flux_freeze():
    model = _backbone()
    rgb = torch.randint(0, 256, (2, 8, 3, 32, 32), dtype=torch.uint8)
    depth = torch.rand(2, 224, 224)

    output = model(rgb, depth)
    assert output.shape == (2, 128, 384)
    assert not output.requires_grad
    assert all(not parameter.requires_grad for parameter in model.parameters())

    model.train()
    assert not model.training
    assert not model.rgb_model.training
    assert not model.depth_model.training
    assert not model.former_net.training


def test_navdp_loads_complete_flux_subtree(tmp_path):
    source = _backbone()
    state = {
        f"policy.rgbd_encoder.{key}": value.clone()
        for key, value in source.state_dict().items()
    }
    path = tmp_path / "flux.ckpt"
    torch.save({"state_dict": state}, path)

    target = _backbone()
    report = target.load_flux_checkpoint(path)
    assert report["coverage"] == 1.0
    assert report["rgb_from_checkpoint"] is True


def test_navdp_rejects_checkpoint_without_rgb_backbone(tmp_path):
    source = _backbone()
    state = {
        f"policy.rgbd_encoder.{key}": value.clone()
        for key, value in source.state_dict().items()
        if not key.startswith("rgb_model.")
    }
    path = tmp_path / "missing_rgb.ckpt"
    torch.save({"state_dict": state}, path)

    try:
        _backbone().load_flux_checkpoint(path)
    except ValueError as error:
        assert "rgb_model" in str(error)
    else:
        raise AssertionError("Missing FLUX RGB weights must be rejected")


def test_navdp_uses_flux_bgr_and_metric_depth_conventions():
    model = _backbone(image_size=2)
    rgb = torch.zeros(1, 8, 3, 2, 2)
    rgb[:, :, 0] = 1.0  # CrowdSim red becomes FLUX BGR channel 2.
    prepared_rgb = model._prepare_rgb(rgb)
    expected = (torch.tensor([0.0, 0.0, 1.0]) - torch.tensor([0.485, 0.456, 0.406])) / torch.tensor([0.229, 0.224, 0.225])
    torch.testing.assert_close(prepared_rgb[0, 0, :, 0, 0], expected)

    depth = torch.tensor([[[0.5, 1.0], [0.01, 0.0]]])
    prepared_depth = model._prepare_depth(depth)
    torch.testing.assert_close(
        prepared_depth[0, 0, 0, 0], torch.tensor(2.5)
    )
    assert prepared_depth[0, 0, 0, -1] == 0.0
    assert prepared_depth[0, 0, -1, 0] == 0.0


def test_navdp_history_reset_is_per_robot():
    # History management is independent of heavyweight encoder construction.
    from CrowdSim.flow.flow_policy import FlowTrajectoryPolicy

    policy = object.__new__(FlowTrajectoryPolicy)
    nn.Module.__init__(policy)
    policy._rgb_history_cache = None
    policy._rgb_history_reset_mask = None

    first = torch.zeros(2, 3, 4, 4, dtype=torch.uint8)
    first[1] = 10
    history = policy._append_rgb_history(first)
    assert history.shape == (2, 8, 3, 4, 4)
    assert torch.count_nonzero(history[:, :-1]) == 0
    assert torch.equal(history[:, -1], first)

    policy.reset_rgb_history(torch.tensor([True, False]))
    second = first + 1
    history = policy._append_rgb_history(second)
    assert torch.count_nonzero(history[0, :-1]) == 0
    assert torch.equal(history[1, -2], first[1])
    assert torch.equal(history[:, -1], second)
