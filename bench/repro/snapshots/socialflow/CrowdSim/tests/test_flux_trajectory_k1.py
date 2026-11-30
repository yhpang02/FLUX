import torch

from CrowdSim.flux.models.single_mode_conditioning import (
    mode_balanced_sample_weights,
)
from CrowdSim.flux.models.trajectory_modes_k1 import (
    MODE_COUNT,
    MODE_NAMES,
    MODE_SCHEMA,
)


def test_k1_schema_has_exactly_one_unconditional_mode() -> None:
    assert MODE_COUNT == 1
    assert MODE_NAMES == ("unimodal",)
    assert MODE_SCHEMA == "trajectory_unimodal_v1"


def test_k1_sampler_keeps_the_natural_sample_distribution() -> None:
    modes = torch.zeros(4, dtype=torch.long)
    weights, counts = mode_balanced_sample_weights(modes, [0, 1, 2, 3])
    assert counts.tolist() == [4]
    assert torch.equal(weights, torch.full((4,), 0.25, dtype=torch.double))
