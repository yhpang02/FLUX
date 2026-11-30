import io

import numpy as np
from PIL import Image
import pytest
import torch

from CrowdSim.bev_cfm.navdp_bench_server import decode_batched_depth


def _depth_png(values: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(values.astype(np.uint16)).save(buffer, format="PNG")
    return buffer.getvalue()


def test_decode_batched_depth_matches_crowdsim_contract():
    # Two 2x4 images stacked along height, exactly as NavDP's client sends them.
    metric = np.array(
        [
            [1.0, 2.0, 6.0, 0.05],
            [1.0, 2.0, 3.0, 4.0],
            [5.0, 4.0, 3.0, 2.0],
            [1.0, 0.0, 2.0, 5.0],
        ],
        dtype=np.float32,
    )
    result = decode_batched_depth(
        _depth_png(metric * 10_000),
        batch_size=2,
        image_size=4,
        depth_max_range=5.0,
        device=torch.device("cpu"),
    )
    assert result.shape == (2, 4, 4)
    assert result.dtype == torch.float32
    assert result.min() >= 0 and result.max() <= 1
    # 2x4 input is letterboxed: top and bottom rows are invalid black padding.
    assert torch.count_nonzero(result[:, 0]) == 0
    assert torch.count_nonzero(result[:, -1]) == 0
    # Values beyond max range and below 0.1m remain invalid after resizing.
    assert result[0, 1, 2].item() == pytest.approx(0.0)
    assert result[0, 1, 3].item() == pytest.approx(0.0)


def test_decode_batched_depth_rejects_bad_stack_height():
    with pytest.raises(ValueError, match="incompatible"):
        decode_batched_depth(
            _depth_png(np.ones((5, 4), dtype=np.uint16)),
            batch_size=2,
            image_size=4,
            depth_max_range=5.0,
            device=torch.device("cpu"),
        )
