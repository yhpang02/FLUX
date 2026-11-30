# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import torch

from CrowdSim.tools.browse_raw_buffer import episode_diagnostics
from CrowdSim.tools.panel_render import RenderOpts, render_episode_frames


def _episode() -> dict:
    steps = 4
    episode = {
        "obs": torch.zeros(steps, 5),
        "action": torch.zeros(steps, 2),
        "neighbors": torch.zeros(steps, 2, 5),
        "neighbor_mask": torch.tensor(
            [[True, False], [True, True], [False, False], [True, False]]
        ),
        "rgb": torch.zeros(steps, 3, 8, 8, dtype=torch.uint8),
        "depth": torch.zeros(steps, 8, 8),
    }
    episode["neighbors"][..., 0] = 0.5
    return episode


def test_episode_diagnostics_reports_sensor_and_neighbor_quality():
    diagnostics = episode_diagnostics(_episode(), neighbor_radius=4.0)
    assert diagnostics.length == 4
    np.testing.assert_allclose(
        diagnostics.minimum_neighbor_distance[[0, 1, 3]], 2.0
    )
    assert np.isnan(diagnostics.minimum_neighbor_distance[2])
    np.testing.assert_allclose(diagnostics.rgb_black_fraction, 1.0)
    np.testing.assert_allclose(diagnostics.depth_zero_fraction, 1.0)
    np.testing.assert_allclose(diagnostics.depth_nonfinite_fraction, 0.0)


def test_panel_renderer_can_render_one_random_access_frame():
    frames = render_episode_frames(
        _episode(), None, RenderOpts(tile_px=320, row2_h=80),
        ep_idx=7, frame_indices=[3],
    )
    assert len(frames) == 1
    assert frames[0].width > 0 and frames[0].height > 0
