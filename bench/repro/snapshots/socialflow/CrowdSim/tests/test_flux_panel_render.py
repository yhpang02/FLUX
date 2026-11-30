import numpy as np
import torch

from CrowdSim.tools.panel_render import (
    BirdseyeRenderer,
    RenderOpts,
    render_episode_frames,
)


def test_portrait_map_stacks_sensor_tiles_without_blank_column() -> None:
    renderer = BirdseyeRenderer(
        "CrowdSim/maps/World1.png",
        (-10.325, -12.175),
        0.05,
        tile_px=520,
    )
    episode = {
        "obs": torch.zeros(1, 5),
        "neighbors": torch.zeros(1, 4, 5),
        "neighbor_mask": torch.ones(1, 4, dtype=torch.bool),
        "action": torch.zeros(1, 2),
        "rgb": torch.zeros(1, 3, 224, 224, dtype=torch.uint8),
        "depth": torch.zeros(1, 224, 224),
        "world": {
            "robot_xy": np.zeros((1, 2), dtype=np.float32),
            "yaw": np.zeros(1, dtype=np.float32),
            "goal_xy": np.ones((1, 2), dtype=np.float32),
            "hum_xys": np.zeros((1, 1, 2), dtype=np.float32),
            "all_robot_xys": np.zeros((1, 1, 2), dtype=np.float32),
            "all_robot_yaws": np.zeros((1, 1), dtype=np.float32),
            "focal_idx": 0,
        },
    }
    frame = render_episode_frames(
        episode, renderer, RenderOpts(tile_px=520)
    )[0]
    # 10px outer gaps + 520px map + one 520px stacked sensor column.
    assert frame.width == 1070
    assert frame.height == renderer.out_h + 200 + 3 * 10 + 16
