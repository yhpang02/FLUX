import time
import sys

import numpy as np
import torch

class _Controller:
    def __call__(self, _position, _yaw, *, device):
        return torch.ones(2, 2, device=device)


def test_mpc_masks_plan_from_reset_robot_episode() -> None:
    original_argv = sys.argv
    sys.argv = [original_argv[0], "--node", "navigation"]
    try:
        from CrowdSim.flux.run_flux_policy import _AsyncMPCWorker
    finally:
        sys.argv = original_argv
    worker = _AsyncMPCWorker(
        0.01,
        torch.device("cpu"),
        1.0,
        1.0,
        1000.0,
        1000.0,
    )
    try:
        worker.update_state(
            5,
            1,
            np.array([3, 8], dtype=np.int64),
            np.zeros((2, 2)),
            np.zeros(2),
        )
        worker.update_plan({
            "episode_generation": 1,
            "episode_id": np.array([3, 7], dtype=np.int64),
            "planning_id": 2,
            "controller_type": "official_navdp",
            "controller": _Controller(),
            "world_camera_trajectories": np.zeros((2, 1, 2, 2)),
            "selected_indices": np.zeros(2, dtype=np.int64),
        })
        result = None
        deadline = time.monotonic() + 1.0
        while result is None and time.monotonic() < deadline:
            result = worker.pop_result()
            time.sleep(0.005)
        assert result is not None and "error" not in result
        assert np.linalg.norm(result["action"][0]) > 0.0
        np.testing.assert_array_equal(result["action"][1], np.zeros(2))
        assert np.isnan(result["world_camera_trajectories"][1]).all()
        assert result["selected_indices"][1] == -1
    finally:
        worker.close()
