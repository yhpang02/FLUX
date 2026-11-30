"""Serve unconditional trajectory-K1 FLUX through the NavDP protocol."""
from __future__ import annotations

import sys

from CrowdSim.flux.models import single_mode_conditioning
from CrowdSim.flux.models import trajectory_modes
from CrowdSim.flux.models import trajectory_modes_k1
from CrowdSim.flux.models.trajectory_modes_k1 import (
    MODE_COUNT,
    MODE_NAMES,
    MODE_SCHEMA,
)
from CrowdSim.flux.selection import mode_allocator


def _split_unimodal(mode_id: int) -> tuple[int, int]:
    mode = int(mode_id)
    if mode != 0:
        raise ValueError(f"K1 mode_id must be 0, got {mode}")
    return 0, 0


trajectory_modes.MODE_COUNT = MODE_COUNT
trajectory_modes.MODE_NAMES = MODE_NAMES
trajectory_modes.MODE_SCHEMA = MODE_SCHEMA
trajectory_modes.DIRECTION_COUNT = MODE_COUNT
trajectory_modes.SPEED_COUNT = 1
trajectory_modes.SPEED_VALUES_MPS = (1.0,)
trajectory_modes.split_mode_id = _split_unimodal
mode_allocator.MODE_COUNT = MODE_COUNT
sys.modules["CrowdSim.flux.models.mode_conditioning"] = single_mode_conditioning
sys.modules[
    "CrowdSim.flux.models.categorical_mode_conditioning"
] = single_mode_conditioning
sys.modules["CrowdSim.flux.models.trajectory_modes_k16"] = trajectory_modes_k1

from CrowdSim.tools.navdp_explicit_mode_server import main  # noqa: E402


if __name__ == "__main__":
    main()
