"""Serve categorical trajectory-K16 FLUX through the NavDP protocol.

The benchmark/selector implementation is shared with the explicit-mode
server.  This entry point installs the categorical model implementation and
the 16-mode constants before importing that shared server, so candidate
allocation, diagnostics, and checkpoint validation all use the K16 schema.
"""
from __future__ import annotations

import sys

from CrowdSim.flux.models import categorical_mode_conditioning
from CrowdSim.flux.models import trajectory_modes
from CrowdSim.flux.models.trajectory_modes_k16 import (
    MODE_COUNT,
    MODE_NAMES,
    MODE_SCHEMA,
)
from CrowdSim.flux.selection import mode_allocator


def _split_categorical_mode(mode_id: int) -> tuple[int, int]:
    mode = int(mode_id)
    if not 0 <= mode < MODE_COUNT:
        raise ValueError(f"mode_id must be in [0,{MODE_COUNT - 1}], got {mode}")
    # Reuse the existing diagnostic fields as category/single-speed IDs.
    return mode, 0


# The shared adapter imports these symbols at module import time.  Patch them
# first, then alias the categorical implementation under its expected module
# name.  No model parameters or tensors are changed by this compatibility
# layer.
trajectory_modes.MODE_COUNT = MODE_COUNT
trajectory_modes.MODE_NAMES = MODE_NAMES
trajectory_modes.MODE_SCHEMA = MODE_SCHEMA
trajectory_modes.DIRECTION_COUNT = MODE_COUNT
trajectory_modes.SPEED_COUNT = 1
trajectory_modes.SPEED_VALUES_MPS = (1.0,)
trajectory_modes.split_mode_id = _split_categorical_mode
mode_allocator.MODE_COUNT = MODE_COUNT
sys.modules[
    "CrowdSim.flux.models.mode_conditioning"
] = categorical_mode_conditioning

from CrowdSim.tools.navdp_explicit_mode_server import main  # noqa: E402


if __name__ == "__main__":
    main()
