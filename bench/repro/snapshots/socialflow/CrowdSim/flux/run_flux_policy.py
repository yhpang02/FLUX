# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0

"""Monolithic FLUX smoke-test entry point.

Formal closed-loop evaluation uses ``run_flux_environment.py`` and
``run_flux_navigation.py`` as separate processes. This module keeps the
single-process path for development and backwards-compatible helper imports.
"""

from protomotions.utils.simulator_imports import import_simulator_before_torch

import_simulator_before_torch("isaaclab")

from CrowdSim.flux.runtime.core import (  # noqa: E402
    _AsyncMPCWorker,
    _build_trajectory_controller,
    _render_headless_camera,
    _run_monolithic,
)
from CrowdSim.flux.runtime.monolithic import main as _monolithic_main  # noqa: E402


def main() -> None:
    _monolithic_main()


if __name__ == "__main__":
    main()
