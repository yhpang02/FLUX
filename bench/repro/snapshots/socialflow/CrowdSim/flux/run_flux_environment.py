# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0

"""Persistent CrowdSim/Isaac environment node for asynchronous FLUX evaluation."""

from __future__ import annotations

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def main() -> None:
    from protomotions.utils.simulator_imports import import_simulator_before_torch
    import_simulator_before_torch("isaaclab")
    from CrowdSim.flux.runtime.environment import main as run

    run()


if __name__ == "__main__":
    main()
