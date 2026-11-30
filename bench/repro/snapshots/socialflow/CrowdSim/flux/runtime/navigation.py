"""Restartable FLUX inference and MPC runtime."""

from CrowdSim.flux.runtime.core import main as _core_main


def main() -> None:
    _core_main("navigation")
