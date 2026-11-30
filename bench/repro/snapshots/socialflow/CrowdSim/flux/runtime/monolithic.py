"""Single-process FLUX runtime retained for development smoke tests."""

from CrowdSim.flux.runtime.core import main as _core_main


def main() -> None:
    _core_main("monolithic")
