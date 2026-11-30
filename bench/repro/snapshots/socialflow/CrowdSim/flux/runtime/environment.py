"""Persistent Isaac environment runtime for formal closed-loop evaluation."""

from CrowdSim.flux.runtime.core import main as _core_main


def main() -> None:
    _core_main("environment")
