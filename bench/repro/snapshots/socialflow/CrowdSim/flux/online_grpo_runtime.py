"""Compatibility import for the navigation-node Online GRPO runtime.

The implementation lives in :mod:`CrowdSim.flux.clients.online_grpo_client`; this
module intentionally contains no Isaac environment loop.
"""

from CrowdSim.flux.clients.online_grpo_client import run_online_grpo

__all__ = ["run_online_grpo"]
