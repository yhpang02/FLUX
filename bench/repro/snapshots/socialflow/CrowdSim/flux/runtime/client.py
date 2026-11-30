"""Synchronous client API for algorithms using the persistent environment."""

from __future__ import annotations

from multiprocessing.connection import Client
import time
from typing import Any

from CrowdSim.flux.runtime.protocol import ASYNC_PROTOCOL_VERSION
from CrowdSim.flux.runtime.transport import LOCAL_AUTHKEY


class EnvironmentClient:
    """Exchange actions and observations without importing Isaac or FLUX."""

    def __init__(self, host: str = "127.0.0.1", port: int = 29571) -> None:
        if host not in {"127.0.0.1", "localhost"}:
            raise ValueError("FLUX pickle IPC is restricted to localhost")
        self.connection = Client(
            (host, int(port)), family="AF_INET", authkey=LOCAL_AUTHKEY
        )

    def receive(self, timeout: float | None = None) -> dict[str, Any] | None:
        if timeout is not None and not self.connection.poll(float(timeout)):
            return None
        return self.connection.recv()

    def _discard_pending_messages(self) -> None:
        """Discard completion/observation messages from a prior batch."""
        while self.connection.poll(0.0):
            self.connection.recv()

    def start_collection(
        self,
        *,
        steps: int,
        metadata: dict[str, Any] | None = None,
        record_rgb: bool = True,
        record_depth: bool = True,
        repeat_robot_routes: bool = False,
        route_repeats: int = 0,
    ) -> None:
        self._discard_pending_messages()
        self.connection.send(
            {
                "type": "start_collection",
                "protocol_version": ASYNC_PROTOCOL_VERSION,
                "steps": int(steps),
                "eval_runs": 1,
                "target_episodes": 0,
                "evaluation_metadata": metadata or {},
                "record_rgb": bool(record_rgb),
                "record_depth": bool(record_depth),
                "repeat_robot_routes": bool(repeat_robot_routes),
                "route_repeats": int(route_repeats),
            }
        )

    def start_eval(
        self,
        *,
        steps: int,
        eval_runs: int = 1,
        metadata: dict[str, Any] | None = None,
        eval_seed: int | None = None,
        gif_out: str | None = None,
        topdown_video_out: str | None = None,
        metrics_out: str | None = None,
        target_episodes: int = 0,
    ) -> None:
        self._discard_pending_messages()
        message = {
            "type": "start_eval",
            "protocol_version": ASYNC_PROTOCOL_VERSION,
            "steps": int(steps),
            "eval_runs": int(eval_runs),
            "target_episodes": int(target_episodes),
            "evaluation_metadata": metadata or {},
            "gif_out": gif_out,
            "topdown_video_out": topdown_video_out,
            "metrics_out": metrics_out,
        }
        if eval_seed is not None:
            message["eval_seed"] = int(eval_seed)
        self.connection.send(message)

    def send_action(
        self,
        *,
        state_id: int,
        episode_generation: int,
        episode_id: Any,
        action: Any,
        planning_id: int = 0,
        policy_version: int = 0,
        world_camera_trajectories: Any = None,
        selected_indices: Any = None,
    ) -> None:
        self.connection.send(
            {
                "type": "action",
                "protocol_version": ASYNC_PROTOCOL_VERSION,
                "state_id": int(state_id),
                "timestamp": time.time(),
                "episode_generation": int(episode_generation),
                "episode_id": episode_id,
                "source_sequence_id": int(state_id),
                "planning_id": int(planning_id),
                "policy_version": int(policy_version),
                "action": action,
                "world_camera_trajectories": world_camera_trajectories,
                "selected_indices": selected_indices,
            }
        )

    def stop_collection(self) -> None:
        self.connection.send(
            {
                "type": "stop_collection",
                "protocol_version": ASYNC_PROTOCOL_VERSION,
                "timestamp": time.time(),
            }
        )

    def stop_eval(self) -> None:
        self.connection.send(
            {
                "type": "stop_evaluation",
                "protocol_version": ASYNC_PROTOCOL_VERSION,
                "timestamp": time.time(),
            }
        )

    def close(self) -> None:
        self.connection.close()

    def __enter__(self) -> "EnvironmentClient":
        return self

    def __exit__(self, *_args) -> None:
        self.close()


__all__ = ["EnvironmentClient"]
