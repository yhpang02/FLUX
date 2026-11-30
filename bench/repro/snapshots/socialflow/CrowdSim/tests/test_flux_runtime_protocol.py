import pytest
import numpy as np

from CrowdSim.flux.runtime.protocol import (
    ASYNC_PROTOCOL_VERSION,
    apply_episode_scoped_action,
    clear_reset_robot_rows,
    matching_episode_mask,
    require_message,
    validate_action,
    validate_collection_observation,
    validate_observation,
)


def _observation(robots: int = 1) -> dict:
    return {
        "type": "observation",
        "protocol_version": ASYNC_PROTOCOL_VERSION,
        "num_robots": robots,
        "sequence_id": 3,
        "state_id": 3,
        "timestamp": 1.0,
        "episode_generation": 1,
        "episode_id": np.zeros(robots, dtype=np.int64),
        "simulation_step": 2,
        "simulation_time": 0.08,
        "camera_point_goal": np.zeros((robots, 3)),
        "world_camera_position_xy": np.zeros((robots, 2)),
        "world_camera_yaw": np.zeros(robots),
        "robot_obs": np.zeros((robots, 5)),
        "robot_velocity": np.zeros((robots, 2)),
        "robot_xy": np.zeros((robots, 2)),
        "robot_yaw": np.zeros(robots),
        "goal_xy": np.zeros((robots, 2)),
        "humanoid_xy": np.zeros((2, 2)),
        "humanoid_velocity": np.zeros((2, 2)),
        "done": np.zeros(robots, dtype=bool),
        "reached": np.zeros(robots, dtype=bool),
        "collision": np.zeros(robots, dtype=bool),
        "neighbors": np.zeros((robots, 4, 5)),
        "neighbor_mask": np.zeros((robots, 4), dtype=bool),
    }


def test_require_message_accepts_matching_contract() -> None:
    require_message(
        {
            "type": "action",
            "protocol_version": ASYNC_PROTOCOL_VERSION,
            "action": [0.0, 0.0],
        },
        "action",
        "action",
    )


def test_require_message_reports_missing_fields() -> None:
    with pytest.raises(ValueError, match="missing fields"):
        require_message(
            {
                "type": "observation",
                "protocol_version": ASYNC_PROTOCOL_VERSION,
            },
            "observation",
            "sequence_id",
        )


def test_require_message_rejects_incompatible_version() -> None:
    with pytest.raises(ValueError, match="protocol version"):
        require_message(
            {"type": "observation", "protocol_version": 999},
            "observation",
        )


def test_validate_collection_observation_checks_robot_shapes() -> None:
    message = _observation()
    validate_observation(message)
    validate_collection_observation(message)


def test_action_contract_carries_per_robot_episode_ids() -> None:
    validate_action(
        {
            "type": "action",
            "protocol_version": ASYNC_PROTOCOL_VERSION,
            "state_id": 3,
            "timestamp": 1.0,
            "episode_generation": 1,
            "episode_id": np.array([4, 7], dtype=np.int64),
            "source_sequence_id": 3,
            "planning_id": 2,
            "policy_version": 5,
            "action": np.zeros((2, 2), dtype=np.float32),
        },
        2,
    )


def test_episode_mask_rejects_only_reset_robot_actions() -> None:
    np.testing.assert_array_equal(
        matching_episode_mask(
            np.array([3, 7, 2]),
            np.array([3, 8, 2]),
        ),
        np.array([True, False, True]),
    )


def test_episode_scoped_action_preserves_unaffected_robots() -> None:
    updated, mask = apply_episode_scoped_action(
        np.asarray([[0.1, 0.2], [0.0, 0.0], [0.5, 0.6]], dtype=np.float32),
        np.asarray([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]], dtype=np.float32),
        np.asarray([4, 7, 2]),
        np.asarray([4, 8, 2]),
    )
    np.testing.assert_array_equal(mask, [True, False, True])
    np.testing.assert_allclose(
        updated,
        [[1.0, 1.0], [0.0, 0.0], [3.0, 3.0]],
    )


def test_partial_reset_clears_only_reset_robot_history() -> None:
    history = np.arange(3 * 2 * 2).reshape(3, 2, 2)
    cleared = clear_reset_robot_rows(history, [False, True, False])
    np.testing.assert_array_equal(cleared[0], history[0])
    np.testing.assert_array_equal(cleared[1], 0)
    np.testing.assert_array_equal(cleared[2], history[2])
