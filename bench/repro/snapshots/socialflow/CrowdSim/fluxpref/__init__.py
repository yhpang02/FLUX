"""FLUX preference-data collection and reward-model training pipeline."""

DEFAULT_CONFIG = "CrowdSim/config/flux_preference.yaml"
LEGACY_PREFERENCE_SCHEMA = "crowdsim_flux_online_candidate_preferences_v1"
PREFERENCE_SCHEMA = "crowdsim_flux_pedestrian_proximity_preferences_v3"
EXPECTED_TRAJECTORY_DT = 0.16
SUPPORTED_PREFERENCE_SCHEMAS = frozenset(
    (PREFERENCE_SCHEMA,)
)

V2_REQUIRED_TENSOR_KEYS = (
    "camera_rgb_history",
    "camera_depth",
    "camera_point_goal",
    "camera_local_candidate_actions",
    "camera_local_candidate_trajectories",
    "world_camera_position_xy",
    "world_camera_yaw",
    "world_robot_xy",
    "world_goal_xy",
    "candidate_quality",
    "world_score_components",
    "world_pedestrian_xy",
    "world_pedestrian_velocity_xy",
    "visible_pedestrian_mask",
    "world_robot_candidate_trajectories_xy",
)

PREFERENCE_FRAME_CONTRACT = {
    "camera_rgb_history": "8_bgr_frames_at_0.16_second_intervals",
    "camera_point_goal": "camera_local_forward_left",
    "camera_local_candidate_actions": (
        "camera_local_increment_forward_left_yaw"
    ),
    "camera_local_candidate_trajectories": (
        "camera_local_forward_left_yaw_future_points_no_origin"
    ),
    "camera_local_trajectory_prediction_dt": "seconds",
    "world_camera_position_xy": "world_xy",
    "world_camera_yaw": "world_yaw",
    "world_robot_xy": "world_xy",
    "world_goal_xy": "world_xy",
    "world_score_components": "world_geometry",
    "world_pedestrian_xy": "world_xy",
    "world_pedestrian_velocity_xy": "world_velocity_xy",
    "visible_pedestrian_mask": "camera_visible_boolean",
    "world_robot_candidate_trajectories_xy": "world_robot_center_xy",
}


def validate_v2_preference_payload(payload: dict) -> None:
    """Reject preference data that cannot prove the camera/world frame contract."""
    if payload.get("schema") != PREFERENCE_SCHEMA:
        raise ValueError(
            f"Expected preference schema {PREFERENCE_SCHEMA!r}, "
            f"got {payload.get('schema')!r}"
        )
    missing = [key for key in V2_REQUIRED_TENSOR_KEYS if key not in payload]
    if missing:
        raise ValueError(f"Preference payload is missing fields: {missing}")
    actual_contract = payload.get("frame_contract")
    if actual_contract != PREFERENCE_FRAME_CONTRACT:
        raise ValueError(
            "Preference frame_contract mismatch: "
            f"expected {PREFERENCE_FRAME_CONTRACT}, got {actual_contract}"
        )

    observations = len(payload["camera_rgb_history"])
    inconsistent = {
        key: len(payload[key])
        for key in V2_REQUIRED_TENSOR_KEYS
        if len(payload[key]) != observations
    }
    if inconsistent:
        raise ValueError(
            "Preference fields have inconsistent observation counts: "
            f"expected {observations}, got {inconsistent}"
        )

    camera_point_goal_shape = tuple(payload["camera_point_goal"].shape)
    camera_local_action_shape = tuple(
        payload["camera_local_candidate_actions"].shape
    )
    camera_local_trajectory_shape = tuple(
        payload["camera_local_candidate_trajectories"].shape
    )
    candidate_quality_shape = tuple(payload["candidate_quality"].shape)
    world_score_component_shape = tuple(
        payload["world_score_components"].shape
    )
    if camera_point_goal_shape != (observations, 3):
        raise ValueError(
            "camera_point_goal must be [N,3], got "
            f"{camera_point_goal_shape}"
        )
    if (
        len(camera_local_action_shape) != 4
        or camera_local_action_shape[-1] != 3
    ):
        raise ValueError(
            "camera_local_candidate_actions must be [N,K,H,3], got "
            f"{camera_local_action_shape}"
        )
    if camera_local_trajectory_shape != camera_local_action_shape:
        raise ValueError(
            "camera-local action/trajectory shapes differ: "
            f"{camera_local_action_shape} vs {camera_local_trajectory_shape}"
        )
    if candidate_quality_shape != camera_local_action_shape[:2]:
        raise ValueError(
            "candidate_quality must be [N,K], got "
            f"{candidate_quality_shape}"
        )
    component_names = tuple(payload.get("component_names", ()))
    if not component_names or world_score_component_shape != (
        *candidate_quality_shape, len(component_names)
    ):
        raise ValueError(
            "world_score_components must match component_names, got "
            f"{world_score_component_shape}"
        )
    if tuple(payload["world_camera_position_xy"].shape) != (observations, 2):
        raise ValueError("world_camera_position_xy must be [N,2]")
    if tuple(payload["world_camera_yaw"].shape) != (observations,):
        raise ValueError("world_camera_yaw must be [N]")
    if tuple(payload["world_robot_xy"].shape) != (observations, 2):
        raise ValueError("world_robot_xy must be [N,2]")
    if tuple(payload["world_goal_xy"].shape) != (observations, 2):
        raise ValueError("world_goal_xy must be [N,2]")
    pedestrian_shape = tuple(payload["world_pedestrian_xy"].shape)
    if len(pedestrian_shape) != 3 or pedestrian_shape[2] != 2:
        raise ValueError("world_pedestrian_xy must be [N,P,2]")
    if tuple(payload["world_pedestrian_velocity_xy"].shape) != pedestrian_shape:
        raise ValueError("world_pedestrian_velocity_xy shape mismatch")
    if tuple(payload["visible_pedestrian_mask"].shape) != pedestrian_shape[:2]:
        raise ValueError("visible_pedestrian_mask must be [N,P]")
    robot_trajectories = tuple(payload["world_robot_candidate_trajectories_xy"].shape)
    if robot_trajectories != (*camera_local_action_shape[:3], 2):
        raise ValueError("world_robot_candidate_trajectories_xy must be [N,K,H,2]")
    prediction_dt = payload.get("camera_local_trajectory_prediction_dt")
    if not isinstance(prediction_dt, (int, float)) or abs(
        float(prediction_dt) - EXPECTED_TRAJECTORY_DT
    ) > 1.0e-9:
        raise ValueError(
            "camera_local_trajectory_prediction_dt must equal "
            f"{EXPECTED_TRAJECTORY_DT}, got {prediction_dt}"
        )

    pairs = payload.get("pairs")
    if pairs is None or len(pairs.shape) != 2 or pairs.shape[1] != 5:
        raise ValueError("pairs must be [M,5]")

__all__ = [
    "DEFAULT_CONFIG", "LEGACY_PREFERENCE_SCHEMA", "PREFERENCE_SCHEMA",
    "PREFERENCE_FRAME_CONTRACT", "SUPPORTED_PREFERENCE_SCHEMAS",
    "V2_REQUIRED_TENSOR_KEYS", "EXPECTED_TRAJECTORY_DT",
    "validate_v2_preference_payload",
]
