from CrowdSim.navdp.navdp_dataset import (
    HISTORY_STRIDE,
    SOURCE_HZ,
    TRAJECTORY_STRIDE,
)
from CrowdSim.utils.config_loader import load_config


def test_ppo_training_and_collection_share_expert_contract():
    training = load_config("CrowdSim/config/env.yaml")
    collection = load_config("CrowdSim/config/collect/ppo.yaml")
    for config in (training, collection):
        navigation = config["navigation"]
        assert navigation["update_hz"] == 25.0
        assert navigation["num_humanoids"] == 10
        assert navigation["num_robots"] == 10
        assert navigation["rl"]["max_linear_velocity"] == 1.0
        assert navigation["rl"]["max_angular_velocity"] == 1.0
        assert config["sensors"]["camera"]["pos"] == [0.25, 0.0, 0.6]
        assert config["sensors"]["camera"]["horizontal_fov"] == 90.0
    assert training["navigation"]["rl"]["reward"]["max_episode_steps"] == 1000
    assert collection["navigation"]["rl"]["max_episode_steps"] == 1000
    assert training["training"]["gamma"] == 0.99
    assert training["training"]["gae_lambda"] == 0.95
    assert training["navigation"]["rl"]["reward"]["time_penalty"] == -0.01


def test_navdp_dataset_and_flux_runtime_share_timing_contract():
    runtime = load_config("CrowdSim/config/eval/flux_policy.yaml")
    teacher = load_config("CrowdSim/config/common/flux_online_grpo_teacher.yaml")
    assert SOURCE_HZ == 25.0
    assert HISTORY_STRIDE == 4
    assert TRAJECTORY_STRIDE == 4
    assert TRAJECTORY_STRIDE / SOURCE_HZ == 0.16
    assert runtime["navigation"]["update_hz"] == SOURCE_HZ
    assert runtime["model"]["history_period"] == 0.16
    assert runtime["controller"]["trajectory_dt"] == 0.16
    assert runtime["controller"]["prediction_dt"] == 0.08
    assert runtime["controller"]["control_period"] == 0.08
    assert teacher["prediction_dt"] == 0.16


def test_preference_and_online_teacher_share_interaction_range():
    preference = load_config("CrowdSim/config/flux_preference.yaml")
    teacher = load_config("CrowdSim/config/common/flux_online_grpo_teacher.yaml")
    assert preference["collect"]["pedestrian_visibility"]["max_distance_m"] == 5.0
    assert teacher["visible_distance_m"] == 5.0
    assert preference["label"]["pedestrian_safety_distance"] == teacher["safety_distance"]
    assert preference["label"]["pedestrian_risk_weight"] == teacher["risk_weight"]
    assert preference["collect"]["observations"] == 10000


def test_dynamic_crowd_benchmark_uses_deployment_sensor_contract():
    deployment = load_config("CrowdSim/config/eval/flux_policy.yaml")
    benchmark = load_config("CrowdSim/config/eval/flux_crowd_benchmark.yaml")
    assert benchmark["navigation"] == deployment["navigation"]
    assert benchmark["sensors"] == deployment["sensors"]
    assert benchmark["controller"] == deployment["controller"]
    assert benchmark["navigation"]["num_humanoids"] == 20
    assert benchmark["evaluation"]["episodes_per_robot"] == 100


def test_flux_deployment_controller_matches_drive_velocity_scale():
    config = load_config("CrowdSim/config/eval/flux_policy.yaml")
    rl = config["navigation"]["rl"]
    controller = config["controller"]
    assert controller["max_linear_velocity"] == rl["max_linear_velocity"]
    assert controller["max_angular_velocity"] == rl["max_angular_velocity"]
