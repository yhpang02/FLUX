import pytest

torch = pytest.importorskip("torch")

from CrowdSim.ppo.ppo_policy import RobotActorCritic, flatten_neighbor_observation
from CrowdSim.flow.flow_policy import FlowTrajectoryPolicy


def test_flatten_neighbor_observation_matches_legacy_layout():
    obs = torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0]])
    neighbors = torch.arange(20, dtype=torch.float32).reshape(1, 4, 5)
    mask = torch.tensor([[True, True, False, True]])

    result = flatten_neighbor_observation(obs, neighbors, mask)
    masked = neighbors * mask.unsqueeze(-1)
    expected = torch.cat((obs, masked[:, 0], masked.flatten(1)), dim=-1)

    assert result.shape == (1, 30)
    torch.testing.assert_close(result, expected)


def test_ppo_uses_one_mlp_for_ego_and_neighbors():
    model = RobotActorCritic(
        obs_dim=5,
        action_dim=2,
        vector_obs_dim=5,
        num_neighbors=4,
        depth_enabled=False,
        map_enabled=False,
    )

    assert model.vector_encoder[0].in_features == 30
    assert not hasattr(model, "neighbor_encoder")


def test_neighbors_are_required():
    model = RobotActorCritic(
        obs_dim=5,
        action_dim=2,
        vector_obs_dim=5,
        num_neighbors=4,
        depth_enabled=False,
        map_enabled=False,
    )

    with pytest.raises(ValueError, match="neighbors and neighbor_mask"):
        model(torch.zeros(1, 5))


def test_schema_v2_dataset_tensors_train_flat_flow_model():
    model = FlowTrajectoryPolicy(
        obs_dim=5,
        vector_obs_dim=5,
        num_neighbors=4,
        neighbor_dim=5,
        depth_enabled=False,
        horizon=3,
        decoder_dim=32,
        decoder_layers=1,
    )
    obs = torch.zeros(2, 5)
    neighbors = torch.randn(2, 4, 5)
    neighbor_mask = torch.tensor([[True, True, False, False], [True] * 4])
    traj = torch.randn(2, 3, 2)

    loss = model.cfm_loss(
        obs,
        None,
        traj,
        neighbors=neighbors,
        neighbor_mask=neighbor_mask,
    )

    assert loss.ndim == 0
    assert torch.isfinite(loss)


def test_flow_can_ignore_neighbor_channel():
    model = FlowTrajectoryPolicy(
        obs_dim=5,
        vector_obs_dim=5,
        num_neighbors=4,
        neighbor_dim=5,
        use_neighbors=False,
        depth_enabled=False,
        horizon=3,
        decoder_dim=32,
        decoder_layers=1,
    )
    obs = torch.zeros(2, 5)
    traj = torch.randn(2, 3, 2)

    loss = model.cfm_loss(obs, None, traj)

    assert model.vector_encoder[0].in_features == 5
    assert model.checkpoint_architecture()["use_neighbors"] is False
    assert loss.ndim == 0
    assert torch.isfinite(loss)


def test_flow_requires_neighbor_channel_when_enabled():
    model = FlowTrajectoryPolicy(
        obs_dim=5,
        vector_obs_dim=5,
        num_neighbors=4,
        neighbor_dim=5,
        use_neighbors=True,
        depth_enabled=False,
        horizon=3,
        decoder_dim=32,
        decoder_layers=1,
    )

    with pytest.raises(ValueError, match="use_neighbors=True"):
        model.cfm_loss(torch.zeros(2, 5), None, torch.randn(2, 3, 2))


def test_rule_selection_prefers_progress_over_stopping():
    model = FlowTrajectoryPolicy(
        obs_dim=5,
        vector_obs_dim=5,
        num_neighbors=4,
        neighbor_dim=5,
        depth_enabled=False,
        horizon=3,
        decoder_dim=32,
        decoder_layers=1,
    )
    obs = torch.tensor([[1.0, 0.0, 1.0, 0.0, 0.0]])
    trajectories = torch.zeros(1, 2, 3, 2)
    trajectories[:, 1, :, 0] = 1.0
    neighbors = torch.zeros(1, 4, 5)
    neighbor_mask = torch.zeros(1, 4, dtype=torch.bool)

    scores = model._rule_trajectory_scores(
        trajectories, obs, neighbors, neighbor_mask
    )

    assert scores[0, 1] > scores[0, 0]
