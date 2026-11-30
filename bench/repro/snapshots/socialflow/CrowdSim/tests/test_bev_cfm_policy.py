import torch
import torch.nn as nn

import CrowdSim.bev_cfm.bev_cfm_policy as policy_module
from CrowdSim.bev_cfm.bev_cfm_dataset import TRAJECTORY_HORIZON


class _FakeBEV(nn.Module):
    def __init__(self, *, decoder_dim: int, output_grid: int, **kwargs) -> None:
        super().__init__()
        self.tokens = nn.Parameter(torch.zeros(1, output_grid**2, decoder_dim))

    def forward(self, depth, neighbors, neighbor_mask):
        return self.tokens.expand(len(depth), -1, -1)


def _model(monkeypatch) -> policy_module.BEVCFMTrajectoryPolicy:
    monkeypatch.setattr(policy_module, "LocalBEVEncoder", _FakeBEV)
    return policy_module.BEVCFMTrajectoryPolicy(
        decoder_dim=32, decoder_layers=1, decoder_heads=8,
        flow_steps=2, trajectory_horizon=TRAJECTORY_HORIZON, bev_grid=2,
    )


def _batch(size: int = 2) -> dict[str, torch.Tensor]:
    return {
        "depth": torch.zeros(size, 224, 224),
        "neighbors": torch.zeros(size, 4, 5),
        "neighbor_mask": torch.zeros(size, 4, dtype=torch.bool),
        "point_goal": torch.tensor([[2.0, 0.0]]).expand(size, -1),
        "trajectory": torch.zeros(size, TRAJECTORY_HORIZON, 2),
    }


def test_policy_loss_and_sampling_contract(monkeypatch) -> None:
    model = _model(monkeypatch)
    batch = _batch()
    terms = model.loss_terms(batch)
    loss = terms["total"]
    assert loss.ndim == 0 and torch.isfinite(loss)
    assert set(terms) == {
        "total", "flow", "wta", "diversity", "speed", "angular", "linear_acceleration",
        "angular_acceleration", "smoothness",
        "progress", "backward", "terminal_heading", "persistent_turn",
    }
    loss.backward()
    assert model.velocity_head.weight.grad is not None
    candidates = model.sample_candidates(
        batch["depth"], batch["neighbors"],
        batch["neighbor_mask"], batch["point_goal"], num_candidates=3,
    )
    assert candidates.shape == (2, 3, TRAJECTORY_HORIZON, 2)


def test_checkpoint_records_complete_architecture(monkeypatch) -> None:
    model = _model(monkeypatch)
    architecture = model.checkpoint()["architecture"]
    assert architecture["trajectory_horizon"] == TRAJECTORY_HORIZON
    assert architecture["camera_position"] == (0.25, 0.0, 0.6)
    assert architecture["max_linear_acceleration"] == 2.0
    assert architecture["angular_acceleration_loss_weight"] == 0.1
    assert architecture["training_candidates"] == 4
    assert architecture["diversity_loss_weight"] == 0.02
    assert architecture["loser_feasibility_weight"] == 0.1
    assert architecture["progress_loss_weight"] == 0.0


def test_pairwise_diversity_metrics_and_margin_loss(monkeypatch) -> None:
    model = _model(monkeypatch)
    first = torch.zeros(1, TRAJECTORY_HORIZON, 2)
    second = torch.zeros(1, TRAJECTORY_HORIZON, 2)
    second[..., 1] = 0.4
    trajectories = torch.stack((first, second), dim=1)
    pairwise_ade, pairwise_fde = model.pairwise_diversity(trajectories)
    assert torch.allclose(pairwise_ade, torch.tensor([0.4]))
    assert torch.allclose(pairwise_fde, torch.tensor([0.4]))
    assert model.diversity_loss(trajectories) == 0
    collapsed = torch.stack((first, first), dim=1)
    assert model.diversity_loss(collapsed) > 1.9


def test_straight_constant_speed_trajectory_satisfies_constraints(monkeypatch) -> None:
    model = _model(monkeypatch)
    x = torch.arange(1, TRAJECTORY_HORIZON + 1, dtype=torch.float32) * 0.1
    trajectory = torch.stack((x, torch.zeros_like(x)), dim=-1).unsqueeze(0)
    terms = model.kinematic_loss_terms(trajectory)
    for value in terms.values():
        assert torch.allclose(value, torch.zeros_like(value), atol=1e-6)


def test_zigzag_trajectory_has_angular_and_smoothness_penalties(monkeypatch) -> None:
    model = _model(monkeypatch)
    x = torch.arange(1, TRAJECTORY_HORIZON + 1, dtype=torch.float32) * 0.1
    y = torch.where(torch.arange(TRAJECTORY_HORIZON) % 2 == 0, 0.1, -0.1)
    terms = model.kinematic_loss_terms(
        torch.stack((x, y), dim=-1).unsqueeze(0)
    )
    assert terms["angular"] > 0
    assert terms["angular_acceleration"] > 0
    assert terms["smoothness"] > 0


def test_candidate_kinematics_only_smooths_winner(monkeypatch) -> None:
    model = _model(monkeypatch)
    x = torch.arange(1, TRAJECTORY_HORIZON + 1, dtype=torch.float32) * 0.1
    straight = torch.stack((x, torch.zeros_like(x)), dim=-1)
    zigzag = torch.stack(
        (x, torch.where(torch.arange(TRAJECTORY_HORIZON) % 2 == 0, 0.1, -0.1)),
        dim=-1,
    )
    trajectories = torch.stack((straight, zigzag), dim=0).unsqueeze(0)
    loser_zigzag = model.candidate_kinematic_loss_terms(
        trajectories, torch.tensor([0])
    )
    assert loser_zigzag["angular"] > 0
    assert torch.allclose(
        loser_zigzag["angular_acceleration"], torch.tensor(0.0), atol=1.0e-8
    )
    assert torch.allclose(
        loser_zigzag["smoothness"], torch.tensor(0.0), atol=1.0e-8
    )
    winner_zigzag = model.candidate_kinematic_loss_terms(
        trajectories, torch.tensor([1])
    )
    assert winner_zigzag["angular_acceleration"] > 0
    assert winner_zigzag["smoothness"] > 0


def test_loss_unrolls_complete_flow_for_training_candidates(monkeypatch) -> None:
    model = _model(monkeypatch)
    calls = 0
    original = model.velocity

    def counted_velocity(noisy, time, condition):
        nonlocal calls
        calls += 1
        return original(noisy, time, condition)

    monkeypatch.setattr(model, "velocity", counted_velocity)
    model.loss_terms(_batch(size=1))
    # One random-time CFM call plus one call for every Euler integration step.
    assert calls == 1 + model.flow_steps


def test_navigation_loss_rejects_circle_and_backward_modes(monkeypatch) -> None:
    model = _model(monkeypatch)
    time = torch.arange(1, TRAJECTORY_HORIZON + 1, dtype=torch.float32) * 0.1
    straight = torch.stack((time, torch.zeros_like(time)), dim=-1)
    angle = time * 0.8
    radius = 1.0 / 0.8
    circle = torch.stack(
        (radius * torch.sin(angle), radius * (1.0 - torch.cos(angle))), dim=-1
    )
    backward = straight.clone()
    backward[:, 0] *= -1
    goal = torch.tensor([[4.0, 0.0]])
    target = straight.unsqueeze(0)
    straight_terms = model.candidate_navigation_loss_terms(
        straight[None, None], target, goal
    )
    mixed_terms = model.candidate_navigation_loss_terms(
        torch.stack((circle, backward))[None], target, goal
    )
    assert mixed_terms["persistent_turn"] > straight_terms["persistent_turn"]
    assert mixed_terms["backward"] > straight_terms["backward"]
    assert mixed_terms["progress"] > straight_terms["progress"]
