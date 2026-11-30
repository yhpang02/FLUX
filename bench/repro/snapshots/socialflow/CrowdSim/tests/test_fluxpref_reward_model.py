import torch
import torch.nn as nn

from CrowdSim.fluxpref import PREFERENCE_FRAME_CONTRACT, PREFERENCE_SCHEMA
from CrowdSim.fluxpref.reward_model import (
    GoalConditionedFluxRewardModel,
    REWARD_MODEL_SCHEMA,
    validate_reward_checkpoint,
)
from CrowdSim.fluxpref.labeling import TEACHER_SCHEMA
from CrowdSim.fluxpref.train import group_preference_pairs, preference_loss


class _PositionEmbedding(nn.Module):
    def __init__(self, length: int, width: int) -> None:
        super().__init__()
        self.position_embedding = nn.Embedding(length, width)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        positions = torch.arange(value.shape[1], device=value.device)
        return self.position_embedding(positions).unsqueeze(0).expand(
            len(value), -1, -1
        )


class _TinyRGBD(nn.Module):
    def __init__(self, width: int, tokens: int = 5) -> None:
        super().__init__()
        self.tokens = tokens
        self.projection = nn.Linear(1, width)

    def forward(self, images, depths) -> torch.Tensor:
        depth = torch.as_tensor(depths, dtype=torch.float32)
        pooled = depth.reshape(len(depth), -1).mean(dim=1, keepdim=True)
        return self.projection(pooled).unsqueeze(1).expand(-1, self.tokens, -1)


class _TinyTimeEmbedding(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.projection = nn.Linear(1, width)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.projection(value.reshape(-1, 1))


class _TinyGenerator(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.token_dim = 16
        self.predict_size = 4
        self.rgbd_encoder = _TinyRGBD(self.token_dim)
        self.point_encoder = nn.Linear(3, self.token_dim)
        self.input_embed = nn.Linear(3, self.token_dim)
        self.cond_pos_embed = _PositionEmbedding(9, self.token_dim)
        self.out_pos_embed = _PositionEmbedding(self.predict_size, self.token_dim)
        self.time_emb = _TinyTimeEmbedding(self.token_dim)
        layer = nn.TransformerDecoderLayer(
            self.token_dim,
            nhead=4,
            dim_feedforward=32,
            dropout=0.0,
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(layer, num_layers=4)
        self.layernorm = nn.LayerNorm(self.token_dim)


def _tiny_model() -> tuple[_TinyGenerator, GoalConditionedFluxRewardModel]:
    generator = _TinyGenerator()
    model = GoalConditionedFluxRewardModel(
        generator,
        frozen_decoder_layers=2,
        reward_head_hidden_dim=8,
    )
    return generator, model


def test_reward_model_copies_generator_and_enforces_freeze_boundary():
    generator, model = _tiny_model()
    assert model.point_encoder.weight.data_ptr() != generator.point_encoder.weight.data_ptr()
    original = generator.point_encoder.weight.detach().clone()
    with torch.no_grad():
        model.point_encoder.weight.add_(1.0)
    torch.testing.assert_close(generator.point_encoder.weight, original)

    assert not any(parameter.requires_grad for parameter in model.rgbd_encoder.parameters())
    assert not any(
        parameter.requires_grad
        for layer in model.decoder.layers[:2]
        for parameter in layer.parameters()
    )
    assert all(
        parameter.requires_grad
        for layer in model.decoder.layers[2:]
        for parameter in layer.parameters()
    )
    assert all(parameter.requires_grad for parameter in model.reward_head.parameters())

    model.train()
    assert not model.rgbd_encoder.training
    assert not model.decoder.layers[0].training
    assert not model.decoder.layers[1].training
    assert model.decoder.layers[2].training


def test_reward_model_fuses_goal_memory_and_candidate_target_into_scalar_scores():
    torch.manual_seed(4)
    _, model = _tiny_model()
    rgbd = torch.randn(2, 5, 16)
    goal = torch.randn(2, 3)
    actions = torch.randn(2, 3, 4, 3)
    scores = model.score_from_embeddings(rgbd, goal, actions)
    assert scores.shape == (2, 3)
    assert torch.isfinite(scores).all()
    assert not hasattr(model, "component_head")

    scores.sum().backward()
    assert model.point_encoder.weight.grad is not None
    assert model.input_embed.weight.grad is not None
    assert hasattr(model, "time_emb")
    assert model.decoder.layers[0].self_attn.in_proj_weight.grad is None
    assert model.decoder.layers[-1].self_attn.in_proj_weight.grad is not None


def test_reward_model_uses_generator_clean_time_embedding():
    _, model = _tiny_model()
    seen = []
    handle = model.time_emb.register_forward_hook(
        lambda _module, inputs, _output: seen.append(inputs[0].detach().clone())
    )
    model.score_from_embeddings(
        torch.randn(1, 5, 16),
        torch.randn(1, 3),
        torch.randn(1, 2, 4, 3),
    )
    handle.remove()
    assert len(seen) == 1
    torch.testing.assert_close(seen[0], torch.zeros(1))


def test_reward_model_optimizer_groups_separate_loaded_and_new_parameters():
    _, model = _tiny_model()
    groups = model.optimizer_parameter_groups(
        pretrained_learning_rate=3e-5,
        new_learning_rate=3e-4,
        weight_decay=1e-4,
    )
    assert [group["name"] for group in groups] == [
        "generator_initialized",
        "new_reward_head",
    ]
    assert [group["lr"] for group in groups] == [3e-5, 3e-4]
    new_ids = {id(parameter) for parameter in model.reward_head.parameters()}
    assert {id(parameter) for parameter in groups[1]["params"]} == new_ids
    assert not new_ids.intersection(
        id(parameter) for parameter in groups[0]["params"]
    )


def test_observation_grouping_and_scalar_preference_loss():
    pairs = torch.tensor(
        [
            [1, 0, 1, 1, 2.0],
            [0, 1, 2, 0, 1.0],
            [1, 2, 0, 0, 3.0],
        ],
        dtype=torch.float32,
    )
    groups = group_preference_pairs(pairs)
    assert sorted(groups) == [0, 1]
    scores = torch.tensor([[2.0, 0.0, -1.0], [3.0, 1.0, -2.0]])
    loss, accuracy, count = preference_loss(scores, [1, 0], groups)
    assert loss.ndim == 0 and torch.isfinite(loss)
    assert count == 3
    assert 0.0 <= float(accuracy) <= 1.0


def test_reward_checkpoint_contract_records_v2_scalar_architecture():
    _, model = _tiny_model()
    payload = {
        "reward_model_schema": REWARD_MODEL_SCHEMA,
        "preference_schema": PREFERENCE_SCHEMA,
        "teacher_schema": TEACHER_SCHEMA,
        "teacher_label_config": {},
        "frame_contract": dict(PREFERENCE_FRAME_CONTRACT),
        "camera_local_trajectory_prediction_dt": 0.16,
        "model": model.state_dict(),
        "model_config": model.model_config(),
    }
    validate_reward_checkpoint(payload, expected_teacher_schema=TEACHER_SCHEMA)


def test_reward_checkpoint_rejects_old_teacher_when_pedestrian_is_required():
    _, model = _tiny_model()
    payload = {
        "reward_model_schema": REWARD_MODEL_SCHEMA,
        "preference_schema": PREFERENCE_SCHEMA,
        "frame_contract": dict(PREFERENCE_FRAME_CONTRACT),
        "camera_local_trajectory_prediction_dt": 0.16,
        "model": model.state_dict(),
        "model_config": model.model_config(),
    }
    try:
        validate_reward_checkpoint(
            payload, expected_teacher_schema=TEACHER_SCHEMA
        )
    except ValueError as error:
        assert "teacher_schema" in str(error)
    else:
        raise AssertionError("Old teacher reward checkpoint was accepted")
