"""Contract and gradient tests runnable without FLUX assets or a GPU."""

import copy
import io
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.data import default_collate

from CrowdSim.flux.models.modeless_policy import (
    attach_pedestrian_modules,
    configure_training,
    encode_observation,
    generate_from_inputs,
    load_pretrained,
    predict_velocity,
    training_losses,
)
from CrowdSim.flux.models.official_policy import prepare_inputs
from CrowdSim.flux.models.pedestrian_interaction import VisualPedestrianInteraction
from CrowdSim.navdp.navdp_dataset import CAMERA_FRAME_METADATA
from CrowdSim.navdp.pedestrian_dataset import PedestrianDataset


def position_only_losses(module, pred, exist, target, mask, valid):
    current = pred[:, :, 0]
    losses = module.matched_losses(
        {"future": pred, "current": current, "delta": pred * 0.0},
        exist,
        target,
        mask,
        valid,
        target[:, :, 0],
        mask.any(-1),
        torch.zeros_like(target),
        mask,
    )
    return losses["ped_current"], losses["ped_exist"]


def payload(T=8, stride=1):
    meta = {
        **CAMERA_FRAME_METADATA,
        "camera_mount_pos": [0, 0, 0],
        "source_hz": stride / 0.16,
        "camera_local_action_stride": stride,
        "pedestrian_visibility_fov_degrees": 69.0,
        "rgb_history_stride": 1,
        "rgb_history_padding": "repeat_first",
    }
    # Camera faces world +Y and translates sideways in later frames. GT must
    # remain relative to the *current* camera pose when predicting the future.
    people = torch.zeros(T, 1, 2)
    people[:, 0, 0] = 1.0
    people[:, 0, 1] = torch.arange(T) * 0.1 + 3.0
    ep = {
        "rgb": torch.zeros(T, 3, 224, 224, dtype=torch.uint8),
        "depth": torch.ones(T, 224, 224) * 0.5,
        "people_xy": people,
        "people_id": torch.tensor([42]),
        "people_visible": torch.ones(T, 1, dtype=torch.bool),
        "world_camera_position_xy": torch.stack(
            (torch.arange(T) * 0.2, torch.ones(T)), dim=-1
        ),
        "world_camera_yaw": torch.full((T,), math.pi / 2),
    }
    return {
        "metadata": meta,
        "episodes": [ep],
        "sample_index": torch.stack(
            (torch.zeros(T, dtype=torch.long), torch.arange(T)), dim=-1
        ),
        "camera_point_goal": torch.ones(T, 3),
        "camera_local_actions": torch.zeros(T, 24, 3),
    }


class Positions(nn.Module):
    def __init__(self, D, N):
        super().__init__()
        self.position_embedding = nn.Embedding(N, D)

    def forward(self, x):
        return self.position_embedding(torch.arange(x.shape[1], device=x.device))[None]


class TinyBackbone(nn.Module):
    def __init__(self, D):
        super().__init__()
        self.frozen = nn.Linear(3, D)
        self.former_net = nn.Module()
        self.former_net.layers = nn.ModuleList([nn.Linear(D, D)])
        self.project_layer = nn.Linear(D, D)

    def forward(self, images, depths):
        with torch.no_grad():
            x = (
                torch.as_tensor(images, device=self.frozen.weight.device)
                .float()
                .mean((1, 2, 3))
            )
            x = self.frozen(x)[:, None].expand(-1, 3, -1)
            x = self.former_net.layers[0](x)
            return self.project_layer(x)


class TinyPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        D = 16
        self.token_dim = D
        self.attention_heads = 2
        self.predict_size = 24
        self.rgbd_encoder = TinyBackbone(D)
        self.point_encoder = nn.Linear(3, D)
        self.decoder = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(D, 2, 32, dropout=0.0, batch_first=True), 1
        )
        self.input_embed = nn.Linear(3, D)
        self.cond_pos_embed = Positions(D, 32)
        self.out_pos_embed = Positions(D, 24)
        self.time_emb = nn.Sequential(nn.Unflatten(0, (1, 1)), nn.Linear(1, D))
        self.layernorm = nn.LayerNorm(D)
        self.action_head = nn.Linear(D, 3)
        self.critic_head = nn.Linear(D, 1)
        self.tgt_mask = torch.zeros(24, 24)
        self.action_norm_scales = None
        self.noise_scheduler = SimpleNamespace(
            config=SimpleNamespace(num_train_timesteps=10)
        )
        self.cfm_num_steps = 2
        attach_pedestrian_modules(self)

    def denormalize_action_tensor(self, x):
        return x


class ModelessTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        torch.set_num_threads(1)

    def test_data_frame_stride_end_and_missing(self):
        d = PedestrianDataset(payload(stride=2))
        item = d[0]
        torch.testing.assert_close(
            item["gt_ped_future"][0, 0], torch.tensor([2.2, -1.0])
        )
        self.assertEqual(int(item["ped_future_mask"].sum()), 3)
        self.assertTrue(bool(d[7]["ped_label_valid"]))
        self.assertFalse(any("mode" in k or k == "trajectory_speed_id" for k in item))
        bad = payload()
        del bad["episodes"][0]["people_xy"]
        with self.assertRaisesRegex(ValueError, "missing pedestrian GT"):
            PedestrianDataset(bad)
        bad = payload()
        bad["metadata"]["source_hz"] = 25
        with self.assertRaisesRegex(ValueError, "clocks"):
            PedestrianDataset(bad)

    def test_empty_people_are_valid_negatives(self):
        p = payload()
        ep = p["episodes"][0]
        ep["people_xy"] = torch.empty(8, 0, 2)
        ep["people_id"] = torch.empty(0, dtype=torch.long)
        ep["people_visible"] = torch.empty(8, 0, dtype=torch.bool)
        sample = PedestrianDataset(p)[0]
        self.assertTrue(sample["ped_label_valid"])
        self.assertFalse(sample["ped_future_mask"].any())
        module = VisualPedestrianInteraction(token_dim=16, heads=2)
        pred = torch.zeros(1, 4, 24, 2, requires_grad=True)
        exist = torch.zeros(1, 4, requires_grad=True)
        regression, bce = position_only_losses(
            module,
            pred,
            exist,
            sample["gt_ped_future"][None],
            sample["ped_future_mask"][None],
            torch.tensor([True]),
        )
        self.assertEqual(float(regression), 0.0)
        bce.backward()
        self.assertTrue(bool((exist.grad > 0).all()))
        exist.grad = None
        _, skipped = position_only_losses(
            module,
            pred,
            exist,
            sample["gt_ped_future"][None],
            sample["ped_future_mask"][None],
            torch.tensor([False]),
        )
        skipped.backward()
        self.assertEqual(float(exist.grad.abs().sum()), 0.0)

    def test_permutation_matching_and_mask(self):
        m = VisualPedestrianInteraction(token_dim=16, heads=2)
        pred = torch.randn(1, 4, 24, 2, requires_grad=True)
        target = pred.detach().clone()
        mask = torch.ones(1, 4, 24, dtype=torch.bool)
        exist = torch.zeros(1, 4)
        target = target[:, [2, 0, 3, 1]]
        loss, _ = position_only_losses(
            m, pred, exist, target, mask, torch.tensor([True])
        )
        self.assertEqual(float(loss), 0.0)
        mask[:, :, 10:] = False
        target[:, :, 10:] = float("nan")
        loss, _ = position_only_losses(
            m, pred, exist, target, mask, torch.tensor([True])
        )
        self.assertEqual(float(loss), 0.0)

    def test_both_gradient_paths_and_no_gt_inference(self):
        m = TinyPolicy()
        configure_training(m)
        self.assertFalse(any("mode" in name for name, _ in m.named_parameters()))
        batch = default_collate([PedestrianDataset(payload())[0]])
        losses = training_losses(m, batch)
        losses["ped_current"].backward()
        self.assertGreater(float(m.pedestrian_interaction.ped_queries.grad.norm()), 0.0)
        self.assertGreater(
            float(m.pedestrian_interaction.ped_current_head[0].weight.grad.norm()), 0.0
        )
        self.assertGreater(float(m.rgbd_encoder.project_layer.weight.grad.norm()), 0.0)
        self.assertGreater(
            float(m.rgbd_encoder.former_net.layers[0].weight.grad.norm()), 0.0
        )
        self.assertIsNone(m.rgbd_encoder.frozen.weight.grad)
        m.zero_grad(set_to_none=True)
        training_losses(m, batch)["flow"].backward()
        self.assertGreater(float(m.pedestrian_interaction.ped_queries.grad.norm()), 0.0)
        self.assertIsNone(m.pedestrian_interaction.ped_exist_head.weight.grad)
        self.assertGreater(float(m.pedestrian_position.grad.norm()), 0.0)
        self.assertGreater(float(m.action_head.weight.grad.norm()), 0.0)
        m.eval()
        inputs = prepare_inputs(batch, 5.0)
        with torch.no_grad():
            rgbd, goal, interaction, _, _ = encode_observation(m, *inputs)
            x = torch.randn(1, 24, 3)
            t = torch.tensor([5.0])
            first = predict_velocity(m, x, t, rgbd, goal, interaction)
            altered = predict_velocity(
                m, x, t, rgbd, goal, torch.zeros_like(interaction)
            )
        self.assertGreater(float((first - altered).norm()), 0.0)
        with patch.object(
            m.pedestrian_interaction, "forward", wraps=m.pedestrian_interaction.forward
        ) as forward:
            trajectories, actions = generate_from_inputs(m, *inputs, candidates=3)
            self.assertEqual(forward.call_count, 1)
        self.assertEqual(tuple(trajectories.shape), (1, 3, 24, 3))
        self.assertTrue(bool(torch.isfinite(actions).all()))
        buffer = io.BytesIO()
        torch.save(m.state_dict(), buffer)
        buffer.seek(0)
        other = TinyPolicy()
        other.load_state_dict(torch.load(buffer, weights_only=True))
        other.eval()
        noise = torch.randn(1, 24, 3)
        torch.testing.assert_close(
            generate_from_inputs(m, *inputs, initial_noise=noise)[0],
            generate_from_inputs(other, *inputs, initial_noise=noise)[0],
        )

    def test_official_initialization_rejects_categorical_weights(self):
        m = TinyPolicy()
        state = {
            k: v
            for k, v in m.state_dict().items()
            if not k.startswith("pedestrian_interaction.")
            and k != "pedestrian_position"
        }
        state["pixel_aux_head.weight"] = torch.randn(1, 16)
        report = load_pretrained(m, {"model": state})
        self.assertEqual(report["removed_legacy"], ["pixel_aux_head.weight"])
        with self.assertRaisesRegex(ValueError, "Categorical/K1"):
            load_pretrained(
                m, {"model": {**state, "mode_embedding.weight": torch.randn(1, 16)}}
            )
        state["unknown.weight"] = torch.randn(1)
        with self.assertRaises(ValueError):
            load_pretrained(m, {"model": state})

    def test_auxiliary_loss_and_gradients_match_microbatch_accumulation(self):
        module = VisualPedestrianInteraction(token_dim=16, heads=2)
        prediction = torch.randn(4, 4, 24, 2, requires_grad=True)
        existence = torch.randn(4, 4, requires_grad=True)
        target = torch.randn_like(prediction)
        mask = torch.zeros(4, 4, 24, dtype=torch.bool)
        mask[0, 0, :8] = True  # one person, truncated future
        mask[1] = True  # four people
        valid = torch.tensor([True, True, True, False])  # empty scene, unlabeled
        full = position_only_losses(module, prediction, existence, target, mask, valid)
        full_grads = torch.autograd.grad(sum(full), (prediction, existence))
        micro = [prediction.sum() * 0.0, existence.sum() * 0.0]
        for start, end in ((0, 1), (1, 3), (3, 4)):
            losses = position_only_losses(
                module,
                prediction[start:end],
                existence[start:end],
                target[start:end],
                mask[start:end],
                valid[start:end],
            )
            for i, loss in enumerate(losses):
                micro[i] = micro[i] + loss * (end - start) / 4
        for whole, accumulated in zip(full, micro):
            torch.testing.assert_close(whole, accumulated)
        micro_grads = torch.autograd.grad(sum(micro), (prediction, existence))
        for whole, accumulated in zip(full_grads, micro_grads):
            torch.testing.assert_close(whole, accumulated)
        self.assertEqual(float(full_grads[0][3].abs().sum()), 0.0)
        self.assertEqual(float(full_grads[1][3].abs().sum()), 0.0)
        self.assertGreater(float(full_grads[1][2].abs().sum()), 0.0)

    def test_fixed_validation_covers_scenes_without_episode_leakage(self):
        from CrowdSim.flux.train_modeless_pedestrian import (
            split_episodes,
            validation_subset,
        )

        groups = ["warehouse"] * 4 + ["hospital"] * 4 + ["office"] * 4
        index = torch.tensor([[ep, step] for ep in range(12) for step in range(10)])
        train, val = split_episodes(index, 0.25, 42, groups)
        self.assertFalse(set(index[train, 0].tolist()) & set(index[val, 0].tolist()))
        subset = validation_subset(index, val, groups, 8, 123)
        self.assertEqual(len(subset), 8)
        self.assertEqual(len(set(subset)), 8)
        self.assertEqual({groups[int(index[i, 0])] for i in subset}, set(groups))
        self.assertEqual(subset, validation_subset(index, val, groups, 8, 123))
        self.assertEqual(val, validation_subset(index, val, groups, 0, 123))
        with self.assertRaisesRegex(ValueError, "every scene"):
            validation_subset(index, val, groups, 2, 123)

    def test_scene_groups_survive_shard_join(self):
        shards = [payload(), payload()]
        paths = [
            Path("navdp_offline_Hospital_speed_1p00_000.pt"),
            Path("navdp_offline_Office_speed_1p00_000.pt"),
        ]
        dataset = PedestrianDataset(PedestrianDataset._join_shards(shards, paths))
        self.assertEqual(
            dataset.validation_groups,
            ["navdp_offline_Hospital", "navdp_offline_Office"],
        )

    def test_diagnostic_records_use_fixed_held_out_ids(self):
        from CrowdSim.flux.pedestrian_diagnostics import (
            collect_diagnostics,
            select_diagnostic_ids,
        )

        dataset = PedestrianDataset(payload())
        ids = select_diagnostic_ids(dataset, [0, 1, 2])
        self.assertEqual(ids, [0])
        result = collect_diagnostics(TinyPolicy(), dataset, ids, 50)
        self.assertEqual(result["step"], 50)
        self.assertEqual(result["split"], "held_out_validation")
        row = result["samples"][0]
        self.assertEqual(row["sample_id"], 0)
        self.assertEqual(row["matches"][0]["person_id"], 42)
        self.assertEqual(row["matches"][0]["valid_steps"], 7)
        torch.testing.assert_close(
            torch.tensor(row["matches"][0]["gt"]), dataset[0]["gt_ped_future"][0, :7]
        )

    def test_delta_targets_use_fixed_camera_and_include_current(self):
        data = PedestrianDataset(payload(stride=2))
        item = data[0]
        torch.testing.assert_close(item["gt_ped_current"][0], torch.tensor([2.0, -1.0]))
        torch.testing.assert_close(
            item["gt_ped_delta"][0, 0], torch.tensor([0.2, 0.0]), atol=1e-6, rtol=0
        )
        reconstructed = item["gt_ped_current"][:, None] + item["gt_ped_delta"].cumsum(1)
        torch.testing.assert_close(
            reconstructed[item["ped_future_mask"]],
            item["gt_ped_future"][item["ped_future_mask"]],
        )
        stationary = payload()
        ep = stationary["episodes"][0]
        ep["people_xy"][:] = ep["people_xy"][0].clone()
        ep["world_camera_yaw"][1:] = 0.0  # robot rotates after the observation
        sample = PedestrianDataset(stationary)[0]
        self.assertEqual(float(sample["gt_ped_delta"].abs().max()), 0.0)
        self.assertFalse(sample["ped_delta_mask"][0, 7:].any())

    def test_current_only_terminal_sample_still_supervises(self):
        sample = PedestrianDataset(payload())[7]
        self.assertTrue(sample["ped_label_valid"])
        self.assertTrue(sample["ped_current_mask"].any())
        self.assertFalse(sample["ped_future_mask"].any())
        model = TinyPolicy()
        configure_training(model)
        losses = training_losses(model, default_collate([sample]))
        self.assertGreater(float(losses["ped_current"].detach()), 0.0)
        self.assertNotIn("ped_future", losses)
        self.assertEqual(float(losses["ped_delta"].detach()), 0.0)
        losses["ped_current"].backward()
        self.assertGreater(
            float(model.pedestrian_interaction.ped_queries.grad.norm()), 0.0
        )

    def test_delta_head_integrates_and_receives_motion_gradients(self):
        model = TinyPolicy()
        configure_training(model)
        batch = default_collate([PedestrianDataset(payload())[0]])
        _, _, _, prediction, _ = encode_observation(model, *prepare_inputs(batch, 5.0))
        torch.testing.assert_close(
            prediction["future"],
            prediction["current"][:, :, None] + prediction["delta"].cumsum(2),
        )
        self.assertEqual(float(prediction["delta"].detach().abs().sum()), 0.0)
        training_losses(model, batch)["ped_delta"].backward()
        self.assertGreater(
            float(model.pedestrian_interaction.ped_delta_head[-1].weight.grad.norm()),
            0.0,
        )

    def test_future_is_used_for_assignment_but_has_no_regression_gradient(self):
        module = VisualPedestrianInteraction(token_dim=16, heads=2)
        _, prediction, exist, _ = module(torch.randn(1, 8, 16))
        prediction["future"].retain_grad()
        batch = default_collate([PedestrianDataset(payload())[0]])
        losses = module.matched_losses(
            prediction,
            exist,
            batch["gt_ped_future"],
            batch["ped_future_mask"],
            batch["ped_label_valid"],
            batch["gt_ped_current"],
            batch["ped_current_mask"],
            batch["gt_ped_delta"],
            batch["ped_delta_mask"],
        )
        self.assertEqual(set(losses), {"ped_current", "ped_delta", "ped_exist"})
        sum(losses.values()).backward()
        self.assertIsNone(prediction["future"].grad)
        self.assertGreater(float(module.ped_current_head[-1].weight.grad.norm()), 0.0)
        self.assertGreater(float(module.ped_delta_head[-1].weight.grad.norm()), 0.0)

    def test_motion_metrics_separate_origin_bias_and_zero_motion(self):
        from CrowdSim.flux.pedestrian_diagnostics import motion_metrics

        origin = torch.tensor([0.0, 0.0])
        gt = torch.tensor([[1.0, 0.0], [2.0, 0.0]])
        stopped = motion_metrics(origin, origin.expand(2, -1), origin, gt, 0.16)
        self.assertEqual(stopped["ade_gain_over_stationary_m"], 0.0)
        self.assertEqual(stopped["motion_ade_m"], stopped["zero_motion_ade_m"])
        biased_origin = torch.tensor([10.0, 5.0])
        moving = motion_metrics(biased_origin, biased_origin + gt, origin, gt, 0.16)
        self.assertEqual(moving["motion_ade_m"], 0.0)
        self.assertEqual(moving["delta_rmse_m"], 0.0)
        self.assertTrue(moving["moving"])

    def test_pedestrian_only_never_runs_robot_or_interaction(self):
        from CrowdSim.flux.models.modeless_policy import pedestrian_losses
        from CrowdSim.flux.pedestrian_diagnostics import collect_diagnostics
        from CrowdSim.flux.train_modeless_pedestrian import validate
        from CrowdSim.utils.config_loader import load_config

        dataset = PedestrianDataset(payload())
        batch = default_collate([dataset[0]])
        model = TinyPolicy()
        params = configure_training(model, pedestrian_only=True)
        frozen = {k: v.clone() for k, v in model.action_head.state_dict().items()}
        self.assertFalse(any(p.requires_grad for p in model.decoder.parameters()))
        self.assertFalse(
            hasattr(model.pedestrian_interaction, "interaction_transformer")
        )
        self.assertFalse(hasattr(model.pedestrian_interaction, "goal_projection"))
        with (
            patch.object(
                model.decoder,
                "forward",
                side_effect=AssertionError("Robot decoder executed"),
            ),
            patch.object(
                model.point_encoder,
                "forward",
                side_effect=AssertionError("Goal encoder executed"),
            ),
        ):
            no_robot_targets = {
                k: v for k, v in batch.items() if k != "camera_local_actions"
            }
            losses = pedestrian_losses(model, no_robot_targets)
            self.assertEqual(set(losses), {"ped_current", "ped_delta", "ped_exist"})
            sum(losses.values()).backward()
            self.assertGreater(
                float(model.pedestrian_interaction.ped_queries.grad.norm()), 0.0
            )
            torch.optim.AdamW(params, lr=1e-4).step()
            for key, value in frozen.items():
                torch.testing.assert_close(value, model.action_head.state_dict()[key])
            config = load_config(
                Path(__file__).resolve().parents[2]
                / "CrowdSim/config/train/flux_modeless_pedestrian.yaml"
            )
            config["train"]["pedestrian_only"] = True
            with patch(
                "CrowdSim.flux.train_modeless_pedestrian.generate_trajectories",
                side_effect=AssertionError("Robot generation executed"),
            ):
                metrics = validate(
                    model, [no_robot_targets], config, torch.device("cpu")
                )
            self.assertNotIn("flow", metrics)
            self.assertNotIn("ade", metrics)
            self.assertEqual(
                len(collect_diagnostics(model, dataset, [0], 1)["samples"]), 1
            )

    def test_direct_memory_layout_preserves_flux_prefix(self):
        model = TinyPolicy().eval()
        model.cond_pos_embed = Positions(16, 132)
        rgbd = torch.randn(2, 128, 16)
        goal = torch.randn(2, 1, 16)
        ped, _prediction, _exist, memory = model.pedestrian_interaction(rgbd)
        torch.testing.assert_close(memory, ped)
        self.assertEqual(tuple(memory.shape), (2, 4, 16))
        self.assertFalse(
            any(
                "interaction_transformer" in k or "goal_projection" in k
                for k in model.state_dict()
            )
        )
        captured = []

        def inspect(module, args, kwargs):
            captured.append(kwargs["memory"].detach())

        handle = model.decoder.register_forward_pre_hook(inspect, with_kwargs=True)
        with torch.no_grad():
            predict_velocity(
                model, torch.randn(2, 24, 3), torch.tensor([5.0]), rgbd, goal, memory
            )
        handle.remove()
        self.assertEqual(tuple(captured[0].shape), (2, 136, 16))
        torch.testing.assert_close(
            captured[0][:, 132:], memory + model.pedestrian_position
        )
        positions = model.cond_pos_embed(torch.empty(2, 132, 16))
        torch.testing.assert_close(
            captured[0][:, 1:4] - positions[:, 1:4], goal.expand(-1, 3, -1)
        )
        torch.testing.assert_close(captured[0][:, 4:132] - positions[:, 4:132], rgbd)

    def test_existence_probability_does_not_change_condition_or_actions(self):
        model = TinyPolicy().eval()
        batch = default_collate([PedestrianDataset(payload())[0]])
        inputs = prepare_inputs(batch, 5.0)
        noise = torch.randn(1, 24, 3)
        with torch.no_grad():
            model.pedestrian_interaction.ped_exist_head.weight.zero_()
            model.pedestrian_interaction.ped_exist_head.bias.fill_(-20.0)
            low = generate_from_inputs(model, *inputs, initial_noise=noise)[0]
            model.pedestrian_interaction.ped_exist_head.bias.fill_(20.0)
            high = generate_from_inputs(model, *inputs, initial_noise=noise)[0]
        torch.testing.assert_close(low, high)
        configure_training(model)
        model.zero_grad(set_to_none=True)
        training_losses(model, batch)["ped_exist"].backward()
        self.assertGreater(
            float(model.pedestrian_interaction.ped_exist_head.weight.grad.norm()), 0.0
        )

    def test_velocity_loss_uses_dt_without_changing_prediction_units(self):
        module = VisualPedestrianInteraction(token_dim=16, heads=2)
        current = torch.zeros(1, 4, 2, requires_grad=True)
        delta = torch.full((1, 4, 24, 2), 0.01, requires_grad=True)
        prediction = {
            "current": current,
            "delta": delta,
            "future": current[:, :, None] + delta.cumsum(2),
        }
        target = torch.zeros_like(delta)
        mask = torch.zeros(1, 4, 24, dtype=torch.bool)
        mask[0, 0, 0] = True

        def loss():
            return module.matched_losses(
                prediction,
                torch.zeros(1, 4),
                target,
                mask,
                torch.tensor([True]),
                torch.zeros_like(current),
                mask.any(-1),
                target,
                mask,
            )["ped_delta"]

        raw = loss()
        raw_gradient = torch.autograd.grad(raw, delta, retain_graph=True)[0]
        module.configure_loss(
            delta_units="velocity", prediction_dt=0.16, delta_beta=0.5
        )
        scaled = loss()
        scaled_gradient = torch.autograd.grad(scaled, delta)[0]
        torch.testing.assert_close(scaled, raw * 78.125)
        torch.testing.assert_close(scaled_gradient, raw_gradient * 78.125)
        torch.testing.assert_close(
            prediction["future"], current[:, :, None] + delta.cumsum(2)
        )
        with self.assertRaises(ValueError):
            module.configure_loss(prediction_dt=0.0)

    def test_training_entry_and_resume(self):
        from CrowdSim.flux import train_modeless_pedestrian as trainer
        from CrowdSim.utils.config_loader import load_config

        root = Path(__file__).resolve().parents[2]
        config = load_config(
            root / "CrowdSim/config/train/flux_modeless_pedestrian.yaml"
        )
        config.update(device="cpu", pretrained_checkpoint=None)
        config["train"].update(
            epochs=1,
            batch_size=2,
            num_workers=0,
            validation_candidates=1,
            validation_batches=1,
            gradient_accumulation_steps=3,
        )
        p = payload(T=4)
        p["episodes"].append(copy.deepcopy(p["episodes"][0]))
        p["sample_index"] = torch.tensor([[0, 0], [0, 1], [0, 2], [1, 0], [1, 1]])
        p["camera_point_goal"] = torch.ones(5, 3)
        p["camera_local_actions"] = torch.zeros(5, 24, 3)
        dataset = PedestrianDataset(p)
        with tempfile.TemporaryDirectory() as directory:
            config["output_dir"] = directory
            with (
                patch.object(trainer, "PedestrianDataset", return_value=dataset),
                patch.object(
                    trainer,
                    "create_modeless_policy",
                    side_effect=lambda *a, **k: TinyPolicy(),
                ),
            ):
                run = trainer.train(config)
                self.assertTrue((run / "last.pt").is_file())
                self.assertTrue((run / "best.pt").is_file())
                config["train"]["epochs"] = 2
                trainer.train(config, run / "last.pt")
                saved = torch.load(str(run / "last.pt"), weights_only=False)
                self.assertEqual(saved["epoch"], 2)
                self.assertEqual(saved["global_step"], 2)
                saved.pop("training_contract")
                torch.save(saved, str(run / "legacy.pt"))
                with self.assertRaisesRegex(ValueError, "training contract"):
                    trainer.train(config, run / "legacy.pt")


if __name__ == "__main__":
    unittest.main()
