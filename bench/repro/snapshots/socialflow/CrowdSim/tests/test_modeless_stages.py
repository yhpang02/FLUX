import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch.utils.data import default_collate

from CrowdSim.flux.models.modeless_contract import verify_modeless
from CrowdSim.flux.models.modeless_policy import configure_training, training_losses
from CrowdSim.navdp.pedestrian_dataset import PedestrianDataset
from CrowdSim.tests.test_modeless_pedestrian import TinyPolicy, payload
from CrowdSim.utils.config_loader import load_config

ROOT = Path(__file__).resolve().parents[2]


class StageTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_b1_freezes_all_perception_then_b2_unfreezes(self):
        m = TinyPolicy()
        params = configure_training(m, freeze_pedestrians=True)
        before = {
            k: v.clone()
            for k, v in m.state_dict().items()
            if k.startswith(("rgbd_encoder.", "pedestrian_interaction."))
        }
        batch = default_collate([PedestrianDataset(payload())[0]])
        losses = training_losses(m, batch, supervise_pedestrians=False)
        self.assertEqual(set(losses), {"flow"})
        losses["flow"].backward()
        self.assertIsNone(m.pedestrian_interaction.ped_queries.grad)
        self.assertIsNone(m.rgbd_encoder.project_layer.weight.grad)
        self.assertGreater(float(m.action_head.weight.grad.norm()), 0.0)
        torch.optim.AdamW(params, lr=1e-3).step()
        for k, v in before.items():
            torch.testing.assert_close(v, m.state_dict()[k], rtol=0, atol=0)
        configure_training(m)
        self.assertTrue(m.pedestrian_interaction.ped_queries.requires_grad)
        self.assertTrue(m.rgbd_encoder.project_layer.weight.requires_grad)
        self.assertTrue(verify_modeless(m, batch)["modeless"])
        with self.assertRaises(ValueError):
            verify_modeless(m, {**batch, "trajectory_mode_id": torch.zeros(1)})

    def test_mid_epoch_resume_matches_uninterrupted_with_workers(self):
        from CrowdSim.flux import train_modeless_pedestrian as trainer
        from CrowdSim.flux.training.staged_checkpoint import save_checkpoint

        data = payload(T=8)
        data["episodes"] *= 3
        data["sample_index"] = torch.tensor(
            [[e, t] for e in range(3) for t in range(8)]
        )
        data["camera_point_goal"] = torch.ones(24, 3)
        data["camera_local_actions"] = torch.zeros(24, 24, 3)
        dataset = PedestrianDataset(data)
        config = load_config(
            ROOT / "CrowdSim/config/train/flux_modeless_pedestrian.yaml"
        )
        config.update(device="cpu", pretrained_checkpoint=None)
        config["train"].update(
            epochs=1,
            batch_size=2,
            num_workers=1,
            validation_candidates=1,
            validation_batches=1,
            gradient_accumulation_steps=2,
            checkpoint_every_steps=1,
        )

        class Stop(Exception):
            pass

        def interrupt(path, **kwargs):
            save_checkpoint(path, **kwargs)
            if not kwargs["epoch_complete"]:
                raise Stop()

        with tempfile.TemporaryDirectory() as tmp:
            with (
                patch.object(trainer, "PedestrianDataset", return_value=dataset),
                patch.object(
                    trainer,
                    "create_modeless_policy",
                    side_effect=lambda *a, **k: TinyPolicy(),
                ),
            ):
                config["output_dir"] = str(Path(tmp) / "baseline")
                full = trainer.train(copy.deepcopy(config))
                full_state = torch.load(str(full / "last.pt"), weights_only=False)
                config["output_dir"] = str(Path(tmp) / "recovery")
                with patch.object(trainer, "save_checkpoint", side_effect=interrupt):
                    with self.assertRaises(Stop):
                        trainer.train(copy.deepcopy(config))
                checkpoint = next((Path(tmp) / "recovery").glob("*/last.pt"))
                resumed = trainer.train(copy.deepcopy(config), checkpoint)
                recovered = torch.load(str(resumed / "last.pt"), weights_only=False)
                self.assertEqual(full_state["global_step"], recovered["global_step"])
                for key, value in full_state["model"].items():
                    torch.testing.assert_close(
                        value, recovered["model"][key], rtol=0, atol=0
                    )

    def test_pipeline_inherits_only_selected_stage_checkpoints(self):
        from CrowdSim.flux import train_modeless_stages as pipeline

        config = load_config(ROOT / "CrowdSim/config/train/flux_staged_training.yaml")
        config["pretrained_checkpoint"] = "original.ckpt"
        calls = []
        with tempfile.TemporaryDirectory() as tmp:

            def fake_train(stage_config, resume, on_run_start):
                calls.append(copy.deepcopy(stage_config))
                run = Path(stage_config["output_dir"]) / "run"
                run.mkdir(parents=True)
                on_run_start(run)
                torch.save(
                    {"validation": {"ped_moving_stationary_gain_m": 0.1}},
                    str(run / "best.pt"),
                )
                return run

            with patch.object(pipeline, "train", side_effect=fake_train):
                root = pipeline.run_stages(config, Path(tmp) / "pipeline")
            self.assertEqual(calls[0]["pretrained_checkpoint"], "original.ckpt")
            self.assertEqual(
                calls[1]["pretrained_checkpoint"], str(root / "A/run/best.pt")
            )
            self.assertEqual(
                calls[2]["pretrained_checkpoint"], str(root / "B1/run/best.pt")
            )
            self.assertTrue(calls[0]["train"]["pedestrian_only"])
            self.assertTrue(calls[1]["train"]["generator_only"])
            self.assertFalse(calls[2]["train"]["generator_only"])


if __name__ == "__main__":
    unittest.main()
