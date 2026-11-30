# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Evaluate FLUX with the same CrowdSim loop, metrics, and MPC as NavDP."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Import the shared evaluator first: it establishes IsaacLab's required
# simulator-before-torch import order.
from CrowdSim.navdp.run_navdp_policy import evaluate  # noqa: E402
from CrowdSim.flux.models.official_policy import (
    OfficialFluxEvaluator,
    create_policy,
    load_strict,
)  # noqa: E402
from CrowdSim.fluxpref.reward_model import (  # noqa: E402
    load_goal_conditioned_reward_model,
)
from CrowdSim.utils.config_loader import cfg_path, load_config  # noqa: E402


def load_flux(checkpoint_path, device, model_config, rl_config):
    policy = create_policy(
        cfg_path(model_config.get("flux_root", "FLUX"), PROJECT_ROOT),
        device=str(device),
        integration_steps=int(
            model_config.get("integration_steps", model_config.get("cfm_steps", 5))
        ),
        normalization_config=(
            cfg_path(model_config["normalization_config"], PROJECT_ROOT)
            if model_config.get("normalization_config") else None
        ),
    ).to(device)
    tensors = load_strict(policy, checkpoint_path)
    policy.eval()
    selection_mode = str(model_config.get("selection_mode", "rule")).lower()
    supported_modes = {"rule", "reward_model", "rule_reward_model"}
    if selection_mode not in supported_modes:
        raise ValueError(
            f"model.selection_mode must be one of {sorted(supported_modes)}"
        )
    reward_checkpoint = model_config.get("reward_checkpoint")
    if selection_mode != "rule":
        if not reward_checkpoint:
            raise ValueError(
                f"model.selection_mode={selection_mode!r} requires "
                "model.reward_checkpoint"
            )
        from CrowdSim.fluxpref.labeling import TEACHER_SCHEMA

        scorer, reward_payload = load_goal_conditioned_reward_model(
            cfg_path(reward_checkpoint, PROJECT_ROOT),
            flux_root=cfg_path(model_config.get("flux_root", "FLUX"), PROJECT_ROOT),
            device=device,
            integration_steps=int(
                model_config.get(
                    "integration_steps", model_config.get("cfm_steps", 5)
                )
            ),
            normalization_config=(
                cfg_path(model_config["normalization_config"], PROJECT_ROOT)
                if model_config.get("normalization_config") else None
            ),
            expected_teacher_schema=TEACHER_SCHEMA,
        )
        scorer_label = (
            "goal-conditioned reward "
            f"(epoch={reward_payload.get('epoch')})"
        )
        reward_shaping = model_config.get("reward_shaping")
    else:
        scorer = None
        scorer_label = "navigation rule"
        reward_shaping = model_config.get("reward_shaping")
    return (
        OfficialFluxEvaluator(
            policy,
            float(rl_config["depth_max_range"]),
            scorer=scorer,
            reward_shaping=reward_shaping,
            selection_mode=selection_mode,
        ),
        f"official FLUX (generator={tensors}, scorer={scorer_label})",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="CrowdSim/config/eval/flux_benchmark.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--mode", choices=("eval", "gif"), default="eval")
    args = parser.parse_args()
    config_path = cfg_path(args.config, PROJECT_ROOT)
    checkpoint_path = cfg_path(args.checkpoint, PROJECT_ROOT)
    if not Path(checkpoint_path).is_file():
        raise FileNotFoundError(checkpoint_path)
    evaluate(
        load_config(config_path), checkpoint_path, args.mode,
        policy_loader=load_flux, policy_label="FLUX",
    )


if __name__ == "__main__":
    main()
