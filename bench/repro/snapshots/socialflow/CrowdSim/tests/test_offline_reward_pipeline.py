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

"""CPU-only tests for offline interaction mining and scripted preferences."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from CrowdSim.pref.build_offline_preferences import SCHEMA, build_preferences
from CrowdSim.pref.offline_reward_model import OfflineRewardModel
from CrowdSim.pref.script_teacher import (
    ViewClearanceTeacher,
    ViewClearanceTeacherConfig,
)


def _teacher() -> ViewClearanceTeacher:
    return ViewClearanceTeacher(ViewClearanceTeacherConfig(
        horizontal_fov_deg=90.0,
        max_view_distance_m=5.0,
        interaction_distance_m=3.0,
        min_interaction_fraction=0.25,
        min_distance_change_m=0.05,
        camera_mount_pos=(0.0, 0.0, 0.0),
    ))


def test_teacher_uses_camera_field_of_view_and_prefers_clearance():
    teacher = _teacher()
    robot = np.zeros((4, 2), dtype=np.float32)
    yaw = np.zeros(4, dtype=np.float32)
    near = np.zeros((4, 2, 2), dtype=np.float32)
    near[:, 0, 0] = np.linspace(1.0, 1.4, 4)  # visible, in front
    near[:, 1, 0] = -0.2                       # behind, must be ignored
    far = near.copy()
    far[:, 0, 0] += 1.2

    near_result = teacher.evaluate(robot, yaw, near)
    far_result = teacher.evaluate(robot, yaw, far)
    assert near_result.is_interaction
    assert far_result.is_interaction
    assert np.all(near_result.visible_count == 1)
    assert far_result.score > near_result.score
    np.testing.assert_allclose(
        near_result.nearest_visible_distance, near[:, 0, 0], atol=1e-6
    )


def _episode(distance: float, length: int = 24) -> dict:
    robot = np.zeros((length, 2), dtype=np.float32)
    yaw = np.zeros(length, dtype=np.float32)
    humans = np.zeros((length, 1, 2), dtype=np.float32)
    humans[:, 0, 0] = distance + 0.35 * np.sin(np.linspace(0, 2 * np.pi, length))
    return {
        "obs": torch.randn(length, 10),
        "action": torch.randn(length, 2),
        "depth": torch.rand(length, 8, 8),
        "world": {
            "robot_xy": robot,
            "yaw": yaw,
            "goal_xy": np.tile(np.asarray([8.0, 0.0], dtype=np.float32), (length, 1)),
            "hum_xys": humans,
        },
    }


def test_build_preferences_pairs_only_interactions_and_splits_by_episode(tmp_path: Path):
    raw_path = tmp_path / "raw.pt"
    torch.save({
        "episodes": [_episode(value) for value in (0.9, 1.2, 1.5, 1.8, 2.1, 2.5)],
        "meta": {"camera_mount_pos": [0.0, 0.0, 0.0]},
    }, raw_path)
    dataset = build_preferences(
        [raw_path], teacher_config=_teacher().config,
        segment_steps=4, frame_stride=1, window_stride=4,
        max_clips=100, max_pairs=100, depth_size=8,
        val_ratio=0.25, score_margin=0.02, seed=7,
    )
    assert dataset["metadata"]["schema"] == SCHEMA
    assert dataset["clips"]["obs"].shape[1:] == (4, 10)
    assert dataset["clips"]["depth"].shape[-2:] == (8, 8)
    assert (dataset["clips"]["interaction_fraction"] >= 0.25).all()
    assert set(dataset["pair_split"].tolist()) == {0, 1}

    scores = dataset["clips"]["teacher_score"]
    pairs, labels = dataset["pairs"], dataset["labels"]
    expected = (scores[pairs[:, 0]] > scores[pairs[:, 1]]).long()
    assert torch.equal(labels, expected)
    episode_ids = dataset["clips"]["episode_uid"]
    for split in (0, 1):
        clip_ids = torch.unique(pairs[dataset["pair_split"] == split])
        episode_splits = dataset["clips"]["split"][clip_ids]
        assert (episode_splits == split).all()
        assert len(torch.unique(episode_ids[clip_ids])) >= 2


def test_offline_reward_model_scores_fixed_length_clips():
    model = OfflineRewardModel(obs_dim=10, action_dim=2, max_len=16)
    score = model(
        torch.randn(3, 8, 10),
        torch.randn(3, 8, 2),
        torch.rand(3, 8, 16, 16),
    )
    assert score.shape == (3,)
    assert model.per_step(
        torch.randn(3, 8, 10),
        torch.randn(3, 8, 2),
        None,
    ).shape == (3, 8)
