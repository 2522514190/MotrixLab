# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

import math

import pytest
import torch

from motrix_envs.locomotion.wbt.mdp.sbto005_task import TaskState


@pytest.fixture
def scene():
    names = ("pelvis", "torso_link", "right_wrist_yaw_link", "left_wrist_yaw_link")
    n = 3
    state = TaskState.create(torch.tensor([1.0, 0.0, 0.14]), n, names)
    identity = torch.tensor([0.0, 0.0, 0.0, 1.0])
    sim = {
        "object_pos": torch.tensor([[0.0, 0.0, 0.14], [0.4, 0.0, 0.60], [1.0, 0.0, 0.14]]),
        "object_quat": identity.repeat(n, 1),
        "object_lin_vel": torch.zeros(n, 3),
        "tracked_body_pos": torch.zeros(n, len(names), 3),
        "tracked_body_quat": identity.repeat(n, len(names), 1),
        "hand_box_contact_points": torch.zeros(n, 2, 25),
    }
    sim["tracked_body_pos"][:, 0] = torch.tensor([0.38, 0.0, 0.75])
    state.reset(torch.arange(n), sim["object_pos"])
    return state, sim


def test_partial_reset_preserves_other_lanes(scene):
    state, sim = scene
    assert state.has_lifted.tolist() == [False, True, True]
    assert state.has_placed.tolist() == [False, False, True]
    state.update(sim)
    sim["object_pos"][2] = sim["object_pos"][0]
    state.reset(torch.tensor([2]), sim["object_pos"])
    assert state.has_lifted.tolist() == [False, True, False]
    assert not state.has_placed.any()
    assert state.lift_steps.tolist() == [0, 1, 0]
    assert not state.place_steps.any()


def test_milestones_require_consecutive_valid_steps_and_latch(scene):
    state, sim = scene
    box = sim["object_pos"]
    box[0, 2] = 0.40
    for _ in range(4):
        state.update(sim)
    box[0, 2] = 0.38
    state.update(sim)
    box[0, 2] = 0.40
    for _ in range(4):
        state.update(sim)
    assert not state.has_lifted[0]
    state.update(sim)
    assert state.has_lifted[0]
    box[0] = state.goal_pos
    sim["object_lin_vel"][0, 0] = 0.21
    state.update(sim)
    assert state.place_steps[0] == 0
    sim["object_lin_vel"].zero_()
    for _ in range(9):
        state.update(sim)
    sim["object_quat"][0] = torch.tensor([1.0, 0.0, 0.0, 0.0])
    state.update(sim)
    sim["object_quat"][0] = sim["object_quat"][1]
    for _ in range(9):
        state.update(sim)
    assert not state.has_placed[0]
    state.update(sim)
    assert state.has_placed[0]
    box[0, 0] += 0.2
    state.update(sim)
    assert state.has_placed[0] and state.has_lifted[0]
    assert state.rewards(sim)[0, [0, 1, 2, 3, 5]].eq(0).all()


def test_palm_distance_uses_box_frame_and_wrist_offset(scene):
    state, sim = scene
    # Rotate the box by 90 degrees around Z, leaving the wrists unrotated.
    sim["object_quat"][0] = torch.tensor([0.0, 0.0, 0.5**0.5, 0.5**0.5])
    wrists = sim["tracked_body_pos"][0, 2:]
    wrists[0] = torch.tensor([-0.075, -0.1525, 0.17])
    wrists[1] = torch.tensor([-0.075, 0.1525, 0.22])
    assert state.rewards(sim)[0, 0].item() == pytest.approx(1.0)
    wrists[:, 2] = 0.31
    expected = 0.5 + 0.25 * (math.exp(-0.08 / 0.3) + math.exp(-1))
    assert state.rewards(sim)[0, 0].item() == pytest.approx(expected)


def test_lift_and_release_ignore_stale_contact_slots(scene):
    state, sim = scene
    report = sim["hand_box_contact_points"]
    report[..., 1::6] = 10.0
    result = state.rewards(sim)
    assert result[1, 1] == 0 and result[2, 5] == 1
    report[:, 0, 0] = 1
    assert state.rewards(sim)[1, 1] == 0
    report[:, 1, 0] = 2
    report[:, 1, 1] = 0.6
    report[:, 1, 7] = 0.4
    result = state.rewards(sim)
    assert result[1, 1].item() == pytest.approx(0.5)
    assert result[2, 5].item() == pytest.approx(math.exp(-5.5))
    assert not result[:2, 5].any()


def test_carry_air_gate_and_lowering_transition(scene):
    state, sim = scene
    sim["object_pos"][1, 2] = 0.14
    assert state.rewards(sim)[1, 2] == 0
    sim["object_pos"][1] = state.goal_pos
    result = state.rewards(sim)
    assert result[1, 2] == 1 and result[1, 3] == 0.5
    assert result[2, 2] == 0 and result[2, 3] > result[1, 3]


def test_representative_reach_carry_release_order(scene):
    state, sim = scene
    report = sim["hand_box_contact_points"]
    report[1, :, 0] = 1
    report[1, :, 1] = 15.0
    result = state.rewards(sim)
    assert result[1, 2].item() == pytest.approx(0.6 * math.exp(-1) + 0.4 * math.exp(-4))
    task = result[:, :5] @ torch.tensor([2.0, 3.0, 3.5, 7.5, 2.0])
    # Compare representative frames at equal tracking score, including a full two-hand grasp during carry.
    for scale in (0.0, 0.35, 0.5, 0.7, 1.0):
        scores = scale * task + torch.tensor([0.0, 4.0, 0.0]) + 4.5 * result[:, 5]
        assert scores[0] < scores[1] < scores[2]
