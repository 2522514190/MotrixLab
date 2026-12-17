# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

import os
from types import SimpleNamespace

import pytest
import torch

from motrix_envs.locomotion.wbt.g1 import sbto005_teacher as teacher
from motrix_envs.locomotion.wbt.mdp.sbto005_teacher import CONTACT_CHANNEL, hand_grasp_reward


@pytest.fixture(autouse=True)
def clean_config(monkeypatch):
    for name in list(os.environ):
        if name.startswith("MOTRIX_SBTO005_"):
            monkeypatch.delenv(name)
    monkeypatch.setattr(teacher, "_motion_path", lambda: "test.npz")


@pytest.mark.parametrize(
    "dr,prob,expected",
    [("0", None, 0), ("0.1", None, 0.5), ("0.1", "0", 0), ("0", "0.25", 0.25), ("0", "0.5", 0.5), ("0", "1", 1)],
)
def test_start_probability(monkeypatch, dr, prob, expected):
    monkeypatch.setenv(teacher.BOX_XY_DR_ENV_VAR, dr)
    if prob is not None:
        monkeypatch.setenv(teacher.START_FRAME_ZERO_PROB_ENV_VAR, prob)
    assert teacher.make_sbto005_teacher_cfg().commands.motion.start_at_timestep_zero_prob == expected


@pytest.mark.parametrize("prob", ["-0.1", "1.1", "nan", "inf", "bad"])
def test_invalid_probability(monkeypatch, prob):
    monkeypatch.setenv(teacher.START_FRAME_ZERO_PROB_ENV_VAR, prob)
    with pytest.raises(ValueError, match=teacher.START_FRAME_ZERO_PROB_ENV_VAR):
        teacher.make_sbto005_teacher_cfg()


@pytest.mark.parametrize("mode", [None, "binary", "grasp", "split"])
def test_existing_modes(monkeypatch, mode):
    if mode:
        monkeypatch.setenv(teacher.HAND_CONTACT_REWARD_ENV_VAR, mode)
    cfg = teacher.make_sbto005_teacher_cfg()
    assert cfg.hand_contact_switch_iteration is None
    assert not hasattr(cfg.rewards, "left_hand_contact_binary")
    assert hasattr(cfg.rewards, "left_hand_contact_height") == (mode == "split")
    assert cfg.rewards.left_hand_contact.component == ("force" if mode == "split" else "product")
    assert cfg.rewards.right_hand_contact.weight == 5
    query = "hand_box_contact_points" if mode in ("grasp", "split") else "hand_box_contact_forces"
    assert query in cfg.queries.data


@pytest.mark.parametrize("value", [None, "-1", "1.5", "abc", ""])
def test_invalid_switch(monkeypatch, value):
    monkeypatch.setenv(teacher.HAND_CONTACT_REWARD_ENV_VAR, "binary_to_grasp")
    if value is not None:
        monkeypatch.setenv(teacher.HAND_CONTACT_SWITCH_ITER_ENV_VAR, value)
    with pytest.raises(ValueError, match=teacher.HAND_CONTACT_SWITCH_ITER_ENV_VAR):
        teacher.make_sbto005_teacher_cfg()


def test_incompatible_curriculum(monkeypatch):
    monkeypatch.setenv(teacher.HAND_CONTACT_REWARD_ENV_VAR, "binary_to_grasp")
    monkeypatch.setenv(teacher.HAND_CONTACT_SWITCH_ITER_ENV_VAR, "0")
    monkeypatch.setenv(teacher.HAND_CONTACT_CURRICULUM_ENV_VAR, "0,100,2")
    with pytest.raises(ValueError, match="incompatible"):
        teacher.make_sbto005_teacher_cfg()


@pytest.mark.parametrize("weight", [5, 7])
def test_program_switch(monkeypatch, weight):
    monkeypatch.setenv(teacher.HAND_CONTACT_REWARD_ENV_VAR, "binary_to_grasp")
    monkeypatch.setenv(teacher.HAND_CONTACT_SWITCH_ITER_ENV_VAR, "30000")
    monkeypatch.setenv(teacher.HAND_CONTACT_WEIGHT_ENV_VAR, str(weight))
    cfg = teacher.make_sbto005_teacher_cfg()
    assert cfg.for_play().hand_contact_switch_iteration == 0
    assert "hand_box_contact_points" in cfg.queries.data
    names = ["left_hand_contact_binary", "right_hand_contact_binary", "left_hand_contact", "right_hand_contact"]
    weights = torch.tensor([getattr(cfg.rewards, name).weight for name in names])
    assert weights.tolist() == [weight] * 4
    env = object.__new__(teacher.Sbto005TeacherEnv)
    env._cfg = cfg
    env._hand_contact_weights = ()
    env.set_training_iteration(0)
    terms = [SimpleNamespace(name=name, index=i) for i, name in enumerate(names)]
    env._compiled_manager_program = SimpleNamespace(layout=SimpleNamespace(rewards=terms))
    monkeypatch.setattr(teacher.ManagerEnv, "_build_task_program", lambda self: SimpleNamespace(reward_weights=weights))
    program = env._build_task_program()
    for iteration in (0, 29999, 30000, 35000, 0):
        env.set_training_iteration(iteration)
        assert program.reward_weights.tolist() == (
            [weight, weight, 0, 0] if iteration < 30000 else [0, 0, weight, weight]
        )


def test_binary_points():
    data = torch.tensor([[0, 1], [0, 1], [0, 0], [0, 1]])
    motion = SimpleNamespace(
        steps=torch.arange(4)[:, None], clip=SimpleNamespace(extensions={CONTACT_CHANNEL: SimpleNamespace(data=data)})
    )
    points = torch.zeros(4, 2, 13)
    points[:, 0, 0] = torch.tensor([1, 2, 2, 0])
    points[:, 0, 1] = 1
    points[:, 0, 7] = 0.1
    ctx = SimpleNamespace(commands={"motion": motion}, sim={"hand_box_contact_points": points})
    assert hand_grasp_reward(ctx, 0, 0.5, "binary").tolist() == [0, 1, 0, 0]


@pytest.mark.parametrize(
    ("duration", "fraction", "expected"),
    [
        ("20000", "1", [0, 0, 1.25, 2.5, 3.75, 5, 5]),
        ("0", "0.6", [0, 3, 3, 3, 3, 3, 3]),
    ],
)
def test_resumed_hand_contact_mix(monkeypatch, duration, fraction, expected):
    monkeypatch.setenv(teacher.HAND_CONTACT_REWARD_ENV_VAR, "binary_to_grasp")
    monkeypatch.setenv(teacher.HAND_CONTACT_SWITCH_ITER_ENV_VAR, "70000")
    monkeypatch.setenv(teacher.HAND_CONTACT_BLEND_ITERS_ENV_VAR, duration)
    monkeypatch.setenv(teacher.HAND_CONTACT_GRASP_FRACTION_ENV_VAR, fraction)
    env = object.__new__(teacher.Sbto005TeacherEnv)
    env._cfg = teacher.make_sbto005_teacher_cfg()
    weights = torch.zeros(4)
    env._hand_contact_binary_weights = tuple(weights[:2])
    env._hand_contact_weights = tuple(weights[2:])
    for step, grasp in zip([69999, 70000, 75000, 80000, 85000, 90000, 100000], expected, strict=True):
        env.set_training_iteration(step)
        assert weights.tolist() == [5 - grasp, 5 - grasp, grasp, grasp]
    env._cfg = env.cfg.for_play()
    env.set_training_iteration(0)
    assert weights.tolist() == [5 - expected[-1]] * 2 + [expected[-1]] * 2


@pytest.mark.parametrize(
    ("name", "value"),
    [
        (teacher.HAND_CONTACT_BLEND_ITERS_ENV_VAR, "-1"),
        (teacher.HAND_CONTACT_GRASP_FRACTION_ENV_VAR, "nan"),
        (teacher.HAND_CONTACT_GRASP_FRACTION_ENV_VAR, "1.1"),
    ],
)
def test_invalid_mix(monkeypatch, name, value):
    monkeypatch.setenv(teacher.HAND_CONTACT_REWARD_ENV_VAR, "binary_to_grasp")
    monkeypatch.setenv(teacher.HAND_CONTACT_SWITCH_ITER_ENV_VAR, "70000")
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=name):
        teacher.make_sbto005_teacher_cfg()
