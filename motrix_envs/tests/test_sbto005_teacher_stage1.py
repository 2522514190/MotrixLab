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


@pytest.mark.parametrize("mode", [None, "binary", "grasp", "split", "hdmi"])
def test_existing_modes(monkeypatch, mode):
    if mode:
        monkeypatch.setenv(teacher.HAND_CONTACT_REWARD_ENV_VAR, mode)
    cfg = teacher.make_sbto005_teacher_cfg()
    assert cfg.hand_contact_switch_iteration is None
    assert not hasattr(cfg.rewards, "left_hand_contact_binary")
    assert hasattr(cfg.rewards, "left_hand_contact_height") == (mode == "split")
    assert cfg.rewards.left_hand_contact.component == ("force" if mode == "split" else "product")
    assert cfg.rewards.right_hand_contact.weight == (2 if mode == "hdmi" else 5)
    query = "hand_box_contact_points" if mode in ("grasp", "split", "hdmi") else "hand_box_contact_forces"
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


def test_physical_grasp_gate_replaces_reference():
    from motrix_envs.locomotion.wbt.mdp.sbto005_teacher import gated_grasp_reward

    report = torch.zeros(2, 2, 25)
    report[:, :, 0] = 1
    report[:, :, 1] = 15
    ctx = SimpleNamespace(
        sim={
            "hand_box_contact_points": report,
            "object_pos": torch.zeros(2, 3),
            "object_quat": torch.tensor([[0.0, 0.0, 0.0, 1.0]]).repeat(2, 1),
        }
    )
    for hand in [0, 1]:
        values = gated_grasp_reward(ctx, hand, 0.28, "product", torch.tensor([False, True]))
        assert values.tolist() == [1.0, 0.0]


def test_schedule_reaches_endpoints_and_keeps_hand_pair_separate(monkeypatch):
    monkeypatch.setenv(teacher.HAND_CONTACT_REWARD_ENV_VAR, "grasp")
    monkeypatch.setenv("MOTRIX_SBTO005_HAND_STATE_GATED", "1")
    monkeypatch.setenv("MOTRIX_SBTO005_BODY_TRACK_SCHEDULE", "10,20,1,0.3")
    monkeypatch.setenv("MOTRIX_SBTO005_BOX_TRACK_SCHEDULE", "10,20,1,0")
    monkeypatch.setenv("MOTRIX_SBTO005_TASK_REWARD_SCHEDULE", "10,20,0,0.7")
    cfg = teacher.make_sbto005_teacher_cfg()
    env = object.__new__(teacher.Sbto005TeacherEnv)
    env._cfg = cfg
    env._hand_contact_weights = ()
    env.set_training_iteration(10)
    names = list(cfg.rewards.to_dict())
    terms = [SimpleNamespace(name=name, index=i) for i, name in enumerate(names)]
    env._compiled_manager_program = SimpleNamespace(layout=SimpleNamespace(rewards=terms))
    initial = torch.tensor([getattr(cfg.rewards, k).weight for k in names])
    weights = initial.clone()
    monkeypatch.setattr(teacher.ManagerEnv, "_build_task_program", lambda self: SimpleNamespace(reward_weights=weights))
    env._build_task_program()
    for step, body, box, task in [(0, 1, 1, 0), (15, 0.65, 0.5, 0.35), (25, 0.3, 0, 0.7), (10, 1, 1, 0)]:
        env.set_training_iteration(step)
        for i, k in enumerate(names):
            factor = (
                body
                if k.startswith("motion_")
                else box
                if k.startswith("box_")
                else task
                if k in teacher.TASK_COMPONENTS
                else 1
            )
            assert weights[i].item() == pytest.approx(initial[i].item() * factor)


@pytest.mark.parametrize("value", ["0,0,1,2", "20,10,0,1", "a,10,1,1", "0,10,nan,0", "0,10,-1,0"])
def test_bad_reward_schedule(monkeypatch, value):
    monkeypatch.setenv("MOTRIX_SBTO005_BODY_TRACK_SCHEDULE", value)
    with pytest.raises(ValueError, match="BODY_TRACK_SCHEDULE"):
        teacher.make_sbto005_teacher_cfg()


def test_tracking_sigmas(monkeypatch):
    base = teacher.make_sbto005_teacher_cfg().rewards
    for key, value in zip(
        ("BODY_POS", "BODY_ORI", "BODY_LIN_VEL", "BODY_ANG_VEL", "JOINT_POS"),
        ("0.25", "0.35", "0.8", "2.5", "0.24"),
        strict=True,
    ):
        monkeypatch.setenv(f"MOTRIX_SBTO005_{key}_SIGMA", value)
    tuned = teacher.make_sbto005_teacher_cfg().rewards
    for name, default, expected in (
        ("motion_global_ref_position_error_exp", 0.4472, 0.25),
        ("motion_relative_body_position_error_exp", 0.4472, 0.25),
        ("motion_global_ref_orientation_error_exp", 0.5774, 0.35),
        ("motion_relative_body_orientation_error_exp", 0.5774, 0.35),
        ("motion_global_body_lin_vel", 1.4142, 0.8),
        ("motion_global_body_ang_vel", 4.4721, 2.5),
        ("motion_joint_pos", 0.4472, 0.24),
        ("box_position", 0.4247, 0.4247),
    ):
        assert getattr(base, name).sigma == default
        assert getattr(tuned, name).sigma == expected
        assert getattr(tuned, name).weight == getattr(base, name).weight


@pytest.mark.parametrize("value", ["0", "-1", "inf", "nan"])
def test_invalid_tracking_sigma(monkeypatch, value):
    monkeypatch.setenv("MOTRIX_SBTO005_BODY_POS_SIGMA", value)
    with pytest.raises(ValueError, match="BODY_POS_SIGMA"):
        teacher.make_sbto005_teacher_cfg()


def test_realcam_model_is_task_local(monkeypatch):
    original = teacher.make_sbto005_teacher_cfg().scene.objs.robot.model.file
    monkeypatch.setenv("MOTRIX_SBTO005_REALCAM_GAINS", "1")
    cfg = teacher.make_sbto005_teacher_cfg()
    assert cfg.scene.objs.robot.model.file != original
    assert not cfg.pd_residual
    monkeypatch.delenv("MOTRIX_SBTO005_REALCAM_GAINS")
    assert teacher.make_sbto005_teacher_cfg().scene.objs.robot.model.file == original


@pytest.mark.parametrize("hand", [0, 1])
@pytest.mark.parametrize("override", [None, "0.625", "1.25"])
def test_hand_contact_match(monkeypatch, hand, override):
    monkeypatch.setenv(teacher.HAND_CONTACT_REWARD_ENV_VAR, "match")
    if override is not None:
        monkeypatch.setenv(teacher.HAND_CONTACT_WEIGHT_ENV_VAR, override)
    cfg = teacher.make_sbto005_teacher_cfg()
    assert "hand_box_contact_forces" in cfg.queries.data
    assert "hand_box_contact_points" not in cfg.queries.data
    reward = (cfg.rewards.left_hand_contact, cfg.rewards.right_hand_contact)[hand]
    assert reward.weight == float(override or 0.625)
    labels = torch.zeros(2, 3)
    labels[1, hand + 1] = 1
    force = torch.zeros(7, 2, 3)
    force[:, hand, 0] = torch.tensor([0.0, 5.0, 0.0, 1.0, 5.0, 6.0, -20.0])
    force[5, hand, 1] = 8.0
    motion = SimpleNamespace(
        clip=SimpleNamespace(extensions={CONTACT_CHANNEL: SimpleNamespace(data=labels)}),
        steps=torch.tensor([0, 0, 1, 1, 1, 1, 1])[:, None],
    )
    ctx = SimpleNamespace(commands={"motion": motion}, sim={"hand_box_contact_forces": force.flatten(1)})
    term = reward(ctx)
    expected = torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.36787944])
    torch.testing.assert_close(term.dispatch(ctx, *term.args), expected)
