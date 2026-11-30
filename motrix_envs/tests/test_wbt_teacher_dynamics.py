# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Actuator strength is a PD-effort scale and dead zones leave normal speeds free."""

from types import SimpleNamespace

import torch

from motrix_envs.locomotion.wbt.mdp.sbto005_dynamics import (
    effective_gains,
    joint_excess_speed,
    torso_excess_pitch_speed,
)


def test_strength_scales_both_pd_terms_and_extra_damping_is_independent():
    kp = torch.tensor([4.0, 8.0])
    kd = torch.tensor([2.0, 3.0])
    p = torch.tensor([[0.9, 1.1]])
    d = torch.tensor([[1.1, 0.9]])
    strength = torch.tensor([[0.85, 1.15]])
    extra = torch.tensor([[0.05, 0.02]])
    effective_p, effective_d = effective_gains(kp, kd, p, d, strength, extra)
    error = torch.tensor([[0.3, -0.2]])
    velocity = torch.tensor([[0.4, -0.3]])
    torch.testing.assert_close(
        effective_p * error - effective_d * velocity,
        strength * (kp * p * error - kd * d * velocity) - kd * extra * velocity,
    )


def test_joint_speed_deadzone_and_normalization():
    ctx = SimpleNamespace(sim={"robot_dof_vel": torch.tensor([[0.0, -1.0, 2.0], [3.0, -2.0, 4.0]])})
    actual = joint_excess_speed(ctx, (0, 2), torch.tensor([1.0, 2.0]))
    torch.testing.assert_close(actual, torch.tensor([0.0, 2.5]))


def test_torso_penalty_uses_local_pitch_and_ignores_yaw():
    # 90deg yaw: world X rotation becomes body pitch, world Z stays yaw.
    root = 2**-0.5
    ctx = SimpleNamespace(
        sim={
            "tracked_body_angular_velocity": torch.tensor([[[0.0, 0.0, 3.0]], [[-3.0, 0.0, 0.0]]]),
            "tracked_body_quat": torch.tensor([[[0.0, 0.0, root, root]], [[0.0, 0.0, root, root]]]),
        }
    )
    torch.testing.assert_close(torso_excess_pitch_speed(ctx, 0, 1.5), torch.tensor([0.0, 1.0]))
