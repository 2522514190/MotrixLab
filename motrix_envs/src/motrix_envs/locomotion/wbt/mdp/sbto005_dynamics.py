# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Conservative Teacher actuator randomization and excess-speed rewards."""

import torch

from motrix_env_core.config import configclass
from motrix_env_core.manager.context import BuildContext, ManagerContext
from motrix_env_core.manager.rewards import RewardTerm, RewardTermCfg
from motrix_env_core.math.quaternion import rotate_inverse


@configclass
class TeacherDynamicsCfg:
    enabled: bool = False
    delay_steps: tuple[int, int] = (0, 2)
    kp_scale: tuple[float, float] = (0.90, 1.10)
    kd_scale: tuple[float, float] = (0.90, 1.10)
    strength_scale: tuple[float, float] = (0.85, 1.15)
    extra_damping_fraction: tuple[float, float] = (0.0, 0.05)


def effective_gains(
    kp: torch.Tensor,
    kd: torch.Tensor,
    kp_scale: torch.Tensor,
    kd_scale: torch.Tensor,
    strength: torch.Tensor,
    extra_damping: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Scale PD effort before original saturation, plus small viscous damping."""
    return kp * kp_scale * strength, kd * (kd_scale * strength + extra_damping)


def joint_excess_speed(ctx: ManagerContext, indices: tuple[int, ...], limits: torch.Tensor) -> torch.Tensor:
    excess = (ctx.sim["robot_dof_vel"][:, indices].abs() / limits - 1.0).clamp_min(0.0)
    return excess.square().mean(dim=-1)


def torso_excess_pitch_speed(ctx: ManagerContext, index: int, limit: float) -> torch.Tensor:
    angular = ctx.sim["tracked_body_angular_velocity"][:, index]
    quat = ctx.sim["tracked_body_quat"][:, index]
    pitch_rate = rotate_inverse(quat, angular)[:, 1]
    return (pitch_rate.abs() / limit - 1.0).clamp_min(0.0).square()


@configclass(kw_only=True)
class BendingJointSpeedCfg(RewardTermCfg):
    hip_knee_limit: float = 2.0
    waist_limit: float = 1.2

    def __call__(self, ctx: BuildContext) -> RewardTerm:
        names = ctx.model.bodies["robot"].joint_names
        selected = (
            "left_hip_pitch_joint",
            "right_hip_pitch_joint",
            "left_knee_joint",
            "right_knee_joint",
            "waist_pitch_joint",
        )
        indices = tuple(names.index(name) for name in selected)
        limits = torch.tensor([self.hip_knee_limit] * 4 + [self.waist_limit])
        return RewardTerm(joint_excess_speed, indices, limits)


@configclass(kw_only=True)
class TorsoPitchSpeedCfg(RewardTermCfg):
    limit: float = 1.5

    def __call__(self, ctx: BuildContext) -> RewardTerm:
        index = ctx.cfg.commands.motion.tracked_body_names.index("torso_link")
        return RewardTerm(torso_excess_pitch_speed, index, self.limit)
