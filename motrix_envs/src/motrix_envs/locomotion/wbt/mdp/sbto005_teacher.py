# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Batched object observations, reset and rewards for the SBTO 005 teacher."""

from dataclasses import dataclass
from typing import Literal

import torch

from motrix_env_core.config import configclass
from motrix_env_core.config.sim_reset import ResetTermCfg
from motrix_env_core.manager.context import BuildContext, ManagerContext
from motrix_env_core.manager.kernel_data import Map
from motrix_env_core.manager.observations import ObservationTermCfg, ObsTerm
from motrix_env_core.manager.rewards import RewardTerm, RewardTermCfg
from motrix_env_core.manager.sim_reset import ResetTerm
from motrix_env_core.math.quaternion import (
    from_yaw,
    inverse,
    matrix6d,
    mul,
    rotate_inverse,
    rotate_vector,
    rotation_distance,
)
from motrix_env_core.mdp.observations import add_uniform_noise
from motrix_env_core.sim.write import (
    BodyAngularVelocityWrite,
    BodyLinearVelocityWrite,
    BodyPositionWrite,
    BodyRotationWrite,
)

OBJECT_CHANNELS = ("object_pos_w", "object_quat_w", "object_lin_vel_w", "object_ang_vel_w")
CONTACT_CHANNEL = "contact_computed"
CONTACT_NAMES = ("obj_static_cnt", "left_hand_cnt", "right_hand_cnt")
HAND_LINKS = ("left_wrist_pitch_link", "left_wrist_yaw_link", "right_wrist_pitch_link", "right_wrist_yaw_link")
WRIST_YAW_LINKS = ("left_wrist_yaw_link", "right_wrist_yaw_link")
PALM_OFFSET_LOCAL = (0.075, 0.0, 0.0)
HAND_CAPSULE_RADIUS = 0.05


def reset_box(
    ctx: ManagerContext,
    env_ids: torch.Tensor,
    writes: Map[torch.Tensor],
    initial_xy_noise: float | torch.Tensor,
    initial_yaw_noise: float,
    initial_y_range: tuple[float, ...] = (),
    hard_yaw_mix: bool = False,
) -> None:
    motion = ctx.commands["motion"]
    frames = motion.steps[env_ids, 0]
    extensions = motion.clip.extensions
    position = writes["position"][:, 0]
    position.copy_(extensions["object_pos_w"].data[frames])
    if isinstance(initial_xy_noise, torch.Tensor) or initial_xy_noise:
        offset = (2 * ctx.rand.uniform((env_ids.numel(), 2), device=env_ids.device) - 1) * initial_xy_noise
        # Later reference starts must retain the box pose paired with the robot.
        position[:, :2] += offset * (frames == 0)[:, None]
    if initial_y_range:
        low, high = initial_y_range
        offset_y = ctx.rand.uniform((env_ids.numel(),), device=env_ids.device) * (high - low) + low
        position[:, 1] = extensions["object_pos_w"].data[frames, 1] + offset_y * (frames == 0)
    rotation = extensions["object_quat_w"].data[frames]
    if initial_yaw_noise:
        yaw = (2 * ctx.rand.uniform((env_ids.numel(),), device=env_ids.device) - 1) * initial_yaw_noise
        if hard_yaw_mix:
            # Half uniform, 20% per yaw extreme and 10% negative yaw with positive X.
            # At 30 cm / 60 degrees the outer bands are X [10,30] cm and |yaw| [45,60].
            bucket = ctx.rand.uniform((env_ids.numel(),), device=env_ids.device)
            magnitude = initial_yaw_noise * 0.75 + yaw.abs() * 0.25
            negative = (bucket < 0.7) | (bucket >= 0.9)
            yaw = torch.where(bucket < 0.5, yaw, torch.where(negative, -magnitude, magnitude))
            ref_x = extensions["object_pos_w"].data[frames, 0]
            positive_x = (position[:, 0] - ref_x + 2 * initial_xy_noise) / 3
            position[:, 0] = torch.where((bucket >= 0.9) & (frames == 0), ref_x + positive_x, position[:, 0])
        rotation = mul(from_yaw(yaw * (frames == 0)), rotation)
    writes["rotation"][:, 0] = rotation
    writes["linear_velocity"][:, 0] = extensions["object_lin_vel_w"].data[frames]
    # The reference reset starts with zero angular velocity.
    writes["angular_velocity"].zero_()


@configclass(kw_only=True)
class BoxResetCfg(ResetTermCfg):
    body: str
    initial_xy_noise: float | torch.Tensor = 0.0
    initial_yaw_noise: float = 0.0
    initial_y_range: tuple[float, float] | None = None
    hard_yaw_mix: bool = False

    def __call__(self, ctx: BuildContext) -> ResetTerm:
        return ResetTerm(
            reset_box,
            self.initial_xy_noise,
            self.initial_yaw_noise,
            self.initial_y_range if self.initial_y_range is not None else (),
            self.hard_yaw_mix,
            writes={
                "position": BodyPositionWrite((self.body,)),
                "rotation": BodyRotationWrite((self.body,)),
                "linear_velocity": BodyLinearVelocityWrite((self.body,)),
                "angular_velocity": BodyAngularVelocityWrite((self.body,)),
            },
        )


def box_pose_obs(ctx: ManagerContext, out: torch.Tensor, error: bool, noise: float) -> None:
    motion = ctx.commands["motion"]
    anchor = motion.reference_index
    torso_quat = ctx.sim["tracked_body_quat"][:, anchor]
    torso_inverse = inverse(torso_quat)
    actual_quat_b = mul(torso_inverse, ctx.sim["object_quat"])
    actual_pos = ctx.sim["object_pos"]
    if error:
        frames = motion.steps[:, 0]
        desired_pos = motion.clip.extensions["object_pos_w"].data[frames]
        desired_quat = motion.clip.extensions["object_quat_w"].data[frames]
        displacement = desired_pos - actual_pos
        rotation = mul(mul(torso_inverse, desired_quat), inverse(actual_quat_b))
    else:
        displacement = actual_pos - ctx.sim["tracked_body_pos"][:, anchor]
        rotation = actual_quat_b
    out[:, :3] = rotate_inverse(torso_quat, displacement)
    out[:, 3:] = matrix6d(rotation)
    add_uniform_noise(ctx, out, noise)


@configclass(kw_only=True)
class BoxPoseObsCfg(ObservationTermCfg):
    error: bool = False
    noise: float = 0.0

    def __call__(self, ctx: BuildContext) -> ObsTerm:
        return ObsTerm(9, box_pose_obs, self.error, self.noise)


def box_velocity_error_obs(ctx: ManagerContext, out: torch.Tensor) -> None:
    motion = ctx.commands["motion"]
    frames = motion.steps[:, 0]
    out[:, :3] = motion.clip.extensions["object_lin_vel_w"].data[frames] - ctx.sim["object_lin_vel"]
    out[:, 3:] = motion.clip.extensions["object_ang_vel_w"].data[frames] - ctx.sim["object_ang_vel"]


@configclass(kw_only=True)
class BoxVelocityErrorObsCfg(ObservationTermCfg):
    def __call__(self, ctx: BuildContext) -> ObsTerm:
        return ObsTerm(6, box_velocity_error_obs)


def reference_body_orientation_obs(ctx: ManagerContext, out: torch.Tensor) -> None:
    quats = ctx.sim["tracked_body_quat"]
    anchor = ctx.commands["motion"].reference_index
    local_quats = mul(inverse(quats[:, anchor : anchor + 1]), quats)
    out.copy_(matrix6d(local_quats).flatten(start_dim=1))


@configclass(kw_only=True)
class ReferenceBodyOrientationObsCfg(ObservationTermCfg):
    def __call__(self, ctx: BuildContext) -> ObsTerm:
        return ObsTerm(6 * len(ctx.cfg.commands.motion.tracked_body_names), reference_body_orientation_obs)


def box_position_reward(ctx: ManagerContext, sigma: float) -> torch.Tensor:
    motion = ctx.commands["motion"]
    delta = motion.clip.extensions["object_pos_w"].data[motion.steps[:, 0]] - ctx.sim["object_pos"]
    return torch.exp(-torch.linalg.vector_norm(delta, dim=-1) / sigma)


def box_orientation_reward(ctx: ManagerContext, sigma: float) -> torch.Tensor:
    motion = ctx.commands["motion"]
    ref = motion.clip.extensions["object_quat_w"].data[motion.steps[:, 0]]
    return torch.exp(-rotation_distance(ref, ctx.sim["object_quat"]) / sigma)


def box_velocity_reward(ctx: ManagerContext, sigma: float, channel: str, query: str) -> torch.Tensor:
    motion = ctx.commands["motion"]
    delta = motion.clip.extensions[channel].data[motion.steps[:, 0]] - ctx.sim[query]
    return torch.exp(-delta.square().sum(dim=-1) / (sigma * sigma))


@configclass(kw_only=True)
class BoxRewardCfg(RewardTermCfg):
    quantity: str
    sigma: float

    def __call__(self, ctx: BuildContext) -> RewardTerm:
        if self.quantity == "position":
            return RewardTerm(box_position_reward, self.sigma)
        if self.quantity == "orientation":
            return RewardTerm(box_orientation_reward, self.sigma)
        query = {"linear_velocity": "object_lin_vel", "angular_velocity": "object_ang_vel"}[self.quantity]
        return RewardTerm(box_velocity_reward, self.sigma, f"{query}_w", query)


def hand_contact_reward(ctx: ManagerContext, hand: int) -> torch.Tensor:
    motion = ctx.commands["motion"]
    reference = motion.clip.extensions[CONTACT_CHANNEL].data[motion.steps[:, 0], hand + 1] > 0
    force = ctx.sim["hand_box_contact_forces"].reshape(-1, 2, 3)[:, hand]
    in_contact = torch.linalg.vector_norm(force, dim=-1) > 1.0
    return (in_contact & reference).to(dtype=torch.float32)


def hand_contact_match_reward(ctx: ManagerContext, hand: int) -> torch.Tensor:
    """Match both grasp and release using the dedicated hand-box net force."""
    motion = ctx.commands["motion"]
    reference = motion.clip.extensions[CONTACT_CHANNEL].data[motion.steps[:, 0], hand + 1] > 0
    force = ctx.sim["hand_box_contact_forces"].reshape(-1, 2, 3)[:, hand]
    magnitude = torch.linalg.vector_norm(force, dim=-1)
    matched = (magnitude > 1.0) == reference
    return matched.float() * torch.exp(-0.1 * (magnitude - 10.0).clamp_min(0.0))


def task_component(ctx: ManagerContext, values: torch.Tensor) -> torch.Tensor:
    return values


@configclass(kw_only=True)
class TaskComponentCfg(RewardTermCfg):
    """A column of the shared post-physics task evaluation."""

    def __call__(self, ctx: BuildContext) -> RewardTerm:
        return RewardTerm(task_component, torch.zeros(ctx.num_envs))


def hand_grasp_reward(ctx: ManagerContext, hand: int, box_height: float, component: str = "product") -> torch.Tensor:
    return gated_grasp_reward(ctx, hand, box_height, component, None)


def gated_grasp_reward(
    ctx: ManagerContext, hand: int, box_height: float, component: str, has_placed: torch.Tensor | None
) -> torch.Tensor:
    if has_placed is None:
        motion = ctx.commands["motion"]
        reference = motion.clip.extensions[CONTACT_CHANNEL].data[motion.steps[:, 0], hand + 1] > 0
    else:
        reference = ~has_placed
    report = ctx.sim["hand_box_contact_points"].reshape(reference.shape[0], 2, -1)[:, hand]
    # MotrixSim reports one contact count followed by fixed slots of [normal, tangent1, tangent2, x, y, z].
    points = report[:, 1:].reshape(reference.shape[0], -1, 6)
    valid = torch.arange(points.shape[1], device=points.device) < report[:, :1]
    normal_force = torch.where(valid, points[..., 0].clamp_min(0.0), 0.0)
    total_force = normal_force.sum(dim=-1)

    if component == "binary":
        return (reference & (total_force > 1.0)).to(dtype=torch.float32)

    force_score = ((total_force - 2.0) / 13.0).clamp(0.0, 1.0)
    force_score *= torch.exp(-0.1 * (total_force - 20.0).clamp_min(0.0))
    if component == "force":
        return torch.where(reference, force_score, 0.0)

    offset_w = points[..., 3:6] - ctx.sim["object_pos"][:, None]
    local_z = rotate_inverse(ctx.sim["object_quat"][:, None], offset_w)[..., 2]
    height = local_z / box_height + 0.5
    height_score = ((0.95 - height) / 0.15).clamp(0.0, 1.0)
    height_score = torch.where(height >= 0.35 - 1e-6, height_score, 0.0)
    hand_height_score = (height_score * normal_force).sum(dim=-1) / total_force.clamp_min(1e-6)
    if component == "height":
        return torch.where(reference & (total_force > 2.0), hand_height_score, 0.0)
    return torch.where(reference, hand_height_score * force_score, 0.0)


@dataclass(frozen=True, slots=True)
class HandHdmiParams:
    hand: int
    wrist_body_index: int
    contact_mask: torch.Tensor
    palm_offset: torch.Tensor
    target_x: float
    target_y: float
    tol_y: float
    z_low: float
    z_high: float
    sigma_pos: float
    force_threshold: float
    sigma_force: float
    over_force_threshold: float
    over_force_decay: float


def _clean_hand_contact_mask(contact_data: torch.Tensor, hand: int, max_gap: int = 2) -> torch.Tensor:
    """Fill short sub-millimeter contact dropouts and trim post-touchdown chatter."""
    raw = (contact_data[:, hand + 1] > 0).clone()
    num_frames = raw.shape[0]
    if max_gap > 0 and num_frames > 2:
        true_idx = torch.nonzero(raw, as_tuple=False).flatten()
        if true_idx.numel() >= 2:
            starts = true_idx[:-1]
            ends = true_idx[1:]
            gaps = ends - starts - 1
            for i in torch.nonzero((gaps > 0) & (gaps <= max_gap), as_tuple=False).flatten().tolist():
                raw[starts[i] + 1 : ends[i]] = True
    obj_static = contact_data[:, 0] > 0
    non_static_idx = torch.nonzero(~obj_static, as_tuple=False).flatten()
    if non_static_idx.numel() > 0:
        last_moving = int(non_static_idx[-1].item())
        if last_moving + 1 < num_frames:
            raw[last_moving + 1 :] = raw[last_moving + 1 :] & ~obj_static[last_moving + 1 :]
    return raw


def hand_hdmi_reward(ctx: ManagerContext, params: HandHdmiParams) -> torch.Tensor:
    motion = ctx.commands["motion"]
    reference = params.contact_mask[motion.steps[:, 0]]

    wrist_pos = ctx.sim["tracked_body_pos"][:, params.wrist_body_index]
    wrist_quat = ctx.sim["tracked_body_quat"][:, params.wrist_body_index]
    palm_pos_w = wrist_pos + rotate_vector(wrist_quat, params.palm_offset)
    palm_pos_box = rotate_inverse(ctx.sim["object_quat"], palm_pos_w - ctx.sim["object_pos"])

    err_x = palm_pos_box[:, 0] - params.target_x
    err_y = (palm_pos_box[:, 1] - params.target_y).abs().sub(params.tol_y).clamp_min(0.0)
    err_z = palm_pos_box[:, 2] - palm_pos_box[:, 2].clamp(params.z_low, params.z_high)
    dist = torch.sqrt(err_x * err_x + err_y * err_y + err_z * err_z)
    pos_score = torch.exp(-dist / params.sigma_pos)

    report = ctx.sim["hand_box_contact_points"].reshape(reference.shape[0], 2, -1)[:, params.hand]
    points = report[:, 1:].reshape(reference.shape[0], -1, 6)
    valid = torch.arange(points.shape[1], device=points.device) < report[:, :1]
    normal_force = torch.where(valid, points[..., 0].clamp_min(0.0), 0.0)
    total_force = normal_force.sum(dim=-1)

    force_score = torch.exp((total_force - params.force_threshold) / params.sigma_force).clamp_max(1.0)
    if params.over_force_decay > 0.0:
        force_score = force_score * torch.exp(
            -params.over_force_decay * (total_force - params.over_force_threshold).clamp_min(0.0)
        )
    return torch.where(reference, pos_score * force_score, 0.0)


@configclass(kw_only=True)
class HandContactRewardCfg(RewardTermCfg):
    hand: int
    mode: Literal["auto", "hdmi", "match"] = "auto"
    box_height: float | None = None
    box_half_extents: tuple[float, float, float] | None = None
    component: Literal["product", "force", "height", "binary"] = "product"
    sigma_pos: float = 0.08
    force_threshold: float = 8.0
    sigma_force: float = 8.0
    over_force_threshold: float = 25.0
    over_force_decay: float = 0.05
    target_y: float = 0.015
    tol_y: float = 0.025
    z_low: float = 0.02
    z_high: float = 0.09
    max_contact_gap: int = 2

    def __call__(self, ctx: BuildContext) -> RewardTerm:
        if self.mode == "match":
            return RewardTerm(hand_contact_match_reward, self.hand)
        if self.mode == "hdmi":
            if self.box_half_extents is None:
                raise ValueError("HDMI hand contact reward requires box_half_extents.")
            tracked_body_names = ctx.cfg.commands.motion.tracked_body_names
            wrist_body_index = tracked_body_names.index(WRIST_YAW_LINKS[self.hand])
            contact_data = ctx.commands["motion"].clip.extensions[CONTACT_CHANNEL].data
            contact_mask = _clean_hand_contact_mask(contact_data, self.hand, max_gap=self.max_contact_gap)
            sign_x = 1.0 if self.hand == 0 else -1.0
            params = HandHdmiParams(
                hand=self.hand,
                wrist_body_index=wrist_body_index,
                contact_mask=contact_mask,
                palm_offset=torch.tensor([PALM_OFFSET_LOCAL], dtype=torch.float32, device=contact_data.device),
                target_x=sign_x * (self.box_half_extents[0] + HAND_CAPSULE_RADIUS),
                target_y=float(self.target_y),
                tol_y=float(self.tol_y),
                z_low=float(self.z_low),
                z_high=float(self.z_high),
                sigma_pos=float(self.sigma_pos),
                force_threshold=float(self.force_threshold),
                sigma_force=float(self.sigma_force),
                over_force_threshold=float(self.over_force_threshold),
                over_force_decay=float(self.over_force_decay),
            )
            return RewardTerm(hand_hdmi_reward, params)
        if self.box_height is not None:
            return RewardTerm(hand_grasp_reward, self.hand, self.box_height, self.component)
        return RewardTerm(hand_contact_reward, self.hand)


def joint_position_reward(ctx: ManagerContext, sigma: float) -> torch.Tensor:
    motion = ctx.commands["motion"]
    delta = motion.clip.joint_pos[motion.steps[:, 0]] - ctx.sim["robot_dof_pos"]
    return torch.exp(-delta.square().mean(dim=-1) / (sigma * sigma))


@configclass(kw_only=True)
class JointPositionRewardCfg(RewardTermCfg):
    sigma: float

    def __call__(self, ctx: BuildContext) -> RewardTerm:
        return RewardTerm(joint_position_reward, self.sigma)


def pelvis_height_tracking(ctx: ManagerContext, pelvis_index: int, sigma: float) -> torch.Tensor:
    motion = ctx.commands["motion"]
    reference_height = motion.clip.tracked_bodies_pos_w[motion.steps[:, 0], pelvis_index, 2]
    error = reference_height - ctx.sim["tracked_body_pos"][:, pelvis_index, 2]
    return torch.exp(-(error / sigma).square())


@configclass(kw_only=True)
class PelvisHeightTrackingCfg(RewardTermCfg):
    sigma: float = 0.07

    def __call__(self, ctx: BuildContext) -> RewardTerm:
        pelvis_index = ctx.cfg.commands.motion.tracked_body_names.index("pelvis")
        return RewardTerm(pelvis_height_tracking, pelvis_index, self.sigma)


def leg_flexion_tracking(ctx: ManagerContext, indices: tuple[int, ...], sigma: float) -> torch.Tensor:
    motion = ctx.commands["motion"]
    reference_joints = motion.clip.joint_pos[motion.steps[:, 0]][:, indices]
    error = reference_joints - ctx.sim["robot_dof_pos"][:, indices]
    return torch.exp(-(error / sigma).square().mean(dim=-1))


@configclass(kw_only=True)
class LegFlexionTrackingCfg(RewardTermCfg):
    sigma: float = 0.25

    def __call__(self, ctx: BuildContext) -> RewardTerm:
        joint_names = ctx.model.bodies["robot"].joint_names
        joints = (
            "left_hip_pitch_joint",
            "right_hip_pitch_joint",
            "left_knee_joint",
            "right_knee_joint",
        )
        return RewardTerm(leg_flexion_tracking, tuple(joint_names.index(name) for name in joints), self.sigma)


def joint_acceleration_squared(ctx: ManagerContext, pre_step_velocity: torch.Tensor) -> torch.Tensor:
    delta = ctx.sim["robot_dof_vel"] - pre_step_velocity
    return delta.square().sum(dim=-1) / (ctx.dt * ctx.dt)


@configclass(kw_only=True)
class JointAccelerationSquaredCfg(RewardTermCfg):
    def __call__(self, ctx: BuildContext) -> RewardTerm:
        num_joints = len(ctx.model.bodies["robot"].joint_names)
        return RewardTerm(joint_acceleration_squared, torch.zeros(ctx.num_envs, num_joints))


def joint_torque_squared(ctx: ManagerContext, pd_effort: torch.Tensor) -> torch.Tensor:
    return pd_effort


@configclass(kw_only=True)
class JointTorqueSquaredCfg(RewardTermCfg):
    def __call__(self, ctx: BuildContext) -> RewardTerm:
        return RewardTerm(joint_torque_squared, torch.zeros(ctx.num_envs))
