# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Batched object observations, reset and rewards for the SBTO 005 teacher."""

from dataclasses import dataclass, field, fields
from math import sqrt
from typing import Literal

import torch

from motrix_env_core.config import configclass
from motrix_env_core.config.sim_reset import ResetTermCfg
from motrix_env_core.manager.context import BuildContext, ManagerContext
from motrix_env_core.manager.kernel_data import Map
from motrix_env_core.manager.observations import ObservationTermCfg, ObsTerm
from motrix_env_core.manager.rewards import RewardTerm, RewardTermCfg
from motrix_env_core.manager.sim_reset import ResetTerm
from motrix_env_core.manager.terminations import TerminationTerm, TerminationTermCfg
from motrix_env_core.math.quaternion import (
    from_yaw,
    get_yaw,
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
from motrix_envs.locomotion.wbt.mdp.command import WbtMotionCommand, WbtMotionCommandCfg

OBJECT_CHANNELS = ("object_pos_w", "object_quat_w", "object_lin_vel_w", "object_ang_vel_w")
CONTACT_CHANNEL = "contact_computed"
CONTACT_NAMES = ("obj_static_cnt", "left_hand_cnt", "right_hand_cnt")
HAND_LINKS = ("left_wrist_pitch_link", "left_wrist_yaw_link", "right_wrist_pitch_link", "right_wrist_yaw_link")
WRIST_YAW_LINKS = ("left_wrist_yaw_link", "right_wrist_yaw_link")
PALM_OFFSET_LOCAL = (0.075, 0.0, 0.0)
HAND_CAPSULE_RADIUS = 0.05


# Row order is the box-local axis pointing up at reset: +Z, -Z, +X, -X, +Y, -Y.
_HALF_EXTENTS = (0.1025, 0.0625, 0.14)


@dataclass(frozen=True)
class RestingBoxMotion(WbtMotionCommand):
    face: torch.Tensor = field(default_factory=lambda: torch.empty(0, dtype=torch.long))
    rest_rotation: torch.Tensor = field(default_factory=lambda: torch.empty((0, 4)))
    height_offset: torch.Tensor = field(default_factory=lambda: torch.empty(0))
    lost_contact_steps: torch.Tensor = field(default_factory=lambda: torch.empty(0, dtype=torch.long))


@configclass(kw_only=True)
class RestingBoxMotionCfg(WbtMotionCommandCfg):
    def __call__(self, ctx: BuildContext) -> RestingBoxMotion:
        motion = super().__call__(ctx)
        rotation = torch.zeros(ctx.num_envs, 4)
        rotation[:, 3] = 1.0
        return RestingBoxMotion(
            **{field.name: getattr(motion, field.name) for field in fields(motion) if field.init},
            face=torch.zeros(ctx.num_envs, dtype=torch.long),
            rest_rotation=rotation,
            height_offset=torch.zeros(ctx.num_envs),
            lost_contact_steps=torch.zeros(ctx.num_envs, dtype=torch.long),
        )


def box_reference_position(motion: WbtMotionCommand, frames: torch.Tensor) -> torch.Tensor:
    position = motion.clip.extensions["object_pos_w"].data[frames]
    if isinstance(motion, RestingBoxMotion):
        dz = motion.height_offset
        position = position + torch.stack((torch.zeros_like(dz), torch.zeros_like(dz), dz), dim=-1)
    return position


def box_reference_orientation(motion: WbtMotionCommand, frames: torch.Tensor) -> torch.Tensor:
    orientation = motion.clip.extensions["object_quat_w"].data[frames]
    if isinstance(motion, RestingBoxMotion):
        orientation = mul(orientation, motion.rest_rotation)
    return orientation


def clear_of_legs(
    position: torch.Tensor, rotation: torch.Tensor, leg_points: torch.Tensor, padding: torch.Tensor
) -> torch.Tensor:
    local = rotate_inverse(rotation[..., None, :], leg_points - position[..., None, :])
    excess = (local.abs() - position.new_tensor(_HALF_EXTENTS)).clamp_min(0.0)
    return (excess.square().sum(-1) > padding.square()).all(-1)


def reset_resting_box(
    ctx: ManagerContext,
    env_ids: torch.Tensor,
    writes: Map[torch.Tensor],
    xy: float,
    yaw_limit: float,
    y_range: tuple[float, float],
    fixed_face: int,
    leg_points: torch.Tensor,
    padding: torch.Tensor,
) -> None:
    motion = ctx.commands["motion"]
    frames = motion.steps[env_ids, 0]
    extensions = motion.clip.extensions
    reference_position = extensions["object_pos_w"].data[frames]
    reference_rotation = extensions["object_quat_w"].data[frames]
    frame_zero = frames == 0
    count = env_ids.numel()
    if fixed_face >= 0:
        sampled_face = torch.full_like(frames, fixed_face)
    else:
        sampled_face = (ctx.rand.uniform((count,), device=env_ids.device) * 6).long()
    face = torch.where(frame_zero, sampled_face, 0)
    root_half = sqrt(0.5)
    rest_rotation = reference_rotation.new_tensor(
        (
            (0, 0, 0, 1),
            (1, 0, 0, 0),
            (0, -root_half, 0, root_half),
            (0, root_half, 0, root_half),
            (root_half, 0, 0, root_half),
            (-root_half, 0, 0, root_half),
        )
    )[face]
    height = reference_position.new_tensor((0.14, 0.14, 0.1025, 0.1025, 0.0625, 0.0625))[face]
    height = height + 0.001
    draws = ctx.rand.uniform((count, 16, 3), device=env_ids.device)
    low, high = y_range
    x_offset = (2.0 * draws[..., 0] - 1.0) * xy
    y_offset = low + (high - low) * draws[..., 1]
    yaw_offset = (2.0 * draws[..., 2] - 1.0) * yaw_limit
    # Add the far edge of the range as a deterministic fallback after the uniform candidates.
    x_offset = torch.cat((x_offset, torch.zeros_like(x_offset[:, :1])), dim=1)
    y_offset = torch.cat((y_offset, torch.full_like(y_offset[:, :1], low)), dim=1)
    yaw_offset = torch.cat((yaw_offset, torch.zeros_like(yaw_offset[:, :1])), dim=1)
    position = torch.stack(
        (
            reference_position[:, None, 0] + x_offset,
            reference_position[:, None, 1] + y_offset,
            height[:, None].expand_as(x_offset),
        ),
        dim=-1,
    )
    rotation = mul(from_yaw(get_yaw(reference_rotation)[:, None] + yaw_offset), rest_rotation[:, None, :])
    clear = clear_of_legs(position, rotation, leg_points, padding)
    # argmax chooses the first valid candidate. The final candidate is verified at build time.
    best = clear.to(torch.int64).argmax(dim=1)
    best = torch.where(clear.any(dim=1), best, position.shape[1] - 1)
    chosen_position = position.gather(1, best[:, None, None].expand(-1, 1, 3)).squeeze(1)
    chosen_rotation = rotation.gather(1, best[:, None, None].expand(-1, 1, 4)).squeeze(1)
    motion.face[env_ids] = face
    motion.rest_rotation[env_ids] = rest_rotation
    dz = torch.where(frame_zero, height - reference_position[:, 2], 0.0)
    motion.height_offset[env_ids] = dz
    writes["position"][:, 0] = torch.where(frame_zero[:, None], chosen_position, reference_position)
    writes["rotation"][:, 0] = torch.where(frame_zero[:, None], chosen_rotation, reference_rotation)
    velocity = extensions["object_lin_vel_w"].data[frames]
    writes["linear_velocity"][:, 0] = torch.where(frame_zero[:, None], 0.0, velocity)
    writes["angular_velocity"].zero_()


def reset_three_heights(ctx: ManagerContext, env_ids: torch.Tensor, writes: Map[torch.Tensor], fixed_face: int) -> None:
    """Sample one positive up axis without translating or yawing the box."""
    motion = ctx.commands["motion"]
    frames = motion.steps[env_ids, 0]
    start = frames == 0
    extensions = motion.clip.extensions
    position = extensions["object_pos_w"].data[frames]
    rotation = extensions["object_quat_w"].data[frames]
    if fixed_face == -1:
        draw = ctx.rand.uniform((env_ids.numel(),), device=env_ids.device)
        sampled = 2 * (3 * draw).long().clamp_max(2)
    else:
        sampled = torch.full_like(frames, fixed_face)
    face = torch.where(start, sampled, 0)
    index = face // 2
    half = sqrt(0.5)
    rest = rotation.new_tensor(((0, 0, 0, 1), (0, -half, 0, half), (half, 0, 0, half)))[index]
    support = position.new_tensor((0.14, 0.1025, 0.0625))[index]
    motion.face[env_ids] = face
    motion.rest_rotation[env_ids] = rest
    motion.height_offset[env_ids] = torch.where(start, support - 0.14, 0.0)
    motion.lost_contact_steps[env_ids] = 0
    writes["position"][:, 0] = position
    writes["position"][:, 0, 2] = torch.where(start, support + 0.001, position[:, 2])
    upright = from_yaw(get_yaw(rotation))
    writes["rotation"][:, 0] = torch.where(start[:, None], mul(upright, rest), rotation)
    velocity = extensions["object_lin_vel_w"].data[frames]
    writes["linear_velocity"][:, 0] = torch.where(start[:, None], 0.0, velocity)
    writes["angular_velocity"].zero_()


def initial_leg_capsule_samples(motion: WbtMotionCommand, names: tuple[str, ...]) -> tuple[torch.Tensor, torch.Tensor]:
    # The shin capsule follows the G1 collision model. The shoe envelope covers its seven capsules.
    samples = []
    pads = []
    weights = torch.linspace(0, 1, 11)[:, None]
    for side in ("left", "right"):
        for link, start, stop, radius in (
            ("knee_link", (0.02, 0, 0), (0.02, 0, -0.25), 0.04),
            ("ankle_roll_link", (-0.054, 0, -0.025), (0.132, 0, -0.025), 0.038),
            ("hip_roll_link", (0.02, 0, 0), (0.02, 0, -0.20), 0.05),
        ):
            index = names.index(f"{side}_{link}")
            endpoints = torch.tensor([start, stop])
            local = torch.lerp(endpoints[0], endpoints[1], weights)
            positions = motion.clip.tracked_bodies_pos_w[0, index]
            quaternion = motion.clip.tracked_bodies_quat_w[0, index]
            samples.append(positions + rotate_vector(quaternion, local))
            pads.append(torch.full((len(local),), radius + 0.04))
    return torch.cat(samples), torch.cat(pads)


def reset_box(
    ctx: ManagerContext,
    env_ids: torch.Tensor,
    writes: Map[torch.Tensor],
    initial_xy_noise: float | torch.Tensor,
    initial_yaw_noise: float,
    initial_y_range: tuple[float, ...] = (),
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
    resting_faces: bool = False
    three_heights: bool = False
    fixed_face: int = -1

    def __call__(self, ctx: BuildContext) -> ResetTerm:
        bounds = self.initial_y_range
        writes = {
            "position": BodyPositionWrite((self.body,)),
            "rotation": BodyRotationWrite((self.body,)),
            "linear_velocity": BodyLinearVelocityWrite((self.body,)),
            "angular_velocity": BodyAngularVelocityWrite((self.body,)),
        }
        if self.three_heights:
            if self.fixed_face not in (-1, 0, 2, 4):
                raise ValueError("Three heights supports positive Z, X and Y up.")
            if self.initial_xy_noise or self.initial_yaw_noise or bounds not in (None, (0.0, 0.0)):
                raise ValueError("Three heights requires fixed XY and yaw.")
            return ResetTerm(reset_three_heights, self.fixed_face, writes=writes)
        if self.resting_faces:
            if bounds is None:
                raise ValueError("Resting-face DR requires explicit Y bounds.")
            motion = ctx.commands["motion"]
            points, padding = initial_leg_capsule_samples(motion, ctx.cfg.commands.motion.tracked_body_names)
            position = motion.clip.extensions["object_pos_w"].data[0]
            # The fallback uses the same yaw and x as the reference, with Y at its lower bound.
            # Use a planar bound on any orientation of the box.
            fallback = position[:2] + position.new_tensor((0.0, bounds[0]))
            if ((points[:, :2] - fallback).norm(dim=-1) <= padding + 0.174).any():
                raise ValueError("Resting-face DR needs a clear far-Y fallback pose.")
            return ResetTerm(
                reset_resting_box,
                self.initial_xy_noise,
                self.initial_yaw_noise,
                bounds,
                self.fixed_face,
                points,
                padding,
                writes=writes,
            )
        return ResetTerm(
            reset_box,
            self.initial_xy_noise,
            self.initial_yaw_noise,
            bounds or (),
            writes=writes,
        )


def box_pose_obs(ctx: ManagerContext, out: torch.Tensor, error: bool, noise: float, canonical: bool = False) -> None:
    motion = ctx.commands["motion"]
    anchor = motion.reference_index
    torso_quat = ctx.sim["tracked_body_quat"][:, anchor]
    torso_inverse = inverse(torso_quat)
    actual_quat_b = mul(torso_inverse, ctx.sim["object_quat"])
    actual_pos = ctx.sim["object_pos"]
    if error:
        frames = motion.steps[:, 0]
        desired_pos = box_reference_position(motion, frames)
        desired_quat = box_reference_orientation(motion, frames)
        displacement = desired_pos - actual_pos
        rotation = mul(mul(torso_inverse, desired_quat), inverse(actual_quat_b))
    else:
        displacement = actual_pos - ctx.sim["tracked_body_pos"][:, anchor]
        rotation = actual_quat_b
        if canonical:
            rotation = mul(actual_quat_b, inverse(motion.rest_rotation))
    out[:, :3] = rotate_inverse(torso_quat, displacement)
    out[:, 3:] = matrix6d(rotation)
    add_uniform_noise(ctx, out, noise)


@configclass(kw_only=True)
class BoxPoseObsCfg(ObservationTermCfg):
    canonical: bool = False
    error: bool = False
    noise: float = 0.0

    def __call__(self, ctx: BuildContext) -> ObsTerm:
        return ObsTerm(9, box_pose_obs, self.error, self.noise, self.canonical)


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
    delta = box_reference_position(motion, motion.steps[:, 0]) - ctx.sim["object_pos"]
    return torch.exp(-torch.linalg.vector_norm(delta, dim=-1) / sigma)


def box_orientation_reward(ctx: ManagerContext, sigma: float) -> torch.Tensor:
    motion = ctx.commands["motion"]
    ref = box_reference_orientation(motion, motion.steps[:, 0])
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
    local_offset = rotate_inverse(ctx.sim["object_quat"][:, None], offset_w)
    motion = ctx.commands["motion"] if has_placed is None else None
    if isinstance(motion, RestingBoxMotion):
        local_offset = rotate_vector(motion.rest_rotation[:, None, :], local_offset)
        box_height = local_offset.new_tensor((0.28, 0.28, 0.205, 0.205, 0.125, 0.125))[motion.face, None]
    height = local_offset[..., 2] / box_height + 0.5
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
    mode: Literal["auto", "hdmi"] = "auto"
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


def palm_grasp_distances(
    ctx: ManagerContext, wrists: tuple[int, int], offset: torch.Tensor, sides: torch.Tensor
) -> torch.Tensor:
    """Measure each palm's distance to its grasp region on the current box."""
    motion = ctx.commands["motion"]
    palms = ctx.sim["tracked_body_pos"][:, wrists] + rotate_vector(ctx.sim["tracked_body_quat"][:, wrists], offset)
    local = rotate_inverse(ctx.sim["object_quat"][:, None], palms - ctx.sim["object_pos"][:, None])
    aligned = rotate_vector(motion.rest_rotation[:, None], local)
    index = motion.face // 2
    half_width = local.new_tensor((0.1025, 0.14, 0.1025))[index, None]
    half_height = local.new_tensor((0.14, 0.1025, 0.0625))[index, None]
    dx = aligned[..., 0] - sides * (half_width + HAND_CAPSULE_RADIUS)
    dy = ((aligned[..., 1] - 0.015).abs() - 0.025).clamp_min(0.0)
    dz = aligned[..., 2] - aligned[..., 2].clamp(half_height * 0.14, half_height * 0.64)
    return (dx.square() + dy.square() + dz.square()).sqrt()


def palm_approach_reward(
    ctx: ManagerContext, wrists: tuple[int, int], offset: torch.Tensor, sides: torch.Tensor
) -> torch.Tensor:
    """Guide palms to opposing walls before lift, without a contact-force gate."""
    frames = ctx.commands["motion"].steps[:, 0]
    distance = palm_grasp_distances(ctx, wrists, offset, sides)
    score = (0.5 * torch.exp(-distance / 0.25) + 0.5 * torch.exp(-distance / 0.08)).mean(-1)
    # Ramp in through the bend and fade out during lift.
    enter = ((frames - 75) / 35.0).clamp(0.0, 1.0)
    leave = ((170 - frames) / 25.0).clamp(0.0, 1.0)
    return score * enter * leave


@configclass(kw_only=True)
class PalmApproachCfg(RewardTermCfg):
    def __call__(self, ctx: BuildContext) -> RewardTerm:
        names = ctx.cfg.commands.motion.tracked_body_names
        wrists = tuple(names.index(name) for name in WRIST_YAW_LINKS)
        return RewardTerm(palm_approach_reward, wrists, torch.tensor(PALM_OFFSET_LOCAL), torch.tensor([1.0, -1.0]))


def lost_grasp_termination(
    ctx: ManagerContext,
    wrists: tuple[int, int],
    offset: torch.Tensor,
    sides: torch.Tensor,
    contact_mask: torch.Tensor,
    max_distance: float,
    min_force: float,
    min_steps: int,
) -> torch.Tensor:
    motion = ctx.commands["motion"]
    required = contact_mask[motion.steps[:, 0]]
    distance = palm_grasp_distances(ctx, wrists, offset, sides)
    report = ctx.sim["hand_box_contact_points"].reshape(required.shape[0], 2, -1)
    force = report[..., 1::6].clamp_min(0.0)
    valid = torch.arange(force.shape[-1], device=force.device) < report[..., :1]
    total_force = torch.where(valid, force, 0.0).sum(dim=-1)
    lost = (required & ((distance >= max_distance) | (total_force < min_force))).any(dim=-1)
    streak = motion.lost_contact_steps
    streak.copy_(torch.where(lost, streak + 1, 0))
    ctx.metrics["lost_grasp_steps"][:, 0] = streak
    return streak >= min_steps


@configclass(kw_only=True)
class LostGraspTerminationCfg(TerminationTermCfg):
    max_distance: float = 0.20
    min_force: float = 1.0
    min_steps: int = 25

    def __call__(self, ctx: BuildContext) -> TerminationTerm:
        names = ctx.cfg.commands.motion.tracked_body_names
        wrists = tuple(names.index(name) for name in WRIST_YAW_LINKS)
        data = ctx.commands["motion"].clip.extensions[CONTACT_CHANNEL].data
        contact_mask = torch.stack([_clean_hand_contact_mask(data, hand) for hand in (0, 1)], dim=-1)
        return TerminationTerm(
            lost_grasp_termination,
            wrists,
            torch.tensor(PALM_OFFSET_LOCAL),
            torch.tensor([1.0, -1.0]),
            contact_mask,
            self.max_distance,
            self.min_force,
            self.min_steps,
            metric_names=("lost_grasp_steps",),
        )


def joint_position_reward(ctx: ManagerContext, sigma: float) -> torch.Tensor:
    motion = ctx.commands["motion"]
    delta = motion.clip.joint_pos[motion.steps[:, 0]] - ctx.sim["robot_dof_pos"]
    return torch.exp(-delta.square().mean(dim=-1) / (sigma * sigma))


@configclass(kw_only=True)
class JointPositionRewardCfg(RewardTermCfg):
    sigma: float

    def __call__(self, ctx: BuildContext) -> RewardTerm:
        return RewardTerm(joint_position_reward, self.sigma)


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
