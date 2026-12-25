# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Privileged FastSAC teacher for the physical SBTO 005 box."""

import os
from copy import deepcopy
from functools import lru_cache
from math import isfinite, radians
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

import numpy as np
import torch

from motrix_env_core import registry
from motrix_env_core.array.env import ArrayEnvState
from motrix_env_core.config import configclass
from motrix_env_core.config.scene import (
    BodyCfg,
    ContactReportField,
    ContactSensorCfg,
    ContactSensorReduce,
    SceneSensorsCfg,
    UrdfFileCfg,
    UrdfGeomCfg,
)
from motrix_env_core.manager.env import ManagerEnv
from motrix_env_core.manager.rewards import RewardTerm
from motrix_env_core.manager.terminations import ManagerTerminationsCfg
from motrix_env_core.mdp.rewards import ActionRateRewardCfg
from motrix_env_core.sim import (
    BodyLinkNetContactForceQuery,
    LinkAngularVelocityQuery,
    LinkLinearVelocityQuery,
    LinkPositionQuery,
    LinkQuaternionQuery,
    SensorValuesQuery,
)
from motrix_env_core.sim.model import (
    ActuatorKdQuery,
    BodyMassesQuery,
    GeomFrictionQuery,
    LinkCenterOfMassQuery,
    LinkInertiaQuery,
)
from motrix_env_core.sim.write import (
    ActuatorDampingWrite,
    ActuatorKpWrite,
    GeomFrictionWrite,
    LinkComWrite,
    LinkInertiaWrite,
    LinkMassWrite,
)
from motrix_env_core.torch_manager.runtime import TorchTaskProgram
from motrix_envs.config.scene.standard import StandardSceneObjsCfg
from motrix_envs.locomotion.wbt.cfg import CommandsCfg, ObservationsCfg, ResetCfg, RewardsCfg
from motrix_envs.locomotion.wbt.g1.common import G1WbtEnvCfg
from motrix_envs.locomotion.wbt.mdp.command import WbtMotionCommandCfg
from motrix_envs.locomotion.wbt.mdp.rewards import (
    GlobalBodyAngularVelocityRewardCfg,
    GlobalBodyLinearVelocityRewardCfg,
    GlobalRefOrientationRewardCfg,
    GlobalRefPositionRewardCfg,
    RelativeBodyOrientationRewardCfg,
    RelativeBodyPositionRewardCfg,
)
from motrix_envs.locomotion.wbt.mdp.sbto005_dynamics import (
    BendingJointSpeedCfg,
    TeacherDynamicsCfg,
    TorsoPitchSpeedCfg,
    effective_gains,
)
from motrix_envs.locomotion.wbt.mdp.sbto005_task import TaskState
from motrix_envs.locomotion.wbt.mdp.sbto005_teacher import (
    CONTACT_CHANNEL,
    CONTACT_NAMES,
    HAND_LINKS,
    OBJECT_CHANNELS,
    BoxPoseObsCfg,
    BoxResetCfg,
    BoxRewardCfg,
    BoxVelocityErrorObsCfg,
    HandContactRewardCfg,
    JointAccelerationSquaredCfg,
    JointPositionRewardCfg,
    JointTorqueSquaredCfg,
    LegFlexionTrackingCfg,
    PelvisHeightTrackingCfg,
    ReferenceBodyOrientationObsCfg,
    TaskComponentCfg,
    gated_grasp_reward,
)
from motrix_envs.locomotion.wbt.mdp.terminations import (
    BadBodyZTerminationCfg,
    BadRefOrientationTerminationCfg,
    BadRefZTerminationCfg,
)

TASK = "g1-29dof-wbt-largebox-sbto005-teacher"
MOTION_ENV_VAR = "MOTRIX_SBTO005_MOTION"
PLAY_PERTURBATIONS_ENV_VAR = "MOTRIX_SBTO005_PLAY_PERTURBATIONS"
HAND_CONTACT_CURRICULUM_ENV_VAR = "MOTRIX_SBTO005_HAND_CONTACT_CURRICULUM"
HAND_CONTACT_WEIGHT_ENV_VAR = "MOTRIX_SBTO005_HAND_CONTACT_WEIGHT"
HAND_CONTACT_REWARD_ENV_VAR = "MOTRIX_SBTO005_HAND_CONTACT_REWARD"
HAND_CONTACT_BLEND_ITERS_ENV_VAR = "MOTRIX_SBTO005_HAND_CONTACT_BLEND_ITERS"
HAND_CONTACT_GRASP_FRACTION_ENV_VAR = "MOTRIX_SBTO005_HAND_CONTACT_GRASP_FRACTION"
START_FRAME_ZERO_PROB_ENV_VAR = "MOTRIX_SBTO005_START_FRAME_ZERO_PROB"
HAND_CONTACT_SWITCH_ITER_ENV_VAR = "MOTRIX_SBTO005_HAND_CONTACT_SWITCH_ITER"
BOX_XY_DR_ENV_VAR = "MOTRIX_SBTO005_BOX_XY_DR"
BOX_YAW_DR_ENV_VAR = "MOTRIX_SBTO005_BOX_YAW_DR_DEG"
CLIP_FRAMES = 495
CLIP_FPS = 50
BOX_URDF = Path(__file__).resolve().parent.parent / "assets" / "objects" / "teacher005" / "box.urdf"
BOX_LINK = "baseLink"
BOX_GEOM = "largebox_collision"
BOX_HALF_EXTENTS = (0.1025, 0.0625, 0.14)
BOX_MASS = 0.6
BOX_FRICTION = (0.6, 0.0001, 0.0001)
HAND_GEOMS = ("left_hand_collision", "right_hand_collision")
END_EFFECTORS = ("left_ankle_roll_link", "right_ankle_roll_link", "left_wrist_yaw_link", "right_wrist_yaw_link")


@configclass
class TeacherRewardsCfg(RewardsCfg):
    motion_global_ref_position_error_exp: GlobalRefPositionRewardCfg = GlobalRefPositionRewardCfg(
        weight=0.5, sigma=0.4472
    )
    motion_global_ref_orientation_error_exp: GlobalRefOrientationRewardCfg = GlobalRefOrientationRewardCfg(
        weight=0.5, sigma=0.5774
    )
    motion_relative_body_position_error_exp: RelativeBodyPositionRewardCfg = RelativeBodyPositionRewardCfg(
        weight=1.0, sigma=0.4472
    )
    motion_relative_body_orientation_error_exp: RelativeBodyOrientationRewardCfg = RelativeBodyOrientationRewardCfg(
        weight=1.0, sigma=0.5774
    )
    motion_global_body_lin_vel: GlobalBodyLinearVelocityRewardCfg = GlobalBodyLinearVelocityRewardCfg(
        weight=1.0, sigma=1.4142
    )
    motion_global_body_ang_vel: GlobalBodyAngularVelocityRewardCfg = GlobalBodyAngularVelocityRewardCfg(
        weight=1.0, sigma=4.4721
    )
    motion_joint_pos: JointPositionRewardCfg = JointPositionRewardCfg(weight=2.0, sigma=0.4472)
    pelvis_height_tracking: PelvisHeightTrackingCfg = PelvisHeightTrackingCfg(weight=0.0)
    leg_flexion_tracking: LegFlexionTrackingCfg = LegFlexionTrackingCfg(weight=0.0)
    bending_joint_speed: BendingJointSpeedCfg = BendingJointSpeedCfg(weight=0.0)
    torso_pitch_speed: TorsoPitchSpeedCfg = TorsoPitchSpeedCfg(weight=0.0)
    action_rate_l2: ActionRateRewardCfg = ActionRateRewardCfg(weight=-0.1)
    box_position: BoxRewardCfg = BoxRewardCfg(weight=1.0, sigma=0.4247, quantity="position")
    box_orientation: BoxRewardCfg = BoxRewardCfg(weight=1.0, sigma=0.5372, quantity="orientation")
    box_linear_velocity: BoxRewardCfg = BoxRewardCfg(weight=1.0, sigma=0.7071, quantity="linear_velocity")
    box_angular_velocity: BoxRewardCfg = BoxRewardCfg(weight=1.0, sigma=2.2361, quantity="angular_velocity")
    left_hand_contact: HandContactRewardCfg = HandContactRewardCfg(weight=5.0, hand=0)
    right_hand_contact: HandContactRewardCfg = HandContactRewardCfg(weight=5.0, hand=1)
    joint_acceleration: JointAccelerationSquaredCfg = JointAccelerationSquaredCfg(weight=-2.5e-7)
    joint_torque: JointTorqueSquaredCfg = JointTorqueSquaredCfg(weight=-1e-5)


TASK_COMPONENTS = ("task_reach", "task_lift", "task_carry", "task_place_hold", "task_humanoid")
RELEASE = "task_release_bonus"


@configclass
class TeacherTaskRewardsCfg(TeacherRewardsCfg):
    task_reach: TaskComponentCfg = TaskComponentCfg(weight=2.0)
    task_lift: TaskComponentCfg = TaskComponentCfg(weight=3.0)
    task_carry: TaskComponentCfg = TaskComponentCfg(weight=3.5)
    task_place_hold: TaskComponentCfg = TaskComponentCfg(weight=7.5)
    task_humanoid: TaskComponentCfg = TaskComponentCfg(weight=2.0)
    task_release_bonus: TaskComponentCfg = TaskComponentCfg(weight=4.5)


@configclass
class TeacherBinaryToGraspRewardsCfg(TeacherRewardsCfg):
    left_hand_contact_binary: HandContactRewardCfg = HandContactRewardCfg(
        weight=5.0, hand=0, box_height=2 * BOX_HALF_EXTENTS[2], component="binary"
    )
    right_hand_contact_binary: HandContactRewardCfg = HandContactRewardCfg(
        weight=5.0, hand=1, box_height=2 * BOX_HALF_EXTENTS[2], component="binary"
    )


@configclass
class TeacherSplitRewardsCfg(TeacherRewardsCfg):
    left_hand_contact_height: HandContactRewardCfg = HandContactRewardCfg(
        weight=1.0, hand=0, box_height=2 * BOX_HALF_EXTENTS[2], component="height"
    )
    right_hand_contact_height: HandContactRewardCfg = HandContactRewardCfg(
        weight=1.0, hand=1, box_height=2 * BOX_HALF_EXTENTS[2], component="height"
    )


@configclass
class TeacherPolicyCfg(ObservationsCfg.PolicyCfg):
    box_pose: BoxPoseObsCfg = BoxPoseObsCfg(noise=0.01)
    box_pose_error: BoxPoseObsCfg = BoxPoseObsCfg(error=True, noise=0.01)


@configclass
class TeacherValueCfg(ObservationsCfg.ValueCfg):
    robot_body_ori_b: ReferenceBodyOrientationObsCfg = ReferenceBodyOrientationObsCfg()
    box_pose: BoxPoseObsCfg = BoxPoseObsCfg()
    box_pose_error: BoxPoseObsCfg = BoxPoseObsCfg(error=True)
    box_velocity_error: BoxVelocityErrorObsCfg = BoxVelocityErrorObsCfg()


@configclass
class TeacherObservationsCfg(ObservationsCfg):
    policy: TeacherPolicyCfg = TeacherPolicyCfg()
    value: TeacherValueCfg = TeacherValueCfg()


@configclass
class TeacherTerminationsCfg(ManagerTerminationsCfg):
    bad_ref_z: BadRefZTerminationCfg = BadRefZTerminationCfg(threshold=0.25)
    bad_ref_ori: BadRefOrientationTerminationCfg = BadRefOrientationTerminationCfg(threshold=0.8)
    bad_body_z: BadBodyZTerminationCfg = BadBodyZTerminationCfg(threshold=0.25, body_names=END_EFFECTORS)


@configclass
class TeacherResetCfg(ResetCfg):
    object_state: BoxResetCfg = BoxResetCfg(body=BOX_LINK)


@configclass
class TeacherSceneObjsCfg(StandardSceneObjsCfg):
    box: BodyCfg = BodyCfg(
        model=UrdfFileCfg(
            file=BOX_URDF,
            geoms=[UrdfGeomCfg(geom_name=BOX_GEOM, friction=BOX_FRICTION, condim=3, priority=3)],
        ),
        base_link_name=BOX_LINK,
    )


@configclass
class TeacherSceneSensorsCfg(SceneSensorsCfg):
    left_hand_box: ContactSensorCfg = ContactSensorCfg(
        geom1=HAND_GEOMS[0],
        geom2=BOX_GEOM,
        data=[ContactReportField.force],
        reduce=ContactSensorReduce.netforce,
    )
    right_hand_box: ContactSensorCfg = ContactSensorCfg(
        geom1=HAND_GEOMS[1],
        geom2=BOX_GEOM,
        data=[ContactReportField.force],
        reduce=ContactSensorReduce.netforce,
    )


@configclass
class TeacherRandomizationCfg:
    enabled: bool = True
    ground_sliding_friction: tuple[float, float] = (0.3, 1.2)
    torso_com_offset: float = 0.02
    box_mass_scale: tuple[float, float] = (0.8, 1.25)
    box_sliding_friction: tuple[float, float] = (0.4, 0.8)
    box_spin_friction: tuple[float, float] | None = None
    box_roll_friction: tuple[float, float] | None = None


def configure_box_friction(cfg: "Sbto005TeacherCfg", ranges: tuple[tuple[float, float], ...]) -> None:
    dr = cfg.randomization
    dr.box_sliding_friction, dr.box_spin_friction, dr.box_roll_friction = ranges
    cfg.scene.objs.box.model.geoms[0].condim = 6


@configclass(frozen=True, kw_only=True)
class HandContactCurriculumCfg:
    start_iteration: int
    end_iteration: int
    final_weight: float

    def __post_init__(self) -> None:
        if not 0 <= self.start_iteration < self.end_iteration:
            raise ValueError("Expected 0 <= start_iteration < end_iteration.")
        if not isfinite(self.final_weight) or self.final_weight < 0.0:
            raise ValueError("Expected a finite, nonnegative final_weight.")


@configclass(frozen=True, kw_only=True)
class RewardSchedule:
    start: int
    end: int
    initial: float
    final: float

    def scale(self, iteration: int) -> float:
        progress = min(max((iteration - self.start) / (self.end - self.start), 0.0), 1.0)
        return (1.0 - progress) * self.initial + progress * self.final


def _schedule(key: str) -> RewardSchedule | None:
    name = f"MOTRIX_SBTO005_{key}_SCHEDULE"
    if name not in os.environ:
        return None
    try:
        a, b, c, d = os.environ[name].split(",")
        schedule = RewardSchedule(start=int(a), end=int(b), initial=float(c), final=float(d))
        if 0 <= schedule.start < schedule.end and all(
            isfinite(x) and x >= 0 for x in (schedule.initial, schedule.final)
        ):
            return schedule
    except ValueError:
        pass
    raise ValueError(f"{name} requires increasing nonnegative iterations and two finite nonnegative scales.")


def _enabled(key: str) -> bool:
    name = f"MOTRIX_SBTO005_{key}"
    value = os.environ.get(name, "0")
    if value not in ("0", "1"):
        raise ValueError(f"{name} must be 0 or 1.")
    return value == "1"


@configclass(kw_only=True)
class Sbto005TeacherCfg(G1WbtEnvCfg):
    pd_residual: bool = False
    max_episode_seconds: float = CLIP_FRAMES / CLIP_FPS
    commands: CommandsCfg = CommandsCfg(
        motion=WbtMotionCommandCfg(extension_channels=(*OBJECT_CHANNELS, CONTACT_CHANNEL), hold_at_clip_end=True)
    )
    sim_reset: TeacherResetCfg = TeacherResetCfg()
    rewards: TeacherRewardsCfg = TeacherRewardsCfg()
    terminations: TeacherTerminationsCfg = TeacherTerminationsCfg()
    observations: TeacherObservationsCfg = TeacherObservationsCfg()
    randomization: TeacherRandomizationCfg = TeacherRandomizationCfg()
    dynamics: TeacherDynamicsCfg = TeacherDynamicsCfg()
    hand_contact_curriculum: HandContactCurriculumCfg | None = None
    body_track: RewardSchedule | None = None
    box_track: RewardSchedule | None = None
    task_reward: RewardSchedule | None = None
    hand_state_gated: bool = False
    hand_contact_switch_iteration: int | None = None
    hand_contact_blend_iters: int = 0
    hand_contact_grasp_fraction: float = 1.0

    def for_play(self) -> "Sbto005TeacherCfg":
        perturbations = os.environ.get(PLAY_PERTURBATIONS_ENV_VAR, "0")
        if perturbations not in ("0", "1"):
            raise ValueError(f"{PLAY_PERTURBATIONS_ENV_VAR} must be 0 or 1.")
        cfg = super().for_play()
        cfg.commands.motion.sequential_clips = False
        cfg.commands.motion.hold_at_clip_end = True
        cfg.hand_contact_curriculum = None
        if cfg.hand_contact_switch_iteration is not None:
            # Evaluate the final grasp objective even without a trainer iteration.
            cfg.hand_contact_switch_iteration = 0
            cfg.hand_contact_blend_iters = 0
        if perturbations == "1":
            cfg.sim_reset = deepcopy(self.sim_reset)
            return cfg
        policy = cfg.observations.policy
        for term in (policy.motion_ref_ori_b, policy.base_ang_vel, policy.dof_pos, policy.dof_vel):
            term.noise.amplitude = 0.0
        policy.box_pose.noise = 0.0
        policy.box_pose_error.noise = 0.0
        cfg.sim_reset.object_state.initial_xy_noise = 0.0
        cfg.sim_reset.object_state.initial_y_range = None
        cfg.sim_reset.object_state.initial_yaw_noise = 0.0
        cfg.sim_reset.object_state.hard_yaw_mix = False
        cfg.randomization.enabled = False
        cfg.dynamics.enabled = False
        cfg.actions.joint_position.action_delay_steps = (0, 0)
        return cfg


@lru_cache(maxsize=1)
def _realcam_model(source: Path) -> TemporaryDirectory:
    """Keep the shared G1 asset unchanged. Use the RealCam Stage 2 training gains."""
    folder = TemporaryDirectory(prefix="sbto005-realcam-")
    dest = Path(folder.name)
    (dest / "meshes").symlink_to(source.parent / "meshes", target_is_directory=True)
    tree = ElementTree.parse(source)
    actuators = tree.findall("./actuator/position")
    if len(actuators) != 29:
        raise ValueError("RealCam requires the 29 position actuators of G1.")
    for actuator in actuators:
        joint = actuator.attrib["joint"]
        if "knee" in joint:
            kp, kd = 100, 4
        elif "ankle" in joint:
            kp, kd = 30, 4
        elif "wrist" in joint:
            kp, kd = 20, 3
        else:
            kp, kd = 75, 3
        actuator.set("kp", str(kp))
        actuator.set("kv", str(kd))
    tree.write(dest / source.name, encoding="utf-8")
    return folder


def _motion_path() -> Path:
    source = os.environ.get(MOTION_ENV_VAR)
    if not source:
        raise ValueError(f"Set {MOTION_ENV_VAR} to the verified SBTO 005 box-motion NPZ.")
    path = Path(source).expanduser().resolve()
    with np.load(path, allow_pickle=False) as motion:
        if int(motion["num_frames"]) != CLIP_FRAMES or int(motion["fps"]) != CLIP_FPS:
            raise ValueError(f"SBTO 005 requires {CLIP_FRAMES} frames at {CLIP_FPS} Hz: {path}")
        if tuple(motion["ext_contact_computed_names"]) != CONTACT_NAMES:
            raise ValueError(f"SBTO 005 contact labels must be ordered as {CONTACT_NAMES}: {path}")
        shapes = ((3,), (4,), (3,), (3,), (len(CONTACT_NAMES),))
        for channel, shape in zip((*OBJECT_CHANNELS, CONTACT_CHANNEL), shapes, strict=True):
            if motion[f"ext_{channel}"].shape != (CLIP_FRAMES, *shape):
                raise ValueError(f"Unexpected shape for SBTO 005 channel ext_{channel}: {path}")
        for field, expected in (
            ("ext_object_geom_size", BOX_HALF_EXTENTS),
            ("ext_object_mass", (BOX_MASS,)),
            ("ext_object_friction", BOX_FRICTION),
        ):
            if not np.allclose(motion[field], expected):
                raise ValueError(f"SBTO 005 box metadata {field} must match {expected}: {path}")
    return path


def _hand_contact_curriculum() -> HandContactCurriculumCfg | None:
    value = os.environ.get(HAND_CONTACT_CURRICULUM_ENV_VAR)
    if value is None:
        return None
    try:
        start, end, weight = value.split(",")
        return HandContactCurriculumCfg(start_iteration=int(start), end_iteration=int(end), final_weight=float(weight))
    except ValueError as exc:
        raise ValueError(
            f"{HAND_CONTACT_CURRICULUM_ENV_VAR} must specify start_iteration,end_iteration,final_weight. {exc}"
        ) from exc


def _box_reset_half_range(env_var: str, unit: str) -> float:
    message = f"{env_var} must be a finite nonnegative half-range in {unit}."
    try:
        amplitude = float(os.environ.get(env_var, "0"))
    except ValueError as exc:
        raise ValueError(message) from exc
    if not isfinite(amplitude) or amplitude < 0.0:
        raise ValueError(message)
    return amplitude


@registry.envcfg(TASK)
def make_sbto005_teacher_cfg() -> Sbto005TeacherCfg:
    fixed_weight = os.environ.get(HAND_CONTACT_WEIGHT_ENV_VAR)
    contact_reward = os.environ.get(HAND_CONTACT_REWARD_ENV_VAR, "binary")
    switch = None
    blend_iters = 0
    grasp_fraction = 1.0
    if contact_reward == "binary_to_grasp":
        if HAND_CONTACT_CURRICULUM_ENV_VAR in os.environ:
            raise ValueError(f"{HAND_CONTACT_CURRICULUM_ENV_VAR} is incompatible with binary_to_grasp.")
        value = os.environ.get(HAND_CONTACT_SWITCH_ITER_ENV_VAR, "")
        if not value.isdecimal():
            raise ValueError(f"{HAND_CONTACT_SWITCH_ITER_ENV_VAR} must be a nonnegative integer.")
        switch = int(value)
        duration = os.environ.get(HAND_CONTACT_BLEND_ITERS_ENV_VAR, "0")
        if not duration.isdecimal():
            raise ValueError(f"{HAND_CONTACT_BLEND_ITERS_ENV_VAR} must be a nonnegative integer.")
        blend_iters = int(duration)
        message = f"{HAND_CONTACT_GRASP_FRACTION_ENV_VAR} must be a finite fraction in [0, 1]."
        try:
            grasp_fraction = float(os.environ.get(HAND_CONTACT_GRASP_FRACTION_ENV_VAR, "1"))
        except ValueError as exc:
            raise ValueError(message) from exc
        if not isfinite(grasp_fraction) or not 0 <= grasp_fraction <= 1:
            raise ValueError(message)
        rewards = TeacherBinaryToGraspRewardsCfg()
    elif contact_reward == "split":
        rewards = TeacherSplitRewardsCfg()
    elif contact_reward in ("binary", "grasp", "hdmi", "match"):
        rewards = TeacherRewardsCfg()
    else:
        raise ValueError(f"{HAND_CONTACT_REWARD_ENV_VAR} must be binary, match, grasp, split, hdmi or binary_to_grasp.")
    task = _schedule("TASK_REWARD")
    gated = _enabled("HAND_STATE_GATED")
    if gated or (task and (task.initial or task.final)):
        if contact_reward != "grasp":
            raise ValueError("SBTO005 physical task rewards require grasp contact points.")
        if gated and (HAND_CONTACT_CURRICULUM_ENV_VAR in os.environ or float(fixed_weight or 2) != 2):
            raise ValueError("State-gated grasp requires fixed hand weight 2.0.")
        rewards = TeacherTaskRewardsCfg()
        if not gated:
            rewards.task_release_bonus.weight = 0.0
        if task is None:
            task = RewardSchedule(start=0, end=1, initial=0.0, final=0.0)
    cfg = Sbto005TeacherCfg(
        pd_residual=_enabled("PD_RESIDUAL"),
        body_track=_schedule("BODY_TRACK"),
        box_track=_schedule("BOX_TRACK"),
        task_reward=task,
        hand_state_gated=gated,
        motion_files=(str(_motion_path()),),
        rewards=rewards,
        hand_contact_switch_iteration=switch,
        hand_contact_blend_iters=blend_iters,
        hand_contact_grasp_fraction=grasp_fraction,
        hand_contact_curriculum=_hand_contact_curriculum() if fixed_weight is None else None,
    )
    for suffix, terms in (
        (
            "BODY_POS",
            (cfg.rewards.motion_global_ref_position_error_exp, cfg.rewards.motion_relative_body_position_error_exp),
        ),
        (
            "BODY_ORI",
            (
                cfg.rewards.motion_global_ref_orientation_error_exp,
                cfg.rewards.motion_relative_body_orientation_error_exp,
            ),
        ),
        ("BODY_LIN_VEL", (cfg.rewards.motion_global_body_lin_vel,)),
        ("BODY_ANG_VEL", (cfg.rewards.motion_global_body_ang_vel,)),
        ("JOINT_POS", (cfg.rewards.motion_joint_pos,)),
    ):
        key = f"MOTRIX_SBTO005_{suffix}_SIGMA"
        if key in os.environ:
            sigma = float(os.environ[key])
            if not isfinite(sigma) or sigma <= 0:
                raise ValueError(f"{key} must be positive and finite.")
            for term in terms:
                term.sigma = sigma
    if _enabled("RELAX_TERMINATION"):
        cfg.terminations.bad_body_z.body_names = END_EFFECTORS[:2]
        cfg.terminations.bad_ref_z.threshold = 0.45
    duration_key = "MOTRIX_SBTO005_MAX_EPISODE_SECONDS"
    if duration_key in os.environ:
        duration = float(os.environ[duration_key])
        if not isfinite(duration) or duration <= 0:
            raise ValueError(f"{duration_key} must be positive and finite.")
        cfg.max_episode_seconds = duration
    if (contact_reward == "hdmi" or gated) and fixed_weight is None:
        cfg.rewards.left_hand_contact.weight = 2.0
        cfg.rewards.right_hand_contact.weight = 2.0
    if fixed_weight is not None:
        message = f"{HAND_CONTACT_WEIGHT_ENV_VAR} must be a finite nonnegative weight."
        try:
            weight = float(fixed_weight)
        except ValueError as exc:
            raise ValueError(message) from exc
        if not isfinite(weight) or weight < 0.0:
            raise ValueError(message)
        cfg.rewards.left_hand_contact.weight = weight
        cfg.rewards.right_hand_contact.weight = weight
        if isinstance(rewards, TeacherBinaryToGraspRewardsCfg):
            rewards.left_hand_contact_binary.weight = weight
            rewards.right_hand_contact_binary.weight = weight
    for name, env_var in (
        ("action_rate_l2", "MOTRIX_SBTO005_ACTION_RATE_WEIGHT"),
        ("joint_acceleration", "MOTRIX_SBTO005_JOINT_ACCELERATION_WEIGHT"),
    ):
        if env_var in os.environ:
            weight = float(os.environ[env_var])
            if not isfinite(weight) or weight > 0:
                raise ValueError(f"{env_var} must be finite and nonpositive.")
            getattr(cfg.rewards, name).weight = weight
    for name, env_var in (
        ("pelvis_height_tracking", "MOTRIX_SBTO005_PELVIS_HEIGHT_WEIGHT"),
        ("leg_flexion_tracking", "MOTRIX_SBTO005_LEG_FLEXION_WEIGHT"),
    ):
        weight = float(os.environ.get(env_var, "0"))
        if not isfinite(weight) or weight < 0.0:
            raise ValueError(f"{env_var} must be finite and nonnegative.")
        getattr(cfg.rewards, name).weight = weight
    profile = os.environ.get("MOTRIX_SBTO005_DYNAMICS_EXPERIMENT", "off")
    if profile not in ("off", "dynamics", "speed", "combined"):
        raise ValueError("MOTRIX_SBTO005_DYNAMICS_EXPERIMENT must be off/dynamics/speed/combined")
    cfg.dynamics.enabled = profile in ("dynamics", "combined")
    if cfg.dynamics.enabled:
        cfg.actions.joint_position.action_delay_steps = cfg.dynamics.delay_steps
    if profile in ("speed", "combined"):
        cfg.rewards.bending_joint_speed.weight = -0.25
        cfg.rewards.torso_pitch_speed.weight = -0.25
    box_reset = cfg.sim_reset.object_state
    if "MOTRIX_SBTO005_BOX_Y_DR" in os.environ:
        bounds = tuple(float(value) for value in os.environ["MOTRIX_SBTO005_BOX_Y_DR"].split(","))
        if len(bounds) != 2 or not all(isfinite(value) for value in bounds) or bounds[0] > bounds[1]:
            raise ValueError("MOTRIX_SBTO005_BOX_Y_DR must be finite ordered low,high bounds in meters.")
        box_reset.initial_y_range = bounds
    box_reset.initial_xy_noise = _box_reset_half_range(BOX_XY_DR_ENV_VAR, "meters")
    box_reset.initial_yaw_noise = radians(_box_reset_half_range(BOX_YAW_DR_ENV_VAR, "degrees"))
    box_reset.hard_yaw_mix = _enabled("BOX_HARD_YAW_MIX")
    if box_reset.hard_yaw_mix and not (box_reset.initial_xy_noise and box_reset.initial_yaw_noise):
        raise ValueError("BOX_HARD_YAW_MIX requires positive XY and yaw perturbations.")
    if box_reset.initial_xy_noise or box_reset.initial_yaw_noise or box_reset.initial_y_range:
        # Mix full approaches into training while keeping reference initialization later in the clip.
        cfg.commands.motion.start_at_timestep_zero_prob = 0.5
    if START_FRAME_ZERO_PROB_ENV_VAR in os.environ:
        message = f"{START_FRAME_ZERO_PROB_ENV_VAR} must be a finite probability in [0, 1]."
        try:
            prob = float(os.environ[START_FRAME_ZERO_PROB_ENV_VAR])
        except ValueError as exc:
            raise ValueError(message) from exc
        if not isfinite(prob) or not 0.0 <= prob <= 1.0:
            raise ValueError(message)
        cfg.commands.motion.start_at_timestep_zero_prob = prob
    cfg.scene.objs = TeacherSceneObjsCfg(robot=cfg.scene.objs.robot)
    cfg.scene.sensors = TeacherSceneSensorsCfg()
    contact_query = "hand_box_contact_forces"
    if contact_reward == "match":
        for reward in (cfg.rewards.left_hand_contact, cfg.rewards.right_hand_contact):
            reward.mode = "match"
            if fixed_weight is None:
                reward.weight = 0.625
    elif contact_reward != "binary":
        contact_query = "hand_box_contact_points"
        for sensor, reward in (
            (cfg.scene.sensors.left_hand_box, cfg.rewards.left_hand_contact),
            (cfg.scene.sensors.right_hand_box, cfg.rewards.right_hand_contact),
        ):
            # MotrixSim reports the contact point on geom1. Score the box surface.
            sensor.geom1, sensor.geom2 = sensor.geom2, sensor.geom1
            sensor.num = 4
            sensor.data = [ContactReportField.found, ContactReportField.force, ContactReportField.pos]
            sensor.reduce = ContactSensorReduce.none
            if contact_reward == "hdmi":
                reward.mode = "hdmi"
                reward.box_half_extents = BOX_HALF_EXTENTS
            else:
                reward.box_height = 2 * BOX_HALF_EXTENTS[2]
                if contact_reward == "split":
                    reward.component = "force"
    if _enabled("REALCAM_GAINS"):
        model = cfg.scene.objs.robot.model
        source = Path(model.file).resolve()
        model.file = Path(_realcam_model(source).name) / source.name
    if cfg.pd_residual:
        motion = cfg.commands.motion
        if cfg.actions.joint_position.action_delay_steps != (0, 0):
            raise ValueError("SBTO PD residual requires zero action delay.")
        with np.load(motion.motion_files[0], allow_pickle=False) as ref:
            pd = ref["ext_pd_target"]
            if pd.shape != (CLIP_FRAMES, 29) or not np.isfinite(pd).all():
                raise ValueError("Expected finite SBTO PD targets with shape (495, 29).")
            if tuple(ref["joint_names"]) != tuple(motion.joint_names):
                raise ValueError("PD target columns must match motion joint order.")
        motion.extension_channels = (*motion.extension_channels, "pd_target")
    cfg.scene.objs.floor.priority = 2
    cfg.actions.joint_position.safety_clip_fraction = 0.95
    cfg.queries.data.update(
        object_pos=LinkPositionQuery(link=BOX_LINK),
        object_quat=LinkQuaternionQuery(link=BOX_LINK),
        object_lin_vel=LinkLinearVelocityQuery(link=BOX_LINK),
        object_ang_vel=LinkAngularVelocityQuery(link=BOX_LINK),
        undesired_contact_forces=BodyLinkNetContactForceQuery(
            body="pelvis", exclude_links=(*END_EFFECTORS[:2], *HAND_LINKS)
        ),
    )
    cfg.queries.data[contact_query] = SensorValuesQuery(sensors=("left_hand_box", "right_hand_box"))
    cfg.queries.model.update(
        actuator_kd=ActuatorKdQuery(),
        floor_friction=GeomFrictionQuery(name="floor"),
        box_friction=GeomFrictionQuery(name=BOX_GEOM),
        box_mass=BodyMassesQuery(body=BOX_LINK),
        box_inertia=LinkInertiaQuery(name=BOX_LINK),
        torso_com=LinkCenterOfMassQuery(name="torso_link"),
    )
    return cfg


@registry.env(TASK)
class Sbto005TeacherEnv(ManagerEnv):
    """Run physical DR with optional post-clip time for delayed placement."""

    _scheduled_weights = ()

    def __init__(self, cfg: Sbto005TeacherCfg, num_envs=1, backend=None, seed=None, *, headless=False, record=None):
        super().__init__(cfg, num_envs, backend, seed, headless=headless, record=record)
        self._domain_writes = self._sample_domain() if cfg.randomization.enabled else None
        self._initializing_episode_batch = False
        self._episode_start_frame = torch.zeros(num_envs, dtype=torch.long)
        self._clip_truncated = torch.zeros(num_envs, dtype=torch.bool)
        self._time_truncated = torch.zeros(num_envs, dtype=torch.bool)
        self._hand_contact_weights: tuple[torch.Tensor, ...] = ()
        self._hand_contact_binary_weights: tuple[torch.Tensor, ...] = ()
        self._training_iteration = 0
        self.task_state = None
        if isinstance(cfg.rewards, TeacherTaskRewardsCfg):
            goal = self.command_terms["motion"].clip.extensions["object_pos_w"].data[-1]
            self.task_state = TaskState.create(goal, num_envs, cfg.commands.motion.tracked_body_names)
            self._task_columns = tuple(self._reward_terms[name].args[0] for name in (*TASK_COMPONENTS, RELEASE))
            if cfg.hand_state_gated:
                for name in ("left_hand_contact", "right_hand_contact"):
                    term = self._reward_terms[name]
                    self._reward_terms[name] = RewardTerm(gated_grasp_reward, *term.args, self.task_state.has_placed)
        self._previous_joint_velocity = self._reward_terms["joint_acceleration"].args[0]
        self._pd_effort_squared = self._reward_terms["joint_torque"].args[0]
        joint_names = self.model.bodies["robot"].joint_names
        self._actuator_joint_indices = [joint_names.index(spec.target_name) for spec in self.model.actuators]
        self._pd_reference = None
        if cfg.pd_residual:
            motion = self.command_terms["motion"]
            columns = [cfg.commands.motion.joint_names.index(a.target_name) for a in self.model.actuators]
            self._pd_reference = motion.clip.extensions["pd_target"].data[:, columns].contiguous()
        self._force_limits = torch.tensor([spec.force_range for spec in self.model.actuators], dtype=torch.float32).T
        count = len(self.model.actuators)
        self._effective_kp = self.model.others["actuator_kp"].expand(num_envs, count).clone()
        self._effective_kd = self.model.others["actuator_kd"].expand(num_envs, count).clone()
        self._delay_hold_target = torch.zeros(num_envs, count)
        self._delay_warmup = torch.zeros(num_envs, dtype=torch.long)
        self._dynamics_samples = torch.ones(num_envs, count, 4)
        self._dynamics_metric_values = torch.ones(num_envs, 4)
        self._dynamics_generator = torch.Generator().manual_seed(self._build_seed + 0xD12)
        self._dynamics_writes = (
            self.sim.compile_writes(
                {
                    "kp": ActuatorKpWrite(tuple(a.name for a in self.model.actuators)),
                    "kd": ActuatorDampingWrite(tuple(a.name for a in self.model.actuators)),
                },
                reset=False,
            )
            if cfg.dynamics.enabled
            else None
        )

    def _sample_domain(self):
        dr = self.cfg.randomization
        generator = torch.Generator().manual_seed(self._build_seed)
        program = self.sim.compile_writes(
            {
                "floor_friction": GeomFrictionWrite(("floor",)),
                "box_friction": GeomFrictionWrite((BOX_GEOM,)),
                "box_mass": LinkMassWrite((BOX_LINK,)),
                "box_inertia": LinkInertiaWrite((BOX_LINK,)),
                "torso_com": LinkComWrite(("torso_link",)),
            },
            reset=False,
        )
        nominal = self.model.others
        for name, (low, high) in (
            ("floor_friction", dr.ground_sliding_friction),
            ("box_friction", dr.box_sliding_friction),
        ):
            friction = program.buffer(name)
            friction[:, 0] = nominal[name]
            friction[:, 0, 0].uniform_(low, high, generator=generator)
        mass_scale = torch.empty((self.num_envs, 1)).uniform_(*dr.box_mass_scale, generator=generator)
        program.buffer("box_mass")[:] = nominal["box_mass"] * mass_scale
        program.buffer("box_inertia")[:, 0] = nominal["box_inertia"] * mass_scale
        amp = dr.torso_com_offset
        com_offset = torch.empty((self.num_envs, 1, 3)).uniform_(-amp, amp, generator=generator)
        program.buffer("torso_com")[:] = nominal["torso_com"] + com_offset
        for index, limits in enumerate((dr.box_spin_friction, dr.box_roll_friction), start=1):
            if limits is not None:
                program.buffer("box_friction")[:, 0, index].uniform_(*limits, generator=generator)
        return program

    def init_state(self):
        self._initializing_episode_batch = True
        try:
            return super().init_state()
        finally:
            self._initializing_episode_batch = False

    def _build_task_program(self) -> TorchTaskProgram:
        program = super()._build_task_program()
        names = ("left_hand_contact", "right_hand_contact")
        indices = {term.name: term.index for term in self.manager_layout.rewards}
        self._hand_contact_weights = tuple(program.reward_weights[indices[name]] for name in names)
        if self.cfg.hand_contact_switch_iteration is not None:
            self._hand_contact_binary_weights = tuple(
                program.reward_weights[indices[f"{name}_binary"]] for name in names
            )
        self._scheduled_weights = []
        for schedule, group in (
            (self.cfg.body_track, [name for name in indices if name.startswith("motion_")]),
            (self.cfg.box_track, [name for name in indices if name.startswith("box_")]),
            (self.cfg.task_reward, [name for name in TASK_COMPONENTS if name in indices]),
        ):
            if schedule is not None:
                targets = [
                    (program.reward_weights[indices[name]], getattr(self.cfg.rewards, name).weight) for name in group
                ]
                self._scheduled_weights.append((schedule, targets))
        self.set_training_iteration(self._training_iteration)
        return program

    def set_training_iteration(self, iteration: int) -> None:
        # The trainer sets the iteration before init_state compiles the reward kernel.
        self._training_iteration = iteration
        if not self._hand_contact_weights:
            return
        for schedule, targets in self._scheduled_weights:
            scale = schedule.scale(iteration)
            for target, weight in targets:
                target.fill_(weight * scale)
        switch = self.cfg.hand_contact_switch_iteration
        if switch is not None:
            duration = self.cfg.hand_contact_blend_iters
            progress = min(max((iteration - switch) / duration, 0.0), 1.0) if duration else float(iteration >= switch)
            fraction = progress * self.cfg.hand_contact_grasp_fraction
            for binary, grasp, term in zip(
                self._hand_contact_binary_weights,
                self._hand_contact_weights,
                (self.cfg.rewards.left_hand_contact, self.cfg.rewards.right_hand_contact),
                strict=True,
            ):
                grasp_weight = term.weight * fraction
                binary.fill_(term.weight - grasp_weight)
                grasp.fill_(grasp_weight)
            return
        curriculum = self.cfg.hand_contact_curriculum
        if curriculum is None:
            return
        progress = (iteration - curriculum.start_iteration) / (curriculum.end_iteration - curriculum.start_iteration)
        progress = min(max(progress, 0.0), 1.0)
        initial_weights = (self.cfg.rewards.left_hand_contact.weight, self.cfg.rewards.right_hand_contact.weight)
        for target, initial in zip(self._hand_contact_weights, initial_weights, strict=True):
            target.fill_(initial + (curriculum.final_weight - initial) * progress)

    def _make_metrics_view(self):
        metrics = super()._make_metrics_view()
        metrics.update(
            episode_start_frame=self._episode_start_frame,
            episode_clip_end=self._clip_truncated,
            episode_timeout=self._time_truncated,
        )
        if self._dynamics_writes is not None:
            metrics["action_delay_steps"] = self.action_terms["joint_position"].state.delay_steps
            for index, name in enumerate(("kp_scale", "kd_scale", "motor_strength", "extra_damping_fraction")):
                metrics[name] = self._dynamics_metric_values[:, index]
        if self._hand_contact_binary_weights:
            metrics["hand_contact_binary_weight"] = self._hand_contact_binary_weights[0]
            metrics["hand_contact_grasp_weight"] = self._hand_contact_weights[0]
        elif self._hand_contact_weights:
            metrics["hand_contact_weight"] = self._hand_contact_weights[0]
        return metrics

    def _reset_sim_rows(self, env_ids: torch.Tensor, episode_reset: torch.Tensor) -> None:
        if self._initializing_episode_batch:
            # Initial reset uses synthetic done flags, which should not update the adaptive failure sampler.
            self._state.terminated[env_ids] = False
        super()._reset_sim_rows(env_ids, episode_reset)
        episode_ids = env_ids[episode_reset]
        if self.task_state is not None:
            self.task_state.reset(episode_ids, self.sim_data["object_pos"])
        self._episode_start_frame[episode_ids] = self.command_terms["motion"].steps[episode_ids, 0]
        if self._domain_writes is not None:
            self._domain_writes.execute(env_ids)
        self._reset_dynamics(episode_ids, env_ids)

    def _reset_dynamics(self, episode_ids: torch.Tensor, all_ids: torch.Tensor) -> None:
        if self._dynamics_writes is None:
            return
        dr = self.cfg.dynamics
        count = len(self.model.actuators)
        samples = torch.empty(episode_ids.numel(), count, 4)
        for index, bounds in enumerate((dr.kp_scale, dr.kd_scale, dr.strength_scale, dr.extra_damping_fraction)):
            samples[:, :, index].uniform_(*bounds, generator=self._dynamics_generator)
        self._dynamics_samples[episode_ids] = samples
        self._dynamics_metric_values[episode_ids] = samples.mean(dim=1)
        kp, kd = effective_gains(
            self.model.others["actuator_kp"], self.model.others["actuator_kd"], *samples.unbind(dim=-1)
        )
        self._effective_kp[episode_ids] = kp
        self._effective_kd[episode_ids] = kd
        self._dynamics_writes.buffer("kp")[:] = self._effective_kp
        self._dynamics_writes.buffer("kd")[:] = self._effective_kd
        self._dynamics_writes.execute(all_ids)
        self._delay_hold_target[episode_ids] = self.sim_data["robot_dof_pos"][episode_ids][
            :, self._actuator_joint_indices
        ]
        self._delay_warmup[episode_ids] = self.action_terms["joint_position"].state.delay_steps[episode_ids]

    def apply_action(self, actions: torch.Tensor, state: ArrayEnvState) -> ArrayEnvState:
        if self._pd_reference is not None:
            # Same per-lane frame as the observation, including adaptive resets and final-frame holds.
            frames = self.command_terms["motion"].steps[:, 0]
            self.action_terms["joint_position"].target_offset = self._pd_reference[frames]
        return super().apply_action(actions, state)

    def physics_step(self) -> None:
        self._previous_joint_velocity.copy_(self.sim_data["robot_dof_vel"])
        indices = self._actuator_joint_indices
        target = self._action_writes.buffer("joint_position")
        if self._dynamics_writes is not None:
            warming = self._delay_warmup > 0
            target[warming] = self._delay_hold_target[warming]
            if warming.any():
                self._action_writes.execute()
            self._delay_warmup.sub_(1).clamp_min_(0)
        kp = self._effective_kp
        kd = self._effective_kd
        effort = (
            kp * (target - self.sim_data["robot_dof_pos"][:, indices]) - kd * self._previous_joint_velocity[:, indices]
        )
        effort.clamp_(*self._force_limits)
        self._pd_effort_squared.copy_(effort.square().sum(dim=-1))
        super().physics_step()

    def _execute_evaluate_kernel(self) -> None:
        # Manager has refreshed all post-physics reads. Update once, before either hand is scored.
        if self.task_state is not None:
            self._evaluate_task(self.task_state, self.sim_data, self._task_columns)
        super()._execute_evaluate_kernel()

    @staticmethod
    @torch.compile(dynamic=False, fullgraph=True)
    def _evaluate_task(task, sim, columns):
        task.update(sim)
        for column, value in zip(columns, task.rewards(sim).unbind(1), strict=True):
            column.copy_(value)

    def _update_truncate(self) -> None:
        super()._update_truncate()
        state = self._state
        motion = self.command_terms["motion"]
        clip_ended = motion.clip_ended[:, 0]
        # Extended windows keep the last command and allow late placement until timeout.
        finished = clip_ended
        if self.cfg.max_episode_seconds is not None and self.cfg.max_episode_seconds > CLIP_FRAMES / CLIP_FPS:
            finished = clip_ended & state.truncated
        self._clip_truncated.copy_(finished & ~state.terminated)
        self._time_truncated.copy_(state.truncated & ~state.terminated & ~clip_ended)
        state.truncated.copy_(self._clip_truncated | self._time_truncated)
        # The Manager advances after scoring. Attribute failures to the scored reference frame.
        motion.steps[:, 0] -= (state.terminated & ~clip_ended).to(motion.steps.dtype)
