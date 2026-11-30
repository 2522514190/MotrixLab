# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Independent PC2 entry point for the 5200 visual policy, on the 9e499a6 WBT baseline."""

import argparse
import json
import signal
import time
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path

import numpy as np
from motrix_deploy_pc2.wbt_robot_only import G1WbtMotion, G1WbtPolicyProcessor, G1WbtTaskSpec
from sbto005_g1.depth import Camera
from sbto005_g1.policy import PERIOD, TrackingPolicy
from sbto005_g1.record import Record
from sbto005_g1.replay import DepthReplay

from motrix_deploy.artifact.io import read_artifact
from motrix_deploy.contracts import JointServoCommand, RobotState
from motrix_deploy.errors import ControlFailure
from motrix_deploy.runtime.lifecycle import ControllerStep
from motrix_deploy_tasks.tasks.g1_startup import G1StartupController, G1StartupSettings
from motrix_deploy_unitree.config.g1 import UnitreeG129DOFHardwareCfg


class PolicyLoop:
    def __init__(self, bundle, manifest, camera, recording):
        self.policy = policy = TrackingPolicy(bundle)
        self.camera = camera
        self.recording = recording
        self.robot = manifest.robot
        if tuple(policy.config["joints"]) != self.robot.joint_names or manifest.control.period_s != PERIOD:
            raise ValueError("PC2 robot joint order or control period differs from 5200")
        np.testing.assert_allclose(self.robot.default_joint_position, policy.default, atol=1e-6, rtol=0)
        np.testing.assert_allclose(
            [self.robot.position_lower, self.robot.position_upper],
            policy.config["joint_config"]["limits"],
            atol=1e-6,
            rtol=0,
        )
        if np.any(policy.target_limits[0] < self.robot.position_lower) or np.any(
            policy.target_limits[1] > self.robot.position_upper
        ):
            raise ValueError("Policy target clamp exceeds PC2 joint limits")
        config = manifest.task.model_dump()
        spec = G1WbtTaskSpec.model_validate(
            config
            | {
                "action_scale": policy.scale.tolist(),
                "motion_frames": policy.frames,
                "termination_ref_orientation_threshold": policy.config["termination_thresholds"]["bad_ref_ori"],
            }
        )
        motion = policy.motion
        torso_index = list(motion["body_names"]).index("torso_link")
        self.motion = G1WbtMotion(motion["joint_pos"], motion["joint_vel"], motion["body_quat_w"][:, torso_index])
        self.io = G1WbtPolicyProcessor(spec, self.robot, self.motion)
        # PC2 WBT gains match the 5200 scene. Keep one gain vector in PC2 joint order.
        self.kp = np.asarray(spec.kp, np.float32)
        self.kd = np.asarray(spec.kd, np.float32)
        self.zeros = np.zeros(29, np.float32)
        self.previous = self.zeros.copy()

    def reset(self, state):
        self.policy.reset()
        self.io.reset_reference()
        self.io.align_reference_to(state)
        self.previous.fill(0)

    def depth_frame(self):
        if isinstance(self.camera, DepthReplay):
            return self.camera.frame(self.policy.tick)
        return self.camera.fresh()

    def tick(self, state, frame):
        policy = self.policy
        obs = self.io.actor_observation(
            policy.ref,
            self.io.torso_orientation(state),
            state.base_angular_velocity * policy.config["base_angular_velocity_scale"],
            state.joint_position,
            state.joint_velocity,
            self.previous,
        )
        action = policy.infer(obs, frame.model)
        target = policy.target(action)
        sim_target = self.camera.target[policy.tick] if isinstance(self.camera, DepthReplay) else None
        self.recording.tick(policy, frame, obs, action, target, sim_target=sim_target)
        self.previous[:] = action
        policy.advance()
        return JointServoCommand(target, self.zeros, self.zeros, self.kp, self.kd)


class HardwareController:
    def __init__(self, loop, device, profile):
        self.loop = loop
        first_pose = replace(loop.robot, default_joint_position=loop.motion.joint_pos[0].astype(np.float32))
        self.startup = G1StartupController(first_pose, G1StartupSettings(), device, profile, simulation=False)
        self.started = False
        self.stop_requested = False
        self.preparation_command = None
        self.reported_startup_phase = None

    def reset(self, state):
        self.startup.reset(state)
        self.started = self.stop_requested = False
        self.preparation_command = None
        self.reported_startup_phase = None

    def request_stop(self):
        self.stop_requested = True

    def step(self, state, context):
        if self.stop_requested:
            return ControllerStep(complete=True)
        loop = self.loop
        loop.recording.check()
        if not self.started:
            decision = self.startup.step(state, context)
            if self.startup.phase != self.reported_startup_phase:
                self.reported_startup_phase = self.startup.phase
                loop.recording.phase = self.startup.phase
                print(f"Startup phase: {self.startup.phase}", flush=True)
            if not decision.complete:
                self.preparation_command = decision.command
                return decision
            # A is accepted only when posture and input depth are ready.
            frame = loop.depth_frame()
            q_error = np.max(np.abs(state.joint_position - loop.motion.joint_pos[0]))
            speed = np.max(np.abs(state.joint_velocity))
            q = state.base_orientation_xyzw
            tilt = np.arccos(np.clip(1 - 2 * (q[0] ** 2 + q[1] ** 2), -1, 1))
            if frame is None or q_error > 0.2 or speed > 1.0 or tilt > 0.5:
                self.startup.phase = "wait_policy"
                print(
                    f"A ignored: fresh depth={frame is not None}, q error={q_error:.2f} rad, "
                    f"max joint speed={speed:.2f} rad/s, pelvis tilt={tilt:.2f} rad",
                    flush=True,
                )
                return ControllerStep(command=self.preparation_command)
            loop.reset(state)
            self.started = True
            print("5200 started at reference 0", flush=True)
        policy = loop.policy
        if policy.tick >= policy.frames:
            print(f"Playback complete after {policy.frames} frames. Entering damping stop.", flush=True)
            return ControllerStep(complete=True)
        frame = loop.depth_frame()
        if frame is None:
            raise ControlFailure("depth_stale", "No fresh depth for the 5200 control tick")
        torso_z = loop.io.torso_orientation(state)[:2]
        ref_z = loop.motion.reference_quaternion_xyzw[max(0, min(policy.tick - 1, policy.frames - 1)), :2]
        gravity_error = abs(2 * (torso_z @ torso_z - ref_z @ ref_z))
        spec = loop.io.spec
        if gravity_error > spec.termination_ref_orientation_threshold:
            raise ControlFailure("task_terminated", "bad_ref_ori")
        if np.any(np.abs(state.joint_velocity) > spec.termination_joint_velocity_threshold):
            raise ControlFailure("task_terminated", "bad_dof_vel")
        violation = np.maximum(loop.robot.position_lower - state.joint_position, 0) + np.maximum(
            state.joint_position - loop.robot.position_upper, 0
        )
        if np.max(violation) > spec.termination_joint_position_threshold:
            raise ControlFailure("task_terminated", "bad_dof_pos")
        return ControllerStep(command=loop.tick(state, frame), policy_tick=True)


class ReadOnlyState:
    def __init__(self, interface, names):
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_
        from unitree_sdk2py.utils.crc import CRC

        self.latest = None
        self.hardware = UnitreeG129DOFHardwareCfg()
        self.indices = self.hardware.motor_indices(names)
        self.crc = CRC()
        ChannelFactoryInitialize(0, interface)
        self.subscriber = ChannelSubscriber("rt/lowstate", LowState_)
        self.subscriber.Init(self.receive, 1)

    def receive(self, message):
        if message.mode_machine == self.hardware.expected_mode_machine and message.crc == self.crc.Crc(message):
            self.latest = message, time.monotonic_ns()

    def read(self):
        latest = self.latest
        if latest is None or time.monotonic_ns() - latest[1] > 100_000_000:
            raise RuntimeError("No CRC-valid G1 LowState received within 100 ms")
        message, timestamp = latest
        imu = message.imu_state
        q = np.asarray(imu.quaternion, np.float32)[[1, 2, 3, 0]]
        q /= np.linalg.norm(q)
        return RobotState(
            timestamp,
            timestamp,
            np.asarray([message.motor_state[i].q for i in self.indices], np.float32),
            np.asarray([message.motor_state[i].dq for i in self.indices], np.float32),
            q,
            np.asarray(imu.gyroscope, np.float32),
            np.asarray(imu.accelerometer, np.float32),
        )


def shadow(args, loop):
    source = ReadOnlyState(args.interface, loop.robot.joint_names)
    try:
        deadline = time.monotonic() + 5
        while source.latest is None and time.monotonic() < deadline:
            time.sleep(0.02)
        loop.reset(source.read())
        start = time.monotonic()
        loop_cost = []
        tick_times = []
        replay = isinstance(loop.camera, DepthReplay)
        while args.shadow_seconds is None or time.monotonic() - start < args.shadow_seconds:
            if replay and loop.policy.tick >= loop.policy.frames:
                break
            before = time.monotonic()
            frame = loop.depth_frame()
            if frame is None:
                raise RuntimeError("Depth stale in shadow mode")
            loop.tick(source.read(), frame)
            now = time.monotonic()
            if replay or args.shadow_seconds is not None:
                loop_cost.append(now - before)
                tick_times.append(before)
            time.sleep(max(0, start + loop.policy.tick * PERIOD - now))
        return dict(
            stop="replay_complete" if replay and loop.policy.tick == loop.policy.frames else "test_time_limit",
            ticks=loop.policy.tick,
            reference=loop.policy.ref,
            tick_cost_p95_ms=float(np.percentile(loop_cost, 95)) * 1000 if loop_cost else None,
            interval_p95_ms=float(np.percentile(np.diff(tick_times), 95)) * 1000 if len(tick_times) > 1 else None,
        )
    finally:
        source.subscriber.Close()


def hardware(args, manifest, loop):
    from hydra import compose, initialize_config_module
    from omegaconf import OmegaConf

    from motrix_deploy.config import DeployRunConfig
    from motrix_deploy.runtime.control import ControlSession
    from motrix_deploy.runtime.factory import RuntimeCreateContext, create_hardware_runtime

    with initialize_config_module(config_module="motrix_deploy.config", version_base=None):
        raw = compose(
            config_name="deploy",
            overrides=[
                "task=g1-robot-only-pc2/hardware",
                f"artifact={args.robot_contract}",
                f"runtime.transport.network_interface={args.interface}",
            ],
        )
    config = OmegaConf.to_object(OmegaConf.merge(OmegaConf.structured(DeployRunConfig), raw))
    runtime = create_hardware_runtime(
        config.runtime, RuntimeCreateContext(robot=manifest.robot, control=manifest.control)
    )
    with runtime:
        manifest.robot.validate_compatible(runtime.robot.spec)
        if runtime.gamepad is None:
            raise RuntimeError("G1 operator remote is required")
        controller = HardwareController(loop, runtime.gamepad, getattr(config.runtime, "operator", None))
        runtime.bind_session(
            ControlSession(
                controller=controller,
                robot=runtime.robot,
                command_binding=None,
                period_s=PERIOD,
                state_timeout_s=manifest.control.state_timeout_s,
            )
        )
        print("Start: ramp to frame 0. A: play when ready. SELECT: stop/damping.", flush=True)
        return runtime.run().to_dict()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--camera", type=Path, default=Path("realsense_depth"))
    parser.add_argument("--replay-depth", type=Path, help="Use a MuJoCo depth trace at the current policy tick")
    parser.add_argument("--record", type=Path, required=True)
    parser.add_argument(
        "--robot-contract", type=Path, default=Path.home() / "g1-pc2-wbt-v2/artifacts/g1-robot-only-pc2.deploy"
    )
    parser.add_argument("--interface", default="eth0")
    parser.add_argument("--bind", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8520)
    parser.add_argument("--shadow-seconds", type=float)
    parser.add_argument("--arm", action="store_true", help="Enable hardware via the onboard remote Start/A sequence")
    args = parser.parse_args()
    if args.shadow_seconds is not None and (
        args.arm or not np.isfinite(args.shadow_seconds) or args.shadow_seconds < 0.1
    ):
        parser.error("--shadow-seconds requires shadow mode and a finite duration of at least 0.1 s")

    def interrupted(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupted)
    manifest = read_artifact(args.robot_contract).manifest
    cfg = json.loads((args.bundle / "deployment.json").read_text())
    replay = DepthReplay(args.replay_depth, args.bundle, cfg) if args.replay_depth else None
    depth_source = nullcontext(replay) if replay is not None else Camera(args.camera, cfg["camera"])
    loop = None
    try:
        with depth_source as camera:
            if replay is None:
                camera.wait()
            else:
                print(f"MuJoCo depth replay: {replay.metadata['profile']} seed {replay.metadata['seed']}", flush=True)
            with Record(args.record, camera, args.bind, args.port) as recording:
                loop = PolicyLoop(args.bundle, manifest, camera, recording)
                print(
                    f"{'Hardware' if args.arm else 'Read-only shadow'} preview on {args.bind}:{args.port}", flush=True
                )
                result = hardware(args, manifest, loop) if args.arm else shadow(args, loop)
                recording.check()
    except KeyboardInterrupt:
        result = dict(stop="manual_stop")
    finally:
        if loop is not None:
            loop.policy.reset()
    print(json.dumps(result), flush=True)
    return 0 if result.get("success", True) else 1


if __name__ == "__main__":
    raise SystemExit(main())
