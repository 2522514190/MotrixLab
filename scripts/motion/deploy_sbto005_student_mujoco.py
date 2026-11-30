# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Export the distilled SBTO005 Student and run frame-zero trials in MuJoCo."""

import argparse
import hashlib
import json
import os
import shutil
import tempfile
import time
from collections import Counter
from math import isfinite
from pathlib import Path

import mujoco as mj
import numpy as np
import onnxruntime as ort
import torch
from deploy_sbto005_mujoco import TeacherPlayback, compile_scene, load_bundle

from motrix_envs.locomotion.wbt.g1.sbto005_distill import camera, depth_noise, visibility
from motrix_envs.locomotion.wbt.g1.sbto005_distill.evaluation import score
from motrix_envs.locomotion.wbt.g1.sbto005_distill.policy import (
    ACTION_SIZE,
    STATE_SIZE,
    STATE_TERMS,
    Student,
    student_terms,
)
from motrix_envs.locomotion.wbt.g1.sbto005_distill.rollout import make_env
from motrix_envs.locomotion.wbt.g1.sbto005_teacher import MOTION_ENV_VAR, make_sbto005_teacher_cfg

TASK = "g1-29dof-wbt-largebox-sbto005-student"
# MuJoCo's ray mask has six entries. The G1 model uses groups 0 and 2.
MUJOCO_HEAD_GROUP = 5


class StatefulActor:
    """ONNX adapter used by MuJoCo evaluators; each episode must call reset()."""

    def __init__(self, session):
        self.session = session
        self.recurrent = any(i.name == "h_in" for i in session.get_inputs())
        self.reset()

    def reset(self):
        self.h = np.zeros((1, 1, 256), np.float32)

    def run(self, outputs, inputs):
        if not self.recurrent:
            return self.session.run(outputs, inputs)
        action, hidden = self.session.run(
            ["action", "h_out"], {"obs_prop": inputs["state"], "depth": inputs["depth"], "h_in": self.h}
        )
        if not np.isfinite(action).all() or not np.isfinite(hidden).all():
            self.reset()
            raise RuntimeError("Non-finite recurrent policy output")
        self.h = hidden
        return [action]


def open_actor(bundle: Path):
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    return StatefulActor(ort.InferenceSession(str(bundle / "policy.onnx"), options, providers=["CPUExecutionProvider"]))


def export_bundle(checkpoint: Path, motion: Path, bundle: Path) -> None:
    if bundle.exists():
        raise FileExistsError(f"Choose a new deployment bundle directory: {bundle}")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    recurrent = saved.get("architecture") == "sbto005_cnn_gru_v1"
    if recurrent:
        from motrix_envs.locomotion.wbt.g1.sbto005_distill.recurrent_policy import from_checkpoint
        from motrix_envs.locomotion.wbt.g1.sbto005_distill.recurrent_training import isolate_baseline

        if hashlib.sha256(motion.read_bytes()).hexdigest() != saved["motion_sha256"]:
            raise ValueError("GRU export requires the same reference motion used for distillation.")
        isolate_baseline(motion)
    else:
        os.environ[MOTION_ENV_VAR] = str(motion.resolve())
    env = make_env(1, 1001, evaluation=True, perturbations=False, box_xy=0.0, box_yaw=0.0)
    actor = (
        from_checkpoint(saved)
        if recurrent
        else Student(torch.from_numpy(env.action_space.low), torch.from_numpy(env.action_space.high))
    ).eval()
    weights = saved["student"]
    torch.testing.assert_close(weights["center"], actor.center, rtol=0, atol=1e-6)
    torch.testing.assert_close(weights["half_range"], actor.half_range, rtol=0, atol=1e-6)
    actor.load_state_dict(weights)
    observations = env.init_state().obs.policy
    motrix_state = observations.index_select(1, student_terms(env))
    motrix_depth = camera.student_depth(env.sim_data[camera.DEPTH])

    cfg = make_sbto005_teacher_cfg()
    # The existing MuJoCo compiler supports sites, but depth is provided by our native MuJoCo raycaster.
    robot = cfg.scene.objs.robot
    from motrix_env_core.config.scene import SiteCfg

    robot.model.sites.append(
        SiteCfg(
            name=camera.SITE,
            parent_link_name="torso_link",
            position=camera.MOUNT_POSITION,
            rotation=camera.optical_rotation(),
        )
    )

    def configure_spec(spec: mj.MjSpec) -> None:
        heads = [
            geom for geom in spec.geoms if geom.name.endswith("head_collision") or geom.meshname.endswith("head_link")
        ]
        if len(heads) != 2 or any(geom.group == MUJOCO_HEAD_GROUP for geom in spec.geoms):
            raise ValueError("Unexpected G1 head geometry or group assignments")
        for geom in heads:
            geom.group = MUJOCO_HEAD_GROUP

    model, config, _ = compile_scene(cfg, env, motion, configure_spec)
    projection = camera.projection()
    config.update(
        task=TASK,
        source_checkpoint=str(checkpoint.resolve()),
        source_checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        motion_sha256=hashlib.sha256(motion.read_bytes()).hexdigest(),
        state_terms=list(STATE_TERMS),
        inputs={"state": [1, STATE_SIZE], "depth": [1, 1, camera.HEIGHT, camera.WIDTH]},
        outputs={"actions": [1, ACTION_SIZE]},
        camera=dict(
            site=robot.resolve_name(camera.SITE),
            width=camera.WIDTH,
            height=camera.HEIGHT,
            fx=projection.fx,
            fy=projection.fy,
            cx=projection.cx,
            cy=projection.cy,
            near=camera.NEAR,
            far=camera.FAR,
            excluded_geom_group=MUJOCO_HEAD_GROUP,
        ),
        box_xy_low_m=list(visibility.XY_LOW),
        box_xy_high_m=list(visibility.XY_HIGH),
        box_yaw_dr_deg=visibility.YAW_DEG,
        min_box_pixels=visibility.MIN_BOX_PIXELS,
        xy_retries=visibility.XY_RETRIES,
        pose_retries=visibility.POSE_RETRIES,
        depth_noise=dict(
            strength=1.0,
            gaussian_std=depth_noise.GAUSSIAN_STD,
            salt_probability=depth_noise.SALT_PROB,
            rectangles=depth_noise.RECT_COUNT,
            rectangle_size=depth_noise.RECT_SIZE,
            max_lag=depth_noise.MAX_LAG,
            hold_probability=depth_noise.HOLD_PROB,
        ),
    )
    if recurrent:
        config["depth_noise"].update(
            max_lag=3,
            hold_probability=0.1,
            refresh_steps=[1, 2],
            camera_rpy_deg=[0.0, 0.0, 0.0],
            camera_translation_m=0.0,
            near_hole_probability=0.3,
            near_hole_bottom_fraction=0.4,
            near_hole_depth_m=0.35,
        )
        config.update(
            architecture=saved["architecture"],
            depth_pipeline="gru_v1",
            initial_visibility_filter=False,
            initial_occlusion_resampling=False,
            inputs={"obs_prop": [1, STATE_SIZE], "depth": [1, 1, camera.HEIGHT, camera.WIDTH], "h_in": [1, 1, 256]},
            outputs={"action": [1, ACTION_SIZE], "h_out": [1, 1, 256]},
        )
    config["observation_noise"] = {k: v for k, v in config["observation_noise"].items() if k in STATE_TERMS}
    bundle.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=bundle.parent, prefix=f".{bundle.name}-") as directory:
        staging = Path(directory)
        torch.onnx.export(
            actor,
            (motrix_state, motrix_depth, torch.zeros(1, 1, 256)) if recurrent else (motrix_state, motrix_depth),
            str(staging / "policy.onnx"),
            input_names=["obs_prop", "depth", "h_in"] if recurrent else ["state", "depth"],
            output_names=["action", "h_out"] if recurrent else ["actions"],
            opset_version=17,
            dynamo=False,
        )
        mj.mj_saveModel(model, str(staging / "scene.mjb"))
        shutil.copyfile(motion, staging / "motion.npz")
        (staging / "deployment.json").write_text(json.dumps(config, indent=2) + "\n")
        _, ref = load_bundle(staging)
        sim = StudentPlayback(staging, config, ref, False, 1001)
        state = sim.observation(0)
        np.testing.assert_allclose(state, motrix_state.numpy(), atol=2e-5, rtol=0)
        simulated_depth, _ = sim.raw_depth()
        mujoco_depth = camera.student_depth(simulated_depth)
        session = open_actor(staging)
        errors = []
        generator = torch.Generator().manual_seed(1001)
        inputs = [(motrix_state, motrix_depth), (torch.from_numpy(state), mujoco_depth)]
        for _ in range(16):
            inputs.append(
                (
                    motrix_state + torch.randn(motrix_state.shape, generator=generator) * 0.1,
                    torch.rand(motrix_depth.shape, generator=generator),
                )
            )
        with torch.inference_mode():
            for state_input, depth_input in inputs:
                if recurrent:
                    expected, _ = actor(state_input, depth_input, torch.from_numpy(session.h.copy()))
                    expected = expected.numpy()
                else:
                    expected = actor(state_input, depth_input).numpy()
                actual = session.run(["actions"], {"state": state_input.numpy(), "depth": depth_input.numpy()})[0]
                np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)
                errors.append(float(np.abs(expected - actual).max()))
        hidden_errors = []
        if recurrent:
            scripted = torch.jit.script(actor)
            scripted.save(str(staging / "policy.ts"))
            hidden = torch.randn(1, 1, 256, generator=generator)
            session.reset()
            session.h = hidden.numpy().copy()
            for frame in range(495):
                if frame in (71, 193, 410):
                    hidden.zero_()
                    session.reset()
                state_input = torch.randn(1, STATE_SIZE, generator=generator)
                depth_input = torch.rand(1, 1, camera.HEIGHT, camera.WIDTH, generator=generator)
                with torch.no_grad():
                    expected, hidden = actor(state_input, depth_input, hidden)
                    scripted_action, scripted_h = scripted(state_input, depth_input, torch.from_numpy(session.h.copy()))
                actual = session.run(["actions"], {"state": state_input.numpy(), "depth": depth_input.numpy()})[0]
                np.testing.assert_allclose(actual, expected.numpy(), atol=1e-5, rtol=0)
                np.testing.assert_allclose(session.h, hidden.numpy(), atol=1e-5, rtol=0)
                np.testing.assert_allclose(scripted_action.numpy(), expected.numpy(), atol=1e-5, rtol=0)
                np.testing.assert_allclose(scripted_h.numpy(), hidden.numpy(), atol=1e-5, rtol=0)
                errors.append(float(np.abs(actual - expected.numpy()).max()))
                hidden_errors.append(float(np.abs(session.h - hidden.numpy()).max()))
        delta = (mujoco_depth - motrix_depth).abs().numpy() * camera.FAR
        config["parity"] = {
            "matched_frame0_max_state_abs_error": float(np.abs(state - motrix_state.numpy()).max()),
            "onnx_max_action_abs_error": max(errors),
            "frame0_depth_median_abs_error_m": float(np.median(delta)),
            "frame0_depth_mean_abs_error_m": float(np.mean(delta)),
        }
        if recurrent:
            config["parity"].update(
                onnx_max_hidden_abs_error=max(hidden_errors), recurrent_steps=495, recurrent_resets=[71, 193, 410]
            )
        (staging / "deployment.json").write_text(json.dumps(config, indent=2) + "\n")
        staging.rename(bundle)
    print(json.dumps(config["parity"]), flush=True)
    print(f"Exported {bundle.resolve()}", flush=True)


class StudentPlayback(TeacherPlayback):
    def __init__(self, bundle: Path, config: dict, motion: dict, dr: bool, seed: int):
        super().__init__(bundle, config, motion, dr, seed)
        lens = config["camera"]
        self.site = self.model.site(lens["site"]).id
        self.shape = (lens["height"], lens["width"])
        x, y = np.meshgrid(
            (np.arange(lens["width"]) + 0.5 - lens["cx"]) / lens["fx"],
            (np.arange(lens["height"]) + 0.5 - lens["cy"]) / lens["fy"],
        )
        rays = np.stack((x, y, np.ones_like(x)), axis=-1).reshape(-1, 3)
        lengths = np.linalg.norm(rays, axis=1)
        self.rays = rays / lengths[:, None]
        self.ray_z = 1.0 / lengths
        self.geoms = np.empty(len(rays), dtype=np.int32)
        self.distances = np.empty(len(rays), dtype=np.float64)
        self.geom_group = np.ones(6, dtype=np.uint8)
        self.geom_group[lens["excluded_geom_group"]] = 0
        self.depth_noise = depth_noise.DepthNoise(1, torch.device("cpu"), seed + 89471)
        self.fresh = torch.arange(1)
        self.box_mask = self.reset_box_pose(seed)
        self.domain_sample["clean_initial_box_pixels"] = int(self.box_mask.sum())
        self.recurrent_depth = None
        self.depth_age = None
        if config.get("depth_pipeline") == "gru_v1":
            from motrix_envs.locomotion.wbt.g1.sbto005_distill.recurrent_depth import RecurrentDepth

            self.recurrent_depth = RecurrentDepth(1, torch.device("cpu"), seed + 89471)

    def raw_depth(self, pose=None) -> tuple[torch.Tensor, torch.Tensor]:
        lens = self.config["camera"]
        if pose is None:
            position = self.data.site_xpos[self.site]
            rotation = self.data.site_xmat[self.site].reshape(3, 3)
        else:
            from motrix_env_core.math.quaternion import to_matrix

            position = pose[:3]
            rotation = to_matrix(pose[3:])
        directions = np.ascontiguousarray(self.rays @ rotation.T)
        mj.mj_multiRay(
            self.model,
            self.data,
            position,
            directions.ravel(),
            self.geom_group,
            True,
            -1,
            self.geoms,
            self.distances,
            None,
            len(self.rays),
            lens["far"] / self.ray_z.min(),
        )
        z = self.distances * self.ray_z
        valid = (z >= lens["near"]) & (z < lens["far"])
        raw = np.where(valid, z, lens["far"]).reshape(1, *self.shape).astype(np.float32)
        mask = (valid & (self.geoms == self.box_geom)).reshape(1, 1, *self.shape)
        return torch.from_numpy(raw), torch.from_numpy(mask)

    def reset_box_pose(self, seed: int) -> torch.Tensor:
        condition = self.config.get("paired_box_condition")
        if condition is None and self.config.get("initial_visibility_filter") is False:
            condition = "randomized"
        if not self.dr or condition == "fixed":
            return self.raw_depth()[1]
        pose = self.data.qpos[self.box_qpos : self.box_qpos + 7]
        if "box_yaw_override_deg" in self.config:
            yaw_rng = np.random.default_rng(np.random.SeedSequence([seed, 2]))
        else:
            yaw_rng = self.box_rng
        yaw = float(yaw_rng.uniform(-self.config["box_yaw_dr_deg"], self.config["box_yaw_dr_deg"]))
        rot = np.empty(4)
        mj.mju_axisAngle2Quat(rot, np.array([0.0, 0.0, 1.0]), np.deg2rad(yaw))
        orientation = np.empty(4)
        mj.mju_mulQuat(orientation, rot, self.motion["ext_object_quat_w"][0])
        reference_xy = self.motion["ext_object_pos_w"][0, :2]
        if condition == "randomized":
            offset = self.box_rng.uniform(self.config["box_xy_low_m"], self.config["box_xy_high_m"])
            pose[:2] = reference_xy + offset
            pose[3:] = orientation
            mj.mj_forward(self.model, self.data)
            self.domain_sample.update(box_initial_offset_xy_m=offset.tolist(), box_initial_yaw_deg=yaw)
            return self.raw_depth()[1]
        for attempt in range(self.config["pose_retries"] + 1):
            if attempt:
                self.reset()
            pose[3:] = orientation
            for xy_attempt in range(self.config["xy_retries"] + 1):
                offset = self.box_rng.uniform(self.config["box_xy_low_m"], self.config["box_xy_high_m"])
                pose[:2] = reference_xy + offset
                mj.mj_forward(self.model, self.data)
                _, mask = self.raw_depth()
                if int(mask.sum()) >= self.config["min_box_pixels"]:
                    self.domain_sample.update(
                        box_initial_offset_xy_m=offset.tolist(),
                        box_initial_yaw_deg=yaw,
                        pose_retries=attempt,
                        xy_retries=xy_attempt,
                    )
                    return mask
        raise RuntimeError("Student reset exhausted box-visibility retries")

    def observation(self, frame: int) -> np.ndarray:
        terms = self.state_terms(frame)
        return np.concatenate(
            [self.add_observation_noise(name, terms[name]) for name in STATE_TERMS], dtype=np.float32
        )[None]

    def depth(self, frame: int) -> np.ndarray:
        if self.recurrent_depth is not None:
            from types import SimpleNamespace

            raw, _ = self.raw_depth()
            proxy = SimpleNamespace(sim_data={camera.DEPTH: raw})
            fresh = self.fresh if frame == 0 else self.fresh[:0]
            strength = self.config["depth_noise"]["strength"] if self.dr else 0.0
            image, age = self.recurrent_depth.observe(proxy, fresh, strength)
            self.depth_age = int(age[0]) * 0.02
            return image.float().numpy()
        raw, _ = self.raw_depth()
        fresh = self.fresh if frame == 0 else self.fresh[:0]
        strength = self.config["depth_noise"]["strength"] if self.dr else 0.0
        mask = (
            None
            if self.config.get("paired_box_condition") or self.config.get("initial_visibility_filter") is False
            else self.box_mask
        )
        return self.depth_noise.frame(raw, fresh, mask, strength).float().numpy()


def play_bundle(
    bundle: Path,
    trials: int,
    seed: int,
    viewer: bool,
    dr: bool,
    *,
    box_condition: str | None = None,
    box_xy_dr: float | None = None,
    box_yaw_dr: float | None = None,
) -> dict:
    config, motion = load_bundle(bundle)
    if box_xy_dr is not None or box_yaw_dr is not None:
        if not dr or box_condition != "randomized":
            raise ValueError("Custom box DR requires DR and the randomized box condition")
        if any(not isfinite(value) or value < 0 for value in (box_xy_dr, box_yaw_dr) if value is not None):
            raise ValueError("Box DR half-ranges must be finite and nonnegative")
    if box_xy_dr is not None:
        config["box_xy_low_m"] = [-box_xy_dr, -box_xy_dr]
        config["box_xy_high_m"] = [box_xy_dr, box_xy_dr]
    if box_yaw_dr is not None:
        config["box_yaw_dr_deg"] = config["box_yaw_override_deg"] = box_yaw_dr
    if box_condition is not None:
        config["paired_box_condition"] = box_condition
    if config["task"] != TASK or config["state_terms"] != list(STATE_TERMS):
        raise ValueError("Expected a distilled SBTO005 Student bundle")
    session = open_actor(bundle)
    reference = motion["ext_object_pos_w"]
    gui = None
    if viewer:
        from motrix_deploy_mujoco.viewer import MujocoGlfwViewer
        from motrix_env_core.config.scene import SystemCameraCfg

        center = (reference[0] + reference[-1]) * 0.5
        gui = MujocoGlfwViewer(
            mj,
            SystemCameraCfg(
                lookat=(float(center[0]), float(center[1]), 0.65), distance=3.4, azimuth=115, elevation=-15
            ),
        )
    results = []
    for trial_seed in range(seed, seed + trials):
        sim = StudentPlayback(bundle, config, motion, dr, trial_seed)
        session.reset()
        positions, speed = [], []
        first_image = None
        try:
            if gui is not None:
                gui.open(sim.model, sim.data)
            start = time.monotonic()
            for frame in range(len(reference)):
                depth = sim.depth(frame)
                if frame == 0:
                    first_image = int(((torch.from_numpy(depth) < 1) & sim.box_mask).sum())
                action = session.run(["actions"], {"state": sim.observation(frame), "depth": depth})[0][0]
                sim.step(action)
                positions.append(sim.data.xpos[sim.box].copy())
                speed.append(float(np.linalg.norm(sim.data.qvel[sim.box_qvel : sim.box_qvel + 3])))
                failures = sim.failures(min(frame + 1, len(reference) - 1))
                if gui is not None:
                    try:
                        gui.sync()
                    except KeyboardInterrupt:
                        failures.append("viewer_closed")
                    time.sleep(max(0, start + sim.data.time - time.monotonic()))
                if failures:
                    break
        finally:
            session.reset()
            if gui is not None:
                gui.close()
        completed = len(positions) == len(reference) and not failures
        results.append(
            {
                "seed": trial_seed,
                "steps": len(positions),
                "failure_terms": failures,
                "first_actor_box_pixels": first_image,
                "domain_sample": sim.domain_sample,
                **score(np.array(positions), np.array(speed), reference, completed),
            }
        )
        if len(results) % 20 == 0:
            print(f"{len(results)}/{trials} MuJoCo trials complete", flush=True)
        if "viewer_closed" in failures:
            break
    return {
        "task": TASK,
        "source_checkpoint": config["source_checkpoint"],
        "dr": dr,
        "box_condition": box_condition,
        "box_xy_low_m": config["box_xy_low_m"] if dr and box_condition != "fixed" else [0.0, 0.0],
        "box_xy_high_m": config["box_xy_high_m"] if dr and box_condition != "fixed" else [0.0, 0.0],
        "box_yaw_dr_deg": config["box_yaw_dr_deg"] if dr and box_condition != "fixed" else 0.0,
        "depth_noise_strength": config["depth_noise"]["strength"] if dr else 0.0,
        "start_frame": 0,
        "seed": seed,
        "mujoco_version": mj.__version__,
        "count": len(results),
        "successes": sum(r["success"] for r in results),
        "stable_lifts": sum(r["lift_start"] is not None for r in results),
        "completed": sum(r["complete"] for r in results),
        "outcomes": dict(Counter(r["outcome"] for r in results)),
        "median_final_error_m": float(np.median([r["final_position_error_m"] for r in results])),
        "trials": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export")
    export.add_argument("--checkpoint", type=Path, required=True)
    export.add_argument("--motion", type=Path, required=True)
    export.add_argument("--bundle", type=Path, required=True)
    play = commands.add_parser("play")
    play.add_argument("--bundle", type=Path, required=True)
    play.add_argument("--trials", type=int, default=1)
    play.add_argument("--seed", type=int, default=1001)
    play.add_argument("--viewer", action="store_true")
    play.add_argument("--clean", action="store_true", help="Disable DR and depth noise for diagnostics.")
    play.add_argument("--report", type=Path)
    play.add_argument("--box-condition", choices=("fixed", "randomized"))
    play.add_argument("--box-xy-dr", type=float, help="Symmetric initial XY half-range in meters")
    play.add_argument("--box-yaw-dr", type=float, help="Symmetric initial yaw half-range in degrees")
    args = parser.parse_args()
    if args.command == "export":
        export_bundle(args.checkpoint, args.motion, args.bundle)
    else:
        if args.trials < 1:
            parser.error("--trials must be positive")
        report = play_bundle(
            args.bundle,
            args.trials,
            args.seed,
            args.viewer,
            not args.clean,
            box_condition=args.box_condition,
            box_xy_dr=args.box_xy_dr,
            box_yaw_dr=args.box_yaw_dr,
        )
        if args.report is not None:
            args.report.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps({k: v for k, v in report.items() if k != "trials"}, indent=2))


if __name__ == "__main__":
    main()
