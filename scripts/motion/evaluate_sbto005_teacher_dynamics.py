# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Paired Teacher dynamics acceptance on MotrixSim and native MuJoCo."""

import argparse
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from evaluate_sbto005_teacher import EvaluationEnv
from motrix_rl_builtin.fastsac.wrap import FastSacEnvWrap

from motrix_env_core import registry
from motrix_env_core.math.quaternion import rotate_inverse
from motrix_env_core.sim.backend import RecordConfig, RenderConfig
from motrix_envs.locomotion.wbt.g1.sbto005_teacher import TASK
from motrix_envs.locomotion.wbt.mdp.sbto005_dynamics import effective_gains
from motrix_rl import runner, runs


def report_statistics(velocity, pitch, targets, mask, joint_names, dt, first_bend, reset_target):
    velocity, pitch, targets, mask = map(np.asarray, (velocity, pitch, targets, mask))
    ids = [
        joint_names.index(n)
        for n in (
            "left_hip_pitch_joint",
            "right_hip_pitch_joint",
            "left_knee_joint",
            "right_knee_joint",
            "waist_pitch_joint",
        )
    ]
    selected = velocity[:, :, ids]
    first = mask & first_bend[: len(mask), None]
    delta = np.diff(targets[:, :, ids], axis=0)
    valid = mask[1:] & mask[:-1]
    initialization = valid & (np.arange(len(valid)) < 2)[:, None]
    initial_delta = np.concatenate(
        ((targets[0][:, ids] - reset_target[:, ids])[mask[0]], delta[initialization]), axis=0
    )
    valid &= (np.arange(len(valid)) >= 2)[:, None]

    def stats(x):
        if not x.size:
            return None
        return {
            "rms": float(np.sqrt(np.mean(x * x))),
            "abs_p95": float(np.quantile(abs(x), 0.95)),
            "abs_p99": float(np.quantile(abs(x), 0.99)),
            "abs_max": float(abs(x).max()),
        }

    # A very early failure has no first-bend samples; keep the report explicit.
    return {
        "joint_speed_rad_s": stats(velocity[mask]),
        "bending_speed_rad_s": stats(selected[mask]),
        "first_bend_speed_rad_s": stats(selected[first]) if first.any() else None,
        "first_bend_torso_pitch_rad_s": stats(pitch[first]) if first.any() else None,
        "target_delta_rad": stats(delta[valid]),
        "initial_three_steps_target_delta_rad": stats(initial_delta),
        "target_jump_fraction_gt_0_10_rad": float((abs(delta[valid]) > 0.10).mean()) if valid.any() else None,
        "target_jump_count_gt_0_20_rad": int((abs(delta[valid]) > 0.20).sum()),
        "control_dt_s": dt,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--motion", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--backend", choices=("motrixsim", "mujoco"), required=True)
    parser.add_argument("--condition", choices=("original", "full"), required=True)
    parser.add_argument("--trials", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--video", type=Path)
    parser.add_argument("--fixed-delay", type=int, choices=(0, 1, 2))
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be positive")
    if args.video and args.trials != 1:
        parser.error("video capture requires one trial")
    torch.set_num_threads(1)
    os.environ.update(
        MOTRIX_SBTO005_MOTION=str(args.motion.resolve()),
        MOTRIX_SBTO005_HAND_CONTACT_REWARD="grasp",
        MOTRIX_SBTO005_BOX_XY_DR="0.1",
        MOTRIX_SBTO005_BOX_Y_DR="-0.1,0",
        MOTRIX_SBTO005_BOX_YAW_DR_DEG="30",
        MOTRIX_SBTO005_DYNAMICS_EXPERIMENT="off",
    )
    for key in (
        "MOTRIX_SBTO005_HAND_CONTACT_CURRICULUM",
        "MOTRIX_SBTO005_HAND_CONTACT_WEIGHT",
        "MOTRIX_SBTO005_ACTION_RATE_WEIGHT",
        "MOTRIX_SBTO005_JOINT_ACCELERATION_WEIGHT",
    ):
        os.environ.pop(key, None)
    torch.manual_seed(args.seed)
    cfg = registry.make_env_config(TASK, mode="train")
    cfg.commands.motion.adaptive_sampling_enabled = False
    cfg.commands.motion.start_at_timestep_zero_prob = 1.0
    cfg.dynamics.enabled = args.condition == "full"
    cfg.actions.joint_position.action_delay_steps = cfg.dynamics.delay_steps if cfg.dynamics.enabled else (0, 0)
    cfg.scene.system_camera.distance = 3.1
    cfg.scene.system_camera.azimuth = 145.0
    cfg.scene.system_camera.elevation = -15.0
    cfg.scene.system_camera.lookat = (0.25, 0.0, 0.75)
    record = (
        RecordConfig(width=960, height=720, path=args.video, fps=50, num_frames=495)
        if args.video and args.backend == "motrixsim"
        else None
    )
    inner = EvaluationEnv(
        cfg, num_envs=args.trials if args.backend == "motrixsim" else 1, seed=args.seed, headless=True, record=record
    )
    env = FastSacEnvWrap(
        inner, torch.device("cpu"), render=RenderConfig(headless=True, record=record) if record else None
    )
    run_dir, metadata = runs.find_metadata_for_policy(args.policy)
    trainer = runner.create_run_handle(
        runs.open_run_context(run_dir, metadata),
        cfg_override={"device": "cpu", "agent": {"compile": False, "buffer_size": 2}},
        play_num_envs=inner.num_envs,
        seed=args.seed,
    ).trainer
    agent = trainer._make_agent(env)
    checkpoint = torch.load(args.policy, map_location="cpu", weights_only=True)
    agent.load_state_dict(checkpoint, load_optimizers=False)
    agent.actor.eval()
    agent.obs_normalizer.eval()
    joint_names = list(inner.model.bodies["robot"].joint_names)
    rng = np.random.default_rng(args.seed + 7000)
    dyn = cfg.dynamics
    samples = np.stack(
        [
            rng.uniform(*bounds, size=(args.trials, len(joint_names)))
            for bounds in (dyn.kp_scale, dyn.kd_scale, dyn.strength_scale, dyn.extra_damping_fraction)
        ],
        axis=-1,
    ).astype("float32")
    delays = np.arange(args.trials) % 3 if args.fixed_delay is None else np.full(args.trials, args.fixed_delay)
    if args.condition == "original":
        delays[:] = 0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    trajectories = {}
    rollout_start = time.perf_counter()
    with torch.inference_mode():
        if args.backend == "motrixsim":
            scores, trajectories = run_motrix(args, env, agent, samples, delays)
        else:
            scores, trajectories = run_mujoco(args, cfg, inner, agent, samples, delays)
    rollout_wall_s = time.perf_counter() - rollout_start
    env.close()
    with np.load(args.motion, allow_pickle=False) as reference:
        torso = list(reference["body_names"]).index("torso_link")
        z = reference["body_pos_w"][:, torso, 2]
        peak = int(reference["ext_object_pos_w"][:, 2].argmax())
        nadir = int(z[:peak].argmin())
        first_bend = (np.gradient(z) / cfg.ctrl_dt < -0.05) & (np.arange(len(z)) <= nadir)
    stats = report_statistics(
        trajectories["velocity"],
        trajectories["pitch"],
        trajectories["target"],
        trajectories["active"],
        joint_names,
        cfg.ctrl_dt,
        first_bend,
        trajectories["reset_target"],
    )
    report = {
        "checkpoint": str(args.policy.resolve()),
        "global_step": int(checkpoint["global_step"]),
        "backend": args.backend,
        "condition": args.condition,
        "seed": args.seed,
        "trials": args.trials,
        "success_count": sum(r["success"] for r in scores),
        "success_rate": sum(r["success"] for r in scores) / args.trials,
        "delay_counts": np.bincount(delays, minlength=3).tolist(),
        "metrics": stats,
        "runtime": {
            "rollout_wall_s": rollout_wall_s,
            "active_control_steps": int(trajectories["active"].sum()),
            "active_control_steps_per_s": float(trajectories["active"].sum()) / rollout_wall_s,
            "torch_threads": torch.get_num_threads(),
            "num_envs": inner.num_envs,
            "device": "cpu",
        },
        "episodes": scores,
    }
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(
        args.out.with_suffix(".npz"),
        **trajectories,
        dynamics_samples=samples,
        delay_steps=delays,
        joint_names=np.array(joint_names),
    )
    print(
        json.dumps(
            {k: report[k] for k in ("global_step", "backend", "condition", "trials", "success_rate", "metrics")},
            indent=2,
        ),
        flush=True,
    )


def run_motrix(args, env, agent, samples, delays):
    inner = env.env
    obs, _ = env.reset()
    if args.condition == "full":
        s = torch.from_numpy(samples)
        inner._dynamics_samples.copy_(s)
        inner._dynamics_metric_values.copy_(s.mean(dim=1))
        kp, kd = effective_gains(inner.model.others["actuator_kp"], inner.model.others["actuator_kd"], *s.unbind(-1))
        inner._effective_kp.copy_(kp)
        inner._effective_kd.copy_(kd)
        inner._dynamics_writes.buffer("kp")[:] = kp
        inner._dynamics_writes.buffer("kd")[:] = kd
        inner._dynamics_writes.execute()
        inner.action_terms["joint_position"].state.delay_steps[:] = torch.from_numpy(delays)
        inner._delay_warmup[:] = torch.from_numpy(delays)
    motion = inner.command_terms["motion"]
    ref = motion.clip.extensions["object_pos_w"].data
    refquat = motion.clip.extensions["object_quat_w"].data
    reset_target = inner.sim_data["robot_dof_pos"].clone().numpy()
    n = args.trials
    active = torch.ones(n, dtype=torch.bool)
    lifted = torch.zeros(n, dtype=torch.bool)
    down = lifted.clone()
    ls = torch.zeros(n, dtype=torch.long)
    ds = ls.clone()
    scores = [None] * n
    torso = inner.cfg.commands.motion.tracked_body_names.index("torso_link")
    values = {k: [] for k in ("velocity", "pitch", "target", "action", "active")}
    for frame in range(len(ref)):
        action = agent.act(obs, deterministic=True)
        result = env.step(action)
        obs = result.obs
        pos = inner.sim_data["object_pos"]
        height = pos[:, 2] - ref[0, 2]
        err = torch.linalg.vector_norm(pos - ref[frame], dim=-1)
        lift_now = (height >= 0.25) & (ref[frame, 2] - ref[0, 2] >= 0.25) & (err <= 0.20)
        down_now = (
            (ref[frame, 2] - ref[0, 2] <= 0.08)
            & (height.abs() <= 0.08)
            & (err <= 0.20)
            & (torch.linalg.vector_norm(inner.sim_data["object_lin_vel"], dim=-1) <= 0.20)
        )
        ds = torch.where(active & lifted & ~down & down_now, ds + 1, 0)
        ls = torch.where(active & ~lifted & lift_now, ls + 1, 0)
        lifted |= (ls >= 25) & active
        down |= (ds >= 15) & active
        pitch = rotate_inverse(
            inner.sim_data["tracked_body_quat"][:, torso], inner.sim_data["tracked_body_angular_velocity"][:, torso]
        )[:, 1]
        for key, value in (
            ("velocity", inner.sim_data["robot_dof_vel"]),
            ("pitch", pitch),
            ("target", inner._action_writes.buffer("joint_position")),
            ("action", action),
            ("active", active),
        ):
            values[key].append(value.clone().numpy())
        if args.video:
            env.render()
        done = active & (result.terminated | result.truncated)
        for i in done.nonzero().flatten().tolist():
            q = inner.sim_data["object_quat"][i]
            dot = torch.dot(q, refquat[-1]).abs() / (
                torch.linalg.vector_norm(q) * torch.linalg.vector_norm(refquat[-1])
            )
            angle = float(2 * torch.acos(dot.clamp(0, 1)))
            error = float(torch.linalg.vector_norm(pos[i] - ref[-1]))
            completed = bool(inner.state.metrics["episode_clip_end"][i]) and not bool(result.terminated[i])
            scores[i] = {
                "id": i,
                "success": completed and bool(lifted[i]) and bool(down[i]) and error < 0.15 and angle < 0.30,
                "completed_clip": completed,
                "lifted": bool(lifted[i]),
                "set_down": bool(down[i]),
                "steps": frame + 1,
                "final_position_error_m": error,
                "final_angle_error_rad": angle,
            }
        active &= ~done
        if not active.any():
            break
    assert not active.any(), "Every evaluation trial must end within the reference clip"
    return scores, {**{k: np.stack(v) for k, v in values.items()}, "reset_target": reset_target}


def run_mujoco(args, cfg, inner, agent, samples, delays):
    import mujoco as mj
    from deploy_sbto005_mujoco import TeacherPlayback, compile_scene, evaluate

    model, config, _ = compile_scene(cfg, inner, args.motion)
    with np.load(args.motion, allow_pickle=False) as archive:
        motion = dict(archive)
    for key in ("body_quat_w", "ext_object_quat_w"):
        motion[key] = motion[key][..., [3, 0, 1, 2]]
    values = {
        k: np.zeros(
            (495, args.trials, len(config["joints"]) if k in ("velocity", "target", "action") else 1), dtype=np.float32
        )
        for k in ("velocity", "target", "action", "pitch", "active")
    }
    values["reset_target"] = np.zeros((args.trials, len(config["joints"])), dtype=np.float32)
    scores = []
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        mj.mj_saveModel(model, str(folder / "scene.mjb"))
        for i in range(args.trials):
            trial = TeacherPlayback(folder, config, motion, dr=True, seed=args.seed + i)
            if args.condition == "full":
                # Same gain and delay samples as the native MotrixSim trial batch.
                kp_scale, kd_scale, strength, extra = samples[i].T
                ids = trial.actuator_ids
                kp = trial._nominal_gain[ids, 0] * kp_scale * strength
                kd = -trial._nominal_bias[ids, 2] * (kd_scale * strength + extra)
                trial.model.actuator_gainprm[ids, 0] = kp
                trial.model.actuator_biasprm[ids, 1] = -kp
                trial.model.actuator_biasprm[ids, 2] = -kd
                trial.delay_steps = int(delays[i])
                trial.reset()
            values["reset_target"][i] = trial.data.qpos[trial.joint_qpos]
            frame = 0
            renderer = writer = camera = None
            if args.video:
                import imageio.v2 as imageio

                args.video.parent.mkdir(parents=True, exist_ok=True)
                trial.model.vis.global_.offwidth = 960
                trial.model.vis.global_.offheight = 720
                renderer = mj.Renderer(trial.model, height=720, width=960)
                camera = mj.MjvCamera()
                camera.lookat[:] = cfg.scene.system_camera.lookat
                camera.distance = cfg.scene.system_camera.distance
                camera.azimuth = cfg.scene.system_camera.azimuth
                camera.elevation = cfg.scene.system_camera.elevation
                writer = imageio.get_writer(str(args.video), fps=50, codec="libx264", pixelformat="yuv420p")

            def actor(obs):
                return agent.act(torch.from_numpy(obs[None]), deterministic=True)[0].numpy()

            def capture():
                nonlocal frame
                velocity = np.empty(6)
                mj.mj_objectVelocity(trial.model, trial.data, mj.mjtObj.mjOBJ_BODY, trial.torso, velocity, 1)
                values["velocity"][frame, i] = trial.data.qvel[trial.joint_qvel]
                values["target"][frame, i] = trial.applied_target
                values["action"][frame, i] = trial.previous_action
                values["pitch"][frame, i, 0] = velocity[1]
                values["active"][frame, i, 0] = 1
                if renderer is not None:
                    renderer.update_scene(trial.data, camera=camera)
                    writer.append_data(renderer.render())
                frame += 1
                return True

            try:
                score = evaluate(trial, actor, capture)
            finally:
                if writer is not None:
                    writer.close()
                if renderer is not None:
                    renderer.close()
            if args.condition == "full":
                score["domain_sample"].update(
                    action_delay_steps=int(delays[i]),
                    kp_scale=kp_scale.tolist(),
                    kd_scale=kd_scale.tolist(),
                    motor_strength=strength.tolist(),
                    extra_damping_fraction=extra.tolist(),
                )
            score["id"] = i
            scores.append(score)
    values["pitch"] = values["pitch"][:, :, 0]
    values["active"] = values["active"][:, :, 0].astype(bool)
    return scores, values


if __name__ == "__main__":
    main()
