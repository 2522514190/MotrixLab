# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Run a paired SBTO005 Student carry evaluation with physical and tracking metrics."""

import argparse
import csv
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path

import mujoco as mj
import numpy as np
import torch
from deploy_sbto005_mujoco import load_bundle, matrix
from deploy_sbto005_student_mujoco import StudentPlayback, open_actor

from motrix_envs.locomotion.wbt.g1.sbto005_distill.evaluation import first_streak, score

SEED = 1001
# (count, symmetric XY half-range or bundle's asymmetric range, depth strength)
PROFILES = {
    "clean": (10, 0.0, 0.0),
    "xy5-clear": (100, 0.05, 0.0),
    "xy5-noisy": (100, 0.05, 1.0),
    "xy10-noisy": (200, 0.10, 1.0),
    "asym-noisy": (200, None, 1.0),
}
COMPARISON_PROFILES = {
    # The pre-expansion PPO DR: X ±10 cm, Y −10…+2 cm, yaw ±30°,
    # full depth noise and the Teacher's default box-friction range.
    "previous_dr": {
        "trials": 100,
        "box_xy_low_m": [-0.10, -0.10],
        "box_xy_high_m": [0.10, 0.02],
        "box_yaw_dr_deg": 30.0,
        "depth_noise_strength": 1.0,
        "box_friction_ranges": None,
        "box_condim": None,
    },
    # The resumed PPO DR: X ±20 cm, Y −20…+2 cm, yaw ±60°,
    # with expanded translational, torsional and rolling box friction.
    "current_dr": {
        "trials": 100,
        "box_xy_low_m": [-0.20, -0.20],
        "box_xy_high_m": [0.20, 0.02],
        "box_yaw_dr_deg": 60.0,
        "depth_noise_strength": 1.0,
        "box_friction_ranges": [[0.3, 1.0], [0.0, 0.0002], [0.0, 0.0002]],
        "box_condim": 6,
    },
}
for _profile in ("old_depth_dr", "gru_depth_dr"):
    COMPARISON_PROFILES[_profile] = COMPARISON_PROFILES["previous_dr"] | {"trials": 200}

CRITERIA = {
    "lift_height_m": 0.25,
    "lift_duration_s": 0.50,
    "grounding_duration_s": 0.06,
    "lift_height_loss_m": 0.15,
    "reference_clearance_for_drop_m": 0.30,
    "carry_progress_fraction": 0.70,
    "final_stability_s": 0.40,
    "stand_torso_height_error_m": 0.12,
    "stand_torso_tilt_deg": 20.0,
    "stand_pelvis_xy_excursion_m": 0.10,
    "stand_pelvis_speed_m_s": 0.25,
    "box_settled_speed_m_s": 0.20,
    "box_settled_angular_speed_rad_s": 0.50,
    "body_relative_rms_m": 0.15,
    "body_relative_frame_p95_m": 0.25,
}


def angle(cosine):
    return np.rad2deg(np.arccos(np.clip(cosine, -1.0, 1.0)))


def rms(values):
    return float(np.sqrt(np.mean(np.square(values))))


@lru_cache(maxsize=32)
def load_policy(bundle):
    config, motion = load_bundle(bundle)
    return config, motion, open_actor(bundle)


def profile_config(config, profile):
    if profile in ("old_depth_dr", "gru_depth_dr"):
        config, dr = profile_config(config, "previous_dr")
        settings = config["depth_noise"] | {
            "max_lag": 3 if profile == "gru_depth_dr" else 2,
            "hold_probability": 0.1 if profile == "gru_depth_dr" else 0.05,
        }
        return config | {
            "depth_pipeline": "gru_v1" if profile == "gru_depth_dr" else "original",
            "depth_noise": settings,
        }, dr
    if profile in COMPARISON_PROFILES:
        comparison = COMPARISON_PROFILES[profile]
        domain = config["domain"] | {}
        if comparison["box_friction_ranges"] is not None:
            (domain["box_sliding_friction"], domain["box_spin_friction"], domain["box_roll_friction"]) = comparison[
                "box_friction_ranges"
            ]
        config = config | {
            "paired_box_condition": "randomized",
            "box_xy_low_m": comparison["box_xy_low_m"],
            "box_xy_high_m": comparison["box_xy_high_m"],
            "box_yaw_dr_deg": comparison["box_yaw_dr_deg"],
            "box_yaw_override_deg": comparison["box_yaw_dr_deg"],
            "box_condim": comparison["box_condim"],
            "domain": domain,
            "depth_noise": config["depth_noise"] | {"strength": comparison["depth_noise_strength"]},
        }
        return config, True
    _, xy, noise = PROFILES[profile]
    dr = profile != "clean"
    config = config | {
        "paired_box_condition": "randomized" if dr else "fixed",
        "depth_noise": config["depth_noise"] | {"strength": noise},
    }
    if xy is not None:
        config |= {
            "box_xy_low_m": [-xy, -xy],
            "box_xy_high_m": [xy, xy],
            "box_yaw_dr_deg": 0.0,
            "box_yaw_override_deg": 0.0,
        }
    return config, dr


def assess_trial(config, motion, actor, bundle, dr, seed, *, capture=None, capture_policy=None):
    """Score a trial, optionally capturing its initial and post-control-step states."""
    actor.reset()
    sim = StudentPlayback(bundle, config, motion, dr, seed)
    model, data = sim.model, sim.data
    if capture is not None:
        capture(data)
    floor = model.geom("floor").id
    feet = {
        model.geom(i).name: i
        for i in range(model.ngeom)
        if model.geom(i).name.startswith(("left_foot", "right_foot")) and model.geom(i).name.endswith("_collision")
    }
    left = {i for name, i in feet.items() if name.startswith("left")}
    right = {i for name, i in feet.items() if name.startswith("right")}
    robot_geoms = {i for i in range(model.ngeom) if model.body_rootid[model.geom_bodyid[i]] == sim.base}
    indices = np.array([i for i in range(len(motion["body_names"])) if i != sim.ref_base])
    names = motion["body_names"][indices]
    tracked = [model.body(name).id for name in names]
    ref_body, ref_box = motion["body_pos_w"], motion["ext_object_pos_w"]
    initial_box = data.xpos[sim.box].copy()
    traces = {
        key: []
        for key in (
            "box",
            "box_speed",
            "box_angular_speed",
            "box_orientation_error",
            "box_on_floor",
            "hands",
            "body_errors",
            "pelvis",
            "pelvis_speed",
            "pelvis_orientation_error",
            "torso_z_error",
            "torso_tilt",
            "joint_error",
            "joint_velocity",
            "torso_pitch",
            "depth_age_s",
            "target",
            "left_on_floor",
            "right_on_floor",
            "body_floor_hit",
        )
    }
    first_actor_box_pixels = 0
    for frame in range(len(ref_box)):
        depth = sim.depth(frame)
        if frame == 0:
            first_actor_box_pixels = int(np.count_nonzero((depth < 1) & sim.box_mask.numpy()))
        state = sim.observation(frame)
        action = actor.run(["actions"], {"state": state, "depth": depth})[0][0]
        if capture_policy is not None:
            raw, _ = sim.raw_depth()
            bounded_action = np.clip(action, *sim.joint_config["action_limits"])
            capture_policy(state, raw.numpy(), depth, bounded_action, sim.target(bounded_action))
        sim.step(action)
        if capture is not None:
            capture(data)
        ref = min(frame + 1, len(ref_box) - 1)
        box_vel = data.qvel[sim.box_qvel : sim.box_qvel + 6]
        pelvis = data.xpos[sim.base]
        base_rot = data.xmat[sim.base].reshape(3, 3)
        ref_base_pos = ref_body[ref, sim.ref_base]
        ref_base_rot = matrix(motion["body_quat_w"][ref, sim.ref_base])
        actual_local = (data.xpos[tracked] - pelvis) @ base_rot
        ref_local = (ref_body[ref, indices] - ref_base_pos) @ ref_base_rot
        grounded = {
            int(c.geom[1] if c.geom[0] == floor else c.geom[0])
            for c in data.contact
            if c.efc_address >= 0 and floor in c.geom
        }
        values = {
            "box": data.xpos[sim.box].copy(),
            "box_speed": np.linalg.norm(box_vel[:3]),
            "box_angular_speed": np.linalg.norm(box_vel[3:]),
            "box_orientation_error": angle(((data.xmat[sim.box] * sim.ref_box_matrix[ref].ravel()).sum() - 1) / 2),
            "box_on_floor": sim.box_geom in grounded,
            "hands": sim.hand_contacts(),
            "body_errors": np.linalg.norm(actual_local - ref_local, axis=1),
            "pelvis": pelvis.copy(),
            "pelvis_speed": np.linalg.norm(data.qvel[sim.base_qvel : sim.base_qvel + 3]),
            "pelvis_orientation_error": angle(((base_rot * ref_base_rot).sum() - 1) / 2),
            "torso_z_error": abs(data.xpos[sim.torso, 2] - ref_body[ref, sim.ref_torso, 2]),
            "torso_tilt": angle(data.xmat[sim.torso, 8]),
            "joint_error": data.qpos[sim.joint_qpos] - motion["joint_pos"][ref],
            "joint_velocity": data.qvel[sim.joint_qvel].copy(),
            "torso_pitch": np.arctan2(
                -data.xmat[sim.torso, 6], np.hypot(data.xmat[sim.torso, 0], data.xmat[sim.torso, 3])
            ),
            "depth_age_s": sim.depth_age,
            "target": data.ctrl[sim.actuator_ids].copy(),
            "left_on_floor": bool(grounded & left),
            "right_on_floor": bool(grounded & right),
            "body_floor_hit": bool(grounded & robot_geoms - left - right),
        }
        for key, value in values.items():
            traces[key].append(value)
        failures = sim.failures(ref)
        if failures:
            break

    trace = {key: np.asarray(value) for key, value in traces.items()}
    steps = frame + 1
    reference_frames = np.minimum(np.arange(1, steps + 1), len(ref_box) - 1)
    complete = steps == len(ref_box) and not failures
    thresholds = CRITERIA
    height = trace["box"][:, 2] - initial_box[2]
    ref_height = ref_box[reference_frames, 2] - ref_box[0, 2]
    lift = first_streak(
        (height >= thresholds["lift_height_m"]) & (ref_height >= thresholds["lift_height_m"]),
        round(thresholds["lift_duration_s"] / sim.dt),
    )
    down = trace["box_on_floor"] | (height < thresholds["lift_height_loss_m"])
    drop_at = (
        first_streak(
            down & (ref_height >= thresholds["reference_clearance_for_drop_m"]),
            round(thresholds["grounding_duration_s"] / sim.dt),
            after=lift,
        )
        if lift is not None
        else None
    )
    floor_hit = first_streak(trace["body_floor_hit"], round(thresholds["grounding_duration_s"] / sim.dt))
    body = trace["body_errors"]
    body_rms = rms(body)
    body_p95 = float(np.percentile(np.sqrt((body**2).mean(axis=1)), 95))
    tracking_ok = body_rms <= thresholds["body_relative_rms_m"] and body_p95 <= thresholds["body_relative_frame_p95_m"]
    tail = slice(-round(thresholds["final_stability_s"] / sim.dt), None)
    tail_xy = trace["pelvis"][tail, :2]
    excursion = float(np.linalg.norm(tail_xy - tail_xy[0], axis=1).max())
    standing = (
        (trace["torso_z_error"] <= thresholds["stand_torso_height_error_m"])
        & (trace["torso_tilt"] <= thresholds["stand_torso_tilt_deg"])
        & (trace["pelvis_speed"] <= thresholds["stand_pelvis_speed_m_s"])
        & trace["left_on_floor"]
        & trace["right_on_floor"]
        & ~trace["body_floor_hit"]
    )
    settled = (
        trace["box_on_floor"]
        & ~trace["hands"].any(axis=1)
        & (trace["box_speed"] <= thresholds["box_settled_speed_m_s"])
        & (trace["box_angular_speed"] <= thresholds["box_settled_angular_speed_rad_s"])
    )
    stand_ok = complete and bool(standing[tail].all()) and excursion <= thresholds["stand_pelvis_xy_excursion_m"]
    box_ok = complete and bool(settled[tail].all())
    progress = ref_box[-1, :2] - ref_box[0, :2]
    carry_fraction = float((trace["box"][-1, :2] - initial_box[:2]) @ progress / (progress @ progress))
    pelvis_error = trace["pelvis"] - ref_body[reference_frames, sim.ref_base]
    flags = {
        "complete": complete,
        "no_fall": floor_hit is None and not failures,
        "tracking_ok": tracking_ok,
        "stand_ok": stand_ok,
        "lift_ok": lift is not None,
        "no_carry_drop": lift is not None and drop_at is None,
        "carry_distance_ok": carry_fraction >= thresholds["carry_progress_fraction"],
        "box_settled": box_ok,
    }
    bend_count = min(123, steps)
    bend_names = (
        "left_hip_pitch_joint",
        "right_hip_pitch_joint",
        "left_knee_joint",
        "right_knee_joint",
        "waist_pitch_joint",
    )
    bend_ids = [config["joints"].index(name) for name in bend_names]
    bend_target = trace["target"][:bend_count, bend_ids]
    target_velocity = np.diff(bend_target, axis=0) / sim.dt
    target_acceleration = np.diff(target_velocity, axis=0) / sim.dt
    joint_acceleration = np.diff(trace["joint_velocity"][:bend_count, bend_ids], axis=0) / sim.dt
    pitch_velocity = np.diff(np.unwrap(trace["torso_pitch"][:bend_count])) / sim.dt
    bend_metrics = {
        "bend_torso_pitch_speed_peak_deg_s": float(np.rad2deg(np.abs(pitch_velocity).max()))
        if bend_count > 1
        else None,
        "bend_joint_speed_peak_rad_s": float(np.abs(trace["joint_velocity"][:bend_count, bend_ids]).max()),
        "bend_joint_acceleration_rms_rad_s2": rms(joint_acceleration) if bend_count > 1 else None,
        "bend_target_speed_peak_rad_s": float(np.abs(target_velocity).max()) if bend_count > 1 else None,
        "bend_target_acceleration_rms_rad_s2": rms(target_acceleration) if bend_count > 2 else None,
        "depth_age_mean_s": float(trace["depth_age_s"].mean()) if sim.recurrent_depth is not None else None,
        "depth_age_p95_s": float(np.percentile(trace["depth_age_s"], 95)) if sim.recurrent_depth is not None else None,
        "depth_age_max_s": float(trace["depth_age_s"].max()) if sim.recurrent_depth is not None else None,
    }
    placement_error = np.linalg.norm(trace["box"][-1, :2] - ref_box[-1, :2])
    return {
        "seed": seed,
        "steps": steps,
        **bend_metrics,
        # Task success deliberately excludes only final box-placement error.
        "success": all(flags.values()),
        "success_without_final_box_error": all(flags.values()),
        "success_with_15cm_box_placement": bool(all(flags.values()) and placement_error < 0.15),
        **flags,
        "previous_strict_success": score(trace["box"], trace["box_speed"], ref_box, complete)["success"],
        "failure_terms": failures,
        "floor_hit_frame": floor_hit,
        "lift_frame": lift,
        "drop_frame": drop_at,
        "first_actor_box_pixels": first_actor_box_pixels,
        "domain_sample": sim.domain_sample,
        "body_relative_rms_m": body_rms,
        "body_relative_frame_p95_m": body_p95,
        "pelvis_xy_rms_m": rms(np.linalg.norm(pelvis_error[:, :2], axis=1)),
        "pelvis_z_rms_m": rms(pelvis_error[:, 2]),
        "pelvis_orientation_rms_deg": rms(trace["pelvis_orientation_error"]),
        "torso_height_rms_m": rms(trace["torso_z_error"]),
        "torso_max_tilt_deg": float(trace["torso_tilt"].max()),
        "joint_position_rms_deg": float(np.rad2deg(rms(trace["joint_error"]))),
        "joint_target_velocity_rms_deg_s": float(np.rad2deg(rms(np.diff(trace["target"], axis=0) / sim.dt)))
        if steps > 1
        else None,
        "final_pelvis_xy_excursion_m": excursion,
        "final_pelvis_speed_p95_m_s": float(np.percentile(trace["pelvis_speed"][tail], 95)),
        "final_torso_tilt_p95_deg": float(np.percentile(trace["torso_tilt"][tail], 95)),
        "final_both_feet_grounded_fraction": float(
            (trace["left_on_floor"][tail] & trace["right_on_floor"][tail]).mean()
        ),
        "final_standing_fraction": float(standing[tail].mean()),
        "per_body_relative_rms_m": dict(zip(names.tolist(), np.sqrt((body**2).mean(axis=0)).tolist(), strict=True)),
        "per_joint_position_rms_deg": dict(
            zip(config["joints"], np.rad2deg(np.sqrt((trace["joint_error"] ** 2).mean(axis=0))).tolist(), strict=True)
        ),
        "box_peak_lift_m": float(height.max()),
        "box_carry_progress_fraction": carry_fraction,
        "box_xy_error_m": float(placement_error),
        "box_xyz_error_m": float(np.linalg.norm(trace["box"][-1] - ref_box[-1])),
        "box_final_orientation_error_deg": float(trace["box_orientation_error"][-1]),
        "box_final_speed_p95_m_s": float(np.percentile(trace["box_speed"][tail], 95)),
        "box_final_angular_speed_p95_rad_s": float(np.percentile(trace["box_angular_speed"][tail], 95)),
        "box_final_settled_fraction": float(settled[tail].mean()),
        "box_both_hands_contact_fraction": float(trace["hands"].all(axis=1).mean()),
    }


def run_batch(bundle, profile, start, end):
    config, motion, actor = load_policy(bundle)
    config, dr = profile_config(config, profile)
    return [assess_trial(config, motion, actor, bundle, dr, seed) for seed in range(start, end)]


def summarize(rows):
    fields = [key for key, value in rows[0].items() if type(value) is bool]
    metrics = [key for key, value in rows[0].items() if type(value) is float]
    return {
        "count": len(rows),
        "passed": {key: sum(row[key] for row in rows) for key in fields},
        "failure_terms": dict(Counter(term for row in rows for term in row["failure_terms"])),
        "carry_drops": sum(row["drop_frame"] is not None for row in rows),
        "body_floor_hits": sum(row["floor_hit_frame"] is not None for row in rows),
        "metrics": {
            key: {"median": float(np.median(values)), "p95": float(np.percentile(values, 95))}
            for key in metrics
            if (values := [row[key] for row in rows if row[key] is not None])
        },
    }


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundles", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoints", type=int, nargs="+", required=True)
    parser.add_argument("--profiles", nargs="+", choices=(*PROFILES, *COMPARISON_PROFILES), default=list(PROFILES))
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--batch", type=int, default=5)
    parser.add_argument("--limit", type=int, help="Limit each condition for an evaluator smoke test")
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    batches = args.output / "batches"
    batches.mkdir(exist_ok=True)
    configs = {}
    for checkpoint in args.checkpoints:
        bundle = args.bundles / f"ppo-{checkpoint}.deploy"
        config, _ = load_bundle(bundle)
        configs[checkpoint] = {key: config[key] for key in ("source_checkpoint_sha256", "motion_sha256", "parity")}
    profiles = {}
    for name in args.profiles:
        profile, dr = profile_config(config, name)
        trials = COMPARISON_PROFILES[name]["trials"] if name in COMPARISON_PROFILES else PROFILES[name][0]
        profiles[name] = {
            "trials": min(trials, args.limit or trials),
            "other_dr": dr,
            **{key: profile[key] for key in ("box_xy_low_m", "box_xy_high_m", "box_yaw_dr_deg", "depth_noise")},
        }
        if name in COMPARISON_PROFILES:
            profiles[name]["box_friction_ranges"] = COMPARISON_PROFILES[name]["box_friction_ranges"]
            profiles[name]["box_condim"] = COMPARISON_PROFILES[name]["box_condim"]
    protocol = {
        "seed_start": SEED,
        "mujoco_version": mj.__version__,
        "criteria": CRITERIA,
        "profiles": profiles,
        "checkpoints": configs,
        "start_frame": 0,
    }
    protocol_file = args.output / "protocol.json"
    if protocol_file.exists() and json.loads(protocol_file.read_text()) != json.loads(json.dumps(protocol)):
        parser.error("Output directory already contains a different evaluation protocol")
    write_json(protocol_file, protocol)
    cases = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {}
        for checkpoint in args.checkpoints:
            bundle = args.bundles / f"ppo-{checkpoint}.deploy"
            for name, config in profiles.items():
                paths = []
                cases[checkpoint, name] = paths
                for start in range(SEED, SEED + config["trials"], args.batch):
                    end = min(start + args.batch, SEED + config["trials"])
                    path = batches / f"{checkpoint}-{name}-{start}-{end}.json"
                    paths.append(path)
                    if not path.exists():
                        futures[pool.submit(run_batch, bundle, name, start, end)] = path
        for future in as_completed(futures):
            write_json(futures[future], future.result())
            if len(list(batches.glob("*.json"))) % 20 == 0:
                print(f"{len(list(batches.glob('*.json')))} batches complete", flush=True)
    summary = {}
    csv_rows = []
    for (checkpoint, name), paths in cases.items():
        rows = [row for path in paths for row in json.loads(path.read_text())]
        assert [row["seed"] for row in rows] == list(range(SEED, SEED + profiles[name]["trials"]))
        case = summarize(rows)
        write_json(args.output / f"{checkpoint}-{name}.json", {**case, "trials": rows})
        summary.setdefault(checkpoint, {})[name] = case
        csv_rows.append(
            {
                "checkpoint": checkpoint,
                "condition": name,
                "count": case["count"],
                **case["passed"],
                "carry_drops": case["carry_drops"],
                **{f"{key}_{stat}": value for key, stats in case["metrics"].items() for stat, value in stats.items()},
            }
        )
    write_json(args.output / "summary.json", summary)
    with (args.output / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, dict.fromkeys(key for row in csv_rows for key in row))
        writer.writeheader()
        writer.writerows(csv_rows)


if __name__ == "__main__":
    main()
