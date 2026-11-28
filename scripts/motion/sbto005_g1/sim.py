# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Run the visual student through playback and live final-reference hold in MuJoCo."""

import argparse
import json
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
from deploy_sbto005_mujoco import load_bundle
from deploy_sbto005_student_mujoco import StudentPlayback
from evaluate_sbto005_student_mujoco import CRITERIA, angle, profile_config
from sbto005_g1.policy import PERIOD, TrackingPolicy


def run(args):
    policy = TrackingPolicy(args.bundle)
    cfg, motion = load_bundle(args.bundle)
    cfg, dr = profile_config(cfg, args.profile)
    sim = StudentPlayback(args.bundle, cfg, motion, dr, args.seed)
    if not np.isclose(sim.dt, PERIOD):
        raise ValueError(f"Expected a {PERIOD} s policy tick, got {sim.dt}")
    model, data = sim.model, sim.data
    floor = model.geom("floor").id
    left, right = (
        {
            i
            for i in range(model.ngeom)
            if model.geom(i).name.startswith(side + "_foot") and model.geom(i).name.endswith("_collision")
        }
        for side in ("left", "right")
    )
    robot = {i for i in range(model.ngeom) if model.body_rootid[model.geom_bodyid[i]] == sim.base}
    if args.viewer:
        from mujoco.viewer import launch_passive

        viewer_context = launch_passive(model, data)
    else:
        viewer_context = nullcontext()
    c = CRITERIA
    settled_ticks = 0
    standing = []
    first_stable_s = None
    fault = None
    drift = 0.0
    end_reason = "manual_stop"
    try:
        with viewer_context as viewer:
            started = time.monotonic()
            while viewer is None or viewer.is_running():
                frame = policy.ref
                if policy.holding:
                    elapsed_ticks = policy.tick - policy.frames
                    if elapsed_ticks == 0:
                        origin = data.xpos[sim.base, :2].copy()
                        print(f"Final reference {frame}: Ctrl-C or close the viewer to stop", flush=True)
                    if args.hold_seconds is not None and elapsed_ticks >= round(args.hold_seconds / sim.dt):
                        end_reason = "test_time_limit"
                        break
                state = sim.observation(frame)
                action = policy.infer(state, sim.depth(policy.tick))
                sim.step(action)
                grounded = {
                    int(x.geom[1] if x.geom[0] == floor else x.geom[0])
                    for x in data.contact
                    if x.efc_address >= 0 and floor in x.geom
                }
                guards = sim.failures(min(frame + 1, policy.frames - 1))
                if grounded & (robot - left - right):
                    guards.append("body_floor_hit")
                if policy.holding:
                    box_velocity = data.qvel[sim.box_qvel : sim.box_qvel + 6]
                    settled_ticks += int(
                        sim.box_geom in grounded
                        and not any(sim.hand_contacts())
                        and np.linalg.norm(box_velocity[:3]) <= c["box_settled_speed_m_s"]
                        and np.linalg.norm(box_velocity[3:]) <= c["box_settled_angular_speed_rad_s"]
                    )
                    stable = (
                        bool(grounded & left and grounded & right)
                        and np.linalg.norm(data.qvel[sim.base_qvel : sim.base_qvel + 3]) <= c["stand_pelvis_speed_m_s"]
                        and angle(data.xmat[sim.torso, 8]) <= c["stand_torso_tilt_deg"]
                        and abs(data.xpos[sim.torso, 2] - motion["body_pos_w"][-1, sim.ref_torso, 2])
                        <= c["stand_torso_height_error_m"]
                    )
                    xy = data.xpos[sim.base, :2].copy()
                    drift = max(drift, float(np.linalg.norm(xy - origin)))
                    standing.append((stable, xy))
                    if len(standing) > 50:
                        standing.pop(0)
                    tail_standing = (
                        len(standing) == 50
                        and all(ok for ok, _ in standing)
                        and max(np.linalg.norm(p - standing[0][1]) for _, p in standing)
                        <= c["stand_pelvis_xy_excursion_m"]
                    )
                    if tail_standing and first_stable_s is None:
                        first_stable_s = (elapsed_ticks + 1) * sim.dt
                policy.advance()
                if guards:
                    fault = guards
                    end_reason = "termination"
                    break
                if viewer is not None:
                    viewer.sync()
                    time.sleep(max(0, started + data.time - time.monotonic()))
    except KeyboardInterrupt:
        pass
    print(
        json.dumps(
            dict(
                playback_ticks=min(policy.tick, policy.frames),
                hold_ticks=max(0, policy.tick - policy.frames),
                box_settled_ticks=settled_ticks,
                first_stable_s=first_stable_s,
                stable_last_second=bool(standing and tail_standing),
                pelvis_max_drift_m=drift,
                stop=end_reason,
                fault=fault,
            )
        ),
        flush=True,
    )
    return int(fault is not None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--profile", choices=["clean", "asym-noisy"], default="clean")
    parser.add_argument("--seed", type=int, default=1040)
    parser.add_argument("--viewer", action="store_true")
    parser.add_argument("--hold-seconds", type=float, help="Optional duration limit for unattended tests")
    args = parser.parse_args()
    if args.hold_seconds is not None and (not np.isfinite(args.hold_seconds) or args.hold_seconds < 0):
        parser.error("--hold-seconds must be finite and nonnegative")
    raise SystemExit(run(args))


if __name__ == "__main__":
    main()
