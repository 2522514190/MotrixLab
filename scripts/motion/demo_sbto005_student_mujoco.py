# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Reproduce selected asymmetric-DR evaluation trials and loop them in MuJoCo."""

import argparse
import json
import time
from itertools import cycle
from pathlib import Path

import mujoco as mj
import mujoco.viewer
import numpy as np
import torch
from evaluate_sbto005_student_mujoco import assess_trial, load_policy, profile_config


def describe(result):
    error = f"Placement error {result['box_xy_error_m'] * 100:.1f} cm"
    if result["success"]:
        return f"PASS  |  {error}"
    if result["drop_frame"] is not None:
        return f"FAIL  |  Box dropped  |  {error}"
    if not result["lift_ok"]:
        return "FAIL  |  No sustained lift"
    if not result["stand_ok"]:
        grounded = result["final_both_feet_grounded_fraction"]
        return f"FAIL  |  Final stance  |  Both feet grounded {grounded:.0%} of final 0.4 s"
    return f"FAIL  |  {error}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1116, 1040, 1056])
    args = parser.parse_args()
    saved = {row["seed"]: row for row in json.loads(args.results.read_text())["trials"]}
    missing = set(args.seeds) - saved.keys()
    if missing:
        parser.error(f"Seeds absent from the evaluation results: {sorted(missing)}")

    torch.set_num_threads(1)
    config, motion, actor = load_policy(args.bundle)
    config, dr = profile_config(config, "asym-noisy")
    recordings = []
    for seed in args.seeds:
        frames = []

        def capture(data):
            frames.append((data.time, data.qpos.copy(), data.qvel.copy()))

        result = assess_trial(config, motion, actor, args.bundle, dr, seed, capture=capture)
        expected = saved[seed]
        # Check outcome flags, event frames, randomization draws, and quantitative evidence.
        keys = [key for key, value in result.items() if isinstance(value, bool)]
        keys += ["steps", "lift_frame", "drop_frame", "floor_hit_frame", "domain_sample", "failure_terms"]
        mismatches = [key for key in keys if result[key] != expected[key]]
        for key in ("box_xy_error_m", "body_relative_rms_m", "final_both_feet_grounded_fraction"):
            if not np.isclose(result[key], expected[key], rtol=1e-5, atol=1e-7):
                mismatches.append(key)
        if mismatches:
            raise RuntimeError(f"Seed {seed} differs from the evaluation in {', '.join(mismatches)}")
        recordings.append((result, frames))
        print(f"Verified seed {seed} ({len(frames) - 1} steps)  |  {describe(result)}", flush=True)

    # All trials share geometry. Only display recorded state on this viewer model.
    model = mj.MjModel.from_binary_path(str(args.bundle / "scene.mjb"))
    data = mj.MjData(model)
    center = (motion["ext_object_pos_w"][0] + motion["ext_object_pos_w"][-1]) * 0.5
    with mujoco.viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False) as viewer:
        with viewer.lock():
            viewer.cam.lookat[:] = (*center[:2], 0.65)
            viewer.cam.distance = 3.4
            viewer.cam.azimuth = 115
            viewer.cam.elevation = -15
        for result, frames in cycle(recordings):
            if not viewer.is_running():
                return
            seed = result["seed"]
            sample = result["domain_sample"]
            x, y = sample["box_initial_offset_xy_m"]
            yaw = sample["box_initial_yaw_deg"]
            label = "\n".join(
                (
                    f"{args.bundle.stem.upper()}  |  Asymmetric DR  |  Depth noise full",
                    f"Seed {seed}  |  {describe(result)}",
                    f"Initial box offset  X {x * 100:+.1f} cm  Y {y * 100:+.1f} cm  Yaw {yaw:+.1f} deg",
                )
            )
            viewer.set_texts((None, None, label, None))
            print(f"Playing seed {seed}", flush=True)
            start = time.monotonic()
            for timestamp, qpos, qvel in frames:
                time.sleep(max(0.0, start + timestamp - time.monotonic()))
                if not viewer.is_running():
                    return
                with viewer.lock():
                    data.time = timestamp
                    data.qpos[:] = qpos
                    data.qvel[:] = qvel
                    mj.mj_forward(model, data)
                viewer.sync()
            # Hold the last pose briefly and keep the window responsive.
            hold_until = time.monotonic() + 1.5
            while viewer.is_running() and time.monotonic() < hold_until:
                viewer.sync()
                time.sleep(0.05)


if __name__ == "__main__":
    main()
