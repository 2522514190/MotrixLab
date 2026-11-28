# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Export the inputs and outputs of one successful MuJoCo rollout."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from evaluate_sbto005_student_mujoco import PROFILES, assess_trial, load_policy, profile_config
from sbto005_g1.policy import TrackingPolicy
from sbto005_g1.replay import DepthReplay, bundle_hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--profile", choices=PROFILES, default="asym-noisy")
    parser.add_argument("--seed", required=True, type=int)
    args = parser.parse_args()
    if args.output.suffix != ".npz":
        parser.error("--output must end in .npz")

    torch.set_num_threads(1)
    config, motion, actor = load_policy(args.bundle)
    config, dr = profile_config(config, args.profile)
    samples = []

    def capture_policy(state, raw_depth_m, depth, action, target):
        samples.append(tuple(x.copy() for x in (state[0], raw_depth_m[0], depth, action, target)))

    result = assess_trial(config, motion, actor, args.bundle, dr, args.seed, capture_policy=capture_policy)
    if not result["success"]:
        raise RuntimeError(f"Trial failed; no replay exported: {result}")
    arrays = dict(zip(("state", "raw_depth_m", "depth", "action", "target"), map(np.stack, zip(*samples)), strict=True))
    state, depth = arrays["state"], arrays["depth"]
    policy = TrackingPolicy(args.bundle)
    actions = np.stack([policy.infer(s, d) for s, d in zip(state, depth, strict=True)])
    np.testing.assert_allclose(actions, arrays["action"], atol=1e-5, rtol=1e-5)
    targets = np.stack([policy.target(a) for a in actions])
    np.testing.assert_allclose(targets, arrays["target"], atol=1e-5, rtol=1e-5)
    pelvis = list(motion["body_names"]).index(str(motion["root_body_name"]))
    metadata = dict(
        schema=1,
        bundle_hashes=bundle_hashes(args.bundle),
        camera=config["camera"],
        fps=int(motion["fps"]),
        profile=args.profile,
        seed=args.seed,
        result=result,
        box_xy_from_reference_pelvis_m=(
            motion["ext_object_pos_w"][0, :2]
            - motion["body_pos_w"][0, pelvis, :2]
            + result["domain_sample"].get("box_initial_offset_xy_m", [0, 0])
        ).tolist(),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as handle:
        np.savez_compressed(handle, metadata=json.dumps(metadata), **arrays)
    DepthReplay(args.output, args.bundle, config)
    print(
        json.dumps(
            dict(
                path=str(args.output),
                frames=len(samples),
                profile=args.profile,
                seed=args.seed,
                box_xy_error_m=result["box_xy_error_m"],
                domain_sample=result["domain_sample"],
                max_action_replay_error=float(np.max(np.abs(actions - arrays["action"]))),
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
