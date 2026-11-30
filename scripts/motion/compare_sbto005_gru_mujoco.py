# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Paired MLP/GRU comparison: identical physical seeds, old/new depth pipelines."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from deploy_sbto005_mujoco import load_bundle
from evaluate_sbto005_student_mujoco import CRITERIA, assess_trial, load_policy, profile_config, summarize


def trial(bundle, profile, seed):
    config, motion, actor = load_policy(bundle)
    config, dr = profile_config(config, profile)
    return assess_trial(config, motion, actor, bundle, dr, seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-bundle", type=Path, required=True)
    parser.add_argument("--student-bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trials", type=int, default=200)
    parser.add_argument("--seed", type=int, default=1001)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    if min(args.trials, args.workers) < 1:
        parser.error("Trial and worker counts must be positive.")
    args.output.mkdir(parents=True, exist_ok=True)
    bundles = {"mlp8200": args.baseline_bundle, "gru": args.student_bundle}
    configurations = {name: load_bundle(path)[0] for name, path in bundles.items()}
    if configurations["gru"].get("architecture") != "sbto005_cnn_gru_v1":
        parser.error("The student bundle must contain the recurrent GRU actor.")
    if configurations["mlp8200"]["motion_sha256"] != configurations["gru"]["motion_sha256"]:
        parser.error("Paired comparison requires identical reference motions.")
    old_domain, new_domain = configurations["mlp8200"]["domain"], configurations["gru"]["domain"]
    if any(old_domain.get(key) != new_domain.get(key) for key in old_domain.keys() | new_domain.keys()):
        parser.error("Paired comparison requires identical physical DR configuration.")
    profiles = ("old_depth_dr", "gru_depth_dr")
    protocol = dict(
        criteria=CRITERIA,
        seed=args.seed,
        trials=args.trials,
        bundles={name: load_bundle(path)[0]["source_checkpoint_sha256"] for name, path in bundles.items()},
        profiles=list(profiles),
        physics="original Teacher physics; X [-.1,.1], Y [-.1,.02], yaw ±30°",
    )
    protocol_file = args.output / "protocol.json"
    if protocol_file.exists() and json.loads(protocol_file.read_text()) != protocol:
        parser.error("Output already contains another comparison protocol.")
    protocol_file.write_text(json.dumps(protocol, indent=2) + "\n")
    pending, records = {}, {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for name, bundle in bundles.items():
            for profile in profiles:
                folder = args.output / f"{name}-{profile}"
                folder.mkdir(exist_ok=True)
                for seed in range(args.seed, args.seed + args.trials):
                    path = folder / f"{seed}.json"
                    if path.exists():
                        records[name, profile, seed] = json.loads(path.read_text())
                    else:
                        pending[pool.submit(trial, bundle, profile, seed)] = (name, profile, seed, path)
        for future in as_completed(pending):
            name, profile, seed, path = pending[future]
            row = future.result()
            records[name, profile, seed] = row
            path.write_text(json.dumps(row, indent=2, allow_nan=False) + "\n")
            if len(records) % 20 == 0:
                print(f"{len(records)}/{4 * args.trials} trials complete", flush=True)
    summary = {
        name: {
            profile: summarize([records[name, profile, seed] for seed in range(args.seed, args.seed + args.trials)])
            for profile in profiles
        }
        for name in bundles
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
