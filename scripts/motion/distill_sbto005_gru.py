# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Distill the fixed 410k Teacher into an explicit-state GRU depth student."""

import argparse
import os
from pathlib import Path

import torch

from motrix_envs.locomotion.wbt.g1.sbto005_distill.recurrent_policy import from_checkpoint
from motrix_envs.locomotion.wbt.g1.sbto005_distill.recurrent_training import RecurrentSpec, train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train")
    for name in ("teacher", "motion", "output"):
        training.add_argument("--" + name, type=Path, required=True)
    training.add_argument("--resume", type=Path)
    for name, default in (
        ("envs", 2048),
        ("rounds", 8000),
        ("steps", 24),
        ("burn_in_steps", 12),
        ("depth_noise_ramp_steps", 72000),
        ("replay_rounds", 8),
        ("batch_seqs", 64),
        ("updates", 32),
        ("seed", 2),
        ("checkpoint_interval", 200),
        ("eval_interval", 1000),
        ("eval_episodes", 32),
    ):
        training.add_argument("--" + name.replace("_", "-"), type=int, default=default)
    training.add_argument("--device", default="cuda")
    exporting = commands.add_parser("export")
    exporting.add_argument("--checkpoint", type=Path, required=True)
    exporting.add_argument("--output", type=Path, required=True)
    args = vars(parser.parse_args())
    command = args.pop("command")
    if command == "train":
        if threads := os.environ.get("RAYON_NUM_THREADS"):
            import motrixsim as mtx

            mtx.init_thread_pool(num_threads=int(threads))
        train(RecurrentSpec(**args))
    else:
        model = from_checkpoint(torch.load(args["checkpoint"], map_location="cpu", weights_only=True)).eval()
        torch.jit.script(model).save(str(args["output"]))


if __name__ == "__main__":
    main()
