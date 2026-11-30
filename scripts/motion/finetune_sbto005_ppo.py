# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Verify, fine-tune and evaluate the SBTO005 depth Student with asymmetric PPO."""

import argparse
import json
from pathlib import Path

import torch

from motrix_envs.locomotion.wbt.g1.sbto005_distill.camera import DEPTH, student_depth
from motrix_envs.locomotion.wbt.g1.sbto005_distill.policy import student_terms
from motrix_envs.locomotion.wbt.g1.sbto005_distill.ppo_training import (
    PpoFinetuneSpec,
    PpoStudentActor,
    evaluate_ppo_checkpoint,
    load_student,
    make_ppo_env,
    train_ppo,
)
from motrix_envs.locomotion.wbt.g1.sbto005_teacher import HandContactCurriculumCfg

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_POLICY = ROOT / "runs/sbto005-distill/direct-camera-dr-2048-12000-20261123-202744/dagger-8200.pt"
DEFAULT_MOTION = (
    ROOT / "motrix_envs/src/motrix_envs/locomotion/wbt/assets/motion/g1/sub3_realbox_motrix_g1_sbto_hand_weight_6.npz"
)


def _curriculum(value: str) -> HandContactCurriculumCfg:
    try:
        start, end, final_weight = value.split(",")
        return HandContactCurriculumCfg(
            start_iteration=int(start), end_iteration=int(end), final_weight=float(final_weight)
        )
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Expected START,END,FINAL_WEIGHT. {exc}") from exc


@torch.no_grad()
def verify(spec: PpoFinetuneSpec) -> None:
    device = torch.device(spec.device)
    env = make_ppo_env(spec, device)
    checkpoint = torch.load(spec.init_policy, map_location="cpu", weights_only=True)
    original = load_student(env, checkpoint, device)
    actor = PpoStudentActor(load_student(env, checkpoint, device), spec.init_std)
    state = env.init_state()
    teacher_obs = env.observation_manager.observation.policy
    features = teacher_obs.index_select(1, student_terms(env)).to(device)
    # Camera-DR DAgger delivers replay-quantized depth even at zero noise.
    depth = student_depth(env.sim_data[DEPTH].to(device)).half().float()
    expected = original(features, depth)
    mean = actor(state.obs.policy.to(device))
    torch.testing.assert_close(mean, expected, rtol=0, atol=0)
    state = env.step(mean.cpu())
    if not torch.isfinite(state.reward).all():
        raise RuntimeError("Nonfinite rewards on the first environment step.")
    cfg = env.cfg
    print(f"Step-0 action means match bit-for-bit ({spec.envs} environments).")
    print(
        f"Teacher physical DR={cfg.randomization.enabled}, "
        f"adaptive reset={cfg.commands.motion.adaptive_sampling_enabled}, "
        f"box XY={cfg.sim_reset.object_state.initial_xy_noise:g} m, box yaw={spec.box_yaw:g} deg, "
        f"depth noise={spec.depth_noise_start:g}, "
        f"binary hand contact weight={cfg.rewards.left_hand_contact.weight:g}/hand"
    )


def _common(parser, *, resume=False):
    parser.add_argument("--motion", type=Path, default=argparse.SUPPRESS if resume else DEFAULT_MOTION)
    parser.add_argument("--device", default=argparse.SUPPRESS if resume else "cuda", help="Torch device, e.g. cuda:0.")


def _train_spec(args) -> PpoFinetuneSpec:
    options = vars(args).copy()
    del options["command"]
    for key in ("box_xy_bounds", "box_friction_ranges"):
        if key in options:
            values = options[key]
            options[key] = tuple(zip(values[::2], values[1::2], strict=True))
    config = {"motion": DEFAULT_MOTION, "init_policy": DEFAULT_POLICY}
    if args.resume is not None:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=True)
        if checkpoint.get("stage") != "ppo":
            raise ValueError("--resume requires a PPO checkpoint. Use --init-policy for DAgger weights.")
        config.update(checkpoint["spec"])
        config["motion"] = Path(config["motion"])
        config["init_policy"] = Path(config["init_policy"])
        curriculum = config["hand_contact_curriculum"]
        if curriculum is not None:
            config["hand_contact_curriculum"] = HandContactCurriculumCfg(**curriculum)
    return PpoFinetuneSpec(**(config | options))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("verify", help="Check clean-depth deterministic action parity with DAgger.")
    train = commands.add_parser("train", help="Fine-tune from DAgger or resume PPO.")
    evaluate = commands.add_parser("eval", help="Evaluate deterministic carries from frame zero.")
    for command in (check, evaluate):
        _common(command)
    _common(train, resume=True)
    check.add_argument("--init-policy", type=Path, default=DEFAULT_POLICY)
    train.add_argument("--init-policy", type=Path, default=argparse.SUPPRESS)

    check.add_argument("--envs", type=int, default=4)
    train.add_argument("--out", type=Path, required=True)
    train.add_argument("--resume", type=Path, help="Restore model, optimizers and run options unless overridden.")
    train.add_argument("--iters", type=int, default=argparse.SUPPRESS, help="Target total PPO iterations.")
    for key in (
        "envs",
        "seed",
        "warmup_iters",
        "actor_lr_settle_iters",
        "steps",
        "epochs",
        "minibatches",
        "box_xy_ramp_start",
        "box_xy_ramp_end",
        "depth_noise_ramp_start",
        "depth_noise_ramp_end",
        "checkpoint_interval",
        "eval_interval",
        "eval_trials",
        "learners",
        "worker_cpus",
    ):
        train.add_argument(f"--{key.replace('_', '-')}", type=int, default=argparse.SUPPRESS)
    for key in (
        "actor_lr",
        "critic_lr",
        "init_std",
        "desired_kl",
        "clip",
        "hand_contact_weight",
        "action_rate_weight",
        "joint_acceleration_weight",
        "box_xy",
        "box_yaw",
        "depth_noise_start",
        "depth_noise_end",
    ):
        train.add_argument(f"--{key.replace('_', '-')}", type=float, default=argparse.SUPPRESS)
    train.add_argument("--freeze-cnn", action=argparse.BooleanOptionalAction, default=argparse.SUPPRESS)
    train.add_argument("--hand-contact-reward", choices=("binary", "grasp"), default=argparse.SUPPRESS)
    train.add_argument("--distill-box-dr", action=argparse.BooleanOptionalAction, default=argparse.SUPPRESS)
    train.add_argument("--standard-kl-schedule", action=argparse.BooleanOptionalAction, default=argparse.SUPPRESS)
    train.add_argument(
        "--box-xy-bounds", nargs=4, type=float, metavar=("XMIN", "YMIN", "XMAX", "YMAX"), default=argparse.SUPPRESS
    )
    train.add_argument(
        "--box-friction-ranges",
        nargs=6,
        type=float,
        default=argparse.SUPPRESS,
        metavar=("SLIDE_MIN", "SLIDE_MAX", "SPIN_MIN", "SPIN_MAX", "ROLL_MIN", "ROLL_MAX"),
    )
    train.add_argument(
        "--hand-contact-curriculum", type=_curriculum, metavar="START,END,FINAL_WEIGHT", default=argparse.SUPPRESS
    )

    evaluate.add_argument("--checkpoint", type=Path, required=True)
    evaluate.add_argument("--out", type=Path, help="Save the full JSON report, including every trial.")
    evaluate.add_argument("--trials", type=int, default=200, help="Number of paired trials per depth-noise condition.")
    evaluate.add_argument("--distill-only", action="store_true", help="Evaluate only unfiltered full distillation DR.")
    args = parser.parse_args()
    if args.command == "verify":
        verify(PpoFinetuneSpec(args.motion, args.init_policy, ROOT, envs=args.envs, device=args.device))
    elif args.command == "train":
        print(f"Saved {train_ppo(_train_spec(args))}")
    else:
        if args.trials < 1:
            evaluate.error("--trials must be positive")
        report = evaluate_ppo_checkpoint(
            args.checkpoint, args.motion, args.trials, torch.device(args.device), distill_only=args.distill_only
        )
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    torch.set_num_threads(2)
    main()
