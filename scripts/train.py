# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Run the paired 003 joint reward experiments through the cloud driver."""

import dataclasses
import hashlib
import json
import os
import subprocess
from pathlib import Path

SOURCE_COMMIT = "4173aa9c098e497fc66b5bf7026b3f06c02794b0"
MOTION_SHA256 = "b2b6ac09a4d02fcb9bb9f0dab8f27772fb300cbbdb5f601f91191ce378c234fc"
MOTION_REL = (
    "motrix_envs/src/motrix_envs/locomotion/wbt/assets/motion/g1/"
    "sub3_largebox_003_robot_only_opentrack_loco_ik_end_sbto.npz"
)
TASK = "g1-29dof-wbt-largebox-sbto005-joint-pos-no-delay-mass-com/motrix.fastsac"


def plain(value):
    if dataclasses.is_dataclass(value):
        return {f.name: plain(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [plain(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    return value


def register(arm, motion):
    from motrix_env_core import registry
    from motrix_envs.locomotion.wbt.g1.largebox import (
        RobotOnlyCarryEnv,
        RobotOnlyCarryEnvCfg,
        make_sbto005_no_delay_mass_com_cfg,
    )

    if arm not in ("on", "off"):
        raise ValueError("arm must be on or off")
    motion = Path(motion).resolve()
    if hashlib.sha256(motion.read_bytes()).hexdigest() != MOTION_SHA256:
        raise ValueError("exact recovered 003 reference SHA256 mismatch")
    name = "item12-003-005recipe-joint-" + arm

    def factory() -> RobotOnlyCarryEnvCfg:
        cfg = make_sbto005_no_delay_mass_com_cfg()
        cfg.commands.motion.motion_files = (str(motion),)
        cfg.max_episode_seconds = 674 / 50
        cfg.rewards.motion_joint_pos.weight = 2.0 if arm == "on" else 0.0
        return cfg

    registry.envcfg(name)(factory)
    registry.env(name)(RobotOnlyCarryEnv)
    return name


def main():
    # Drafts intentionally omit this arming variable. No accidental training.
    if os.environ.get("ITEM12_TRAIN_AUTHORIZED") != "yes":
        raise SystemExit("PLAN ONLY: training is not armed")
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    parent = subprocess.check_output(["git", "rev-parse", "HEAD^"], text=True).strip()
    changed = subprocess.check_output(["git", "diff", "--name-only", SOURCE_COMMIT, "HEAD"], text=True).splitlines()
    if parent != SOURCE_COMMIT or set(changed) != {"scripts/train.py", MOTION_REL}:
        raise SystemExit("source must be the frozen baseline plus launcher and exact 003 reference")
    import sys

    arm = os.environ["ITEM12_ARM"]
    resume_args = [v.split("=", 1)[1] for v in sys.argv[1:] if v.startswith("resume=")]
    if resume_args and resume_args[-1] not in ("null", "None", ""):
        import torch

        saved = torch.load(resume_args[-1], map_location="cpu", weights_only=False)
        if not (0 < saved.get("global_step", 0) < 60000):
            raise SystemExit("Resume checkpoint must have TOTAL global_step between 1 and 59999")
    motion = Path(MOTION_REL)
    name = register(arm, motion)
    # The adapter appends Hydra arguments; preserve them and select registered env.
    sys.argv.append("task.env=" + name)
    from motrix_env_core import registry

    audit_dir = Path("runs/_item12_contract")
    audit_dir.mkdir(parents=True, exist_ok=True)
    (audit_dir / (arm + ".json")).write_text(
        json.dumps(
            {
                "arm": arm,
                "source_commit": SOURCE_COMMIT,
                "launcher_commit": head,
                "motion_sha256": MOTION_SHA256,
                "environment": plain(registry.make_env_config(name)),
                "argv": sys.argv,
                "uv_lock_sha256": hashlib.sha256(Path("uv.lock").read_bytes()).hexdigest(),
            },
            ensure_ascii=False,
            indent=2,
            default=str,
        )
    )
    import torch

    from motrix_rl.commands.train import main as train_main

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for this cloud experiment")
    print(
        "ITEM12_READY="
        + json.dumps(
            {
                "arm": arm,
                "source_commit": SOURCE_COMMIT,
                "launcher_commit": head,
                "motion_sha256": MOTION_SHA256,
                "motion": str(motion.resolve()),
                "gpu": torch.cuda.get_device_name(0),
                "torch": torch.__version__,
                "joint_weight": 2.0 if arm == "on" else 0.0,
            }
        ),
        flush=True,
    )
    train_main()


if __name__ == "__main__":
    main()
