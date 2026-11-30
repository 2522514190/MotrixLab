# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Opt-in real-simulator GRU acceptance run; this does not launch long training."""

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import threading
from pathlib import Path
from time import perf_counter

import motrixsim as mtx
import torch
import torch.distributed as dist

from motrix_envs.locomotion.wbt.g1.sbto005_distill.recurrent_policy import RecurrentStudent
from motrix_envs.locomotion.wbt.g1.sbto005_distill.recurrent_training import (
    SequenceCollector,
    configure_precision,
    isolate_baseline,
    sum_across_ranks,
    synchronized_digest,
    update,
)
from motrix_envs.locomotion.wbt.g1.sbto005_distill.rollout import make_env, make_teacher
from motrix_envs.locomotion.wbt.g1.sbto005_distill.training import _resource_usage, _set_normalization


def digest(module):
    result = hashlib.sha256()
    for value in module.state_dict().values():
        result.update(value.detach().cpu().numpy().tobytes())
    return result.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--motion", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--envs", type=int, default=2048)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--warmup-rounds", type=int, default=8)
    parser.add_argument("--burn-in-steps", type=int, default=12)
    parser.add_argument("--depth-noise-ramp-steps", type=int, default=72000)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--updates", type=int, default=32)
    parser.add_argument("--batch-seqs", type=int, default=64)
    parser.add_argument("--strength", type=float, default=1.0)
    args = parser.parse_args()
    if not 1 <= args.burn_in_steps <= 24 or args.rounds < 1 or args.warmup_rounds < 0:
        parser.error("Expected 1..24 burn-in steps, positive measured rounds and nonnegative warmup rounds")
    isolate_baseline(args.motion)
    torch.manual_seed(2)
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if args.envs % world_size or args.batch_seqs % world_size:
        raise ValueError("Global envs and batch_seqs must divide WORLD_SIZE")
    local_envs, local_batch = args.envs // world_size, args.batch_seqs // world_size
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    if world_size > 1:
        dist.init_process_group("nccl")
    monitor_stop = threading.Event()
    gpu_samples = []

    def monitor():
        while not monitor_stop.is_set():
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                check=True,
            )
            used, total = map(float, result.stdout.splitlines()[local_rank].split(","))
            gpu_samples.append((used, total))
            monitor_stop.wait(0.5)

    worker = threading.Thread(target=monitor, daemon=True)
    worker.start()
    rows = []
    try:
        if threads := os.environ.get("RAYON_NUM_THREADS"):
            # MotrixSim's shared pool has its own default; RAYON_NUM_THREADS
            # alone does not constrain it. Initialize before the first model.
            mtx.init_thread_pool(num_threads=int(threads))
        env = make_env(local_envs, 2 + rank * 100003, unfiltered_box=True)
        model = RecurrentStudent(torch.from_numpy(env.action_space.low), torch.from_numpy(env.action_space.high)).to(
            device
        )
        if world_size > 1:
            for value in model.state_dict().values():
                dist.broadcast(value, src=0)
        teacher = make_teacher(args.teacher, env, device)
        configure_precision()
        before = (digest(teacher.actor), digest(teacher.obs_normalizer))
        collector = SequenceCollector(
            env, teacher, model, device, 2 + rank * 100003, 24, args.burn_in_steps, args.depth_noise_ramp_steps
        )
        collector.control_steps = round(args.strength * args.depth_noise_ramp_steps)
        totals = torch.zeros(309, dtype=torch.float64, device=device)
        optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
        replay = []
        for round_index in range(args.warmup_rounds + args.rounds):
            if world_size > 1:
                dist.barrier()
            torch.cuda.synchronize(device)
            round_started = perf_counter()
            model.eval()
            segment, stats = collector.collect(round_index)
            replay.append(segment)
            if len(replay) > 8:
                replay.pop(0)
            state = segment.state[:, args.burn_in_steps :].flatten(0, 1).to(device, dtype=torch.float64)
            totals += sum_across_ranks(torch.cat((state.sum(0), state.square().sum(0), state.new_tensor([len(state)]))))
            _set_normalization(model, totals)
            model.train()
            started = perf_counter()
            losses = []
            for _ in range(args.updates):
                slot = int(torch.randint(len(replay), ()))
                ids = torch.randint(local_envs, (local_batch,))
                loss, _ = update(model, optimizer, replay[slot].sample(ids, device), args.burn_in_steps)
                losses.append(loss)
            model.eval()
            refresh_started = perf_counter()
            collector.refresh_hidden()
            torch.cuda.synchronize(device)
            refresh_seconds = perf_counter() - refresh_started
            elapsed = torch.tensor(perf_counter() - round_started, device=device)
            if world_size > 1:
                dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
            stats.update(
                warmup=round_index < args.warmup_rounds,
                round_seconds=float(elapsed),
                transitions_per_second=args.envs * 24 / float(elapsed),
                hidden_refresh_seconds=refresh_seconds,
                round=round_index + 1,
                rank=rank,
                optimize_seconds=perf_counter() - started,
                loss=sum(losses) / len(losses),
                hidden_finite=bool(torch.isfinite(collector.h).all()),
                **_resource_usage(device),
            )
            rows.append(stats)
            print(json.dumps(stats, allow_nan=False), flush=True)
        after = (digest(teacher.actor), digest(teacher.obs_normalizer))
        student_digest = synchronized_digest(model)
        assert before == after, "Frozen Teacher changed during sequence training"
        assert all(row["hidden_finite"] for row in rows)
        if args.checkpoint and rank == 0:
            args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
            torch.save(dict(architecture="sbto005_cnn_gru_v1", student=model.state_dict()), args.checkpoint)
    finally:
        monitor_stop.set()
        worker.join()
        peak = max(used / total for used, total in gpu_samples) if gpu_samples else None
        measured = [row for row in rows if not row["warmup"]]
        median = statistics.median(row["round_seconds"] for row in measured) if measured else None
        cpu_max = Path("/sys/fs/cgroup/cpu.max")
        result = dict(
            cpu_affinity_count=len(os.sched_getaffinity(0)),
            cpu_quota=cpu_max.read_text().strip() if cpu_max.exists() else None,
            rayon_num_threads=os.environ.get("RAYON_NUM_THREADS"),
            burn_in_steps=args.burn_in_steps,
            warmup_rounds=args.warmup_rounds,
            median_round_seconds=median,
            transitions_per_second=args.envs * 24 / median if median else None,
            envs=args.envs,
            envs_per_rank=local_envs,
            world_size=world_size,
            rank=rank,
            synchronized_student_sha256=student_digest if "student_digest" in locals() else None,
            rounds=rows,
            depth_strength=args.strength,
            gpu_memory_peak_fraction=peak,
            teacher_unchanged=before == after if "after" in locals() else None,
            peak_below_90_percent=peak is not None and peak < 0.9,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        output = args.output if world_size == 1 else args.output.with_name(args.output.stem + f"-rank{rank}.json")
        output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        if world_size > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
