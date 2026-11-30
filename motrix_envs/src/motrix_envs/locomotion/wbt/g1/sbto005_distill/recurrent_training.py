# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Sequence DAgger with current-network burn-in and explicit recurrent resets."""

import hashlib
import json
import os
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from datetime import timedelta
from pathlib import Path
from time import perf_counter

import torch
import torch.distributed as dist
from torch.utils.tensorboard import SummaryWriter

from motrix_envs.locomotion.wbt.g1.sbto005_distill.policy import ACTION_SIZE, STATE_SIZE, student_terms
from motrix_envs.locomotion.wbt.g1.sbto005_distill.recurrent_depth import RecurrentDepth
from motrix_envs.locomotion.wbt.g1.sbto005_distill.recurrent_policy import ARCHITECTURE, HIDDEN_SIZE, RecurrentStudent
from motrix_envs.locomotion.wbt.g1.sbto005_distill.rollout import configure_motion, make_env, make_teacher
from motrix_envs.locomotion.wbt.g1.sbto005_distill.training import (
    _resource_usage,
    _set_normalization,
    behavior_loss,
    sha256,
)

TEACHER_SHA = "2e914c2730545439d17bbdaa573fb9a08c5dca00c473b813d11ae1cd767bb93f"
MOTION_SHA = "548200e213773c0dd7e2e60f05a24d42aa2c4886b7bc4b15181728c7b87dd6a7"


@dataclass
class RecurrentSpec:
    teacher: Path
    motion: Path
    output: Path
    envs: int = 2048
    rounds: int = 8000
    steps: int = 24
    burn_in_steps: int = 12
    depth_noise_ramp_steps: int = 72000
    replay_rounds: int = 8
    batch_seqs: int = 64
    updates: int = 32
    seed: int = 2
    device: str = "cuda"
    checkpoint_interval: int = 200
    eval_interval: int = 1000
    eval_episodes: int = 32
    resume: Path | None = None

    def __post_init__(self):
        if (
            min(
                self.envs,
                self.rounds,
                self.steps,
                self.burn_in_steps,
                self.depth_noise_ramp_steps,
                self.replay_rounds,
                self.batch_seqs,
                self.updates,
                self.checkpoint_interval,
            )
            < 1
        ):
            raise ValueError("Training sizes must be positive.")
        if self.burn_in_steps > self.steps:
            raise ValueError("Burn-in cannot exceed the collected segment length.")
        if self.eval_interval < 0 or self.eval_episodes < 1:
            raise ValueError("Invalid evaluation cadence.")


def isolate_baseline(motion):
    # Other active experiments use environment overrides. None may leak into
    # this reproduction; physics remains the original Teacher configuration.
    for name in list(os.environ):
        if name.startswith("MOTRIX_SBTO005_"):
            del os.environ[name]
    configure_motion(motion)
    os.environ["MOTRIX_SBTO005_DYNAMICS_EXPERIMENT"] = "off"


@dataclass
class SequenceBatch:
    state: torch.Tensor
    depth: torch.Tensor
    action: torch.Tensor
    done: torch.Tensor
    valid: torch.Tensor
    h_init: torch.Tensor
    hidden_version: int = 0

    @classmethod
    def allocate(cls, count, steps):
        return cls(
            torch.zeros(count, steps, STATE_SIZE),
            torch.ones(count, steps, 1, 48, 64, dtype=torch.float16),
            torch.zeros(count, steps, ACTION_SIZE),
            torch.zeros(count, steps, dtype=torch.bool),
            torch.zeros(count, steps, dtype=torch.bool),
            torch.zeros(1, count, HIDDEN_SIZE),
        )

    def sample(self, ids, device):
        return SequenceBatch(
            self.state[ids].to(device),
            self.depth[ids].to(device, dtype=torch.float32),
            self.action[ids].to(device),
            self.done[ids].to(device),
            self.valid[ids].to(device),
            self.h_init[:, ids].to(device),
            self.hidden_version,
        )


def configure_precision():
    # Teacher construction enables TF32 globally. Batched CNN sequence training
    # must use the same FP32 arithmetic as single-frame recurrent deployment.
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False


def sum_across_ranks(value):
    if dist.is_initialized():
        dist.all_reduce(value)
    return value


def average_gradients(model):
    if not dist.is_initialized():
        return
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    packed = torch.cat([g.reshape(-1) for g in gradients])
    dist.all_reduce(packed)
    packed /= dist.get_world_size()
    offset = 0
    for gradient in gradients:
        gradient.copy_(packed[offset : offset + gradient.numel()].view_as(gradient))
        offset += gradient.numel()


def synchronized_digest(model):
    digest = hashlib.sha256()
    for value in model.state_dict().values():
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    result = digest.hexdigest()
    if dist.is_initialized():
        digests = [None] * dist.get_world_size()
        dist.all_gather_object(digests, result)
        if len(set(digests)) != 1:
            raise RuntimeError("Student weights or normalization diverged across ranks.")
    return result


def update(model, optimizer, batch, burn_steps):
    with torch.no_grad():
        _, h = model.sequence(
            batch.state[:, :burn_steps],
            batch.depth[:, :burn_steps],
            batch.h_init,
            batch.done[:, :burn_steps],
            batch.valid[:, :burn_steps],
        )
    prediction, _ = model.sequence(
        batch.state[:, burn_steps:],
        batch.depth[:, burn_steps:],
        h.detach(),
        batch.done[:, burn_steps:],
        batch.valid[:, burn_steps:],
    )
    loss = behavior_loss(prediction, batch.action[:, burn_steps:], model.half_range)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    average_gradients(model)
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    return float(loss.detach()), float(grad_norm)


class SequenceCollector:
    def __init__(self, env, teacher, model, device, seed, steps, burn_in_steps=12, depth_noise_ramp_steps=72000):
        self.env, self.teacher, self.model, self.device = env, teacher, model, device
        self.state = env.init_state()
        self.columns = student_terms(env).to(device)
        self.noise = RecurrentDepth(env.num_envs, device, seed + 89471)
        self.h = torch.zeros(1, env.num_envs, HIDDEN_SIZE, device=device)
        self.history = SequenceBatch.allocate(env.num_envs, burn_in_steps)
        self.control_steps = 0
        self.steps = steps
        self.burn_in_steps = burn_in_steps
        self.depth_noise_ramp_steps = depth_noise_ramp_steps

    @torch.no_grad()
    def collect(self, version):
        started = perf_counter()
        n, t, b = self.env.num_envs, self.steps, self.burn_in_steps
        segment = SequenceBatch.allocate(n, b + t)
        for name in ("state", "depth", "action", "done", "valid"):
            getattr(segment, name)[:, :b].copy_(getattr(self.history, name))
        segment.h_init.copy_(self.history.h_init)
        segment.hidden_version = self.history.hidden_version
        ages, repeats, resets = [], [], 0
        depth_seconds = inference_seconds = step_seconds = copy_seconds = 0.0
        for step in range(t):
            if step == t - b:
                h_start = self.h.cpu().clone()
            # One noisy policy observation is shared by both actors. Teacher's
            # additional box channels remain privileged; it never consumes depth.
            obs = self.state.obs.policy.to(self.device)
            proprio = obs.index_select(1, self.columns)
            fresh = torch.nonzero(self.state.episode_steps == 0).flatten()
            strength = min(1.0, self.control_steps / self.depth_noise_ramp_steps)
            stage = perf_counter()
            depth, age = self.noise.observe(self.env, fresh, strength)
            depth_seconds += perf_counter() - stage
            stage = perf_counter()
            labels = self.teacher.act(obs, deterministic=True)
            action, self.h = self.model(proprio, depth.float(), self.h)
            if not torch.isfinite(action).all():
                raise RuntimeError("Non-finite recurrent student action.")
            inference_seconds += perf_counter() - stage
            stage = perf_counter()
            segment.state[:, b + step].copy_(proprio)
            segment.depth[:, b + step].copy_(depth)
            segment.action[:, b + step].copy_(labels)
            cpu_action = action.cpu()
            copy_seconds += perf_counter() - stage
            stage = perf_counter()
            self.state = self.env.step(cpu_action)
            step_seconds += perf_counter() - stage
            done = self.state.done.to(self.device)
            self.h *= (~done).reshape(1, -1, 1)
            segment.done[:, b + step].copy_(done)
            segment.valid[:, b + step] = True
            ages.append(age.cpu())
            repeats.append(self.noise.repeat_steps.cpu())
            resets += int(done.sum())
            self.control_steps += 1
        self.history = SequenceBatch(
            segment.state[:, t:].clone(),
            segment.depth[:, t:].clone(),
            segment.action[:, t:].clone(),
            segment.done[:, t:].clone(),
            segment.valid[:, t:].clone(),
            h_start,
            version,
        )
        age = torch.cat(ages).float() * 0.02
        return segment, dict(
            sample_seconds=perf_counter() - started,
            resets=resets,
            depth_age_mean_s=float(age.mean()),
            depth_age_max_s=float(age.max()),
            depth_age_p95_s=float(age.quantile(0.95)),
            depth_repeat_streak_max_steps=int(torch.cat(repeats).max()),
            refresh_fraction=float(self.noise.capture_count.sum()) / (self.noise.tick * n),
            depth_noise_strength=strength,
            depth_transport_seconds=depth_seconds,
            inference_seconds=inference_seconds,
            replay_transfer_seconds=copy_seconds,
            env_step_seconds=step_seconds,
        )

    @torch.no_grad()
    def refresh_hidden(self):
        # Burn in the retained history with the new weights/normalization. The
        # earlier h_init is still historical: truncated, approximate refresh.
        h = self.history.h_init.to(self.device)
        for step in range(self.burn_in_steps):
            _, h = self.model(
                self.history.state[:, step].to(self.device),
                self.history.depth[:, step].to(self.device, dtype=torch.float32),
                h,
            )
            h *= (~self.history.done[:, step].to(self.device)).reshape(1, -1, 1)
        self.h = h


def train(spec: RecurrentSpec):
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if spec.envs % world_size or spec.batch_seqs % world_size:
        raise ValueError("Global envs and batch_seqs must be divisible by WORLD_SIZE.")
    if world_size > 1:
        local_rank = int(os.environ["LOCAL_RANK"])
        if spec.device.startswith("cuda"):
            torch.cuda.set_device(local_rank)
        dist.init_process_group("nccl" if spec.device.startswith("cuda") else "gloo", timeout=timedelta(minutes=60))
    try:
        _train(spec, world_size)
    finally:
        if world_size > 1:
            dist.destroy_process_group()


def _train(spec: RecurrentSpec, world_size):
    rank = dist.get_rank() if world_size > 1 else 0
    local_envs, local_batch = spec.envs // world_size, spec.batch_seqs // world_size
    local_seed = spec.seed + rank * 100003
    if sha256(spec.teacher) != TEACHER_SHA or sha256(spec.motion) != MOTION_SHA:
        raise ValueError("This experiment is locked to the original 410k Teacher and motion hashes.")
    isolate_baseline(spec.motion)
    torch.manual_seed(spec.seed)
    device = torch.device(
        f"cuda:{os.environ['LOCAL_RANK']}" if world_size > 1 and spec.device.startswith("cuda") else spec.device
    )
    env = make_env(local_envs, local_seed, unfiltered_box=True)
    model = RecurrentStudent(torch.from_numpy(env.action_space.low), torch.from_numpy(env.action_space.high)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    totals = torch.zeros(2 * STATE_SIZE + 1, dtype=torch.float64, device=device)
    start = 0
    if spec.resume:
        ckpt = torch.load(spec.resume, map_location=device, weights_only=True)
        if (ckpt["architecture"], ckpt["teacher_sha256"], ckpt["motion_sha256"]) != (
            ARCHITECTURE,
            TEACHER_SHA,
            MOTION_SHA,
        ):
            raise ValueError("Resume checkpoint has a different architecture or fixed label source.")
        model.load_state_dict(ckpt["student"])
        optimizer.load_state_dict(ckpt["optimizer"])
        totals.copy_(ckpt["normalization_totals"])
        start = ckpt["round"]
    if world_size > 1:
        for value in model.state_dict().values():
            dist.broadcast(value, src=0)
    teacher = make_teacher(spec.teacher, env, device)
    configure_precision()
    collector = SequenceCollector(
        env, teacher, model, device, local_seed, spec.steps, spec.burn_in_steps, spec.depth_noise_ramp_steps
    )
    collector.control_steps = ckpt["control_steps"] if spec.resume else 0
    replay = []
    rng = torch.Generator().manual_seed(local_seed + start + 13)
    spec.output.mkdir(parents=True, exist_ok=True)
    metadata = dict(
        architecture=ARCHITECTURE,
        distributed=dict(
            world_size=world_size,
            global_envs=spec.envs,
            envs_per_rank=local_envs,
            global_batch_seqs=spec.batch_seqs,
            batch_seqs_per_rank=local_batch,
            gradients="mean before global norm clipping",
            normalization="sum of fresh observations across ranks",
        ),
        precision="FP32; TF32 disabled after Teacher creation",
        spec=asdict(spec),
        teacher_sha256=TEACHER_SHA,
        motion_sha256=MOTION_SHA,
        objective="smooth_l1_beta_0.1_normalized_action",
        resume_semantics="model/optimizer/progress restored; fresh environments, replay and hidden state",
        hidden_refresh=f"up to {spec.burn_in_steps} current-network burn-in steps from historical h_init (approximate)",
        depth_dr=dict(
            camera_extrinsics_randomized=False,
            initial_visibility_filter=False,
            initial_occlusion_resampling=False,
            sensor_resolution_hw=[48, 64],
            source_crop_xywh=[104, 0, 640, 480],
            delay_steps=[1, 3],
            refresh_steps=[1, 2],
            hold_probability=0.1,
            ramp_steps=spec.depth_noise_ramp_steps,
            gaussian_std=0.004,
            pixel_dropout=0.01,
            near_hole_probability=0.3,
        ),
        actuator_dr="original 410k physics only; no new actuator overrides",
        environment=dict(
            physics_dr=asdict(env.cfg.randomization),
            dynamics=asdict(env.cfg.dynamics),
            box_xy_low_m=env.cfg.sim_reset.object_state.xy_low,
            box_xy_high_m=env.cfg.sim_reset.object_state.xy_high,
            box_yaw_rad=env.cfg.sim_reset.object_state.initial_yaw_noise,
            teacher_actor_observation_size=172,
            student_proprio_size=STATE_SIZE,
        ),
    )
    if rank == 0:
        (spec.output / "metadata.json").write_text(json.dumps(metadata, default=str, indent=2) + "\n")
    print(
        json.dumps(dict(rank=rank, local_envs=local_envs, local_batch_seqs=local_batch, device=str(device))), flush=True
    )

    def save(round_index):
        digest = synchronized_digest(model)
        if rank != 0:
            return
        checkpoint = dict(
            synchronized_student_sha256=digest,
            world_size=world_size,
            architecture=ARCHITECTURE,
            student=model.state_dict(),
            optimizer=optimizer.state_dict(),
            normalization_totals=totals,
            round=round_index,
            control_steps=collector.control_steps,
            spec=json.loads(json.dumps(asdict(spec), default=str)),
            teacher_sha256=TEACHER_SHA,
            motion_sha256=MOTION_SHA,
            environment=metadata["environment"],
        )
        temporary = spec.output / "checkpoint.tmp"
        torch.save(checkpoint, temporary)
        temporary.replace(spec.output / f"dagger-{round_index}.pt")

    writer_context = SummaryWriter(str(spec.output)) if rank == 0 else nullcontext()
    log_context = (spec.output / "learner.jsonl").open("a", buffering=1) if rank == 0 else nullcontext()
    with writer_context as writer, log_context as log:
        for index in range(start, spec.rounds):
            model.eval()
            segment, stats = collector.collect(index)
            if len(replay) < spec.replay_rounds:
                replay.append(segment)
            else:
                replay.pop(0)
                replay.append(segment)
            state = segment.state[:, spec.burn_in_steps :].flatten(0, 1).to(device, dtype=torch.float64)
            totals += sum_across_ranks(torch.cat((state.sum(0), state.square().sum(0), state.new_tensor([len(state)]))))
            _set_normalization(model, totals)
            del state
            began = perf_counter()
            model.train()
            losses, norms = [], []
            for _ in range(spec.updates):
                slot = int(torch.randint(len(replay), (), generator=rng))
                ids = torch.randint(local_envs, (local_batch,), generator=rng)
                loss, norm = update(model, optimizer, replay[slot].sample(ids, device), spec.burn_in_steps)
                losses.append(loss)
                norms.append(norm)
            model.eval()
            refresh_started = perf_counter()
            collector.refresh_hidden()
            stats.update(
                hidden_refresh_seconds=perf_counter() - refresh_started,
                loss=sum(losses) / len(losses),
                grad_norm=max(norms),
                optimize_seconds=perf_counter() - began,
                control_steps=collector.control_steps,
                **_resource_usage(device),
            )
            metrics = sum_across_ranks(torch.tensor([stats["loss"], stats["resets"]], device=device))
            stats["loss"], stats["resets"] = float(metrics[0] / world_size), int(metrics[1])
            if spec.eval_interval and (index + 1) % spec.eval_interval == 0:
                from motrix_envs.locomotion.wbt.g1.sbto005_distill.recurrent_evaluation import quick_evaluate

                if rank == 0:
                    stats.update(
                        quick_evaluate(
                            model, spec.eval_episodes, spec.seed + 1001, device, stats["depth_noise_strength"]
                        )
                    )
                if world_size > 1:
                    dist.barrier()
            if rank == 0:
                log.write(json.dumps(dict(round=index + 1, **stats), allow_nan=False) + "\n")
                for name, value in stats.items():
                    if isinstance(value, (int, float)):
                        writer.add_scalar(f"dagger/{name}", value, index + 1)
                if index < 3 or (index + 1) % 10 == 0:
                    print(json.dumps(dict(round=index + 1, **stats)), flush=True)
            if (index + 1) % spec.checkpoint_interval == 0 or index + 1 == spec.rounds:
                save(index + 1)
                if writer is not None:
                    writer.flush()
