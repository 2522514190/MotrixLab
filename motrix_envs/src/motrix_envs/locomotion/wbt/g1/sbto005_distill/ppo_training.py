# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Asymmetric PPO fine-tuning for the deterministic SBTO005 depth Student."""

import json
import os
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from math import isfinite, log, sqrt
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import perf_counter

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.distributions import Normal, kl_divergence

from motrix_envs.locomotion.wbt.g1.sbto005_distill.camera import HEIGHT, WIDTH
from motrix_envs.locomotion.wbt.g1.sbto005_distill.evaluation import (
    _summarize,
    evaluate_batch,
    evaluation_scalars,
)
from motrix_envs.locomotion.wbt.g1.sbto005_distill.policy import ACTION_SIZE, STATE_SIZE, Student
from motrix_envs.locomotion.wbt.g1.sbto005_distill.rollout import make_student
from motrix_envs.locomotion.wbt.g1.sbto005_distill.visibility import XY_HIGH, XY_LOW, YAW_DEG, AsymmetricBoxResetCfg
from motrix_envs.locomotion.wbt.g1.sbto005_student import TASK, Sbto005StudentEnv
from motrix_envs.locomotion.wbt.g1.sbto005_teacher import (
    BOX_XY_DR_ENV_VAR,
    BOX_YAW_DR_ENV_VAR,
    HAND_CONTACT_REWARD_ENV_VAR,
    HAND_CONTACT_WEIGHT_ENV_VAR,
    MOTION_ENV_VAR,
    HandContactCurriculumCfg,
    configure_box_friction,
    make_sbto005_teacher_cfg,
)
from motrix_rl.metrics import EXIT_TIMEOUT, MetricsLogger
from motrix_rl.training_logger import TrainingLogger

MIN_STD = 0.005
MAX_STD = 0.30


@dataclass(frozen=True)
class PpoFinetuneSpec:
    motion: Path
    init_policy: Path
    out: Path
    resume: Path | None = None
    envs: int = 512
    iters: int = 1000
    seed: int = 2
    device: str = "cuda"
    warmup_iters: int = 50
    actor_lr: float = 3e-6
    standard_kl_schedule: bool = False
    actor_lr_settle_iters: int = 0
    critic_lr: float = 3e-4
    init_std: float = 0.08
    desired_kl: float = 0.008
    clip: float = 0.1
    steps: int = 24
    epochs: int = 4
    minibatches: int = 8
    freeze_cnn: bool = False
    hand_contact_weight: float = 5.0
    action_rate_weight: float | None = None
    joint_acceleration_weight: float | None = None
    hand_contact_reward: str = "binary"
    hand_contact_curriculum: HandContactCurriculumCfg | None = None
    distill_box_dr: bool = False
    box_xy: float = 0.0
    box_yaw: float = 0.0
    box_xy_bounds: tuple[tuple[float, float], tuple[float, float]] | None = None
    box_friction_ranges: tuple[tuple[float, float], tuple[float, float], tuple[float, float]] | None = None
    box_xy_ramp_start: int = 0
    box_xy_ramp_end: int = 0
    depth_noise_start: float = 0.0
    depth_noise_end: float = 0.0
    depth_noise_ramp_start: int = 0
    depth_noise_ramp_end: int = 0
    checkpoint_interval: int = 200
    eval_interval: int = 200
    eval_trials: int = 32
    learners: int = 1
    worker_cpus: int = 0

    def __post_init__(self):
        if min(self.envs, self.iters, self.steps, self.epochs, self.minibatches, self.checkpoint_interval) < 1:
            raise ValueError("Environment count, training sizes and checkpoint interval must be positive.")
        if self.learners not in (1, 2) or self.envs % self.learners:
            raise ValueError("Use one or two learners and split the environments evenly across them.")
        if self.envs // self.learners * self.steps < max(2, self.minibatches):
            raise ValueError("The rollout needs at least two transitions and one transition per minibatch.")
        if self.learners == 2 and (self.envs // self.learners * self.steps) % self.minibatches:
            raise ValueError("Distributed PPO requires equally sized minibatches on both ranks.")
        if self.worker_cpus and self.worker_cpus < 4:
            raise ValueError("An explicit CPU budget must provide at least four cores.")
        if min(self.warmup_iters, self.actor_lr_settle_iters, self.eval_interval, self.eval_trials) < 0:
            raise ValueError("Warmup and evaluation counts must be nonnegative.")
        for weight in (self.action_rate_weight, self.joint_acceleration_weight):
            if weight is not None and (not isfinite(weight) or weight > 0):
                raise ValueError("Smoothness reward weights must be finite and nonpositive.")
        if self.hand_contact_reward not in ("binary", "grasp"):
            raise ValueError("Hand contact reward must be binary or grasp.")
        if self.distill_box_dr and (
            self.box_xy or self.box_yaw or self.box_xy_ramp_start or self.box_xy_ramp_end or self.box_xy_bounds
        ):
            raise ValueError("Distillation box DR uses fixed XY and yaw ranges.")
        if self.box_xy_bounds is not None:
            if self.box_xy or self.box_xy_ramp_start or self.box_xy_ramp_end:
                raise ValueError("Explicit box XY bounds cannot be combined with symmetric or ramped box XY DR.")
            if not all(isfinite(lo) and isfinite(hi) and lo <= hi for lo, hi in zip(*self.box_xy_bounds, strict=True)):
                raise ValueError("Each box XY interval needs finite lower and upper bounds.")
        if self.box_friction_ranges is not None and not all(
            isfinite(lo) and isfinite(hi) and 0 <= lo <= hi for lo, hi in self.box_friction_ranges
        ):
            raise ValueError("Friction intervals need nonnegative ordered finite bounds.")
        if not all(isfinite(x) and x > 0 for x in (self.actor_lr, self.critic_lr, self.desired_kl, self.clip)):
            raise ValueError("Learning rates, KL target and PPO clip must be finite and positive.")
        if not MIN_STD <= self.init_std <= MAX_STD:
            raise ValueError(f"Initial action std must be in [{MIN_STD}, {MAX_STD}].")
        if (self.box_xy_ramp_start or self.box_xy_ramp_end) and not (
            self.box_xy > 0.0 and 0 <= self.box_xy_ramp_start < self.box_xy_ramp_end
        ):
            raise ValueError("A box XY ramp needs a positive half-range and ordered ramp iterations.")
        if not 0 <= self.depth_noise_start <= self.depth_noise_end <= 1:
            raise ValueError("Expected 0 <= initial depth noise <= final depth noise <= 1.")
        if not 0 <= self.depth_noise_ramp_start <= self.depth_noise_ramp_end:
            raise ValueError("Expected nonnegative, ordered depth-noise ramp iterations.")
        if self.depth_noise_start != self.depth_noise_end and self.depth_noise_ramp_start == self.depth_noise_ramp_end:
            raise ValueError("Increasing depth noise requires a positive ramp duration.")

    def depth_noise(self, iteration: int) -> float:
        if self.depth_noise_start == self.depth_noise_end:
            return self.depth_noise_start
        start, end = self.depth_noise_ramp_start, self.depth_noise_ramp_end
        fraction = min(1.0, max(0.0, (iteration - start) / (end - start)))
        return self.depth_noise_start + fraction * (self.depth_noise_end - self.depth_noise_start)

    def box_xy_at(self, iteration: int) -> float:
        if not self.box_xy_ramp_end:
            return self.box_xy
        start, end = self.box_xy_ramp_start, self.box_xy_ramp_end
        return self.box_xy * min(1.0, max(0.0, (iteration - start) / (end - start)))


@contextmanager
def _teacher_options(
    motion: Path, *, weight: float = 5.0, reward: str = "binary", box_xy: float = 0.0, box_yaw: float = 0.0
):
    overrides = {
        MOTION_ENV_VAR: str(motion.resolve()),
        HAND_CONTACT_REWARD_ENV_VAR: reward,
        HAND_CONTACT_WEIGHT_ENV_VAR: str(weight),
        BOX_XY_DR_ENV_VAR: str(box_xy),
        BOX_YAW_DR_ENV_VAR: str(box_yaw),
    }
    previous = {key: os.environ.get(key) for key in overrides}
    os.environ.update(overrides)
    try:
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                del os.environ[key]
            else:
                os.environ[key] = value


def make_ppo_env(spec: PpoFinetuneSpec, device: torch.device) -> Sbto005StudentEnv:
    with _teacher_options(
        spec.motion,
        weight=spec.hand_contact_weight,
        reward=spec.hand_contact_reward,
        box_xy=spec.box_xy_at(0),
        box_yaw=YAW_DEG if spec.distill_box_dr else spec.box_yaw,
    ):
        cfg = make_sbto005_teacher_cfg()
    if spec.distill_box_dr or spec.box_xy_bounds is not None:
        reset = cfg.sim_reset.object_state
        low, high = spec.box_xy_bounds or (XY_LOW, XY_HIGH)
        cfg.sim_reset.object_state = AsymmetricBoxResetCfg(
            body=reset.body, initial_yaw_noise=reset.initial_yaw_noise, xy_low=low, xy_high=high
        )
        cfg.commands.motion.start_at_timestep_zero_prob = 0.5
    if spec.box_friction_ranges is not None:
        configure_box_friction(cfg, spec.box_friction_ranges)
    if spec.box_xy_ramp_end:
        cfg.sim_reset.object_state.initial_xy_noise = torch.tensor(spec.box_xy_at(0), dtype=torch.float32)
    cfg.hand_contact_curriculum = spec.hand_contact_curriculum
    if spec.action_rate_weight is not None:
        cfg.rewards.action_rate_l2.weight = spec.action_rate_weight
    if spec.joint_acceleration_weight is not None:
        cfg.rewards.joint_acceleration.weight = spec.joint_acceleration_weight
    env = Sbto005StudentEnv(cfg, num_envs=spec.envs, backend="motrixsim", seed=spec.seed, headless=True)
    env.set_depth_device(device)
    env.set_depth_noise_strength(spec.depth_noise_start)
    return env


def _set_curriculum(env: Sbto005StudentEnv, spec: PpoFinetuneSpec, iteration: int) -> None:
    if spec.box_xy_ramp_end:
        xy = spec.box_xy_at(iteration)
        env.cfg.sim_reset.object_state.initial_xy_noise.fill_(xy)
        env.command_terms["motion"].start_at_timestep_zero_prob.fill_(0.5 if xy or spec.box_yaw else 0.0)
    env.set_depth_noise_strength(spec.depth_noise(iteration))
    env.set_training_iteration(iteration)


def load_student(env: Sbto005StudentEnv, checkpoint: dict, device: torch.device) -> Student:
    student = make_student(env)
    weights = checkpoint["student"]
    for name in ("center", "half_range"):
        torch.testing.assert_close(weights[name], getattr(student, name), rtol=0, atol=1e-6)
    student.load_state_dict(weights)
    return student.to(device)


class PpoStudentActor(nn.Module):
    def __init__(self, student: Student, init_std: float, *, freeze_cnn: bool = False):
        super().__init__()
        self.student = student
        self.log_std = nn.Parameter(torch.full_like(student.center, log(init_std)))
        if freeze_cnn:
            student.cnn.requires_grad_(False)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        state = obs[:, :STATE_SIZE]
        depth = obs[:, STATE_SIZE:].reshape(-1, 1, HEIGHT, WIDTH)
        return self.student(state, depth)

    def distribution(self, obs: torch.Tensor) -> Normal:
        return Normal(self(obs), self.log_std.exp(), validate_args=False)


class PrivilegedValueNet(nn.Module):
    def __init__(self, size: int):
        super().__init__()
        self.register_buffer("mean", torch.zeros(size, dtype=torch.float64))
        self.register_buffer("variance", torch.ones(size, dtype=torch.float64))
        self.register_buffer("count", torch.zeros((), dtype=torch.long))
        self.net = nn.Sequential(nn.Linear(size, 256), nn.ELU(), nn.Linear(256, 256), nn.ELU(), nn.Linear(256, 1))

    @torch.no_grad()
    def accumulate_observations(self, obs: torch.Tensor) -> None:
        batch_variance, batch_mean = _batch_stats(obs)
        delta = batch_mean - self.mean
        count = len(obs) * (dist.get_world_size() if dist.is_initialized() else 1)
        total = self.count + count
        fraction = count / total.double()
        self.mean.add_(delta * fraction)
        self.variance.lerp_(batch_variance.double(), fraction)
        self.variance.add_(delta.square() * fraction * (1 - fraction))
        self.count.copy_(total)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        scale = self.variance.float().clamp_min(1e-4).rsqrt()
        normalized = (obs - self.mean.float()) * scale
        return self.net(normalized.clamp(-10, 10)).squeeze(-1)


def _mean_across_learners(tensor: torch.Tensor) -> torch.Tensor:
    if dist.is_initialized():
        dist.all_reduce(tensor)
        tensor.div_(dist.get_world_size())
    return tensor


def _batch_stats(obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    variance, mean = torch.var_mean(obs, dim=0, correction=0)
    if dist.is_initialized():
        mean = mean.double()
        mean, second_moment = _mean_across_learners(torch.stack((mean, variance + mean.square())))
        variance = (second_moment - mean.square()).clamp_min_(0)
    return variance, mean


class PpoRollout:
    def __init__(self, spec: PpoFinetuneSpec, value_size: int, device: torch.device):
        shape = (spec.steps, spec.envs)
        self.proprio = torch.empty(*shape, STATE_SIZE, device=device)
        self.depth = torch.empty(*shape, HEIGHT * WIDTH, dtype=torch.float16, device=device)
        self.value_obs = torch.empty(*shape, value_size, device=device)
        self.action = torch.empty(*shape, ACTION_SIZE, device=device)
        self.mean = torch.empty_like(self.action)
        self.log_prob = torch.empty(*shape, device=device)
        self.reward = torch.empty_like(self.log_prob)
        self.done = torch.empty(*shape, dtype=torch.bool, device=device)

    @torch.no_grad()
    def collect(self, env, state, actor, device):
        final_observations = []
        reward_metrics = {name: torch.zeros(()) for name in state.reward_terms}
        endings = torch.zeros(3)
        for t in range(len(self.reward)):
            # Store the exact actor input and raw action used to score the behavior policy.
            policy_obs = state.obs.policy.to(device)
            self.proprio[t].copy_(policy_obs[:, :STATE_SIZE])
            # StudentEnv already quantizes normalized camera frames to fp16.
            self.depth[t].copy_(policy_obs[:, STATE_SIZE:])
            self.value_obs[t].copy_(state.obs.value)
            distribution = actor.distribution(policy_obs)
            action = distribution.sample()
            self.action[t].copy_(action)
            self.mean[t].copy_(distribution.loc)
            self.log_prob[t].copy_(distribution.log_prob(action).sum(-1))
            state = env.step(action.cpu())
            self.reward[t].copy_(state.reward)
            self.done[t].copy_(state.done)
            terminal = state.final_obs
            if terminal is not None:
                final_observations.append((t, terminal.env_ids, terminal.obs.value))
            for name, total in reward_metrics.items():
                total.add_(state.reward_terms[name].mean())
            endings[0] += state.terminated.sum()
            endings[1] += state.metrics["episode_clip_end"].sum()
            endings[2] += state.metrics["episode_timeout"].sum()

        metrics = {f"reward/{name}": float(total / len(self.reward)) for name, total in reward_metrics.items()}
        metrics.update(
            {
                "rollout/mean_reward": float(self.reward.mean()),
                "rollout/terminations": float(endings[0]),
                "rollout/clip_ends": float(endings[1]),
                "rollout/timeouts": float(endings[2]),
                "curriculum/hand_contact_weight": float(state.metrics["hand_contact_weight"]),
                "curriculum/start_at_frame_zero_prob": float(env.command_terms["motion"].start_at_timestep_zero_prob),
            }
        )
        return state, final_observations, metrics

    @torch.no_grad()
    def targets(self, critic, final_value_obs, final_observations, device):
        value_obs = self.value_obs.flatten(0, 1)
        critic.accumulate_observations(value_obs)
        values = torch.cat([critic(batch) for batch in value_obs.split(8192)]).view_as(self.reward)
        last_value = critic(final_value_obs.to(device))
        bootstrap = torch.zeros_like(self.reward)
        for t, ids, obs in final_observations:
            bootstrap[t, ids.to(device)] = critic(obs.to(device))
        advantage = generalized_advantage(self.reward, self.done, values, last_value, bootstrap)
        returns = advantage + values
        flat_advantage = advantage.flatten()
        variance, mean = _batch_stats(flat_advantage)
        normalized = (flat_advantage - mean.float()) / variance.float().sqrt().clamp_min(1e-8)
        return normalized, returns.flatten()

    def share_memory(self) -> None:
        for tensor in vars(self).values():
            tensor.share_memory_()

    def copy_from(self, source) -> None:
        for name, tensor in vars(self).items():
            tensor.copy_(getattr(source, name))


def generalized_advantage(rewards, done, values, last_value, bootstrap, gamma=0.99, lam=0.95):
    """Use the final pre-reset value at truncations and stop GAE at every episode boundary."""
    advantages = torch.empty_like(rewards)
    gae = torch.zeros_like(last_value)
    next_value = last_value
    for t in range(len(rewards) - 1, -1, -1):
        continuing = ~done[t]
        delta = rewards[t] + gamma * (bootstrap[t] + continuing * next_value) - values[t]
        gae = delta + gamma * lam * continuing * gae
        advantages[t] = gae
        next_value = values[t]
    return advantages


@torch.no_grad()
def _policy_kl(actor, proprio, depth, old_mean, old_std) -> float:
    total = torch.zeros((), device=proprio.device)
    for state, image, mean in zip(proprio.split(1024), depth.split(1024), old_mean.split(1024), strict=True):
        behavior = Normal(mean, old_std, validate_args=False)
        candidate = actor.distribution(torch.cat((state, image.float()), dim=1))
        total += kl_divergence(behavior, candidate).sum(-1).clamp_min(0).sum()
    return float(_mean_across_learners(total / len(proprio)))


def _synchronize_gradients(module: nn.Module) -> None:
    if dist.is_initialized():
        gradients = [p.grad for p in module.parameters() if p.grad is not None]
        flat = _mean_across_learners(torch.cat([grad.flatten() for grad in gradients]))
        for grad, averaged in zip(gradients, flat.split([grad.numel() for grad in gradients]), strict=True):
            grad.copy_(averaged.view_as(grad))


@torch.no_grad()
def _kl_checked_actor_step(actor, optimizer, actor_input, behavior, cutoff):
    """Retry the same gradient with restored Adam moments when a candidate is too large."""
    actor_state = deepcopy(actor.state_dict())
    optimizer_state = deepcopy(optimizer.state_dict())
    learning_rate = optimizer.param_groups[0]["lr"]
    rejected = 0
    for _ in range(8):
        optimizer.param_groups[0]["lr"] = learning_rate
        optimizer.step()
        actor.log_std.clamp_(log(MIN_STD), log(MAX_STD))
        candidate = actor.distribution(actor_input)
        kl = float(_mean_across_learners(kl_divergence(behavior, candidate).sum(-1).clamp_min(0).mean()))
        if isfinite(kl) and kl <= cutoff:
            return True, rejected
        rejected += 1
        actor.load_state_dict(actor_state)
        optimizer.load_state_dict(deepcopy(optimizer_state))
        if learning_rate <= 1e-6:
            break
        factor = min(0.5, max(0.05, 0.8 * sqrt(cutoff / kl))) if isfinite(kl) else 0.1
        learning_rate = max(1e-6, learning_rate * factor)
    optimizer.param_groups[0]["lr"] = learning_rate
    return False, rejected


def update_ppo(
    spec,
    actor,
    critic,
    actor_optimizer,
    critic_optimizer,
    rollout,
    old_std,
    advantages,
    returns,
    warmup,
    *,
    allow_lr_increase=True,
):
    proprio = rollout.proprio.flatten(0, 1)
    depth = rollout.depth.flatten(0, 1)
    value_obs = rollout.value_obs.flatten(0, 1)
    actions = rollout.action.flatten(0, 1)
    old_mean = rollout.mean.flatten(0, 1)
    old_log_prob = rollout.log_prob.flatten()
    totals = torch.zeros(3, device=proprio.device)
    actor_updates = critic_updates = 0
    rejected_steps = 0
    actor_active = not warmup
    guarded = not spec.standard_kl_schedule
    cutoff = 2 * spec.desired_kl
    if actor_active:
        old_actor = deepcopy(actor.state_dict())
        old_optimizer = deepcopy(actor_optimizer.state_dict())
    for _ in range(spec.epochs):
        order = torch.randperm(len(returns), device=proprio.device)
        for ids in order.tensor_split(spec.minibatches):
            if actor_active:
                actor_input = torch.cat((proprio[ids], depth[ids].float()), dim=1)
                distribution = actor.distribution(actor_input)
                behavior = Normal(old_mean[ids], old_std, validate_args=False)
                if guarded:
                    with torch.no_grad():
                        kl = kl_divergence(behavior, distribution).sum(-1).clamp_min(0).mean()
                        actor_active = bool(_mean_across_learners(kl) <= cutoff)
                if actor_active:
                    ratio = (distribution.log_prob(actions[ids]).sum(-1) - old_log_prob[ids]).exp()
                    clipped = ratio.clamp(1 - spec.clip, 1 + spec.clip)
                    policy_loss = -torch.minimum(ratio * advantages[ids], clipped * advantages[ids]).mean()
                    actor_optimizer.zero_grad(set_to_none=True)
                    policy_loss.backward()
                    _synchronize_gradients(actor)
                    nn.utils.clip_grad_norm_(actor.parameters(), 1.0, error_if_nonfinite=True)
                    if guarded:
                        actor_optimizer.step()
                        with torch.no_grad():
                            actor.log_std.clamp_(log(MIN_STD), log(MAX_STD))
                    else:
                        actor_active, rejected = _kl_checked_actor_step(
                            actor, actor_optimizer, actor_input, behavior, cutoff
                        )
                        rejected_steps += rejected
                    if actor_active:
                        with torch.no_grad():
                            totals[0] += policy_loss
                            totals[2] += ((ratio - 1).abs() > spec.clip).float().mean()
                        actor_updates += 1

            value_loss = (critic(value_obs[ids]) - returns[ids]).square().mean()
            critic_optimizer.zero_grad(set_to_none=True)
            value_loss.backward()
            _synchronize_gradients(critic)
            nn.utils.clip_grad_norm_(critic.parameters(), 1.0, error_if_nonfinite=True)
            critic_optimizer.step()
            totals[1] += value_loss.detach()
            critic_updates += 1

    policy_loss, value_loss, clip_fraction = _mean_across_learners(totals).tolist()
    candidate_kl = _policy_kl(actor, proprio, depth, old_mean, old_std) if actor_updates else 0.0
    adjusted_lr = actor_optimizer.param_groups[0]["lr"]
    rolled_back = actor_updates > 0 and (not isfinite(candidate_kl) or candidate_kl > cutoff)
    if rolled_back:
        actor.load_state_dict(old_actor)
        actor_optimizer.load_state_dict(old_optimizer)
    group = actor_optimizer.param_groups[0]
    if not warmup and not guarded:
        if rolled_back:
            group["lr"] = max(1e-6, adjusted_lr / 1.5)
        elif allow_lr_increase and not rejected_steps and candidate_kl < spec.desired_kl / 2:
            group["lr"] = min(1e-2, adjusted_lr * 1.5)
    elif not warmup:
        if rolled_back or not actor_active or candidate_kl > spec.desired_kl:
            factor = max(0.1, min(2 / 3, sqrt(spec.desired_kl / candidate_kl))) if candidate_kl > 0 else 0.1
            group["lr"] = max(min(1e-7, spec.actor_lr), group["lr"] * factor)
        elif candidate_kl < spec.desired_kl / 2:
            group["lr"] = min(spec.actor_lr, group["lr"] * 1.5)
    return {
        "ppo/policy_loss": policy_loss / max(1, actor_updates),
        "ppo/value_loss": value_loss / critic_updates,
        "ppo/kl": 0.0 if rolled_back else candidate_kl,
        "ppo/candidate_kl": candidate_kl if isfinite(candidate_kl) else 0.0,
        "ppo/clip_fraction": clip_fraction / max(1, actor_updates),
        "ppo/actor_updates": 0 if rolled_back else actor_updates,
        "ppo/actor_kl_stop": float(not warmup and not actor_active),
        "ppo/actor_rollback": float(rolled_back),
        "ppo/rejected_actor_steps": rejected_steps,
        "ppo/actor_lr": group["lr"],
        "ppo/critic_lr": critic_optimizer.param_groups[0]["lr"],
        "ppo/mean_action_std": float(actor.log_std.detach().exp().mean()),
    }


@torch.no_grad()
def evaluate_ppo_checkpoint(
    checkpoint: Path,
    motion: Path,
    trials: int,
    device: torch.device,
    *,
    box_xy=0.0,
    distill_box_dr=False,
    distill_only=False,
    box_xy_bounds=None,
    box_yaw=0.0,
    box_friction_ranges=None,
) -> dict:
    """Benchmark deterministic box carry from frame zero under fixed and randomized reset conditions."""
    cuda_devices = (
        [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    )
    report = {}
    conditions = []
    if not distill_only:
        conditions.extend((("fixed_box_clean", 0.0, 0.0, 0.0, True), ("fixed_box_noisy", 0.0, 0.0, 1.0, True)))
        if box_xy:
            conditions.extend((("xy_dr_clean", box_xy, 0.0, 0.0, True), ("xy_dr_noisy", box_xy, 0.0, 1.0, True)))
    if distill_box_dr or distill_only or box_xy_bounds is not None:
        conditions.append(("distill_dr_noisy", max(abs(XY_LOW[0]), XY_HIGH[0]), YAW_DEG, 1.0, False))
    if box_xy_bounds is not None:
        conditions.append(("expanded_dr_noisy", 0.0, box_yaw, 1.0, False))
    with torch.random.fork_rng(devices=cuda_devices), _teacher_options(motion):
        for condition, xy, yaw, strength, symmetric in conditions:
            rows = []
            expanded = condition == "expanded_dr_noisy"
            for start in range(0, trials, 32):
                rows.extend(
                    evaluate_batch(
                        min(32, trials - start),
                        1001 + start,
                        device,
                        None,
                        checkpoint,
                        xy,
                        yaw,
                        False,
                        noise_strength=strength,
                        unfiltered=True,
                        symmetric_box=symmetric,
                        box_xy_bounds=box_xy_bounds if expanded else None,
                        box_friction_ranges=box_friction_ranges if expanded else None,
                    )
                )
            stats = _summarize(rows)
            report[condition] = {"student": stats}
            if expanded:
                for axis, side, index, inside in (
                    ("x", "negative_outer", 0, lambda v: v < -0.10),
                    ("x", "positive_outer", 0, lambda v: v > 0.10),
                    ("y", "far_outer", 1, lambda v: v < -0.10),
                ):
                    group = [row for row in rows if inside(row["initial_box_xy_offset_m"][index])]
                    if group:
                        report[f"{condition}_{axis}_{side}"] = {"student": _summarize(group)}
            print(f"{condition} {stats['successes']}/{stats['count']} carry successes", flush=True)
    return report


def _save(path: Path, checkpoint: dict) -> None:
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}-", delete=False) as file:
        temp = Path(file.name)
    try:
        torch.save(checkpoint, temp)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def _collect_rank(spec, device, connection, shared_actor, step, cpus):
    os.sched_setaffinity(0, cpus)
    torch.set_num_threads(2)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    torch.manual_seed(spec.seed + step)
    env = make_ppo_env(spec, device)
    action_space = make_student(env)
    for name in ("center", "half_range"):
        torch.testing.assert_close(getattr(shared_actor.student, name), getattr(action_space, name), rtol=0, atol=1e-6)
    policy_size = env.observation_spec.policy.space.shape[0]
    value_size = env.observation_spec.value.space.shape[0]
    _set_curriculum(env, spec, step)
    state = env.init_state()
    connection.send((policy_size, value_size))
    shared_rollout = connection.recv()
    rollout = PpoRollout(spec, value_size, device) if device.type == "cuda" else shared_rollout
    actor = deepcopy(shared_actor).to(device).eval()
    while (iteration := connection.recv()) is not None:
        actor.load_state_dict(shared_actor.state_dict())
        _set_curriculum(env, spec, iteration)
        state, endings, metrics = rollout.collect(env, state, actor, device)
        if rollout is not shared_rollout:
            shared_rollout.copy_from(rollout)
        connection.send((state.obs.value, endings, metrics))


class _Collector:
    """Exchange one synchronized rollout with a collector on the learner's GPU."""

    def __init__(self, spec, device, actor, step, cpus):
        context = mp.get_context("spawn")
        self.weights = deepcopy(actor).cpu().share_memory()
        self.connection, child = context.Pipe()
        self.process = context.Process(target=_collect_rank, args=(spec, device, child, self.weights, step, cpus))
        self.process.start()
        child.close()
        try:
            self.policy_size, self.value_size = self.connection.recv()
            self.rollout = PpoRollout(spec, self.value_size, torch.device("cpu"))
            self.rollout.share_memory()
            self.connection.send(self.rollout)
        except BaseException:
            self.close()
            raise

    def collect(self, iteration, actor, rollout, device):
        self.weights.load_state_dict(actor.state_dict())
        self.connection.send(iteration)
        final_value_obs, endings, metrics = self.connection.recv()
        rollout.copy_from(self.rollout)
        averaged = _mean_across_learners(torch.tensor(list(metrics.values()), device=device)).tolist()
        summed = {"rollout/terminations", "rollout/clip_ends", "rollout/timeouts"}
        for key, value in zip(metrics, averaged, strict=True):
            metrics[key] = value * dist.get_world_size() if key in summed else value
        return final_value_obs, endings, metrics

    def close(self):
        try:
            self.connection.send(None)
        except (BrokenPipeError, OSError):
            pass
        finally:
            self.connection.close()
        self.process.join(timeout=10)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join()


def _train_rank(rank: int, spec: PpoFinetuneSpec, rendezvous: str | None, cpus: tuple[int, ...]) -> None:
    if rendezvous is None:
        _train(spec, rank, None)
        return

    per_rank = len(cpus) // spec.learners
    group = cpus[rank * per_rank : (rank + 1) * per_rank]
    learner_count = min(4, max(1, len(group) // 4))
    os.sched_setaffinity(0, group[:learner_count])
    torch.set_num_threads(min(learner_count, 2))
    device = torch.device(f"cuda:{rank}" if spec.device == "cuda" else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    print(
        f"PPO rank {rank}: {device}, {learner_count} learner CPUs, {len(group) - learner_count} collector CPUs",
        flush=True,
    )
    dist.init_process_group(
        "nccl" if device.type == "cuda" else "gloo", init_method=rendezvous, rank=rank, world_size=spec.learners
    )
    try:
        _train(spec, rank, group[learner_count:])
    finally:
        dist.destroy_process_group()


def train_ppo(spec: PpoFinetuneSpec) -> Path:
    latest = spec.out / "ppo.pt"
    if latest.exists() and (spec.resume is None or spec.resume.resolve() != latest.resolve()):
        raise FileExistsError(f"Use a fresh --out directory or resume from {latest}.")
    if spec.learners == 1:
        _train_rank(0, spec, None, ())
    else:
        if spec.device not in ("cpu", "cuda"):
            raise ValueError("Use --device cuda or cpu with two learners.")
        if spec.device == "cuda" and torch.cuda.device_count() < spec.learners:
            raise ValueError("Two CUDA learners need two visible GPUs.")
        cpus = tuple(sorted(os.sched_getaffinity(0)))
        if spec.worker_cpus:
            if len(cpus) < spec.worker_cpus:
                raise ValueError(f"Requested {spec.worker_cpus} CPUs but affinity exposes only {len(cpus)}.")
            cpus = cpus[: spec.worker_cpus]
        if len(cpus) < 2 * spec.learners:
            raise ValueError("Each learner and collector needs a CPU.")
        with TemporaryDirectory(prefix="sbto005-ppo-ddp-") as directory:
            mp.spawn(_train_rank, args=(spec, f"file://{directory}/rendezvous", cpus), nprocs=spec.learners)
    return latest


def _train(spec: PpoFinetuneSpec, rank: int, collector_cpus: tuple[int, ...] | None) -> None:
    checkpoint = torch.load(spec.resume or spec.init_policy, map_location="cpu", weights_only=True)
    step = env_steps = 0
    if spec.resume is not None:
        if checkpoint.get("stage") != "ppo":
            raise ValueError("--resume requires a PPO checkpoint. Use --init-policy for DAgger weights.")
        step, env_steps = checkpoint["step"], checkpoint["env_steps"]
        if spec.iters <= step:
            raise ValueError(f"--iters must exceed the resumed iteration ({step}).")
    latest = spec.out / "ppo.pt"
    new_run = not latest.exists()
    distributed = collector_cpus is not None
    device = torch.device(f"cuda:{rank}" if distributed and spec.device == "cuda" else spec.device)
    torch.manual_seed(spec.seed + step)
    shard = replace(spec, envs=spec.envs // spec.learners, seed=spec.seed + 10_007 * rank, learners=1)
    collector = None
    if distributed:
        weights = checkpoint["student"]
        center, scale = weights["center"], weights["half_range"]
        student = Student(center - scale, center + scale)
        student.load_state_dict(weights)
        student.to(device)
    else:
        env = make_ppo_env(shard, device)
        student = load_student(env, checkpoint, device)
    actor = PpoStudentActor(student, spec.init_std, freeze_cnn=spec.freeze_cnn)
    if spec.resume is not None:
        with torch.no_grad():
            actor.log_std.copy_(checkpoint["log_std"])
    if not distributed:
        policy_size = env.observation_spec.policy.space.shape[0]
        value_size = env.observation_spec.value.space.shape[0]
        _set_curriculum(env, spec, step)
        state = env.init_state()
    else:
        collector = _Collector(shard, device, actor, step, collector_cpus)
        policy_size, value_size = collector.policy_size, collector.value_size
    critic = PrivilegedValueNet(value_size).to(device)
    actor_optimizer = torch.optim.Adam(actor.parameters(), lr=spec.actor_lr)
    critic_optimizer = torch.optim.Adam(critic.parameters(), lr=spec.critic_lr)
    if spec.resume is not None:
        critic.load_state_dict(checkpoint["critic"])
        actor_optimizer.load_state_dict(checkpoint["actor_optimizer"])
        critic_optimizer.load_state_dict(checkpoint["critic_optimizer"])
        if spec.actor_lr != checkpoint["spec"]["actor_lr"]:
            actor_optimizer.param_groups[0]["lr"] = spec.actor_lr
        if spec.critic_lr != checkpoint["spec"]["critic_lr"]:
            critic_optimizer.param_groups[0]["lr"] = spec.critic_lr
    del checkpoint

    if distributed:
        # Initial model parameters must match, while shuffling is independent per rank.
        for param in critic.state_dict().values():
            dist.broadcast(param, src=0)
        torch.manual_seed(shard.seed + step)
    rollout = PpoRollout(shard, value_size, device)
    config = asdict(spec)
    for key in ("motion", "init_policy", "out", "resume"):
        if config[key] is not None:
            config[key] = str(config[key])
    if rank == 0:
        spec.out.mkdir(parents=True, exist_ok=True)
        (spec.out / "metadata.json").write_text(json.dumps(config, indent=2) + "\n")
    metrics = MetricsLogger.from_env(spec.out) if rank == 0 else MetricsLogger.disabled()
    training_log = TrainingLogger(spec.out, metrics)

    def save_and_evaluate(iteration, *, evaluate):
        numbered = spec.out / f"ppo-{iteration}.pt"
        payload = {
            "stage": "ppo",
            "step": iteration,
            "env_steps": env_steps,
            "student": actor.student.state_dict(),
            "log_std": actor.log_std.detach(),
            "critic": critic.state_dict(),
            "actor_optimizer": actor_optimizer.state_dict(),
            "critic_optimizer": critic_optimizer.state_dict(),
            "spec": config,
        }
        _save(numbered, payload)
        _save(latest, payload)
        training_log.event("checkpoint_saved", iteration, path=str(numbered))
        if evaluate:
            report = evaluate_ppo_checkpoint(
                numbered,
                spec.motion,
                spec.eval_trials,
                device,
                box_xy=0.05 if spec.distill_box_dr else spec.box_xy,
                distill_box_dr=spec.distill_box_dr,
                box_xy_bounds=spec.box_xy_bounds,
                box_yaw=spec.box_yaw,
                box_friction_ranges=spec.box_friction_ranges,
            )
            (spec.out / f"eval-{iteration}.json").write_text(json.dumps(report, indent=2) + "\n")
            training_log.scalars(evaluation_scalars(report), iteration, env_steps=env_steps)

    try:
        metrics.run(
            "running",
            env_name=TASK,
            algo="ppo_finetune",
            train_backend="torch",
            seed=spec.seed,
            primary_axis="env_steps",
            total_steps=env_steps + (spec.iters - step) * spec.envs * spec.steps,
            num_envs=spec.envs,
            run_dir=str(spec.out),
        )
        if rank == 0:
            print(
                f"SBTO005 PPO: {spec.envs} environments, {policy_size} policy / {value_size} critic inputs, "
                f"{spec.learners} collectors and {spec.learners} learners, "
                f"{spec.hand_contact_reward} contact weight {spec.hand_contact_weight:g}/hand, "
                f"starting at iteration {step}",
                flush=True,
            )
        evaluate = bool(spec.eval_interval and spec.eval_trials)
        if rank == 0 and (step == 0 or (new_run and (spec.distill_box_dr or spec.box_xy_bounds is not None))):
            save_and_evaluate(step, evaluate=evaluate)
        for iteration in range(step + 1, spec.iters + 1):
            started = perf_counter()
            # The incoming observation was produced at the previous iteration's setting.
            # Advance both schedules before stepping so new observations use the new noise.
            noise = spec.depth_noise(iteration)
            warmup = iteration <= spec.warmup_iters
            old_std = actor.log_std.detach().exp()
            if collector is None:
                _set_curriculum(env, spec, iteration)
                state, endings, scalars = rollout.collect(env, state, actor, device)
                final_value_obs = state.obs.value
            else:
                final_value_obs, endings, scalars = collector.collect(iteration, actor, rollout, device)
            advantages, returns = rollout.targets(critic, final_value_obs, endings, device)
            scalars.update(
                update_ppo(
                    spec,
                    actor,
                    critic,
                    actor_optimizer,
                    critic_optimizer,
                    rollout,
                    old_std,
                    advantages,
                    returns,
                    warmup,
                    allow_lr_increase=iteration > spec.warmup_iters + spec.actor_lr_settle_iters,
                )
            )
            env_steps += spec.envs * spec.steps
            scalars.update(
                {
                    "curriculum/depth_noise": noise,
                    "ppo/critic_warmup": float(warmup),
                    "rollout/env_steps_per_second": spec.envs * spec.steps / (perf_counter() - started),
                }
            )
            if spec.distill_box_dr or spec.box_xy_bounds is not None:
                low, high = spec.box_xy_bounds or (XY_LOW, XY_HIGH)
                scalars.update(
                    {
                        "curriculum/box_x_low_m": low[0],
                        "curriculum/box_x_high_m": high[0],
                        "curriculum/box_y_low_m": low[1],
                        "curriculum/box_y_high_m": high[1],
                        "curriculum/box_yaw_deg": YAW_DEG if spec.distill_box_dr else spec.box_yaw,
                    }
                )
            else:
                scalars["curriculum/box_xy_m"] = spec.box_xy_at(iteration)
            if rank == 0:
                training_log.scalars(scalars, iteration, env_steps=env_steps)
            if rank == 0 and (iteration == step + 1 or iteration == spec.iters or iteration % 10 == 0):
                box_range = spec.box_xy_bounds or (
                    (XY_LOW, XY_HIGH) if spec.distill_box_dr else spec.box_xy_at(iteration)
                )
                print(
                    f"iteration {iteration}/{spec.iters} reward={scalars['rollout/mean_reward']:.4f} "
                    f"value_loss={scalars['ppo/value_loss']:.4f} KL={scalars['ppo/kl']:.6f} "
                    f"actor_updates={scalars['ppo/actor_updates']} depth_noise={noise:.3f} "
                    f"box_xy_m={box_range}",
                    flush=True,
                )
            eval_due = evaluate and (iteration % spec.eval_interval == 0 or iteration == spec.iters)
            if rank == 0 and (eval_due or iteration % spec.checkpoint_interval == 0 or iteration == spec.iters):
                save_and_evaluate(iteration, evaluate=eval_due)
    except KeyboardInterrupt:
        metrics.run("killed")
        raise
    except Exception as exc:
        metrics.run("failed", reason=f"{type(exc).__name__}: {exc}")
        raise
    else:
        metrics.run("finished")
    finally:
        if collector is not None:
            collector.close()
        training_log.close()
        metrics.close()
        metrics.join(EXIT_TIMEOUT)
