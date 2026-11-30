# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from motrix_envs.locomotion.wbt.g1.sbto005_distill.recurrent_policy import RecurrentStudent
from motrix_envs.locomotion.wbt.g1.sbto005_distill.recurrent_training import SequenceBatch, update


def model():
    torch.manual_seed(93)
    return RecurrentStudent(-torch.ones(29), torch.ones(29))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.integration)])
def test_step_sequence_parity_with_nonzero_hidden_and_async_resets(device):
    from motrix_envs.locomotion.wbt.g1.sbto005_distill.recurrent_training import configure_precision

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("Requires a CUDA GPU")
    configure_precision()
    actor = model().to(device).eval()
    state, depth = torch.randn(3, 24, 154, device=device), torch.rand(3, 24, 1, 48, 64, device=device)
    h = torch.randn(1, 3, 256, device=device)
    done = torch.zeros(3, 24, dtype=torch.bool, device=device)
    done[0, [0, 8, 23]] = True
    done[1, [5, 17]] = True
    valid = torch.ones_like(done)
    valid[2, :4] = False
    with torch.no_grad():
        expected, final = actor.sequence(state, depth, h.clone(), done, valid)
        actual = []
        for t in range(24):
            action, new_h = actor(state[:, t], depth[:, t], h)
            actual.append(action)
            h = torch.where(valid[:, t].reshape(1, -1, 1), new_h, h)
            h *= (~(done[:, t] & valid[:, t])).reshape(1, -1, 1)
    torch.testing.assert_close(torch.stack(actual, 1), expected, rtol=0, atol=1e-5)
    torch.testing.assert_close(h, final, rtol=0, atol=1e-5)


def test_burnin_has_no_gradient_but_cnn_gru_and_head_learn():
    actor = model()
    batch = SequenceBatch.allocate(2, 6)
    batch.state.normal_().requires_grad_()
    batch.depth = batch.depth.float().uniform_()
    batch.action.normal_()
    batch.h_init.requires_grad_()
    batch.valid[:] = True
    loss, norm = update(actor, torch.optim.Adam(actor.parameters(), lr=3e-4), batch, 3)
    assert loss > 0 and norm > 0
    assert batch.h_init.grad is None
    assert torch.count_nonzero(batch.state.grad[:, :3]) == 0
    assert torch.count_nonzero(batch.state.grad[:, 3:]) > 0
    for module in (actor.cnn, actor.gru, actor.head):
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in module.parameters())
        assert sum(p.grad.abs().sum() for p in module.parameters()) > 0


def test_scripted_explicit_hidden_contract():
    actor = model().eval()
    script = torch.jit.script(actor)
    args = (torch.randn(2, 154), torch.rand(2, 1, 48, 64), torch.randn(1, 2, 256))
    with torch.no_grad():
        for actual, expected in zip(script(*args), actor(*args), strict=True):
            torch.testing.assert_close(actual, expected, atol=1e-5, rtol=0)


def test_depth_transport_never_reverses_time_and_reset_clears_history():
    from types import SimpleNamespace

    from motrix_envs.locomotion.wbt.g1.sbto005_distill.recurrent_depth import RecurrentDepth

    noise = RecurrentDepth(2, torch.device("cpu"), 17)
    from motrix_envs.locomotion.wbt.g1.sbto005_distill.camera import DEPTH

    env = SimpleNamespace(sim_data={DEPTH: torch.full((2, 48, 64), 0.8)})
    last = torch.full((2,), -1)
    for tick in range(80):
        fresh = (
            torch.tensor([0, 1]) if tick == 0 else torch.tensor([0]) if tick == 23 else torch.empty(0, dtype=torch.long)
        )
        frame, age = noise.observe(env, fresh, 1.0)
        assert torch.isfinite(frame).all()
        assert torch.all(noise.delivered_at >= last)
        assert torch.all(noise.delivered_at <= tick)
        if len(fresh):
            assert torch.all(age[fresh] == 0)
            assert torch.all((noise.timestamps[:, fresh] == -1) | (noise.timestamps[:, fresh] == tick))
        last = noise.delivered_at.clone()
    assert 0 < noise.capture_count.sum() < 2 * 80


def test_replay_sampling_keeps_whole_sequences_and_initial_hidden():
    source = SequenceBatch.allocate(3, 48)
    source.state[:, :, 0] = torch.arange(48)
    source.state[:, :, 1] = torch.arange(3)[:, None]
    source.h_init[0, :, 0] = torch.arange(3)
    batch = source.sample(torch.tensor([2, 0]), torch.device("cpu"))
    torch.testing.assert_close(batch.state[:, :, 0], torch.arange(48).float().repeat(2, 1))
    torch.testing.assert_close(batch.state[:, :, 1], torch.tensor([[2.0], [0.0]]).repeat(1, 48))
    torch.testing.assert_close(batch.h_init[0, :, 0], torch.tensor([2.0, 0.0]))


def test_collector_shares_proprio_and_resets_hidden_before_next_observation(monkeypatch):
    from types import SimpleNamespace

    import motrix_envs.locomotion.wbt.g1.sbto005_distill.recurrent_training as training

    teacher_inputs, student_inputs, hidden_inputs, executed = [], [], [], []

    class Env:
        num_envs = 2
        tick = 0

        def init_state(self):
            self.obs = torch.randn(2, 172)
            return SimpleNamespace(obs=SimpleNamespace(policy=self.obs), episode_steps=torch.zeros(2, dtype=torch.long))

        def step(self, action):
            executed.append(action.clone())
            self.tick += 1
            return SimpleNamespace(
                obs=SimpleNamespace(policy=torch.randn(2, 172)),
                episode_steps=torch.tensor([self.tick - 1, self.tick]),
                done=torch.tensor([self.tick == 1, False]),
            )

    class Teacher:
        def act(self, obs, deterministic):
            teacher_inputs.append(obs.clone())
            return obs[:, :29] * 0.01

    class Actor:
        def __call__(self, state, depth, h):
            student_inputs.append(state.clone())
            hidden_inputs.append(h.clone())
            return torch.full((2, 29), 0.4), h + 1

    def observe(noise, env, fresh, strength):
        noise.tick += 1
        noise.capture_count += 1
        return torch.ones(2, 1, 48, 64), torch.zeros(2, dtype=torch.long)

    monkeypatch.setattr(training, "student_terms", lambda env: torch.arange(154))
    monkeypatch.setattr(training.RecurrentDepth, "observe", observe)
    collector = training.SequenceCollector(Env(), Teacher(), Actor(), torch.device("cpu"), 3, 3, burn_in_steps=3)
    batch, _ = collector.collect(0)
    for t in range(3):
        torch.testing.assert_close(student_inputs[t], teacher_inputs[t][:, :154], rtol=0, atol=0)
        torch.testing.assert_close(batch.action[:, 3 + t], teacher_inputs[t][:, :29] * 0.01, rtol=0, atol=0)
        torch.testing.assert_close(executed[t], torch.full((2, 29), 0.4), rtol=0, atol=0)
    assert hidden_inputs[1][0, 0].count_nonzero() == 0
    torch.testing.assert_close(hidden_inputs[1][0, 1], torch.ones(256), rtol=0, atol=0)


def _distributed_update_worker(rank, rendezvous, output):
    import torch.distributed as dist

    from motrix_envs.locomotion.wbt.g1.sbto005_distill.recurrent_training import (
        sum_across_ranks,
        synchronized_digest,
    )
    from motrix_envs.locomotion.wbt.g1.sbto005_distill.training import _set_normalization

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2)
    try:
        actor = model()
        batch = SequenceBatch.allocate(4, 6)
        batch.state.normal_()
        batch.depth = batch.depth.float().uniform_()
        batch.action.normal_()
        batch.valid[:] = True
        batch.done[0, 3] = True
        local = batch.sample(torch.arange(rank * 2, rank * 2 + 2), "cpu")
        state = local.state[:, 3:].flatten(0, 1).double()
        totals = sum_across_ranks(torch.cat((state.sum(0), state.square().sum(0), state.new_tensor([len(state)]))))
        _set_normalization(actor, totals)
        optimizer = torch.optim.Adam(actor.parameters(), lr=3e-4)
        for _ in range(2):
            update(actor, optimizer, local, 3)
        synchronized_digest(actor)
        torch.save(
            dict(student=actor.state_dict(), optimizer=optimizer.state_dict(), totals=totals), output + str(rank)
        )
    finally:
        dist.destroy_process_group()


@pytest.mark.integration
def test_two_rank_gradients_normalization_and_adam_stay_identical(tmp_path):
    import torch.multiprocessing as mp

    mp.spawn(_distributed_update_worker, args=((tmp_path / "rendezvous").as_uri(), str(tmp_path / "rank")), nprocs=2)
    first, second = [torch.load(tmp_path / f"rank{r}", weights_only=True) for r in (0, 1)]
    torch.testing.assert_close(first, second, rtol=0, atol=0)
    assert first["totals"][-1] == 4 * 3
    # Compare against a single optimizer on the combined global batch. This
    # catches summed-vs-averaged gradients and clipping before synchronization.
    from motrix_envs.locomotion.wbt.g1.sbto005_distill.training import _set_normalization

    actor = model()
    batch = SequenceBatch.allocate(4, 6)
    batch.state.normal_()
    batch.depth = batch.depth.float().uniform_()
    batch.action.normal_()
    batch.valid[:] = True
    batch.done[0, 3] = True
    _set_normalization(actor, first["totals"])
    optimizer = torch.optim.Adam(actor.parameters(), lr=3e-4)
    for _ in range(2):
        update(actor, optimizer, batch, 3)
    torch.testing.assert_close(actor.state_dict(), first["student"], atol=2e-6, rtol=1e-4)


def test_initial_depth_can_be_completely_invisible_and_occluded():
    from types import SimpleNamespace

    from motrix_envs.locomotion.wbt.g1.sbto005_distill.camera import DEPTH, FAR
    from motrix_envs.locomotion.wbt.g1.sbto005_distill.recurrent_depth import RecurrentDepth

    noise = RecurrentDepth(2, torch.device("cpu"), 19)
    env = SimpleNamespace(sim_data={DEPTH: torch.full((2, 48, 64), FAR)})
    image, age = noise.observe(env, torch.arange(2), 1.0)
    torch.testing.assert_close(image, torch.ones_like(image), atol=0, rtol=0)
    assert age.count_nonzero() == 0


def test_short_burnin_retains_matching_h_init_and_episode_reset(monkeypatch):
    from types import SimpleNamespace

    from motrix_envs.locomotion.wbt.g1.sbto005_distill import recurrent_training as training

    class Env:
        num_envs = 2
        tick = 0

        def state(self):
            return SimpleNamespace(
                obs=SimpleNamespace(policy=torch.full((2, 172), float(self.tick))),
                episode_steps=torch.tensor([self.tick % 3, self.tick]),
                done=torch.tensor([self.tick % 3 == 0, False]),
            )

        def init_state(self):
            return self.state()

        def step(self, action):
            self.tick += 1
            return self.state()

    class Teacher:
        def act(self, obs, deterministic):
            return torch.zeros(2, 29)

    class Actor:
        def __call__(self, state, depth, h):
            return torch.zeros(2, 29), h + 1

    def observe(noise, env, fresh, strength):
        noise.tick += 1
        return torch.ones(2, 1, 48, 64), torch.zeros(2, dtype=torch.long)

    monkeypatch.setattr(training, "student_terms", lambda env: torch.arange(154))
    monkeypatch.setattr(training.RecurrentDepth, "observe", observe)
    collector = training.SequenceCollector(Env(), Teacher(), Actor(), "cpu", 3, 5, burn_in_steps=2)
    first, _ = collector.collect(0)
    assert first.state.shape[1] == 7
    assert not first.valid[:, :2].any()
    # The history starts at new step 3, immediately after lane 0's reset.
    torch.testing.assert_close(collector.history.h_init[0, :, 0], torch.tensor([0.0, 3.0]))
    torch.testing.assert_close(collector.history.state[:, :, 0], torch.tensor([[3.0, 4.0], [3.0, 4.0]]))
    expected = collector.h.clone()
    collector.refresh_hidden()
    torch.testing.assert_close(collector.h, expected)
    second, _ = collector.collect(1)
    torch.testing.assert_close(second.h_init[0, :, 0], torch.tensor([0.0, 3.0]))
    torch.testing.assert_close(second.state[:, :, 0], torch.arange(3, 10).float().repeat(2, 1))
    # Lane 0 resets inside the retained prefix for the next segment.
    torch.testing.assert_close(collector.history.h_init[0, :, 0], torch.tensor([2.0, 8.0]))
    expected = collector.h.clone()
    collector.refresh_hidden()
    torch.testing.assert_close(collector.h, expected)
