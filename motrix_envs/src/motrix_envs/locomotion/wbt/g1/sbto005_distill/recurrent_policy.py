# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Stateful, deterministic depth student; hidden state is an explicit contract."""

import torch
from torch import nn

from motrix_envs.locomotion.wbt.g1.sbto005_distill.policy import ACTION_SIZE, STATE_SIZE

ARCHITECTURE = "sbto005_cnn_gru_v1"
HIDDEN_SIZE = 256


class RecurrentStudent(nn.Module):
    def __init__(self, low: torch.Tensor, high: torch.Tensor):
        super().__init__()
        self.register_buffer("center", (high + low) / 2)
        self.register_buffer("half_range", (high - low) / 2)
        self.register_buffer("state_mean", torch.zeros(STATE_SIZE))
        self.register_buffer("state_scale", torch.ones(STATE_SIZE))
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 16, 4, stride=2),
            nn.ELU(),
            nn.Conv2d(16, 32, 4, stride=2),
            nn.ELU(),
            nn.Conv2d(32, 32, 3),
            nn.ELU(),
        )
        y, x = torch.meshgrid(torch.linspace(-1.0, 1.0, 8), torch.linspace(-1.0, 1.0, 12), indexing="ij")
        self.register_buffer("coordinates", torch.stack((x.flatten(), y.flatten()), dim=-1))
        self.global_depth = nn.Sequential(nn.AdaptiveAvgPool2d((2, 2)), nn.Flatten(), nn.Linear(128, 32))
        self.proprio = nn.Sequential(nn.Linear(STATE_SIZE, 128), nn.LayerNorm(128), nn.ELU())
        self.gru = nn.GRU(224, HIDDEN_SIZE, batch_first=True)
        self.head = nn.Sequential(nn.Linear(HIDDEN_SIZE, 128), nn.ELU(), nn.Linear(128, ACTION_SIZE), nn.Tanh())

    def encode(self, state: torch.Tensor, depth: torch.Tensor) -> torch.Tensor:
        state = ((state - self.state_mean) / self.state_scale).clamp(-10.0, 10.0)
        features = self.cnn(depth)
        keypoints = (features.flatten(2).softmax(-1) @ self.coordinates).flatten(1)
        return torch.cat((self.proprio(state), keypoints, self.global_depth(features)), -1)

    def forward(self, obs_prop: torch.Tensor, depth: torch.Tensor, h_in: torch.Tensor):
        features = self.encode(obs_prop, depth).unsqueeze(1)
        output, h_out = self.gru(features, h_in)
        return self.head(output[:, 0]) * self.half_range + self.center, h_out

    @torch.jit.export
    def sequence(
        self, state: torch.Tensor, depth: torch.Tensor, h: torch.Tensor, done: torch.Tensor, valid: torch.Tensor
    ):
        """[B,T,...]; done[t] clears h before t+1, invalid prefix steps leave h unchanged.

        Return the hidden state *after* the last done mask, suitable for the next
        observation (forward returns h before that external episode reset).
        """
        batch, steps = state.shape[:2]
        features = self.encode(state.flatten(0, 1), depth.flatten(0, 1)).reshape(batch, steps, -1)
        actions = torch.jit.annotate(list[torch.Tensor], [])
        for t in range(steps):
            output, candidate = self.gru(features[:, t : t + 1], h)
            h = torch.where(valid[:, t].reshape(1, -1, 1), candidate, h)
            actions.append(self.head(output[:, 0]) * self.half_range + self.center)
            h = h * (~(done[:, t] & valid[:, t])).reshape(1, -1, 1)
        return torch.stack(actions, 1), h


def from_checkpoint(checkpoint: dict) -> RecurrentStudent:
    if checkpoint.get("architecture") != ARCHITECTURE:
        raise ValueError("Expected a stateful GRU checkpoint.")
    state = checkpoint["student"]
    model = RecurrentStudent(state["center"] - state["half_range"], state["center"] + state["half_range"])
    model.load_state_dict(state)
    return model
