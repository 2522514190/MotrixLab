# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Fixed-camera depth augmentation and timestamped recurrent transport."""

import torch

from motrix_envs.locomotion.wbt.g1.sbto005_distill.camera import DEPTH, FAR, HEIGHT, WIDTH, student_depth
from motrix_envs.locomotion.wbt.g1.sbto005_distill.depth_noise import DepthNoise


class RecurrentDepth(DepthNoise):
    def __init__(self, count, device, seed):
        super().__init__(count, device, seed)
        self.next_capture = torch.zeros(count, dtype=torch.long, device=device)
        self.timestamps = torch.full((8, count), -1, dtype=torch.long, device=device)
        self.images = torch.ones((8, count, 1, HEIGHT, WIDTH), dtype=torch.float16, device=device)
        self.delivered_at = torch.full((count,), -1, dtype=torch.long, device=device)
        self.capture_count = torch.zeros(count, dtype=torch.long, device=device)
        self.repeat_steps = torch.zeros(count, dtype=torch.long, device=device)
        self.tick = 0

    def _spatial_noise(self, clean, strength):
        image, noisy = super()._spatial_noise(clean, strength)
        n = len(clean)
        y, x, h, w = self._uniform(4, n, 1, 1).unbind(0)
        rect = (self._height - (0.6 + 0.4 * y) * HEIGHT).abs() < (0.10 + 0.15 * h) * HEIGHT / 2
        rect = rect & ((self._width - x * WIDTH).abs() < (0.2 + 0.3 * w) * WIDTH / 2)
        eligible = (self._height >= 0.6 * HEIGHT) & (clean[:, 0] * FAR < 0.35)
        mask = rect & eligible & (self._uniform(n, 1, 1) < 0.3 * strength)
        return image.masked_fill(mask[:, None], 1.0), noisy

    @torch.no_grad()
    def observe(self, env, fresh, strength):
        """Capture once per refresh, then deliver monotonically timestamped frames."""
        rows = fresh.to(self.device)
        if len(fresh):
            self.timestamps[:, rows] = -1
            self.delivered_at[rows] = -1
            self.next_capture[rows] = self.tick
            self._delivered[rows] = 1
        due = self.next_capture <= self.tick
        if due.any():
            # The ordinary 48x64 sensor is refreshed by the environment. Only
            # selected frames cross to the GPU; initial visibility is unrestricted.
            capture_rows = torch.nonzero(due).flatten()
            raw = env.sim_data[DEPTH][capture_rows.cpu()].to(self.device)
            image, _ = self._spatial_noise(student_depth(raw), strength)
            slot = self.tick % 8
            self.images[slot, due] = image.half()
            self.timestamps[slot, due] = self.tick
            interval = 1 + (self._uniform(len(due)) < 0.5 * strength).long()
            self.next_capture[due] = self.tick + interval[due]
            self.capture_count += due
        lag = (
            (torch.randint(1, 4, self.delivered_at.shape, device=self.device, generator=self._rng) * strength)
            .floor()
            .long()
        )
        eligible = (
            (self.timestamps >= self.delivered_at[None]) & (self.timestamps >= 0) & (self.timestamps <= self.tick - lag)
        )
        candidates = torch.where(eligible, self.timestamps, -1)
        newest, slots = candidates.max(0)
        update = (newest >= 0) & (self._uniform(len(newest)) >= 0.1 * strength)
        if len(rows):
            slots[rows] = self.tick % 8
            newest[rows] = self.tick
            update[rows] = True
        previous_timestamp = self.delivered_at.clone()
        self._delivered[update] = self.images[slots[update], self._rows[update]].float()
        self.delivered_at[update] = newest[update]
        self.repeat_steps = torch.where(self.delivered_at > previous_timestamp, 0, self.repeat_steps + 1)
        age = self.tick - self.delivered_at
        self.tick += 1
        return self._delivered.half(), age
