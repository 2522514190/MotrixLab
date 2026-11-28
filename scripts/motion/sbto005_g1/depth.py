# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""One D435i reader, with newest-frame delivery to the policy and preview."""

import struct
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HEADER = struct.Struct("<QQd5f")
WIDTH, HEIGHT = 848, 480
MAX_DEPTH_AGE_S = 0.15


@dataclass(frozen=True)
class DepthFrame:
    number: int
    arrival_ns: int | None
    camera_ms: float | None
    scale: float
    raw: np.ndarray
    model: np.ndarray
    source: str = "realsense"

    @property
    def age_s(self):
        if self.arrival_ns is None:
            return None
        return (time.monotonic_ns() - self.arrival_ns) / 1e9


class Camera:
    def __init__(self, executable: Path, lens):
        self.executable = executable
        self.lens = lens
        self.latest = None
        self.error = None

    def __enter__(self):
        self.process = subprocess.Popen([str(self.executable.resolve())], stdout=subprocess.PIPE)
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.process.terminate()
        try:
            self.process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        self.thread.join()
        self.process.stdout.close()

    def _read(self):
        lens = self.lens
        # The 640x480 center crop is reduced by ten. Replicate camera.aligned_ray_pixels.
        crop = (WIDTH - 10 * lens["width"]) // 2
        expected = np.array([10 * lens["fx"], 10 * lens["fy"], 10 * lens["cx"] + crop - 0.5, 10 * lens["cy"] - 0.5])
        x = crop + np.arange(lens["width"]) * 10 + 5
        y = np.arange(lens["height"]) * 10 + 5
        try:
            while header := self.process.stdout.read(HEADER.size):
                number, arrival_ns, timestamp_ms, scale, *intrinsics = HEADER.unpack(header)
                if not np.allclose(intrinsics, expected, atol=0.05, rtol=0):
                    raise ValueError(f"Depth intrinsics {intrinsics} differ from training {expected.tolist()}")
                if not np.isfinite(scale) or scale <= 0:
                    raise ValueError(f"Invalid RealSense depth scale {scale}")
                raw = np.frombuffer(self.process.stdout.read(2 * WIDTH * HEIGHT), dtype="<u2").reshape(HEIGHT, WIDTH)
                meters = raw[np.ix_(y, x)].astype(np.float32) * np.float32(scale)
                far = np.float32(lens["far"])
                meters[meters == 0] = far
                model = (np.clip(meters, lens["near"], far) / far)[None, None]
                self.latest = DepthFrame(number, arrival_ns, timestamp_ms, scale, raw, model)
            raise RuntimeError("RealSense capture exited")
        except Exception as error:
            self.error = error

    def fresh(self):
        if self.error is not None:
            raise RuntimeError(f"Depth capture failed: {self.error}") from self.error
        frame = self.latest
        if frame is not None and 0 <= frame.age_s <= MAX_DEPTH_AGE_S:
            return frame
        return None

    def wait(self, timeout_s=10):
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if (frame := self.fresh()) is not None:
                return frame
            time.sleep(0.02)
        raise TimeoutError("No fresh RealSense frame")
