# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Load a frame-indexed MuJoCo trace for visual policy replay on PC2."""

import hashlib
import json
from pathlib import Path

import numpy as np
from sbto005_g1.depth import DepthFrame


def bundle_hashes(bundle: Path) -> dict[str, str]:
    return {name: hashlib.sha256((bundle / name).read_bytes()).hexdigest() for name in ("policy.onnx", "motion.npz")}


class DepthReplay:
    def __init__(self, path: Path, bundle: Path, config: dict):
        with np.load(path, allow_pickle=False) as archive:
            self.metadata = json.loads(archive["metadata"].item())
            self.depth = archive["depth"]
            self.raw = archive["raw_depth_m"]
            self.target = archive["target"]
        with np.load(bundle / "motion.npz", allow_pickle=False) as motion:
            frames = len(motion["joint_pos"])
            fps = int(motion["fps"])
        self.lens = config["camera"]
        if (
            self.metadata["schema"] != 1
            or self.metadata["bundle_hashes"] != bundle_hashes(bundle)
            or self.metadata["camera"] != self.lens
            or self.metadata["fps"] != fps
        ):
            raise ValueError("MuJoCo depth replay does not match this policy bundle")
        expected = (frames, *config["inputs"]["depth"])
        for name, value, shape in (
            ("depth", self.depth, expected),
            ("raw_depth_m", self.raw, (frames, *expected[-2:])),
            ("target", self.target, (frames, len(config["joints"]))),
        ):
            if value.shape != shape or value.dtype != np.float32 or not np.isfinite(value).all():
                raise ValueError(f"Invalid replay {name}; expected finite float32 with shape {shape}")
        if self.depth.min() < 0 or self.depth.max() > 1:
            raise ValueError("Replay policy depth must be normalized to [0, 1]")
        self.latest = self.frame(0)

    def frame(self, tick: int) -> DepthFrame:
        if not 0 <= tick < len(self.depth):
            raise IndexError(f"MuJoCo replay tick out of range: {tick}")
        return DepthFrame(tick, None, None, 1.0, self.raw[tick], self.depth[tick], "mujoco")
