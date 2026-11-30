# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""The exported SBTO005 policy and its single-clip reference clock."""

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

PERIOD = 0.02


class TrackingPolicy:
    def __init__(self, bundle: Path):
        self.config = json.loads((bundle / "deployment.json").read_text())
        with np.load(bundle / "motion.npz", allow_pickle=False) as archive:
            self.motion = dict(archive)
        config = self.config
        if (
            config["task"] != "g1-29dof-wbt-largebox-sbto005-student"
            or config["state_terms"]
            != ["motion_joint", "motion_ref_ori_b", "base_ang_vel", "dof_pos", "dof_vel", "actions"]
            or int(self.motion["fps"]) != round(1 / PERIOD)
            or list(self.motion["joint_names"]) != config["joints"]
        ):
            raise ValueError("Expected the 50 Hz SBTO005 visual student and its matching reference")
        self.frames = len(self.motion["joint_pos"])
        params = config["joint_config"]
        self.default = np.asarray(params["default"], dtype=np.float32)
        self.scale = np.asarray(params["scale"], dtype=np.float32)
        self.action_limits = np.asarray(params["action_limits"], dtype=np.float32)
        self.target_limits = np.asarray(params["target_limits"], dtype=np.float32)
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(bundle / "policy.onnx"), options, providers=["CPUExecutionProvider"])
        shapes = (
            {n.name: n.shape for n in self.session.get_inputs()},
            {n.name: n.shape for n in self.session.get_outputs()},
        )
        if shapes != (config["inputs"], config["outputs"]):
            raise ValueError(f"ONNX does not match deployment.json: {shapes}")
        self.recurrent = "h_in" in config["inputs"]
        self.reset()

    def reset(self):
        self.tick = 0
        self.h = np.zeros((1, 1, 256), dtype=np.float32)

    @property
    def ref(self):
        return min(self.tick, self.frames - 1)

    @property
    def holding(self):
        return self.tick >= self.frames

    def infer(self, state, depth):
        if not np.isfinite(state).all():
            raise RuntimeError("Non-finite policy state")
        if self.recurrent:
            output, hidden = self.session.run(
                ["action", "h_out"], {"obs_prop": state.reshape(1, 154), "depth": depth, "h_in": self.h}
            )
            if not np.isfinite(output).all() or not np.isfinite(hidden).all():
                self.reset()
                raise RuntimeError("Non-finite recurrent policy output")
            action = output[0]
            self.h = hidden
        else:
            action = self.session.run(["actions"], {"state": state.reshape(1, 154), "depth": depth})[0][0]
        if not np.isfinite(action).all():
            raise RuntimeError("Non-finite policy action")
        return np.clip(action, *self.action_limits)

    def target(self, action):
        return np.clip(self.default + action * self.scale, *self.target_limits)

    def advance(self):
        self.tick += 1
