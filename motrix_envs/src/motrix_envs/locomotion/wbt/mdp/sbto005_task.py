# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Physical lift and placement milestones for the SBTO 005 teacher."""

from collections.abc import Sequence
from dataclasses import dataclass

import torch

from motrix_env_core.manager.kernel_data import Map
from motrix_env_core.math.quaternion import get_euler_xyz, rotate_inverse, rotate_vector


@dataclass(eq=False)
class TaskState:
    """Per-lane latched milestones. Update exactly once per control step before scoring."""

    goal_pos: torch.Tensor
    lift_steps: torch.Tensor
    has_lifted: torch.Tensor
    place_steps: torch.Tensor
    has_placed: torch.Tensor
    pelvis_index: int
    torso_index: int
    wrist_indices: torch.Tensor
    palm_offset: torch.Tensor
    target_x: torch.Tensor
    contact_slots: torch.Tensor

    @classmethod
    def create(cls, goal_pos: torch.Tensor, n: int, body_names: Sequence[str]) -> "TaskState":
        device = goal_pos.device
        wrists = [body_names.index(f"{side}_wrist_yaw_link") for side in ("left", "right")]
        return cls(
            goal_pos=goal_pos,
            lift_steps=torch.zeros(n, dtype=torch.long, device=device),
            has_lifted=torch.zeros(n, dtype=torch.bool, device=device),
            place_steps=torch.zeros(n, dtype=torch.long, device=device),
            has_placed=torch.zeros(n, dtype=torch.bool, device=device),
            pelvis_index=body_names.index("pelvis"),
            torso_index=body_names.index("torso_link"),
            wrist_indices=torch.tensor(wrists, device=device),
            palm_offset=goal_pos.new_tensor([0.075, 0.0, 0.0]),
            target_x=goal_pos.new_tensor([0.1525, -0.1525]),
            contact_slots=torch.arange(4, device=device),
        )

    def reset(self, env_ids: torch.Tensor, object_pos: torch.Tensor) -> None:
        """Seed mid-clip resets from the actual post-reset box pose."""
        pos = object_pos[env_ids]
        placed = (self._goal_distance(pos) < 0.15) & (pos[:, 2] < 0.17)
        self.has_lifted[env_ids] = (pos[:, 2] >= 0.35) | placed
        self.has_placed[env_ids] = placed
        self.lift_steps[env_ids] = 0
        self.place_steps[env_ids] = 0

    def _goal_distance(self, pos: torch.Tensor) -> torch.Tensor:
        return torch.linalg.vector_norm(pos[:, :2] - self.goal_pos[:2], dim=-1)

    @staticmethod
    def _tilt(quat: torch.Tensor) -> torch.Tensor:
        # R_zz of the unit xyzw box quaternion.
        up_z = 1.0 - 2.0 * (quat[:, 0].square() + quat[:, 1].square())
        return up_z.clamp(-1.0, 1.0).acos()

    def update(self, sim: Map[torch.Tensor]) -> None:
        pos = sim["object_pos"]
        lifted = pos[:, 2] >= 0.39
        self.lift_steps.copy_(torch.where(lifted, self.lift_steps + 1, 0))
        self.has_lifted.logical_or_(self.lift_steps >= 5)
        placed = (
            self.has_lifted
            & (self._goal_distance(pos) < 0.15)
            & (pos[:, 2] < 0.17)
            & (torch.linalg.vector_norm(sim["object_lin_vel"], dim=-1) < 0.20)
            & (self._tilt(sim["object_quat"]) < 0.35)
        )
        self.place_steps.copy_(torch.where(placed, self.place_steps + 1, 0))
        self.has_placed.logical_or_(self.place_steps >= 10)

    def _reach(self, sim: Map[torch.Tensor], pelvis: torch.Tensor) -> torch.Tensor:
        wrists = sim["tracked_body_pos"].index_select(1, self.wrist_indices)
        wrist_quat = sim["tracked_body_quat"].index_select(1, self.wrist_indices)
        palms = wrists + rotate_vector(wrist_quat, self.palm_offset)
        box = sim["object_pos"]
        local = rotate_inverse(sim["object_quat"][:, None], palms - box[:, None])
        dx = local[..., 0] - self.target_x
        dy = local[..., 1] - local[..., 1].clamp(-0.010, 0.040)
        dz = local[..., 2] - local[..., 2].clamp(0.02, 0.09)
        d = (dx.square() + dy.square() + dz.square()).sqrt()
        palm_score = (0.5 * torch.exp(-d / 0.30) + 0.5 * torch.exp(-d / 0.08)).mean(dim=1)
        base_dist = torch.linalg.vector_norm(pelvis[:, :2] - box[:, :2], dim=-1)
        base_score = torch.exp(-(base_dist - 0.38).abs() / 0.30)
        return torch.where(~self.has_lifted & ~self.has_placed, 0.5 * (palm_score + base_score), 0.0)

    def rewards(self, sim: Map[torch.Tensor]) -> torch.Tensor:
        """Unweighted columns: reach, lift, carry, place/hold, humanoid, release."""
        pos = sim["object_pos"]
        z = pos[:, 2]
        d = self._goal_distance(pos)
        tilt = self._tilt(sim["object_quat"])
        speed = torch.linalg.vector_norm(sim["object_lin_vel"], dim=-1)
        pelvis = sim["tracked_body_pos"][:, self.pelvis_index]
        reach = self._reach(sim, pelvis)

        # Each hand reports a count followed by four [normal, tangent1, tangent2, x, y, z] slots.
        report = sim["hand_box_contact_points"].reshape(pos.shape[0], 2, -1)
        normal = report[..., 1::6].clamp_min(0.0)
        forces = torch.where(self.contact_slots < report[..., :1], normal, 0.0).sum(dim=-1)
        hold = (forces.amin(dim=1) / 2.0).clamp(0.0, 1.0)
        height = ((z - 0.14) / 0.46).clamp(0.0, 1.0)
        level = torch.exp(-tilt / 0.40)
        lift = torch.where(~self.has_placed & (d >= 0.20), hold * height * level, 0.0)

        carrying = self.has_lifted & ~self.has_placed
        air = torch.where(d >= 0.20, ((z - 0.18) / 0.18).clamp(0.0, 1.0), 1.0)
        near = torch.exp(-d / 0.15)
        goal = 0.6 * torch.exp(-d / 0.60) + 0.4 * near
        carry = torch.where(carrying, air * goal, 0.0)

        lowering = 0.5 * near * torch.exp(-(z - 0.14).clamp_min(0.0) / 0.20) * level * torch.exp(-speed / 0.25)
        at_goal = self.has_placed & (d < 0.18) & (z < 0.18) & (tilt < 0.40)
        stay = 0.8 + 0.2 * torch.exp(-(pelvis[:, 2] - 0.76).abs() / 0.15)
        place = torch.where(at_goal, stay, torch.where(carrying & (d < 0.25), lowering, 0.0))
        release = torch.where(at_goal, torch.exp(-forces.sum(dim=1) / 2.0), 0.0)

        roll, pitch, _ = get_euler_xyz(sim["tracked_body_quat"][:, self.torso_index])
        upright = torch.exp(-roll.abs() / 0.25) * torch.exp(-(-pitch).clamp_min(0.0) / 0.25)
        standing = self.has_placed | (self.has_lifted & (d > 0.25))
        posture = torch.where(standing, torch.exp(-(pelvis[:, 2] - 0.75).abs() / 0.18), 1.0)
        return torch.stack((reach, lift, carry, place, upright * posture, release), dim=1)
