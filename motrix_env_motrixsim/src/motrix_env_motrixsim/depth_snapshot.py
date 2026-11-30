# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""True raycast views from arbitrary poses without resetting the physical world."""

import motrixsim as mtx
import numpy as np
import torch

from motrix_env_motrixsim.compiler import MotrixSimSceneCompiler


class DepthSnapshot:
    def __init__(self, backend, sensor_name):
        compiler = MotrixSimSceneCompiler()
        world = compiler.build_world(backend._scene)
        camera = next(s for s in world.sensors.raycast_camera if s.name == sensor_name)
        if camera.exclude != mtx.msd.LidarExclude.None_:
            raise ValueError("Depth snapshots require exclude='none'; use explicit geometry groups for filtering.")
        self.height, self.width = camera.height, camera.width
        # A geometry-free free body is used only in this snapshot. Native raycast
        # cameras cannot attach to mocap links. No physics step is ever run here.
        rig = mtx.msd.from_str(
            '<mujoco><worldbody><body name="snapshot_rig"><freejoint name="snapshot_pose"/>'
            '<inertial pos="0 0 0" mass=".001" diaginertia=".001 .001 .001"/>'
            '<site name="snapshot_optical"/></body></worldbody></mujoco>'
        )
        world = world.attach(rig)
        cameras = world.sensors.raycast_camera
        for item in cameras:
            if item.name == sensor_name:
                item.site = "snapshot_optical"
                fields = mtx.msd.RaycastCameraOutputFields()
                fields.depth = True
                fields.distance = fields.point = fields.normal = False
                item.returns = fields
        world.sensors.raycast_camera = [item for item in cameras if item.name == sensor_name]
        self.model = world.build()
        self.source = backend._data
        self._batches = {}
        self.sensor_name = sensor_name
        self.pose = self.model.get_body("snapshot_rig").dof_pos_range()
        # Map by body identity rather than assuming the added body's DOFs are last.
        src_q, dst_q, src_v, dst_v = [], [], [], []
        for body in backend._model.bodies:
            target = self.model.get_body(body.name)
            src_q.extend(body.get_dof_pos_indices())
            dst_q.extend(target.get_dof_pos_indices())
            src_v.extend(body.get_dof_vel_indices())
            dst_v.extend(target.get_dof_vel_indices())
        self.src_q, self.dst_q, self.src_v, self.dst_v = (
            np.asarray(ids, dtype=np.intp) for ids in (src_q, dst_q, src_v, dst_v)
        )

    def capture(self, world_poses: torch.Tensor, env_ids: torch.Tensor | None = None) -> torch.Tensor:
        """Capture metric CPU depth [K,H,W] for all or selected physical rows.

        Poses [K,7] use xyz + xyzw; their order matches env_ids. Power-of-two
        scratch batches avoid reallocating the raycaster for each refresh size.
        """
        count = self.source.shape[0] if env_ids is None else len(env_ids)
        if world_poses.shape != (count, 7):
            raise ValueError("Camera poses must have shape (selected environments, 7).")
        if count == 0:
            return torch.empty(0, self.height, self.width)
        capacity = 1 << (count - 1).bit_length()
        if capacity not in self._batches:
            data = mtx.SceneData(self.model, batch=[capacity])
            self._batches[capacity] = (data, data.dof_pos.copy(), data.dof_vel.copy())
        data, q, v = self._batches[capacity]
        rows = slice(None) if env_ids is None else env_ids.cpu().numpy()
        q[:count, self.dst_q] = self.source.dof_pos[rows][:, self.src_q]
        v[:count, self.dst_v] = self.source.dof_vel[rows][:, self.src_v]
        q[:count, self.pose] = world_poses.detach().cpu().numpy()
        data.reset(self.model, dof_pos=q, dof_vel=v, forward_kinematic=False)
        self.model.forward_kinematic(data)
        image = self.model.get_sensor_value(self.sensor_name, data)
        return torch.from_numpy(image.copy()).reshape(capacity, self.height, self.width)[:count]
