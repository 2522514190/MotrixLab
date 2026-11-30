# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Box perturbations affect compact frame-zero rows only."""

from types import SimpleNamespace

import pytest
import torch

from motrix_env_core.manager.terms import canonicalize_term_args
from motrix_envs.locomotion.wbt.mdp.sbto005_teacher import BoxResetCfg


@pytest.mark.parametrize("bounds", [None, (-0.42, -0.16), (0.13, 0.29)])
def test_box_reset_bounds_and_reference_starts(bounds):
    # Noncontiguous IDs catch accidental use of compact row indices as global IDs.
    ids = torch.tensor([1, 3, 4])
    steps = torch.tensor([[1], [0], [0], [1], [0]])
    reference = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    extensions = {
        "object_pos_w": SimpleNamespace(data=reference),
        "object_quat_w": SimpleNamespace(data=torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 2)),
        "object_lin_vel_w": SimpleNamespace(data=torch.zeros(2, 3)),
    }
    ctx = SimpleNamespace(
        commands={"motion": SimpleNamespace(steps=steps, clip=SimpleNamespace(extensions=extensions))},
        rand=SimpleNamespace(uniform=lambda shape, device: torch.full(shape, 0.25, device=device)),
    )
    term = BoxResetCfg(body="box", initial_xy_noise=0.2, initial_y_range=bounds)(None)
    # Optional bounds must remain valid manager static args in the default path.
    args = canonicalize_term_args(term.args, context="box reset")
    writes = {
        "position": torch.empty(3, 1, 3),
        "rotation": torch.empty(3, 1, 4),
        "linear_velocity": torch.empty(3, 1, 3),
        "angular_velocity": torch.empty(3, 1, 3),
    }
    term.dispatch(ctx, ids, writes, *args)
    expected = reference[steps[ids, 0]].clone()
    expected[[0, 2], 0] -= 0.1
    expected[[0, 2], 1] += -0.1 if bounds is None else bounds[0] + 0.25 * (bounds[1] - bounds[0])
    torch.testing.assert_close(writes["position"][:, 0], expected)
