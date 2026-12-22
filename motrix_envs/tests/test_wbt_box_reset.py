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


def test_hard_yaw_mix_preserves_mid_clip_and_selects_signed_bands():
    from motrix_env_core.math.quaternion import from_yaw

    frames = torch.tensor([0, 0, 0, 0, 1])
    extensions = {
        "object_pos_w": SimpleNamespace(data=torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])),
        "object_quat_w": SimpleNamespace(data=from_yaw(torch.tensor([0.2, -0.1]))),
        "object_lin_vel_w": SimpleNamespace(data=torch.zeros(2, 3)),
    }
    samples = iter(
        [
            torch.full((5, 2), 0.25),
            torch.full((5,), 0.5),
            torch.full((5,), 0.75),
            torch.tensor([0.1, 0.6, 0.8, 0.95, 0.95]),
        ]
    )
    ctx = SimpleNamespace(
        commands={"motion": SimpleNamespace(steps=frames[:, None], clip=SimpleNamespace(extensions=extensions))},
        rand=SimpleNamespace(uniform=lambda shape, device: next(samples)),
    )
    term = BoxResetCfg(
        body="box", initial_xy_noise=0.3, initial_yaw_noise=1.0, initial_y_range=(-0.3, -0.02), hard_yaw_mix=True
    )(None)
    writes = {
        key: torch.empty(5, 1, 4 if key == "rotation" else 3)
        for key in ("position", "rotation", "linear_velocity", "angular_velocity")
    }
    term.dispatch(ctx, torch.arange(5), writes, *canonicalize_term_args(term.args, context="box reset"))
    torch.testing.assert_close(
        writes["position"][:, 0], torch.tensor([[0.85, 1.84, 3.0]] * 3 + [[1.15, 1.84, 3.0], [4.0, 5.0, 6.0]])
    )
    torch.testing.assert_close(writes["rotation"][:, 0], from_yaw(torch.tensor([0.7, -0.675, 1.075, -0.675, -0.1])))
