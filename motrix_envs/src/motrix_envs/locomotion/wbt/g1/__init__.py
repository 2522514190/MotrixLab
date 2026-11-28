# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Unitree G1 whole-body tracking tasks.

Importing a task module registers its env config and env class; these
imports exist for that registration side effect.
"""

from . import (  # noqa: F401
    backflip,
    dance,
    largebox,
    sbto005_student,  # noqa: F401  registers the student task
    sbto005_teacher,
)

__all__ = ["backflip", "dance", "largebox", "sbto005_teacher"]
