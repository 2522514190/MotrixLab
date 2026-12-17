# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Expose the mxlab train entry point at MotrixLabFlow's default script path."""

if __name__ == "__main__":
    from motrix_rl.commands.train import main

    main()
