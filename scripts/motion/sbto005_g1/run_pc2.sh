#!/usr/bin/env bash
# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
exec "$HOME/MotrixLab/.venv/bin/python" -u -m sbto005_g1.pc2 \
  --bundle bundle --camera ./realsense_depth --record "recordings/$(date +%Y%m%d-%H%M%S)-$$" \
  --bind 10.42.0.1 "$@"
