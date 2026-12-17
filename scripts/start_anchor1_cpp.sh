#!/usr/bin/env bash
# Process 1: Official ArchonRobotics Anchor 1 C++ Controller (TensorRT GPU + chrt -f 10 + 500 Hz DDS)
# Decoupled from Web/D435i camera process. Listens on tcp://127.0.0.1:5559 (JSON-v1) & 5556 (pose v5).
#
# Usage:
#   bash scripts/start_anchor1_cpp.sh [INTERFACE] [--validate-only]
# Example:
#   bash scripts/start_anchor1_cpp.sh enP8p1s0 --validate-only
#   bash scripts/start_anchor1_cpp.sh enP8p1s0

set -euo pipefail

IFACE="${1:-enP8p1s0}"
if [[ $# -gt 0 ]]; then shift; fi

ANCHOR_ROOT="${ANCHOR_ROOT:-/home/unitree/anchor}"
export TensorRT_ROOT="${TensorRT_ROOT:-/usr}"
export CUDAToolkit_ROOT="${CUDAToolkit_ROOT:-/usr/local/cuda}"
export ANCHOR_PYTHON="${ANCHOR_PYTHON:-/home/unitree/.venvs/skydive-g1/bin/python}"

echo "[Anchor1-CPP] Launching official C++ hybrid controller on interface=${IFACE} (chrt -f 10, TensorRT GPU)"
exec bash "${ANCHOR_ROOT}/deploy/deploy.sh" real "${IFACE}" \
  --checkpoint "${ANCHOR_ROOT}/policy/anchor_1_release_v0" \
  --obs-architecture feedback \
  --error-source reference \
  --frame relocate \
  --controller-mode hybrid \
  --planner-file "${ANCHOR_ROOT}/artifacts/planner/motionbricks/mmm_v6_g1_fp32_trt103.onnx" \
  --planner-backend motionbricks-tensorrt \
  --publish-sparse-diagnostics \
  "$@"
