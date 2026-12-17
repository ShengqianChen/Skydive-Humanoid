#!/usr/bin/env bash
# Process 2: Decoupled Skydive G1 Web Panel + RealSense D435i (Zero DDS motor writes)
# Communicates with Process 1 (official C++ Anchor 1) solely over local ZMQ 5559 / 5556.
# Runs in Skydive Safe Mode by default (hides & blocks browser STOP/Damp/Lifecycle buttons).
#
# Usage:
#   bash scripts/start_web_panel.sh [INTERFACE] [HAND_TYPE] [PORT] [EXTRA_ARGS...]
# Example:
#   bash scripts/start_web_panel.sh enP8p1s0 brainco 8765

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WEB_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PYTHON_BIN="${SKYDIVE_PYTHON:-/home/unitree/.venvs/skydive-g1/bin/python}"

IFACE="${1:-enP8p1s0}"
HAND_TYPE="${2:-brainco}"
PORT="${3:-8765}"
if [[ $# -ge 3 ]]; then
  shift 3
elif [[ $# -gt 0 ]]; then
  shift $#
fi

# Enable headless GPU EGL rendering for 3D MuJoCo Front/Side G1 HUD on Jetson (falls back cleanly to SVG if absent)
export MUJOCO_GL="${MUJOCO_GL:-egl}"

cd "${WEB_ROOT}"
echo "[Skydive-Web] Launching Skydive Safe Mode Web/D435i panel -> Anchor1 ZMQ (iface=${IFACE}, hand=${HAND_TYPE}, port=${PORT}, MUJOCO_GL=${MUJOCO_GL})"
exec "${PYTHON_BIN}" "${WEB_ROOT}/server.py" \
  --backend real \
  --iface "${IFACE}" \
  --control-mode anchor1_zmq \
  --hand-type "${HAND_TYPE}" \
  --camera real \
  --host 0.0.0.0 \
  --port "${PORT}" \
  "$@"
