#!/usr/bin/env bash
# Launch or manage the NVIDIA Isaac Lab 2.3 (RTX) Unitree H2 + Dual Sharpa Wave 22-DoF
# Skydive cockpit on a remote GPU server (default port 8766).
#
# Configure via `.env.local` (see `.env.example`) or environment variables:
#   DEX_REMOTE_HOST=user@gpu-host
#   OMNI_KIT_ACCEPT_EULA=YES   (required after reviewing NVIDIA's Omniverse License Agreement)
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -f "${ROOT_DIR}/.env.local" ]]; then
  # shellcheck disable=SC1091
  source "${ROOT_DIR}/.env.local"
fi

HOST="${DEX_4090_HOST:-${DEX_REMOTE_HOST:?Set DEX_REMOTE_HOST=user@gpu-host (or add it to .env.local)}}"
REMOTE_DIR="${DEX_REMOTE_DIR:-~/dexterous}"
CONDA_DIR="${DEX_CONDA_DIR:-~/miniconda3}"
ENV_NAME="${DEX_CONDA_ENV:-env_isaaclab}"
ISAAC_ROOT="${DEX_ISAAC_ROOT:-/data/isaac}"
GRADER_LOG_DIR="${DEX_GRADER_LOG_DIR:-}"
GPU_ID="${DEX_GPU_ID:-0}"
PORT="${DEX_ISAAC_PORT:-8766}"
SESSION="dex-isaac"
MODE="${DEX_ISAAC_MODE:-standard}"
ACTION="${1:-all}"

require_eula() {
  if [[ "${OMNI_KIT_ACCEPT_EULA:-}" != "YES" ]]; then
    echo "ERROR: NVIDIA Isaac Sim requires explicit Omniverse EULA acceptance." >&2
    echo "Review: https://docs.omniverse.nvidia.com/platform/latest/common/NVIDIA_Omniverse_License_Agreement.html" >&2
    echo "Then export OMNI_KIT_ACCEPT_EULA=YES (or uncomment it in .env.local) and retry." >&2
    exit 1
  fi
}

sync_files() {
  ssh "$HOST" "mkdir -p ${REMOTE_DIR}/src/dex_skydive"
  rsync -az --delete --exclude '__pycache__/' \
    "$ROOT_DIR/src/dex_skydive"/{__init__.py,action_spec.py,bimanual_ik.py,robot.py,depth_vis.py,rgbd_perception.py,graspqp_hand,isaac_lab} \
    "$HOST:${REMOTE_DIR}/src/dex_skydive/"
}

start_remote() {
  require_eula
  sync_files
  local privacy_consent="${PRIVACY_CONSENT:-N}"
  ssh "$HOST" bash -s -- "${REMOTE_DIR}" "${CONDA_DIR}" "${ENV_NAME}" "${ISAAC_ROOT}" "${GPU_ID}" "${PORT}" "${MODE}" "${SESSION}" "${privacy_consent}" "${GRADER_LOG_DIR}" <<'REMOTE_EOF'
set -euo pipefail
REMOTE_DIR="${1/#\~/$HOME}"
CONDA_DIR="${2/#\~/$HOME}"
ENV_NAME="$3"
ISAAC_ROOT="$4"
GPU_ID="$5"
PORT="$6"
MODE="$7"
SESSION="$8"
PRIVACY_VAL="$9"
GRADER_DIR="${10}"
PY_BIN="${CONDA_DIR}/envs/${ENV_NAME}/bin/python"
LOG_FILE="${ISAAC_ROOT}/isaac_web.log"

mkdir -p "${ISAAC_ROOT}"
tmux kill-session -t "=${SESSION}" 2>/dev/null || true
tmux new-session -d -s "${SESSION}" \
  "DEX_ISAAC_ROOT='${ISAAC_ROOT}' DEX_GRADER_LOG_DIR='${GRADER_DIR}' CUDA_VISIBLE_DEVICES='${GPU_ID}' OMNI_KIT_ACCEPT_EULA=YES PRIVACY_CONSENT='${PRIVACY_VAL}' PYTHONPATH='${REMOTE_DIR}/src' '${PY_BIN}' -u '${REMOTE_DIR}/src/dex_skydive/isaac_lab/web_server.py' --host 127.0.0.1 --port '${PORT}' --mode '${MODE}' 2>&1 | tee '${LOG_FILE}'"
REMOTE_EOF

  echo "Waiting for Unitree H2 + Dual Sharpa Isaac Lab RTX server on 127.0.0.1:$PORT (takes ~20-35s to load USD & 3 RGB-D cameras)..."
  for _ in $(seq 1 90); do
    if ssh "$HOST" "curl -fsS http://127.0.0.1:$PORT/api/state 2>/dev/null | grep -q '\"ready\":true'"; then
      echo "Unitree H2 + Dual Sharpa Isaac Lab RTX cockpit READY on 127.0.0.1:$PORT (tmux: $SESSION)"
      return 0
    fi
    sleep 1
  done
  echo "ERROR: Server did not become ready in time. Last 40 log lines:" >&2
  ssh "$HOST" "tail -n 40 '${ISAAC_ROOT}/isaac_web.log'" >&2
  return 1
}

stop_remote() {
  ssh "$HOST" "tmux kill-session -t '=${SESSION}' 2>/dev/null || true"
  echo "Stopped remote tmux session: $SESSION"
}

status_remote() {
  ssh "$HOST" "tmux has-session -t '=${SESSION}' 2>/dev/null && echo 'tmux: RUNNING' || echo 'tmux: STOPPED'; curl -fsS http://127.0.0.1:$PORT/api/state 2>/dev/null || echo 'HTTP: DOWN'"
}

open_tunnel() {
  echo "Opening SSH tunnel: http://127.0.0.1:$PORT -> $HOST:127.0.0.1:$PORT (Ctrl+C to close)"
  exec ssh -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -N -L "127.0.0.1:${PORT}:127.0.0.1:${PORT}" "$HOST"
}

case "$ACTION" in
  start)  start_remote ;;
  stop)   stop_remote ;;
  status) status_remote ;;
  tunnel) open_tunnel ;;
  all)    start_remote && open_tunnel ;;
  *)      echo "Usage: $0 [start|stop|status|tunnel|all]" >&2; exit 2 ;;
esac
