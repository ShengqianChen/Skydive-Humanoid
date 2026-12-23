#!/usr/bin/env bash
set -euo pipefail

# Start DexSkydive (MuJoCo + GraspQP EGL) on a remote GPU server inside tmux
# and optionally open a local SSH port-forward tunnel.
#
# Configure via `.env.local` (see `.env.example`) or environment variables:
#   DEX_REMOTE_HOST=user@gpu-host
# Usage:
#   bash scripts/run_4090.sh         # start + open tunnel on :8765
#   bash scripts/run_4090.sh start   # start remote tmux server only
#   bash scripts/run_4090.sh stop    # stop remote tmux server
#   bash scripts/run_4090.sh status  # check remote server status

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -f "${ROOT_DIR}/.env.local" ]]; then
  # shellcheck disable=SC1091
  source "${ROOT_DIR}/.env.local"
fi

REMOTE_HOST="${DEX_REMOTE_HOST:?Set DEX_REMOTE_HOST=user@gpu-host (or add it to .env.local)}"
REMOTE_DIR="${DEX_REMOTE_DIR:-~/dexterous}"
CONDA_DIR="${DEX_CONDA_DIR:-~/miniconda3}"
ENV_NAME="${DEX_CONDA_ENV:-env_isaaclab}"
ISAAC_ROOT="${DEX_ISAAC_ROOT:-/data/isaac}"
GRADER_LOG_DIR="${DEX_GRADER_LOG_DIR:-}"
GPU_ID="${DEX_GPU_ID:-0}"
PORT="${DEX_PORT:-8765}"
TASK="${DEX_TASK:-pick_place}"
SESSION="dex-skydive"
MODE="${1:-tunnel}"

start_remote() {
  ssh "${REMOTE_HOST}" bash -s -- "${REMOTE_DIR}" "${CONDA_DIR}" "${ENV_NAME}" "${ISAAC_ROOT}" "${GPU_ID}" "${PORT}" "${TASK}" "${SESSION}" "${GRADER_LOG_DIR}" <<'REMOTE_EOF'
set -euo pipefail
REMOTE_DIR="${1/#\~/$HOME}"
CONDA_DIR="${2/#\~/$HOME}"
ENV_NAME="$3"
ISAAC_ROOT="$4"
GPU_ID="$5"
PORT="$6"
TASK="$7"
SESSION="$8"
GRADER_DIR="$9"
PY_BIN="${CONDA_DIR}/envs/${ENV_NAME}/bin/python"

if tmux has-session -t "=${SESSION}" 2>/dev/null; then
  tmux kill-session -t "=${SESSION}"
fi

tmux new-session -d -s "${SESSION}" \
  "cd '${REMOTE_DIR}' && DEX_ISAAC_ROOT='${ISAAC_ROOT}' DEX_GRADER_LOG_DIR='${GRADER_DIR}' CUDA_VISIBLE_DEVICES='${GPU_ID}' MUJOCO_GL=egl PYTHONPATH='${REMOTE_DIR}/src' '${PY_BIN}' -u -m dex_skydive.cli serve --host 127.0.0.1 --port ${PORT} --task ${TASK} --width 480 --height 360 --fps 10 2>&1 | tee '${REMOTE_DIR}/server.log'"

for _ in $(seq 1 60); do
  if curl -fsS "http://127.0.0.1:${PORT}/api/tasks" >/dev/null 2>&1; then
    echo "Remote H2+DualSharpa MuJoCo+GraspQP EGL server READY on 127.0.0.1:${PORT} (tmux: ${SESSION})"
    exit 0
  fi
  sleep 1
done
echo "ERROR: Remote server did not become healthy in time. Tail of server.log:"
tail -n 40 "${REMOTE_DIR}/server.log" || true
exit 1
REMOTE_EOF
}

case "${MODE}" in
  stop)
    ssh "${REMOTE_HOST}" "tmux kill-session -t '=${SESSION}' 2>/dev/null && echo 'Stopped ${SESSION}' || echo 'No running ${SESSION}'"
    ;;
  status)
    ssh "${REMOTE_HOST}" "tmux has-session -t '=${SESSION}' 2>/dev/null && curl -fsS http://127.0.0.1:${PORT}/api/state | head -c 300 && echo '' || echo 'Not running'"
    ;;
  start)
    start_remote
    ;;
  tunnel)
    start_remote
    echo "Opening SSH tunnel: http://127.0.0.1:${PORT} -> ${REMOTE_HOST}:${PORT}"
    echo "Open http://127.0.0.1:${PORT} in your local browser. Press Ctrl+C to close tunnel."
    exec ssh -o ExitOnForwardFailure=yes -N -L "127.0.0.1:${PORT}:127.0.0.1:${PORT}" "${REMOTE_HOST}"
    ;;
  *)
    echo "Usage: $0 [tunnel|start|stop|status]"
    exit 2
    ;;
esac
