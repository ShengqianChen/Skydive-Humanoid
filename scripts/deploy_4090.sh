#!/usr/bin/env bash
set -euo pipefail

# Sync source to a remote GPU server running the Unitree H2 + Dual Sharpa environment
# without deleting server-only assets or logs.
#
# Configure via `.env.local` (see `.env.example`) or environment variables:
#   DEX_REMOTE_HOST=user@gpu-host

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
GPU_ID="${DEX_GPU_ID:-0}"

ssh "${REMOTE_HOST}" "mkdir -p ${REMOTE_DIR}"
rsync -avz --exclude '__pycache__/' --exclude '*.egg-info/' \
  "${ROOT_DIR}"/{src,scripts,tests,pyproject.toml,README.md} "${REMOTE_HOST}:${REMOTE_DIR}/"

ssh "${REMOTE_HOST}" bash -s -- "${REMOTE_DIR}" "${CONDA_DIR}" "${ENV_NAME}" "${ISAAC_ROOT}" "${GPU_ID}" <<'REMOTE_EOF'
set -euo pipefail
REMOTE_DIR="${1/#\~/$HOME}"
CONDA_DIR="${2/#\~/$HOME}"
ENV_NAME="$3"
ISAAC_ROOT="$4"
GPU_ID="$5"
PY_BIN="${CONDA_DIR}/envs/${ENV_NAME}/bin/python"
cd "${REMOTE_DIR}"

echo "Verifying H2, dual Sharpa, GraspQP and EGL in ${ENV_NAME} (GPU ${GPU_ID}, root ${ISAAC_ROOT})..."
DEX_ISAAC_ROOT="${ISAAC_ROOT}" CUDA_VISIBLE_DEVICES="${GPU_ID}" MUJOCO_GL=egl PYTHONPATH="${REMOTE_DIR}/src" "${PY_BIN}" - <<'PYTHON'
from dex_skydive.envs.registry import create_task

env = create_task("stand_pin", seed=0, render_width=560, render_height=420)
try:
    frames = env.render_views()
    print("EGL OK", {key: len(value) for key, value in frames.items()})
finally:
    env.close()
PYTHON
REMOTE_EOF

echo "Deploy complete! Run: bash scripts/run_4090.sh"
