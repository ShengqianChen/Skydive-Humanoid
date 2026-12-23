#!/usr/bin/env bash
set -euo pipefail

# Automated installer for the unified GPU environment on an Ubuntu 22.04 CUDA host:
#   - PyTorch 2.7 (cu128) + NVIDIA Isaac Sim 5.1.0 + Isaac Lab 2.3.0
#   - MuJoCo 3.5 (EGL) + ETH RSL leggedrobotics/graspqp (Warp SDF + qpth)
#   - Official Unitree H2 (unitree_ros) & Sharpa Wave (sharpa-urdf-usd-xml) assets
#
# Required env var (or define in .env.local):
#   DEX_REMOTE_HOST=user@gpu-host

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -f "${ROOT_DIR}/.env.local" ]]; then
  # shellcheck disable=SC1091
  source "${ROOT_DIR}/.env.local"
fi

REMOTE_HOST="${DEX_REMOTE_HOST:?Set DEX_REMOTE_HOST=user@gpu-host (or add it to .env.local)}"
CONDA_DIR="${DEX_CONDA_DIR:-~/miniconda3}"
ISAAC_ROOT="${DEX_ISAAC_ROOT:-/data/isaac}"
ENV_NAME="${DEX_ISAAC_ENV:-env_isaaclab}"

echo "[Local] Launching DexSkydive GPU setup on ${REMOTE_HOST}:${ISAAC_ROOT} ..."

ssh "${REMOTE_HOST}" bash -s -- "${CONDA_DIR}" "${ISAAC_ROOT}" "${ENV_NAME}" <<'REMOTE_EOF'
set -euo pipefail
CONDA_DIR="${1/#\~/$HOME}"
ISAAC_ROOT="$2"
ENV_NAME="$3"
CONDA_BIN="${CONDA_DIR}/bin/conda"

mkdir -p "${ISAAC_ROOT}/pip-cache" "${ISAAC_ROOT}/assets"
export PIP_CACHE_DIR="${ISAAC_ROOT}/pip-cache"
export OMNI_KIT_ACCEPT_EULA=YES
export ACCEPT_EULA=Y
export PRIVACY_CONSENT=Y

echo "=== [1/6] Conda Python 3.11 environment (${ENV_NAME}) ==="
if ! "${CONDA_BIN}" env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
  "${CONDA_BIN}" create -y --override-channels -c conda-forge -n "${ENV_NAME}" python=3.11
fi

ENV_BIN="${CONDA_DIR}/envs/${ENV_NAME}/bin"
PY="${ENV_BIN}/python"
PIP="${ENV_BIN}/pip"
export PATH="${ENV_BIN}:${PATH}"
export CONDA_PREFIX="${CONDA_DIR}/envs/${ENV_NAME}"

"${PIP}" install "setuptools>=69,<80" "wheel<0.46" "packaging==23.0"

echo "=== [2/6] Installing PyTorch 2.7.0 (cu128) & NVIDIA Isaac Sim 5.1.0 ==="
if ! "${PY}" -c "import torch; assert torch.__version__.startswith('2.7.0')" 2>/dev/null; then
  "${PIP}" install -U torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128
fi

if ! "${PY}" -c "import isaacsim" 2>/dev/null; then
  "${PIP}" install "isaacsim[all,extscache]==5.1.0" --extra-index-url https://pypi.nvidia.com
fi

echo "=== [3/6] Installing Isaac Lab (release/2.3.0) ==="
if [ ! -d "${ISAAC_ROOT}/IsaacLab/.git" ]; then
  git clone --depth 1 -b release/2.3.0 https://github.com/isaac-sim/IsaacLab.git "${ISAAC_ROOT}/IsaacLab"
fi
cd "${ISAAC_ROOT}/IsaacLab"
if ! "${PY}" -c "import isaaclab, isaaclab_tasks" 2>/dev/null; then
  for pkg in source/isaaclab source/isaaclab_assets source/isaaclab_tasks source/isaaclab_rl source/isaaclab_mimic; do
    if [ -d "${pkg}" ]; then
      "${PIP}" install --no-build-isolation -e "${pkg}"
    fi
  done
fi

echo "=== [4/6] Installing MuJoCo 3.5, Web Stack, and ETH RSL GraspQP ==="
"${PIP}" install "mujoco>=3.5,<3.6" fastapi uvicorn pillow scipy trimesh httpx pytest \
  transforms3d pycollada lxml rtree roma pyaml six warp-lang qpth
"${PIP}" install --no-deps \
  "pytorch_kinematics @ git+https://github.com/renezurbruegg/pytorch_kinematics@92c3b97bd2d7d99c5c5852dba2bb9be545f400ee"
if [ ! -d "${ISAAC_ROOT}/graspqp/.git" ]; then
  git clone --depth 1 https://github.com/leggedrobotics/graspqp.git "${ISAAC_ROOT}/graspqp"
fi
"${PIP}" install --no-deps --no-build-isolation -e "${ISAAC_ROOT}/graspqp/graspqp"

echo "=== [5/6] Fetching Unitree H2 & Sharpa Wave Robot Assets ==="
if [ ! -d "${ISAAC_ROOT}/assets/unitree_ros/robots/h2_description" ]; then
  git clone --depth 1 --filter=blob:none --sparse https://github.com/unitreerobotics/unitree_ros.git "${ISAAC_ROOT}/assets/unitree_ros"
  git -C "${ISAAC_ROOT}/assets/unitree_ros" sparse-checkout set robots/h2_description
fi
if [ ! -d "${ISAAC_ROOT}/assets/sharpa-urdf-usd-xml/wave_01" ]; then
  git clone --depth 1 https://github.com/sharpa-robotics/sharpa-urdf-usd-xml.git "${ISAAC_ROOT}/assets/sharpa-urdf-usd-xml"
fi

echo "=== [6/6] Verifying unified GPU stack ==="
"${PY}" - <<'PY'
import graspqp, mujoco, pytorch_kinematics, qpth, torch, warp
print(
    f"OK | torch={torch.__version__} cuda={torch.cuda.is_available()} "
    f"mujoco={mujoco.__version__} warp={warp.__version__} graspqp={graspqp.__file__}"
)
PY
echo "=== SETUP COMPLETE ==="
REMOTE_EOF
