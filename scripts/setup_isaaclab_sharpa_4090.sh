#!/usr/bin/env bash
set -euo pipefail

# Automated installer for the unified GPU environment on an Ubuntu 22.04 CUDA host:
#   - PyTorch 2.7 (cu128) + NVIDIA Isaac Sim 5.1.0 + Isaac Lab 2.3.0
#   - MuJoCo 3.5 (EGL) + pinned ETH RSL leggedrobotics/graspqp (Warp SDF + qpth + pytorch_kinematics)
#   - Pinned official Unitree H2 (unitree_ros) & Sharpa Wave (sharpa-urdf-usd-xml) assets
#
# Configure via `.env.local` (see `.env.example`) or environment variables:
#   DEX_REMOTE_HOST=user@gpu-host
#   OMNI_KIT_ACCEPT_EULA=YES   (required after reviewing NVIDIA's Omniverse License Agreement)

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -f "${ROOT_DIR}/.env.local" ]]; then
  # shellcheck disable=SC1091
  source "${ROOT_DIR}/.env.local"
fi

REMOTE_HOST="${DEX_REMOTE_HOST:?Set DEX_REMOTE_HOST=user@gpu-host (or add it to .env.local)}"
CONDA_DIR="${DEX_CONDA_DIR:-~/miniconda3}"
ISAAC_ROOT="${DEX_ISAAC_ROOT:-/data/isaac}"
ENV_NAME="${DEX_CONDA_ENV:-${DEX_ISAAC_ENV:-env_isaaclab}}"
GPU_ID="${DEX_GPU_ID:-0}"
PRIVACY_VAL="${PRIVACY_CONSENT:-N}"

if [[ "${OMNI_KIT_ACCEPT_EULA:-}" != "YES" ]]; then
  echo "ERROR: NVIDIA Isaac Sim requires explicit Omniverse EULA acceptance." >&2
  echo "Review: https://docs.omniverse.nvidia.com/platform/latest/common/NVIDIA_Omniverse_License_Agreement.html" >&2
  echo "Then export OMNI_KIT_ACCEPT_EULA=YES (or uncomment it in .env.local) and retry." >&2
  exit 1
fi

# Verified upstream commits tested together on Ubuntu 22.04 + RTX 4090
GRASPQP_COMMIT="e2de49478429f77c6b2a989e6d33a1af96266ede"
PK_COMMIT="92c3b97bd2d7d99c5c5852dba2bb9be545f400ee"
UNITREE_ROS_COMMIT="743b282fe037feace1e4a4b7e3439fbbdb16c4b6"
SHARPA_ASSETS_COMMIT="8007f8aba499373bf6cae0e5c2d8fd10148cae36"

echo "[Local] Launching DexSkydive GPU setup on ${REMOTE_HOST}:${ISAAC_ROOT} (env=${ENV_NAME}) ..."
ssh "${REMOTE_HOST}" "mkdir -p '${ISAAC_ROOT}'"
scp -q "${ROOT_DIR}/scripts/requirements-gpu.txt" "${REMOTE_HOST}:${ISAAC_ROOT}/requirements-gpu.txt"

ssh "${REMOTE_HOST}" bash -s -- \
  "${CONDA_DIR}" "${ISAAC_ROOT}" "${ENV_NAME}" "${GPU_ID}" "${PRIVACY_VAL}" \
  "${GRASPQP_COMMIT}" "${PK_COMMIT}" "${UNITREE_ROS_COMMIT}" "${SHARPA_ASSETS_COMMIT}" <<'REMOTE_EOF'
set -euo pipefail
CONDA_DIR="${1/#\~/$HOME}"
ISAAC_ROOT="$2"
ENV_NAME="$3"
GPU_ID="$4"
PRIVACY_VAL="$5"
GRASPQP_COMMIT="$6"
PK_COMMIT="$7"
UNITREE_ROS_COMMIT="$8"
SHARPA_ASSETS_COMMIT="$9"
CONDA_BIN="${CONDA_DIR}/bin/conda"

mkdir -p "${ISAAC_ROOT}/pip-cache" "${ISAAC_ROOT}/assets"
export PIP_CACHE_DIR="${ISAAC_ROOT}/pip-cache"
export OMNI_KIT_ACCEPT_EULA=YES
export PRIVACY_CONSENT="${PRIVACY_VAL}"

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

echo "=== [4/6] Installing pinned GPU deps, pytorch_kinematics & ETH RSL GraspQP ==="
"${PIP}" install -r "${ISAAC_ROOT}/requirements-gpu.txt"
"${PIP}" install --no-deps \
  "pytorch_kinematics @ git+https://github.com/renezurbruegg/pytorch_kinematics@${PK_COMMIT}"
if [ ! -d "${ISAAC_ROOT}/graspqp/.git" ]; then
  git clone https://github.com/leggedrobotics/graspqp.git "${ISAAC_ROOT}/graspqp"
fi
git -C "${ISAAC_ROOT}/graspqp" checkout -q "${GRASPQP_COMMIT}"
"${PIP}" install --no-deps --no-build-isolation -e "${ISAAC_ROOT}/graspqp/graspqp"

echo "=== [5/6] Fetching pinned Unitree H2 & Sharpa Wave Robot Assets ==="
if [ ! -d "${ISAAC_ROOT}/assets/unitree_ros/.git" ]; then
  git clone --filter=blob:none --sparse https://github.com/unitreerobotics/unitree_ros.git "${ISAAC_ROOT}/assets/unitree_ros"
  git -C "${ISAAC_ROOT}/assets/unitree_ros" sparse-checkout set robots/h2_description
fi
git -C "${ISAAC_ROOT}/assets/unitree_ros" checkout -q "${UNITREE_ROS_COMMIT}"

if [ ! -d "${ISAAC_ROOT}/assets/sharpa-urdf-usd-xml/.git" ]; then
  git clone https://github.com/sharpa-robotics/sharpa-urdf-usd-xml.git "${ISAAC_ROOT}/assets/sharpa-urdf-usd-xml"
fi
git -C "${ISAAC_ROOT}/assets/sharpa-urdf-usd-xml" checkout -q "${SHARPA_ASSETS_COMMIT}"

echo "=== [6/6] Verifying unified GPU stack + minimal GraspQP CUDA solve ==="
CUDA_VISIBLE_DEVICES="${GPU_ID}" "${PY}" - <<'PY'
import absl.logging  # noqa: F401
import mujoco
import pytorch_kinematics  # noqa: F401
import torch
import transformations  # noqa: F401
import warp
from graspqp.core import HandModel, ObjectModel  # noqa: F401
from graspqp.metrics import GraspSpanMetricFactory

assert torch.cuda.is_available(), "CUDA GPU is required"
metric = GraspSpanMetricFactory.create(
    GraspSpanMetricFactory.MetricType.GRASPQP,
    solver_kwargs={"friction": 0.4, "max_limit": 20.0, "n_cone_vecs": 4},
)
pts = torch.tensor(
    [[[0.025, 0.0, 0.0], [-0.025, 0.0, 0.0], [0.0, 0.025, 0.0], [0.0, -0.025, 0.0]]],
    dtype=torch.float32,
    device="cuda:0",
)
nrms = torch.tensor(
    [[[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 1.0, 0.0]]],
    dtype=torch.float32,
    device="cuda:0",
)
cog = torch.zeros((1, 3), dtype=torch.float32, device="cuda:0")
energy = metric(pts, nrms, cog)
assert torch.isfinite(energy).all(), f"Non-finite GraspQP energy: {energy}"
print(
    f"OK | torch={torch.__version__} mujoco={mujoco.__version__} warp={warp.__version__} "
    f"graspqp_smoke_energy={float(energy.item()):.4f}"
)
PY
echo "=== SETUP COMPLETE ==="
REMOTE_EOF
