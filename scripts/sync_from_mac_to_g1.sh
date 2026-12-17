#!/usr/bin/env bash
# Sync the latest Skydive_G1_Web from macOS to Unitree G1 (192.168.1.117).
# Preserves G1's existing venv, Anchor 1 C++ build, and runtime logs.
#
# Usage (run on Mac inside Skydive_G1_Web or its parent folder):
#   bash sync_from_mac_to_g1.sh [G1_IP] [G1_USER]
# Example:
#   bash sync_from_mac_to_g1.sh 192.168.1.117 unitree

set -euo pipefail

G1_IP="${1:-192.168.1.117}"
G1_USER="${2:-unitree}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -f "${SCRIPT_DIR}/server.py" ]]; then
  SRC_DIR="${SCRIPT_DIR}"
elif [[ -f "${SCRIPT_DIR}/../server.py" ]]; then
  SRC_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
elif [[ -f "${SCRIPT_DIR}/Skydive_G1_Web/server.py" ]]; then
  SRC_DIR="${SCRIPT_DIR}/Skydive_G1_Web"
else
  echo "[ERROR] Cannot locate Skydive_G1_Web/server.py next to this script." >&2
  exit 1
fi

echo "[SYNC] Uploading ${SRC_DIR}/ -> ${G1_USER}@${G1_IP}:/home/${G1_USER}/Skydive_G1_Web/"
echo "       (Default password on G1: 123)"

rsync -avz --progress \
  --exclude '.git/' \
  --exclude '__pycache__/' \
  --exclude '*.pyc' \
  --exclude '*.log' \
  --exclude 'recordings/' \
  --exclude '.operator_token' \
  --exclude '.DS_Store' \
  "${SRC_DIR}/" "${G1_USER}@${G1_IP}:/home/${G1_USER}/Skydive_G1_Web/"

echo "[SYNC] Ensuring LF line endings & +x on G1 shell scripts..."
ssh "${G1_USER}@${G1_IP}" "sed -i 's/\r\$//' /home/${G1_USER}/Skydive_G1_Web/scripts/*.sh && chmod +x /home/${G1_USER}/Skydive_G1_Web/scripts/*.sh /home/${G1_USER}/Skydive_G1_Web/scripts/operator_cli.py"

echo "[SYNC] Done! Next steps on G1:"
echo "  1. Process 1 (Anchor 1 C++): bash /home/${G1_USER}/Skydive_G1_Web/scripts/start_anchor1_cpp.sh enP8p1s0"
echo "  2. Process 2 (Skydive Web) : bash /home/${G1_USER}/Skydive_G1_Web/scripts/start_web_panel.sh enP8p1s0 brainco 8765"
echo "  3. Operator CLI (Terminal) : /home/${G1_USER}/.venvs/skydive-g1/bin/python /home/${G1_USER}/Skydive_G1_Web/scripts/operator_cli.py"
