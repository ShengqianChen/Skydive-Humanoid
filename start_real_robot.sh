#!/usr/bin/env bash
# 宇树 Unitree G1 + Intel RealSense D435i 真机一键启动脚本（建议在 Ubuntu 控机/机载 Orin 上运行）
set -e
cd "$(dirname "$0")"

IFACE="${1:-eth0}"               # 连接 G1 的网卡名（例如 eth0 / enp2s0 / eno1）
CONTROL_MODE="${2:-sdk_high}"    # sdk_high (推荐默认: LocoClient + rt/arm_sdk) 或 anchor1_low (Anchor 1 直驱 rt/lowcmd)
HAND_TYPE="${3:-dex3}"           # dex3 / brainco / inspire / mock
CAMERA_MODE="${4:-real}"         # real (真机 D435i USB3) 或 mock (离线模拟相机)

echo "[REAL-G1] iface=${IFACE} | mode=${CONTROL_MODE} | hand=${HAND_TYPE} | camera=${CAMERA_MODE}"
echo "[REAL-G1] 请确认：1) 急停遥控器在手 2) 机器人在平地且周围无障碍 3) 静态 IP 处于 192.168.123.x 网段"
echo "[REAL-G1] 启动后打开浏览器访问: http://127.0.0.1:8765/"

python3 server.py \
  --backend real \
  --host 0.0.0.0 \
  --port 8765 \
  --iface "${IFACE}" \
  --domain-id 0 \
  --control-mode "${CONTROL_MODE}" \
  --hand-type "${HAND_TYPE}" \
  --camera "${CAMERA_MODE}"
