# Unitree G1 真机 + Intel RealSense D435i 接入说明

本项目基于你手调的最佳仿真版 `Skydive_G1_Web` 扩展，**100% 保留原仿真模式（`--backend sim`）**，并新增 **真机硬件接入后端（`--backend real`）**，将网页上的两个视觉窗口与下方全部按钮直接对接真实宇树 G1 人形机器人与头部 Intel RealSense D435i。

---

## 1. 硬件与官方 SDK 映射关系

| 模块 | 官方 SDK / 接口 | 代码位置 | 说明 |
| :--- | :--- | :--- | :--- |
| **头部 RGB + Depth** | Intel `pyrealsense2` (`rs.pipeline` 原始 RGB + Z16 深度，无 RGB-D 对齐、无 SDK 滤波，`depth_scale` 转米制 + 原分辨率 OpenCV `INPAINT_NS(r=3)` 补洞 + `[0.0, 2.0] m` 伪彩) | `real_hardware/d435i_camera.py` | 后台 30 Hz 采图线程，不做裁剪或归一化，保留原分辨率深度并通过 15 FPS MJPEG 推流至网页左右视觉窗口 |
| **下肢走路 / 转向 / 下蹲** | 宇树 `unitree_sdk2py.g1.loco.g1_loco_client.LocoClient` (`Move`, `StopMove`, `Stand2Squat`, `Squat2StandUp`, `BalanceStand`, `Damp`) | `real_hardware/g1_sdk2_bridge.py` | 默认 `sdk_high` 模式下，由 G1 出厂平衡算法保障下肢不摔倒，按钮点击转化为安全低速限时脉冲 |
| **腰部 & 双臂末端 EEF** | `rt/lowstate` (`LowState_`) + MuJoCo 阻尼最小二乘雅可比 IK (`mj_jacBody`) + 50 Hz 流式发布至 **`rt/arm_sdk`** (`LowCmd_`, `motor_cmd[29].q = weight`) | `real_hardware/g1_sdk2_bridge.py` | 接管时 `weight` 在 0.8s 内从 `0 -> 1` 平滑渐变，退出时 `1 -> 0` 平滑交还；全程强制软限位与关节角速度 <= 1.2 rad/s |
| **源策 Anchor 1 全身直驱（可选）** | `MotionSwitcherClient.ReleaseMode()` + Anchor 1 ONNX 50 Hz (`relocate`) -> **`rt/lowcmd`** (`LowCmd_` + `CRC().Crc(cmd)`) | `real_hardware/g1_sdk2_bridge.py` | 传入 `--control-mode anchor1_low` 启用，直接用 Anchor 1 小脑控制 29-DOF 全身 |
| **灵巧手（张开/预弯/包握）** | - `dex3`: 宇树官方 Dex3-1 (`rt/dex3/left/cmd`, `rt/dex3/right/cmd`, `HandCmd_`, `RIS_Mode`)<br>- `brainco`: 强脑 6-DOF (`rt/brainco/left/cmd`, `rt/brainco/right/cmd`)<br>- `inspire`: 因时 12-DOF (`rt/inspire/cmd`, `MotorCmds_`) | `real_hardware/dex_hand_driver.py` | 复用两阶段包握（`预弯 -> 包握`）平滑插值 |
| **硬件急停 E-STOP** | 绕过 HTTP 任务队列的带外（Out-of-Band）紧急中断通道 | `server.py` + `g1_sdk2_bridge.py` | 任意时刻点击顶栏红色 **`急停 E-STOP`** 按钮，立即触发 `LocoClient.StopMove()` + `LocoClient.Damp()` + `arm_sdk weight=0` + 灵巧手释放 |

---

## 2. 真机环境安装步骤（建议 Ubuntu 20.04 / 22.04）

```bash
# 1) 安装基础依赖与 Intel RealSense Python SDK
pip install -r requirements.txt
pip install pyrealsense2

# 2) 安装 CycloneDDS 0.10.2 与宇树官方 unitree_sdk2_python
# 参考: https://github.com/unitreerobotics/unitree_sdk2_python
pip install cyclonedds==0.10.2
git clone https://github.com/unitreerobotics/unitree_sdk2_python.git
pip install -e unitree_sdk2_python
```

### 网络与摄像头准备
1. 用网线连接控机与宇树 G1，将控机对应网卡（如 `eth0` / `enp2s0`）静态 IP 设为 `192.168.123.222`，子网掩码 `255.255.255.0`，确认 `ping 192.168.123.164` 通畅。
2. 将头部 **Intel RealSense D435i** 通过 USB 3.0 线接入控机（或机载 Orin），用 `rs-enumerate-devices` 确认识别到 RGB 与 Depth 流。

---

## 3. 启动命令

### ① 无真机离线干跑联调（推荐先跑一遍验证全链路）
```bash
# Windows 可直接双击 start_real_dryrun.bat
python server.py --backend real --dry-run --camera mock --hand-type mock --control-mode sdk_high
```

### ② 只接真实 D435i 相机 + 电机干跑（验证真实深度对齐与画面帧率）
```bash
python server.py --backend real --dry-run --camera real --hand-type mock --control-mode sdk_high
```

### ③ 接入真实宇树 G1 + 真实 D435i（推荐首次上机用 `sdk_high`）
```bash
# Linux 可直接运行 ./start_real_robot.sh eth0 sdk_high dex3 real
python server.py \
  --backend real \
  --host 0.0.0.0 \
  --port 8765 \
  --iface eth0 \
  --domain-id 0 \
  --control-mode sdk_high \
  --hand-type dex3 \
  --camera real
```

### ④ 使用源策 Anchor 1 小脑直驱 `rt/lowcmd`（需确认吊装保护到位）
```bash
python server.py \
  --backend real \
  --iface eth0 \
  --control-mode anchor1_low \
  --hand-type brainco \
  --camera real
```

### ⑤ 原仿真模式（100% 保持你手改版原样）
```bash
python server.py --backend sim --scene drawer
```

---

## 4. 上真机前必做安全检查
1. 首次接真机务必将 G1 挂在**龙门吊保护绳**下，手持宇树物理遥控器随时准备按 **L2+B（阻尼/急停）**。
2. 先执行 `--dry-run` 确认网卡名、`rt/lowstate` 频率正常、关节方向无反转，再去掉 `--dry-run`。
3. 首次测试请先将网页步幅切为 **`精细 2cm`**，逐个点测单臂微调、夹爪开合与单步走路。
