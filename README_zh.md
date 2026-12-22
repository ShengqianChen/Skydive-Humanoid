<p align="center">
  <a href="https://github.com/wxx7777/dex-skydive/releases/tag/v0.1.0">
    <img src="docs/assets/hero_banner.png" alt="DexSkydive · Unitree H2 双臂 + 双 Sharpa Wave 22-DoF 灵巧操作平台" width="100%" />
  </a>
</p>

<h1 align="center">DexSkydive · Unitree H2 双臂与双 Sharpa Wave</h1>

<p align="center">
  <b>面向 Skydive / VLM / GUI Agent 的零特权双臂灵巧操作评测基准与 Web 控制台</b><br/>
  58 活动自由度（2×7-DoF 机械臂 + 2×22-DoF 灵巧手）· 3 路机载 RGB-D · 14-DoF 防自碰 QP-IK · 固定手腕 GraspQP · Isaac Lab RTX &amp; MuJoCo 3.5
</p>

<p align="center">
  <a href="https://github.com/wxx7777/dex-skydive/actions/workflows/ci.yml"><img src="https://github.com/wxx7777/dex-skydive/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-22c55e.svg" alt="License: MIT" /></a>
  <img src="https://img.shields.io/badge/Python-3.11%20%7C%203.12%20%7C%203.13-3b82f6.svg" alt="Python 3.11+" />
  <img src="https://img.shields.io/badge/Robot-Unitree%20H2%20%2B%20Dual%20Sharpa%20(58--DoF)-06b6d4.svg" alt="58-DoF Robot" />
  <img src="https://img.shields.io/badge/Engines-Isaac%20Lab%202.3%20RTX%20%26%20MuJoCo%203.5-f59e0b.svg" alt="Dual Engines" />
</p>

<p align="center">
  <a href="README.md">English</a> · <b>简体中文</b> · <a href="https://github.com/wxx7777/dex-skydive/releases/tag/v0.1.0">高清完整演示视频 (v0.1.0)</a>
</p>

---

## 实机双臂协作演示

下图为 **NVIDIA Isaac Lab 2.3 (RTX)** 上全程**零仿真器物体真值特权**的完整三步双臂收纳演示：左手勾握拉手拉开抽屉（≥125 mm）→ 右手将黄色目标方块对准掌心正下方后触发固定手腕 RGB-D **GraspQP** 力封闭抓起并放入抽屉 → 左手推合抽屉（≤32 mm）通关：

<p align="center">
  <img src="docs/assets/demo_bimanual_organizer.gif" alt="双臂协作收纳演示（头部视角 + 左右腕下掌心视角）" width="88%" />
</p>

> **完整原版高清视频下载（GitHub Release [`v0.1.0`](https://github.com/wxx7777/dex-skydive/releases/tag/v0.1.0)）：**
> - [1080p 分段加速三视角展示（`bimanual-organizer-showcase-1080p.mp4`，41s）](https://github.com/wxx7777/dex-skydive/releases/download/v0.1.0/bimanual-organizer-showcase-1080p.mp4)
> - [2.5K 完整六路 RGB-D + 实时控制台录屏（`bimanual-organizer-6view-rgbd-2k.mp4`，53s）](https://github.com/wxx7777/dex-skydive/releases/download/v0.1.0/bimanual-organizer-6view-rgbd-2k.mp4)

---

## 核心设计理念：严格大脑 / 小脑解耦与零特权评测

用 VLM 或 GUI Agent（如 Skydive）评测人形双臂灵巧操作，常见两大痛点：直接控 58 个关节超出了高层视觉推理模型的动作粒度，而写死的“自动抓取宏”又常偷读仿真器物体真值并替机械臂自动瞄准，掩盖了模型真实的 3D 空间感知与纠错能力。

**DexSkydive 在架构层强制划分大脑与纯手部小脑的边界：**

| 能力模块 | 负责主体 | 零特权与真实物理约束 |
| :--- | :--- | :--- |
| 视觉识别、避开干扰物与多步规划 | **大脑**（Skydive / VLM / 人类操作员） | 仅接收 3 路机载 RGB-D 画面与非特权本体/触觉状态，**绝不暴露物体世界坐标真值** |
| 3D 掌心对准与双臂路径协同 | **大脑 → 14-DoF 防自碰 QP-IK** | 纯 NumPy 14-DoF QP-IK 实时拦截双臂互碰与臂-躯干碰撞；**绝不替手臂自动瞄准** |
| 掌心局部几何重建 | **机载 RGB-D 感知模块** | 仅由 3 路机载深度图反投影 + 本体胶囊/手部网格自屏蔽重建局部点云与水密网格 |
| 22-DoF 力封闭包裹抓取（`Space`） | **固定手腕 `GraspQP` 小脑** | 优化时手腕位姿严格锁死，仅优化 22 个手指关节；空握或对偏时诚实拒抓 |
| 抓稳判定与防滑掉物检测 | **真实物理触觉闭环** | 三阶段验证：`solver_ok` → `触觉有效手指 ∩ 感知表面邻近手指` 的真实对置指距 → 持续防滑掉物检测 |
| 任务成功评分与可复现轨迹 | **隔离评测器（Grader）** | 严格因果里程碑（`M1 → M2 → M3`）、移出撤销锁存、干扰物静止校验，与 `/api/state` 隔离 |

---

## 3 路机载 RGB-D 传感器与实时 Web 控制台

两套仿真环境均提供完全一致的 **3 路机载 RGB-D 相机**（像素级对齐 RGB + 16-bit 毫米深度 PNG + 伪彩深度图）：

1. **头部第一人称 Ego RGB-D**（`25–135 cm`）：方向天然对齐 `W` 前、`S` 后、`A` 左、`D` 右。
2. **左腕下掌心 L-Wrist RGB-D**（`4–65 cm`）：位于左手腕下方，直视掌心与指尖交互区域。
3. **右腕下掌心 R-Wrist RGB-D**（`4–65 cm`）：位于右手腕下方，直视掌心与指尖交互区域（**抓取时先通过腕下视角将目标物体对齐到掌心方便抓取**）。

<table>
  <tr>
    <td width="44%" align="center">
      <img src="docs/assets/demo_rgbd_6view.gif" alt="六路机载 RGB-D 同步画面" width="100%" /><br/>
      <sub><b>同步六路机载 RGB-D 实时画面</b><br/>（头部 Ego + 左右腕下掌心 RGB 与对齐深度图）</sub>
    </td>
    <td width="56%" align="center">
      <img src="docs/assets/rgbd_cockpit_6view.jpg" alt="DexSkydive Web 控制台" width="100%" /><br/>
      <sub><b>实时 Web 控制台（:8766 / :8765）</b><br/>实时回显 GraspQP 遥测（<code>E_fc=0.05</code> · 8 接触点 · <code>0.0mm</code> 穿模）与因果里程碑</sub>
    </td>
  </tr>
</table>

---

## 双物理引擎对齐：同一台 58-DoF Unitree H2 + 双 Sharpa

同一套 **Unitree H2 + 左右双 Sharpa Wave 22-DoF**、同一套 **`v2-unified` 统一动作空间**、同一套 **14-DoF 防自碰 QP-IK** 与 **零特权 RGB-D `GraspQP` 双手小脑** 同时运行在 **NVIDIA Isaac Lab 2.3 (RTX)** 与 **MuJoCo 3.5 (EGL)** 上：

<p align="center">
  <img src="docs/assets/dual_engine_overview.jpg" alt="Isaac Lab 2.3 RTX 与 MuJoCo 3.5 双仿真引擎对比" width="100%" />
</p>

| 仿真引擎 | 默认端口 | 内置任务 | 触觉与严格评测特性 |
| :--- | :---: | :--- | :--- |
| **NVIDIA Isaac Lab 2.3 (RTX)** | `8766` | `standard`（分拣橙块）与 `dual_sort`（分拣橙块+蓝柱）双臂实验室整理 | PhysX 5 每手独立 `ContactSensor`；严格因果 `M1`（拉开 ≥125mm）→ `M2`（入屉、松手且静置，移出则撤销锁存）→ `M3`（推合 ≤32mm）+ 干扰物安全检测 |
| **MuJoCo 3.5 (EGL)** | `8765` | `pick_place`（橙块入盘稳持 1.0s）与 `stand_pin`（螺栓蓝底朝下立入绿靶 1.5s） | 真实 MuJoCo 外接触滤波；逐控制步精确稳定计时；一手抓放期间另一只持物手防滑反射不中断 |

---

## 系统架构

<p align="center">
  <img src="docs/assets/architecture.svg" alt="DexSkydive 系统架构图" width="100%" />
</p>

核心模块说明：
- **`src/dex_skydive/bimanual_ik.py`**：纯 NumPy **14-DoF 双臂防自碰 QP-IK**，采用 Cholesky 对偶化简 + 对角预处理投影 Gauss-Seidel 求解，单臂模式下精确消去冻结臂变量（~2 次迭代收敛），具备预测式速度阻尼防碰撞屏障（双臂互碰 + 臂-躯干/头部）、求解后非线性安全回退与 NaN/Inf 防火墙。
- **`src/dex_skydive/rgbd_perception.py`**：零特权机载 RGB-D 局部几何重建，完成深度 ROI 反投影、本体连杆胶囊与手部网格 SDF 自屏蔽、连通域聚类、桌面 2.5D 补全 / 悬空拉手沿视线增厚与水密外法线网格生成。
- **`src/dex_skydive/graspqp_hand/`**：基于开源 ETH RSL [`leggedrobotics/graspqp`](https://github.com/leggedrobotics/graspqp)（Warp SDF + `qpth` 摩擦锥力封闭 QP）封装的左右双手 22-DoF 固定手腕小脑，左右手 FK 与 MuJoCo / Isaac Lab 误差均 `< 0.0001 mm`，结合逐指笛卡尔归一化 $J_f^T f_{\text{QP}}^*$ 法向平衡预紧。
- **`src/dex_skydive/action_spec.py`**：统一跨仿真器动作规范（`v2-unified`）、严格有限值动作参数校验与双环境共享的 Skydive 提示词构造器（`build_skydive_prompt`）。

---

## 统一跨仿真器键位（`v2-unified`）与 HTTP API

| 按键 / 指令 | MuJoCo (`:8765`) & Isaac Lab (`:8766`) 完全统一语义 |
| :--- | :--- |
| `[` / `]` / `\` | 切换 **左臂 L** / **右臂 R** / **双臂同步协同 L+R**（切单臂时非激活手保持原有持握与防滑） |
| `1` / `2` / `3` | 步长档位：精细 `10mm / 5°` · 标准 `25mm / 12°` · 快速 `60mm / 26°` |
| `Tab` | 切换 `World`（对齐 Ego 头部视角） / `Tool`（手腕局部）坐标系 |
| `W/S`, `A/D`, `E/Q` | 前后 `±X`、左右 `±Y`、上下 `±Z` 平移（`both` 模式下双臂同步平移） |
| `N` / `M` | 双臂对称靠拢 / 分开（总间距变化 10 / 25 / 60 mm，受 QP-IK 防自碰保护） |
| `I/K`, `J/L`, `U/O` | 绕指尖抓握中心俯仰、偏航、滚转 |
| `Y / 7 / 8 / 9 / 0` | 统一五指手型：`Y` 全张开 · `7` 二指捏 · `8` 五指握 · `9` 勾握 · `0` 食指按压 |
| `Z` / `X` · `F/G/R/T` | 连续放松/收紧 · 单指屈伸/外展微调 |
| `Space` / `C` | 固定手腕 RGB-D **GraspQP** 22-DoF 力封闭抓稳 / **原地柔顺放手** |
| `P` / `Esc` / `Shift+R` | 撤销（保持持握不松手） / 紧急锁定实测关节 / 重置场景 |
| `bimanual_delta` (API) | 同步双臂任意 6-DoF 增量控制（单步 14-DoF 防自碰 QP-IK 联合求解） |

---

## 快速开始

### 1. 本地 CPU 开发与回归测试（无需 GPU）

支持 macOS 与 Linux（Python `3.11–3.13`）：

```bash
git clone https://github.com/wxx7777/dex-skydive.git
cd dex-skydive
python -m venv .venv && source .venv/bin/activate
python -m pip install -e ".[dev]"

# 查看任务并运行 34 项确定性 CPU 回归测试（约 0.6s）
dex-skydive tasks
pytest -v -rs
```

### 2. 完整 GPU 仿真部署（NVIDIA RTX · Ubuntu 22.04）

完整 58-DoF 物理与 RGB-D GraspQP 需要 CUDA GPU（已在 RTX 4090 上验证），以及 PyTorch (CUDA)、[`leggedrobotics/graspqp`](https://github.com/leggedrobotics/graspqp)（Warp + `qpth`）、`mujoco>=3.5`（EGL）；`:8766` 还需 NVIDIA Isaac Sim 5.1 + Isaac Lab 2.3。

通过环境变量或已被 `.gitignore` 忽略的 `.env.local` 配置远端 GPU 主机：

```bash
cat > .env.local <<'EOF'
export DEX_REMOTE_HOST="user@your-gpu-host"
export DEX_GPU_ID="0"
export DEX_ISAAC_ROOT="/data/isaac"
EOF

# 首次在远端 Ubuntu GPU 服务器安装统一环境与 H2/Sharpa 官方资产
bash scripts/setup_isaaclab_sharpa_4090.sh

# 同步源码并验证离屏 EGL 渲染
bash scripts/deploy_4090.sh

# 启动 MuJoCo 控制台 (http://127.0.0.1:8765) 与 Isaac Lab RTX 控制台 (http://127.0.0.1:8766)
bash scripts/run_4090.sh        # 支持: tunnel | start | status | stop
bash scripts/run_isaac_4090.sh  # 支持: all | start | status | stop | tunnel
```

---

## 致谢与许可

本项目基于以下优秀开源项目构建：
- **宇树科技 Unitree Robotics** — [`unitree_ros`](https://github.com/unitreerobotics/unitree_ros)（`h2_description`）
- **Sharpa Robotics** — [`sharpa-urdf-usd-xml`](https://github.com/sharpa-robotics/sharpa-urdf-usd-xml)（`wave_01` 左右 22-DoF 灵巧手）
- **ETH Zurich RSL** — [`leggedrobotics/graspqp`](https://github.com/leggedrobotics/graspqp)（Warp SDF + 可微 QP 力封闭抓握）
- **NVIDIA** — [`isaac-sim/IsaacLab`](https://github.com/isaac-sim/IsaacLab)
- **Google DeepMind** — [`mujoco`](https://github.com/google-deepmind/mujoco)

代码采用 [MIT License](LICENSE) 开源；第三方机器人模型与网格遵循各自上游仓库协议。
