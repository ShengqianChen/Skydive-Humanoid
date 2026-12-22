<p align="center">
  <a href="https://github.com/wxx7777/dex-skydive/releases/tag/v0.1.0">
    <img src="docs/assets/hero_banner.png" alt="DexSkydive · Unitree H2 双臂 + 双 Sharpa Wave" width="100%" />
  </a>
</p>

<h1 align="center">DexSkydive</h1>

<p align="center">
  面向 VLM / GUI Agent 的 <b>Unitree H2 + 双 Sharpa Wave（58 自由度）</b>零特权双臂灵巧操作平台，同时支持 <b>Isaac Lab RTX</b> 与 <b>MuJoCo</b>。
</p>

<p align="center">
  <a href="https://github.com/wxx7777/dex-skydive/actions/workflows/ci.yml"><img src="https://github.com/wxx7777/dex-skydive/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-22c55e.svg" alt="MIT License" /></a>
  <img src="https://img.shields.io/badge/Python-3.11+-3b82f6.svg" alt="Python 3.11+" />
  <a href="https://github.com/wxx7777/dex-skydive/releases/tag/v0.1.0"><img src="https://img.shields.io/badge/Release-v0.1.0%20高清演示-06b6d4.svg" alt="Release v0.1.0" /></a>
</p>

<p align="center">
  <a href="README.md">English</a> · <b>简体中文</b> · <a href="#快速开始">快速开始</a> · <a href="https://github.com/wxx7777/dex-skydive/releases/tag/v0.1.0">原版高清视频</a>
</p>

---

## 实机演示

**NVIDIA Isaac Lab 2.3 (RTX)** 上的完整三步双臂收纳任务（全程零仿真器物体真值特权）：左手拉开抽屉 → 右手将目标块对准掌心后触发固定手腕 RGB-D **GraspQP** 力封闭抓放 → 左手推合抽屉。

<p align="center">
  <img src="docs/assets/demo_bimanual_organizer.gif" alt="双臂协作收纳演示" width="88%" />
</p>

<p align="center">
  <sub>
    原版高清 MP4 下载（<a href="https://github.com/wxx7777/dex-skydive/releases/tag/v0.1.0">Release v0.1.0</a>）：
    <a href="https://github.com/wxx7777/dex-skydive/releases/download/v0.1.0/bimanual-organizer-showcase-1080p.mp4">1080p 三视角精剪版（41s）</a> ·
    <a href="https://github.com/wxx7777/dex-skydive/releases/download/v0.1.0/bimanual-organizer-6view-rgbd-2k.mp4">2.5K 六路 RGB-D 控制台录屏（53s）</a>
  </sub>
</p>

---

## 核心特性

- **严格零特权**：抓取与 `/api/state` 绝不读取仿真器物体真值坐标，局部几何完全由机载深度图实时重建。
- **大脑与手部小脑解耦**：VLM / Agent（或人类）控制 2×7-DoF 双臂对位；按 `Space` 时手腕锁死，由 **GraspQP** 优化 22-DoF 手指力封闭抓取，再经真实物理触觉与掉物检测闭环验证。
- **14-DoF 防自碰 QP-IK**：纯 NumPy 求解器实时拦截双臂互碰与臂-躯干/头部碰撞，支持单臂切换与双臂同步协同。
- **双引擎一套接口**：同一台 58-DoF Unitree H2 + 双 Sharpa、同一套 3 路机载 RGB-D 与 `v2-unified` 键位，无缝运行在 **Isaac Lab 2.3 RTX**（`:8766`）和 **MuJoCo 3.5**（`:8765`）。

---

## 3 路机载 RGB-D 与 Web 控制台

头部 Ego（`25–135 cm`）+ 左右腕下掌心（`4–65 cm`）共 6 路对齐 RGB-D 画面，配合实时 `GraspQP` 遥测与严格因果评分：

<table>
  <tr>
    <td width="44%" align="center">
      <img src="docs/assets/demo_rgbd_6view.gif" alt="六路机载 RGB-D" width="100%" /><br/>
      <sub><b>六路机载 RGB-D 同步画面</b>（头部 + 左右腕下掌心）</sub>
    </td>
    <td width="56%" align="center">
      <img src="docs/assets/rgbd_cockpit_6view.jpg" alt="DexSkydive Web 控制台" width="100%" /><br/>
      <sub><b>实时 Web 控制台</b>（<code>E_fc=0.05</code> · 8 接触点 · <code>0.0mm</code> 穿模）</sub>
    </td>
  </tr>
</table>

## 双物理引擎对比

<p align="center">
  <img src="docs/assets/dual_engine_overview.jpg" alt="Isaac Lab RTX 与 MuJoCo 3.5 对比" width="100%" />
</p>

---

## 快速开始

### 本地 CPU 运行回归测试（无需 GPU）

```bash
git clone https://github.com/wxx7777/dex-skydive.git && cd dex-skydive
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -v -rs
```

### 部署完整 GPU 仿真环境（NVIDIA RTX · Ubuntu 22.04）

将远端 GPU 主机写入 `.env.local`（已被 `.gitignore` 忽略），一键安装并启动控制台：

```bash
echo 'export DEX_REMOTE_HOST="user@your-gpu-host"' > .env.local
bash scripts/setup_isaaclab_sharpa_4090.sh   # 首次安装 Isaac Lab 2.3 + MuJoCo 3.5 + GraspQP + H2/Sharpa 资产
bash scripts/deploy_4090.sh                  # 同步代码并校验 EGL 渲染
bash scripts/run_4090.sh                     # 启动 MuJoCo 控制台    -> http://127.0.0.1:8765
bash scripts/run_isaac_4090.sh               # 启动 Isaac Lab RTX   -> http://127.0.0.1:8766
```

---

## 技术参考（点击展开）

<details>
<summary><b>系统架构与模块划分</b></summary>
<br/>
<p align="center">
  <img src="docs/assets/architecture.svg" alt="DexSkydive 系统架构图" width="100%" />
</p>

- `src/dex_skydive/bimanual_ik.py` — 纯 NumPy 14-DoF 双臂防自碰 QP-IK（冻结臂消元、预测式防碰撞屏障、非线性安全回退与 NaN/Inf 防火墙）。
- `src/dex_skydive/rgbd_perception.py` — 机载深度反投影、本体自屏蔽、连通域聚类、局部表面补全与水密网格重建。
- `src/dex_skydive/graspqp_hand/` — 基于 [`leggedrobotics/graspqp`](https://github.com/leggedrobotics/graspqp) 的左右手 22-DoF 固定手腕力封闭小脑（Warp SDF + `qpth` + 逐指法向平衡预紧）。
- `src/dex_skydive/action_spec.py` — 统一 `v2-unified` 动作空间、参数校验与双环境共享的 Skydive 提示词构造器。
- `src/dex_skydive/core/`, `envs/`, `web/` — MuJoCo 3.5 模型装配、`pick_place` / `stand_pin` 任务、触觉验证与 FastAPI 服务（`:8765`）。
- `src/dex_skydive/isaac_lab/` — 模块化 Isaac Lab 2.3 RTX 包（`assets_builder`、`config`、`scene`、`motion`、`evaluator`、`lab_env`、`web_server`，`:8766`）。

</details>

<details>
<summary><b>统一跨仿真器键位（<code>v2-unified</code>）</b></summary>
<br/>

MuJoCo（`:8765`）与 Isaac Lab（`:8766`）语义完全一致：

| 按键 / 指令 | 说明 |
| :--- | :--- |
| `[` / `]` / `\` | 切换 **左臂 L** / **右臂 R** / **双臂同步 L+R**（非激活手维持原有持握） |
| `1` / `2` / `3` | 步长档位：`10mm / 5°` · `25mm / 12°` · `60mm / 26°` |
| `Tab` | 切换 `World`（对齐头部视角）/ `Tool`（手腕局部）坐标系 |
| `W/S`, `A/D`, `E/Q` | 前后 `±X`、左右 `±Y`、上下 `±Z` 平移 |
| `N` / `M` | 双臂对称靠拢 / 分开（受 QP-IK 防自碰保护） |
| `I/K`, `J/L`, `U/O` | 绕抓握中心俯仰、偏航、滚转 |
| `Y / 7 / 8 / 9 / 0` | 五指手型：`open` · `pinch` · `power` · `hook` · `poke` |
| `Z` / `X` · `F/G/R/T` | 放松 / 收紧闭合度 · 单指微调 |
| `Space` / `C` | 固定手腕 RGB-D **GraspQP** 抓稳 / **原地柔顺放手** |
| `P` / `Esc` / `Shift+R` | 撤销（保持抓握）/ 紧急锁定实测关节 / 重置场景 |
| `bimanual_delta` | API 同步双臂 14-DoF 增量：`{"left": [dx,dy,dz], "right": [dx,dy,dz]}` |

</details>

<details>
<summary><b>HTTP 接口与可复现轨迹</b></summary>
<br/>

- `GET /api/state` — 非特权 Agent 状态（不含仿真器物体真值坐标）。
- `GET /api/prompt` — 一键复制的 Skydive / VLM 系统提示词（含“抓取时使得被抓取物体在掌心方便抓取”引导）。
- `GET /api/frame/{cam}` 与 `GET /api/depth/{cam}` — 帧序号锁定的 RGB JPEG 与 16-bit 毫米深度 PNG（`ego`、`left_wrist`、`right_wrist`）。
- `POST /api/action`（`:8765`）/ `POST /api/cmd`（`:8766`）— 同步执行动作指令。
- `GET /api/trace` — 完整可回放动作日志（含隔离的 `grader` 评测状态）。

</details>

---

## 致谢与许可

基于 [Unitree `unitree_ros`](https://github.com/unitreerobotics/unitree_ros)、[Sharpa `sharpa-urdf-usd-xml`](https://github.com/sharpa-robotics/sharpa-urdf-usd-xml)、[ETH RSL `graspqp`](https://github.com/leggedrobotics/graspqp)、[NVIDIA Isaac Lab](https://github.com/isaac-sim/IsaacLab) 与 [MuJoCo](https://github.com/google-deepmind/mujoco) 构建。

代码采用 [MIT License](LICENSE) 开源。
