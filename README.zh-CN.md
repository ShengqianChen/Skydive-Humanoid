<p align="center">
  <img src="assets/casia-mais-drl-bigai.png" width="760" alt="中国科学院自动化研究所（CASIA） · 多模态人工智能系统全国重点实验室（SKL-MAIS） · DRL CASIA · 北京通用人工智能研究院（BIGAI）">
</p>

<h1 align="center">Skydive-Humanoid</h1>

<p align="center">
  <a href="https://shengqianchen.github.io/Skydive-Humanoid/"><img src="docs/media/skydive-humanoid.webp" alt="Skydive-Humanoid · 宇树 Unitree G1（真机与仿真全身操控）与 Unitree H2 + 双 Sharpa Wave（58 自由度双臂灵巧操作）联合平台。" width="100%"></a>
</p>

<p align="center">
  <a href="https://shengqianchen.github.io/Skydive-Humanoid/#real"><img src="docs/links/demo.svg" height="40" alt="Watch demo"></a>
  <a href="#快速开始"><img src="docs/links/quick.svg" height="40" alt="Quick start"></a>
  <a href="#操作指南"><img src="docs/links/controls.svg" height="40" alt="Controls"></a>
  <a href="README.md"><img src="docs/links/en.svg" height="40" alt="English"></a>
</p>

**Skydive-Humanoid** 让 Skydive 直接通过浏览器操控双足人形机器人，现同时覆盖两大互补平台：

- **宇树 Unitree G1（真机部署 & MuJoCo Real2Sim 全身操控）**：每次点击执行离散全身或 **BrainCo Revo2Touch** 灵巧手原语，由 **Anchor 1** 以 50 Hz 闭环跟踪骨盆、双腕与双踝，并在网页端实时刷新头部 Ego RGB-D、本体 HUD 与指尖触觉反馈。
- **[宇树 Unitree H2 + 双 Sharpa Wave 58 自由度](#h2-bimanual)**：面向 `2×7-DoF` 双臂 + `2×22-DoF` 灵巧手的双臂灵巧操作平台，在 **NVIDIA Isaac Lab 2.3 (RTX)** 与 **MuJoCo 3.5** 双物理引擎上共享 3 路机载 RGB-D（头部 Ego + 左右腕下掌心）、14-DoF 防自碰 QP-IK 与固定手腕 RGB-D **ETH RSL GraspQP** 力封闭抓握。

> **真机部署严格仅使用机载本体感知（无外部第三方相机 · 无动捕 · 无物体特权真值）**
>
> 在真实 Unitree G1 部署中，Skydive 看到的全部信息均来自**机器人机载传感器**，并以可视化方式直接呈现在网页控制台中：
> 1. **第一人称（Ego）RGB-D 数据**：仅使用头部机载 Intel RealSense **D455 / D435i** 实时彩色图与非对齐原始米制深度图（`0.0–2.0 m`，无任何第三人称外置相机）。
> 2. **机载本体数据（Proprioception）**：实时订阅 `rt/lowstate` 的 29 自由度关节角与 IMU 俯仰/侧倾角，在网页 HUD 中实时渲染为 **3D MuJoCo G1 正面与侧面全身姿态图** 以及 **双臂俯视 X-Y 工作空间雷达**（含相机视锥与红框限位提醒）。
> 3. **灵巧手触觉反馈（Tactile Feedback）**：实时读取双 **BrainCo Revo2Touch** 五指指尖三维力传感器，驱动**平行夹爪触觉自适应恒力夹持**（轻物 `180 mA` / 重物 `500 mA`），并在网页端以 **5 指闭合条、指尖受力 LED 灯、抓握/抓空语义徽章（`稳固抓握` / `疑似抓空`）及动作执行回执**直观反馈给 Skydive。

## 视频演示

<table>
  <tr>
    <td width="34%" align="center" valign="top">
      <a href="https://shengqianchen.github.io/Skydive-Humanoid/#real"><img src="docs/media/real-robot.webp" width="320" alt="宇树 G1 真机由 Skydive 自主控制抓取瓶子并放到蓝色盘子上。"></a>
      <br><strong>宇树 G1 真机 · 抓取与放置</strong>
      <br><a href="https://shengqianchen.github.io/Skydive-Humanoid/#real">完整真机实录 · 1× · 03:26</a>
    </td>
    <td width="33%" align="center" valign="top">
      <a href="https://shengqianchen.github.io/Skydive-Humanoid/#drawer"><img src="docs/media/carry.webp" width="320" alt="仿真 G1 将可乐罐搬运到抽屉并松手。"></a>
      <br><strong>仿真第三人称回放</strong>
      <br><a href="https://shengqianchen.github.io/Skydive-Humanoid/#drawer">原速 · 02:35</a>
    </td>
    <td width="33%" align="center" valign="top">
      <a href="https://shengqianchen.github.io/Skydive-Humanoid/#console"><img src="docs/media/console.webp" width="320" alt="头部 RGB 与深度随网页控制实时刷新。"></a>
      <br><strong>仿真控制台 · RGB 与深度</strong>
      <br><a href="https://shengqianchen.github.io/Skydive-Humanoid/#console">10× · 01:04</a>
    </td>
  </tr>
  <tr>
    <td width="34%" align="center" valign="top">
      <a href="https://shengqianchen.github.io/Skydive-Humanoid/#h2-bimanual"><img src="docs/media/h2-bimanual.webp" width="320" alt="宇树 Unitree H2 + 双 Sharpa Wave 第三人称视角三步双臂协作收纳。"></a>
      <br><strong>宇树 H2 + 双 Sharpa · 第三人称</strong>
      <br><a href="https://shengqianchen.github.io/Skydive-Humanoid/#h2-bimanual">完整第三人称视频 · 00:53</a>
    </td>
    <td width="33%" align="center" valign="top">
      <a href="#h2-rgbd-cockpit"><img src="docs/media/h2-rgbd-6view.webp" width="320" alt="宇树 Unitree H2 六路机载 RGB-D：头部 Ego 与左右腕下掌心同步深度图。"></a>
      <br><strong>宇树 H2 · 六路机载 RGB-D</strong>
      <br><a href="#h2-rgbd-cockpit">头部 Ego + 左右腕下掌心深度</a>
    </td>
    <td width="33%" align="center" valign="top">
      <a href="#h2-reference"><img src="docs/media/h2-cockpit.webp" width="320" alt="宇树 Unitree H2 + 双 Sharpa 实时控制台与 GraspQP 22-DoF 遥测。"></a>
      <br><strong>宇树 H2 · GraspQP 22-DoF 控制台</strong>
      <br><a href="#h2-reference">Isaac Lab RTX &amp; MuJoCo · 键位与 API</a>
    </td>
  </tr>
</table>

## 真机部署核心特性

- **双进程安全解耦架构（`anchor1_zmq`）**：
  - **进程 1（官方实时 C++ Anchor 1 TensorRT）**：唯一拥有 500 Hz `rt/lowcmd` 电机下发权限、启动保持、看门狗与阻尼保护的实时进程（`scripts/start_anchor1_cpp.sh`）。
  - **进程 2（Python 网页控制台 + Ego RGB-D + Revo2Touch + 3D HUD）**：**绝不写任何全身电机 DDS**，仅通过本地 ZMQ 发送高层 5 点位姿与启停指令（`scripts/start_web_panel.sh`）。
- **Skydive 极简无吊装防摔安全模式（默认启用）**：网页端默认完全隐藏并以 HTTP 403 拦截所有 `STOP / 阻尼` 及启停按钮，彻底防止 Skydive 在无吊装场景误触阻尼导致摔机；机器人准备站立（`prepare`）、解锁控制（`start`）、RL 平衡稳站锁定（`pause`）与二次确认阻尼退出（`stop`）统一由人工在独立终端运行本地令牌鉴权脚本 `scripts/operator_cli.py` 控制。
- **统一 5 点 `teleop` 步态与对称抬臂**：双足前后左右走路与原地转向全部在 `teleop` 模式下完成，**走路时举高的手臂绝不掉落**；手腕目标姿态随高度自然上扬且左右严格镜像，手臂步幅标定为柔和防打飞档位（`精细 5cm / 标准 7cm / 大步 10cm`）。
- **平行夹爪触觉自适应抓握**：BrainCo Revo2Touch 张开时大拇指常驻对掌位构成 C 形平行夹口，闭合时 0 延迟等速对向直夹（避免甩拇指把目标碰飞），≥2 指检测到指尖法向力后自动切入自适应恒力电流夹持。
- **可视化本体感知 HUD**：将机载本体与触觉状态直接可视化到网页同屏中——包含 Jetson 无头 EGL 实时渲染的 **3D MuJoCo G1 正面/侧面全身视图**（~10 ms）、**双臂俯视 X-Y 雷达**、**双灵巧手 5 指闭合与指尖受力灯**及**实测位移/抓握回执条**。

## 快速开始

### 1. 宇树 G1 · MuJoCo 仿真模式

在有图形显示的电脑上使用 Python 3.11 或 3.12。仓库包含场景和 Anchor 1 ONNX 权重，可在 CPU 上推理。

```bash
git clone https://github.com/ShengqianChen/Skydive-Humanoid.git
cd Skydive-Humanoid
python -m pip install -r requirements.txt
python server.py --open-browser
```

默认打开[本机控制台](http://127.0.0.1:8765/)。点击顶栏切换场景，让 Skydive 访问该本地网页即可开控。

### 2. 宇树 G1 · 真机部署（仅 Ego RGB-D + 本体 + 触觉）

在 G1 机载 Jetson 上（已部署官方 [ArchonRobotics Anchor 1](https://github.com/ArchonRobotics/anchor) 至 `/home/unitree/anchor`，接入头部 RealSense D455/D435i 及 RS-485 BrainCo Revo2Touch 双手）：

```bash
# 终端 1：启动实时 C++ Anchor 1 控制器（进入安全 READY 待命态）
bash scripts/start_anchor1_cpp.sh enP8p1s0

# 终端 2：启动 Skydive 极简安全网页 + 头部 Ego RGB-D + Revo2Touch + 3D HUD
bash scripts/start_web_panel.sh enP8p1s0 brainco 8765

# 终端 3：人工安全终端控制启停（1=准备站立, 2=解锁网页控制, 3=稳站暂停, 4=二次确认阻尼退出）
python scripts/operator_cli.py
```

- 无真机时可在笔记本离线干跑体验真机控制台与 HUD：
  ```bash
  python server.py --backend real --dry-run --control-mode anchor1_zmq --camera mock --hand-type mock --open-browser
  ```
- 更多硬件接线、相机与排障细节见 [README_REAL_ROBOT.md](README_REAL_ROBOT.md)。

### 3. 宇树 Unitree H2 + 双 Sharpa Wave 58 自由度（Isaac Lab RTX & MuJoCo）

#### 3.1 本地 CPU 运行回归测试（macOS / Linux · Python `3.11–3.13`）

```bash
cd dex-skydive
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -v -rs
```

#### 3.2 部署完整 GPU 仿真环境（NVIDIA RTX · Ubuntu 22.04）

**已验证硬件/驱动环境**：NVIDIA RTX GPU（显存 `≥ 16 GB`，实测 RTX 4090 24 GB，双引擎并行约占 `8.1 GB`）、驱动 `≥ 550`、CUDA `12.x`，磁盘预留 `~25 GB`（用于 Isaac Sim 5.1 与机器人资产）。

在 `dex-skydive/` 目录内复制 [`.env.example`](dex-skydive/.env.example) 为 `.env.local`，填写远端 GPU 主机与 `DEX_ISAAC_ROOT`，并在阅读 [NVIDIA Omniverse 许可协议](https://docs.omniverse.nvidia.com/platform/latest/common/NVIDIA_Omniverse_License_Agreement.html) 后显式配置 `OMNI_KIT_ACCEPT_EULA=YES`（遥测 `PRIVACY_CONSENT` 默认为 `N`）：

```bash
cd dex-skydive
cp .env.example .env.local
# 编辑 .env.local：填写 DEX_REMOTE_HOST 并取消注释 OMNI_KIT_ACCEPT_EULA="YES"

bash scripts/setup_isaaclab_sharpa_4090.sh   # 首次安装锁定版本 Isaac Lab 2.3 + MuJoCo 3.5 + GraspQP + H2/Sharpa
bash scripts/deploy_4090.sh                  # 同步代码并校验 EGL 渲染
bash scripts/run_4090.sh                     # 启动 MuJoCo 控制台    -> http://127.0.0.1:8765
bash scripts/run_isaac_4090.sh               # 启动 Isaac Lab RTX   -> http://127.0.0.1:8766
```

通过 Python 客户端接入任意一套仿真控制台：

```bash
python examples/agent_client.py --url http://127.0.0.1:8766 --engine isaac
```

## 操作指南

<p align="center">
  <a href="docs/media/controls.webp"><img src="docs/media/controls.webp" width="100%" alt="控制台界面：上方是头部 Ego RGB 与深度画面，下方从左到右是下肢、腰部、右臂和左臂控制区。"></a>
</p>

**先试一次抓取（宇树 G1 MuJoCo 仿真）。** 选择「可乐→抽屉」并重置场景，选「标准 4cm」，用最右侧的左臂面板操作。等画面刷新后再点下一次。

| 动作 | 按钮 | 次数 |
| --- | --- | ---: |
| 抬手越过罐顶 | 左臂抬高 | 2 |
| 向罐子靠近 | 左臂右移 | 5 |
| 让手掌降到罐身旁 | 左臂放低 | 4 |
| 合拢手指 | 左手包握 | 1 |
| 抬起并保持 | 左臂抬高 → 保持稳定 | 3 → 1 |

蓝盘场景只需把第二步改为右移 **3 次**。在真机模式下，点击「右手包握 / 左手包握」后直接查看网页中的**触觉卡片与动作回执**：显示绿色 **稳固抓握 (N指受力)** 说明已可靠夹住物体可放心抬手；若显示橙色 **疑似抓空 (无受力)**，请先张开手并结合 Ego RGB-D 与俯视雷达微调后再抓。宇树 H2 + 双 Sharpa Wave 的 `v2-unified` 键位与 HTTP 接口详见下方[技术参考](#h2-reference)。

<details>
<summary><strong>让 Skydive 执行抓取放置任务</strong></summary>

让 Skydive 打开运行中的控制台，可以给它下面这段任务指令：

> 只使用网页上的按钮，拿起桌上的目标瓶子/可乐罐并放到蓝色盘子上（或放进打开的抽屉里），然后张开手释放。每次动作后综合查看顶部 Ego RGB、深度图、3D 正/侧面全身姿态、俯视雷达和指尖触觉状态；如果俯视雷达提示触及边界，请先用下肢前进靠近；如果触觉显示疑似抓空，请先张开并微调位置再重抓。

</details>

<details>
<summary><strong>启动、录像与测试</strong></summary>

- Windows 安装依赖后可以双击 `start_server.bat`；macOS 可运行 `./start_server.command`；Linux/macOS 也可运行 `./start_server.sh`。
- 手动指定蓝盘场景时运行 `python server.py --scene plate --open-browser`，端口被占用时加上 `--port 0`。
- 仿真模式首次动作时自动开始录制第三人称视频，点击「停止并保存」保存至 `recordings/`。
- 运行 `python -m unittest -v` 检查 Anchor 1 数值一致性与抓取接触测试（[test_can_grasp.py](test_can_grasp.py)）。

</details>

<a id="h2-bimanual"></a>

## 双臂灵巧操作：宇树 Unitree H2 + 双 Sharpa Wave

面向 VLM / GUI Agent 的 **Unitree H2 + 双 Sharpa Wave（58 自由度）**双臂灵巧操作平台，同时支持 **NVIDIA Isaac Lab 2.3 (RTX)** 与 **MuJoCo 3.5**。

### 核心特性

- **大脑与手部小脑解耦**：VLM / Agent（或人类）控制 2×7-DoF 双臂对位；按 `Space` 时手腕锁死，由机载 RGB-D **GraspQP** 求解 22-DoF 手指力封闭抓取，并经真实物理触觉与掉物检测闭环验证。
- **14-DoF 防自碰 QP-IK**：纯 NumPy 求解器实时拦截双臂互碰与臂-躯干/头部碰撞，支持单臂切换与双臂同步协同。
- **双引擎一套接口**：同一台 58-DoF Unitree H2 + 双 Sharpa、同一套 3 路机载 RGB-D 与 `v2-unified` 键位，无缝运行在 **Isaac Lab 2.3 RTX**（`:8766`）和 **MuJoCo 3.5**（`:8765`）。

<a id="h2-demo"></a>

### 双臂协作收纳演示

**NVIDIA Isaac Lab 2.3 (RTX)** 上的完整三步双臂收纳任务：左手拉开抽屉 → 右手将目标块对准掌心后触发固定手腕 RGB-D **GraspQP** 力封闭抓放 → 左手推合抽屉。

<table>
  <tr>
    <td width="50%" align="center">
      <a href="https://shengqianchen.github.io/Skydive-Humanoid/#h2-bimanual"><img src="docs/media/h2-bimanual.webp" alt="宇树 H2 + 双 Sharpa 第三人称双臂收纳演示" width="100%" /></a><br/>
      <sub><b>第三人称视角</b> · <a href="https://shengqianchen.github.io/Skydive-Humanoid/#h2-bimanual">观看完整高清视频（1440×1080 · 00:53）</a></sub>
    </td>
    <td width="50%" align="center">
      <img src="dex-skydive/docs/assets/demo_bimanual_organizer.gif" alt="双臂协作收纳三视角演示" width="100%" /><br/>
      <sub><b>三视角协作展示</b>（Isaac Lab RTX）</sub>
    </td>
  </tr>
</table>

<a id="h2-rgbd-cockpit"></a>

### 3 路机载 RGB-D 与 Web 控制台

头部 Ego（`25–135 cm`）+ 左右腕下掌心（`4–65 cm`）共 6 路对齐 RGB-D 画面，配合实时 `GraspQP` 遥测与任务进度反馈：

<table>
  <tr>
    <td width="44%" align="center">
      <img src="dex-skydive/docs/assets/demo_rgbd_6view.gif" alt="六路机载 RGB-D" width="100%" /><br/>
      <sub><b>六路机载 RGB-D 同步画面</b>（头部 + 左右腕下掌心）</sub>
    </td>
    <td width="56%" align="center">
      <img src="dex-skydive/docs/assets/rgbd_cockpit_6view.jpg" alt="Unitree H2 + 双 Sharpa Web 控制台" width="100%" /><br/>
      <sub><b>实时 Web 控制台</b>（<code>E_fc=0.05</code> · 8 接触点 · <code>0.0mm</code> 穿模）</sub>
    </td>
  </tr>
</table>

### 双物理引擎对比

<p align="center">
  <img src="dex-skydive/docs/assets/dual_engine_overview.jpg" alt="Isaac Lab RTX 与 MuJoCo 3.5 对比" width="100%" />
</p>

<a id="h2-reference"></a>

### 技术参考

<details>
<summary><b>系统架构</b></summary>
<br/>
<p align="center">
  <img src="dex-skydive/docs/assets/architecture.svg" alt="Unitree H2 + 双 Sharpa 系统架构图" width="100%" />
</p>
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
<summary><b>HTTP 接口与服务端评测日志</b></summary>
<br/>

完整调用示例见 [`dex-skydive/examples/agent_client.py`](dex-skydive/examples/agent_client.py)。

- `GET /api/state` — 当前机器人、触觉、GraspQP 与任务里程碑状态。
- `GET /api/prompt` — 一键复制的 Skydive / VLM 系统提示词（含“抓取时使得被抓取物体在掌心方便抓取”引导）。
- `GET /api/frame/{cam}` 与 `GET /api/depth/{cam}` — 同步 RGB JPEG 与 16-bit 毫米深度 PNG（`ego`、`left_wrist`、`right_wrist`）。
- `POST /api/action`（`:8765`）/ `POST /api/cmd`（`:8766`）— 同步执行动作指令。
- `GET /api/trace` — 脱敏后的可回放动作轨迹 JSON；正式评测如需落盘完整服务端评分日志，可在服务端设置 `DEX_GRADER_LOG_DIR`（或 `--grader-log-dir`）。

</details>

<details>
<summary><b>RTX 4090 实测验证指标（多随机种子脚本化通关检验）</b></summary>
<br/>

| 检验项目（RTX 4090 · GPU 0） | 实测数据 |
| :--- | :--- |
| GraspQP 与仿真器正运动学误差（左右 22-DoF） | `0.00002 mm`（MuJoCo） / `0.0001 mm`（Isaac Lab） |
| GraspQP RGB-D 求解耗时与表面穿模 | `~1.3–1.6 s` · `0.0–0.5 mm` 穿模 |
| Isaac Lab `standard` 三步双臂收纳 | `2 / 2` 随机种子（`seed=0, 1`）`SUCCESS = True` |
| MuJoCo `pick_place` 抓放并稳持 1.0s | `3 / 3` 随机种子（`seed=0, 1, 2`）`SUCCESS = True` |
| 自动化测试集（`pytest`） | `53 / 53` 项 4090 GPU 全量通过 · `49` 项 CPU CI（Python `3.11–3.13`）全绿 |

</details>

## 致谢与许可

项目基于 [MuJoCo](https://github.com/google-deepmind/mujoco)、源策未来的 [Anchor 1](https://github.com/ArchonRobotics/anchor)、[宇树 G1 与 H2](https://github.com/unitreerobotics/unitree_ros)（`unitree_sdk2py`）、Intel RealSense D455/D435i、[BrainCo Revo2Touch](https://github.com/BrainCoTech/revo2_description) 与 [Sharpa Wave](https://github.com/sharpa-robotics/sharpa-urdf-usd-xml) 灵巧手、[ETH RSL `graspqp`](https://github.com/leggedrobotics/graspqp) 及 [NVIDIA Isaac Lab](https://github.com/isaac-sim/IsaacLab)。

原创软件采用 [Apache 2.0](LICENSE) 许可，Unitree H2 + 双 Sharpa Wave 模块（`dex-skydive/`）采用 [MIT License](dex-skydive/LICENSE) 许可（引用元数据见 [`dex-skydive/CITATION.cff`](dex-skydive/CITATION.cff)）。随仓库提供的 Anchor 1 权重和模型专用元数据适用 [CC BY-NC 4.0](g1_real2sim_anchor1_skydive_kit/policy/LICENSE)，**仅限非商业使用**。各组件来源和许可见 [NOTICE.md](NOTICE.md)。
