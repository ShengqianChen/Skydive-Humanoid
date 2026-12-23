<p align="center">
  <img src="assets/casia-mais-drl-bigai.png" width="760" alt="CASIA · State Key Laboratory of Multimodal Artificial Intelligence Systems (SKL-MAIS) · DRL CASIA · Beijing Institute for General Artificial Intelligence (BIGAI)">
</p>

<h1 align="center">Skydive-Humanoid</h1>

<p align="center">
  <a href="https://shengqianchen.github.io/Skydive-Humanoid/"><img src="docs/media/skydive-humanoid.webp" alt="Skydive-Humanoid · Unitree G1 (real & MuJoCo whole-body) and Unitree H2 + Dual Sharpa Wave (58-DoF Isaac Lab RTX & MuJoCo)." width="100%"></a>
</p>

<p align="center">
  <a href="https://shengqianchen.github.io/Skydive-Humanoid/#real"><img src="docs/links/demo.svg" height="40" alt="Watch demo"></a>
  <a href="#quick-start"><img src="docs/links/quick.svg" height="40" alt="Quick start"></a>
  <a href="#controls"><img src="docs/links/controls.svg" height="40" alt="Controls"></a>
  <a href="README.zh-CN.md"><img src="docs/links/zh.svg" height="40" alt="中文指南"></a>
</p>

**Skydive-Humanoid** lets Skydive control humanoid robots directly through a browser across two complementary platforms:

- **Unitree G1 (Real Robot & MuJoCo Real2Sim Whole-Body)**: Discrete whole-body and **BrainCo Revo2Touch** dexterous-hand primitives tracked at 50 Hz by **Anchor 1** (pelvis, wrists, and ankles) with onboard ego RGB-D, proprioception HUD, and fingertip tactile feedback.
- **[Unitree H2 + Dual Sharpa Wave 58-DoF](#h2-bimanual)**: Bimanual 2×7-DoF arm + 2×22-DoF dexterous-hand manipulation running identically on **NVIDIA Isaac Lab 2.3 (RTX)** and **MuJoCo 3.5**, powered by 3× onboard RGB-D cameras (`ego`, `left_wrist`, `right_wrist`), 14-DoF collision-avoidance QP-IK, and fixed-wrist RGB-D **ETH RSL GraspQP** force-closure grasping.

> **Onboard-Only Real-Robot Deployment (Zero External Cameras · Zero MoCap · Zero Privileged Object State)**
>
> In real-robot deployment, Skydive observes **strictly onboard robot signals** rendered inside the web console:
> 1. **Egocentric (Ego) RGB-D**: Head-mounted Intel RealSense **D455 / D435i** streaming live first-person RGB and unaligned raw metric depth (`0.0–2.0 m`, no third-person camera feeds).
> 2. **Onboard Proprioception**: Real-time 29-DOF joint states and IMU roll/pitch (`rt/lowstate`), visually rendered inside the browser HUD as **live 3D MuJoCo G1 Front & Side full-body views** plus a **Top-Down X-Y workspace radar** with camera-frustum boundary alerts.
> 3. **Dexterous-Hand Tactile Feedback**: Dual **BrainCo Revo2Touch** fingertip 3D force sensors powering **parallel-gripper tactile adaptive current grasp** (`180 mA` gentle / `500 mA` firm) and live **5-finger closure bars, fingertip contact LEDs, grasp vs. empty-grasp status badges, and action receipts**.

## Demos

<table>
  <tr>
    <td width="34%" align="center" valign="top">
      <a href="https://shengqianchen.github.io/Skydive-Humanoid/#real"><img src="docs/media/real-robot.webp" width="320" alt="Real Unitree G1 picks up a bottle and places it onto a blue plate autonomously via Skydive."></a>
      <br><strong>Real Unitree G1 · Pick &amp; Place</strong>
      <br><a href="https://shengqianchen.github.io/Skydive-Humanoid/#real">Full real-robot run · 1× · 03:26</a>
    </td>
    <td width="33%" align="center" valign="top">
      <a href="https://shengqianchen.github.io/Skydive-Humanoid/#drawer"><img src="docs/media/carry.webp" width="320" alt="Simulated G1 carries the can toward the drawer and opens its hand."></a>
      <br><strong>Sim Third person · Carry &amp; release</strong>
      <br><a href="https://shengqianchen.github.io/Skydive-Humanoid/#drawer">Full sim run · 1× · 02:35</a>
    </td>
    <td width="33%" align="center" valign="top">
      <a href="https://shengqianchen.github.io/Skydive-Humanoid/#console"><img src="docs/media/console.webp" width="320" alt="Head camera RGB and depth views update as the web controls move G1."></a>
      <br><strong>Sim Web console · RGB &amp; depth</strong>
      <br><a href="https://shengqianchen.github.io/Skydive-Humanoid/#console">Screen recording · 10× · 01:04</a>
    </td>
  </tr>
  <tr>
    <td width="34%" align="center" valign="top">
      <a href="https://shengqianchen.github.io/Skydive-Humanoid/#h2-bimanual"><img src="docs/media/h2-bimanual.webp" width="320" alt="Unitree H2 + Dual Sharpa Wave third-person 3-step bimanual drawer organization."></a>
      <br><strong>Unitree H2 + Dual Sharpa · Third person</strong>
      <br><a href="https://shengqianchen.github.io/Skydive-Humanoid/#h2-bimanual">Third-person bimanual run · 00:53</a>
    </td>
    <td width="33%" align="center" valign="top">
      <a href="#h2-rgbd-cockpit"><img src="docs/media/h2-rgbd-6view.webp" width="320" alt="Unitree H2 6-stream onboard RGB-D cameras: head Ego + left & right palmar wrist views."></a>
      <br><strong>Unitree H2 · 6-Stream Onboard RGB-D</strong>
      <br><a href="#h2-rgbd-cockpit">Ego + L/R palmar wrist RGB &amp; depth</a>
    </td>
    <td width="33%" align="center" valign="top">
      <a href="#h2-reference"><img src="docs/media/h2-cockpit.webp" width="320" alt="Unitree H2 + Dual Sharpa Web Cockpit with 14-DoF QP-IK and GraspQP telemetry."></a>
      <br><strong>Unitree H2 · GraspQP 22-DoF Cockpit</strong>
      <br><a href="#h2-reference">Isaac Lab RTX &amp; MuJoCo · Controls &amp; API</a>
    </td>
  </tr>
</table>

## Real-Robot Highlights

- **Decoupled Dual-Process Safety Architecture (`anchor1_zmq`)**:
  - **Process 1 (Real-Time C++ Anchor 1 TensorRT)**: Sole owner of 500 Hz `rt/lowcmd` motor DDS writes, startup hold, watchdog, and damping exit (`scripts/start_anchor1_cpp.sh`).
  - **Process 2 (Web Console + Ego RGB-D + Revo2Touch + 3D HUD)**: Writes **zero** body motor DDS packets; sends only high-level local ZMQ pose/control requests (`scripts/start_web_panel.sh`).
- **Skydive Safe Mode (Un-Hoisted Fall Prevention)**: By default in real mode, the web UI hides and HTTP-403 blocks all `STOP / Damp` and lifecycle buttons so Skydive can never accidentally collapse a standing G1. The human operator controls `prepare`, `start`, `pause` (RL-balanced standing lock), and `stop` (confirmed damping exit) via a token-authenticated local terminal CLI (`scripts/operator_cli.py`).
- **Unified 5-Link `teleop` Stepping & Symmetric Arm Lifting**: Bipedal walking/turning stays inside `teleop` so raised arms never drop while walking; wrist orientation pitches smoothly upward with height for clean, symmetric lifting (`Fine 5 cm / Medium 7 cm / Large 10 cm` with gentle easing).
- **Parallel-Gripper Tactile Mode**: BrainCo Revo2Touch hands pre-oppose the thumb in a wide C-jaw opening (`open`), close uniformly without sideways thumb sweep (`grasp`), and switch to tactile adaptive current hold once `>= 2` fingers detect contact.
- **Visual Proprioception HUD**: Renders live **3D MuJoCo G1 Front & Side views** (headless EGL ~10 ms on Jetson), **Top-Down X-Y dual-arm radar**, **dual 5-finger closure + fingertip tactile LEDs**, and **command-vs-measured execution receipts** directly inside the browser so any VLM agent can inspect embodied state visually.

## Quick start

### 1. Unitree G1 · MuJoCo Simulation

Use Python 3.11 or 3.12 on a computer with a working OpenGL display. The repository includes both scenes and the Anchor 1 ONNX weights (CPU inference).

```bash
git clone https://github.com/ShengqianChen/Skydive-Humanoid.git
cd Skydive-Humanoid
python -m pip install -r requirements.txt
python server.py --open-browser
```

The [local console](http://127.0.0.1:8765/) opens in the drawer scene. Switch tasks in the top bar. To use Skydive, open that same URL in a browser it can control.

### 2. Unitree G1 · Real-Robot Deployment (Ego RGB-D + Proprioception + Tactile)

On the G1 onboard Jetson (with official [ArchonRobotics Anchor 1](https://github.com/ArchonRobotics/anchor) deployed at `/home/unitree/anchor`, RealSense D455/D435i connected, and BrainCo Revo2Touch hands over RS-485):

```bash
# Terminal 1: Real-time C++ Anchor 1 controller (enters safe READY state)
bash scripts/start_anchor1_cpp.sh enP8p1s0

# Terminal 2: Skydive Safe Mode Web Console + Ego RGB-D + Revo2Touch + 3D HUD
bash scripts/start_web_panel.sh enP8p1s0 brainco 8765

# Terminal 3: Human Operator CLI (prepare -> start -> pause / stop)
python scripts/operator_cli.py
```

- For offline dry-run verification on a laptop without G1 hardware:
  ```bash
  python server.py --backend real --dry-run --control-mode anchor1_zmq --camera mock --hand-type mock --open-browser
  ```
- See [README_REAL_ROBOT.md](README_REAL_ROBOT.md) for detailed hardware wiring, camera setup, and troubleshooting.

### 3. Unitree H2 + Dual Sharpa Wave 58-DoF (Isaac Lab RTX & MuJoCo)

#### 3.1 Run CPU Tests Locally (macOS / Linux · Python `3.11–3.13`)

```bash
cd dex-skydive
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -v -rs
```

#### 3.2 Launch Full GPU Simulators (NVIDIA RTX · Ubuntu 22.04)

**Tested GPU Requirements:** NVIDIA RTX GPU with `≥ 16 GB` VRAM (tested on RTX 4090 24 GB; both servers combined use `~8.1 GB` VRAM), NVIDIA Driver `≥ 550`, CUDA `12.x`, and `~25 GB` free disk space for Isaac Sim 5.1 + robot assets.

Inside `dex-skydive/`, copy [`.env.example`](dex-skydive/.env.example) to `.env.local`, configure your GPU host and `DEX_ISAAC_ROOT`, and explicitly accept the [NVIDIA Omniverse License Agreement](https://docs.omniverse.nvidia.com/platform/latest/common/NVIDIA_Omniverse_License_Agreement.html) (`OMNI_KIT_ACCEPT_EULA=YES`; telemetry `PRIVACY_CONSENT` defaults to `N`):

```bash
cd dex-skydive
cp .env.example .env.local
# Edit .env.local: set DEX_REMOTE_HOST and uncomment OMNI_KIT_ACCEPT_EULA="YES"

bash scripts/setup_isaaclab_sharpa_4090.sh   # one-time pinned install (Isaac Lab 2.3 + MuJoCo 3.5 + GraspQP + H2/Sharpa)
bash scripts/deploy_4090.sh                  # sync code & verify EGL
bash scripts/run_4090.sh                     # MuJoCo cockpit   -> http://127.0.0.1:8765
bash scripts/run_isaac_4090.sh               # Isaac Lab RTX    -> http://127.0.0.1:8766
```

Run the minimal Python agent client against either running cockpit:

```bash
python examples/agent_client.py --url http://127.0.0.1:8766 --engine isaac
```

## Controls

<p align="center">
  <a href="docs/media/controls.webp"><img src="docs/media/controls.webp" width="100%" alt="The console showing onboard ego RGB, depth, proprioception HUD, and walking, waist, right arm and left arm controls below."></a>
</p>

**Try the first lift (Unitree G1 MuJoCo sim).** Reset the drawer scene, select **标准 4cm** and use the left arm panel on the far right. Wait for the cameras to refresh between clicks.

| Step | Button on the console | Clicks |
| --- | --- | ---: |
| Raise the left hand | 左臂抬高 | 2 |
| Move it toward the can | 左臂右移 | 5 |
| Lower it beside the can | 左臂放低 | 4 |
| Close the fingers | 左手包握 | 1 |
| Lift and hold | 左臂抬高 → 保持稳定 | 3 → 1 |

In the plate scene, move right **3** times instead of **5**. In real-robot mode, check the **tactile HUD & action receipt** after clicking **右手包握 / 左手包握**: green **稳固抓握 (N指受力)** confirms tactile contact before lifting, while orange **疑似抓空 (无受力)** signals an empty grasp so Skydive can reopen and re-align. For Unitree H2 + Dual Sharpa Wave `v2-unified` keyboard and API controls, see [Technical Reference](#h2-reference) below.

<details>
<summary><strong>Try the task with Skydive</strong></summary>

Give the agent access to the running console and a goal such as the following.

> Use only the web controls. Pick up the target bottle/can on the table and place it onto the blue plate (or inside the open drawer), then release it. Check the ego RGB, depth, 3D full-body posture, top-down workspace radar, and fingertip tactile status after each move. If the radar highlights a red boundary, step closer with the legs; if the tactile badge reports an empty grasp, reopen and adjust before lifting.

</details>

<details>
<summary><strong>Record a sim run, switch scenes or run the tests</strong></summary>

- In sim mode, recording starts with the first movement. **停止并保存** saves a silent 1280 × 720, 25 fps MP4 in `recordings/`. Click **下载录像** to download the latest clip.
- For the blue plate scene in sim, start with `python server.py --scene plate --open-browser`. If the default port is busy, append `--port 0`.
- Run `python -m unittest -v` for the Anchor 1 numerical check and the contact tests in [test_can_grasp.py](test_can_grasp.py).

</details>

<a id="h2-bimanual"></a>

## Bimanual Dexterous Manipulation: Unitree H2 + Dual Sharpa Wave

Bimanual dexterous manipulation for **Unitree H2 + Dual Sharpa Wave (58-DoF)** using onboard RGB-D — running identically on **NVIDIA Isaac Lab 2.3 (RTX)** and **MuJoCo 3.5**.

### Highlights

- **Brain / Hand Split** — The VLM / GUI agent (or human) steers the 2×7-DoF arms; pressing `Space` freezes the wrist and runs RGB-D **GraspQP** to wrap the 22-DoF fingers with real tactile verification.
- **Collision-Safe 14-DoF QP-IK** — Pure-NumPy solver blocks arm↔arm and arm↔torso/head collisions in real time for both single-arm and synchronized dual-arm moves.
- **One Robot, Two Engines** — Same 58-DoF Unitree H2 + Dual Sharpa robot, 3× RGB-D cameras, and unified `v2-unified` controls across **Isaac Lab 2.3 RTX** (`:8766`) and **MuJoCo 3.5** (`:8765`).

<a id="h2-demo"></a>

### Bimanual Drawer Organization Demo

Full 3-step bimanual drawer organization on **NVIDIA Isaac Lab 2.3 (RTX)**: left hand pulls open the drawer, right hand aligns and grasps the target cube via fixed-wrist RGB-D **GraspQP**, and left hand closes the drawer.

<table>
  <tr>
    <td width="50%" align="center">
      <a href="https://shengqianchen.github.io/Skydive-Humanoid/#h2-bimanual"><img src="docs/media/h2-bimanual.webp" alt="Unitree H2 + Dual Sharpa Third-Person Bimanual Demo" width="100%" /></a><br/>
      <sub><b>Third-Person View</b> · <a href="https://shengqianchen.github.io/Skydive-Humanoid/#h2-bimanual">Watch full MP4 (1440×1080 · 00:53)</a></sub>
    </td>
    <td width="50%" align="center">
      <img src="dex-skydive/docs/assets/demo_bimanual_organizer.gif" alt="Bimanual Drawer Organizer 3-View Demo" width="100%" /><br/>
      <sub><b>3-View Organizer Showcase</b> (Isaac Lab RTX)</sub>
    </td>
  </tr>
</table>

<a id="h2-rgbd-cockpit"></a>

### Onboard 3× RGB-D & Web Cockpit

Head Ego (`25–135 cm`) + Left & Right Palmar Wrist (`4–65 cm`) RGB-D cameras, paired with live `GraspQP` telemetry and task milestones:

<table>
  <tr>
    <td width="44%" align="center">
      <img src="dex-skydive/docs/assets/demo_rgbd_6view.gif" alt="6-Stream Onboard RGB-D" width="100%" /><br/>
      <sub><b>6-Stream Onboard RGB-D</b> (Ego + L/R Palmar Wrist)</sub>
    </td>
    <td width="56%" align="center">
      <img src="dex-skydive/docs/assets/rgbd_cockpit_6view.jpg" alt="Unitree H2 + Dual Sharpa Web Cockpit" width="100%" /><br/>
      <sub><b>Web Cockpit</b> (<code>E_fc=0.05</code> · 8 contacts · <code>0.0mm</code> penetration)</sub>
    </td>
  </tr>
</table>

### Dual Physics Backends

<p align="center">
  <img src="dex-skydive/docs/assets/dual_engine_overview.jpg" alt="Isaac Lab RTX vs MuJoCo 3.5" width="100%" />
</p>

<a id="h2-reference"></a>

### Technical Reference

<details>
<summary><b>System Architecture</b></summary>
<br/>
<p align="center">
  <img src="dex-skydive/docs/assets/architecture.svg" alt="Unitree H2 + Dual Sharpa System Architecture" width="100%" />
</p>
</details>

<details>
<summary><b>Unified Controls & Keymap (<code>v2-unified</code>)</b></summary>
<br/>

Identical across MuJoCo (`:8765`) and Isaac Lab (`:8766`):

| Key / Action | Effect |
| :--- | :--- |
| `[` / `]` / `\` | Switch **Left (L)** / **Right (R)** / **Both (L+R)** *(other hand keeps holding)* |
| `1` / `2` / `3` | Step size: `10mm / 5°` · `25mm / 12°` · `60mm / 26°` |
| `Tab` | Toggle `World` (Ego-aligned) / `Tool` (wrist local) frame |
| `W/S`, `A/D`, `E/Q` | Translate `±X`, `±Y`, `±Z` |
| `N` / `M` | Symmetric bimanual narrow / widen (QP-IK protected) |
| `I/K`, `J/L`, `U/O` | Wrist Pitch / Yaw / Roll around grasp center |
| `Y / 7 / 8 / 9 / 0` | Hand presets: `open` · `pinch` · `power` · `hook` · `poke` |
| `Z` / `X` · `F/G/R/T` | Loosen / tighten curl · single-finger trim |
| `Space` / `C` | Fixed-wrist RGB-D **GraspQP** grasp / **in-place release** |
| `P` / `Esc` / `Shift+R` | Undo *(preserves grasp)* / hold measured joints / reset |
| `bimanual_delta` | API 14-DoF dual-arm delta: `{"left": [dx,dy,dz], "right": [dx,dy,dz]}` |

</details>

<details>
<summary><b>HTTP API & Server-Side Evaluation Logs</b></summary>
<br/>

See [`dex-skydive/examples/agent_client.py`](dex-skydive/examples/agent_client.py) for a complete runnable client.

- `GET /api/state` — Current robot, tactile, GraspQP, and milestone status.
- `GET /api/prompt` — Copy-ready Skydive / VLM system prompt.
- `GET /api/frame/{cam}` & `GET /api/depth/{cam}` — Synced RGB JPEG & 16-bit mm depth PNG (`ego`, `left_wrist`, `right_wrist`).
- `POST /api/action` (`:8765`) / `POST /api/cmd` (`:8766`) — Synchronous command execution.
- `GET /api/trace` — Sanitized replayable action trace JSON. To persist full server-only grader diagnostics during formal benchmark runs, set `DEX_GRADER_LOG_DIR` (or `--grader-log-dir`) on the server.

</details>

<details>
<summary><b>RTX 4090 Verification Metrics (Scripted Multi-Seed Sanity Checks)</b></summary>
<br/>

| Check (RTX 4090 · GPU 0) | Measured Result |
| :--- | :--- |
| GraspQP ↔ MuJoCo / Isaac Lab FK parity (L & R 22-DoF) | `0.00002 mm` (MuJoCo) / `0.0001 mm` (Isaac Lab) |
| GraspQP RGB-D solve latency & surface penetration | `~1.3–1.6 s` · `0.0–0.5 mm` penetration |
| Isaac Lab `standard` 3-step bimanual organizer | `2 / 2` seeds (`seed=0, 1`) `SUCCESS = True` |
| MuJoCo `pick_place` bimanual grasp & 1.0s tray hold | `3 / 3` seeds (`seed=0, 1, 2`) `SUCCESS = True` |
| Automated regression suite (`pytest`) | `53 / 53` passed on 4090 GPU · `49` CPU CI tests across Python `3.11–3.13` |

</details>

## Credits and licenses

Skydive-Humanoid uses [MuJoCo](https://github.com/google-deepmind/mujoco), [Anchor 1](https://github.com/ArchonRobotics/anchor) by Archon Robotics, [Unitree G1 & H2](https://github.com/unitreerobotics/unitree_ros) (`unitree_sdk2py`), Intel RealSense D455/D435i, [BrainCo Revo2Touch](https://github.com/BrainCoTech/revo2_description) hands, [Sharpa Wave](https://github.com/sharpa-robotics/sharpa-urdf-usd-xml) hands, [ETH RSL `graspqp`](https://github.com/leggedrobotics/graspqp), and [NVIDIA Isaac Lab](https://github.com/isaac-sim/IsaacLab).

The original software is available under [Apache 2.0](LICENSE); the Unitree H2 + Dual Sharpa Wave module (`dex-skydive/`) is available under the [MIT License](dex-skydive/LICENSE) (citation metadata in [`dex-skydive/CITATION.cff`](dex-skydive/CITATION.cff)). The bundled Anchor 1 weights and model-specific metadata are subject to [CC BY-NC 4.0](g1_real2sim_anchor1_skydive_kit/policy/LICENSE) for **noncommercial use**. See [component credits and terms](NOTICE.md).
