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
- **Unitree H2 + Dual Sharpa Wave 58-DoF ([`dex-skydive/`](dex-skydive/README.md))**: Bimanual 2×7-DoF arm + 2×22-DoF dexterous-hand manipulation running identically on **NVIDIA Isaac Lab 2.3 (RTX)** and **MuJoCo 3.5**, powered by 3× onboard RGB-D cameras (`ego`, `left_wrist`, `right_wrist`), 14-DoF collision-avoidance QP-IK, and fixed-wrist RGB-D **ETH RSL GraspQP** force-closure grasping.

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
      <a href="dex-skydive/README.md"><img src="dex-skydive/docs/assets/demo_bimanual_organizer.gif" width="320" alt="Unitree H2 + Dual Sharpa Wave 3-step bimanual drawer organization in NVIDIA Isaac Lab RTX."></a>
      <br><strong>Unitree H2 + Dual Sharpa · Bimanual</strong>
      <br><a href="dex-skydive/README.md">Isaac Lab RTX 3-step organizer · 41s</a>
    </td>
    <td width="33%" align="center" valign="top">
      <a href="dex-skydive/README.md"><img src="dex-skydive/docs/assets/demo_rgbd_6view.gif" width="320" alt="Unitree H2 6-stream onboard RGB-D cameras: head Ego + left & right palmar wrist views."></a>
      <br><strong>Unitree H2 · 6-Stream Onboard RGB-D</strong>
      <br><a href="dex-skydive/README.md">Ego + L/R palmar wrist RGB &amp; depth</a>
    </td>
    <td width="33%" align="center" valign="top">
      <a href="dex-skydive/README.md"><img src="dex-skydive/docs/assets/rgbd_cockpit_6view.jpg" width="320" alt="Unitree H2 + Dual Sharpa Web Cockpit with 14-DoF QP-IK and GraspQP telemetry."></a>
      <br><strong>Unitree H2 · GraspQP 22-DoF Cockpit</strong>
      <br><a href="dex-skydive/examples/agent_client.py">Isaac Lab RTX &amp; MuJoCo · Python API</a>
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

### 1. MuJoCo Simulation

Use Python 3.11 or 3.12 on a computer with a working OpenGL display. The repository includes both scenes and the Anchor 1 ONNX weights (CPU inference).

```bash
git clone https://github.com/ShengqianChen/Skydive-Humanoid.git
cd Skydive-Humanoid
python -m pip install -r requirements.txt
python server.py --open-browser
```

The [local console](http://127.0.0.1:8765/) opens in the drawer scene. Switch tasks in the top bar. To use Skydive, open that same URL in a browser it can control.

### 2. Real Unitree G1 Deployment (Ego RGB-D + Proprioception + Tactile)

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

For 58-DoF bimanual dexterous manipulation (`2×7-DoF` arms + `2×22-DoF` Sharpa Wave hands with 14-DoF collision-avoidance QP-IK and fixed-wrist RGB-D **GraspQP**):

```bash
cd dex-skydive
pip install -e ".[dev]"
pytest -v -rs
```

See [`dex-skydive/README.md`](dex-skydive/README.md) ([简体中文](dex-skydive/README_zh.md)) for one-command RTX GPU deployment (`:8766` Isaac Lab RTX & `:8765` MuJoCo 3.5), full `v2-unified` keymap, and the [`examples/agent_client.py`](dex-skydive/examples/agent_client.py) Python client.

## Controls

<p align="center">
  <a href="docs/media/controls.webp"><img src="docs/media/controls.webp" width="100%" alt="The console showing onboard ego RGB, depth, proprioception HUD, and walking, waist, right arm and left arm controls below."></a>
</p>

**Try the first lift (MuJoCo sim).** Reset the drawer scene, select **标准 4cm** and use the left arm panel on the far right. Wait for the cameras to refresh between clicks.

| Step | Button on the console | Clicks |
| --- | --- | ---: |
| Raise the left hand | 左臂抬高 | 2 |
| Move it toward the can | 左臂右移 | 5 |
| Lower it beside the can | 左臂放低 | 4 |
| Close the fingers | 左手包握 | 1 |
| Lift and hold | 左臂抬高 → 保持稳定 | 3 → 1 |

In the plate scene, move right **3** times instead of **5**. In real-robot mode, check the **tactile HUD & action receipt** after clicking **右手包握 / 左手包握**: green **稳固抓握 (N指受力)** confirms tactile contact before lifting, while orange **疑似抓空 (无受力)** signals an empty grasp so Skydive can reopen and re-align.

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

## Bimanual Dexterous Manipulation: Unitree H2 + Dual Sharpa Wave (`dex-skydive/`)

- **Brain / Hand Split**: The VLM / GUI agent steers the 2×7-DoF H2 arms via a pure-NumPy **14-DoF collision-avoidance QP-IK** (blocking arm↔arm and arm↔torso/head collisions); pressing `Space` freezes the wrist and runs onboard RGB-D **ETH RSL GraspQP** to synthesize 22-DoF force-closure grasps with real tactile contact & drop verification.
- **One Robot, Two Physics Engines**: Unified `v2-unified` controls, 3× synchronized onboard RGB-D streams (`ego`, `left_wrist`, `right_wrist`), and sanitized replayable traces running identically on **NVIDIA Isaac Lab 2.3 (RTX)** (`:8766`) and **MuJoCo 3.5** (`:8765`).
- **Full Documentation & HD Videos**: See [`dex-skydive/README.md`](dex-skydive/README.md) ([简体中文](dex-skydive/README_zh.md)) and the dual-engine comparison [`dual_engine_overview.jpg`](dex-skydive/docs/assets/dual_engine_overview.jpg).

## Credits and licenses

The console uses [MuJoCo](https://github.com/google-deepmind/mujoco), [Anchor 1](https://github.com/ArchonRobotics/anchor) by Archon Robotics, [Unitree G1](https://github.com/unitreerobotics/unitree_ros) (`unitree_sdk2py`), Intel RealSense D455/D435i, and [BrainCo Revo2Touch](https://github.com/BrainCoTech/revo2_description) hands. The [`dex-skydive/`](dex-skydive/) subproject additionally uses [Unitree H2](https://github.com/unitreerobotics/unitree_ros), [Sharpa Wave](https://github.com/sharpa-robotics/sharpa-urdf-usd-xml), [ETH RSL `graspqp`](https://github.com/leggedrobotics/graspqp), and [NVIDIA Isaac Lab](https://github.com/isaac-sim/IsaacLab).

The original software is available under [Apache 2.0](LICENSE); the [`dex-skydive/`](dex-skydive/) subproject is available under the [MIT License](dex-skydive/LICENSE). The bundled Anchor 1 weights and model-specific metadata are subject to [CC BY-NC 4.0](g1_real2sim_anchor1_skydive_kit/policy/LICENSE) for **noncommercial use**. See [component credits and terms](NOTICE.md).
