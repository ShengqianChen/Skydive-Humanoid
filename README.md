<p align="center">
  <a href="https://github.com/wxx7777/dex-skydive/releases/tag/v0.1.0">
    <img src="docs/assets/hero_banner.png" alt="DexSkydive · Unitree H2 + Dual Sharpa Wave 22-DoF Bimanual Manipulation" width="100%" />
  </a>
</p>

<h1 align="center">DexSkydive · Unitree H2 + Dual Sharpa Wave</h1>

<p align="center">
  <b>Zero-Privilege Bimanual Dexterous Manipulation Benchmark &amp; Web Cockpit for VLM / GUI Agents</b><br/>
  58 Active DoFs (2×7-DoF Arms + 2×22-DoF Hands) · 3× Onboard RGB-D · 14-DoF Collision-Avoidance QP-IK · Fixed-Wrist GraspQP · Isaac Lab RTX &amp; MuJoCo 3.5
</p>

<p align="center">
  <a href="https://github.com/wxx7777/dex-skydive/actions/workflows/ci.yml"><img src="https://github.com/wxx7777/dex-skydive/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-22c55e.svg" alt="License: MIT" /></a>
  <img src="https://img.shields.io/badge/Python-3.11%20%7C%203.12%20%7C%203.13-3b82f6.svg" alt="Python 3.11+" />
  <img src="https://img.shields.io/badge/Robot-Unitree%20H2%20%2B%20Dual%20Sharpa%20(58--DoF)-06b6d4.svg" alt="58-DoF Robot" />
  <img src="https://img.shields.io/badge/Engines-Isaac%20Lab%202.3%20RTX%20%26%20MuJoCo%203.5-f59e0b.svg" alt="Dual Engines" />
</p>

<p align="center">
  <b>English</b> · <a href="README_zh.md">简体中文</a> · <a href="https://github.com/wxx7777/dex-skydive/releases/tag/v0.1.0">Full HD Demo Videos (v0.1.0)</a>
</p>

---

## Live Bimanual Demonstration

A full 3-step bimanual drawer organization episode on **NVIDIA Isaac Lab 2.3 (RTX)** with **zero simulator object ground-truth privilege** — left arm hooks and pulls open the drawer (`≥ 125 mm`), right arm aligns the target cube under the palm and triggers fixed-wrist RGB-D **GraspQP** to pick and place it inside, and left arm pushes the drawer shut (`≤ 32 mm`):

<p align="center">
  <img src="docs/assets/demo_bimanual_organizer.gif" alt="Bimanual Drawer Organizer Demo (Ego + Left/Right Palmar Wrist)" width="88%" />
</p>

> **Full-Resolution Videos (GitHub Release [`v0.1.0`](https://github.com/wxx7777/dex-skydive/releases/tag/v0.1.0)):**
> - [1080p Edited 3-View Showcase (`bimanual-organizer-showcase-1080p.mp4`, 41s)](https://github.com/wxx7777/dex-skydive/releases/download/v0.1.0/bimanual-organizer-showcase-1080p.mp4)
> - [2.5K Full 6-Stream RGB-D + Live Cockpit (`bimanual-organizer-6view-rgbd-2k.mp4`, 53s)](https://github.com/wxx7777/dex-skydive/releases/download/v0.1.0/bimanual-organizer-6view-rgbd-2k.mp4)

---

## Why DexSkydive?

Evaluating vision-language models (VLMs) and GUI-agents (such as Skydive) on high-DoF humanoid manipulation often breaks down in one of two ways: either raw 58-DoF joint control is completely intractable for discrete reasoning models, or scripted "auto-grasp" macros secretly read simulator ground-truth coordinates and move the arm to the object — hiding whether the model can actually see and align in 3D.

**DexSkydive enforces a strict, honest separation between Brain and Cerebellum:**

| Responsibility | Owner | Privilege / Verification Guarantee |
| :--- | :--- | :--- |
| Visual reasoning, distractor avoidance & task planning | **Brain** (Skydive / VLM / Human) | Sees **only** 3× onboard RGB-D streams + non-privileged proprioception & tactile telemetry |
| 3D palm alignment & bimanual arm coordination | **Brain → 14-DoF QP-IK** | Pure-NumPy QP-IK blocks arm↔arm and arm↔torso/head collisions; **zero auto-aim** |
| Local object geometry reconstruction | **Onboard RGB-D Perception** | Back-projects 3× metric depth maps + proprioceptive self-masking (**0 GT object poses**) |
| 22-DoF force-closure finger wrapping (`Space`) | **Fixed-Wrist `GraspQP`** | Wrist pose is strictly **frozen** during optimization; rejects empty air or misalignment honestly |
| Grasp confirmation & slip/drop detection | **Real Tactile Physics** | 3-stage gate: `solver_ok` → `tactile ∩ perceived` verified opposing span → continuous slip guard |
| Task success & benchmark trace export | **Isolated Grader** | Strict causal milestones (`M1 → M2 → M3`), latch revocation, distractor checks, isolated from `/api/state` |

---

## Onboard 3× RGB-D Sensing & Web Cockpit

Both simulation backends provide the exact same **3 onboard RGB-D cameras** (pixel-aligned RGB + metric depth in 16-bit millimeter PNG and colorized preview):

1. **Head Ego RGB-D** (`25–135 cm`): naturally aligned with world `W` (+X), `S` (-X), `A` (+Y), `D` (-Y).
2. **Left Palmar Wrist RGB-D** (`4–65 cm`): mounted under the left wrist looking across the palm & fingertips to inspect contact.
3. **Right Palmar Wrist RGB-D** (`4–65 cm`): mounted under the right wrist looking across the palm & fingertips to inspect contact.

<table>
  <tr>
    <td width="44%" align="center">
      <img src="docs/assets/demo_rgbd_6view.gif" alt="Synchronized 6-Stream RGB-D Feed" width="100%" /><br/>
      <sub><b>Live Synchronized 6-Stream Onboard RGB-D</b><br/>(Ego + Left/Right Palmar Wrist RGB &amp; Metric Depth)</sub>
    </td>
    <td width="56%" align="center">
      <img src="docs/assets/rgbd_cockpit_6view.jpg" alt="DexSkydive Web Cockpit" width="100%" /><br/>
      <sub><b>Live Web Cockpit (:8766 / :8765)</b><br/>Real-time GraspQP telemetry (<code>E_fc=0.05</code>, 8 contacts, <code>0.0mm</code> penetration) &amp; milestone tracker</sub>
    </td>
  </tr>
</table>

---

## Dual Physics Backends · Identical 58-DoF Robot

The exact same **Unitree H2 + Dual Sharpa Wave 22-DoF** robot, **unified `v2-unified` action space**, **14-DoF collision-avoidance QP-IK**, and **zero-privilege RGB-D `GraspQP` cerebellum** run across both **NVIDIA Isaac Lab 2.3 (RTX)** and **MuJoCo 3.5 (EGL)**:

<p align="center">
  <img src="docs/assets/dual_engine_overview.jpg" alt="NVIDIA Isaac Lab 2.3 RTX vs MuJoCo 3.5 Comparison" width="100%" />
</p>

| Engine | Default Port | Tasks | Tactile & Grading Highlights |
| :--- | :---: | :--- | :--- |
| **NVIDIA Isaac Lab 2.3 (RTX)** | `8766` | `standard` (orange cube) & `dual_sort` (orange cube + blue cylinder) Bimanual Lab Organizer | PhysX 5 per-hand `ContactSensor`; strict causal `M1` (open ≥ 125mm) → `M2` (placed, released & settled; revoked if removed) → `M3` (closed ≤ 32mm) + distractor resting safety |
| **MuJoCo 3.5 (EGL)** | `8765` | `pick_place` (cube into tray, hold 1.0s) & `stand_pin` (upright bolt in target ring, hold 1.5s) | Real MuJoCo contact pair tactile filtering; per-control-step settle timing; continuous opposite-hand slip reflex during grasp/release |

---

## System Architecture

<p align="center">
  <img src="docs/assets/architecture.svg" alt="DexSkydive Architecture Diagram" width="100%" />
</p>

Key engineering components:
- **`src/dex_skydive/bimanual_ik.py`** — Pure-NumPy **14-DoF Bimanual Collision-Avoidance QP-IK** using Cholesky dual reduction + diagonal-preconditioned Projected Gauss-Seidel, exact frozen-arm variable elimination (converges in ~2 iterations in single-arm mode), predictive arm↔arm & arm↔torso/head velocity-damper barriers, post-solve nonlinear Euclidean clearance backoff, and a NaN/Inf firewall.
- **`src/dex_skydive/rgbd_perception.py`** — Zero-privilege 3D object reconstruction from onboard metric depth maps: ROI back-projection, proprioceptive robot-capsule & active-hand mesh SDF self-masking, connected-component clustering, tabletop 2.5D support / elevated handle ray-thickening, and watertight outward-normal mesh generation.
- **`src/dex_skydive/graspqp_hand/`** — Unified Left & Right Sharpa Wave 22-DoF fixed-wrist wrapper over ETH RSL [`leggedrobotics/graspqp`](https://github.com/leggedrobotics/graspqp) (Warp SDF + `qpth` friction-cone QP) with `< 0.0001 mm` FK parity against both MuJoCo and Isaac Lab USD, plus per-finger Cartesian-normalized $J_f^T f_{\text{QP}}^*$ balanced preload.
- **`src/dex_skydive/action_spec.py`** — Single source of truth for the `v2-unified` action space, strict finite payload validation (`parse_bimanual_delta_payload`), and unified Skydive system prompt (`build_skydive_prompt`).

---

## Unified Action Space (`v2-unified`) & HTTP API

Every keyboard shortcut, Web UI button, and HTTP JSON command shares identical semantics across MuJoCo (`:8765`) and Isaac Lab (`:8766`):

| Key / Action | Unified Semantics (MuJoCo `:8765` & Isaac Lab `:8766`) |
| :--- | :--- |
| `[` / `]` / `\` | Switch **Left Arm (L)** / **Right Arm (R)** / **Synchronized Bimanual (L+R)** *(non-active hand preserves grip & slip guard)* |
| `1` / `2` / `3` | Precision gear: Fine (`10 mm / 5°`) · Standard (`25 mm / 12°`) · Fast (`60 mm / 26°`) |
| `Tab` | Toggle `World` (aligned with Ego camera) / `Tool` (wrist local) frame |
| `W/S`, `A/D`, `E/Q` | Translate `±X`, `±Y`, `±Z` *(moves both arms simultaneously in `both` mode)* |
| `N` / `M` | Symmetric bimanual narrow / widen (`10 / 25 / 60 mm` total span, protected by QP-IK) |
| `I/K`, `J/L`, `U/O` | Fingertip-centered wrist Pitch / Yaw / Roll |
| `Y / 7 / 8 / 9 / 0` | 5 unified hand presets: `open` · `pinch` · `power` · `hook` · `poke` |
| `Z` / `X` · `F/G/R/T` | Continuous loosen / tighten curl · single-finger flexion / abduction trim |
| `Space` / `C` | Fixed-wrist RGB-D **GraspQP** 22-DoF force-closure grasp / **smooth in-place release** |
| `P` / `Esc` / `Shift+R` | Undo *(preserves active grasp)* / emergency lock measured joints / reset scene |
| `bimanual_delta` (API) | Simultaneous 14-DoF dual-arm 6D delta: `{"left": [dx,dy,dz], "right": [dx,dy,dz], "left_rot_deg": [...], "right_rot_deg": [...]}` |

**REST & Streaming Endpoints:**
- `GET /api/state` — Non-privileged agent state (frame sequence, arm/hand status, GraspQP telemetry, milestones; ground-truth object poses isolated).
- `GET /api/prompt` — Ready-to-copy Skydive / VLM system prompt (with palm-centered alignment guidance).
- `GET /api/frame/{cam}` & `GET /api/depth/{cam}` — Version-pinned RGB JPEG & lossless 16-bit millimeter PNG (`ego`, `left_wrist`, `right_wrist`).
- `POST /api/action` (MuJoCo) / `POST /api/cmd` (Isaac Lab) — Synchronous action execution.
- `GET /api/trace` — Complete replayable action log + isolated `grader` state for reproducible benchmarking.

---

## Quickstart

### 1. Local CPU Development & Regression Tests (No GPU Required)

Works out-of-the-box on macOS and Linux (Python `3.11–3.13`):

```bash
git clone https://github.com/wxx7777/dex-skydive.git
cd dex-skydive
python -m venv .venv && source .venv/bin/activate
python -m pip install -e ".[dev]"

# List tasks & run the 34 deterministic CPU regression tests (~0.6s)
dex-skydive tasks
pytest -v -rs
```

### 2. Full GPU Simulation (NVIDIA RTX GPU · Ubuntu 22.04)

Full 58-DoF physics + RGB-D GraspQP requires a CUDA GPU (tested on RTX 4090) with PyTorch (CUDA), [`leggedrobotics/graspqp`](https://github.com/leggedrobotics/graspqp) (`warp-lang`, `qpth`), `mujoco>=3.5` (EGL), and (for `:8766`) NVIDIA Isaac Sim 5.1 + Isaac Lab 2.3.

Configure your GPU host via environment variable or a gitignored `.env.local` file:

```bash
cat > .env.local <<'EOF'
export DEX_REMOTE_HOST="user@your-gpu-host"
export DEX_GPU_ID="0"
export DEX_ISAAC_ROOT="/data/isaac"
EOF

# One-time setup on the remote Ubuntu GPU host (Isaac Lab 2.3 + MuJoCo 3.5 + GraspQP + H2/Sharpa assets)
bash scripts/setup_isaaclab_sharpa_4090.sh

# Sync code & verify headless EGL rendering
bash scripts/deploy_4090.sh

# Launch MuJoCo cockpit (http://127.0.0.1:8765) and/or Isaac Lab RTX cockpit (http://127.0.0.1:8766)
bash scripts/run_4090.sh        # supports: tunnel | start | status | stop
bash scripts/run_isaac_4090.sh  # supports: all | start | status | stop | tunnel
```

Asset paths expected on the GPU host (automatically fetched by `setup_isaaclab_sharpa_4090.sh`):
- Unitree H2: `${DEX_ISAAC_ROOT}/assets/unitree_ros/robots/h2_description`
- Sharpa Wave (Left & Right): `${DEX_ISAAC_ROOT}/assets/sharpa-urdf-usd-xml/wave_01`

---

## Repository Layout

```text
src/dex_skydive/
├── action_spec.py          # Unified v2-unified action spec, prompt builder & strict input validation
├── bimanual_ik.py          # Pure-NumPy 14-DoF collision-avoidance QP-IK (frozen-arm elimination + barriers)
├── rgbd_perception.py      # Zero-privilege onboard RGB-D depth back-projection & local mesh reconstruction
├── depth_vis.py            # Metric depth colorization, 16-bit PNG encoding & 3×2 RGB-D sheet compositor
├── robot.py                # Shared Unitree H2 (2×7) + Dual Sharpa (2×22) joint definitions & camera specs
├── graspqp_hand/           # Left/Right Sharpa 22-DoF asset export & fixed-wrist GraspQP GPU cerebellum
├── core/                   # MuJoCo controller, tactile cerebellum & version-pinned SimSession
├── envs/                   # Unitree H2 MJCF builder, base env, pick_place & stand_pin tasks
├── web/                    # MuJoCo FastAPI server & Web Cockpit UI (:8765)
└── isaac_lab/              # Modular Isaac Lab 2.3 RTX package (assets_builder, config, scene, motion, evaluator, lab_env, web_server)
tests/
├── conftest.py             # Shared CPU fixtures & stubs
├── test_action_and_ik.py   # Action parity, prompt rules, payload firewall & 14-DoF QP-IK collision tests
├── test_mujoco_control.py  # MuJoCo bimanual control, grasp authenticity, settle timing & session timeout
├── test_isaac_lab.py       # Isaac Lab bridge, undo/hold, strict causal milestones, replay & tactile verification
├── test_rgbd_perception.py # Depth roundtrip, version-pinned cache concurrency & RGB-D reconstruction
└── test_dex_skydive.py     # Full H2 + Dual Sharpa GPU integration tests (auto-skipped on CPU CI)
```

---

## Acknowledgements

This project builds on outstanding open-source robotics projects:
- **Unitree Robotics** — [`unitree_ros`](https://github.com/unitreerobotics/unitree_ros) (`h2_description`)
- **Sharpa Robotics** — [`sharpa-urdf-usd-xml`](https://github.com/sharpa-robotics/sharpa-urdf-usd-xml) (`wave_01` Left & Right 22-DoF dexterous hands)
- **ETH Zurich Robotic Systems Lab (RSL)** — [`leggedrobotics/graspqp`](https://github.com/leggedrobotics/graspqp) (Warp SDF + differentiable QP force-closure grasping)
- **NVIDIA** — [`isaac-sim/IsaacLab`](https://github.com/isaac-sim/IsaacLab) (Isaac Sim 5.1 & Isaac Lab 2.3 RTX)
- **Google DeepMind** — [`mujoco`](https://github.com/google-deepmind/mujoco)

## License

Released under the [MIT License](LICENSE). Third-party robot descriptions and meshes remain subject to their respective upstream licenses.
