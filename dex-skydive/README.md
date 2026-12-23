<p align="center">
  <a href="https://github.com/wxx7777/dex-skydive/releases/tag/v0.1.0">
    <img src="docs/assets/hero_banner.png" alt="DexSkydive · Unitree H2 + Dual Sharpa Wave" width="100%" />
  </a>
</p>

<h1 align="center">DexSkydive</h1>

<p align="center">
  Bimanual dexterous manipulation for <b>Unitree H2 + Dual Sharpa Wave (58-DoF)</b> using onboard RGB-D — running identically on <b>Isaac Lab RTX</b> and <b>MuJoCo</b>.
</p>

<p align="center">
  <a href="https://github.com/wxx7777/dex-skydive/actions/workflows/ci.yml"><img src="https://github.com/wxx7777/dex-skydive/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-22c55e.svg" alt="MIT License" /></a>
  <img src="https://img.shields.io/badge/Python-3.11–3.13-3b82f6.svg" alt="Python 3.11-3.13" />
  <a href="https://github.com/wxx7777/dex-skydive/releases/tag/v0.1.0"><img src="https://img.shields.io/badge/Release-v0.1.0%20HD%20Demos-06b6d4.svg" alt="Release v0.1.0" /></a>
</p>

<p align="center">
  <b>English</b> · <a href="README_zh.md">简体中文</a> · <a href="#quickstart">Quickstart</a> · <a href="examples/agent_client.py">Python Agent Example</a> · <a href="https://github.com/wxx7777/dex-skydive/releases/tag/v0.1.0">Full HD Videos</a>
</p>

---

## Demo

Full 3-step bimanual drawer organization on **NVIDIA Isaac Lab 2.3 (RTX)**: left hand pulls open the drawer, right hand aligns and grasps the target cube via fixed-wrist RGB-D **GraspQP**, and left hand closes the drawer.

<p align="center">
  <img src="docs/assets/demo_bimanual_organizer.gif" alt="Bimanual Drawer Organizer Demo" width="88%" />
</p>

<p align="center">
  <sub>
    Full-resolution MP4s in <a href="https://github.com/wxx7777/dex-skydive/releases/tag/v0.1.0">Release v0.1.0</a>:
    <a href="https://github.com/wxx7777/dex-skydive/releases/download/v0.1.0/bimanual-organizer-showcase-1080p.mp4">1080p 3-View Showcase (41s)</a> ·
    <a href="https://github.com/wxx7777/dex-skydive/releases/download/v0.1.0/bimanual-organizer-6view-rgbd-2k.mp4">2.5K 6-Stream RGB-D Cockpit (53s)</a>
  </sub>
</p>

---

## Highlights

- **Brain / Hand Split** — The VLM / GUI agent (or human) steers the 2×7-DoF arms; pressing `Space` freezes the wrist and runs RGB-D **GraspQP** to wrap the 22-DoF fingers with real tactile verification.
- **Collision-Safe 14-DoF QP-IK** — Pure-NumPy solver blocks arm↔arm and arm↔torso/head collisions in real time for both single-arm and synchronized dual-arm moves.
- **One Robot, Two Engines** — Same 58-DoF Unitree H2 + Dual Sharpa robot, 3× RGB-D cameras, and unified `v2-unified` controls across **Isaac Lab 2.3 RTX** (`:8766`) and **MuJoCo 3.5** (`:8765`).

---

## Onboard 3× RGB-D & Web Cockpit

Head Ego (`25–135 cm`) + Left & Right Palmar Wrist (`4–65 cm`) RGB-D cameras, paired with live `GraspQP` telemetry and task milestones:

<table>
  <tr>
    <td width="44%" align="center">
      <img src="docs/assets/demo_rgbd_6view.gif" alt="6-Stream Onboard RGB-D" width="100%" /><br/>
      <sub><b>6-Stream Onboard RGB-D</b> (Ego + L/R Palmar Wrist)</sub>
    </td>
    <td width="56%" align="center">
      <img src="docs/assets/rgbd_cockpit_6view.jpg" alt="DexSkydive Web Cockpit" width="100%" /><br/>
      <sub><b>Web Cockpit</b> (<code>E_fc=0.05</code> · 8 contacts · <code>0.0mm</code> penetration)</sub>
    </td>
  </tr>
</table>

## Dual Physics Backends

<p align="center">
  <img src="docs/assets/dual_engine_overview.jpg" alt="Isaac Lab RTX vs MuJoCo 3.5" width="100%" />
</p>

---

## Quickstart

### 1. Run CPU Tests Locally (macOS / Linux · Python `3.11–3.13`)

```bash
git clone https://github.com/wxx7777/dex-skydive.git && cd dex-skydive
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -v -rs
```

### 2. Launch Full GPU Simulators (NVIDIA RTX · Ubuntu 22.04)

**Tested GPU Requirements:** NVIDIA RTX GPU with `≥ 16 GB` VRAM (tested on RTX 4090 24 GB; both servers combined use `~8.1 GB` VRAM), NVIDIA Driver `≥ 550`, CUDA `12.x`, and `~25 GB` free disk space for Isaac Sim 5.1 + robot assets.

Copy [`.env.example`](.env.example) to `.env.local`, configure your GPU host and `DEX_ISAAC_ROOT`, and explicitly accept the [NVIDIA Omniverse License Agreement](https://docs.omniverse.nvidia.com/platform/latest/common/NVIDIA_Omniverse_License_Agreement.html) (`OMNI_KIT_ACCEPT_EULA=YES`; telemetry `PRIVACY_CONSENT` defaults to `N`):

```bash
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

---

## Reference

<details>
<summary><b>System Architecture</b></summary>
<br/>
<p align="center">
  <img src="docs/assets/architecture.svg" alt="DexSkydive Architecture" width="100%" />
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

See [`examples/agent_client.py`](examples/agent_client.py) for a complete runnable client.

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

---

## Credits & License

Built with [Unitree `unitree_ros`](https://github.com/unitreerobotics/unitree_ros), [Sharpa `sharpa-urdf-usd-xml`](https://github.com/sharpa-robotics/sharpa-urdf-usd-xml), [ETH RSL `graspqp`](https://github.com/leggedrobotics/graspqp), [NVIDIA Isaac Lab](https://github.com/isaac-sim/IsaacLab), and [MuJoCo](https://github.com/google-deepmind/mujoco).

Code is released under the [MIT License](LICENSE). Citation metadata is provided in [`CITATION.cff`](CITATION.cff).
