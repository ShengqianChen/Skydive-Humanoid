<p align="center">
  <img src="assets/casia-mais-drl.png" width="500" alt="CASIA · State Key Laboratory of Multimodal Artificial Intelligence Systems (SKL-MAIS) · DRL CASIA">
</p>

<h1 align="center">Skydive-Humanoid</h1>

<p align="center">
  <a href="https://shengqianchen.github.io/Skydive-Humanoid/"><img src="docs/media/skydive-humanoid.webp" alt="Skydive-Humanoid · A simulated Unitree G1 lifts a can in MuJoCo. Play the drawer demo." width="100%"></a>
</p>

<p align="center">
  <a href="https://shengqianchen.github.io/Skydive-Humanoid/"><img src="docs/links/demo.svg" height="40" alt="Watch demo"></a>
  <a href="#quick-start"><img src="docs/links/quick.svg" height="40" alt="Quick start"></a>
  <a href="#controls"><img src="docs/links/controls.svg" height="40" alt="Controls"></a>
  <a href="README.zh-CN.md"><img src="docs/links/zh.svg" height="40" alt="中文指南"></a>
</p>

**Skydive-Humanoid** lets Skydive control a simulated Unitree G1 through a browser. The goal is to pick up a soda can and place it in an open drawer or on a blue plate. You can try either task yourself with the same controls.

Each click moves the robot and refreshes the head camera's RGB and depth views. **Anchor 1** tracks the pelvis, wrists and ankles at 50 Hz. MuJoCo resolves finger contact with the can at 1,000 Hz.

## Demos

<table>
  <tr>
    <td width="50%" align="center" valign="top">
      <a href="https://shengqianchen.github.io/Skydive-Humanoid/"><img src="docs/media/carry.webp" width="496" alt="G1 carries the can toward the drawer and opens its hand."></a>
      <br><strong>Third person · Carry and release</strong>
      <br><a href="https://shengqianchen.github.io/Skydive-Humanoid/">Full run · 1× · 02:35</a>
    </td>
    <td width="50%" align="center" valign="top">
      <a href="https://shengqianchen.github.io/Skydive-Humanoid/#console"><img src="docs/media/console.webp" width="496" alt="Head camera RGB and depth views update as the web controls move G1."></a>
      <br><strong>Web console · RGB and depth</strong>
      <br><a href="https://shengqianchen.github.io/Skydive-Humanoid/#console">Screen recording · 10× · 01:04</a>
    </td>
  </tr>
</table>

## Quick start

Use Python 3.11 or 3.12 on a computer with a working OpenGL display. The repository includes both scenes and the Anchor 1 ONNX weights. Inference runs on the CPU.

```bash
git clone https://github.com/ShengqianChen/Skydive-Humanoid.git
cd Skydive-Humanoid
python -m pip install -r requirements.txt
python server.py --open-browser
```

The [local console](http://127.0.0.1:8765/) opens in the drawer scene. Switch tasks in the top bar. To use Skydive, open that same URL in a browser it can control. The agent runs separately.

## Controls

<p align="center">
  <a href="docs/media/controls.webp"><img src="docs/media/controls.webp" width="100%" alt="The console after a left-hand lift. RGB is on the left, depth on the right, with walking, waist, right arm and left arm controls below."></a>
</p>

**Try the first lift.** Reset the drawer scene, select **标准 4cm** and use the left arm panel on the far right. Wait for the cameras to refresh between clicks.

| Step | Button on the console | Clicks |
| --- | --- | ---: |
| Raise the left hand | 左臂抬高 | 2 |
| Move it toward the can | 左臂右移 | 5 |
| Lower it beside the can | 左臂放低 | 4 |
| Close the fingers | 左手包握 | 1 |
| Lift and hold | 左臂抬高 → 保持稳定 | 3 → 1 |

In the plate scene, move right **3** times instead of **5**. The status changes to **已包住** when the thumb and at least two other fingers touch the can. Look for **已提起** after lifting. If the hand closes on air, use **左手张开** to reopen it, then adjust the wrist with **精细 2cm**.

<details>
<summary><strong>Try the drawer task with Skydive</strong></summary>

Give the agent access to the running console and a goal such as the following.

> Use only the web controls. Pick up the red can on the table, carry it to the open drawer and release it inside. Check both camera views after each move. Keep the robot standing and finish with the can in the drawer and the hand open.

The four control groups move the legs, waist, right arm and left arm. Each hand can open, pre-shape or close. Finger commands keep the wrist target fixed. You can check the resulting `task.success` flag in `GET /api/state`.

</details>

<details>
<summary><strong>Record a run, switch scenes or run the tests</strong></summary>

- Recording starts with the first movement. **停止并保存** saves a silent 1280 × 720, 25 fps MP4 in `recordings/`. Click **下载录像** to download the latest clip. Waiting between actions adds no frames.
- For the blue plate, start with `python server.py --scene plate --open-browser`. If the default port is busy, append `--port 0`. The launch scripts also choose an available port.
- The console binds to the local machine. Keep the terminal open while controlling G1 and press Ctrl+C to stop.
- Run `python -m unittest -v` for the Anchor 1 numerical check and the contact tests in [test_can_grasp.py](test_can_grasp.py).

</details>

## Credits and licenses

The console uses [MuJoCo](https://github.com/google-deepmind/mujoco), [Anchor 1](https://github.com/ArchonRobotics/anchor) by Archon Robotics, and [Unitree G1](https://github.com/unitreerobotics/unitree_ros) with [BrainCo hands](https://github.com/BrainCoTech/revo2_description).

The original software is available under [Apache 2.0](LICENSE). The bundled Anchor 1 weights and model-specific metadata are subject to [CC BY-NC 4.0](g1_real2sim_anchor1_skydive_kit/policy/LICENSE) for **noncommercial use**. See [component credits and terms](NOTICE.md).
