<p align="center">
  <img src="assets/casia-mais-drl.png" width="500" alt="中国科学院自动化研究所（CASIA） · 多模态人工智能系统全国重点实验室（SKL-MAIS） · DRL CASIA">
</p>

<h1 align="center">Skydive-Humanoid</h1>

<p align="center">
  <a href="https://shengqianchen.github.io/Skydive-Humanoid/"><img src="docs/media/skydive-humanoid.webp" alt="Skydive-Humanoid · A simulated Unitree G1 lifts a can in MuJoCo. Play the drawer demo." width="100%"></a>
</p>

<p align="center">
  <a href="https://shengqianchen.github.io/Skydive-Humanoid/"><img src="docs/links/demo.svg" height="40" alt="Watch demo"></a>
  <a href="#快速开始"><img src="docs/links/quick.svg" height="40" alt="Quick start"></a>
  <a href="#操作指南"><img src="docs/links/controls.svg" height="40" alt="Controls"></a>
  <a href="README.md"><img src="docs/links/en.svg" height="40" alt="English"></a>
</p>

**Skydive-Humanoid** 是一个让 Skydive 通过浏览器操作宇树 G1 的 MuJoCo 仿真任务。机器人从桌上拿起一罐可乐，再把它放进打开的抽屉或放到蓝色盘子上。你也可以自己点击网页按钮完成任务。

头部相机同时显示 RGB 和深度。每次点击执行一小段动作，结束后刷新画面。**Anchor 1** 以 50 Hz 跟踪骨盆、双腕和双踝，MuJoCo 以 1000 Hz 计算物理接触。手指需要实际碰到罐子才能抓住它。

## 视频演示

<table>
  <tr>
    <td width="50%" align="center" valign="top">
      <a href="https://shengqianchen.github.io/Skydive-Humanoid/"><img src="docs/media/carry.webp" width="496" alt="G1 carries the can toward the drawer and opens its hand."></a>
      <br><strong>第三人称回放</strong>
      <br><a href="https://shengqianchen.github.io/Skydive-Humanoid/">原速 · 02:35</a>
    </td>
    <td width="50%" align="center" valign="top">
      <a href="https://shengqianchen.github.io/Skydive-Humanoid/#console"><img src="docs/media/console.webp" width="496" alt="Head camera RGB and depth views update as the web controls move G1."></a>
      <br><strong>RGB 与深度</strong>
      <br><a href="https://shengqianchen.github.io/Skydive-Humanoid/#console">10× · 01:04</a>
    </td>
  </tr>
</table>

## 快速开始

在有图形显示的电脑上使用 Python 3.11 或 3.12。仓库包含场景和 Anchor 1 ONNX 权重，可在 CPU 上推理。

```bash
git clone https://github.com/ShengqianChen/Skydive-Humanoid.git
cd Skydive-Humanoid
python -m pip install -r requirements.txt
python server.py --open-browser
```

默认打开[本机控制台](http://127.0.0.1:8765/)。点击顶栏切换场景。Skydive 需要能访问这个本地网页，仓库提供仿真环境和操作界面，智能体需单独运行。

## 操作指南

<p align="center">
  <a href="docs/media/controls.webp"><img src="docs/media/controls.webp" width="100%" alt="左手拿起可乐罐后的控制台。上方是 RGB 和深度画面，下方从左到右是下肢、腰部、右臂和左臂控制区。"></a>
</p>

**先试一次抓取。** 选择「可乐→抽屉」并重置场景，选「标准 4cm」，用最右侧的左臂面板操作。等画面刷新后再点下一次。

| 动作 | 按钮 | 次数 |
| --- | --- | ---: |
| 抬手越过罐顶 | 左臂抬高 | 2 |
| 向罐子靠近 | 左臂右移 | 5 |
| 让手掌降到罐身旁 | 左臂放低 | 4 |
| 合拢手指 | 左手包握 | 1 |
| 抬起并保持 | 左臂抬高 → 保持稳定 | 3 → 1 |

蓝盘场景只需把第二步改为右移 **3 次**。拇指和至少另外两根手指同时接触罐身时，状态栏显示「已包住」。抬高后应看到「已提起」。如果空握，先点「左手张开」，切到「精细 2cm」调整手腕再试。

<details>
<summary><strong>让 Skydive 尝试抽屉任务</strong></summary>

让 Skydive 打开运行中的控制台，可以给它下面这段任务指令。

> 只使用网页上的按钮，拿起桌上的红色可乐罐，带到打开的抽屉前，把罐子放进抽屉并松开手。每次移动后查看 RGB 和深度图，保持机器人站稳。结束时罐子要在抽屉内，手指要张开。

下方四个区域从左到右控制下肢、腰部、右臂和左臂。手指可以张开、预弯和包握。包握时手腕目标保持不动，需要单独控制手臂抬起。通过 `GET /api/state` 返回的 `task.success` 可以查看任务是否完成。

</details>

<details>
<summary><strong>启动、录像与测试</strong></summary>

- Windows 安装依赖后可以双击 `start_server.bat`。macOS 可运行 `./start_server.command`，安装了 uv 时会自动准备环境。Linux 和 macOS 也可以运行 `./start_server.sh`。这些脚本都会选择可用端口并打开浏览器。
- 手动指定蓝盘场景时运行 `python server.py --scene plate --open-browser`。端口被占用时加上 `--port 0`。运行中保持终端打开，按 Ctrl+C 结束服务。
- 首次动作时开始录制第三人称视频。点击「停止并保存」后，视频保存在 `recordings/`，也可点击「下载录像」取回最近一段。录像采用 H.264，1280 × 720、25 fps、无声，等待操作时暂停计时。
- 切换场景或重置会保存当前片段。录像优先使用本机 FFmpeg，未找到时尝试使用 `imageio-ffmpeg` 提供的可执行文件。
- 运行 `python -m unittest -v` 检查 Anchor 1 数值一致性和两种场景下的抓取接触，测试见 [test_can_grasp.py](test_can_grasp.py)。

</details>

## 致谢与许可

项目基于 [MuJoCo](https://github.com/google-deepmind/mujoco)、源策未来的 [Anchor 1](https://github.com/ArchonRobotics/anchor)、[宇树 G1](https://github.com/unitreerobotics/unitree_ros) 和 [BrainCo 灵巧手](https://github.com/BrainCoTech/revo2_description)。

原创软件采用 [Apache 2.0](LICENSE) 许可。随仓库提供的 Anchor 1 权重和模型专用元数据适用 [CC BY-NC 4.0](g1_real2sim_anchor1_skydive_kit/policy/LICENSE)，**仅限非商业使用**。各组件来源和许可见 [NOTICE.md](NOTICE.md)。
