# Skydive-Humanoid

## Software

The original web console, simulation controls, recording tools and tests in this release are available under the [Apache License 2.0](LICENSE). The software license does not replace the terms for policy files, third-party models, artwork or trademarks.

## Anchor 1

[Archon Robotics](https://github.com/ArchonRobotics/anchor) · Copyright © 2026 Archon Robotics

The console uses [anchor_1_release_v0](https://huggingface.co/ArchonRobotics/anchor) for whole-body tracking. Archon Robotics licenses its contributions to the weights and model-specific deployment metadata under [Creative Commons Attribution-NonCommercial 4.0 International](https://creativecommons.org/licenses/by-nc/4.0/). The [full policy terms](g1_real2sim_anchor1_skydive_kit/policy/LICENSE) and [upstream notices](licenses/anchor-NOTICE.txt) are included. Third-party terms and earlier grants remain in force.

The bundled encoder, decoder and numerical fixture are unmodified. Their SHA-256 digests match the [upstream model manifest](g1_real2sim_anchor1_skydive_kit/policy/model_manifest.json). That manifest describes the upstream release, including files which this console does not need. The console uses a separate `policy_config.json` for joint mappings, gains and scene integration. It runs inference with ONNX Runtime and drives the hands separately.

## Simulation assets

The MuJoCo scenes combine a Unitree G1, BrainCo dexterous hands and tabletop props. The 73 STL meshes in `g1_real2sim_anchor1_skydive_kit/assets/shared` match files from [Unitree Robotics' unitree_ros](https://github.com/unitreerobotics/unitree_ros/tree/42af0795621533717003885bdcbe1c88266a1ce4/robots) by Git blob ID. The scene files reference the meshes by content hash. See the [Unitree BSD 3-Clause license](licenses/unitree-ros-BSD-3-Clause.txt).

Some finger meshes also match [BrainCo's Revo2 description](https://github.com/BrainCoTech/revo2_description/tree/aaba62e6ffa528140332c00cb7a4c6520e1f8332) under the [Apache License 2.0](licenses/brainco-Apache-2.0.txt). Product names and marks in the scenes, textures and recordings belong to their respective owners.

## Demonstrations

The drawer video preserves the original simulation frames and timing. The console clip crops the final browser session to the control panel and plays it at 10× speed. Animated previews use shorter excerpts. The two players have different timelines. The recordings illustrate individual simulated runs.

## Unitree H2 + Dual Sharpa Wave (`dex-skydive/`)

The Unitree H2 + Dual Sharpa Wave bimanual dexterous manipulation component of Skydive-Humanoid (running across NVIDIA Isaac Lab 2.3 RTX and MuJoCo 3.5 under `dex-skydive/`) is available under the [MIT License](dex-skydive/LICENSE). It integrates third-party open-source robot descriptions and solvers fetched at setup time from [Unitree `unitree_ros`](https://github.com/unitreerobotics/unitree_ros), [Sharpa `sharpa-urdf-usd-xml`](https://github.com/sharpa-robotics/sharpa-urdf-usd-xml), [ETH RSL `graspqp`](https://github.com/leggedrobotics/graspqp), [NVIDIA Isaac Lab](https://github.com/isaac-sim/IsaacLab), and [MuJoCo](https://github.com/google-deepmind/mujoco).
