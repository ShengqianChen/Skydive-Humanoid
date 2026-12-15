"""Standalone Real2Sim Unitree G1 + BrainCo Dexterous Hand MuJoCo Environment.

- Exact 1000 Hz physics / 50 Hz control (20 substeps) matching ArchonRobotics Anchor 1
  g1_mjwarp armature, PD gains, and torque limits.
- Calibrated initial tabletop grasping pose loaded automatically on reset()
  (also embedded as keyframe "init_pose" inside assets/scene.xml).
- Provides both head RGB camera ("koda_front") and 3rd-person overview rendering.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import mujoco
import numpy as np


KIT_ROOT = Path(__file__).resolve().parent.parent


class Real2SimG1Env:
    """Self-contained MuJoCo Real2Sim environment for Unitree G1 + BrainCo hands."""

    def __init__(
        self,
        kit_root: str | Path | None = None,
        render_width: int = 640,
        render_height: int = 480,
        scene_name: str = "plate",
    ) -> None:
        self.root = KIT_ROOT if kit_root is None else Path(kit_root).resolve()
        self.scene_name = scene_name
        self.policy_cfg = json.loads((self.root / "policy/policy_config.json").read_text(encoding="utf-8"))
        init_npz = "config/initial_state_drawer.npz" if scene_name == "drawer" else "config/initial_state.npz"
        self.init_data = dict(np.load(self.root / init_npz, allow_pickle=False))

        self.body_joint_names: list[str] = list(self.policy_cfg["body_joint_names_mujoco"])
        self.hand_joint_names: list[str] = list(self.policy_cfg["hand_joint_names_mujoco"])
        self.sparse_link_names: list[str] = list(self.policy_cfg["sparse_link_names"])

        self.body_kp = np.asarray(self.policy_cfg["body_kp_mujoco"], dtype=np.float64)
        self.body_kd = np.asarray(self.policy_cfg["body_kd_mujoco"], dtype=np.float64)
        self.body_armature = np.asarray(self.policy_cfg["body_armature_mujoco"], dtype=np.float64)
        self.body_effort = np.asarray(self.policy_cfg["body_effort_mujoco"], dtype=np.float64)

        hand_pd = self.policy_cfg["hand_pd"]
        self.hand_kp = float(hand_pd["kp"])
        self.hand_kd = float(hand_pd["kd"])
        self.hand_effort = float(hand_pd["effort_limit"])
        self.substeps = int(self.policy_cfg["substeps"])

        # Load Real2Sim scene and configure exact explicit PD + armature
        xml_rel = "assets/scene_drawer.xml" if scene_name == "drawer" else "assets/scene.xml"
        self.xml_path = self.root / xml_rel
        self.model = mujoco.MjModel.from_xml_path(str(self.xml_path))
        self.model.opt.timestep = 1.0 / float(self.policy_cfg["physics_hz"])
        self.model.actuator_gainprm[:] = 0.0
        self.model.actuator_biasprm[:] = 0.0

        self.body_qadr = np.array([self.model.jnt_qposadr[self.model.joint(n).id] for n in self.body_joint_names], dtype=np.int64)
        self.body_vadr = np.array([self.model.jnt_dofadr[self.model.joint(n).id] for n in self.body_joint_names], dtype=np.int64)
        self.hand_qadr = np.array([self.model.jnt_qposadr[self.model.joint(n).id] for n in self.hand_joint_names], dtype=np.int64)
        self.hand_vadr = np.array([self.model.jnt_dofadr[self.model.joint(n).id] for n in self.hand_joint_names], dtype=np.int64)

        for i, vadr in enumerate(self.body_vadr):
            self.model.dof_armature[vadr] = self.body_armature[i]
            self.model.dof_damping[vadr] = 0.0

        self.sparse_body_ids = [self.model.body(n).id for n in self.sparse_link_names]
        self.head_body_id = self.model.body("torso_link").id
        self.bottle_body_id = self.model.body("bottle").id
        self.plate_body_id: int | None = None
        if mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "plate") >= 0:
            self.plate_body_id = self.model.body("plate").id
        self.drawer_body_id: int | None = None
        self.drawer_slide_qadr: int | None = None
        self.drawer_target_site_id: int | None = None
        if mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "top_drawer") >= 0:
            self.drawer_body_id = self.model.body("top_drawer").id
            self.drawer_slide_qadr = int(self.model.jnt_qposadr[self.model.joint("top_slide").id])
            if mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "drawer_target") >= 0:
                self.drawer_target_site_id = self.model.site("drawer_target").id

        self.init_qpos = self.init_data["qpos"].astype(np.float64)
        self.init_qvel = self.init_data["qvel"].astype(np.float64)
        self.init_body_q = self.init_data["body_q"].astype(np.float64)
        self.init_hand_q = self.init_data["hand_q"].astype(np.float64)

        self.data = mujoco.MjData(self.model)
        self._renderer: mujoco.Renderer | None = None
        self._render_size = (render_width, render_height)
        self.step_count = 0
        self.reset()

    def reset(self) -> dict[str, Any]:
        """Reset robot + bottle + plate to the calibrated initial tabletop stance."""
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = self.init_qpos
        self.data.qvel[:] = self.init_qvel
        self.data.qfrc_applied[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        self.step_count = 0
        return self.get_state()

    def get_state(self) -> dict[str, Any]:
        """Return full robot + object + 5-sparse-link state dictionary."""
        sparse_pos = self.data.xpos[self.sparse_body_ids].copy()
        sparse_quat = self.data.xquat[self.sparse_body_ids].copy()
        return {
            "step": self.step_count,
            "time_s": float(self.data.time),
            "pelvis_pos": sparse_pos[0].copy(),
            "pelvis_quat_wxyz": sparse_quat[0].copy(),
            "left_wrist_pos": sparse_pos[1].copy(),
            "left_wrist_quat_wxyz": sparse_quat[1].copy(),
            "right_wrist_pos": sparse_pos[2].copy(),
            "right_wrist_quat_wxyz": sparse_quat[2].copy(),
            "left_ankle_pos": sparse_pos[3].copy(),
            "left_ankle_quat_wxyz": sparse_quat[3].copy(),
            "right_ankle_pos": sparse_pos[4].copy(),
            "right_ankle_quat_wxyz": sparse_quat[4].copy(),
            "sparse_pos": sparse_pos,
            "sparse_quat_wxyz": sparse_quat,
            "head_pos": self.data.xpos[self.head_body_id].copy(),
            "head_quat_wxyz": self.data.xquat[self.head_body_id].copy(),
            "base_ang_vel_local": self.data.qvel[3:6].copy(),
            "body_q": self.data.qpos[self.body_qadr].copy(),
            "body_dq": self.data.qvel[self.body_vadr].copy(),
            "hand_q": self.data.qpos[self.hand_qadr].copy(),
            "hand_dq": self.data.qvel[self.hand_vadr].copy(),
            "bottle_pos": self.data.xpos[self.bottle_body_id].copy(),
            "bottle_quat_wxyz": self.data.xquat[self.bottle_body_id].copy(),
            "plate_pos": self.data.xpos[self.plate_body_id].copy() if self.plate_body_id is not None else np.zeros(3),
            "plate_quat_wxyz": self.data.xquat[self.plate_body_id].copy() if self.plate_body_id is not None else np.array([1.0, 0.0, 0.0, 0.0]),
            "drawer_pos": self.data.xpos[self.drawer_body_id].copy() if self.drawer_body_id is not None else np.zeros(3),
            "drawer_target_pos": self.data.site_xpos[self.drawer_target_site_id].copy() if self.drawer_target_site_id is not None else np.zeros(3),
            "drawer_open_m": float(self.data.qpos[self.drawer_slide_qadr]) if self.drawer_slide_qadr is not None else 0.0,
            "qpos": self.data.qpos.copy(),
            "qvel": self.data.qvel.copy(),
        }

    def step(
        self,
        body_target_29: np.ndarray,
        hand_target_12: np.ndarray | None = None,
        substeps: int | None = None,
    ) -> dict[str, Any]:
        """Advance simulation by one 50 Hz control step (default 20 x 1 ms substeps)."""
        body_tgt = np.asarray(body_target_29, dtype=np.float64)
        if body_tgt.shape != (29,):
            raise ValueError(f"Expected body_target_29 shape (29,), got {body_tgt.shape}")
        if hand_target_12 is None:
            hand_tgt = self.init_hand_q
        else:
            hand_tgt = np.asarray(hand_target_12, dtype=np.float64)
            if hand_tgt.shape != (12,):
                raise ValueError(f"Expected hand_target_12 shape (12,), got {hand_tgt.shape}")

        n_sub = self.substeps if substeps is None else int(substeps)
        for _ in range(n_sub):
            q_b = self.data.qpos[self.body_qadr]
            v_b = self.data.qvel[self.body_vadr]
            tau_b = np.clip(self.body_kp * (body_tgt - q_b) - self.body_kd * v_b, -self.body_effort, self.body_effort)

            q_h = self.data.qpos[self.hand_qadr]
            v_h = self.data.qvel[self.hand_vadr]
            tau_h = np.clip(self.hand_kp * (hand_tgt - q_h) - self.hand_kd * v_h, -self.hand_effort, self.hand_effort)

            self.data.qfrc_applied[:] = 0.0
            self.data.qfrc_applied[self.body_vadr] = tau_b
            self.data.qfrc_applied[self.hand_vadr] = tau_h
            mujoco.mj_step(self.model, self.data)

        self.step_count += 1
        return self.get_state()

    def _ensure_renderer(self, width: int, height: int) -> mujoco.Renderer:
        if self._renderer is None or self._render_size != (width, height):
            if self._renderer is not None:
                self._renderer.close()
            self._renderer = mujoco.Renderer(self.model, height=height, width=width)
            self._render_size = (width, height)
        return self._renderer

    def render_camera(self, camera_name: str = "koda_front", width: int = 640, height: int = 480) -> np.ndarray:
        """Render RGB image [H, W, 3] uint8 from a named scene camera (e.g., 'koda_front')."""
        r = self._ensure_renderer(width, height)
        r.update_scene(self.data, camera=camera_name)
        return r.render()

    def render_overview(
        self,
        width: int = 640,
        height: int = 480,
        azimuth: float = 135.0,
        elevation: float = -22.0,
        distance: float = 1.95,
        lookat: tuple[float, float, float] = (0.16, -0.45, 0.85),
    ) -> np.ndarray:
        """Render RGB image [H, W, 3] uint8 from a 3rd-person tabletop overview camera."""
        r = self._ensure_renderer(width, height)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = lookat
        cam.distance = distance
        cam.azimuth = azimuth
        cam.elevation = elevation
        r.update_scene(self.data, camera=cam)
        return r.render()

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
