"""Abstract Whole-Body + Dexterous Gripper Controller built on ArchonRobotics Anchor 1 (5-link controller).

Maps high-level discrete button actions (ideal for single-click GUI agents like Skydive)
to smooth 50 Hz 5-link trajectories [pelvis, L_wrist, R_wrist, L_ankle, R_ankle] + 12-DOF
BrainCo dexterous hand gripper commands, tracked closed-loop by Anchor 1 ONNX.
"""
from __future__ import annotations

import base64
import io
import math
import sys
import threading
import time
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from PIL import Image, ImageDraw


BASE_DIR = Path(__file__).resolve().parent
KIT_ROOT = BASE_DIR / "g1_real2sim_anchor1_skydive_kit"
if str(KIT_ROOT) not in sys.path:
    sys.path.insert(0, str(KIT_ROOT))

from real_hardware.g1_pose_renderer import G1PoseRenderer
from src.anchor1_policy import Anchor1Controller, quat_mul, quat_unit
from src.real2sim_env import Real2SimG1Env


# Gripper preset poses (6-DOF per hand: [thumb_meta, thumb_prox, index, middle, ring, pinky])
HAND_PRESETS: dict[str, np.ndarray] = {
    "open": np.array([1.25, 0.00, 0.00, 0.00, 0.00, 0.00], dtype=np.float64),
    "half": np.array([1.32, 0.04, 0.22, 0.24, 0.22, 0.18]),
    "grasp": np.array([1.43, 0.37, 0.68, 0.78, 0.76, 0.61]),
}

STEP_SIZE_PROFILES: dict[str, dict[str, float]] = {
    "fine": {"eef_m": 0.02, "walk_xy_m": 0.04, "walk_yaw_deg": 6.0, "waist_rad": 0.05, "squat_m": 0.03},
    "medium": {"eef_m": 0.04, "walk_xy_m": 0.08, "walk_yaw_deg": 12.0, "waist_rad": 0.08, "squat_m": 0.05},
    "large": {"eef_m": 0.07, "walk_xy_m": 0.10, "walk_yaw_deg": 18.0, "waist_rad": 0.12, "squat_m": 0.08},
}


def axis_angle_quat(axis: list[float] | np.ndarray, angle_rad: float) -> np.ndarray:
    ax = np.asarray(axis, dtype=np.float64)
    n = np.linalg.norm(ax)
    if n < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    ax = ax / n
    s = math.sin(angle_rad * 0.5)
    return np.array([math.cos(angle_rad * 0.5), ax[0] * s, ax[1] * s, ax[2] * s], dtype=np.float64)


def yaw_from_quat_wxyz(q: np.ndarray) -> float:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny_cosp, cosy_cosp)


def rotate_xy(vec3: np.ndarray, origin3: np.ndarray, d_yaw: float) -> np.ndarray:
    rel = vec3 - origin3
    c, s = math.cos(d_yaw), math.sin(d_yaw)
    out = origin3.copy()
    out[0] += c * rel[0] - s * rel[1]
    out[1] += s * rel[0] + c * rel[1]
    out[2] = vec3[2]
    return out


class G1AbstractRobotController:
    """Thread-safe high-level discrete-action controller wrapping Real2SimG1Env + Anchor1Controller."""

    def __init__(
        self,
        kit_root: Path | None = None,
        reference_frame: str = "global",
        scene_name: str = "drawer",
    ) -> None:
        self.kit_root = KIT_ROOT if kit_root is None else Path(kit_root).resolve()
        self.reference_frame = reference_frame
        self.scene_name = scene_name
        self._lock = threading.RLock()
        self.on_control_step = None

        self.ctrl = Anchor1Controller(self.kit_root, reference_frame=reference_frame, intra_op_threads=4)
        self.env: Real2SimG1Env | None = None
        self._init_env_for_scene(scene_name)
        try:
            self.pose_renderer: G1PoseRenderer | None = G1PoseRenderer(kit_root=self.kit_root, width=340, height=230)
        except Exception as exc:
            print(f"[SimG1] 3D MuJoCo pose renderer unavailable (SVG fallback active): {exc}", flush=True)
            self.pose_renderer = None

        self.step_profile: str = "medium"
        self.action_count: int = 0
        self.history: list[dict[str, Any]] = []
        self.left_gripper_state: str = "open"
        self.right_gripper_state: str = "open"
        self.waist_pitch: float = 0.0
        self.waist_roll: float = 0.0
        self.waist_yaw: float = 0.0
        self.waist_z_offset: float = 0.0

        self.state: dict[str, Any] = {}
        self.tgt_pos: np.ndarray = np.zeros((5, 3), dtype=np.float64)
        self.tgt_quat: np.ndarray = np.zeros((5, 4), dtype=np.float64)
        self.init_tgt_pos: np.ndarray = np.zeros((5, 3), dtype=np.float64)
        self.init_tgt_quat: np.ndarray = np.zeros((5, 4), dtype=np.float64)
        self.base_pelvis_quat: np.ndarray = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.base_pelvis_z: float = 0.79
        self.hand_tgt: np.ndarray = np.zeros(12, dtype=np.float64)
        self.last_action_label: str = "已就绪 (初始站姿)"
        self.last_action_warning: str = ""

        self.reset()

    def _init_env_for_scene(self, scene_name: str) -> None:
        if self.env is not None:
            self.env.close()
        self.scene_name = scene_name
        self.env = Real2SimG1Env(self.kit_root, render_width=640, render_height=400, scene_name=scene_name)
        # Boost scene illumination moderately: crisp dark hands & bright tabletop without washing out metallic torso
        self.env.model.vis.headlight.ambient[:] = [0.28, 0.28, 0.28]
        self.env.model.vis.headlight.diffuse[:] = [0.78, 0.78, 0.78]
        self.env.model.vis.headlight.specular[:] = [0.45, 0.45, 0.45]
        if self.env.model.nlight > 0:
            self.env.model.light_ambient[:] = np.clip(self.env.model.light_ambient + 0.14, 0.0, 1.0)
            self.env.model.light_diffuse[:] = np.clip(self.env.model.light_diffuse * 1.18, 0.0, 1.0)
        # Resolve sticking contacts without changing the can mass or friction.
        model = self.env.model
        model.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
        model.opt.impratio = 10.0

        # Cached body IDs for telemetry
        self._r_palm_id = self.env.model.body("right_base_link").id
        self._l_palm_id = self.env.model.body("left_base_link").id
        self._r_idx_id = self.env.model.body("right_index_tip").id
        self._r_thb_id = self.env.model.body("right_thumb_tip").id
        self._l_idx_id = self.env.model.body("left_index_tip_Link").id
        self._l_thb_id = self.env.model.body("left_thumb_tip_Link").id

    def switch_scene(self, scene_name: str) -> dict[str, Any]:
        if scene_name not in ("drawer", "plate"):
            raise ValueError(f"Unknown scene: {scene_name}")
        with self._lock:
            if scene_name != self.scene_name:
                self._init_env_for_scene(scene_name)
            return self.reset()

    def reset(self) -> dict[str, Any]:
        with self._lock:
            self.state = self.env.reset()
            self.tgt_pos = self.state["sparse_pos"].copy()
            self.tgt_quat = self.state["sparse_quat_wxyz"].copy()
            self.init_tgt_pos = self.tgt_pos.copy()
            self.init_tgt_quat = self.tgt_quat.copy()
            self.base_pelvis_quat = self.tgt_quat[0].copy()
            self.base_pelvis_z = float(self.tgt_pos[0, 2])

            self.hand_tgt = np.concatenate([HAND_PRESETS["open"], HAND_PRESETS["open"]], axis=0)
            self.ctrl.reset(self.state, first_target_pos5=self.tgt_pos)

            # Briefly settle 10 steps with open hands so initial view matches active control
            self._interp_to(self.tgt_pos, self.tgt_quat, self.hand_tgt, steps=10, settle=5)

            self.action_count = 0
            self.history = []
            self.left_gripper_state = "open"
            self.right_gripper_state = "open"
            self.waist_pitch = 0.0
            self.waist_roll = 0.0
            self.waist_yaw = 0.0
            self.waist_z_offset = 0.0
            self.last_action_label = "场景已重置 (初始站姿)"
            self.last_action_warning = ""
            return self.get_status_dict()

    # ------------------------------------------------------------------
    # Low-level Anchor 1 5-link smooth trajectory execution
    # ------------------------------------------------------------------
    def _interp_to(
        self,
        new_pos: np.ndarray,
        new_quat: np.ndarray,
        new_hand: np.ndarray,
        steps: int = 28,
        settle: int = 6,
    ) -> None:
        p0 = self.tgt_pos.copy()
        q0 = self.tgt_quat.copy()
        h0 = self.hand_tgt.copy()
        nq = new_quat.copy()
        for k in range(5):
            if float(np.dot(q0[k], nq[k])) < 0.0:
                nq[k] = -nq[k]

        for i in range(1, max(1, steps) + 1):
            a = 0.5 - 0.5 * math.cos(math.pi * i / max(1, steps))
            p = (1.0 - a) * p0 + a * new_pos
            q = quat_unit((1.0 - a) * q0 + a * nq)
            h = (1.0 - a) * h0 + a * new_hand
            body_tgt = self.ctrl.act(self.state, p, q)
            self.state = self.env.step(body_tgt, h)
            if self.on_control_step is not None:
                self.on_control_step(self)

        self.tgt_pos = new_pos.copy()
        self.tgt_quat = nq.copy()
        self.hand_tgt = new_hand.copy()

        for _ in range(max(0, settle)):
            body_tgt = self.ctrl.act(self.state, self.tgt_pos, self.tgt_quat)
            self.state = self.env.step(body_tgt, self.hand_tgt)
            if self.on_control_step is not None:
                self.on_control_step(self)

    def _robot_axes_xy(self) -> tuple[np.ndarray, np.ndarray]:
        """Return (forward_unit_xy, right_unit_xy) in world coordinates based on base pelvis heading."""
        yaw = yaw_from_quat_wxyz(self.base_pelvis_quat)
        # In G1 pelvis frame, local +X is forward, local -Y is right
        fwd = np.array([math.cos(yaw), math.sin(yaw), 0.0], dtype=np.float64)
        right = np.array([math.sin(yaw), -math.cos(yaw), 0.0], dtype=np.float64)
        return fwd, right

    def _compose_pelvis_quat(self) -> np.ndarray:
        """Compose base heading + waist pitch/roll/yaw offsets in robot local frame."""
        # Local pelvis axes: +X forward, +Y left, +Z up
        # Pitch forward = +Y rotation; roll right = +X rotation; yaw left = +Z rotation
        q_local = quat_mul(
            axis_angle_quat([0.0, 0.0, 1.0], self.waist_yaw),
            quat_mul(
                axis_angle_quat([0.0, 1.0, 0.0], self.waist_pitch),
                axis_angle_quat([1.0, 0.0, 0.0], self.waist_roll),
            ),
        )
        return quat_unit(quat_mul(self.base_pelvis_quat, q_local))

    # ------------------------------------------------------------------
    # 1. Locomotion primitives (bipedal stepping via 5-link trajectory)
    # ------------------------------------------------------------------
    def _walk_translate(self, d_fwd: float, d_right: float) -> str:
        fwd, right = self._robot_axes_xy()
        delta = d_fwd * fwd + d_right * right

        # Safety bounds around the tabletop/drawer workspace so robot doesn't collide into table or walk off mat
        next_pelv = self.tgt_pos[0] + delta
        clamped_pelv = next_pelv.copy()
        if self.scene_name == "drawer":
            clamped_pelv[0] = float(np.clip(clamped_pelv[0], -1.25, 0.72))
            clamped_pelv[1] = float(np.clip(clamped_pelv[1], -1.45, -0.38))
        else:
            clamped_pelv[0] = float(np.clip(clamped_pelv[0], -0.25, 0.72))
            clamped_pelv[1] = float(np.clip(clamped_pelv[1], -0.95, -0.60))
        actual_delta = clamped_pelv - self.tgt_pos[0]
        actual_delta[2] = 0.0
        warn = ""
        if np.linalg.norm(actual_delta) < 0.005:
            return "已到达安全站位边界（前方紧贴桌沿或已达边缘）"
        if np.linalg.norm(actual_delta - delta) > 0.005:
            warn = "已自动限幅以避免碰撞桌面"

        # Choose leading foot naturally: stepping right -> lead right foot (4); left -> lead left foot (3)
        if abs(d_right) >= abs(d_fwd):
            first_foot = 4 if d_right >= 0 else 3
        else:
            first_foot = 4 if (self.action_count % 2 == 0) else 3
        second_foot = 3 if first_foot == 4 else 4

        lift_h = 0.035
        phases = [
            (first_foot, +lift_h, 0.35, 9, 0),
            (first_foot, -lift_h, 0.30, 9, 2),
            (second_foot, +lift_h, 0.20, 9, 0),
            (second_foot, -lift_h, 0.15, 9, 4),
        ]
        for foot_idx, lift_z, body_frac, n_steps, n_settle in phases:
            p = self.tgt_pos.copy()
            p[foot_idx] = p[foot_idx] + 0.5 * actual_delta + np.array([0.0, 0.0, lift_z])
            p[0] = p[0] + body_frac * actual_delta
            p[1] = p[1] + body_frac * actual_delta
            p[2] = p[2] + body_frac * actual_delta
            self._interp_to(p, self.tgt_quat, self.hand_tgt, steps=n_steps, settle=n_settle)
        return warn

    def _walk_turn(self, d_yaw_rad: float) -> str:
        """In-place bipedal turning step around current pelvis XY."""
        pivot = self.tgt_pos[0].copy()
        dq = axis_angle_quat([0.0, 0.0, 1.0], d_yaw_rad)
        first_foot = 3 if d_yaw_rad > 0 else 4
        second_foot = 4 if first_foot == 3 else 3

        # Compute full rotated target
        final_pos = self.tgt_pos.copy()
        final_quat = self.tgt_quat.copy()
        for k in range(5):
            final_pos[k] = rotate_xy(self.tgt_pos[k], pivot, d_yaw_rad)
            final_quat[k] = quat_unit(quat_mul(dq, self.tgt_quat[k]))

        self.base_pelvis_quat = quat_unit(quat_mul(dq, self.base_pelvis_quat))
        final_quat[0] = self._compose_pelvis_quat()

        lift_h = 0.032
        # Step 1: leading foot lifts & turns
        p1 = self.tgt_pos.copy()
        q1 = self.tgt_quat.copy()
        p1[first_foot] = 0.5 * (self.tgt_pos[first_foot] + final_pos[first_foot]) + np.array([0, 0, lift_h])
        q1[first_foot] = quat_unit(0.5 * self.tgt_quat[first_foot] + 0.5 * final_quat[first_foot])
        for k in (0, 1, 2):
            p1[k] = 0.65 * self.tgt_pos[k] + 0.35 * final_pos[k]
            q1[k] = quat_unit(0.65 * self.tgt_quat[k] + 0.35 * final_quat[k])
        self._interp_to(p1, q1, self.hand_tgt, steps=9, settle=0)

        # Land leading foot
        p2 = p1.copy()
        q2 = q1.copy()
        p2[first_foot] = final_pos[first_foot]
        q2[first_foot] = final_quat[first_foot]
        for k in (0, 1, 2):
            p2[k] = 0.35 * self.tgt_pos[k] + 0.65 * final_pos[k]
            q2[k] = quat_unit(0.35 * self.tgt_quat[k] + 0.65 * final_quat[k])
        self._interp_to(p2, q2, self.hand_tgt, steps=9, settle=2)

        # Step 2: trailing foot lifts & turns
        p3 = p2.copy()
        q3 = q2.copy()
        p3[second_foot] = 0.5 * (self.tgt_pos[second_foot] + final_pos[second_foot]) + np.array([0, 0, lift_h])
        q3[second_foot] = quat_unit(0.5 * self.tgt_quat[second_foot] + 0.5 * final_quat[second_foot])
        for k in (0, 1, 2):
            p3[k] = 0.15 * self.tgt_pos[k] + 0.85 * final_pos[k]
            q3[k] = quat_unit(0.15 * self.tgt_quat[k] + 0.85 * final_quat[k])
        self._interp_to(p3, q3, self.hand_tgt, steps=9, settle=0)

        # Land trailing foot
        self._interp_to(final_pos, final_quat, self.hand_tgt, steps=9, settle=4)
        return ""

    # ------------------------------------------------------------------
    # 2. Waist / Torso posture primitives
    # ------------------------------------------------------------------
    def _waist_adjust(
        self,
        d_pitch: float = 0.0,
        d_roll: float = 0.0,
        d_yaw: float = 0.0,
        d_z: float = 0.0,
        reset_waist: bool = False,
    ) -> str:
        old_pitch, old_roll, old_yaw, old_z = (
            self.waist_pitch,
            self.waist_roll,
            self.waist_yaw,
            self.waist_z_offset,
        )
        if reset_waist:
            self.waist_pitch = 0.0
            self.waist_roll = 0.0
            self.waist_yaw = 0.0
            self.waist_z_offset = 0.0
        else:
            self.waist_pitch = float(np.clip(self.waist_pitch + d_pitch, -0.10, 0.22))
            self.waist_roll = float(np.clip(self.waist_roll + d_roll, -0.14, 0.14))
            self.waist_yaw = float(np.clip(self.waist_yaw + d_yaw, -0.28, 0.28))
            self.waist_z_offset = float(np.clip(self.waist_z_offset + d_z, -0.22, 0.02))

        actual_dp = self.waist_pitch - old_pitch
        actual_dr = self.waist_roll - old_roll
        actual_dy = self.waist_yaw - old_yaw
        actual_dz = self.waist_z_offset - old_z

        if abs(actual_dp) + abs(actual_dr) + abs(actual_dy) + abs(actual_dz) < 1e-4:
            return "腰部已到达安全姿态限位"

        fwd, right = self._robot_axes_xy()
        p = self.tgt_pos.copy()
        q = self.tgt_quat.copy()

        # Pelvis height and subtle forward/lateral weight shift when leaning
        p[0, 2] = self.base_pelvis_z + self.waist_z_offset
        q[0] = self._compose_pelvis_quat()

        # Move both wrists naturally with torso pitch/roll/yaw/crouch so upper body moves cohesively
        wrist_shift = (0.28 * actual_dp) * fwd + (0.25 * actual_dr) * right + np.array([0.0, 0.0, actual_dz - 0.06 * actual_dp])
        dq_yaw = axis_angle_quat([0.0, 0.0, 1.0], actual_dy)
        pivot = p[0].copy()
        for idx in (1, 2):
            p[idx] = rotate_xy(p[idx], pivot, actual_dy) + wrist_shift
            min_z = 0.52 if (self.scene_name == "drawer" and p[idx, 0] < -0.58) else 0.785
            p[idx, 2] = max(p[idx, 2], min_z)
            q[idx] = quat_unit(quat_mul(dq_yaw, q[idx]))

        self._interp_to(p, q, self.hand_tgt, steps=14, settle=3)
        return ""

    # ------------------------------------------------------------------
    # 3. Dual-arm End-Effector (EEF) primitives
    # ------------------------------------------------------------------
    def _move_eef(self, side: str, d_fwd: float, d_right: float, d_up: float) -> str:
        idx = 2 if side == "right" else 1
        fwd, right = self._robot_axes_xy()
        delta = d_fwd * fwd + d_right * right + np.array([0.0, 0.0, d_up], dtype=np.float64)

        p = self.tgt_pos.copy()
        cand = p[idx] + delta

        # Workspace safety box relative to current pelvis (prevents impossible reach / falling)
        pelv = p[0]
        rel = cand - pelv
        fwd_proj = float(np.dot(rel[:2], fwd[:2]))
        right_proj = float(np.dot(rel[:2], right[:2]))

        warn = ""
        fwd_clamped = float(np.clip(fwd_proj, 0.04, 0.44))
        if side == "right":
            right_clamped = float(np.clip(right_proj, -0.18, 0.40))
        else:
            right_clamped = float(np.clip(right_proj, -0.40, 0.18))
        # In drawer scene, allow lowering wrists down to drawer tray level (~0.52m) when off the main table
        over_main_table = (
            self.scene_name == "drawer"
            and (-0.61 <= cand[0] <= 0.61)
            and (-0.31 <= cand[1] <= 0.31)
        )
        if self.scene_name == "drawer" and not over_main_table:
            z_low = max(0.50, float(pelv[2]) - 0.22)
        else:
            z_low = 0.785
        z_clamped = float(np.clip(cand[2], z_low, 1.12))

        if abs(fwd_clamped - fwd_proj) > 1e-3 or abs(right_clamped - right_proj) > 1e-3 or abs(z_clamped - cand[2]) > 1e-3:
            warn = "已到达手臂安全工作空间边界（可先移动下肢或腰部配合）"

        new_w = pelv + fwd_clamped * fwd + right_clamped * right
        new_w[2] = z_clamped
        if np.linalg.norm(new_w - p[idx]) < 0.002:
            return warn or "已到达边界"

        p[idx] = new_w
        self._interp_to(p, self.tgt_quat, self.hand_tgt, steps=14, settle=3)
        return warn

    def _rotate_wrist(self, side: str, axis_name: str, angle_rad: float) -> str:
        idx = 2 if side == "right" else 1
        fwd, right = self._robot_axes_xy()
        if axis_name == "roll":
            axis = fwd
        elif axis_name == "pitch":
            axis = right
        else:
            axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        q = self.tgt_quat.copy()
        dq = axis_angle_quat(axis, angle_rad)
        q[idx] = quat_unit(quat_mul(dq, q[idx]))
        self._interp_to(self.tgt_pos, q, self.hand_tgt, steps=10, settle=2)
        return ""

    # ------------------------------------------------------------------
    # 4. Dexterous Hand as Gripper primitives
    # ------------------------------------------------------------------
    def _can_contacts(self, side: str) -> set[str]:
        """Count distinct contacting digits, not the number of mesh contacts."""
        model, data = self.env.model, self.env.data
        can = self.env.bottle_body_id
        digits = set()
        for contact in data.contact:
            if contact.dist > 0:
                continue
            a, b = model.geom_bodyid[contact.geom]
            if can not in (a, b):
                continue
            name = model.body(b if a == can else a).name
            if name.startswith(side + "_"):
                digit = name.split("_")[1]
                if digit in ("thumb", "index", "middle", "ring", "pinky"):
                    digits.add(digit)
        return digits

    def _has_wrap(self, side: str) -> bool:
        digits = self._can_contacts(side)
        return "thumb" in digits and len(digits) >= 3

    def _set_gripper(self, side: str, preset: str) -> str:
        # A repeated grasp must not partially reopen a loaded hand.
        if preset == "grasp" and self._has_wrap(side):
            return ""
        h = self.hand_tgt.copy()
        sl = slice(6, 12) if side == "right" else slice(0, 6)
        if preset == "grasp":
            for phase in ("half", "grasp"):
                h[sl] = HAND_PRESETS[phase]
                self._interp_to(self.tgt_pos, self.tgt_quat, h, steps=13, settle=6)
        else:
            h[sl] = HAND_PRESETS[preset]
            self._interp_to(self.tgt_pos, self.tgt_quat, h, steps=10, settle=2)
        setattr(self, side + "_gripper_state", preset)
        if preset == "grasp" and not self._has_wrap(side):
            return "未包住罐身，请张开手并调整手腕位置"
        return ""

    # ------------------------------------------------------------------
    # Unified single-button action dispatcher
    # ------------------------------------------------------------------
    def execute_action(self, action_id: str) -> dict[str, Any]:
        with self._lock:
            t0 = time.perf_counter()
            prof = STEP_SIZE_PROFILES[self.step_profile]
            eef = prof["eef_m"]
            w_xy = prof["walk_xy_m"]
            w_yaw = math.radians(prof["walk_yaw_deg"])
            waist_r = prof["waist_rad"]
            squat_dz = prof["squat_m"]

            warn = ""
            label = action_id

            # Step profile switching (zero sim steps, instant UI change)
            if action_id in ("step_fine", "step_medium", "step_large"):
                self.step_profile = action_id.replace("step_", "")
                names = {"fine": "精细 (2cm)", "medium": "标准 (4cm)", "large": "大步 (7cm)"}
                self.last_action_label = f"步幅切换为: {names[self.step_profile]}"
                self.last_action_warning = ""
                return self.get_status_dict()

            # Scene switching
            if action_id in ("scene_drawer", "scene_plate"):
                target_scene = action_id.replace("scene_", "")
                return self.switch_scene(target_scene)

            # Reset
            if action_id == "reset":
                return self.reset()

            # Hold / stabilize
            if action_id == "hold":
                self._interp_to(self.tgt_pos, self.tgt_quat, self.hand_tgt, steps=15, settle=0)
                label = "保持站稳 (0.3s)"

            # 1. Locomotion (Lower body)
            elif action_id == "walk_forward":
                warn = self._walk_translate(+w_xy, 0.0)
                label = f"下肢前进 ({int(w_xy*100)}cm)"
            elif action_id == "walk_backward":
                warn = self._walk_translate(-w_xy, 0.0)
                label = f"下肢后退 ({int(w_xy*100)}cm)"
            elif action_id == "walk_left":
                warn = self._walk_translate(0.0, -w_xy)
                label = f"下肢左移 ({int(w_xy*100)}cm)"
            elif action_id == "walk_right":
                warn = self._walk_translate(0.0, +w_xy)
                label = f"下肢右移 ({int(w_xy*100)}cm)"
            elif action_id == "turn_left":
                warn = self._walk_turn(+w_yaw)
                label = f"下肢左转 ({int(prof['walk_yaw_deg'])}°)"
            elif action_id == "turn_right":
                warn = self._walk_turn(-w_yaw)
                label = f"下肢右转 ({int(prof['walk_yaw_deg'])}°)"
            elif action_id in ("squat_down", "waist_down"):
                warn = self._waist_adjust(d_z=-squat_dz)
                label = f"下蹲 (-{int(squat_dz*100)}cm)"
            elif action_id in ("squat_up", "waist_up"):
                warn = self._waist_adjust(d_z=+squat_dz)
                label = f"起身 (+{int(squat_dz*100)}cm)"

            # 2. Waist (Torso)
            elif action_id == "waist_forward":
                warn = self._waist_adjust(d_pitch=+waist_r)
                label = "腰部前倾弯腰"
            elif action_id == "waist_backward":
                warn = self._waist_adjust(d_pitch=-waist_r)
                label = "腰部后仰起身"
            elif action_id == "waist_left":
                warn = self._waist_adjust(d_yaw=+waist_r * 1.4)
                label = "腰部左转"
            elif action_id == "waist_right":
                warn = self._waist_adjust(d_yaw=-waist_r * 1.4)
                label = "腰部右转"
            elif action_id == "waist_roll_left":
                warn = self._waist_adjust(d_roll=-waist_r)
                label = "腰部左侧倾"
            elif action_id == "waist_roll_right":
                warn = self._waist_adjust(d_roll=+waist_r)
                label = "腰部右侧倾"
            elif action_id == "waist_reset":
                warn = self._waist_adjust(reset_waist=True)
                label = "腰部与下蹲回正"

            # 3. Right Arm EEF
            elif action_id == "right_forward":
                warn = self._move_eef("right", +eef, 0.0, 0.0)
                label = f"右臂前伸 (+{int(eef*100)}cm)"
            elif action_id == "right_backward":
                warn = self._move_eef("right", -eef, 0.0, 0.0)
                label = f"右臂收回 (-{int(eef*100)}cm)"
            elif action_id == "right_left":
                warn = self._move_eef("right", 0.0, -eef, 0.0)
                label = f"右臂左移 (-{int(eef*100)}cm)"
            elif action_id == "right_right":
                warn = self._move_eef("right", 0.0, +eef, 0.0)
                label = f"右臂右移 (+{int(eef*100)}cm)"
            elif action_id == "right_up":
                warn = self._move_eef("right", 0.0, 0.0, +eef)
                label = f"右臂抬高 (+{int(eef*100)}cm)"
            elif action_id == "right_down":
                warn = self._move_eef("right", 0.0, 0.0, -eef)
                label = f"右臂放低 (-{int(eef*100)}cm)"
            elif action_id == "right_roll_in":
                warn = self._rotate_wrist("right", "roll", -0.22)
                label = "右腕内旋"
            elif action_id == "right_roll_out":
                warn = self._rotate_wrist("right", "roll", +0.22)
                label = "右腕外旋"

            # 4. Left Arm EEF
            elif action_id == "left_forward":
                warn = self._move_eef("left", +eef, 0.0, 0.0)
                label = f"左臂前伸 (+{int(eef*100)}cm)"
            elif action_id == "left_backward":
                warn = self._move_eef("left", -eef, 0.0, 0.0)
                label = f"左臂收回 (-{int(eef*100)}cm)"
            elif action_id == "left_left":
                warn = self._move_eef("left", 0.0, -eef, 0.0)
                label = f"左臂左移 (-{int(eef*100)}cm)"
            elif action_id == "left_right":
                warn = self._move_eef("left", 0.0, +eef, 0.0)
                label = f"左臂右移 (+{int(eef*100)}cm)"
            elif action_id == "left_up":
                warn = self._move_eef("left", 0.0, 0.0, +eef)
                label = f"左臂抬高 (+{int(eef*100)}cm)"
            elif action_id == "left_down":
                warn = self._move_eef("left", 0.0, 0.0, -eef)
                label = f"左臂放低 (-{int(eef*100)}cm)"
            elif action_id == "left_roll_in":
                warn = self._rotate_wrist("left", "roll", +0.22)
                label = "左腕内旋"
            elif action_id == "left_roll_out":
                warn = self._rotate_wrist("left", "roll", -0.22)
                label = "左腕外旋"

            # 5. Dexterous Hands as Grippers
            elif action_id == "right_open":
                warn = self._set_gripper("right", "open")
                label = "右手张开"
            elif action_id == "right_half":
                warn = self._set_gripper("right", "half")
                label = "右手预弯"
            elif action_id == "right_grasp":
                warn = self._set_gripper("right", "grasp")
                label = "右手原地包握"
            elif action_id == "left_open":
                warn = self._set_gripper("left", "open")
                label = "左手张开"
            elif action_id == "left_half":
                warn = self._set_gripper("left", "half")
                label = "左手预弯"
            elif action_id == "left_grasp":
                warn = self._set_gripper("left", "grasp")
                label = "左手原地包握"
            else:
                raise ValueError(f"Unknown action_id: {action_id}")

            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            self.action_count += 1
            self.last_action_label = label
            self.last_action_warning = warn
            self.history.append({
                "idx": self.action_count,
                "action_id": action_id,
                "label": label,
                "ms": elapsed_ms,
                "warn": warn,
            })
            if len(self.history) > 30:
                self.history = self.history[-30:]

            return self.get_status_dict()

    # ------------------------------------------------------------------
    # Telemetry, Task Evaluation & Multi-View Camera Rendering
    # ------------------------------------------------------------------
    def _eval_task(self) -> dict[str, Any]:
        bottle = self.state["bottle_pos"]
        pelvis = self.state["pelvis_pos"]
        bottle_z = float(bottle[2])
        fallen_robot = float(pelvis[2]) < 0.42
        wrapped = [side for side in ("left", "right") if self._has_wrap(side)]
        tipped = bool(self.env.data.body("bottle").xmat[8] < 0.9)
        can_lifted = bottle_z > 0.825 and bool(wrapped)
        released = self.right_gripper_state == self.left_gripper_state == "open" and not wrapped
        contact_info = {
            "wrapped": wrapped,
            "tipped": tipped,
            "can_height_cm": round(bottle_z * 100, 1),
            "can_lifted": can_lifted,
        }

        if self.scene_name == "drawer":
            drw_tgt = self.state["drawer_target_pos"]
            drw_open = float(self.state["drawer_open_m"])
            xy_dist = float(np.linalg.norm(bottle[:2] - drw_tgt[:2]))
            # Inside open top drawer tray: tray width ~30cm (half 15cm), depth ~36cm, floor z=0.482m
            dx = abs(float(bottle[0] - drw_tgt[0]))
            dy = abs(float(bottle[1] - drw_tgt[1]))
            can_in_drawer = (dx < 0.145) and (dy < 0.175) and (0.48 <= bottle_z <= 0.62)
            can_dropped = (bottle_z < 0.42) or ((not can_in_drawer) and bottle_z < 0.65 and float(bottle[0]) > -0.58)
            success = can_in_drawer and released and (not fallen_robot)

            if fallen_robot:
                stage = "机器人失衡，请点击重置"
            elif can_dropped:
                stage = "可乐罐掉落地面，请点击重置"
            elif success:
                stage = "任务完成！可乐罐已稳稳放入抽屉"
            elif can_in_drawer and not released:
                stage = "可乐罐已进入抽屉，请张开手释放"
            elif can_lifted and xy_dist < 0.25:
                stage = "已到达抽屉上方，请下蹲或放低手臂放入抽屉"
            elif can_lifted:
                stage = "已抓起可乐罐，请后退并向左走向抽屉"
            elif wrapped:
                stage = "手指已包住罐身，请抬高手臂"
            elif tipped:
                stage = "罐子已倾倒，请重置场景后再抓取"
            else:
                stage = f"任务：抓起右侧可乐罐并放入左侧抽屉（已开 {int(drw_open*100)}cm）"

            return {
                "scene": "drawer",
                "success": success,
                "can_on_target": can_in_drawer,
                **contact_info,
                "can_dropped": can_dropped,
                "robot_stable": not fallen_robot,
                "drawer_open_cm": round(drw_open * 100.0, 1),
                "bottle_to_target_cm": round(xy_dist * 100.0, 1),
                "stage_text": stage,
            }

        plate = self.state["plate_pos"]
        xy_dist = float(np.linalg.norm(bottle[:2] - plate[:2]))
        can_dropped = bottle_z < 0.65
        can_on_plate = (xy_dist < 0.085) and (0.745 <= bottle_z <= 0.82)
        success = can_on_plate and released and not fallen_robot and not tipped

        if fallen_robot:
            stage = "机器人失衡，请点击重置"
        elif can_dropped:
            stage = "可乐罐掉落桌下，请点击重置"
        elif success:
            stage = "任务完成！可乐罐已稳稳放入蓝色盘子"
        elif can_on_plate and not released:
            stage = "可乐罐已到达盘中，请张开手释放"
        elif can_lifted and xy_dist < 0.10:
            stage = "已举到蓝色盘子正上方，请放低手臂"
        elif can_lifted:
            stage = "已抓起可乐罐，请向右移动靠近蓝色盘子"
        elif wrapped:
            stage = "手指已包住罐身，请抬高手臂"
        elif tipped:
            stage = "罐子已倾倒，请重置场景后再抓取"
        else:
            stage = "任务：将红色可乐罐放到蓝色盘子"

        return {
            "scene": "plate",
            "success": success,
            "can_on_target": can_on_plate,
            **contact_info,
            "can_dropped": can_dropped,
            "robot_stable": not fallen_robot,
            "bottle_to_target_cm": round(xy_dist * 100.0, 1),
            "stage_text": stage,
        }

    def _build_sim_proprio(self, task: dict[str, Any]) -> dict[str, Any]:
        """Build the same proprioception HUD payload in MuJoCo simulation mode."""
        body_map = {
            "pelvis": "pelvis",
            "torso": "torso_link",
            "l_shoulder": "left_shoulder_pitch_link",
            "l_elbow": "left_elbow_link",
            "l_wrist": "left_wrist_yaw_link",
            "r_shoulder": "right_shoulder_pitch_link",
            "r_elbow": "right_elbow_link",
            "r_wrist": "right_wrist_yaw_link",
            "l_hip": "left_hip_pitch_link",
            "l_knee": "left_knee_link",
            "l_ankle": "left_ankle_roll_link",
            "r_hip": "right_hip_pitch_link",
            "r_knee": "right_knee_link",
            "r_ankle": "right_ankle_roll_link",
        }
        s = self.state
        pelv = np.asarray(s["pelvis_pos"], dtype=np.float64)
        fwd, right = self._robot_axes_xy()
        left = -right

        def to_body_yaw_aligned(wpos: np.ndarray) -> np.ndarray:
            d = wpos - pelv
            return np.array(
                [float(np.dot(d[:2], fwd[:2])), float(np.dot(d[:2], left[:2])), float(wpos[2])],
                dtype=np.float64,
            )

        pts: dict[str, np.ndarray] = {}
        for k, bname in body_map.items():
            bid = self.env.model.body(bname).id
            pts[k] = to_body_yaw_aligned(self.env.data.xpos[bid].copy())

        torso_bid = self.env.model.body("torso_link").id
        torso_wrot = self.env.data.xmat[torso_bid].reshape(3, 3)
        head_w = self.env.data.xpos[torso_bid] + torso_wrot @ np.array([0.03, 0.0, 0.36])
        cam_w = self.env.data.xpos[torso_bid] + torso_wrot @ np.array([0.08, 0.0, 0.41])
        pts["head"] = to_body_yaw_aligned(head_w)
        pts["d435i"] = to_body_yaw_aligned(cam_w)

        torso_fwd_w = torso_wrot[:, 0]
        torso_up_w = torso_wrot[:, 2]
        torso_pitch_deg = math.degrees(math.asin(float(np.clip(-torso_fwd_w[2], -1.0, 1.0))))
        torso_roll_deg = math.degrees(math.atan2(float(np.dot(torso_up_w[:2], right[:2])), float(torso_up_w[2])))
        tilt_deg = math.degrees(math.acos(float(np.clip(torso_up_w[2], -1.0, 1.0))))

        l_rel = pts["l_wrist"] - pts["pelvis"]
        r_rel = pts["r_wrist"] - pts["pelvis"]

        wrapped = set(task.get("wrapped", []))
        preset_closure = {
            "open": [4, 4, 4, 4, 4],
            "half": [45, 45, 48, 48, 45],
            "grasp": [78, 86, 95, 95, 92],
        }

        def sim_hand(side: str, preset: str) -> dict[str, Any]:
            is_wrap = side in wrapped
            if is_wrap:
                code, lbl, cf, normals = "grasped", "已包住目标 (仿真接触)", 4, [180, 210, 220, 190, 90]
            elif preset == "grasp":
                code, lbl, cf, normals = "empty_grasp", "疑似抓空 (无接触)", 0, [0, 0, 0, 0, 0]
            elif preset == "half":
                code, lbl, cf, normals = "half", "预弯", 0, [0, 0, 0, 0, 0]
            else:
                code, lbl, cf, normals = "open", "张开", 0, [0, 0, 0, 0, 0]
            return {
                "enabled": True,
                "tactile_enabled": True,
                "preset": preset,
                "finger_closure_5": list(preset_closure.get(preset, [0, 0, 0, 0, 0])),
                "touch_normals_5": normals,
                "contact_fingers": cf,
                "status_code": code,
                "status_label": lbl,
            }

        receipt_level = "warn" if self.last_action_warning else "ok"
        receipt_text = (
            f"{self.last_action_label} · {self.last_action_warning}"
            if self.last_action_warning
            else f"{self.last_action_label} · {task.get('stage_text', '')}"
        )
        return {
            "skeleton": {
                "joints": {k: [round(float(v), 3) for v in arr] for k, arr in pts.items()},
                "pelvis_z_fk_cm": round(float(pts["pelvis"][2]) * 100.0, 1),
                "torso_pitch_deg": round(torso_pitch_deg, 1),
                "torso_roll_deg": round(torso_roll_deg, 1),
                "d435i_pitch_deg": round(-45.0 - torso_pitch_deg, 1),
            },
            "imu_rpy_deg": [round(torso_roll_deg, 1), round(torso_pitch_deg, 1), 0.0],
            "waist_rpy_deg": [round(torso_roll_deg, 1), round(torso_pitch_deg, 1), 0.0],
            "tilt_deg": round(tilt_deg, 1),
            "pelvis_z_cm": round(float(pelv[2]) * 100.0, 1),
            "hand_rel_actual": {
                "left": [round(float(v), 3) for v in l_rel],
                "right": [round(float(v), 3) for v in r_rel],
            },
            "hand_rel_target": {
                "left": [round(float(v), 3) for v in l_rel],
                "right": [round(float(v), 3) for v in r_rel],
            },
            "clamped_edges": {"left": [], "right": []},
            "workspace_bounds": {
                "x_min": 0.14, "x_max": 0.48, "y_base": 0.15, "y_slope": 0.42, "y_max": 0.32,
                "z_lo": -0.08, "z_hi": 0.24,
            },
            "hands": {
                "hand_type": "brainco_sim",
                "left": sim_hand("left", self.left_gripper_state),
                "right": sim_hand("right", self.right_gripper_state),
            },
            "last_receipt": {"level": receipt_level, "text": receipt_text},
        }

    def get_status_dict(self) -> dict[str, Any]:
        with self._lock:
            s = self.state
            r_palm = self.env.data.xpos[self._r_palm_id].copy()
            l_palm = self.env.data.xpos[self._l_palm_id].copy()
            r_idx = self.env.data.xpos[self._r_idx_id].copy()
            r_thb = self.env.data.xpos[self._r_thb_id].copy()
            # Approximate right-hand grasp pocket center (midpoint between thumb tip, index tip, and palm)
            r_pocket = 0.40 * r_palm + 0.30 * r_idx + 0.30 * r_thb
            l_idx = self.env.data.xpos[self._l_idx_id].copy()
            l_thb = self.env.data.xpos[self._l_thb_id].copy()
            l_pocket = 0.40 * l_palm + 0.30 * l_idx + 0.30 * l_thb

            bottle = s["bottle_pos"]
            plate = s["plate_pos"]
            fwd, right = self._robot_axes_xy()

            def rel_robot_cm(target: np.ndarray, source: np.ndarray) -> dict[str, float]:
                d = target - source
                return {
                    "right_cm": round(float(np.dot(d[:2], right[:2])) * 100.0, 1),
                    "forward_cm": round(float(np.dot(d[:2], fwd[:2])) * 100.0, 1),
                    "up_cm": round(float(d[2]) * 100.0, 1),
                }

            task = self._eval_task()
            return {
                "scene_name": self.scene_name,
                "action_count": self.action_count,
                "sim_time_s": round(float(s["time_s"]), 2),
                "step_profile": self.step_profile,
                "step_cm": int(STEP_SIZE_PROFILES[self.step_profile]["eef_m"] * 100),
                "walk_cm": int(STEP_SIZE_PROFILES[self.step_profile]["walk_xy_m"] * 100),
                "squat_cm": int(STEP_SIZE_PROFILES[self.step_profile]["squat_m"] * 100),
                "pelvis_z_cm": round(float(s["pelvis_pos"][2]) * 100.0, 1),
                "left_gripper": self.left_gripper_state,
                "right_gripper": self.right_gripper_state,
                "last_action": self.last_action_label,
                "warning": self.last_action_warning,
                "proprio": self._build_sim_proprio(task),
                "task": task,
                "telemetry": {
                    "pelvis_xyz": [round(float(x), 3) for x in s["pelvis_pos"]],
                    "right_wrist_xyz": [round(float(x), 3) for x in s["right_wrist_pos"]],
                    "left_wrist_xyz": [round(float(x), 3) for x in s["left_wrist_pos"]],
                    "bottle_xyz": [round(float(x), 3) for x in bottle],
                    "plate_xyz": [round(float(x), 3) for x in plate],
                    "bottle_from_right_pocket": rel_robot_cm(bottle, r_pocket),
                    "plate_from_bottle": rel_robot_cm(plate, bottle),
                    "bottle_from_left_pocket": rel_robot_cm(bottle, l_pocket),
                },
                "history": self.history[-8:],
            }

    def render_jpeg(self, view: str = "head", width: int = 540, height: int = 360, quality: int = 82) -> bytes:
        with self._lock:
            r = self.env._ensure_renderer(width, height)
            if view == "head":
                r.update_scene(self.env.data, camera="koda_front")
            elif view == "chest":
                pelv = self.state["pelvis_pos"]
                cam = mujoco.MjvCamera()
                cam.type = mujoco.mjtCamera.mjCAMERA_FREE
                cam.lookat[:] = (float(pelv[0]) - 0.09, float(pelv[1]) + 0.17, float(pelv[2]) + 0.07)
                cam.distance = 0.82
                cam.azimuth = -75.0
                cam.elevation = -20.0
                r.update_scene(self.env.data, camera=cam)
            else:
                raise ValueError(f"Unknown camera view: {view}")

            # Disable expensive shadow & reflection passes (~3.2x faster OpenGL render)
            r.disable_depth_rendering()
            r.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
            r.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
            rgb = r.render()

            buf = io.BytesIO()
            Image.fromarray(rgb).save(buf, format="JPEG", quality=quality)
            return buf.getvalue()

    def render_depth_jpeg(self, width: int = 540, height: int = 360, quality: int = 85) -> bytes:
        """Render onboard head D435i (koda_front) metric depth map colorized with legend."""
        with self._lock:
            r = self.env._ensure_renderer(width, height)
            r.enable_depth_rendering()
            try:
                r.update_scene(self.env.data, camera="koda_front")
                depth_m = r.render()
            finally:
                r.disable_depth_rendering()

            # Focus colormap on tabletop manipulation range: 0.25m (near/warm) -> 1.15m (far/cool)
            d_min, d_max = 0.25, 1.15
            valid = np.isfinite(depth_m) & (depth_m > 0.05) & (depth_m < 3.0)
            t = np.clip((depth_m - d_min) / (d_max - d_min), 0.0, 1.0)

            # Smooth high-contrast Turbo-like LUT (near=bright red/yellow, mid=green/cyan, far=deep blue)
            # Vectorized piecewise-linear colormap across 6 stops
            stops_x = np.array([0.0, 0.20, 0.42, 0.65, 0.85, 1.0], dtype=np.float32)
            stops_rgb = np.array([
                [239, 68, 68],    # 0.25m very near: red
                [250, 165, 38],   # 0.43m near: orange-amber
                [250, 232, 72],   # 0.63m grasp zone: bright yellow
                [52, 211, 153],   # 0.84m tabletop: emerald/teal
                [56, 130, 246],   # 1.02m far table: blue
                [30, 41, 82],     # >=1.15m background: deep navy
            ], dtype=np.float32)

            rgb = np.zeros((height, width, 3), dtype=np.uint8)
            for ch in range(3):
                rgb[..., ch] = np.interp(t, stops_x, stops_rgb[:, ch]).astype(np.uint8)
            rgb[~valid] = np.array([15, 23, 42], dtype=np.uint8)

            # Draw compact horizontal colorbar legend at bottom-left
            im = Image.fromarray(rgb)
            draw = ImageDraw.Draw(im)
            bar_x0, bar_y0, bar_w, bar_h = 14, height - 30, 210, 10
            draw.rectangle([bar_x0 - 6, bar_y0 - 14, bar_x0 + bar_w + 18, bar_y0 + bar_h + 14], fill=(10, 15, 28))
            for i in range(bar_w):
                u = i / max(1, bar_w - 1)
                c = tuple(int(np.interp(u, stops_x, stops_rgb[:, ch])) for ch in range(3))
                draw.line([(bar_x0 + i, bar_y0), (bar_x0 + i, bar_y0 + bar_h)], fill=c)
            draw.text((bar_x0, bar_y0 - 12), "D435i Depth (m): Near -> Far", fill=(226, 232, 240))
            for frac, lbl in [(0.0, "0.25"), (0.33, "0.55"), (0.67, "0.85"), (1.0, "1.15")]:
                tx = bar_x0 + int(frac * (bar_w - 16))
                draw.text((tx, bar_y0 + bar_h + 2), lbl, fill=(148, 163, 184))

            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=quality)
            return buf.getvalue()

    def render_pose_views_b64(self, force: bool = False) -> dict[str, str]:
        """Render clean studio 3D MuJoCo G1 Front & Side views matching live simulation qpos."""
        if self.pose_renderer is None or self.env is None:
            return {}
        with self._lock:
            q29 = np.asarray(self.state["body_q"], dtype=np.float64)
            pelv_q = np.asarray(self.state["pelvis_quat_wxyz"], dtype=np.float64)
            pelv_z = float(self.state["pelvis_pos"][2])
            l_hand_q = self.env.data.qpos[29:40].copy() if self.env.data.qpos.shape[0] >= 58 else None
            r_hand_q = self.env.data.qpos[47:58].copy() if self.env.data.qpos.shape[0] >= 58 else None
            self.pose_renderer.update_pose(
                q29,
                pelvis_quat_wxyz=pelv_q,
                pelvis_z=pelv_z,
                raw_hand_qpos_left=l_hand_q,
                raw_hand_qpos_right=r_hand_q,
            )
            pair = self.pose_renderer.render_front_and_side(quality=84)
            if pair is None:
                return {}
            f_jpg, s_jpg = pair
            return {
                "pose_front": "data:image/jpeg;base64," + base64.b64encode(f_jpg).decode("ascii"),
                "pose_side": "data:image/jpeg;base64," + base64.b64encode(s_jpg).decode("ascii"),
            }

    def close(self) -> None:
        with self._lock:
            if self.pose_renderer is not None:
                self.pose_renderer.close()
            self.env.close()
