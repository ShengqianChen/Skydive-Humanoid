"""3D MuJoCo Unitree G1 Full-Body Pose Renderer (Front View & Side View).

Renders the real 29-DOF Unitree G1 + 12-DOF BrainCo Revo2 dexterous hand MuJoCo mesh
model on a clean, prop-free studio backdrop from live joint angles (real `rt/lowstate`,
dry-run kinematic preview, or MuJoCo simulation) so Skydive VLM can read the robot's
full-body posture (squat depth, waist lean, arm elevation/extension, hand closure) at a glance.
"""
from __future__ import annotations

import io
import json
import math
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from PIL import Image

from real_hardware.g1_sdk2_bridge import KIT_ROOT, quat_remove_yaw_wxyz

# BrainCo hand joint pairs (proximal, distal, distal_ratio) matching scene.xml equality constraints
_HAND_JOINT_SPEC: dict[str, list[tuple[str, str | None, float, float]]] = {
    # (proximal_joint_name, distal_joint_name, max_prox_rad, distal_scale)
    "left": [
        ("left_thumb_metacarpal_joint", None, 1.45, 0.0),
        ("left_thumb_proximal_joint", "left_thumb_distal_joint", 0.90, 1.0),
        ("left_index_proximal_joint", "left_index_distal_joint", 1.25, 1.155),
        ("left_middle_proximal_joint", "left_middle_distal_joint", 1.25, 1.155),
        ("left_ring_proximal_joint", "left_ring_distal_joint", 1.25, 1.155),
        ("left_pinky_proximal_joint", "left_pinky_distal_joint", 1.25, 1.155),
    ],
    "right": [
        ("right_thumb_metacarpal_joint", None, 1.45, 0.0),
        ("right_thumb_proximal_joint", "right_thumb_distal_joint", 0.90, 1.0),
        ("right_index_proximal_joint", "right_index_distal_joint", 1.25, 1.155),
        ("right_middle_proximal_joint", "right_middle_distal_joint", 1.25, 1.155),
        ("right_ring_proximal_joint", "right_ring_distal_joint", 1.25, 1.155),
        ("right_pinky_proximal_joint", "right_pinky_distal_joint", 1.25, 1.155),
    ],
}


class G1PoseRenderer:
    """Clean studio 3D MuJoCo renderer for Unitree G1 Front & Side full-body proprioception views.

    Must be instantiated and called from the dedicated OpenGL thread (`SimWorker._thread`).
    """

    def __init__(self, kit_root: Path = KIT_ROOT, width: int = 340, height: int = 230) -> None:
        self.kit_root = Path(kit_root).resolve()
        self.width = int(width)
        self.height = int(height)

        cfg = json.loads((self.kit_root / "policy/policy_config.json").read_text(encoding="utf-8"))
        self.init_data = dict(np.load(self.kit_root / "config/initial_state.npz", allow_pickle=False))
        self.model = mujoco.MjModel.from_xml_path(str(self.kit_root / "assets/scene.xml"))
        self.data = mujoco.MjData(self.model)

        self.body_joint_names: list[str] = list(cfg["body_joint_names_mujoco"])
        self.body_qadr = np.array(
            [self.model.jnt_qposadr[self.model.joint(n).id] for n in self.body_joint_names],
            dtype=np.int64,
        )
        self.pelvis_id = self.model.body("pelvis").id
        self.l_ankle_id = self.model.body("left_ankle_roll_link").id
        self.r_ankle_id = self.model.body("right_ankle_roll_link").id

        # Resolve BrainCo hand joint qpos addresses
        self._hand_qadr: dict[str, list[tuple[int, int | None, float, float]]] = {"left": [], "right": []}
        for side, specs in _HAND_JOINT_SPEC.items():
            for p_name, d_name, max_rad, d_scale in specs:
                p_adr = int(self.model.jnt_qposadr[self.model.joint(p_name).id])
                d_adr = int(self.model.jnt_qposadr[self.model.joint(d_name).id]) if d_name else None
                self._hand_qadr[side].append((p_adr, d_adr, max_rad, d_scale))

        # Hide ALL non-robot props (table, bottle, plate, rim, etc.), keeping only G1 + clean studio floor
        self._configure_clean_studio()

        self._renderer: mujoco.Renderer | None = None
        self._gl_failed = False

    def _configure_clean_studio(self) -> None:
        """Hide scene props and set bright studio lighting so silver G1 & black hands have crisp contrast."""
        for gid in range(self.model.ngeom):
            bid = int(self.model.geom_bodyid[gid])
            root_bid = int(self.model.body_rootid[bid])
            gtype = int(self.model.geom_type[gid])
            if root_bid == self.pelvis_id:
                continue
            if gtype == int(mujoco.mjtGeom.mjGEOM_PLANE):
                # Clean sleek dark-slate studio floor
                self.model.geom_rgba[gid] = np.array([0.16, 0.22, 0.32, 1.0], dtype=np.float32)
                continue
            # Move table/bottle/plate/etc. to hidden geom group 5 and alpha=0
            self.model.geom_group[gid] = 5
            self.model.geom_rgba[gid, 3] = 0.0

        # Sculpted 3D studio lighting (avoid blown-out highlights so metallic joints & limbs have crisp 3D depth!)
        self.model.vis.headlight.active = 1
        self.model.vis.headlight.diffuse[:] = [0.50, 0.52, 0.56]
        self.model.vis.headlight.ambient[:] = [0.22, 0.24, 0.28]
        self.model.vis.headlight.specular[:] = [0.32, 0.34, 0.38]
        self.model.vis.rgba.haze[:] = [0.14, 0.19, 0.28, 0.0]

        for lid in range(self.model.nlight):
            self.model.light_diffuse[lid] = np.array([0.48, 0.50, 0.54], dtype=np.float32)
            self.model.light_ambient[lid] = np.array([0.10, 0.12, 0.16], dtype=np.float32)
            self.model.light_specular[lid] = np.array([0.24, 0.26, 0.30], dtype=np.float32)

        # Authentic metallic silver Unitree G1 + crisp slate-graphite BrainCo hands
        try:
            m_id = self.model.material("metal").id
            self.model.mat_rgba[m_id] = np.array([0.74, 0.77, 0.82, 1.0], dtype=np.float32)
        except Exception:
            pass
        try:
            hm_id = self.model.material("hand_metal").id
            self.model.mat_rgba[hm_id] = np.array([0.30, 0.35, 0.44, 1.0], dtype=np.float32)
        except Exception:
            pass

        # Sleek dark-slate studio skybox matching the dark web console with high contrast for both body & hands
        for tid in range(self.model.ntex):
            if int(self.model.tex_type[tid]) == int(mujoco.mjtTexture.mjTEXTURE_SKYBOX):
                adr = int(self.model.tex_adr[tid])
                h = int(self.model.tex_height[tid])
                w = int(self.model.tex_width[tid])
                nc = int(self.model.tex_nchannel[tid]) if hasattr(self.model, "tex_nchannel") else 3
                size = h * w * nc
                if adr + size <= len(self.model.tex_data):
                    buf = self.model.tex_data[adr : adr + size].reshape(h, w, nc)
                    buf[:, :, 0] = 28
                    buf[:, :, 1] = 40
                    buf[:, :, 2] = 60

    def _ensure_renderer(self) -> mujoco.Renderer | None:
        if self._gl_failed:
            return None
        if self._renderer is None:
            try:
                self._renderer = mujoco.Renderer(self.model, height=self.height, width=self.width)
            except Exception as exc:
                print(f"[G1PoseRenderer] Headless OpenGL unavailable, falling back to SVG: {exc}", flush=True)
                self._gl_failed = True
                return None
        return self._renderer

    def _apply_hand_closure(self, side: str, closure_5: list[float] | None) -> None:
        """Apply 5-finger closure percentages [0..100] onto the MuJoCo BrainCo hand joints."""
        if not closure_5 or len(closure_5) < 5:
            vals = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        else:
            c0 = max(0.0, min(1.0, float(closure_5[0]) / 100.0))
            c1 = max(0.0, min(1.0, float(closure_5[1]) / 100.0))
            c2 = max(0.0, min(1.0, float(closure_5[2]) / 100.0))
            c3 = max(0.0, min(1.0, float(closure_5[3]) / 100.0))
            c4 = max(0.0, min(1.0, float(closure_5[4]) / 100.0))
            # Thumb metacarpal opposes slightly even when half-open; thumb proximal closes with c0
            vals = [min(1.0, 0.55 + 0.45 * c0) if c0 > 0.1 else 0.72, c0, c1, c2, c3, c4]

        for (p_adr, d_adr, max_rad, d_scale), frac in zip(self._hand_qadr[side], vals):
            ang = float(frac) * max_rad
            self.data.qpos[p_adr] = ang
            if d_adr is not None:
                self.data.qpos[d_adr] = ang * d_scale

    def update_pose(
        self,
        body_q29: np.ndarray,
        pelvis_quat_wxyz: np.ndarray | None = None,
        pelvis_z: float | None = None,
        left_closure_5: list[float] | None = None,
        right_closure_5: list[float] | None = None,
        raw_hand_qpos_left: np.ndarray | None = None,
        raw_hand_qpos_right: np.ndarray | None = None,
    ) -> None:
        """Set the yaw-aligned full-body + dexterous hand configuration and ground the feet on z=0."""
        q_no_yaw = (
            np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
            if pelvis_quat_wxyz is None
            else quat_remove_yaw_wxyz(pelvis_quat_wxyz)
        )
        self.data.qpos[:] = self.init_data["qpos"]
        self.data.qpos[0:3] = [0.0, 0.0, 0.79 if pelvis_z is None else float(pelvis_z)]
        self.data.qpos[3:7] = q_no_yaw
        self.data.qpos[self.body_qadr] = np.asarray(body_q29, dtype=np.float64)

        if raw_hand_qpos_left is not None and len(raw_hand_qpos_left) == 11:
            self.data.qpos[29:40] = raw_hand_qpos_left
        else:
            self._apply_hand_closure("left", left_closure_5)

        if raw_hand_qpos_right is not None and len(raw_hand_qpos_right) == 11:
            self.data.qpos[47:58] = raw_hand_qpos_right
        else:
            self._apply_hand_closure("right", right_closure_5)

        mujoco.mj_kinematics(self.model, self.data)
        # Shift Z so the lowest ankle rests neatly on the floor plane (ankle height ~ 0.036m)
        min_ankle_z = min(
            float(self.data.xpos[self.l_ankle_id, 2]),
            float(self.data.xpos[self.r_ankle_id, 2]),
        )
        self.data.qpos[2] += 0.036 - min_ankle_z
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        mujoco.mj_camlight(self.model, self.data)

    def render_front_and_side(self, quality: int = 84) -> tuple[bytes, bytes] | None:
        """Render clean Front View and Side View JPEGs of the 3D MuJoCo G1 model."""
        r = self._ensure_renderer()
        if r is None:
            return None

        r.disable_depth_rendering()
        opt = mujoco.MjvOption()
        opt.geomgroup[:] = 0
        opt.geomgroup[0] = 1  # floor plane
        opt.geomgroup[2] = 1  # G1 + BrainCo high-res visual meshes

        # 1. Front View (camera in front at +X looking toward -X -> azimuth=180)
        cam_front = mujoco.MjvCamera()
        cam_front.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam_front.lookat[:] = (0.04, 0.0, 0.62)
        cam_front.distance = 1.88
        cam_front.azimuth = 180.0
        cam_front.elevation = -8.0

        r.update_scene(self.data, camera=cam_front, scene_option=opt)
        r.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
        r.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
        rgb_front = r.render()

        # 2. Side View (camera on robot's right side -> robot faces RIGHT +X!)
        cam_side = mujoco.MjvCamera()
        cam_side.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam_side.lookat[:] = (0.14, 0.0, 0.62)
        cam_side.distance = 1.98
        cam_side.azimuth = 90.0
        cam_side.elevation = -6.0

        r.update_scene(self.data, camera=cam_side, scene_option=opt)
        r.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
        r.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
        rgb_side = r.render()

        def _to_jpg(rgb: np.ndarray) -> bytes:
            buf = io.BytesIO()
            Image.fromarray(rgb).save(buf, format="JPEG", quality=quality)
            return buf.getvalue()

        return _to_jpg(rgb_front), _to_jpg(rgb_side)

    def close(self) -> None:
        if self._renderer is not None:
            try:
                self._renderer.close()
            except Exception:
                pass
            self._renderer = None
