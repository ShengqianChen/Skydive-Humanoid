"""Task 1: Bimanual Unitree H2 + Dual Sharpa Stand Pin / Upright Bolt (竖立螺栓) with GraspQP 22-DoF."""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .base import BaseDexterousTask

if TYPE_CHECKING:
    from ..graspqp_hand import DualSharpaGraspQPCerebellum


class StandPinTask(BaseDexterousTask):
    """Pick up a lying flanged steel bolt with GraspQP 22-DoF, rotate upright, and stand on target coaster."""

    task_id = "stand_pin"
    task_title = "H2 双臂 · 竖立螺栓 (Stand Pin)"
    goal = "操控 Unitree H2 灵巧手（GraspQP）捏起平躺金属螺栓，扶正（深蓝底座朝下），稳立在左侧绿色靶盘内保持 1.5 秒。"
    default_preset = "pinch"

    initial_left_pos = (0.38, +0.20, 0.16)
    initial_right_pos = (0.43, -0.155, 0.110)
    upright_place_rpy_deg = (0.0, -68.0, 0.0)

    TARGET_XY = np.array([0.43, +0.11], dtype=np.float64)
    TARGET_RADIUS = 0.060
    MAX_TILT_DEG = 16.0
    HOLD_REQUIRED_S = 1.5

    def _add_task_objects(self, world_spec: mujoco.MjSpec) -> None:
        rim = world_spec.worldbody.add_geom()
        rim.name = "target_rim"
        rim.type = mujoco.mjtGeom.mjGEOM_CYLINDER
        rim.pos = [float(self.TARGET_XY[0]), float(self.TARGET_XY[1]), 0.0012]
        rim.size = [self.TARGET_RADIUS + 0.004, 0.0012, 0.0]
        rim.material = "mat_dark_alu"
        rim.contype = 0
        rim.conaffinity = 0

        zone = world_spec.worldbody.add_geom()
        zone.name = "target_zone"
        zone.type = mujoco.mjtGeom.mjGEOM_CYLINDER
        zone.pos = [float(self.TARGET_XY[0]), float(self.TARGET_XY[1]), 0.0018]
        zone.size = [self.TARGET_RADIUS, 0.0008, 0.0]
        zone.material = "mat_coaster"
        zone.contype = 0
        zone.conaffinity = 0

        pin = world_spec.worldbody.add_body()
        pin.name = "pin_body"
        pin.pos = [0.43, -0.155, 0.025]
        j = pin.add_freejoint()
        j.name = "pin_freejoint"

        base = pin.add_geom()
        base.name = "pin_base"
        base.type = mujoco.mjtGeom.mjGEOM_BOX
        base.pos = [0.0, 0.0, -0.028]
        base.size = [0.018, 0.018, 0.009]
        base.rgba = [0.15, 0.36, 0.68, 1.0]
        base.mass = 0.036
        base.friction = [1.45, 0.02, 0.015]
        base.solimp = [0.95, 0.99, 0.001, 0.5, 2.0]
        base.solref = [0.012, 1.0]

        collar = pin.add_geom()
        collar.name = "pin_collar"
        collar.type = mujoco.mjtGeom.mjGEOM_CYLINDER
        collar.pos = [0.0, 0.0, -0.016]
        collar.size = [0.013, 0.004, 0.0]
        collar.material = "mat_steel"
        collar.mass = 0.005
        collar.contype = 0
        collar.conaffinity = 0

        shaft = pin.add_geom()
        shaft.name = "pin_shaft"
        shaft.type = mujoco.mjtGeom.mjGEOM_CYLINDER
        shaft.pos = [0.0, 0.0, 0.008]
        shaft.size = [0.012, 0.028, 0.0]
        shaft.material = "mat_knurled"
        shaft.mass = 0.014
        shaft.friction = [1.55, 0.025, 0.015]
        shaft.solimp = [0.95, 0.99, 0.001, 0.5, 2.0]
        shaft.solref = [0.012, 1.0]

        cap = pin.add_geom()
        cap.name = "pin_top_cap"
        cap.type = mujoco.mjtGeom.mjGEOM_CYLINDER
        cap.pos = [0.0, 0.0, 0.033]
        cap.size = [0.0125, 0.005, 0.0]
        cap.rgba = [0.94, 0.44, 0.12, 1.0]
        cap.mass = 0.004
        cap.friction = [1.35, 0.015, 0.005]

    def _resolve_object_geom_ids(self) -> set[int]:
        return {
            self.model.geom("pin_base").id,
            self.model.geom("pin_shaft").id,
            self.model.geom("pin_top_cap").id,
        }

    def register_graspqp_objects(self, dual_graspqp: DualSharpaGraspQPCerebellum) -> None:
        import trimesh as tm

        # Approximate the shaft and cap with a single cylinder in the pin frame.
        b = tm.creation.box(extents=(0.036, 0.036, 0.018))
        b.apply_translation([0.0, 0.0, -0.028])
        s = tm.creation.cylinder(radius=0.0125, height=0.058, sections=28)
        s.apply_translation([0.0, 0.0, 0.009])
        bolt_mesh = tm.util.concatenate([b, s])
        dual_graspqp.register_trimesh("pin_body", bolt_mesh)

    def get_graspqp_objects_world(self) -> dict[str, tuple[np.ndarray, Rotation]]:
        bid = self.model.body("pin_body").id
        pos = self.data.xpos[bid].copy()
        rot = Rotation.from_matrix(self.data.xmat[bid].reshape(3, 3).copy())
        return {"pin_body": (pos, rot)}

    def _reset_task_objects(self, rng: np.random.Generator) -> None:
        jid = self.model.joint("pin_freejoint").id
        qadr = self.model.jnt_qposadr[jid]
        x = 0.43 + float(rng.uniform(-0.014, 0.014))
        y = -0.155 + float(rng.uniform(-0.014, 0.014))
        yaw = float(rng.uniform(-0.18, 0.18))
        rot = Rotation.from_euler("yz", [np.pi / 2.0, yaw])
        q_xyzw = rot.as_quat()
        self.data.qpos[qadr : qadr + 3] = [x, y, 0.020]
        self.data.qpos[qadr + 3 : qadr + 7] = [q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]]

    def _evaluate_task(self, dt: float) -> dict[str, Any]:
        bid = self.model.body("pin_body").id
        pos = self.data.xpos[bid]
        R = self.data.xmat[bid].reshape(3, 3)

        axis_z = R[:, 2]
        tilt_deg = float(np.degrees(np.arccos(float(np.clip(axis_z[2], -1.0, 1.0)))))
        dist_target_mm = float(np.linalg.norm(pos[:2] - self.TARGET_XY) * 1000.0)
        in_zone = dist_target_mm <= self.TARGET_RADIUS * 1000.0
        upright = tilt_deg <= self.MAX_TILT_DEG and 0.028 <= pos[2] <= 0.060
        released = not self.any_hand_touching_object()

        if in_zone and upright and released:
            self.stable_seconds += dt
        elif dt > 0:
            self.stable_seconds = 0.0

        if self.stable_seconds >= self.HOLD_REQUIRED_S:
            self.success = True

        return {
            "in_zone": bool(in_zone),
            "upright": bool(upright),
            "released": bool(released),
            "tilt_deg": round(tilt_deg, 1),
            "dist_target_mm": round(dist_target_mm, 1),
            "hold_progress_s": round(min(self.stable_seconds, self.HOLD_REQUIRED_S), 2),
            "hold_required_s": self.HOLD_REQUIRED_S,
        }
