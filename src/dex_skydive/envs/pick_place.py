"""Task 2: Bimanual Unitree H2 + Dual Sharpa Pick & Place Block (基础抓放) with GraspQP 22-DoF."""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .base import BaseDexterousTask

if TYPE_CHECKING:
    from ..graspqp_hand import DualSharpaGraspQPCerebellum


class PickPlaceTask(BaseDexterousTask):
    """Grasp the machined orange aluminum block with H2's Sharpa hand (GraspQP 22-DoF) and place in tray."""

    task_id = "pick_place"
    task_title = "H2 双臂 · 基础抓放 (Pick & Place)"
    goal = "操控 Unitree H2 右手（或左手）抓起橙色测试块，搬运并稳妥放入左侧实木托盘内，松手保持 1.0 秒。"

    initial_left_pos = (0.38, +0.20, 0.16)
    initial_right_pos = (0.42, -0.165, 0.115)

    TARGET_XY = np.array([0.43, +0.12], dtype=np.float64)
    TARGET_HALF_SIZE = 0.065
    HOLD_REQUIRED_S = 1.0

    def _add_task_objects(self, world_spec: mujoco.MjSpec) -> None:
        tx, ty = float(self.TARGET_XY[0]), float(self.TARGET_XY[1])
        hs = self.TARGET_HALF_SIZE

        pad = world_spec.worldbody.add_geom()
        pad.name = "target_pad"
        pad.type = mujoco.mjtGeom.mjGEOM_BOX
        pad.pos = [tx, ty, 0.0015]
        pad.size = [hs, hs, 0.0015]
        pad.material = "mat_tray_pad"
        pad.friction = [1.3, 0.015, 0.004]

        wall_t = 0.006
        wall_h = 0.007
        walls = [
            ("tray_wall_n", [tx + hs + wall_t, ty, wall_h], [wall_t, hs + 2 * wall_t, wall_h]),
            ("tray_wall_s", [tx - hs - wall_t, ty, wall_h], [wall_t, hs + 2 * wall_t, wall_h]),
            ("tray_wall_e", [tx, ty - hs - wall_t, wall_h], [hs, wall_t, wall_h]),
            ("tray_wall_w", [tx, ty + hs + wall_t, wall_h], [hs, wall_t, wall_h]),
        ]
        for wname, wpos, wsize in walls:
            wg = world_spec.worldbody.add_geom()
            wg.name = wname
            wg.type = mujoco.mjtGeom.mjGEOM_BOX
            wg.pos = wpos
            wg.size = wsize
            wg.material = "mat_tray_wood"
            wg.friction = [0.9, 0.01, 0.002]

        # Machined orange aluminum block (46mm cube) aligned rightward (-Y) so right thumb stays well clear of left tray!
        cube = world_spec.worldbody.add_body()
        cube.name = "cube_body"
        cube.pos = [0.43, -0.155, 0.024]
        j = cube.add_freejoint()
        j.name = "cube_freejoint"

        g = cube.add_geom()
        g.name = "cube_geom"
        g.type = mujoco.mjtGeom.mjGEOM_BOX
        g.size = [0.023, 0.023, 0.023]
        g.material = "mat_cube"
        g.mass = 0.075
        g.friction = [1.45, 0.020, 0.005]
        g.solimp = [0.95, 0.99, 0.001, 0.5, 2.0]
        g.solref = [0.012, 1.0]

    def _resolve_object_geom_ids(self) -> set[int]:
        return {self.model.geom("cube_geom").id}

    def register_graspqp_objects(self, dual_graspqp: DualSharpaGraspQPCerebellum) -> None:
        dual_graspqp.register_box("cube_body", (0.046, 0.046, 0.046))

    def get_graspqp_objects_world(self) -> dict[str, tuple[np.ndarray, Rotation]]:
        bid = self.model.body("cube_body").id
        pos = self.data.xpos[bid].copy()
        rot = Rotation.from_matrix(self.data.xmat[bid].reshape(3, 3).copy())
        return {"cube_body": (pos, rot)}

    def _reset_task_objects(self, rng: np.random.Generator) -> None:
        jid = self.model.joint("cube_freejoint").id
        qadr = self.model.jnt_qposadr[jid]
        x = 0.43 + float(rng.uniform(-0.018, 0.018))
        y = -0.155 + float(rng.uniform(-0.018, 0.018))
        yaw = float(rng.uniform(-0.35, 0.35))
        self.data.qpos[qadr : qadr + 3] = [x, y, 0.0235]
        self.data.qpos[qadr + 3 : qadr + 7] = [np.cos(yaw / 2.0), 0.0, 0.0, np.sin(yaw / 2.0)]

    def _evaluate_task(self, dt: float) -> dict[str, Any]:
        bid = self.model.body("cube_body").id
        pos = self.data.xpos[bid]
        dx = abs(float(pos[0] - self.TARGET_XY[0]))
        dy = abs(float(pos[1] - self.TARGET_XY[1]))
        dist_target_mm = float(np.linalg.norm(pos[:2] - self.TARGET_XY) * 1000.0)
        in_zone = dx <= self.TARGET_HALF_SIZE and dy <= self.TARGET_HALF_SIZE
        on_table = pos[2] <= 0.040
        released = not self.any_hand_touching_object()

        if in_zone and on_table and released:
            self.stable_seconds += dt
        elif dt > 0:
            self.stable_seconds = 0.0

        if self.stable_seconds >= self.HOLD_REQUIRED_S:
            self.success = True

        return {
            "in_zone": bool(in_zone),
            "on_table": bool(on_table),
            "released": bool(released),
            "cube_z_mm": round(float(pos[2] * 1000.0), 1),
            "dist_target_mm": round(dist_target_mm, 1),
            "hold_progress_s": round(min(self.stable_seconds, self.HOLD_REQUIRED_S), 2),
            "hold_required_s": self.HOLD_REQUIRED_S,
        }
