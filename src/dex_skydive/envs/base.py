"""Base Unitree H2 (Dual 7-DoF Arms) + Dual Sharpa Wave (2x22-DoF) MuJoCo laboratory environment.

Powered by open-source ETH RSL ``leggedrobotics/graspqp`` on BOTH Left and Right Sharpa Wave 22-DoF hands!
"""
from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any, Literal

import mujoco
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from ..action_spec import (
    ACTION_SPEC_VERSION,
    BIMANUAL_NARROW_ALIASES,
    BIMANUAL_WIDEN_ALIASES,
    GRASP_ACTION_ALIASES,
    HOLD_ACTION_ALIASES,
    RELEASE_ACTION_ALIASES,
    ROTATION_KEY_SPECS,
    TRANSLATION_KEY_SPECS,
    UNDO_ACTION_ALIASES,
    UPRIGHT_ACTION_ALIASES,
    build_skydive_prompt,
    parse_bimanual_delta_payload,
    resolve_preset_name,
    validate_seed,
)
from ..core.cerebellum import SharpaCerebellum
from ..core.controller import (
    FINGER_ORDER,
    HAND_PRESETS,
    MANUAL_HAND_ACTIONS,
    H2DualSharpaController,
)
from ..depth_vis import colorize_depth_m, compose_rgbd_sheet, encode_depth_png16, encode_rgb_jpeg
from ..rgbd_perception import DepthCameraObservation
from ..robot import ARM_REST_Q, DEPTH_RANGE_M, EGO_CAM_EYE_W, EGO_CAM_TARGET_W, SIDES
from .h2_builder import build_h2_dual_sharpa_mjcf
from .textures import ensure_scene_textures


def _ego_cam_xyaxes() -> str:
    fwd = np.asarray(EGO_CAM_TARGET_W, dtype=np.float64) - np.asarray(EGO_CAM_EYE_W, dtype=np.float64)
    fwd = fwd / max(float(np.linalg.norm(fwd)), 1e-8)
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0], dtype=np.float64))
    right = right / max(float(np.linalg.norm(right)), 1e-8)
    up = np.cross(right, fwd)
    up = up / max(float(np.linalg.norm(up)), 1e-8)
    return " ".join(f"{float(v):.6f}" for v in np.concatenate([right, up]))


def _build_world_xml(tex: dict[str, Path]) -> str:
    ego_pos = " ".join(f"{float(v):.4f}" for v in EGO_CAM_EYE_W)
    ego_xy = _ego_cam_xyaxes()
    return f"""
<mujoco model="h2_dual_sharpa_lab">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" integrator="implicitfast" impratio="10" cone="elliptic" noslip_iterations="4"/>
  <size nconmax="600" njmax="1600"/>

  <visual>
    <global offwidth="640" offheight="480" azimuth="140" elevation="-24"/>
    <headlight diffuse="0.30 0.30 0.32" ambient="0.22 0.22 0.24" specular="0.12 0.12 0.12"/>
    <rgba haze="0.14 0.16 0.20 1"/>
    <quality shadowsize="1024" offsamples="0"/>
    <map znear="0.003" zfar="14"/>
  </visual>

  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.84 0.87 0.91" rgb2="0.64 0.68 0.74" width="256" height="256"/>

    <texture name="tex_wood" type="2d" file="{tex['wood_table']}"/>
    <texture name="tex_esd" type="2d" file="{tex['esd_mat']}"/>
    <texture name="tex_coaster" type="2d" file="{tex['target_coaster']}"/>
    <texture name="tex_metal" type="2d" file="{tex['knurled_metal']}"/>
    <texture name="tex_cube" type="2d" file="{tex['cube_block']}"/>
    <texture name="tex_wall" type="2d" file="{tex['lab_wall']}"/>

    <material name="mat_wood" texture="tex_wood" texrepeat="2 2" specular="0.18" shininess="0.25" reflectance="0.04"/>
    <material name="mat_esd" texture="tex_esd" texrepeat="1 1" specular="0.08" shininess="0.12" reflectance="0.02"/>
    <material name="mat_coaster" texture="tex_coaster" texrepeat="1 1" specular="0.12" shininess="0.2"/>
    <material name="mat_knurled" texture="tex_metal" texrepeat="2 2" specular="0.65" shininess="0.75" reflectance="0.12"/>
    <material name="mat_cube" texture="tex_cube" texrepeat="1 1" specular="0.32" shininess="0.40"/>
    <material name="mat_wall" texture="tex_wall" texrepeat="3 2" specular="0.05" shininess="0.1"/>

    <material name="mat_alu" rgba="0.64 0.67 0.71 1" specular="0.6" shininess="0.7" reflectance="0.15"/>
    <material name="mat_dark_alu" rgba="0.16 0.18 0.22 1" specular="0.45" shininess="0.55" reflectance="0.08"/>
    <material name="mat_steel" rgba="0.76 0.79 0.83 1" specular="0.75" shininess="0.85" reflectance="0.2"/>
    <material name="mat_tray_wood" rgba="0.72 0.56 0.39 1" specular="0.15" shininess="0.2"/>
    <material name="mat_tray_pad" rgba="0.16 0.38 0.26 1" specular="0.06" shininess="0.1"/>
    <material name="mat_floor" rgba="0.34 0.36 0.40 1" specular="0.08" shininess="0.1"/>
  </asset>

  <worldbody>
    <!-- Studio 3-point laboratory lighting -->
    <light name="key_light" pos="0.95 -0.75 2.00" dir="-0.32 0.30 -0.90" diffuse="0.65 0.63 0.60" specular="0.30 0.29 0.28" castshadow="true"/>
    <light name="fill_light" pos="0.20 1.15 1.55" dir="0.18 -0.58 -0.78" diffuse="0.30 0.32 0.36" specular="0.10 0.10 0.12" castshadow="false"/>
    <light name="rim_light" pos="-0.80 0.00 1.70" dir="0.55 0.00 -0.82" diffuse="0.24 0.25 0.28" specular="0.20 0.20 0.22" castshadow="false"/>

    <!-- Lab room floor (z = -0.99m, H2 feet stand directly on floor!) & architectural walls -->
    <geom name="lab_floor" type="plane" pos="0.45 0 -0.99" size="5 5 0.1" material="mat_floor" contype="0" conaffinity="0"/>
    <geom name="lab_wall_back" type="box" pos="1.55 0 0.25" size="0.03 2.6 1.4" material="mat_wall" contype="0" conaffinity="0"/>
    <geom name="lab_wall_left" type="box" pos="0.45 1.55 0.25" size="2.2 0.03 1.4" material="mat_wall" contype="0" conaffinity="0"/>

    <!-- Solid oak standing workbench (front edge at x = 0.16m clear of H2 thighs; top surface at z = 0.000m!) -->
    <geom name="workbench_wood" type="box" pos="0.56 0 -0.024" size="0.40 0.56 0.020"
          material="mat_wood" friction="1.0 0.01 0.002"/>
    <geom name="bench_rail_front" type="box" pos="0.16 0 -0.034" size="0.012 0.56 0.030" material="mat_dark_alu" contype="0" conaffinity="0"/>
    <geom name="bench_rail_back" type="box" pos="0.96 0 -0.034" size="0.012 0.56 0.030" material="mat_dark_alu" contype="0" conaffinity="0"/>
    <geom name="bench_rail_left" type="box" pos="0.56 0.56 -0.034" size="0.40 0.012 0.030" material="mat_dark_alu" contype="0" conaffinity="0"/>
    <geom name="bench_rail_right" type="box" pos="0.56 -0.56 -0.034" size="0.40 0.012 0.030" material="mat_dark_alu" contype="0" conaffinity="0"/>
    <geom name="bench_leg_1" type="box" pos="0.90 0.50 -0.515" size="0.028 0.028 0.475" material="mat_dark_alu" contype="0" conaffinity="0"/>
    <geom name="bench_leg_2" type="box" pos="0.90 -0.50 -0.515" size="0.028 0.028 0.475" material="mat_dark_alu" contype="0" conaffinity="0"/>
    <geom name="bench_leg_3" type="box" pos="0.22 0.50 -0.515" size="0.028 0.028 0.475" material="mat_dark_alu" contype="0" conaffinity="0"/>
    <geom name="bench_leg_4" type="box" pos="0.22 -0.50 -0.515" size="0.028 0.028 0.475" material="mat_dark_alu" contype="0" conaffinity="0"/>

    <!-- Dark slate ESD precision engineering mat (top surface exactly at z = 0.000m!) -->
    <geom name="table_top" type="box" pos="0.50 0 -0.002" size="0.31 0.36 0.002"
          material="mat_esd" friction="1.15 0.012 0.005" solimp="0.95 0.99 0.001" solref="0.014 1"/>

    <!-- Mount site for Unitree H2 pelvis (standing upright directly behind workbench) -->
    <site name="h2_mount" pos="0.0 0.0 0.01" size="0.005" rgba="0 0 0 0" group="4"/>

    <!-- Onboard Unitree H2 egocentric head RGB-D camera looking down-forward across workbench (+X=W Up, +Y=A Left) -->
    <camera name="cam_ego" pos="{ego_pos}" xyaxes="{ego_xy}" fovy="58"/>
  </worldbody>
</mujoco>
"""


class BaseDexterousTask:
    """Shared MuJoCo simulation for Unitree H2 + Dual Sharpa Wave 22-DoF + GPU GraspQP cerebellum."""

    task_id: str = "base"
    task_title: str = "Base Task"
    goal: str = ""
    default_preset: str = "power"
    default_curl: float = 0.05
    default_active_side: Literal["left", "right"] = "right"

    # Natural bimanual ready poses hovering comfortably over the workbench
    initial_left_pos: tuple[float, float, float] = (0.41, +0.165, 0.115)
    initial_right_pos: tuple[float, float, float] = (0.41, -0.165, 0.115)
    initial_grasp_rpy_deg: tuple[float, float, float] = (0.0, 22.0, 0.0)
    upright_place_rpy_deg: tuple[float, float, float] = (0.0, 22.0, 0.0)

    control_dt: float = 0.02
    substeps_per_control: int = 10
    motion_control_steps: int = 6
    settle_control_steps: int = 4

    def __init__(self, seed: int = 0, render_width: int = 560, render_height: int = 420) -> None:
        valid_seed, _ = validate_seed(seed)
        self.seed = valid_seed
        self.render_width = int(render_width)
        self.render_height = int(render_height)

        self.model = self._build_model()
        self.data = mujoco.MjData(self.model)
        self.controller = H2DualSharpaController(self.model, self.data, prefix="h2/")

        self.table_geom_id = self.model.geom("table_top").id
        self.table_geom_ids = self._resolve_table_geom_ids()
        self.robot_geom_ids = self._resolve_robot_geom_ids()
        self.object_geom_ids = self._resolve_object_geom_ids()
        self.finger_geom_ids = self._resolve_finger_geom_ids()

        # Real open-source ETH RSL GraspQP Dual-Hand 22-DoF Cerebellum!
        self.cerebellum = SharpaCerebellum(self, device="cuda:0")

        self._renderer: mujoco.Renderer | None = None
        self._vis_opt = mujoco.MjvOption()
        mujoco.mjv_defaultOption(self._vis_opt)
        self._vis_opt.geomgroup[3] = 0
        self._vis_opt.geomgroup[4] = 0

        self._interp_steps_left = 0
        self._interp_arm_start = {s: self.controller.arm_target_q[s].copy() for s in SIDES}
        self._interp_hand_start = {s: self.controller.hand_target_q[s].copy() for s in SIDES}

        self.history: deque[dict[str, Any]] = deque(maxlen=30)
        self.step_count = 0
        self.sim_time = 0.0
        self.success = False
        self.stable_seconds = 0.0
        self.last_command_ok = True
        self.last_message = "Unitree H2 + 双臂 Sharpa 22-DoF (GraspQP) 已就绪"
        self.action_log: list[dict[str, Any]] = []

        self.reset(seed=self.seed)

    def _add_task_objects(self, world_spec: mujoco.MjSpec) -> None:
        raise NotImplementedError

    def _resolve_object_geom_ids(self) -> set[int]:
        raise NotImplementedError

    def _reset_task_objects(self, rng: np.random.Generator) -> None:
        raise NotImplementedError

    def _evaluate_task(self, dt: float) -> dict[str, Any]:
        raise NotImplementedError

    def get_grader_state(self) -> dict[str, Any]:
        """Server-only benchmark grader diagnostics (override in concrete tasks)."""
        return {**self._evaluate_task(0.0), "success": bool(self.success)}

    def export_trace(self, include_grader: bool = False) -> dict[str, Any]:
        """Export replayable episode trace; omit privileged grader diagnostics by default."""
        out: dict[str, Any] = {
            "engine": "mujoco",
            "action_spec_version": ACTION_SPEC_VERSION,
            "task_id": self.task_id,
            "task_title": self.task_title,
            "seed": self.seed,
            "success": bool(self.success),
            "sim_time": round(self.sim_time, 3),
            "step_count": self.step_count,
            "state": self.state(),
            "action_log": list(self.action_log),
        }
        if include_grader:
            out["grader"] = self.get_grader_state()
        return out

    def export_grader_trace(self) -> dict[str, Any]:
        """Server-side benchmark trace including grader ground-truth diagnostics."""
        return self.export_trace(include_grader=True)

    def _build_model(self) -> mujoco.MjModel:
        h2_xml = build_h2_dual_sharpa_mjcf(force=False)
        textures = ensure_scene_textures()
        world_spec = mujoco.MjSpec.from_string(_build_world_xml(textures))
        h2_spec = mujoco.MjSpec.from_file(str(h2_xml))
        world_spec.attach(h2_spec, prefix="h2/", site=world_spec.site("h2_mount"))
        self._add_task_objects(world_spec)

        world_spec.visual.global_.offwidth = max(640, self.render_width)
        world_spec.visual.global_.offheight = max(480, self.render_height)
        return world_spec.compile()

    def _resolve_table_geom_ids(self) -> set[int]:
        table_names = {
            "table_top", "workbench_wood", "target_pad", "target_zone", "target_rim",
            "tray_wall_n", "tray_wall_s", "tray_wall_e", "tray_wall_w",
        }
        out: set[int] = set()
        for gid in range(self.model.ngeom):
            gname = self.model.geom(gid).name
            if gname in table_names:
                out.add(gid)
        out.add(self.table_geom_id)
        return out

    def _resolve_robot_geom_ids(self) -> set[int]:
        out: set[int] = set()
        p = self.controller.prefix
        for gid in range(self.model.ngeom):
            bname = self.model.body(self.model.geom_bodyid[gid]).name
            if bname.startswith(p):
                out.add(gid)
        return out

    def _resolve_finger_geom_ids(self) -> dict[str, dict[str, set[int]]]:
        result: dict[str, dict[str, set[int]]] = {s: {k: set() for k in FINGER_ORDER} for s in SIDES}
        for s in SIDES:
            bmap = {
                "TH": (f"h2/{s}_thumb_DP", f"h2/{s}_thumb_PP", f"h2/{s}_thumb_MC"),
                "FF": (f"h2/{s}_index_DP", f"h2/{s}_index_MP", f"h2/{s}_index_PP"),
                "MF": (f"h2/{s}_middle_DP", f"h2/{s}_middle_MP", f"h2/{s}_middle_PP"),
                "RF": (f"h2/{s}_ring_DP", f"h2/{s}_ring_MP", f"h2/{s}_ring_PP"),
                "LF": (f"h2/{s}_pinky_DP", f"h2/{s}_pinky_MP", f"h2/{s}_pinky_PP"),
            }
            for gid in range(self.model.ngeom):
                bname = self.model.body(self.model.geom_bodyid[gid]).name
                for fcode, bnames in bmap.items():
                    if bname in bnames:
                        result[s][fcode].add(gid)
        return result

    def _step_raw_physics(self, control_steps: int = 1, evaluate: bool = True, run_reflex: bool = True) -> None:
        for _ in range(max(1, control_steps)):
            if run_reflex:
                # Keep opposite holding hand's Slip-Guard & drop-detection running continuously during grasp/release!
                self.cerebellum.tick_reflex()
                self.controller.write_all_ctrl()
            for _ in range(self.substeps_per_control):
                mujoco.mj_step(self.model, self.data)
            self.sim_time += self.control_dt
            if evaluate:
                self._evaluate_task(self.control_dt)

    def reset(self, seed: int | None = None) -> dict[str, Any]:
        # Validate seed & construct RNG atomically BEFORE mutating self.seed or mj_resetData().
        next_seed, rng = validate_seed(self.seed if seed is None else seed)
        self.seed = next_seed
        mujoco.mj_resetData(self.model, self.data)

        # Initialize BOTH Unitree H2 7-DoF arms to natural hovering bimanual tabletop poses!
        for s in SIDES:
            self.data.qpos[self.controller.arm_qadr[s]] = ARM_REST_Q[s]
            self.data.qpos[self.controller.hand_qadr[s]] = HAND_PRESETS[self.default_preset]["open"]
        mujoco.mj_forward(self.model, self.data)

        # Read natural palm-down orientation at q=0 as reference and solve crisp IK to ready positions
        for s, gpos in (("left", self.initial_left_pos), ("right", self.initial_right_pos)):
            r0 = Rotation.from_matrix(self.data.site_xmat[self.controller.site_ids[s]].reshape(3, 3).copy())
            q_arm, _, _ = self.controller.solve_arm_ik(s, np.array(gpos, dtype=np.float64), r0, seed_q=ARM_REST_Q[s], iters=70)
            self.data.qpos[self.controller.arm_qadr[s]] = q_arm
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

        self._reset_task_objects(rng)
        mujoco.mj_forward(self.model, self.data)

        self.controller.reset_state(
            left_preset=self.default_preset,
            right_preset=self.default_preset,
            left_curl=self.default_curl,
            right_curl=self.default_curl,
            active_side=self.default_active_side,
        )
        self.cerebellum.reset()
        for s in SIDES:
            self.data.qpos[self.controller.hand_qadr[s]] = self.controller.hand_target_q[s]
        self.controller.write_all_ctrl()
        mujoco.mj_forward(self.model, self.data)

        self._step_raw_physics(10, evaluate=False, run_reflex=False)
        self.controller.sync_from_measured()
        self._interp_steps_left = 0
        self.history.clear()
        self.step_count = 0
        self.sim_time = 0.0
        self.success = False
        self.stable_seconds = 0.0
        self.last_command_ok = True
        self.last_message = f"Unitree H2 + 双臂 Sharpa 场景已重置 (seed={self.seed})"
        self.action_log.clear()
        self.action_log.append({
            "step": 0,
            "t": 0.0,
            "action": "reset",
            "task_id": self.task_id,
            "seed": self.seed,
            "payload": {
                "task_id": self.task_id,
                "seed": self.seed,
                "gear": self.controller.gear,
                "frame_mode": "tool" if self.controller.local_frame else "world",
                "selected_finger": self.controller.selected_finger,
                "control_mode": self.controller.control_mode,
                "active_side": self.controller.active_side,
            },
            "control_mode": self.controller.control_mode,
            "side": self.controller.active_side,
            "gear": self.controller.gear,
            "local_frame": self.controller.local_frame,
            "message": self.last_message,
        })
        return self.state()

    def _save_snapshot(self) -> None:
        self.history.append(
            {
                "qpos": self.data.qpos.copy(),
                "qvel": self.data.qvel.copy(),
                "ctrl": self.data.ctrl.copy(),
                "sim_time": self.sim_time,
                "step_count": self.step_count,
                "stable_seconds": self.stable_seconds,
                "success": self.success,
                "controller": self.controller.snapshot(),
                "cerebellum": self.cerebellum.snapshot(),
            }
        )

    def undo(self) -> dict[str, Any]:
        if not self.history:
            self.last_message = "无更早可撤销步骤"
            return self.state()
        snap = self.history.pop()
        self.data.qpos[:] = snap["qpos"]
        self.data.qvel[:] = snap["qvel"]
        self.data.ctrl[:] = snap["ctrl"]
        self.sim_time = snap["sim_time"]
        self.step_count = snap["step_count"]
        self.stable_seconds = snap["stable_seconds"]
        self.success = snap["success"]
        self.controller.restore(snap["controller"])
        self.cerebellum.restore(snap["cerebellum"])
        self._interp_steps_left = 0
        mujoco.mj_forward(self.model, self.data)
        self.last_message = "已撤销上一步 (Undo)"
        return self.state()

    def hold(self) -> dict[str, Any]:
        self._interp_steps_left = 0
        self.controller.sync_from_measured()
        self.last_message = "已保持双臂当前姿态 (Hold)"
        return self.state()

    def _record_action(self, canonical_action: str, raw_action: str, payload: dict[str, Any] | None, msg: str) -> None:
        self.action_log.append({
            "step": self.step_count,
            "t": round(self.sim_time, 3),
            "action": canonical_action,
            "raw_action": raw_action,
            "payload": dict(payload or {}),
            "control_mode": self.controller.control_mode,
            "side": self.controller.active_side,
            "gear": self.controller.gear,
            "local_frame": self.controller.local_frame,
            "message": msg,
        })

    def _is_recognized_motion_action(self, act: str, payload: dict[str, Any]) -> bool:
        if act in (
            GRASP_ACTION_ALIASES
            | RELEASE_ACTION_ALIASES
            | UPRIGHT_ACTION_ALIASES
            | BIMANUAL_NARROW_ALIASES
            | BIMANUAL_WIDEN_ALIASES
            | {"bimanual_delta", "z", "loosen", "x", "tighten", "f", "g", "r", "t"}
        ):
            return True
        if act in TRANSLATION_KEY_SPECS or act in ROTATION_KEY_SPECS:
            return True
        raw_preset = str(payload.get("preset", "")) if act == "preset" else act
        return resolve_preset_name(raw_preset) is not None

    def apply_command(self, action: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        act = "space" if action == " " else action.strip().lower()
        pay = payload if isinstance(payload, dict) else {}
        self.last_command_ok = True

        if act in HOLD_ACTION_ALIASES:
            st = self.hold()
            self._record_action("esc", action, pay, self.last_message)
            return st
        if act in UNDO_ACTION_ALIASES:
            st = self.undo()
            self._record_action("p", action, pay, self.last_message)
            return st

        # Handle zero-motion control switches BEFORE touching undo history or step_count.
        setting_res = self.controller._apply_mode_or_setting(act, pay)
        if setting_res is not None:
            msg, _ = setting_res
            self.last_message = msg
            if msg.startswith(("参数无效", "未知")):
                self.last_command_ok = False
                return self.state()
            self._record_action(act, action, pay, msg)
            return self.state()

        # Validate command & payload BEFORE saving undo snapshot so history is never evicted/shrunk on errors.
        if not self._is_recognized_motion_action(act, pay):
            self.last_command_ok = False
            self.last_message = f"未知动作：{action}"
            return self.state()

        if act == "bimanual_delta":
            try:
                parse_bimanual_delta_payload(pay)
            except ValueError as exc:
                self.last_command_ok = False
                self.last_message = f"参数无效：{exc}"
                return self.state()

        self._save_snapshot()
        self.step_count += 1
        canonical_act = act
        if act in GRASP_ACTION_ALIASES:
            canonical_act = "space"
            msg = self.cerebellum.smart_grasp()
        elif act in RELEASE_ACTION_ALIASES:
            canonical_act = "c"
            msg = self.cerebellum.soft_place()
        elif act in UPRIGHT_ACTION_ALIASES:
            canonical_act = "v"
            msg = self.cerebellum.align_upright()
        else:
            msg, needs_motion = self.controller.apply_action(act, pay)
            if needs_motion:
                if act in MANUAL_HAND_ACTIONS:
                    for sd in self.controller.active_sides():
                        self.cerebellum.release_guard(sd)
                self._interp_arm_start = {s: self.data.ctrl[self.controller.arm_aids[s]].copy() for s in SIDES}
                self._interp_hand_start = {s: self.data.ctrl[self.controller.hand_aids[s]].copy() for s in SIDES}
                self._interp_steps_left = self.motion_control_steps
                self.advance(steps=self.motion_control_steps + self.settle_control_steps)
            else:
                self.history.pop()
                self.step_count -= 1
                self.last_command_ok = False
                self.last_message = msg
                return self.state()

        self.last_message = msg
        self._record_action(canonical_act, action, pay, msg)
        return self.state()

    def advance(self, steps: int = 1) -> None:
        for _ in range(max(1, steps)):
            self.cerebellum.tick_reflex()

            if self._interp_steps_left > 0:
                self._interp_steps_left -= 1
                alpha = 1.0 - (self._interp_steps_left / float(self.motion_control_steps))
                s_curve = alpha * alpha * (3.0 - 2.0 * alpha)
                arm_ov = {}
                hand_ov = {}
                for sd in SIDES:
                    arm_ov[sd] = (1.0 - s_curve) * self._interp_arm_start[sd] + s_curve * self.controller.arm_target_q[sd]
                    if self.cerebellum.slip_guard_active[sd]:
                        hand_ov[sd] = self.controller.hand_target_q[sd]
                    else:
                        hand_ov[sd] = (1.0 - s_curve) * self._interp_hand_start[sd] + s_curve * self.controller.hand_target_q[sd]
                self.controller.write_all_ctrl(arm_ov, hand_ov)
            else:
                self.controller.write_all_ctrl()

            for _ in range(self.substeps_per_control):
                mujoco.mj_step(self.model, self.data)
            self.sim_time += self.control_dt
            self._evaluate_task(self.control_dt)

    def sense_contacts(self, side: str | None = None) -> dict[str, str]:
        """Return tactile fingertip contact status (zero privilege: any non-table, non-robot contact -> 'object')."""
        s = side or self.controller.active_side
        status = {f: "none" for f in FINGER_ORDER}
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            for fcode in FINGER_ORDER:
                fgeoms = self.finger_geom_ids[s][fcode]
                other = g2 if g1 in fgeoms else (g1 if g2 in fgeoms else None)
                if other is None or other in self.robot_geom_ids:
                    continue
                if other in self.table_geom_ids:
                    if status[fcode] != "object":
                        status[fcode] = "table"
                else:
                    status[fcode] = "object"
        return status

    def any_hand_touching_object(self) -> bool:
        """Benchmark grader check: whether any finger is contacting a task object."""
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            for s in SIDES:
                for fgeoms in self.finger_geom_ids[s].values():
                    other = g2 if g1 in fgeoms else (g1 if g2 in fgeoms else None)
                    if other is not None and other in self.object_geom_ids:
                        return True
        return False

    def get_depth_observations(self) -> list[DepthCameraObservation]:
        """Capture calibrated onboard RGB-D depth maps (ego + left/right wrist) for zero-privilege GraspQP."""
        cams: list[DepthCameraObservation] = []
        valid_cams = []
        for name, cam_name in self._make_cameras().items():
            cid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
            if cid >= 0:
                valid_cams.append((name, cam_name, int(cid)))
        if not valid_cams:
            return cams

        renderer = self._ensure_renderer()
        gl_to_ros = np.diag([1.0, -1.0, -1.0])
        try:
            renderer.enable_depth_rendering()
            for name, cam_name, cid in valid_cams:
                renderer.update_scene(self.data, camera=cam_name, scene_option=self._vis_opt)
                depth_m = renderer.render().copy().astype(np.float32)
                H, W = depth_m.shape
                fovy = float(self.model.cam_fovy[cid])
                fy = float(H) / (2.0 * np.tan(np.radians(fovy) / 2.0))
                K = np.array([[fy, 0.0, (W - 1) / 2.0], [0.0, fy, (H - 1) / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
                pos_w = self.data.cam_xpos[cid].copy()
                rot_w_ros = self.data.cam_xmat[cid].reshape(3, 3).copy() @ gl_to_ros
                cams.append(
                    DepthCameraObservation(
                        name=name,
                        depth_m=depth_m,
                        K=K,
                        pos_w=pos_w,
                        rot_w_cam=rot_w_ros,
                        near_m=0.025,
                        far_m=2.0,
                    )
                )
        finally:
            renderer.disable_depth_rendering()
        return cams

    def get_robot_self_capsules(self, active_side: str) -> list[tuple[np.ndarray, np.ndarray, float]]:
        """Proprioceptive robot arm/wrist/opposite-hand link capsules (zero simulator object truth)."""
        caps: list[tuple[np.ndarray, np.ndarray, float]] = []
        p = self.controller.prefix

        def _body_pos(bname: str) -> np.ndarray | None:
            bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"{p}{bname}")
            if bid < 0:
                return None
            return self.data.xpos[bid].copy()

        for s in SIDES:
            chain = [
                (f"{s}_shoulder_yaw_link", f"{s}_elbow_link", 0.060),
                (f"{s}_elbow_link", f"{s}_wrist_roll_link", 0.054),
                (f"{s}_wrist_roll_link", f"{s}_wrist_yaw_link", 0.048),
                (f"{s}_wrist_yaw_link", f"{s}_hand_C_MC", 0.040),
            ]
            for a, b, rad in chain:
                pa, pb = _body_pos(a), _body_pos(b)
                if pa is not None and pb is not None:
                    caps.append((pa, pb, rad))
            # Mask opposite hand links completely; active hand is masked precisely by HandModel SDF
            if s != active_side:
                p_palm = _body_pos(f"{s}_hand_C_MC")
                if p_palm is not None:
                    caps.append((p_palm, p_palm, 0.055))
                for fg in ("thumb", "index", "middle", "ring", "pinky"):
                    p_tip = _body_pos(f"{s}_{fg}_DP")
                    if p_tip is not None:
                        caps.append((p_tip, p_tip, 0.022))
                        if p_palm is not None:
                            caps.append((p_palm, p_tip, 0.022))
        return caps

    def _ensure_renderer(self) -> mujoco.Renderer:
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height=self.render_height, width=self.render_width)
        return self._renderer

    def _make_cameras(self) -> dict[str, Any]:
        """Return ONLY the 3 onboard Unitree H2 cameras: 1 Ego Head + 2 Wrist (Left & Right)."""
        return {
            "ego": "cam_ego",
            "left_wrist": "h2/left_wrist_cam",
            "right_wrist": "h2/right_wrist_cam",
        }

    def render_rgbd_fast(self, jpeg_quality: int = 80) -> dict[str, Any]:
        """Render all 3 onboard RGB-D cameras and encode ONLY the 3x2 composite JPEG; keep raw buffers for lazy single-cam requests."""
        renderer = self._ensure_renderer()
        rgb_imgs: dict[str, Image.Image] = {}
        depth_imgs: dict[str, Image.Image] = {}
        depths_m: dict[str, np.ndarray] = {}
        try:
            for name, cam in self._make_cameras().items():
                renderer.disable_depth_rendering()
                renderer.update_scene(self.data, camera=cam, scene_option=self._vis_opt)
                rgb_imgs[name] = Image.fromarray(renderer.render().copy())

                renderer.enable_depth_rendering()
                renderer.update_scene(self.data, camera=cam, scene_option=self._vis_opt)
                depth_m = renderer.render().copy()
                near_m, far_m = DEPTH_RANGE_M[name]
                depth_imgs[name] = Image.fromarray(colorize_depth_m(depth_m, near_m=near_m, far_m=far_m, draw_legend=True))
                depths_m[name] = depth_m
        finally:
            renderer.disable_depth_rendering()
        composite = compose_rgbd_sheet(
            rgb_imgs,
            depth_imgs,
            active_side=self.controller.control_mode,
            quality=jpeg_quality,
        )
        return {
            "composite": composite,
            "rgb_imgs": rgb_imgs,
            "depth_imgs": depth_imgs,
            "depths_m": depths_m,
        }

    def render_rgbd(self, jpeg_quality: int = 82) -> tuple[dict[str, bytes], dict[str, bytes]]:
        """Render pixel-aligned RGB + metric Z-depth (6 single JPEGs + 3x2 sheet + 16-bit mm PNGs)."""
        bundle = self.render_rgbd_fast(jpeg_quality=jpeg_quality)
        frames: dict[str, bytes] = {"rgbd": bundle["composite"]}
        depths_png16: dict[str, bytes] = {}
        for name in bundle["rgb_imgs"]:
            frames[name] = encode_rgb_jpeg(bundle["rgb_imgs"][name], quality=jpeg_quality)
            frames[f"{name}_depth"] = encode_rgb_jpeg(bundle["depth_imgs"][name], quality=jpeg_quality)
            depths_png16[name] = encode_depth_png16(bundle["depths_m"][name])
        return frames, depths_png16

    def render_views(self, jpeg_quality: int = 88) -> dict[str, bytes]:
        frames, _ = self.render_rgbd(jpeg_quality=jpeg_quality)
        return frames

    def state(self) -> dict[str, Any]:
        contacts = self.sense_contacts()
        metrics = self._evaluate_task(0.0)
        ctrl_tel = self.controller.telemetry()
        cb_tel = self.cerebellum.telemetry()
        return {
            "action_spec_version": ACTION_SPEC_VERSION,
            "engine": "MuJoCo 3.5",
            "task_id": self.task_id,
            "task_title": self.task_title,
            "goal": self.goal,
            "seed": self.seed,
            "step_count": self.step_count,
            "sim_time": round(self.sim_time, 2),
            "success": bool(self.success),
            "command_ok": bool(getattr(self, "last_command_ok", True)),
            "undo_depth": len(self.history),
            "last_message": self.last_message,
            # Unified cross-simulator top-level telemetry fields (parity with Isaac Lab 8766)
            "control_mode": ctrl_tel["control_mode"],
            "active_side": ctrl_tel["active_side"],
            "gear": ctrl_tel["gear"],
            "gear_code": ctrl_tel["gear_code"],
            "frame_mode": ctrl_tel["frame_mode"],
            "ik_status": ctrl_tel["ik_status"],
            "grasp_state": cb_tel["grasp_state"],
            "grasp_state_by_side": cb_tel["grasp_state_by_side"],
            "controller": ctrl_tel,
            "cerebellum": cb_tel,
            "contacts": contacts,
            "fingers_on_object": sum(1 for v in contacts.values() if v == "object"),
            "metrics": metrics,
            "recent_log": list(self.action_log)[-4:][::-1],
        }

    def skydive_prompt(self) -> str:
        return build_skydive_prompt(
            engine_label="MuJoCo 3.5",
            peer_engine_hint="Isaac Lab 8766",
            task_title=self.task_title,
            task_goal=self.goal,
            extra_cerebellum_keys="V 扶正手腕",
        )

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
