"""Isaac Lab 2.3 (RTX) Unitree H2 (2x7-DoF Arms) + Dual Sharpa Wave (2x22-DoF Hands) Lab Organizer.

Clean thin orchestrator delegating to modular subsystems:
  - `config.py`: unified action-spec constants, Sharpa presets, math helpers
  - `scene.py`: studio backdrop, H2/drawer/objects, 3x RGB-D cameras & 2x tactile ContactSensors
  - `motion.py`: 14-DoF Bimanual Collision-Avoidance QP-IK, Slip-Guard, zero-privilege GraspQP grasp/release
  - `evaluator.py`: isolated strict causal benchmark grader
"""
from __future__ import annotations

import math
from typing import Any, Callable, Literal, Optional, Sequence

import isaaclab.sim as sim_utils
import numpy as np
import torch
from PIL import Image
from scipy.spatial.transform import Rotation

from ..action_spec import (
    ACTION_SPEC_VERSION,
    BIMANUAL_NARROW_ALIASES,
    BIMANUAL_WIDEN_ALIASES,
    CONTROL_MODE_LABELS,
    GRASP_ACTION_ALIASES,
    HOLD_ACTION_ALIASES,
    RELEASE_ACTION_ALIASES,
    ROTATION_KEY_SPECS,
    TRANSLATION_KEY_SPECS,
    UNDO_ACTION_ALIASES,
    ControlMode,
    build_skydive_prompt,
    parse_bimanual_delta_payload,
    resolve_preset_name,
    validate_seed,
)
from ..graspqp_hand import DualSharpaGraspQPCerebellum
from ..rgbd_perception import DepthCameraObservation
from ..robot import (
    ARM_JOINTS_BY_SIDE,
    ARM_REST_Q,
    DEFAULT_H2_DESC_DIR,
    DEFAULT_H2_USD_ASSET_DIR,
    GRASP_SITE_LOCAL,
    HAND_JOINTS_BY_SIDE,
    SHARPA_JOINT_SUFFIXES,
    SIDES,
)
from .assets_builder import (
    DEFAULT_LEFT_SHARPA_USD,
    DEFAULT_RIGHT_SHARPA_USD,
    ensure_all_assets,
)
from .config import (
    ARM_COLLISION_LINKS,
    DRAWER_POS,
    DROP_CONTACT_LOSS_STEPS,
    FINGER_SUFFIX_MAP,
    GEAR_KEY_TO_CODE,
    HAND_PRESETS_SUFFIX,
    M1_OPEN_THRESHOLD,
    M3_CLOSE_THRESHOLD,
    MODES,
    OBJECT_PRIMITIVES,
    PRESET_KEYS,
    PRESET_LABELS,
    STEP_GEARS,
    WORKSPACE_BOUNDS,
    quat_wxyz_to_rot,
)
from .evaluator import (
    contacting_fingers_for,
    evaluate_lab_milestones,
    get_grader_state,
    get_gt_objects_world,
    object_surface_dists_m,
)
from .motion import (
    move_arms_to_targets,
    sense_tactile_contacts,
    smart_grasp_single,
    solve_bimanual_qp_ik_step_for_env,
    tick_slip_guard,
)
from .motion import (
    smooth_release as run_smooth_release,
)
from .scene import (
    build_hand_contact_sensors,
    build_lab_backdrop,
    build_onboard_cameras,
    capture_depth_observations,
    render_rgbd_bundle,
    spawn_drawer,
    spawn_h2_robot,
    spawn_sorting_objects,
    update_wrist_cameras,
)

__all__ = [
    "FINGER_SUFFIX_MAP",
    "H2DualSharpaLabEnv",
    "HAND_PRESETS_SUFFIX",
    "MODES",
    "OBJECT_PRIMITIVES",
    "PRESET_KEYS",
    "PRESET_LABELS",
    "STEP_GEARS",
]


class H2DualSharpaLabEnv:
    """Self-contained Isaac Sim 5.1 + Isaac Lab 2.3 (RTX) Unitree H2 + Dual Sharpa Lab Organizer."""

    DRAWER_POS = DRAWER_POS
    WORKSPACE_BOUNDS = WORKSPACE_BOUNDS
    M1_OPEN_THRESHOLD = M1_OPEN_THRESHOLD
    M3_CLOSE_THRESHOLD = M3_CLOSE_THRESHOLD
    DROP_CONTACT_LOSS_STEPS = DROP_CONTACT_LOSS_STEPS
    OBJECT_PRIMITIVES = OBJECT_PRIMITIVES

    def __init__(
        self,
        asset_dir: str = DEFAULT_H2_USD_ASSET_DIR,
        h2_desc_dir: str = DEFAULT_H2_DESC_DIR,
        left_sharpa_usd: str = DEFAULT_LEFT_SHARPA_USD,
        right_sharpa_usd: str = DEFAULT_RIGHT_SHARPA_USD,
        mode: str = "standard",
        cam_w: int = 640,
        cam_h: int = 480,
        device: str = "cuda:0",
    ) -> None:
        self.device = device
        self.mode_id = mode if mode in MODES else "standard"
        self.cam_w = int(cam_w)
        self.cam_h = int(cam_h)
        self.dt = 1.0 / 120.0

        self.assets = ensure_all_assets(
            asset_dir,
            h2_desc_dir=h2_desc_dir,
            left_sharpa_usd=left_sharpa_usd,
            right_sharpa_usd=right_sharpa_usd,
        )

        sim_cfg = sim_utils.SimulationCfg(
            dt=self.dt,
            render_interval=1,
            device=self.device,
            gravity=(0.0, 0.0, -9.81),
            physx=sim_utils.PhysxCfg(
                solver_type=1,
                bounce_threshold_velocity=0.15,
                max_position_iteration_count=24,
                max_velocity_iteration_count=4,
            ),
        )
        self.sim = sim_utils.SimulationContext(sim_cfg)

        build_lab_backdrop(self.sim, self.assets)
        self.robot = spawn_h2_robot(self.assets)
        self.drawer = spawn_drawer(self.assets)
        self.objects = spawn_sorting_objects()
        self.cameras, self._cam_poses_ros, self._cam_focals = build_onboard_cameras(self.cam_w, self.cam_h)
        self.hand_contact_sensors = build_hand_contact_sensors()

        self.sim.reset()
        for sensor in self.hand_contact_sensors.values():
            sensor.reset()

        self._resolve_robot_indices()
        self._init_runtime_state()

        self._ready_pos: dict[str, np.ndarray] = {
            "left": np.array([0.355, +0.165, 0.205], dtype=np.float64),
            "right": np.array([0.375, -0.170, 0.205], dtype=np.float64),
        }
        ready_rot_common = Rotation.from_euler("y", 126.0, degrees=True)
        self._ready_rot: dict[str, Rotation] = {"left": ready_rot_common, "right": ready_rot_common}
        self._ready_arm_q = self._calibrate_ready_arm_qs()

        # Zero-privilege RGB-D GraspQP Dual-Hand 22-DoF Cerebellum (NEVER registers scene CAD meshes!)
        self.hand_cerebellum = DualSharpaGraspQPCerebellum(device=self.device, batch_size=12, friction=0.65)
        self.reset(seed=0)
        self.hand_cerebellum.warmup("warmup_cube")

    def _resolve_robot_indices(self) -> None:
        self.arm_idx: dict[str, list[int]] = {}
        self.hand_idx: dict[str, list[int]] = {}
        self.palm_body_idx: dict[str, int] = {}
        self.palm_jac_idx: dict[str, int] = {}
        self.index_tip_body_idx: dict[str, int] = {}
        self.thumb_tip_body_idx: dict[str, int] = {}
        self.all_tip_body_idxs: dict[str, list[int]] = {}
        self.arm_link_body_idxs: dict[str, list[int]] = {}
        self.collision_link_specs: dict[str, list[tuple[str, int, int, float]]] = {}
        self.tactile_sensor_idxs: dict[str, dict[str, list[int]]] = {s: {} for s in SIDES}

        self.q_lo = self.robot.data.soft_joint_pos_limits[0, :, 0].cpu().numpy().astype(np.float64)
        self.q_hi = self.robot.data.soft_joint_pos_limits[0, :, 1].cpu().numpy().astype(np.float64)

        finger_name_map = (("TH", "thumb"), ("FF", "index"), ("MF", "middle"), ("RF", "ring"), ("LF", "pinky"))
        for side in SIDES:
            self.arm_idx[side] = [self.robot.joint_names.index(n) for n in ARM_JOINTS_BY_SIDE[side]]
            self.hand_idx[side] = [self.robot.joint_names.index(n) for n in HAND_JOINTS_BY_SIDE[side]]
            self.palm_body_idx[side] = self.robot.body_names.index(f"{side}_hand_C_MC")
            self.palm_jac_idx[side] = self.palm_body_idx[side] - 1
            self.index_tip_body_idx[side] = self.robot.body_names.index(f"{side}_index_fingertip")
            self.thumb_tip_body_idx[side] = self.robot.body_names.index(f"{side}_thumb_fingertip")
            self.all_tip_body_idxs[side] = [
                self.robot.body_names.index(f"{side}_{bn}")
                for bn in ("thumb_fingertip", "index_fingertip", "middle_fingertip", "ring_fingertip", "pinky_fingertip")
            ]
            self.arm_link_body_idxs[side] = [
                self.robot.body_names.index(bn)
                for bn in (
                    f"{side}_shoulder_yaw_link",
                    f"{side}_elbow_link",
                    f"{side}_wrist_roll_link",
                    f"{side}_wrist_yaw_link",
                    f"{side}_hand_C_MC",
                )
                if bn in self.robot.body_names
            ]
            self.collision_link_specs[side] = [
                (f"{side}_{suf}", self.robot.body_names.index(f"{side}_{suf}"), self.robot.body_names.index(f"{side}_{suf}") - 1, rad)
                for suf, rad in ARM_COLLISION_LINKS
                if f"{side}_{suf}" in self.robot.body_names and self.robot.body_names.index(f"{side}_{suf}") > 0
            ]
            sensor_bnames = list(self.hand_contact_sensors[side].body_names)
            for fcode, fname in finger_name_map:
                self.tactile_sensor_idxs[side][fcode] = [idx for idx, bn in enumerate(sensor_bnames) if f"{side}_{fname}_" in bn]
            for suf in ("index_MCP_FE", "middle_MCP_FE", "ring_MCP_FE", "pinky_MCP_FE"):
                idx = self.hand_idx[side][SHARPA_JOINT_SUFFIXES.index(suf)]
                self.q_lo[idx] = max(self.q_lo[idx], -0.04)

    def _init_runtime_state(self) -> None:
        self.seed = 0
        self.control_mode: ControlMode = "right"
        self.active_side: Literal["left", "right"] = "right"
        self.frame_mode = "world"
        self.gear = "std"
        self.selected_finger = "FF"
        self.preset: dict[str, str] = {"left": "open", "right": "open"}
        self.curl: dict[str, float] = {"left": 0.05, "right": 0.05}
        self.finger_trim: dict[str, dict[str, float]] = {s: {n: 0.0 for n in HAND_JOINTS_BY_SIDE[s]} for s in SIDES}
        self.slip_guard_active: dict[str, bool] = {"left": False, "right": False}
        self.locked_hand_q: dict[str, Optional[np.ndarray]] = {"left": None, "right": None}
        self.solver_ok: dict[str, bool] = {"left": False, "right": False}
        self.contact_ok: dict[str, bool] = {"left": False, "right": False}
        self.holding: dict[str, bool] = {"left": False, "right": False}
        self.held_object: dict[str, Optional[str]] = {"left": None, "right": None}
        self._lost_contact_steps: dict[str, int] = {"left": 0, "right": 0}
        self.grasp_status: dict[str, str] = {"left": "待命 (空手)", "right": "待命 (空手)"}
        self.target_pos: dict[str, np.ndarray] = {"left": np.array([0.38, +0.16, 0.19]), "right": np.array([0.42, -0.12, 0.19])}
        self.target_rot: dict[str, Rotation] = {"left": Rotation.identity(), "right": Rotation.identity()}
        self._ready_arm_q = {s: ARM_REST_Q[s].copy() for s in SIDES}
        self.arm_q_cmd: dict[str, np.ndarray] = {s: ARM_REST_Q[s].copy() for s in SIDES}
        self.hand_q_cmd: dict[str, np.ndarray] = {s: np.zeros(22, dtype=np.float64) for s in SIDES}
        self.last_ik_status: dict[str, Any] = {
            "solver": "bimanual_qp_ik_14dof",
            "active_sides": ["right"],
            "collision_guarded": False,
            "active_constraints": 0,
            "min_arm_arm_mm": 999.0,
            "min_arm_torso_mm": 999.0,
        }
        self.undo_stack: list[dict[str, Any]] = []
        self._last_rgb_imgs: dict[str, Image.Image] = {}
        self._last_depth_imgs: dict[str, Image.Image] = {}
        self._last_depth_m: dict[str, np.ndarray] = {}
        self.last_cmd_moved: bool = True
        self.last_command_ok: bool = True
        self.step_count = 0
        self.sim_time = 0.0
        self.m1_opened = False
        self.m2_latched = False
        self.m2_settle_s = 0.0
        self.m2_sorted = False
        self.m3_closed = False
        self.success = False
        self.used_sides: set[str] = set()
        self.action_log: list[dict[str, Any]] = []
        self.last_message = "Isaac Lab RTX Unitree H2 双臂实验室已就绪！按 [ 左臂 / ] 右臂 / \\ 双臂协同操控。"

    def active_sides(self) -> tuple[str, ...]:
        return SIDES if getattr(self, "control_mode", self.active_side) == "both" else (self.active_side,)

    def _calibrate_ready_arm_qs(self) -> dict[str, np.ndarray]:
        q_init = torch.zeros((1, self.robot.num_joints), dtype=torch.float32, device=self.device)
        for side in SIDES:
            self.arm_q_cmd[side] = ARM_REST_Q[side].copy()
            self.hand_q_cmd[side] = self._compute_hand_targets(side, "open", 0.05)
            q_init[0, self.arm_idx[side]] = torch.as_tensor(self.arm_q_cmd[side], dtype=torch.float32, device=self.device)
            q_init[0, self.hand_idx[side]] = torch.as_tensor(self.hand_q_cmd[side], dtype=torch.float32, device=self.device)
        self.robot.write_joint_state_to_sim(q_init, torch.zeros_like(q_init))
        self.robot.set_joint_position_target(q_init)
        self._apply_targets_and_step(n_steps=10, evaluate=False)

        for _ in range(85):
            q_next, _ = self._solve_bimanual_qp_ik_step(self._ready_pos, self._ready_rot, active_sides=SIDES, damping=0.045)
            done = True
            for side in SIDES:
                self.arm_q_cmd[side] = q_next[side]
                p_now, r_now = self.get_grasp_pose_w(side)
                if float(np.linalg.norm(self._ready_pos[side] - p_now)) > 0.003 or float(np.linalg.norm((self._ready_rot[side] * r_now.inv()).as_rotvec())) > 0.03:
                    done = False
            self._apply_targets_and_step(n_steps=4, evaluate=False)
            if done:
                break
        return {side: self.robot.data.joint_pos[0, self.arm_idx[side]].cpu().numpy().astype(np.float64) for side in SIDES}

    # --- Thin delegating wrappers (preserves full API & test hook compatibility) ---

    def _get_palm_pose_w(self, side: Optional[str] = None) -> tuple[np.ndarray, Rotation]:
        s = side or self.active_side
        bi = self.palm_body_idx[s]
        return (
            self.robot.data.body_pos_w[0, bi].cpu().numpy().astype(np.float64),
            quat_wxyz_to_rot(self.robot.data.body_quat_w[0, bi].cpu().numpy().astype(np.float64)),
        )

    def get_grasp_pose_w(self, side: Optional[str] = None) -> tuple[np.ndarray, Rotation]:
        s = side or self.active_side
        p_palm, r_palm = self._get_palm_pose_w(s)
        return p_palm + r_palm.apply(GRASP_SITE_LOCAL[s]), r_palm

    def _compute_hand_targets(self, side: Optional[str] = None, preset: Optional[str] = None, curl: Optional[float] = None) -> np.ndarray:
        s = side or self.active_side
        pname = resolve_preset_name(preset) if preset is not None else self.preset[s]
        p = HAND_PRESETS_SUFFIX[pname or "open"]
        c = float(np.clip(self.curl[s] if curl is None else curl, 0.0, 1.0))
        q = np.zeros(22, dtype=np.float64)
        for i, suf in enumerate(SHARPA_JOINT_SUFFIXES):
            val = (1.0 - c) * p["open"][suf] + c * p["closed"][suf] + self.finger_trim[s].get(f"{s}_{suf}", 0.0)
            g_idx = self.hand_idx[s][i]
            q[i] = float(np.clip(val, self.q_lo[g_idx], self.q_hi[g_idx]))
        return q

    def _solve_bimanual_qp_ik_step(self, goals_pos: dict[str, np.ndarray], goals_rot: dict[str, Rotation], active_sides: tuple[str, ...] = SIDES, damping: float = 0.055):
        return solve_bimanual_qp_ik_step_for_env(self, goals_pos, goals_rot, active_sides=active_sides, damping=damping)

    def _solve_ik_step(self, side: str, goal_pos: np.ndarray, goal_rot: Rotation, damping: float = 0.055) -> np.ndarray:
        other = "right" if side == "left" else "left"
        q_next, _ = self._solve_bimanual_qp_ik_step({side: goal_pos, other: self.target_pos[other]}, {side: goal_rot, other: self.target_rot[other]}, active_sides=(side,), damping=damping)
        return q_next[side]

    def _apply_targets_and_step(self, n_steps: int = 1, evaluate: bool = True) -> None:
        any_guard = self.slip_guard_active["left"] or self.slip_guard_active["right"]
        full_target = np.zeros(self.robot.num_joints, dtype=np.float32)
        for side in SIDES:
            full_target[self.arm_idx[side]] = self.arm_q_cmd[side]
            full_target[self.hand_idx[side]] = self.hand_q_cmd[side]
        target_t = torch.as_tensor(full_target, dtype=torch.float32, device=self.device).unsqueeze(0)
        if not any_guard:
            self.robot.set_joint_position_target(target_t)
        eval_accum = 0.0
        for step_i in range(n_steps):
            if any_guard:
                for side in SIDES:
                    full_target[self.hand_idx[side]] = self.hand_q_cmd[side]
                self.robot.set_joint_position_target(torch.as_tensor(full_target, dtype=torch.float32, device=self.device).unsqueeze(0))
            self.robot.write_data_to_sim()
            self.drawer.write_data_to_sim()
            self.sim.step(render=False)
            self.robot.update(self.dt)
            for sensor in self.hand_contact_sensors.values():
                sensor.update(self.dt)
            self.drawer.update(self.dt)
            for obj in self.objects.values():
                obj.update(self.dt)
            self.sim_time += self.dt
            if any_guard:
                self._tick_slip_guard()
            if evaluate:
                eval_accum += self.dt
                if (step_i + 1) % 3 == 0 or (step_i + 1) == n_steps:
                    self._evaluate_milestones(dt=eval_accum)
                    eval_accum = 0.0

    def _clear_grasp_state(self, side: str, status_text: Optional[str] = None, keep_solver_ok: bool = False) -> None:
        self.slip_guard_active[side] = False
        self.locked_hand_q[side] = None
        if not keep_solver_ok:
            self.solver_ok[side] = False
        self.contact_ok[side] = False
        self.holding[side] = False
        self.held_object[side] = None
        self._lost_contact_steps[side] = 0
        if status_text is not None:
            self.grasp_status[side] = status_text

    def _object_surface_dists_m(self, obj_name: str, pts_w: np.ndarray, objs_w: dict[str, tuple[np.ndarray, Rotation]]) -> np.ndarray:
        return object_surface_dists_m(obj_name, pts_w, objs_w)

    def _contacting_fingers_for(self, side: str, obj_name: str, objs_w: Optional[dict[str, tuple[np.ndarray, Rotation]]] = None, tol_m: float = 0.016) -> list[str]:
        return contacting_fingers_for(self, side, obj_name, objs_w=objs_w, tol_m=tol_m)

    def _get_graspable_objects_world(self, include_handle: bool = False) -> dict[str, tuple[np.ndarray, Rotation]]:
        return get_gt_objects_world(self.objects, self.drawer, self.DRAWER_POS, include_handle=include_handle)

    def _sense_tactile_contacts(self, side: str, min_force_n: float = 0.05) -> list[str]:
        return sense_tactile_contacts(self, side, min_force_n=min_force_n)

    def _tip_aperture_mm(self, side: str, active_fingers: Optional[Sequence[str]] = None) -> float:
        tips_w = self.robot.data.body_pos_w[0, self.all_tip_body_idxs[side]].cpu().numpy().astype(np.float64)
        if active_fingers is None:
            return float(max(np.linalg.norm(tips_w[0] - tips_w[1]), np.linalg.norm(tips_w[0] - tips_w[2])) * 1000.0)
        if "TH" not in active_fingers:
            return 0.0
        fmap = {"FF": 1, "MF": 2, "RF": 3, "LF": 4}
        opposing = [fmap[f] for f in active_fingers if f in fmap]
        if not opposing:
            return 0.0
        return float(max(np.linalg.norm(tips_w[0] - tips_w[idx]) for idx in opposing) * 1000.0)

    def _tick_slip_guard(self) -> None:
        tick_slip_guard(self)

    def _move_arms_to_targets(self, goals_pos: dict[str, np.ndarray], goals_rot: dict[str, Rotation], active_sides: tuple[str, ...], substeps: int = 5, on_frame: Optional[Callable[[], None]] = None, guard_collision: bool = True) -> bool:
        return move_arms_to_targets(self, goals_pos, goals_rot, active_sides=active_sides, substeps=substeps, on_frame=on_frame, guard_collision=guard_collision)

    def _move_to_target(self, side: str, goal_pos: np.ndarray, goal_rot: Rotation, substeps: int = 5, on_frame: Optional[Callable[[], None]] = None, guard_collision: bool = True) -> bool:
        other = "right" if side == "left" else "left"
        return self._move_arms_to_targets({side: goal_pos, other: self.target_pos[other]}, {side: goal_rot, other: self.target_rot[other]}, active_sides=(side,), substeps=substeps, on_frame=on_frame, guard_collision=guard_collision)

    def get_depth_observations(self) -> list[DepthCameraObservation]:
        return capture_depth_observations(self)

    def get_robot_self_capsules(self, active_side: str) -> list[tuple[np.ndarray, np.ndarray, float]]:
        caps: list[tuple[np.ndarray, np.ndarray, float]] = []
        body_pos = self.robot.data.body_pos_w[0].cpu().numpy().astype(np.float64)
        for side in SIDES:
            idxs = self.arm_link_body_idxs.get(side, [])
            rads = (0.060, 0.054, 0.048, 0.040)
            for k in range(len(idxs) - 1):
                caps.append((body_pos[idxs[k]], body_pos[idxs[k + 1]], rads[min(k, len(rads) - 1)]))
            if side != active_side:
                p_palm = body_pos[self.palm_body_idx[side]]
                caps.append((p_palm, p_palm, 0.055))
                for tidx in self.all_tip_body_idxs[side]:
                    p_tip = body_pos[tidx]
                    caps.append((p_tip, p_tip, 0.022))
                    caps.append((p_palm, p_tip, 0.022))
        return caps

    def smart_grasp(self, side: Optional[str] = None, on_frame: Optional[Callable[[], None]] = None) -> str:
        if side is None and getattr(self, "control_mode", self.active_side) == "both":
            return " | ".join(smart_grasp_single(self, sd, on_frame=on_frame) for sd in SIDES)
        s: Literal["left", "right"] = "left" if (side or self.active_side) == "left" else "right"
        return smart_grasp_single(self, s, on_frame=on_frame)

    def smooth_release(self, side: Optional[str] = None, on_frame: Optional[Callable[[], None]] = None) -> str:
        return run_smooth_release(self, side=side, on_frame=on_frame)

    # --- Reset, Undo, Unified Command Dispatch ---

    def _push_undo(self, affected_sides: tuple[str, ...] | None = None) -> None:
        self.undo_stack.append(
            {
                "control_mode": getattr(self, "control_mode", self.active_side),
                "active_side": self.active_side,
                "affected_sides": list(affected_sides or self.active_sides()),
                "pos": {s: self.target_pos[s].copy() for s in SIDES},
                "rot": {s: self.target_rot[s].as_quat().copy() for s in SIDES},
                "preset": dict(self.preset),
                "curl": dict(self.curl),
                "trim": {s: dict(self.finger_trim[s]) for s in SIDES},
                "slip_guard_active": dict(self.slip_guard_active),
                "locked_hand_q": {s: (None if self.locked_hand_q[s] is None else self.locked_hand_q[s].copy()) for s in SIDES},
                "solver_ok": dict(self.solver_ok),
                "contact_ok": dict(self.contact_ok),
                "holding": dict(self.holding),
                "held_object": dict(self.held_object),
                "grasp_status": dict(self.grasp_status),
                "hand_q_cmd": {s: self.hand_q_cmd[s].copy() for s in SIDES},
            }
        )
        if len(self.undo_stack) > 25:
            self.undo_stack.pop(0)

    def reset(self, seed: Optional[int] = None, mode: Optional[str] = None) -> None:
        # Validate seed, RNG, and mode atomically BEFORE mutating any environment or simulator state.
        next_seed, rng = validate_seed(self.seed if seed is None else seed)
        if mode is not None and mode not in MODES:
            raise ValueError(f"未知模式：{mode!r}（可选：{sorted(MODES)}）")
        self.seed = next_seed
        if mode is not None:
            self.mode_id = mode

        self.control_mode = "right"
        self.active_side = "right"
        self.gear = "std"
        self.frame_mode = "world"
        self.selected_finger = "FF"
        for side in SIDES:
            self._clear_grasp_state(side, status_text="待命 (空手)")
            self.hand_cerebellum.hand(side).reset_telemetry()
            self.preset[side] = "open"
            self.curl[side] = 0.05
            self.finger_trim[side] = {n: 0.0 for n in HAND_JOINTS_BY_SIDE[side]}
            self.arm_q_cmd[side] = self._ready_arm_q[side].copy()
            self.hand_q_cmd[side] = self._compute_hand_targets(side, "open", 0.05)

        self.undo_stack.clear()
        self.last_ik_status = {
            "solver": "bimanual_qp_ik_14dof",
            "active_sides": ["right"],
            "collision_guarded": False,
            "active_constraints": 0,
            "min_arm_arm_mm": 999.0,
            "min_arm_torso_mm": 999.0,
        }
        self.step_count = 0
        self.sim_time = 0.0
        self.last_command_ok = True
        self.m1_opened = self.m2_latched = self.m2_sorted = self.m3_closed = self.success = False
        self.m2_settle_s = 0.0
        self.used_sides.clear()

        q_init = torch.zeros((1, self.robot.num_joints), dtype=torch.float32, device=self.device)
        for side in SIDES:
            q_init[0, self.arm_idx[side]] = torch.as_tensor(self.arm_q_cmd[side], dtype=torch.float32, device=self.device)
            q_init[0, self.hand_idx[side]] = torch.as_tensor(self.hand_q_cmd[side], dtype=torch.float32, device=self.device)
        self.robot.write_joint_state_to_sim(q_init, torch.zeros_like(q_init))
        self.robot.set_joint_position_target(q_init)
        self.drawer.write_joint_state_to_sim(torch.zeros((1, 1), dtype=torch.float32, device=self.device), torch.zeros((1, 1), dtype=torch.float32, device=self.device))

        obj_starts = {
            "orange_cube": (0.445 + float(rng.uniform(-0.015, 0.015)), -0.145 + float(rng.uniform(-0.015, 0.015)), 0.027, float(rng.uniform(-0.35, 0.35))),
            "blue_cyl": (0.415 + float(rng.uniform(-0.015, 0.015)), -0.245 + float(rng.uniform(-0.015, 0.015)), 0.0365, 0.0),
            "gray_cube": (0.520 + float(rng.uniform(-0.015, 0.015)), -0.245 + float(rng.uniform(-0.015, 0.015)), 0.027, float(rng.uniform(-0.35, 0.35))),
        }
        for name, (x, y, z, yaw) in obj_starts.items():
            st = torch.zeros((1, 13), dtype=torch.float32, device=self.device)
            st[0, 0:3] = torch.tensor([x, y, z], device=self.device)
            st[0, 3:7] = torch.tensor([math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)], device=self.device)
            self.objects[name].write_root_state_to_sim(st)
            self.objects[name].reset()

        self._apply_targets_and_step(n_steps=24, evaluate=False)
        for sensor in self.hand_contact_sensors.values():
            sensor.reset()
        for side in SIDES:
            p_now, r_now = self.get_grasp_pose_w(side)
            self.target_pos[side] = p_now.copy()
            self.target_rot[side] = r_now

        self.last_message = f"Unitree H2 双臂场景已重置（{MODES[self.mode_id]['title']}），按 [ 左臂 / ] 右臂 / \\ 双臂协同操控！"
        self.action_log.clear()
        self.action_log.append({
            "step": 0, "t": 0.0, "action": "reset", "value": self.mode_id, "seed": self.seed,
            "payload": {
                "mode": self.mode_id,
                "seed": self.seed,
                "gear": self.gear,
                "frame_mode": self.frame_mode,
                "selected_finger": self.selected_finger,
                "control_mode": self.control_mode,
                "active_side": self.active_side,
            },
            "control_mode": self.control_mode, "side": self.active_side, "gear": self.gear,
            "frame_mode": self.frame_mode, "message": self.last_message,
        })

    def _record_action(self, act: str, value: Optional[str], payload: Optional[dict[str, Any]] = None) -> None:
        self.action_log.append({
            "step": self.step_count,
            "t": round(self.sim_time, 3),
            "action": act,
            "value": value,
            "payload": dict(payload or {}),
            "control_mode": getattr(self, "control_mode", self.active_side),
            "side": self.active_side,
            "gear": self.gear,
            "frame_mode": self.frame_mode,
            "message": self.last_message,
        })

    def get_grader_state(self) -> dict[str, Any]:
        return get_grader_state(self)

    def export_trace(self, include_grader: bool = False) -> dict[str, Any]:
        """Export replayable episode trace; omit privileged grader coordinates by default."""
        out: dict[str, Any] = {
            "engine": "isaac_lab",
            "action_spec_version": ACTION_SPEC_VERSION,
            "mode_id": self.mode_id,
            "seed": self.seed,
            "success": bool(self.success),
            "sim_time": round(self.sim_time, 3),
            "step_count": self.step_count,
            "used_sides": sorted(self.used_sides),
            "state": self.get_state(),
            "action_log": list(self.action_log),
        }
        if include_grader:
            out["grader"] = self.get_grader_state()
        return out

    def export_grader_trace(self) -> dict[str, Any]:
        """Server-side benchmark trace including grader ground-truth diagnostics."""
        return self.export_trace(include_grader=True)

    def _cmd_reset_or_mode(self, act: str, value: Optional[str], payload: dict[str, Any]) -> bool:
        if act in ("reset", "shift+r"):
            target_mode = payload.get("mode") if isinstance(payload, dict) else None
            if target_mode is None and value in MODES:
                target_mode = value
            if isinstance(payload, dict) and "seed" in payload and payload["seed"] is not None:
                raw_seed = payload["seed"]
            else:
                raw_seed = self.seed + 1 if value == "next" else self.seed
            try:
                target_seed, _ = validate_seed(raw_seed)
                if target_mode is not None and target_mode not in MODES:
                    raise ValueError(f"未知模式：{target_mode!r}")
            except ValueError as exc:
                self.last_cmd_moved = False
                self.last_command_ok = False
                self.last_message = f"参数无效：{exc}"
                return True
            self.last_cmd_moved = True
            self.reset(seed=target_seed, mode=target_mode)
            return True
        if act == "mode":
            if value not in MODES:
                self.last_cmd_moved = False
                self.last_command_ok = False
                self.last_message = f"参数无效：未知模式 {value!r}"
                return True
            self.last_cmd_moved = True
            self.reset(seed=self.seed, mode=value)
            return True
        return False

    def _cmd_switch_control_state(self, act: str, value: Optional[str], payload: dict[str, Any]) -> bool:
        """Handle zero-motion mode/gear/frame/finger switches; returns True if handled."""
        req_side = (value or str(payload.get("side", ""))).lower()
        if act in ("[", "left", "side_left") or (act in ("side", "select_side") and req_side == "left"):
            self.active_side, self.control_mode = "left", "left"
            self.last_message = "切换控制臂：左臂 + 左手 Sharpa 22-DoF（右手保持原状态）"
            self._record_action("[", value)
            return True
        if act in ("]", "right", "side_right") or (act in ("side", "select_side") and req_side == "right"):
            self.active_side, self.control_mode = "right", "right"
            self.last_message = "切换控制臂：右臂 + 右手 Sharpa 22-DoF（左手保持原状态）"
            self._record_action("]", value)
            return True
        if act in ("\\", "both", "side_both") or (act in ("side", "select_side") and req_side == "both"):
            self.control_mode = "both"
            self.last_message = "切换控制臂：双臂同步协同模式 (L+R)（14-DoF 防自碰 QP-IK 实时生效）"
            self._record_action("\\", value)
            return True
        if act in GEAR_KEY_TO_CODE or act in STEP_GEARS:
            self.gear = GEAR_KEY_TO_CODE.get(act, act)
            g = STEP_GEARS[self.gear]
            self.last_message = f"步长切换：{g['label']} ({int(g['pos_mm'])}mm / {int(g['rot_deg'])}°)"
            self._record_action(g["key"], value)
            return True
        if act in ("tab", "toggle_frame"):
            self.frame_mode = "tool" if self.frame_mode == "world" else "world"
            self.last_message = f"坐标系切换：{'World 世界(对齐 Ego 视角)' if self.frame_mode == 'world' else 'Tool 腕部局部'}"
            self._record_action("tab", value)
            return True
        if act in ("finger", "select_finger"):
            fg_sel = str(value or payload.get("finger", "")).upper()
            if fg_sel in FINGER_SUFFIX_MAP:
                self.selected_finger = fg_sel
                self.last_message = f"单指微调选中：{fg_sel}"
                self._record_action("finger", fg_sel)
                return True
            self.last_command_ok = False
            self.last_message = f"参数无效：未知手指 {fg_sel!r}"
            return True
        return False

    def _cmd_emergency_hold(self, value: Optional[str]) -> dict[str, Any]:
        self.last_cmd_moved = True
        for side in SIDES:
            self.arm_q_cmd[side] = self.robot.data.joint_pos[0, self.arm_idx[side]].cpu().numpy().astype(np.float64).copy()
            if not self.slip_guard_active[side]:
                self.hand_q_cmd[side] = self.robot.data.joint_pos[0, self.hand_idx[side]].cpu().numpy().astype(np.float64).copy()
            self.target_pos[side], self.target_rot[side] = self.get_grasp_pose_w(side)
        self._apply_targets_and_step(n_steps=4)
        self.last_message = "已紧急锁定当前双臂关节姿态 (Hold)"
        self._record_action("esc", value)
        return self.get_state()

    def _cmd_bimanual_span(
        self, act: str, value: Optional[str], dpos: float, on_frame: Optional[Callable[[], None]]
    ) -> dict[str, Any]:
        narrow = act in ("n", "bimanual_narrow", "narrow")
        half, sign = 0.5 * dpos, (-1.0 if narrow else +1.0)
        deltas = {"left": np.array([0.0, sign * half, 0.0]), "right": np.array([0.0, -sign * half, 0.0])}
        goals_pos = {
            sd: np.clip(
                self.target_pos[sd] + (self.target_rot[sd].apply(deltas[sd]) if self.frame_mode == "tool" else deltas[sd]),
                *self.WORKSPACE_BOUNDS[sd],
            )
            for sd in SIDES
        }
        for sd in SIDES:
            self.used_sides.add(sd)
        halted = self._move_arms_to_targets(goals_pos, dict(self.target_rot), active_sides=SIDES, substeps=5, on_frame=on_frame)
        lbl = "双臂对称靠拢" if narrow else "双臂对称分开"
        qp_guard = bool(getattr(self, "last_ik_status", {}).get("collision_guarded", False))
        if halted:
            self.last_message = f"🛡️ [双臂协同] {lbl} 触发物理碰撞停臂"
        elif qp_guard:
            self.last_message = f"🛡️ [双臂协同] {lbl} ({int(dpos * 1000)}mm，QP-IK 防自碰已限位)"
        else:
            self.last_message = f"[双臂协同] {lbl} ({int(dpos * 1000)}mm)"
        self._record_action(act, value)
        return self.get_state()

    def _cmd_bimanual_delta(
        self,
        act: str,
        value: Optional[str],
        payload: dict[str, Any],
        pos_deltas: dict[str, np.ndarray],
        rot_deltas_deg: dict[str, np.ndarray],
        on_frame: Optional[Callable[[], None]],
    ) -> dict[str, Any]:
        goals_pos, goals_rot = {}, {}
        for sd in SIDES:
            self.used_sides.add(sd)
            dp = self.target_rot[sd].apply(pos_deltas[sd]) if self.frame_mode == "tool" else pos_deltas[sd]
            goals_pos[sd] = np.clip(self.target_pos[sd] + dp, *self.WORKSPACE_BOUNDS[sd])
            dr = Rotation.from_euler("xyz", rot_deltas_deg[sd], degrees=True)
            goals_rot[sd] = (self.target_rot[sd] * dr) if self.frame_mode == "tool" else (dr * self.target_rot[sd])
        halted = self._move_arms_to_targets(goals_pos, goals_rot, active_sides=SIDES, substeps=5, on_frame=on_frame)
        qp_guard = bool(getattr(self, "last_ik_status", {}).get("collision_guarded", False))
        if halted:
            self.last_message = "🛡️ [双臂协同] 同步增量运动触发碰撞停臂"
        elif qp_guard:
            self.last_message = "🛡️ [双臂协同] 同步双臂 14-DoF 增量完成（QP-IK 防自碰已限位）"
        else:
            self.last_message = "[双臂协同] 同步双臂 14-DoF 增量控制完成"
        self._record_action(act, value, payload=payload)
        return self.get_state()

    def _cmd_translate(
        self, act: str, value: Optional[str], sides: tuple[str, ...], dpos: float, mode_cn: str, on_frame: Optional[Callable[[], None]]
    ) -> dict[str, Any]:
        axis, lbl = TRANSLATION_KEY_SPECS[act]
        delta_raw = np.asarray(axis, dtype=np.float64) * dpos
        if len(sides) == 1:
            s = sides[0]
            delta = self.target_rot[s].apply(delta_raw) if self.frame_mode == "tool" else delta_raw
            halted = self._move_to_target(
                s, np.clip(self.target_pos[s] + delta, *self.WORKSPACE_BOUNDS[s]), self.target_rot[s], substeps=5, on_frame=on_frame
            )
        else:
            goals_pos = {
                sd: np.clip(
                    self.target_pos[sd] + (self.target_rot[sd].apply(delta_raw) if self.frame_mode == "tool" else delta_raw),
                    *self.WORKSPACE_BOUNDS[sd],
                )
                for sd in SIDES
            }
            halted = self._move_arms_to_targets(goals_pos, dict(self.target_rot), active_sides=SIDES, substeps=5, on_frame=on_frame)
        qp_guard = bool(getattr(self, "last_ik_status", {}).get("collision_guarded", False))
        if halted:
            self.last_message = f"🛡️ [{mode_cn}] 碰撞保护已停臂（{lbl}）"
        elif qp_guard:
            self.last_message = f"🛡️ [{mode_cn}] 平移 {lbl} ({int(dpos * 1000)}mm，QP-IK 防自碰已拦截)"
        else:
            self.last_message = f"[{mode_cn}] 平移 {lbl} ({int(dpos * 1000)}mm)"
        self._record_action(act, value)
        return self.get_state()

    def _cmd_rotate(
        self, act: str, value: Optional[str], sides: tuple[str, ...], rot_deg: float, mode_cn: str, on_frame: Optional[Callable[[], None]]
    ) -> dict[str, Any]:
        axis, lbl = ROTATION_KEY_SPECS[act]
        dr = Rotation.from_rotvec(np.asarray(axis, dtype=np.float64) * math.radians(rot_deg))
        if len(sides) == 1:
            s = sides[0]
            new_rot = (self.target_rot[s] * dr) if self.frame_mode == "tool" else (dr * self.target_rot[s])
            halted = self._move_to_target(s, self.target_pos[s], new_rot, substeps=5, on_frame=on_frame)
        else:
            goals_rot = {
                sd: ((self.target_rot[sd] * dr) if self.frame_mode == "tool" else (dr * self.target_rot[sd]))
                for sd in SIDES
            }
            halted = self._move_arms_to_targets(dict(self.target_pos), goals_rot, active_sides=SIDES, substeps=5, on_frame=on_frame)
        self.last_message = (
            f"🛡️ [{mode_cn}] 碰撞保护已停腕（{lbl}）"
            if halted
            else f"[{mode_cn}] 绕指尖转腕 {lbl} ({int(rot_deg)}°)"
        )
        self._record_action(act, value)
        return self.get_state()

    def _cmd_hand_control(
        self,
        act: str,
        value: Optional[str],
        payload: dict[str, Any],
        sides: tuple[str, ...],
        dcurl: float,
        dfing: float,
        mode_cn: str,
    ) -> bool:
        """Handle unified hand presets, curl adjustments, and single-finger trim; returns True if handled."""
        new_preset = resolve_preset_name(str(value or payload.get("preset", ""))) if act == "preset" else resolve_preset_name(act)
        if new_preset is not None and new_preset in HAND_PRESETS_SUFFIX:
            for s in sides:
                self.preset[s] = new_preset
                self._clear_grasp_state(s)
                self.finger_trim[s] = {n: 0.0 for n in HAND_JOINTS_BY_SIDE[s]}
                self.curl[s] = 0.05 if new_preset in ("open", "pinch", "power") else 0.15
                self.hand_q_cmd[s] = self._compute_hand_targets(s)
                self.grasp_status[s] = f"手型：{PRESET_LABELS[new_preset]}"
            self._apply_targets_and_step(n_steps=8)
            self.last_message = f"[{mode_cn}] 切换灵巧手型：{PRESET_LABELS[new_preset]}"
            self._record_action("preset" if act == "preset" else act, new_preset if act == "preset" else value, payload=payload)
            return True

        if act in ("z", "loosen", "x", "tighten"):
            loosen = act in ("z", "loosen")
            for s in sides:
                self._clear_grasp_state(s)
                self.curl[s] = float(np.clip(self.curl[s] + (-dcurl if loosen else +dcurl), 0.0, 1.0))
                self.hand_q_cmd[s] = self._compute_hand_targets(s)
            self._apply_targets_and_step(n_steps=6)
            self.last_message = f"[{mode_cn}] {'放松' if loosen else '收紧'}手指（闭合度 {int(self.curl[self.active_side] * 100)}%）"
            self._record_action("z" if loosen else "x", value)
            return True

        if act in ("f", "g", "r", "t"):
            fg = FINGER_SUFFIX_MAP[self.selected_finger]
            for s in sides:
                self._clear_grasp_state(s)
                if act in ("f", "g"):
                    delta = -dfing if act == "f" else +dfing
                    for suf in fg["flex"]:
                        self.finger_trim[s][f"{s}_{suf}"] = float(np.clip(self.finger_trim[s][f"{s}_{suf}"] + delta, -0.7, 0.7))
                else:
                    delta = +dfing if act == "r" else -dfing
                    for suf in fg["abd"]:
                        self.finger_trim[s][f"{s}_{suf}"] = float(np.clip(self.finger_trim[s][f"{s}_{suf}"] + delta, -0.35, 0.35))
                self.hand_q_cmd[s] = self._compute_hand_targets(s)
            self._apply_targets_and_step(n_steps=8)
            self.last_message = f"[{mode_cn}] 单指微调 [{self.selected_finger}] ({act.upper()})"
            self._record_action(act, value)
            return True
        return False

    def _is_recognized_motion_command(self, act: str, value: Optional[str], payload: dict[str, Any]) -> bool:
        """Return True iff `act` maps to a valid motion/hand handler before mutating undo or stats."""
        if act in (
            BIMANUAL_NARROW_ALIASES
            | BIMANUAL_WIDEN_ALIASES
            | GRASP_ACTION_ALIASES
            | RELEASE_ACTION_ALIASES
            | {"bimanual_delta", "z", "loosen", "x", "tighten", "f", "g", "r", "t"}
        ):
            return True
        if act in TRANSLATION_KEY_SPECS or act in ROTATION_KEY_SPECS:
            return True
        raw_preset = str(value or payload.get("preset", "")) if act == "preset" else act
        resolved = resolve_preset_name(raw_preset)
        return resolved is not None and resolved in HAND_PRESETS_SUFFIX

    def execute_command(
        self,
        action: str,
        value: Optional[str] = None,
        payload: Optional[dict[str, Any]] = None,
        on_frame: Optional[Callable[[], None]] = None,
    ) -> dict[str, Any]:
        """Dispatch one unified discrete action (`v2-unified`) with strict validation and undo tracking."""
        act = "space" if action == " " else action.strip().lower()
        payload = payload or {}
        gear = STEP_GEARS[self.gear]
        self.last_cmd_moved = False
        self.last_command_ok = True

        if self._cmd_reset_or_mode(act, value, payload):
            return self.get_state()
        if self._cmd_switch_control_state(act, value, payload):
            return self.get_state()
        if act in HOLD_ACTION_ALIASES:
            return self._cmd_emergency_hold(value)
        if act in UNDO_ACTION_ALIASES:
            return self._handle_undo(value, on_frame)

        # Reject unknown commands & invalid payloads BEFORE touching undo_stack, step_count, or used_sides!
        if not self._is_recognized_motion_command(act, value, payload):
            self.last_command_ok = False
            self.last_message = f"未知指令：{action}"
            return self.get_state()

        parsed_bimanual_delta: tuple[dict[str, np.ndarray], dict[str, np.ndarray]] | None = None
        if act == "bimanual_delta":
            try:
                parsed_bimanual_delta = parse_bimanual_delta_payload(payload)
            except ValueError as exc:
                self.last_command_ok = False
                self.last_message = f"参数无效：{exc}"
                return self.get_state()

        sides = self.active_sides()
        cmode = getattr(self, "control_mode", self.active_side)
        mode_cn = CONTROL_MODE_LABELS[cmode]
        bimanual_explicit = act in (BIMANUAL_NARROW_ALIASES | BIMANUAL_WIDEN_ALIASES | {"bimanual_delta"})
        self._push_undo(affected_sides=SIDES if bimanual_explicit else sides)
        self.step_count += 1
        self.last_cmd_moved = True
        for sd in sides:
            self.used_sides.add(sd)

        if act in (BIMANUAL_NARROW_ALIASES | BIMANUAL_WIDEN_ALIASES):
            return self._cmd_bimanual_span(act, value, gear["pos_m"], on_frame)
        if act == "bimanual_delta":
            assert parsed_bimanual_delta is not None
            return self._cmd_bimanual_delta(act, value, payload, *parsed_bimanual_delta, on_frame)
        if act in TRANSLATION_KEY_SPECS:
            return self._cmd_translate(act, value, sides, gear["pos_m"], mode_cn, on_frame)
        if act in ROTATION_KEY_SPECS:
            return self._cmd_rotate(act, value, sides, gear["rot_deg"], mode_cn, on_frame)
        if self._cmd_hand_control(act, value, payload, sides, gear["curl"], gear["finger_rad"], mode_cn):
            return self.get_state()
        if act in GRASP_ACTION_ALIASES:
            self.last_message = self.smart_grasp(side=None if cmode == "both" else self.active_side, on_frame=on_frame)
            self._record_action("space", value)
            return self.get_state()
        if act in RELEASE_ACTION_ALIASES:
            self.last_message = self.smooth_release(side=None if cmode == "both" else self.active_side, on_frame=on_frame)
            self._record_action("c", value)
            return self.get_state()
        return self.get_state()

    def _handle_undo(self, value: Optional[str], on_frame: Optional[Callable[[], None]]) -> dict[str, Any]:
        if not self.undo_stack:
            self.last_message = "没有可撤销的历史步骤"
            return self.get_state()
        self.last_cmd_moved = True
        prev = self.undo_stack.pop()
        self.active_side = prev["active_side"]
        self.control_mode = prev.get("control_mode", self.active_side)
        restore_sides = tuple(prev.get("affected_sides") or (SIDES if self.control_mode == "both" else (self.active_side,)))
        for s in restore_sides:
            self.preset[s], self.curl[s], self.finger_trim[s] = prev["preset"][s], prev["curl"][s], dict(prev["trim"][s])
            prev_guard = bool(prev.get("slip_guard_active", {}).get(s, False))
            prev_locked = prev.get("locked_hand_q", {}).get(s)
            if prev_guard and prev_locked is not None:
                self.slip_guard_active[s] = True
                self.locked_hand_q[s] = prev_locked.copy()
                self.solver_ok[s] = bool(prev.get("solver_ok", {}).get(s, True))
                self.contact_ok[s] = bool(prev.get("contact_ok", {}).get(s, True))
                self.holding[s] = bool(prev.get("holding", {}).get(s, True))
                self.held_object[s] = prev.get("held_object", {}).get(s)
                self.grasp_status[s] = prev.get("grasp_status", {}).get(s, self.grasp_status[s])
                self.hand_q_cmd[s] = prev_locked.copy()
            else:
                self._clear_grasp_state(s, status_text=prev.get("grasp_status", {}).get(s, "待命 (空手)"))
                self.hand_q_cmd[s] = self._compute_hand_targets(s)
        if len(restore_sides) == 1:
            s0 = restore_sides[0]
            self._move_to_target(s0, prev["pos"][s0], Rotation.from_quat(prev["rot"][s0]), substeps=8, on_frame=on_frame)
        else:
            self._move_arms_to_targets(
                {sd: prev["pos"][sd] for sd in SIDES},
                {sd: Rotation.from_quat(prev["rot"][sd]) for sd in SIDES},
                active_sides=SIDES,
                substeps=8,
                on_frame=on_frame,
            )
        held_any = any(self.slip_guard_active[sd] for sd in restore_sides)
        self.last_message = f"已撤销[{CONTROL_MODE_LABELS[self.control_mode]}]上一步位姿{'（保持抓握）' if held_any else ''}"
        self._record_action("p", value)
        return self.get_state()

    def _evaluate_milestones(self, dt: float = 0.0) -> dict[str, Any]:
        return evaluate_lab_milestones(self, dt=dt)

    def get_state(self) -> dict[str, Any]:
        ev = self._evaluate_milestones()
        m = MODES[self.mode_id]
        s = self.active_side
        cmode = getattr(self, "control_mode", s)
        g = STEP_GEARS[self.gear]
        return {
            "ready": True, "action_spec_version": ACTION_SPEC_VERSION,
            "engine": "NVIDIA Isaac Sim 5.1 + Isaac Lab 2.3 (RTX)",
            "robot": "Unitree H2 (2x7-DoF Arms) + Dual Sharpa Wave (2x22-DoF Hands)",
            "mode_id": self.mode_id, "mode_title": m["title"], "mode_desc": m["desc"],
            "seed": self.seed, "step_count": self.step_count, "sim_time": round(self.sim_time, 2),
            "control_mode": cmode, "control_mode_label": CONTROL_MODE_LABELS[cmode],
            "active_side": s, "active_side_label": CONTROL_MODE_LABELS[cmode],
            "gear": self.gear, "gear_key": g["key"], "gear_code": self.gear, "gear_label": g["label"],
            "frame_mode": self.frame_mode, "preset": self.preset[s], "preset_label": PRESET_LABELS[self.preset[s]],
            "presets_by_side": dict(self.preset), "curl_pct": int(round(self.curl[s] * 100)),
            "selected_finger": self.selected_finger, "slip_guard_active": bool(self.slip_guard_active[s]),
            "slip_guard_by_side": dict(self.slip_guard_active), "grasp_status": self.grasp_status[s],
            "grasp_status_by_side": dict(self.grasp_status), "ik_status": dict(getattr(self, "last_ik_status", {})),
            "cerebellum": dict(self.hand_cerebellum.hand(s).last_telemetry),
            "cerebellum_by_side": {"left": dict(self.hand_cerebellum.left.last_telemetry), "right": dict(self.hand_cerebellum.right.last_telemetry)},
            "undo_depth": len(self.undo_stack), "success": bool(self.success),
            "command_ok": bool(getattr(self, "last_command_ok", True)), "last_message": self.last_message,
            **ev,
        }

    def get_skydive_prompt(self) -> str:
        m = MODES[self.mode_id]
        return build_skydive_prompt(
            engine_label="NVIDIA Isaac Lab 2.3 (RTX)",
            peer_engine_hint="MuJoCo 8765",
            task_title=m["title"],
            task_goal=m["desc"],
        )

    def _update_wrist_cameras(self) -> None:
        update_wrist_cameras(self)

    def render_rgbd_bundle(self, quality: int = 82, settle_renders: int = 2) -> dict[str, Any]:
        return render_rgbd_bundle(self, quality=quality, settle_renders=settle_renders)

    def render_quad_jpeg(self, quality: int = 82, settle_renders: int = 2) -> bytes:
        return self.render_rgbd_bundle(quality=quality, settle_renders=settle_renders)["composite"]
