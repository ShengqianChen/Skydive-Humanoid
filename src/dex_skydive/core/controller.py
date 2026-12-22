"""Layered Bimanual Controller for Unitree H2 (2x7-DoF Arms) + Dual Sharpa Wave (2x22-DoF Hands).

Uses:
- Unified cross-simulator action spec (`action_spec.py`): identical gears (10/25/60 mm),
  identical 5 hand presets (`Y/7/8/9/0 = open/pinch/power/hook/poke`), and synchronized bimanual mode
  (`[` Left, `]` Right, `\\` Both, `N/M` symmetric span, `"bimanual_delta"`).
- Shared 14-DoF Bimanual Collision-Avoidance QP-IK (`bimanual_ik.py`): actively enforces arm-arm
  and arm-torso/head velocity-damper self-collision barriers on every step.
"""
from __future__ import annotations

from typing import Any, Literal

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from ..action_spec import (
    ACTION_SPEC_VERSION,
    CONTROL_MODE_LABELS,
    GEAR_BY_CODE,
    ROTATION_KEY_SPECS,
    TRANSLATION_KEY_SPECS,
    UNIFIED_GEARS,
    UNIFIED_PRESET_KEYS,
    UNIFIED_PRESET_LABELS,
    UNIFIED_WORKSPACE_BOUNDS,
    ControlMode,
    UnifiedGear,
    parse_bimanual_delta_payload,
    resolve_preset_name,
)
from ..bimanual_ik import H2_BODY_OBSTACLES, CollisionSphere, solve_bimanual_qp_ik_step
from ..robot import ARM_JOINTS_BY_SIDE, ARM_REST_Q, HAND_JOINTS_BY_SIDE, SIDES

GearConfig = UnifiedGear
GEARS: dict[str, UnifiedGear] = UNIFIED_GEARS

FINGER_ORDER: tuple[str, ...] = ("TH", "FF", "MF", "RF", "LF")

FINGER_DEFS: dict[str, dict[str, Any]] = {
    "TH": {"label": "拇指", "flex": [0, 2, 4], "abd": 1},
    "FF": {"label": "食指", "flex": [5, 7, 8], "abd": 6},
    "MF": {"label": "中指", "flex": [9, 11, 12], "abd": 10},
    "RF": {"label": "无名指", "flex": [13, 15, 16], "abd": 14},
    "LF": {"label": "小指", "flex": [18, 20, 21], "abd": 19},
}

# Anatomically identical synergy endpoints (verified same flexion/adduction sign on BOTH left & right wave_01!)
_OPEN_ALL = np.array(
    [
        0.35, -0.18, 0.04, -0.06, 0.04,
        0.04,  0.04, 0.06,  0.04,
        0.04,  0.00, 0.06,  0.04,
        0.05, -0.04, 0.06,  0.04,
        0.02,  0.06, -0.06, 0.06, 0.04,
    ],
    dtype=np.float64,
)

_PINCH_OPEN = np.array(
    [
        1.10, -0.06, 0.05,  0.00, 0.08,
        0.32,  0.04, 0.46,  0.26,
        0.35,  0.00, 0.48,  0.28,
        0.95, -0.06, 1.15,  0.70,
        0.14,  1.00, -0.06, 1.18, 0.72,
    ],
    dtype=np.float64,
)
_PINCH_CLOSED = np.array(
    [
        1.55,  0.22, 0.48,  0.14, 0.56,
        1.10,  0.02, 1.05,  0.55,
        1.08,  0.00, 1.02,  0.52,
        1.18, -0.06, 1.24,  0.78,
        0.18,  1.20, -0.06, 1.26, 0.80,
    ],
    dtype=np.float64,
)

_POWER_OPEN = np.array(
    [
        0.88, -0.20, -0.05, -0.06, 0.04,
        0.16,  0.08,  0.32,  0.18,
        0.16,  0.00,  0.34,  0.18,
        0.16, -0.05,  0.34,  0.18,
        0.05,  0.18, -0.08,  0.36, 0.20,
    ],
    dtype=np.float64,
)
_POWER_CLOSED = np.array(
    [
        1.36,  0.24, 0.62,  0.14, 0.60,
        0.94,  0.02, 0.90,  0.50,
        0.96,  0.00, 0.92,  0.52,
        0.96, -0.02, 0.92,  0.52,
        0.14,  0.98, -0.04, 0.94, 0.54,
    ],
    dtype=np.float64,
)

_HOOK_OPEN = np.array(
    [
        0.20, -0.30, -0.15, -0.12, 0.02,
        0.12,  0.02,  0.38,  0.32,
        0.12,  0.00,  0.40,  0.34,
        0.12, -0.02,  0.40,  0.34,
        0.04,  0.14, -0.04,  0.40, 0.34,
    ],
    dtype=np.float64,
)
_HOOK_CLOSED = np.array(
    [
        0.30, -0.22, 0.00, -0.08, 0.10,
        0.48,  0.00, 1.24,  0.94,
        0.48,  0.00, 1.26,  0.96,
        0.48,  0.00, 1.26,  0.96,
        0.10,  0.50, 0.00, 1.24, 0.94,
    ],
    dtype=np.float64,
)

_POKE_OPEN = np.array(
    [
        0.85,  0.05, 0.32, 0.05, 0.42,
        -0.02, 0.00, 0.02, 0.02,
        1.02,  0.00, 1.22, 0.82,
        1.05,  0.00, 1.24, 0.84,
        0.12,  1.05, 0.00, 1.24, 0.84,
    ],
    dtype=np.float64,
)
_POKE_CLOSED = np.array(
    [
        0.98,  0.08, 0.45, 0.08, 0.55,
        0.04,  0.00, 0.05, 0.04,
        1.15,  0.00, 1.32, 0.90,
        1.18,  0.00, 1.34, 0.92,
        0.14,  1.18, 0.00, 1.34, 0.92,
    ],
    dtype=np.float64,
)

# Unified 5 presets matching Isaac Lab verbatim: Y=open, 7=pinch, 8=power, 9=hook, 0=poke
HAND_PRESETS: dict[str, dict[str, Any]] = {
    "open": {"key": "y", "label": UNIFIED_PRESET_LABELS["open"], "open": _OPEN_ALL, "closed": _OPEN_ALL, "default_curl": 0.05},
    "pinch": {"key": "7", "label": UNIFIED_PRESET_LABELS["pinch"], "open": _PINCH_OPEN, "closed": _PINCH_CLOSED, "default_curl": 0.05},
    "power": {"key": "8", "label": UNIFIED_PRESET_LABELS["power"], "open": _POWER_OPEN, "closed": _POWER_CLOSED, "default_curl": 0.05},
    "hook": {"key": "9", "label": UNIFIED_PRESET_LABELS["hook"], "open": _HOOK_OPEN, "closed": _HOOK_CLOSED, "default_curl": 0.15},
    "poke": {"key": "0", "label": UNIFIED_PRESET_LABELS["poke"], "open": _POKE_OPEN, "closed": _POKE_CLOSED, "default_curl": 0.15},
}

PRESET_KEYS: dict[str, str] = dict(UNIFIED_PRESET_KEYS)
MANUAL_HAND_ACTIONS = (
    set(PRESET_KEYS) | set(HAND_PRESETS) | {"tripod", "preset", "z", "loosen", "x", "tighten", "f", "g", "r", "t"}
)

WORKSPACE_BOUNDS: dict[str, tuple[np.ndarray, np.ndarray]] = {
    s: (np.array(lo, dtype=np.float64), np.array(hi, dtype=np.float64))
    for s, (lo, hi) in UNIFIED_WORKSPACE_BOUNDS.items()
}

_ARM_COLLISION_LINKS: tuple[tuple[str, float], ...] = (
    ("elbow_link", 0.050),
    ("wrist_roll_link", 0.045),
    ("wrist_yaw_link", 0.042),
    ("hand_C_MC", 0.046),
)


class H2DualSharpaController:
    """Translates unified discrete RUA commands into collision-safe 58-DoF (2x7 arm + 2x22 hand) targets."""

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, prefix: str = "h2/") -> None:
        self.model = model
        self.data = data
        self.prefix = prefix

        self.site_ids: dict[str, int] = {}
        self.palm_body_ids: dict[str, int] = {}
        self.collision_bodies: dict[str, list[tuple[str, int, float]]] = {}
        self.arm_qadr: dict[str, np.ndarray] = {}
        self.arm_vadr: dict[str, np.ndarray] = {}
        self.arm_aids: dict[str, np.ndarray] = {}
        self.arm_low: dict[str, np.ndarray] = {}
        self.arm_high: dict[str, np.ndarray] = {}

        self.hand_qadr: dict[str, np.ndarray] = {}
        self.hand_aids: dict[str, np.ndarray] = {}
        self.hand_low: dict[str, np.ndarray] = {}
        self.hand_high: dict[str, np.ndarray] = {}

        for side in SIDES:
            self.site_ids[side] = model.site(f"{prefix}{side}_grasp_site").id
            self.palm_body_ids[side] = model.body(f"{prefix}{side}_hand_C_MC").id

            cbodies: list[tuple[str, int, float]] = []
            for link_suf, rad in _ARM_COLLISION_LINKS:
                bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{prefix}{side}_{link_suf}")
                if bid >= 0:
                    cbodies.append((f"{side}_{link_suf}", int(bid), rad))
            self.collision_bodies[side] = cbodies

            aj = np.array([model.joint(f"{prefix}{n}").id for n in ARM_JOINTS_BY_SIDE[side]], dtype=int)
            self.arm_qadr[side] = np.array([model.jnt_qposadr[j] for j in aj], dtype=int)
            self.arm_vadr[side] = np.array([model.jnt_dofadr[j] for j in aj], dtype=int)
            self.arm_aids[side] = np.array([model.actuator(f"{prefix}{n}_ctrl").id for n in ARM_JOINTS_BY_SIDE[side]], dtype=int)
            self.arm_low[side] = model.jnt_range[aj, 0].copy()
            self.arm_high[side] = model.jnt_range[aj, 1].copy()

            hj = np.array([model.joint(f"{prefix}{n}").id for n in HAND_JOINTS_BY_SIDE[side]], dtype=int)
            self.hand_qadr[side] = np.array([model.jnt_qposadr[j] for j in hj], dtype=int)
            self.hand_aids[side] = np.array([model.actuator(f"{prefix}{n}_ctrl").id for n in HAND_JOINTS_BY_SIDE[side]], dtype=int)
            self.hand_low[side] = model.jnt_range[hj, 0].copy()
            self.hand_high[side] = model.jnt_range[hj, 1].copy()

        self._ik_data = mujoco.MjData(model)

        # Shared UI mode + per-side state
        self.control_mode: ControlMode = "right"
        self.active_side: Literal["left", "right"] = "right"
        self.gear: str = "2"
        self.local_frame: bool = False
        self.selected_finger: str = "FF"

        self.preset: dict[str, str] = {"left": "open", "right": "open"}
        self.curl: dict[str, float] = {"left": 0.05, "right": 0.05}
        self.finger_trim: dict[str, np.ndarray] = {"left": np.zeros(22), "right": np.zeros(22)}
        self.target_pos: dict[str, np.ndarray] = {"left": np.zeros(3), "right": np.zeros(3)}
        self.target_rot: dict[str, Rotation] = {"left": Rotation.identity(), "right": Rotation.identity()}
        self.arm_target_q: dict[str, np.ndarray] = {"left": np.zeros(7), "right": np.zeros(7)}
        self.hand_target_q: dict[str, np.ndarray] = {"left": np.zeros(22), "right": np.zeros(22)}
        self.last_ik_status: dict[str, Any] = {
            "solver": "bimanual_qp_ik_14dof",
            "active_sides": ["right"],
            "collision_guarded": False,
            "active_constraints": 0,
            "min_arm_arm_mm": 999.0,
            "min_arm_torso_mm": 999.0,
            "pos_err_mm": {},
            "rot_err_deg": {},
        }

        self.sync_from_measured()

    def active_sides(self) -> tuple[str, ...]:
        if self.control_mode == "both":
            return SIDES
        return (self.active_side,)

    def get_palm_pose(self, side: str | None = None) -> tuple[np.ndarray, Rotation]:
        s = side or self.active_side
        bid = self.palm_body_ids[s]
        pos = self.data.xpos[bid].copy()
        rot = Rotation.from_matrix(self.data.xmat[bid].reshape(3, 3).copy())
        return pos, rot

    def sync_from_measured(self, side: str | None = None) -> None:
        mujoco.mj_forward(self.model, self.data)
        sides = (side,) if side is not None else SIDES
        for s in sides:
            sid = self.site_ids[s]
            self.target_pos[s] = self.data.site_xpos[sid].copy()
            self.target_rot[s] = Rotation.from_matrix(self.data.site_xmat[sid].reshape(3, 3).copy())
            self.arm_target_q[s] = self.data.qpos[self.arm_qadr[s]].copy()
            self.hand_target_q[s] = self.data.qpos[self.hand_qadr[s]].copy()
        self.write_all_ctrl()

    def reset_state(
        self,
        left_preset: str = "open",
        right_preset: str = "open",
        left_curl: float = 0.05,
        right_curl: float = 0.05,
        active_side: Literal["left", "right"] = "right",
    ) -> None:
        self.active_side = active_side
        self.control_mode = active_side
        self.gear = "2"
        self.local_frame = False
        self.selected_finger = "FF"
        lp = resolve_preset_name(left_preset) or "open"
        rp = resolve_preset_name(right_preset) or "open"
        self.preset = {"left": lp, "right": rp}
        self.curl = {"left": float(np.clip(left_curl, 0.0, 1.0)), "right": float(np.clip(right_curl, 0.0, 1.0))}
        self.finger_trim = {"left": np.zeros(22), "right": np.zeros(22)}
        self.last_ik_status = {
            "solver": "bimanual_qp_ik_14dof",
            "active_sides": [active_side],
            "collision_guarded": False,
            "active_constraints": 0,
            "min_arm_arm_mm": 999.0,
            "min_arm_torso_mm": 999.0,
            "pos_err_mm": {},
            "rot_err_deg": {},
        }
        self.sync_from_measured()
        for s in SIDES:
            self.hand_target_q[s] = self.compute_hand_target(s)
        self.write_all_ctrl()

    def write_all_ctrl(
        self,
        arm_q_override: dict[str, np.ndarray] | None = None,
        hand_q_override: dict[str, np.ndarray] | None = None,
    ) -> None:
        for s in SIDES:
            aq = self.arm_target_q[s] if (arm_q_override is None or s not in arm_q_override) else arm_q_override[s]
            hq = self.hand_target_q[s] if (hand_q_override is None or s not in hand_q_override) else hand_q_override[s]
            self.data.ctrl[self.arm_aids[s]] = np.clip(aq, self.arm_low[s], self.arm_high[s])
            self.data.ctrl[self.hand_aids[s]] = np.clip(hq, self.hand_low[s], self.hand_high[s])

    def compute_hand_target(self, side: str | None = None, preset: str | None = None, curl: float | None = None) -> np.ndarray:
        s = side or self.active_side
        pname = resolve_preset_name(preset) if preset is not None else self.preset[s]
        p = HAND_PRESETS[pname or "open"]
        c = float(np.clip(self.curl[s] if curl is None else curl, 0.0, 1.0))
        q = (1.0 - c) * p["open"] + c * p["closed"] + self.finger_trim[s]
        return np.clip(q, self.hand_low[s], self.hand_high[s])

    def _collect_collision_spheres(
        self,
        ikd: mujoco.MjData,
        jacp: np.ndarray,
        jacr: np.ndarray,
    ) -> tuple[list[CollisionSphere], list[CollisionSphere]]:
        """Collect world positions & 3x7 linear Jacobians for arm/wrist/hand collision spheres."""
        out: dict[str, list[CollisionSphere]] = {"left": [], "right": []}
        for s in SIDES:
            vadr = self.arm_vadr[s]
            for name, bid, rad in self.collision_bodies[s]:
                mujoco.mj_jacBody(self.model, ikd, jacp, jacr, bid)
                out[s].append(
                    CollisionSphere(
                        name=name,
                        side=s,
                        pos_w=ikd.xpos[bid].copy(),
                        radius_m=rad,
                        jac_lin=jacp[:, vadr].copy(),
                    )
                )
            sid = self.site_ids[s]
            mujoco.mj_jacSite(self.model, ikd, jacp, jacr, sid)
            out[s].append(
                CollisionSphere(
                    name=f"{s}_grasp_site",
                    side=s,
                    pos_w=ikd.site_xpos[sid].copy(),
                    radius_m=0.048,
                    jac_lin=jacp[:, vadr].copy(),
                )
            )
        return out["left"], out["right"]

    def solve_bimanual_ik(
        self,
        goals_pos: dict[str, np.ndarray],
        goals_rot: dict[str, Rotation],
        active_sides: tuple[str, ...] = SIDES,
        seed_q: dict[str, np.ndarray] | None = None,
        iters: int = 45,
        damping: float = 0.045,
        rot_weight: float = 0.72,
    ) -> tuple[dict[str, np.ndarray], dict[str, float], dict[str, float], dict[str, Any]]:
        """Solve coupled 14-DoF Bimanual Collision-Avoidance QP-IK (arm-arm & arm-torso safe)."""
        ikd = self._ik_data
        ikd.qpos[:] = self.data.qpos
        ikd.qvel[:] = 0.0

        lo = {s: self.arm_low[s] + 0.02 for s in SIDES}
        hi = {s: self.arm_high[s] - 0.02 for s in SIDES}
        q: dict[str, np.ndarray] = {}
        for s in SIDES:
            if seed_q is not None and s in seed_q:
                q[s] = np.clip(np.asarray(seed_q[s], dtype=np.float64).copy(), lo[s], hi[s])
            elif s in active_sides:
                q[s] = np.clip(self.arm_target_q[s].copy(), lo[s], hi[s])
            else:
                # Frozen arm reflects its ACTUAL current physical configuration for accurate collision barriers!
                q[s] = np.clip(self.data.qpos[self.arm_qadr[s]].copy(), lo[s], hi[s])

        jacp = np.zeros((3, self.model.nv), dtype=np.float64)
        jacr = np.zeros((3, self.model.nv), dtype=np.float64)

        perr = {"left": 0.0, "right": 0.0}
        rerr = {"left": 0.0, "right": 0.0}
        freeze_left = "left" not in active_sides
        freeze_right = "right" not in active_sides
        any_guarded = False
        last_res = None

        for _ in range(iters):
            for s in SIDES:
                ikd.qpos[self.arm_qadr[s]] = q[s]
            mujoco.mj_kinematics(self.model, ikd)
            mujoco.mj_comPos(self.model, ikd)

            J_by_side: dict[str, np.ndarray] = {}
            dx_by_side: dict[str, np.ndarray] = {}
            all_converged = True
            for s in SIDES:
                sid = self.site_ids[s]
                cur_pos = ikd.site_xpos[sid]
                cur_rot = Rotation.from_matrix(ikd.site_xmat[sid].reshape(3, 3))
                if s in active_sides:
                    ep = goals_pos[s] - cur_pos
                    er = (goals_rot[s] * cur_rot.inv()).as_rotvec()
                    pn = float(np.linalg.norm(ep))
                    rn = float(np.linalg.norm(er))
                    perr[s] = pn
                    rerr[s] = rn
                    if pn >= 1e-4 or rn >= 2e-3:
                        all_converged = False
                    ep_step = ep * min(1.0, 0.05 / max(pn, 1e-8))
                    er_step = er * min(1.0, 0.25 / max(rn, 1e-8))
                    dx_by_side[s] = np.concatenate([ep_step, er_step])
                else:
                    dx_by_side[s] = np.zeros(6, dtype=np.float64)

                mujoco.mj_jacSite(self.model, ikd, jacp, jacr, sid)
                vadr = self.arm_vadr[s]
                J_by_side[s] = np.vstack([jacp[:, vadr], jacr[:, vadr]])

            left_spheres, right_spheres = self._collect_collision_spheres(ikd, jacp, jacr)
            res = solve_bimanual_qp_ik_step(
                q_left=q["left"],
                q_right=q["right"],
                q_lo_left=lo["left"],
                q_hi_left=hi["left"],
                q_lo_right=lo["right"],
                q_hi_right=hi["right"],
                q_rest_left=ARM_REST_Q["left"],
                q_rest_right=ARM_REST_Q["right"],
                J_left_6x7=J_by_side["left"],
                J_right_6x7=J_by_side["right"],
                dx_left_6=dx_by_side["left"],
                dx_right_6=dx_by_side["right"],
                w_left=1.0 if not freeze_left else 0.0,
                w_right=1.0 if not freeze_right else 0.0,
                rot_weight=rot_weight,
                damping=damping,
                left_spheres=left_spheres,
                right_spheres=right_spheres,
                body_obstacles=H2_BODY_OBSTACLES,
                freeze_left=freeze_left,
                freeze_right=freeze_right,
            )
            last_res = res
            if res.collision_guarded:
                any_guarded = True

            q["left"] = np.clip(q["left"] + res.dq_left, lo["left"], hi["left"])
            q["right"] = np.clip(q["right"] + res.dq_right, lo["right"], hi["right"])

            max_dq = max(float(np.max(np.abs(res.dq_left))), float(np.max(np.abs(res.dq_right))))
            if (all_converged and not res.collision_guarded) or max_dq < 1e-5:
                break

        # Final FK error check at converged safe joint angles
        for s in SIDES:
            ikd.qpos[self.arm_qadr[s]] = q[s]
        mujoco.mj_kinematics(self.model, ikd)
        for s in active_sides:
            sid = self.site_ids[s]
            cur_pos = ikd.site_xpos[sid]
            cur_rot = Rotation.from_matrix(ikd.site_xmat[sid].reshape(3, 3))
            perr[s] = float(np.linalg.norm(goals_pos[s] - cur_pos))
            rerr[s] = float(np.linalg.norm((goals_rot[s] * cur_rot.inv()).as_rotvec()))

        status = {
            "solver": "bimanual_qp_ik_14dof",
            "active_sides": list(active_sides),
            "collision_guarded": bool(any_guarded),
            "active_constraints": int(last_res.active_collision_constraints) if last_res is not None else 0,
            "min_arm_arm_mm": float(last_res.min_arm_arm_mm) if last_res is not None else 999.0,
            "min_arm_torso_mm": float(last_res.min_arm_torso_mm) if last_res is not None else 999.0,
            "pos_err_mm": {sd: round(perr[sd] * 1000.0, 2) for sd in active_sides},
            "rot_err_deg": {sd: round(float(np.degrees(rerr[sd])), 2) for sd in active_sides},
        }
        self.last_ik_status = status
        return q, perr, rerr, status

    def solve_arm_ik(
        self,
        side: str,
        goal_pos: np.ndarray,
        goal_rot: Rotation,
        seed_q: np.ndarray | None = None,
        iters: int = 45,
        damping: float = 0.045,
        rot_weight: float = 0.72,
    ) -> tuple[np.ndarray, float, float]:
        """Collision-safe 7-DoF IK for ONE H2 arm via the 14-DoF Bimanual QP-IK (freezing opposite arm)."""
        other = "right" if side == "left" else "left"
        goals_pos = {side: np.asarray(goal_pos, dtype=np.float64), other: self.target_pos[other]}
        goals_rot = {side: goal_rot, other: self.target_rot[other]}
        seeds = None if seed_q is None else {side: np.asarray(seed_q, dtype=np.float64)}
        qs, perrs, rerrs, _ = self.solve_bimanual_ik(
            goals_pos=goals_pos,
            goals_rot=goals_rot,
            active_sides=(side,),
            seed_q=seeds,
            iters=iters,
            damping=damping,
            rot_weight=rot_weight,
        )
        return qs[side], perrs[side], rerrs[side]

    def _commit_pose_goals(
        self,
        goals_pos: dict[str, np.ndarray],
        goals_rot: dict[str, Rotation],
        sides: tuple[str, ...],
    ) -> tuple[bool, bool]:
        """Solve & commit single- or dual-arm pose goals; sync unreachable/guarded targets cleanly to FK."""
        clamped = False
        guarded = False
        if len(sides) == 1:
            s = sides[0]
            q_arm, perr, rerr = self.solve_arm_ik(s, goals_pos[s], goals_rot[s])
            qs = {s: q_arm}
            perrs = {s: perr}
            rerrs = {s: rerr}
            guarded = bool(self.last_ik_status.get("collision_guarded", False))
        else:
            qs, perrs, rerrs, status = self.solve_bimanual_ik(goals_pos, goals_rot, active_sides=sides)
            guarded = bool(status.get("collision_guarded", False))

        self._ik_data.qpos[:] = self.data.qpos
        for s in sides:
            self._ik_data.qpos[self.arm_qadr[s]] = qs[s]
        mujoco.mj_kinematics(self.model, self._ik_data)

        for s in sides:
            hit_limit = perrs[s] > 0.008 or rerrs[s] > 0.12
            if hit_limit:
                clamped = True
                self.target_pos[s] = self._ik_data.site_xpos[self.site_ids[s]].copy()
                self.target_rot[s] = Rotation.from_matrix(self._ik_data.site_xmat[self.site_ids[s]].reshape(3, 3).copy())
            else:
                self.target_pos[s] = goals_pos[s].copy()
                self.target_rot[s] = goals_rot[s]
            self.arm_target_q[s] = qs[s]

        return clamped, guarded

    def _apply_mode_or_setting(self, act: str, payload: dict[str, Any]) -> tuple[str, bool] | None:
        """Handle zero-motion control-state switches (active arm, gear, frame, finger selection)."""
        req_side = str(payload.get("side", "")).lower()
        if act in ("[", "left", "side_left") or (act in ("select_side", "side") and req_side == "left"):
            self.active_side, self.control_mode = "left", "left"
            return "切换操控：左臂 + 左手 Sharpa 22-DoF（右手保持当前状态）", False
        if act in ("]", "right", "side_right") or (act in ("select_side", "side") and req_side == "right"):
            self.active_side, self.control_mode = "right", "right"
            return "切换操控：右臂 + 右手 Sharpa 22-DoF（左手保持当前状态）", False
        if act in ("\\", "both", "side_both") or (act in ("select_side", "side") and req_side == "both"):
            self.control_mode = "both"
            return "切换操控：双臂同步协同模式 (L+R)（14-DoF 防自碰 QP-IK 实时生效）", False
        if act in GEARS:
            self.gear = act
            g = GEARS[act]
            return f"步长切换：{g.label}（{int(g.pos_mm)}mm / {int(g.rot_deg)}°）", False
        if act in GEAR_BY_CODE:
            g = GEAR_BY_CODE[act]
            self.gear = g.key
            return f"步长切换：{g.label}（{int(g.pos_mm)}mm / {int(g.rot_deg)}°）", False
        if act in ("tab", "toggle_frame"):
            self.local_frame = not self.local_frame
            return f"坐标系：{'Tool 手腕局部' if self.local_frame else 'World 世界(对齐 Ego 视角)'}", False
        if act in ("select_finger", "finger"):
            f = str(payload.get("finger", "FF")).upper()
            if f in FINGER_DEFS:
                self.selected_finger = f
                return f"单指微调选中：{FINGER_DEFS[f]['label']} ({f})", False
            return f"未知手指：{f}", False
        return None

    def _apply_bimanual_span(self, narrow: bool, g: UnifiedGear) -> tuple[str, bool]:
        half = 0.5 * g.pos_m
        sign = -1.0 if narrow else +1.0
        deltas = {
            "left": np.array([0.0, sign * half, 0.0], dtype=np.float64),
            "right": np.array([0.0, -sign * half, 0.0], dtype=np.float64),
        }
        goals_pos = {}
        goals_rot = {sd: self.target_rot[sd] for sd in SIDES}
        for sd in SIDES:
            d = self.target_rot[sd].apply(deltas[sd]) if self.local_frame else deltas[sd]
            lo_ws, hi_ws = WORKSPACE_BOUNDS[sd]
            goals_pos[sd] = np.clip(self.target_pos[sd] + d, lo_ws, hi_ws)
        clamped, guarded = self._commit_pose_goals(goals_pos, goals_rot, SIDES)
        lbl = "双臂对称靠拢" if narrow else "双臂对称分开"
        suffix = "（QP-IK 防自碰保护已限位）" if (clamped and guarded) else ("（已达可达边界）" if clamped else "")
        return f"[双臂协同] {lbl} {int(g.pos_mm)}mm{suffix}", True

    def _apply_bimanual_delta(self, payload: dict[str, Any]) -> tuple[str, bool]:
        try:
            pos_deltas, rot_deltas_deg = parse_bimanual_delta_payload(payload)
        except ValueError as exc:
            return f"参数无效：{exc}", False
        goals_pos, goals_rot = {}, {}
        for sd in SIDES:
            dp = self.target_rot[sd].apply(pos_deltas[sd]) if self.local_frame else pos_deltas[sd]
            lo_ws, hi_ws = WORKSPACE_BOUNDS[sd]
            goals_pos[sd] = np.clip(self.target_pos[sd] + dp, lo_ws, hi_ws)
            dr = Rotation.from_euler("xyz", rot_deltas_deg[sd], degrees=True)
            goals_rot[sd] = (self.target_rot[sd] * dr) if self.local_frame else (dr * self.target_rot[sd])
        clamped, guarded = self._commit_pose_goals(goals_pos, goals_rot, SIDES)
        suffix = "（QP-IK 防自碰已限位）" if (clamped and guarded) else ("（已达可达边界）" if clamped else "")
        return f"[双臂协同] 同步双臂 14-DoF 增量控制完成{suffix}", True

    def _apply_translation(self, act: str, sides: tuple[str, ...], g: UnifiedGear, mode_cn: str) -> tuple[str, bool]:
        axis, lbl = TRANSLATION_KEY_SPECS[act]
        delta_raw = np.asarray(axis, dtype=np.float64) * g.pos_m
        goals_pos = {sd: self.target_pos[sd] for sd in SIDES}
        goals_rot = {sd: self.target_rot[sd] for sd in SIDES}
        for sd in sides:
            d = self.target_rot[sd].apply(delta_raw) if self.local_frame else delta_raw
            lo_ws, hi_ws = WORKSPACE_BOUNDS[sd]
            goals_pos[sd] = np.clip(self.target_pos[sd] + d, lo_ws, hi_ws)
        clamped, guarded = self._commit_pose_goals(goals_pos, goals_rot, sides)
        suffix = "（QP-IK 防自碰已拦截）" if (clamped and guarded) else ("（已达可达边界）" if clamped else "")
        return f"[{mode_cn}] {lbl} {int(g.pos_mm)}mm{suffix}", True

    def _apply_rotation(self, act: str, sides: tuple[str, ...], g: UnifiedGear, mode_cn: str) -> tuple[str, bool]:
        axis, lbl = ROTATION_KEY_SPECS[act]
        dr = Rotation.from_rotvec(np.asarray(axis, dtype=np.float64) * np.deg2rad(g.rot_deg))
        goals_pos = {sd: self.target_pos[sd] for sd in SIDES}
        goals_rot = {sd: self.target_rot[sd] for sd in SIDES}
        for sd in sides:
            goals_rot[sd] = (self.target_rot[sd] * dr) if self.local_frame else (dr * self.target_rot[sd])
        clamped, guarded = self._commit_pose_goals(goals_pos, goals_rot, sides)
        suffix = "（QP-IK 防自碰已拦截）" if (clamped and guarded) else ("（已达关节限位）" if clamped else "")
        return f"[{mode_cn}] 转腕 {lbl} {int(g.rot_deg)}°{suffix}", True

    def _apply_hand_command(
        self, act: str, payload: dict[str, Any], sides: tuple[str, ...], g: UnifiedGear, mode_cn: str
    ) -> tuple[str, bool] | None:
        """Handle unified hand presets (Y/7/8/9/0), continuous curl (Z/X), and single-finger trim (F/G/R/T)."""
        pname = resolve_preset_name(str(payload.get("preset", ""))) if act == "preset" else resolve_preset_name(act)
        if pname is not None:
            for sd in sides:
                self.preset[sd] = pname
                self.curl[sd] = float(HAND_PRESETS[pname]["default_curl"])
                self.finger_trim[sd] = np.zeros(22, dtype=np.float64)
                self.hand_target_q[sd] = self.compute_hand_target(sd)
            return f"[{mode_cn}] 切换手型：{HAND_PRESETS[pname]['label']}", True

        if act in ("z", "loosen", "x", "tighten"):
            loosen = act in ("z", "loosen")
            delta = -g.curl_step if loosen else +g.curl_step
            for sd in sides:
                self.curl[sd] = float(np.clip(self.curl[sd] + delta, 0.0, 1.0))
                self.hand_target_q[sd] = self.compute_hand_target(sd)
            pct = int(round(self.curl[self.active_side] * 100))
            return f"[{mode_cn}] {'放松' if loosen else '收紧'}手指（{pct}%）", True

        if act in ("f", "g", "r", "t"):
            fdef = FINGER_DEFS[self.selected_finger]
            for sd in sides:
                if act in ("f", "g"):
                    d = -g.trim_rad if act == "f" else +g.trim_rad
                    for idx in fdef["flex"]:
                        self.finger_trim[sd][idx] = float(np.clip(self.finger_trim[sd][idx] + d, -0.7, 0.7))
                else:
                    d = +g.trim_rad if act == "r" else -g.trim_rad
                    idx = fdef["abd"]
                    self.finger_trim[sd][idx] = float(np.clip(self.finger_trim[sd][idx] + d, -0.35, 0.35))
                self.hand_target_q[sd] = self.compute_hand_target(sd)
            return f"[{mode_cn}] 单指微调 {fdef['label']} ({act.upper()})", True
        return None

    def apply_action(self, action: str, payload: dict[str, Any] | None = None) -> tuple[str, bool]:
        """Apply one unified discrete command to left, right, or synchronized both arms/hands."""
        payload = payload or {}
        act = action.strip().lower()

        setting_res = self._apply_mode_or_setting(act, payload)
        if setting_res is not None:
            return setting_res

        sides = self.active_sides()
        mode_cn = CONTROL_MODE_LABELS[self.control_mode]
        g = GEARS[self.gear]

        if act in ("n", "bimanual_narrow", "narrow", "m", "bimanual_widen", "widen"):
            return self._apply_bimanual_span(act in ("n", "bimanual_narrow", "narrow"), g)
        if act == "bimanual_delta":
            return self._apply_bimanual_delta(payload)
        if act in TRANSLATION_KEY_SPECS:
            return self._apply_translation(act, sides, g, mode_cn)
        if act in ROTATION_KEY_SPECS:
            return self._apply_rotation(act, sides, g, mode_cn)

        hand_res = self._apply_hand_command(act, payload, sides, g, mode_cn)
        if hand_res is not None:
            return hand_res
        return f"未知动作：{action}", False

    def snapshot(self) -> dict[str, Any]:
        return {
            "control_mode": self.control_mode,
            "active_side": self.active_side,
            "gear": self.gear,
            "local_frame": self.local_frame,
            "selected_finger": self.selected_finger,
            "preset": dict(self.preset),
            "curl": dict(self.curl),
            "finger_trim": {s: self.finger_trim[s].copy() for s in SIDES},
            "target_pos": {s: self.target_pos[s].copy() for s in SIDES},
            "target_rot": {s: self.target_rot[s].as_quat().copy() for s in SIDES},
            "arm_target_q": {s: self.arm_target_q[s].copy() for s in SIDES},
            "hand_target_q": {s: self.hand_target_q[s].copy() for s in SIDES},
        }

    def restore(self, snap: dict[str, Any]) -> None:
        self.active_side = snap["active_side"]
        self.control_mode = snap.get("control_mode", self.active_side)
        self.gear = snap["gear"]
        self.local_frame = snap["local_frame"]
        self.selected_finger = snap["selected_finger"]
        self.preset = dict(snap["preset"])
        self.curl = dict(snap["curl"])
        self.finger_trim = {s: snap["finger_trim"][s].copy() for s in SIDES}
        self.target_pos = {s: snap["target_pos"][s].copy() for s in SIDES}
        self.target_rot = {s: Rotation.from_quat(snap["target_rot"][s]) for s in SIDES}
        self.arm_target_q = {s: snap["arm_target_q"][s].copy() for s in SIDES}
        self.hand_target_q = {s: snap["hand_target_q"][s].copy() for s in SIDES}

    def telemetry(self) -> dict[str, Any]:
        s = self.active_side
        sid = self.site_ids[s]
        pos = self.data.site_xpos[sid]
        rpy = Rotation.from_matrix(self.data.site_xmat[sid].reshape(3, 3)).as_euler("xyz", degrees=True)
        g = GEARS[self.gear]
        return {
            "action_spec_version": ACTION_SPEC_VERSION,
            "robot": "Unitree H2 (2×7-DoF) + Dual Sharpa Wave (2×22-DoF)",
            "control_mode": self.control_mode,
            "control_mode_label": CONTROL_MODE_LABELS[self.control_mode],
            "active_side": s,
            "active_side_label": CONTROL_MODE_LABELS[self.control_mode] if self.control_mode == "both" else ("左手 (L)" if s == "left" else "右手 (R)"),
            "gear": self.gear,
            "gear_code": g.code,
            "gear_label": g.label,
            "local_frame": self.local_frame,
            "frame_mode": "tool" if self.local_frame else "world",
            "frame_label": "Tool" if self.local_frame else "World",
            "preset": self.preset[s],
            "preset_label": HAND_PRESETS[self.preset[s]]["label"],
            "presets_by_side": dict(self.preset),
            "curl_pct": int(round(self.curl[s] * 100)),
            "selected_finger": self.selected_finger,
            "pos_xyz_mm": [round(float(v) * 1000.0, 1) for v in pos],
            "rot_rpy_deg": [round(float(v), 1) for v in rpy],
            "both_pos_xyz_mm": {
                sd: [round(float(v) * 1000.0, 1) for v in self.data.site_xpos[self.site_ids[sd]]] for sd in SIDES
            },
            "ik_status": dict(self.last_ik_status),
        }
