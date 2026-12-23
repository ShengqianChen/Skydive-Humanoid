"""MuJoCo Dual-Hand Sharpa Wave 22-DoF Cerebellum powered by open-source ETH RSL GraspQP.

Both Left and Right Sharpa Wave 22-DoF hands on Unitree H2 use ``leggedrobotics/graspqp``
(GPU Warp SDF + qpth Force-Closure QP) with a fixed wrist during grasping. Placement and alignment also use arm IK.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Sequence

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from ..rgbd_perception import surface_distances_to_points
from ..robot import SIDES

_FINGER_IDX = {"TH": 0, "FF": 1, "MF": 2, "RF": 3, "LF": 4}

if TYPE_CHECKING:
    from ..envs.base import BaseDexterousTask


class SharpaCerebellum:
    """Dual-hand GPU GraspQP cerebellum + per-hand Slip-Guard for MuJoCo Unitree H2 + Dual Sharpa."""

    DROP_CONTACT_LOSS_TICKS = 8  # 0.16s continuous zero contact -> genuinely dropped

    def __init__(self, env: BaseDexterousTask, device: str = "cuda:0") -> None:
        from ..graspqp_hand import DualSharpaGraspQPCerebellum

        self.env = env
        self.dual_graspqp = DualSharpaGraspQPCerebellum(device=device, batch_size=12, friction=0.65)
        self._init_state()
        # Zero privilege: NEVER register simulator scene CAD meshes! Warm up generic kernels only.
        self.dual_graspqp.warmup()

    def _init_state(self) -> None:
        self.slip_guard_active: dict[str, bool] = {"left": False, "right": False}
        self.locked_hand_q: dict[str, np.ndarray | None] = {"left": None, "right": None}
        self.mode_label: dict[str, str] = {"left": "待命", "right": "待命"}
        self.solver_ok: dict[str, bool] = {"left": False, "right": False}
        self.contact_ok: dict[str, bool] = {"left": False, "right": False}
        self.holding: dict[str, bool] = {"left": False, "right": False}
        self.held_object: dict[str, str | None] = {"left": None, "right": None}
        self._lost_contact_ticks: dict[str, int] = {"left": 0, "right": 0}

    def reset(self) -> None:
        for s in SIDES:
            self.slip_guard_active[s] = False
            self.locked_hand_q[s] = None
            self.mode_label[s] = "GraspQP 22-DoF 待命"
            self.solver_ok[s] = False
            self.contact_ok[s] = False
            self.holding[s] = False
            self.held_object[s] = None
            self._lost_contact_ticks[s] = 0
            self.dual_graspqp.hand(s).reset_telemetry()

    def release_guard(self, side: str) -> None:
        """Return just this hand to manual control without changing the opposite grip."""
        self.slip_guard_active[side] = False
        self.locked_hand_q[side] = None
        self.holding[side] = False
        self.contact_ok[side] = False
        self.held_object[side] = None
        self._lost_contact_ticks[side] = 0
        self.mode_label[side] = "手动控指"

    def _contacting_fingers(self, side: str) -> list[str]:
        contacts = self.env.sense_contacts(side)
        return [f for f, v in contacts.items() if v == "object"]

    def _fingertip_positions_w(self, side: str) -> np.ndarray | None:
        p = self.env.controller.prefix
        names = (
            f"{p}{side}_thumb_DP",
            f"{p}{side}_index_DP",
            f"{p}{side}_middle_DP",
            f"{p}{side}_ring_DP",
            f"{p}{side}_pinky_DP",
        )
        bids = [mujoco.mj_name2id(self.env.model, mujoco.mjtObj.mjOBJ_BODY, n) for n in names]
        if any(b < 0 for b in bids):
            return None
        return np.stack([self.env.data.xpos[b].copy() for b in bids], axis=0)

    def _tip_span_mm(self, side: str, active_fingers: Sequence[str] | None = None) -> float | None:
        tips = self._fingertip_positions_w(side)
        if tips is None:
            return None
        if active_fingers is None:
            th, ff, mf = tips[0], tips[1], tips[2]
            return float(max(np.linalg.norm(th - ff), np.linalg.norm(th - mf)) * 1000.0)
        if "TH" not in active_fingers:
            return 0.0
        opposing = [f for f in active_fingers if f != "TH" and f in _FINGER_IDX]
        if not opposing:
            return 0.0
        th = tips[0]
        return float(max(np.linalg.norm(th - tips[_FINGER_IDX[f]]) for f in opposing) * 1000.0)

    def _is_opposing_hold(
        self,
        fingers: list[str],
        mode: str,
        span_mm: float | None,
        is_initial: bool = False,
    ) -> bool:
        """Unified opposing-contact hold verification matching Isaac Lab (requires TH + non-TH except hook)."""
        if mode == "hook":
            return len(fingers) >= 1
        has_opposing = ("TH" in fingers) and any(f != "TH" for f in fingers)
        if not has_opposing:
            return False
        if span_mm is None:
            return True
        if is_initial:
            min_span = 16.0 if self.env.task_id == "stand_pin" else 24.0
        else:
            min_span = 14.0 if self.env.task_id == "stand_pin" else 18.0
        return span_mm >= min_span

    def tick_reflex(self) -> None:
        """50 Hz per-hand Slip-Guard with opposing-contact drop-detection."""
        ctrl = self.env.controller
        for s in SIDES:
            if not self.slip_guard_active[s] or self.locked_hand_q[s] is None:
                continue
            cfingers = self._contacting_fingers(s)
            span_mm = self._tip_span_mm(s, active_fingers=cfingers)
            still_holding = self._is_opposing_hold(cfingers, ctrl.preset[s], span_mm, is_initial=False)
            if not still_holding:
                self._lost_contact_ticks[s] += 1
                if self._lost_contact_ticks[s] >= self.DROP_CONTACT_LOSS_TICKS:
                    self.slip_guard_active[s] = False
                    self.locked_hand_q[s] = None
                    self.holding[s] = False
                    self.contact_ok[s] = False
                    self.held_object[s] = None
                    self._lost_contact_ticks[s] = 0
                    self.mode_label[s] = "物体已脱手（已解除防滑）"
                    continue
            else:
                self._lost_contact_ticks[s] = 0
                self.holding[s] = True

            q_meas = self.env.data.qpos[ctrl.hand_qadr[s]]
            q_lock = self.locked_hand_q[s]
            lag = q_lock - q_meas
            # Gentle overdrive only on fingers experiencing inward slip/resistance
            q_cmd = np.clip(
                q_lock + np.where(lag > 0.015, 0.025, 0.0),
                ctrl.hand_low[s],
                ctrl.hand_high[s],
            )
            ctrl.hand_target_q[s] = q_cmd

    def smart_grasp(self, side: str | None = None) -> str:
        """Solve & execute a fixed-wrist 22-DoF GraspQP Force-Closure grasp with 3-stage verification."""
        ctrl = self.env.controller
        if side is None and ctrl.control_mode == "both":
            msgs = [self._smart_grasp_single(sd) for sd in SIDES]
            return " | ".join(msgs)
        return self._smart_grasp_single(side or ctrl.active_side)

    def _smart_grasp_single(self, s: str) -> str:
        ctrl = self.env.controller
        side_cn = "左手" if s == "left" else "右手"
        if ctrl.preset[s] == "poke":
            return f"{side_cn}当前为【食指按压】手型，请先切换到【五指握/二指捏/勾握】再抓取！"

        self.release_guard(s)
        self.solver_ok[s] = False

        p_palm, r_palm = ctrl.get_palm_pose(s)
        q_cur = self.env.data.qpos[ctrl.hand_qadr[s]].copy()
        cams = self.env.get_depth_observations()
        self_caps = self.env.get_robot_self_capsules(s)
        mode = ctrl.preset[s]

        res = self.dual_graspqp.solve_grasp_from_rgbd(
            side=s,
            palm_pos_w=p_palm,
            palm_rot_w=r_palm,
            q_cur_canon=q_cur,
            cameras=cams,
            self_capsules=self_caps,
            mode=mode,
            table_z_w=None,
        )

        if not res.success or res.q_pregrasp is None or res.q_contact is None or res.q_hold is None:
            ctrl.curl[s] = 0.05
            ctrl.hand_target_q[s] = ctrl.compute_hand_target(s, curl=0.05)
            ctrl.write_all_ctrl()
            self.env._step_raw_physics(10)
            self.mode_label[s] = "GraspQP 拒抓（请对准）"
            return res.message

        self.solver_ok[s] = True
        lo_h, hi_h = ctrl.hand_low[s], ctrl.hand_high[s]
        q_pre = np.clip(res.q_pregrasp, lo_h, hi_h)
        q_cnt = np.clip(res.q_contact, lo_h, hi_h)
        q_hld = np.clip(res.q_hold, lo_h, hi_h)

        # Open the envelope, wrap to contact, then apply normal preload.
        for target, steps in ((q_pre, 6), (q_cnt, 10), (q_hld, 8)):
            self._move_hand(s, target, steps)
        self.env._step_raw_physics(12)

        # Stage 2: Unified finger-level intersection (physical contact ∩ perceived RGB-D target surface) + verified-only span!
        cfingers = self._contacting_fingers(s)
        tips_w = self._fingertip_positions_w(s)
        perceived_pts = getattr(res, "perceived_points_w", None)
        codes = ("TH", "FF", "MF", "RF", "LF")
        if tips_w is not None and perceived_pts is not None and len(perceived_pts) > 0:
            surf_dists = surface_distances_to_points(tips_w, perceived_pts)
            tol = 0.028 if mode == "hook" else 0.026
            perceived_fingers = [codes[i] for i in range(5) if float(surf_dists[i]) <= tol]
            verified_fingers = [f for f in cfingers if f in perceived_fingers]
        else:
            perceived_fingers = list(cfingers)
            verified_fingers = list(cfingers)

        span_mm = self._tip_span_mm(s, active_fingers=verified_fingers)
        contact_valid = self._is_opposing_hold(verified_fingers, mode, span_mm, is_initial=True)
        span_txt = f"{span_mm:.0f}mm" if span_mm is not None else "--"

        if not contact_valid:
            ctrl.curl[s] = 0.05
            ctrl.hand_target_q[s] = ctrl.compute_hand_target(s, curl=0.05)
            ctrl.write_all_ctrl()
            self.env._step_raw_physics(10)
            self.contact_ok[s] = False
            self.holding[s] = False
            self.held_object[s] = None
            self.mode_label[s] = f"无有效物理接触 ({len(verified_fingers)}指交集 · {span_txt})"
            return (
                f"GraspQP {side_cn} 已求解但物理引擎未检测到有效接触"
                f"（接触={cfingers}，近感知面={perceived_fingers}，交集={verified_fingers}，指距 {span_txt}），"
                f"已自动张开，请微调手腕后重抓！"
            )

        self.contact_ok[s] = True
        self.holding[s] = True
        self.held_object[s] = res.target_object
        self._lost_contact_ticks[s] = 0
        self.locked_hand_q[s] = ctrl.hand_target_q[s].copy()
        self.slip_guard_active[s] = True
        ctrl.curl[s] = 0.65
        self.mode_label[s] = f"GraspQP ✓ ({len(verified_fingers)}指验证 · E_fc={res.e_fc:.2f})"
        return (
            f"GraspQP {side_cn} 22-DoF 力封闭抓稳 ✓（{res.target_object} · 触觉∩表面 {len(verified_fingers)}指 · "
            f"E_fc={res.e_fc:.2f} · 贴面 {res.e_dis_mm:.1f}mm · 穿模 {res.e_pen_mm:.1f}mm · 指距 {span_txt} · {res.solve_ms:.0f}ms）"
        )

    def _move_hand(self, side: str, target: np.ndarray, steps: int) -> None:
        ctrl = self.env.controller
        start = ctrl.hand_target_q[side].copy()
        for k in range(1, steps + 1):
            alpha = k / steps
            ctrl.hand_target_q[side] = (1.0 - alpha) * start + alpha * target
            ctrl.write_all_ctrl()
            self.env._step_raw_physics(1)

    def soft_place(self, side: str | None = None) -> str:
        """Unified smooth in-place release (matches Isaac Lab `C` verbatim — no surprise arm auto-lift!)."""
        ctrl = self.env.controller
        sides = (side,) if side is not None else ctrl.active_sides()

        starts: dict[str, np.ndarray] = {}
        targets: dict[str, np.ndarray] = {}
        for s in sides:
            self.release_guard(s)
            self.solver_ok[s] = False
            starts[s] = ctrl.hand_target_q[s].copy()
            targets[s] = ctrl.compute_hand_target(s, curl=0.05)

        for k in range(1, 11):
            alpha = k / 10.0
            for s in sides:
                ctrl.hand_target_q[s] = (1.0 - alpha) * starts[s] + alpha * targets[s]
            ctrl.write_all_ctrl()
            self.env._step_raw_physics(1)

        for s in sides:
            ctrl.curl[s] = 0.05
            self.mode_label[s] = "已柔顺松手（原地张开）"
        self.env._step_raw_physics(6)

        if len(sides) == 2:
            return "[双臂协同] 左右双手已原地柔顺松手"
        side_cn = "左手" if sides[0] == "left" else "右手"
        return f"[{side_cn}] 五指已原地柔顺松手"

    def align_upright(self, side: str | None = None) -> str:
        """Rotate active wrist(s) cleanly toward upright placement posture while preserving GraspQP hold."""
        ctrl = self.env.controller
        sides = (side,) if side is not None else ctrl.active_sides()

        p_now = {s: self.env.data.site_xpos[ctrl.site_ids[s]].copy() for s in SIDES}
        r_now = {s: Rotation.from_matrix(self.env.data.site_xmat[ctrl.site_ids[s]].reshape(3, 3).copy()) for s in SIDES}
        r_goal = {}
        drot = {}
        for s in sides:
            goal_rpy = self.env.upright_place_rpy_deg if self.slip_guard_active[s] else self.env.initial_grasp_rpy_deg
            r_goal[s] = Rotation.from_euler("xyz", goal_rpy, degrees=True)
            drot[s] = (r_goal[s] * r_now[s].inv()).as_rotvec()

        any_guarded = False
        for k in range(1, 17):
            a = k / 16.0
            if len(sides) == 1:
                s = sides[0]
                r_i = Rotation.from_rotvec(drot[s] * a) * r_now[s]
                q_i, _, _ = ctrl.solve_arm_ik(s, p_now[s], r_i, iters=30)
                if ctrl.last_ik_status.get("collision_guarded"):
                    any_guarded = True
                ctrl.arm_target_q[s] = q_i
            else:
                g_rot = {s: Rotation.from_rotvec(drot[s] * a) * r_now[s] for s in SIDES}
                qs, _, _, ik_st = ctrl.solve_bimanual_ik(p_now, g_rot, active_sides=SIDES, iters=25)
                if ik_st.get("collision_guarded"):
                    any_guarded = True
                for s in SIDES:
                    ctrl.arm_target_q[s] = qs[s]
            ctrl.write_all_ctrl()
            self.env._step_raw_physics(1)

        clamped = False
        for s in sides:
            p_end = self.env.data.site_xpos[ctrl.site_ids[s]].copy()
            r_end = Rotation.from_matrix(self.env.data.site_xmat[ctrl.site_ids[s]].reshape(3, 3).copy())
            pos_err = float(np.linalg.norm(p_now[s] - p_end))
            rot_err = float(np.linalg.norm((r_goal[s] * r_end.inv()).as_rotvec()))
            if any_guarded or pos_err > 0.012 or rot_err > 0.14:
                clamped = True
                ctrl.target_pos[s] = p_end
                ctrl.target_rot[s] = r_end
            else:
                ctrl.target_pos[s] = p_now[s]
                ctrl.target_rot[s] = r_goal[s]

        suffix = "（QP-IK 防自碰已限位）" if (clamped and any_guarded) else ("（已达关节限位）" if clamped else "")
        if len(sides) == 2:
            return f"[双臂协同] 左右手腕已平稳扶正{suffix}"
        s0 = sides[0]
        side_cn = "左手" if s0 == "left" else "右手"
        return f"[{side_cn}] 手腕已平稳{'扶正' if self.slip_guard_active[s0] else '回正'}{suffix}"

    def snapshot(self) -> dict[str, Any]:
        return {
            "slip_guard_active": dict(self.slip_guard_active),
            "locked_hand_q": {s: (None if self.locked_hand_q[s] is None else self.locked_hand_q[s].copy()) for s in SIDES},
            "mode_label": dict(self.mode_label),
            "solver_ok": dict(self.solver_ok),
            "contact_ok": dict(self.contact_ok),
            "holding": dict(self.holding),
            "held_object": dict(self.held_object),
            "lost_contact_ticks": dict(self._lost_contact_ticks),
        }

    def restore(self, snap: dict[str, Any]) -> None:
        self.slip_guard_active = dict(snap["slip_guard_active"])
        self.locked_hand_q = {s: (None if snap["locked_hand_q"][s] is None else snap["locked_hand_q"][s].copy()) for s in SIDES}
        self.mode_label = dict(snap["mode_label"])
        self.solver_ok = dict(snap.get("solver_ok", {"left": False, "right": False}))
        self.contact_ok = dict(snap.get("contact_ok", {"left": False, "right": False}))
        self.holding = dict(snap.get("holding", {"left": False, "right": False}))
        self.held_object = dict(snap.get("held_object", {"left": None, "right": None}))
        self._lost_contact_ticks = dict(snap.get("lost_contact_ticks", {"left": 0, "right": 0}))

    def telemetry(self) -> dict[str, Any]:
        s = self.env.controller.active_side
        t = dict(self.dual_graspqp.hand(s).last_telemetry)
        cf_by_side = {sd: self._contacting_fingers(sd) for sd in SIDES}
        grasp_by_side = {
            sd: {
                "solver_ok": bool(self.solver_ok[sd]),
                "contact_ok": bool(self.contact_ok[sd]),
                "holding": bool(self.holding[sd]),
                "target_object": self.held_object[sd],
                "contact_fingers": cf_by_side[sd],
            }
            for sd in SIDES
        }
        return {
            "active_side": s,
            "slip_guard": bool(self.slip_guard_active[s]),
            "slip_guard_both": dict(self.slip_guard_active),
            "mode": self.mode_label[s],
            "mode_both": dict(self.mode_label),
            "grasp_state": grasp_by_side[s],
            "grasp_state_by_side": grasp_by_side,
            **t,
        }
