"""14-DoF Bimanual Collision-Avoidance QP-IK, Tactile Slip-Guard, and Zero-Privilege GraspQP Motion for Isaac Lab."""
from __future__ import annotations

from typing import Any, Callable, Literal, Optional

import numpy as np
from scipy.spatial.transform import Rotation

from ..bimanual_ik import H2_BODY_OBSTACLES, CollisionSphere, solve_bimanual_qp_ik_step
from ..rgbd_perception import surface_distances_to_points
from ..robot import GRASP_SITE_LOCAL, SIDES
from .config import quat_wxyz_to_rot


def solve_bimanual_qp_ik_step_for_env(
    env: Any,
    goals_pos: dict[str, np.ndarray],
    goals_rot: dict[str, Rotation],
    active_sides: tuple[str, ...] = SIDES,
    damping: float = 0.055,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """One coupled 14-DoF Bimanual Collision-Avoidance QP-IK step (arm-arm & arm-torso safe)."""
    jac_all = env.robot.root_physx_view.get_jacobians()[0].cpu().numpy().astype(np.float64)
    body_pos_all = env.robot.data.body_pos_w[0].cpu().numpy().astype(np.float64)
    body_quat_all = env.robot.data.body_quat_w[0].cpu().numpy().astype(np.float64)
    q_all = env.robot.data.joint_pos[0].cpu().numpy().astype(np.float64)

    q_cur: dict[str, np.ndarray] = {}
    q_lo: dict[str, np.ndarray] = {}
    q_hi: dict[str, np.ndarray] = {}
    J_site: dict[str, np.ndarray] = {}
    dx_site: dict[str, np.ndarray] = {}
    spheres: dict[str, list[CollisionSphere]] = {"left": [], "right": []}

    for side in SIDES:
        a_idx = env.arm_idx[side]
        q_cur[side] = q_all[a_idx]
        q_lo[side] = env.q_lo[a_idx] + 0.03
        q_hi[side] = env.q_hi[a_idx] - 0.03

        p_palm = body_pos_all[env.palm_body_idx[side]]
        r_palm = quat_wxyz_to_rot(body_quat_all[env.palm_body_idx[side]])
        r_vec = r_palm.apply(GRASP_SITE_LOCAL[side])
        p_cur = p_palm + r_vec

        if side in active_sides:
            e_pos = goals_pos[side] - p_cur
            e_rot = (goals_rot[side] * r_palm.inv()).as_rotvec()
            p_norm = float(np.linalg.norm(e_pos))
            if p_norm > 0.075:
                e_pos = e_pos * (0.075 / p_norm)
            r_norm = float(np.linalg.norm(e_rot))
            if r_norm > 0.30:
                e_rot = e_rot * (0.30 / r_norm)
            dx_site[side] = np.concatenate([e_pos * 1.45, e_rot * 1.05])
        else:
            dx_site[side] = np.zeros(6, dtype=np.float64)

        jac_arm = jac_all[env.palm_jac_idx[side]][:, a_idx]
        rx, ry, rz = r_vec
        skew_r = np.array([[0.0, -rz, ry], [rz, 0.0, -rx], [-ry, rx, 0.0]], dtype=np.float64)
        J_g = np.vstack([jac_arm[:3, :] - skew_r @ jac_arm[3:, :], jac_arm[3:, :]])
        J_site[side] = J_g

        for bn, bidx, jidx, rad in env.collision_link_specs.get(side, ()):
            spheres[side].append(
                CollisionSphere(
                    name=bn,
                    side=side,
                    pos_w=body_pos_all[bidx],
                    radius_m=rad,
                    jac_lin=jac_all[jidx, :3, :][:, a_idx],
                )
            )
        spheres[side].append(
            CollisionSphere(
                name=f"{side}_grasp_site",
                side=side,
                pos_w=p_cur,
                radius_m=0.048,
                jac_lin=J_g[:3, :],
            )
        )

    freeze_left = "left" not in active_sides
    freeze_right = "right" not in active_sides
    res = solve_bimanual_qp_ik_step(
        q_left=q_cur["left"],
        q_right=q_cur["right"],
        q_lo_left=q_lo["left"],
        q_hi_left=q_hi["left"],
        q_lo_right=q_lo["right"],
        q_hi_right=q_hi["right"],
        q_rest_left=env._ready_arm_q["left"],
        q_rest_right=env._ready_arm_q["right"],
        J_left_6x7=J_site["left"],
        J_right_6x7=J_site["right"],
        dx_left_6=dx_site["left"],
        dx_right_6=dx_site["right"],
        w_left=1.0 if not freeze_left else 0.0,
        w_right=1.0 if not freeze_right else 0.0,
        rot_weight=0.78,
        damping=damping,
        null_gain=0.06,
        max_step_rad=0.14,
        left_spheres=spheres["left"],
        right_spheres=spheres["right"],
        body_obstacles=H2_BODY_OBSTACLES,
        freeze_left=freeze_left,
        freeze_right=freeze_right,
    )

    q_next = {
        "left": env.arm_q_cmd["left"].copy() if freeze_left else np.clip(q_cur["left"] + res.dq_left, q_lo["left"], q_hi["left"]),
        "right": env.arm_q_cmd["right"].copy() if freeze_right else np.clip(q_cur["right"] + res.dq_right, q_lo["right"], q_hi["right"]),
    }
    status = {
        "solver": "bimanual_qp_ik_14dof",
        "active_sides": list(active_sides),
        "collision_guarded": bool(res.collision_guarded),
        "active_constraints": int(res.active_collision_constraints),
        "min_arm_arm_mm": float(res.min_arm_arm_mm),
        "min_arm_torso_mm": float(res.min_arm_torso_mm),
    }
    env.last_ik_status = status
    return q_next, status


def move_arms_to_targets(
    env: Any,
    goals_pos: dict[str, np.ndarray],
    goals_rot: dict[str, Rotation],
    active_sides: tuple[str, ...],
    substeps: int = 8,
    on_frame: Optional[Callable[[], None]] = None,
    guard_collision: bool = True,
) -> bool:
    """Drive ONE or BOTH H2 7-DoF arms smoothly via coupled 14-DoF collision-avoidance QP-IK."""
    clipped_pos: dict[str, np.ndarray] = {}
    p0: dict[str, np.ndarray] = {}
    r0: dict[str, Rotation] = {}
    moving_down: dict[str, bool] = {}
    base_deflect: dict[str, np.ndarray] = {}

    for side in SIDES:
        p_cur, r_cur = env.get_grasp_pose_w(side)
        p0[side] = p_cur
        r0[side] = r_cur
        if side in active_sides:
            ws_lo, ws_hi = env.WORKSPACE_BOUNDS[side]
            clipped_pos[side] = np.clip(goals_pos[side], ws_lo, ws_hi)
            moving_down[side] = float(clipped_pos[side][2] - p_cur[2]) < -0.002
            q_h0 = env.robot.data.joint_pos[0, env.hand_idx[side]].cpu().numpy().astype(np.float64)
            base_deflect[side] = np.abs(env.hand_q_cmd[side] - q_h0)
        else:
            clipped_pos[side] = env.target_pos[side]
            moving_down[side] = False

    halted = False
    any_qp_guarded = False
    flex_indices = [0, 2, 4, 5, 7, 8, 9, 11, 12, 13, 15, 16, 18, 20, 21]
    n_iter = max(int(substeps), 8)

    for k in range(1, n_iter + 1):
        alpha = min(1.0, k / max(n_iter - 3, 1))
        step_pos: dict[str, np.ndarray] = {}
        step_rot: dict[str, Rotation] = {}
        for side in SIDES:
            if side in active_sides:
                step_pos[side] = (1.0 - alpha) * p0[side] + alpha * clipped_pos[side]
                d_rot = (goals_rot[side] * r0[side].inv()).as_rotvec() * alpha
                step_rot[side] = Rotation.from_rotvec(d_rot) * r0[side]
            else:
                step_pos[side] = env.target_pos[side]
                step_rot[side] = env.target_rot[side]

        q_next, ik_st = env._solve_bimanual_qp_ik_step(step_pos, step_rot, active_sides=active_sides, damping=0.042)
        if ik_st.get("collision_guarded"):
            any_qp_guarded = True
        for side in active_sides:
            if np.all(np.isfinite(q_next[side])):
                env.arm_q_cmd[side] = q_next[side]
        env._apply_targets_and_step(n_steps=3)

        if guard_collision and k >= 1:
            for side in active_sides:
                tips_z = env.robot.data.body_pos_w[0, env.all_tip_body_idxs[side], 2].cpu().numpy()
                min_tip_z = float(np.min(tips_z))
                if moving_down[side] and min_tip_z < 0.006:
                    halted = True

                h_idx = env.hand_idx[side]
                q_h_meas = env.robot.data.joint_pos[0, h_idx].cpu().numpy().astype(np.float64)
                extra_deflect = np.maximum(0.0, np.abs(env.hand_q_cmd[side] - q_h_meas) - base_deflect[side])
                max_finger_deflect = float(np.max(extra_deflect[flex_indices]))
                if env.preset[side] == "poke" and min_tip_z > 0.025:
                    deflect_lim = 0.40
                elif env.preset[side] == "hook":
                    deflect_lim = 0.28
                else:
                    deflect_lim = 0.105
                if not env.slip_guard_active[side] and max_finger_deflect > deflect_lim:
                    halted = True

                q_a_meas = env.robot.data.joint_pos[0, env.arm_idx[side]].cpu().numpy().astype(np.float64)
                arm_lag = float(np.max(np.abs(env.arm_q_cmd[side] - q_a_meas)))
                if arm_lag > 0.24 and not (env.preset[side] == "poke" and min_tip_z > 0.025):
                    halted = True

            if halted:
                for side in active_sides:
                    env.arm_q_cmd[side] = env.robot.data.joint_pos[0, env.arm_idx[side]].cpu().numpy().astype(np.float64)
                env._apply_targets_and_step(n_steps=3)
                break

    qp_guarded = bool(any_qp_guarded or getattr(env, "last_ik_status", {}).get("collision_guarded", False))
    if isinstance(getattr(env, "last_ik_status", None), dict):
        env.last_ik_status["collision_guarded"] = qp_guarded
    for side in active_sides:
        p_end, r_end = env.get_grasp_pose_w(side)
        if halted or qp_guarded:
            env.target_pos[side] = p_end.copy()
            env.target_rot[side] = r_end
        else:
            env.target_pos[side] = np.where(np.abs(p_end - clipped_pos[side]) < 0.035, clipped_pos[side], p_end)
            env.target_rot[side] = (
                goals_rot[side]
                if np.linalg.norm((goals_rot[side] * r_end.inv()).as_rotvec()) < 0.20
                else r_end
            )
    return halted


def sense_tactile_contacts(env: Any, side: str, min_force_n: float = 0.05) -> list[str]:
    """Zero-privilege PhysX tactile contact sensing on the 5 Sharpa finger chains."""
    sensors = getattr(env, "hand_contact_sensors", None)
    if not sensors or side not in sensors or sensors[side] is None:
        return []
    forces = sensors[side].data.net_forces_w[0].cpu().numpy().astype(np.float64)
    tips_z = env.robot.data.body_pos_w[0, env.all_tip_body_idxs[side], 2].cpu().numpy().astype(np.float64)
    codes = ("TH", "FF", "MF", "RF", "LF")
    active: list[str] = []
    for i, fcode in enumerate(codes):
        idxs = env.tactile_sensor_idxs.get(side, {}).get(fcode, [])
        if not idxs:
            continue
        f_sum = forces[idxs].sum(axis=0)
        f_mag = float(np.linalg.norm(f_sum))
        f_xy = float(np.linalg.norm(f_sum[:2]))
        if f_xy >= min_force_n * 0.7 or (tips_z[i] >= 0.014 and f_mag >= min_force_n):
            active.append(fcode)
    return active


def tick_slip_guard(env: Any) -> None:
    """Zero-privilege per-hand tactile + proprioceptive Slip-Guard with real drop detection."""
    for side in SIDES:
        locked = env.locked_hand_q[side]
        if not env.slip_guard_active[side] or locked is None:
            continue
        tactile_fingers = env._sense_tactile_contacts(side, min_force_n=0.05)
        aperture_mm = env._tip_aperture_mm(side, active_fingers=tactile_fingers)
        if env.preset[side] == "hook":
            still_gripping = len(tactile_fingers) >= 1
        else:
            has_opposing = ("TH" in tactile_fingers) and any(f != "TH" for f in tactile_fingers)
            still_gripping = has_opposing and (aperture_mm >= 18.0)
        if not still_gripping:
            env._lost_contact_steps[side] += 1
            if env._lost_contact_steps[side] >= env.DROP_CONTACT_LOSS_STEPS:
                env._clear_grasp_state(side, status_text="物体已脱手（已解除防滑）", keep_solver_ok=True)
                continue
        else:
            env._lost_contact_steps[side] = 0
            env.holding[side] = True

        h_idx = env.hand_idx[side]
        q_meas = env.robot.data.joint_pos[0, h_idx].cpu().numpy().astype(np.float64)
        lag = locked - q_meas
        env.hand_q_cmd[side] = np.clip(
            locked + np.where(lag > 0.015, 0.02, 0.0),
            env.q_lo[h_idx],
            env.q_hi[h_idx],
        )


def smart_grasp_single(
    env: Any,
    s: Literal["left", "right"],
    on_frame: Optional[Callable[[], None]] = None,
) -> str:
    """Zero-privilege ETH RSL GraspQP 22-DoF fixed-wrist grasp on one Sharpa hand from onboard RGB-D."""
    side_cn = "左手" if s == "left" else "右手"
    if env.preset[s] == "poke":
        return f"{side_cn}当前为【食指按压】手型，请先切换到【五指握/二指捏/勾握】再抓取！"

    env._clear_grasp_state(s)

    p_palm_w, r_palm_w = env._get_palm_pose_w(s)
    h_idx = env.hand_idx[s]
    q_cur = env.robot.data.joint_pos[0, h_idx].cpu().numpy().astype(np.float64)
    cams = env.get_depth_observations()
    self_caps = env.get_robot_self_capsules(s)

    res = env.hand_cerebellum.solve_grasp_from_rgbd(
        side=s,
        palm_pos_w=p_palm_w,
        palm_rot_w=r_palm_w,
        q_cur_canon=q_cur,
        cameras=cams,
        self_capsules=self_caps,
        mode=env.preset[s],
        table_z_w=None,
    )

    if not res.success or res.q_contact is None or res.q_hold is None or res.q_pregrasp is None:
        env.curl[s] = 0.05
        env.hand_q_cmd[s] = env._compute_hand_targets(s, env.preset[s], env.curl[s])
        env._apply_targets_and_step(n_steps=12)
        env._clear_grasp_state(s, status_text="GraspQP 拒抓（请对准）")
        return res.message

    env.solver_ok[s] = True
    lo_h, hi_h = env.q_lo[h_idx], env.q_hi[h_idx]
    q_pre = np.clip(res.q_pregrasp, lo_h, hi_h)
    q_cnt = np.clip(res.q_contact, lo_h, hi_h)
    q_hld = np.clip(res.q_hold, lo_h, hi_h)

    q_start = env.hand_q_cmd[s].copy()
    for target_q, n_interp in ((q_pre, 6), (q_cnt, 10), (q_hld, 8)):
        for k in range(1, n_interp + 1):
            a = k / float(n_interp)
            env.hand_q_cmd[s] = (1.0 - a) * q_start + a * target_q
            env._apply_targets_and_step(n_steps=3)
        q_start = target_q
        if on_frame is not None:
            on_frame()
    env._apply_targets_and_step(n_steps=16)

    tactile_fingers = env._sense_tactile_contacts(s, min_force_n=0.05)
    tips_w = env.robot.data.body_pos_w[0, env.all_tip_body_idxs[s]].cpu().numpy().astype(np.float64)
    codes = ("TH", "FF", "MF", "RF", "LF")
    perceived_pts = res.perceived_points_w
    if perceived_pts is not None and len(perceived_pts) > 0:
        surf_dists = surface_distances_to_points(tips_w, perceived_pts)
        tol = 0.028 if env.preset[s] == "hook" else 0.026
        perceived_fingers = [codes[i] for i in range(5) if float(surf_dists[i]) <= tol]
        # Require exact finger-level intersection: the SAME fingers must have BOTH tactile force AND RGB-D surface proximity!
        verified_fingers = [f for f in tactile_fingers if f in perceived_fingers]
    else:
        perceived_fingers = list(tactile_fingers)
        verified_fingers = list(tactile_fingers)

    # Compute opposing span strictly across verified fingers (NEVER borrow a non-contacting hovering finger!)
    aperture_mm = env._tip_aperture_mm(s, active_fingers=verified_fingers)

    if env.preset[s] == "hook":
        contact_valid = len(verified_fingers) >= 1
    else:
        has_opposing_verified = ("TH" in verified_fingers) and any(f != "TH" for f in verified_fingers)
        contact_valid = has_opposing_verified and aperture_mm >= 24.0

    if not contact_valid:
        env.curl[s] = 0.05
        env.hand_q_cmd[s] = env._compute_hand_targets(s, env.preset[s], env.curl[s])
        env._apply_targets_and_step(n_steps=12)
        env._clear_grasp_state(
            s,
            status_text=f"未检测到有效触觉接触 ({len(verified_fingers)}指交集·{aperture_mm:.0f}mm)",
            keep_solver_ok=True,
        )
        return (
            f"GraspQP {side_cn} 已求解(solver_ok)但未检测到有效物理触觉接触"
            f"（触觉={tactile_fingers}，近感知面={perceived_fingers}，交集={verified_fingers}，指距 {aperture_mm:.0f}mm），"
            f"已自动张开，请略微下降/居中对准后重抓！"
        )

    env.contact_ok[s] = True
    env.holding[s] = True
    env.held_object[s] = res.target_object or "perceived_object"
    env._lost_contact_steps[s] = 0
    env.locked_hand_q[s] = env.hand_q_cmd[s].copy()
    env.slip_guard_active[s] = True
    env.curl[s] = 0.65
    env.grasp_status[s] = f"GraspQP RGB-D ✓ ({len(verified_fingers)}指验证·E_fc={res.e_fc:.2f})"
    return (
        f"GraspQP {side_cn} 零特权 RGB-D 力封闭抓稳 ✓（{env.held_object[s]} · 触觉∩表面 {len(verified_fingers)}指 · "
        f"E_fc={res.e_fc:.2f} · 贴面 {res.e_dis_mm:.1f}mm · 穿模 {res.e_pen_mm:.1f}mm · "
        f"感知 {res.perception_ms:.0f}ms / 总计 {res.solve_ms:.0f}ms）"
    )


def smooth_release(
    env: Any,
    side: Optional[str] = None,
    on_frame: Optional[Callable[[], None]] = None,
) -> str:
    """Unified smooth in-place release (supports single hand or synchronized both hands)."""
    sides = (side,) if side is not None else env.active_sides()
    start_curls: dict[str, float] = {}
    for s in sides:
        env._clear_grasp_state(s)
        start_curls[s] = env.curl[s]
    for k in range(1, 11):
        a = k / 10.0
        for s in sides:
            env.curl[s] = start_curls[s] * (1.0 - a) + 0.05 * a
            env.hand_q_cmd[s] = env._compute_hand_targets(s, env.preset[s], env.curl[s])
        env._apply_targets_and_step(n_steps=2)
        if on_frame is not None and k % 5 == 0:
            on_frame()
    for s in sides:
        env.grasp_status[s] = "已松手 (待命)"
    if len(sides) == 2:
        return "[双臂协同] 左右双手已原地柔顺松手"
    side_cn = "左手" if sides[0] == "left" else "右手"
    return f"[{side_cn}] 五指已原地柔顺松手"
