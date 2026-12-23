"""Pure-NumPy 14-DoF Bimanual Collision-Avoidance QP-IK for Unitree H2 + Dual Sharpa.

Shared verbatim by BOTH MuJoCo 3.5 (`core/controller.py`) and NVIDIA Isaac Lab 2.3 (`isaac_lab/motion.py`).

Formulation (per IK iteration):
    min_{dq in R^n_act}  0.5 * dq^T H dq + g^T dq
    s.t.  lb <= dq <= ub                          (joint limits & per-step trust region)
          C_coll dq <= u_coll                     (velocity-damper self-collision barriers)

Key guarantees:
  1. Frozen arms are eliminated completely from the QP variables (7-DoF reduced problem in single-arm
     mode, 14-DoF in synchronized bimanual mode) to avoid ill-conditioned dual iterations.
  2. Collision barriers cover left-arm <-> right-arm AND arm <-> H2 torso/head capsules, and are
     activated predictively from the unconstrained step so fast approaches never jump across them.
  3. Post-solve linear residual scaling + bisection nonlinear Euclidean clearance backoff ensures
     returned joint increments are finite and collision-safe even under conflicting constraints.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np


@dataclass(frozen=True)
class CollisionSphere:
    """One active robot link/hand collision sphere with its 3x7 world linear Jacobian."""

    name: str
    side: str               # "left" | "right"
    pos_w: np.ndarray       # (3,) world coordinates in meters
    radius_m: float
    jac_lin: np.ndarray     # (3, 7) linear Jacobian w.r.t. this side's 7 arm joints


@dataclass(frozen=True)
class StaticObstacleCapsule:
    """Static torso/head capsule segment in world frame (pelvis is fixed at [0, 0, -0.02] in workbench coords)."""

    name: str
    p0: np.ndarray          # (3,) segment start (meters)
    p1: np.ndarray          # (3,) segment end (meters)
    radius_m: float


# Unitree H2 standing torso + head self-collision protection capsules (pelvis anchored at [0, 0, +0.01])
# Torso radius 0.105m matches H2's sleek chest/waist geometry so resting elbows (|y|~0.205m) have ~50mm clearance.
H2_BODY_OBSTACLES: tuple[StaticObstacleCapsule, ...] = (
    StaticObstacleCapsule(
        name="h2_torso",
        p0=np.array([0.00, 0.00, 0.02], dtype=np.float64),
        p1=np.array([0.02, 0.00, 0.46], dtype=np.float64),
        radius_m=0.105,
    ),
    StaticObstacleCapsule(
        name="h2_head",
        p0=np.array([0.05, 0.00, 0.56], dtype=np.float64),
        p1=np.array([0.09, 0.00, 0.64], dtype=np.float64),
        radius_m=0.100,
    ),
)


@dataclass
class BimanualQPIKResult:
    dq_left: np.ndarray
    dq_right: np.ndarray
    active_collision_constraints: int
    collision_guarded: bool
    min_arm_arm_mm: float
    min_arm_torso_mm: float
    dual_iters: int


def _closest_point_on_segment(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom < 1e-12:
        return a
    t = float(np.clip(np.dot(p - a, ab) / denom, 0.0, 1.0))
    return a + t * ab


def solve_strictly_convex_qp(
    H: np.ndarray,
    g: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    C_ineq: np.ndarray | None = None,
    u_ineq: np.ndarray | None = None,
    soft_rows: int = 0,
    slack_reg: float = 1e-4,
    max_iters: int = 120,
    tol: float = 1e-6,
) -> tuple[np.ndarray, int, bool]:
    """Solve `min 0.5 x^T H x + g^T x  s.t.  lb <= x <= ub, C_ineq x <= u_ineq`.

    Uses exact Cholesky dual reduction + Nesterov accelerated projected gradient on the dual
    multipliers (lambda >= 0), with soft slack regularization on collision rows for guaranteed feasibility.

    Returns:
        ``(x, dual_iters, collision_active)`` where ``collision_active`` is True iff any collision
        row has a positive dual multiplier at the solution.
    """
    n = len(g)
    H_sym = 0.5 * (H + H.T)
    L = np.linalg.cholesky(H_sym)

    def _solve_H(rhs: np.ndarray) -> np.ndarray:
        return np.linalg.solve(L.T, np.linalg.solve(L, rhs))

    x_unc = -_solve_H(g)
    box_viol = bool(np.any(x_unc < lb - 1e-7) or np.any(x_unc > ub + 1e-7))
    ineq_viol = bool(C_ineq is not None and len(C_ineq) > 0 and np.any(C_ineq @ x_unc > u_ineq + 1e-7))
    if not box_viol and not ineq_viol:
        return x_unc, 0, False

    eye = np.eye(n, dtype=np.float64)
    A_parts: list[np.ndarray] = []
    b_parts: list[np.ndarray] = []
    n_coll = 0
    if C_ineq is not None and u_ineq is not None and len(u_ineq) > 0:
        n_coll = len(u_ineq)
        A_parts.append(np.asarray(C_ineq, dtype=np.float64))
        b_parts.append(np.asarray(u_ineq, dtype=np.float64))
    A_parts.extend([eye, -eye])
    b_parts.extend([np.asarray(ub, dtype=np.float64), -np.asarray(lb, dtype=np.float64)])
    A = np.vstack(A_parts)
    b = np.concatenate(b_parts)
    m = len(b)

    # Dual problem: min_{lam >= 0} 0.5 lam^T Q lam + d^T lam, where Q = A H^{-1} A^T + diag(reg).
    # Projected Gauss-Seidel uses each constraint's exact diagonal Q[i, i], avoiding slow conditioning
    # between task-space collision rows (Q_ii ~ 1) and null-space box rows (Q_ii ~ 1/lam_total).
    Hinv_AT = _solve_H(A.T)
    Q = A @ Hinv_AT
    if soft_rows > 0:
        n_soft = min(soft_rows, m)
        Q[:n_soft, :n_soft] += float(slack_reg) * np.eye(n_soft, dtype=np.float64)
    d = b - A @ x_unc
    diag = np.diag(Q)

    lam = np.zeros(m, dtype=np.float64)
    iters = 0
    for it in range(1, max_iters + 1):
        iters = it
        max_delta = 0.0
        for i in range(m):
            qii = float(diag[i])
            if qii <= 1e-12:
                continue
            grad_i = float(np.dot(Q[i], lam) + d[i])
            new_i = max(0.0, float(lam[i]) - grad_i / qii)
            diff_i = abs(new_i - float(lam[i]))
            if diff_i > max_delta:
                max_delta = diff_i
            lam[i] = new_i
        if max_delta < tol:
            break

    x = x_unc - Hinv_AT @ lam
    x = np.clip(x, lb, ub)
    collision_active = bool(n_coll > 0 and float(np.max(lam[:n_coll])) > 1e-6)
    return x, iters, collision_active


def _measure_pair_clearances(
    left_spheres: Sequence[CollisionSphere],
    right_spheres: Sequence[CollisionSphere],
    body_obstacles: Sequence[StaticObstacleCapsule],
    dq_left: np.ndarray,
    dq_right: np.ndarray,
) -> tuple[float, float]:
    """Return `(min_arm_arm_m, min_arm_torso_m)` predicted clearances after `(dq_left, dq_right)`."""
    min_aa = 9.9
    for sL in left_spheres:
        pL = sL.pos_w + sL.jac_lin @ dq_left
        for sR in right_spheres:
            pR = sR.pos_w + sR.jac_lin @ dq_right
            clr = float(np.linalg.norm(pL - pR)) - (sL.radius_m + sR.radius_m)
            if clr < min_aa:
                min_aa = clr

    min_at = 9.9
    for sp, dq in ((left_spheres, dq_left), (right_spheres, dq_right)):
        for s in sp:
            p = s.pos_w + s.jac_lin @ dq
            for obs in body_obstacles:
                c = _closest_point_on_segment(p, obs.p0, obs.p1)
                clr = float(np.linalg.norm(p - c)) - (s.radius_m + obs.radius_m)
                if clr < min_at:
                    min_at = clr
    return min_aa, min_at


def _validate_ik_inputs(
    arrays: Sequence[np.ndarray],
    spheres: Sequence[CollisionSphere],
) -> bool:
    """Return True iff every numeric array and collision sphere contains strictly finite values."""
    if any(not np.all(np.isfinite(a)) for a in arrays):
        return False
    return all(np.all(np.isfinite(sp.pos_w)) and np.all(np.isfinite(sp.jac_lin)) for sp in spheres)


def _build_arm_qp_block(
    q_s: np.ndarray,
    q_lo_s: np.ndarray,
    q_hi_s: np.ndarray,
    q_rest_s: np.ndarray,
    J_s: np.ndarray,
    dx_s: np.ndarray,
    w_s: float,
    w_vec: np.ndarray,
    lam_total: float,
    null_gain: float,
    max_step_rad: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Assemble the 7x7 quadratic cost block and feasible box bounds for one active arm."""
    sw = np.sqrt(max(w_s, 0.0))
    Jw = J_s * (w_vec[:, None] * sw)
    ew = dx_s * (w_vec * sw)
    H_s = Jw.T @ Jw + lam_total * np.eye(7, dtype=np.float64)
    dq_post_s = null_gain * (q_rest_s - q_s)
    g_s = -(Jw.T @ ew) - lam_total * dq_post_s
    lb_s = np.maximum(-max_step_rad, q_lo_s - q_s)
    ub_s = np.minimum(+max_step_rad, q_hi_s - q_s)
    bad = lb_s > ub_s
    if np.any(bad):
        mid = 0.5 * (lb_s[bad] + ub_s[bad])
        lb_s[bad] = mid
        ub_s[bad] = mid
    return H_s, g_s, lb_s, ub_s


def _collect_collision_barriers(
    *,
    n_act: int,
    left_slice: slice | None,
    right_slice: slice | None,
    dq_free_act: np.ndarray,
    dqL_free: np.ndarray,
    dqR_free: np.ndarray,
    left_spheres: Sequence[CollisionSphere],
    right_spheres: Sequence[CollisionSphere],
    body_obstacles: Sequence[StaticObstacleCapsule],
    arm_arm_influence_m: float,
    arm_arm_safety_m: float,
    arm_torso_influence_m: float,
    arm_torso_safety_m: float,
    damper_gain: float,
) -> tuple[np.ndarray | None, np.ndarray | None, list[tuple[str, Any, Any, float, float]]]:
    """Collect active arm-arm and arm-body velocity-damper barriers, including predictive activations."""
    c_rows: list[np.ndarray] = []
    u_vals: list[float] = []
    pair_checks: list[tuple[str, Any, Any, float, float]] = []

    # 1. Left Arm/Hand <-> Right Arm/Hand barriers
    for sL in left_spheres:
        pL_free = sL.pos_w + sL.jac_lin @ dqL_free
        for sR in right_spheres:
            diff = sL.pos_w - sR.pos_w
            dist = float(np.linalg.norm(diff))
            clearance = dist - (sL.radius_m + sR.radius_m)
            pair_checks.append(("aa", sL, sR, arm_arm_safety_m, clearance))
            if dist <= 1e-6:
                continue
            normal = diff / dist  # points from right toward left
            row = np.zeros(n_act, dtype=np.float64)
            if left_slice is not None:
                row[left_slice] = -(normal @ sL.jac_lin)
            if right_slice is not None:
                row[right_slice] = +(normal @ sR.jac_lin)
            if float(np.linalg.norm(row)) <= 1e-6:
                continue

            closing_free = float(np.dot(row, dq_free_act))
            pR_free = sR.pos_w + sR.jac_lin @ dqR_free
            pred_clr = float(np.linalg.norm(pL_free - pR_free)) - (sL.radius_m + sR.radius_m)
            if (
                clearance < arm_arm_influence_m
                or (clearance - max(0.0, closing_free)) < arm_arm_influence_m
                or pred_clr < arm_arm_influence_m
            ):
                rhs = max(-0.020, damper_gain * (clearance - arm_arm_safety_m))
                c_rows.append(row)
                u_vals.append(float(rhs))

    # 2. Active Arm(s)/Hand(s) <-> H2 Torso & Head barriers
    active_groups: list[tuple[Sequence[CollisionSphere], slice, np.ndarray]] = []
    if left_slice is not None:
        active_groups.append((left_spheres, left_slice, dqL_free))
    if right_slice is not None:
        active_groups.append((right_spheres, right_slice, dqR_free))

    for sp_list, slc, dq_s_free in active_groups:
        for sp in sp_list:
            p_free = sp.pos_w + sp.jac_lin @ dq_s_free
            for obs in body_obstacles:
                closest = _closest_point_on_segment(sp.pos_w, obs.p0, obs.p1)
                diff = sp.pos_w - closest
                dist = float(np.linalg.norm(diff))
                clearance = dist - (sp.radius_m + obs.radius_m)
                pair_checks.append(("at", sp, obs, arm_torso_safety_m, clearance))
                if dist <= 1e-6:
                    continue
                normal = diff / dist
                row = np.zeros(n_act, dtype=np.float64)
                row[slc] = -(normal @ sp.jac_lin)
                if float(np.linalg.norm(row)) <= 1e-6:
                    continue

                closing_free = float(np.dot(row, dq_free_act))
                closest_free = _closest_point_on_segment(p_free, obs.p0, obs.p1)
                pred_clr = float(np.linalg.norm(p_free - closest_free)) - (sp.radius_m + obs.radius_m)
                if (
                    clearance < arm_torso_influence_m
                    or (clearance - max(0.0, closing_free)) < arm_torso_influence_m
                    or pred_clr < arm_torso_influence_m
                ):
                    rhs = max(-0.020, damper_gain * (clearance - arm_torso_safety_m))
                    c_rows.append(row)
                    u_vals.append(float(rhs))

    if not c_rows:
        return None, None, pair_checks
    return np.vstack(c_rows), np.asarray(u_vals, dtype=np.float64), pair_checks


def _enforce_post_solve_safety(
    dq_act: np.ndarray,
    C_ineq: np.ndarray | None,
    u_ineq: np.ndarray | None,
    pair_checks: Sequence[tuple[str, Any, Any, float, float]],
    unpack_dq,
) -> tuple[np.ndarray, bool]:
    """Verify linear residuals and nonlinear Euclidean sphere/capsule clearances, backing off if needed."""
    backed_off = False
    if C_ineq is not None and u_ineq is not None and len(u_ineq) > 0:
        res_lin = C_ineq @ dq_act - u_ineq
        if float(np.max(res_lin)) > 5e-4:
            scale = 1.0
            for i in range(len(u_ineq)):
                lhs = float(np.dot(C_ineq[i], dq_act))
                rhs = float(u_ineq[i])
                if lhs > rhs + 5e-4:
                    if rhs >= 0.0:
                        scale = min(scale, max(0.0, rhs / max(lhs, 1e-9)))
                    elif lhs > 0.0:
                        scale = 0.0
            if scale < 1.0 - 1e-6:
                dq_act = dq_act * scale
                backed_off = True

    def _nonlinear_safe(alpha: float) -> bool:
        dqL_t, dqR_t = unpack_dq(dq_act * alpha)
        for kind, a_obj, b_obj, safety_m, clr0 in pair_checks:
            if kind == "aa":
                pL_n = a_obj.pos_w + a_obj.jac_lin @ dqL_t
                pR_n = b_obj.pos_w + b_obj.jac_lin @ dqR_t
                clr_n = float(np.linalg.norm(pL_n - pR_n)) - (a_obj.radius_m + b_obj.radius_m)
            else:
                dq_s = dqL_t if a_obj.side == "left" else dqR_t
                p_n = a_obj.pos_w + a_obj.jac_lin @ dq_s
                c_n = _closest_point_on_segment(p_n, b_obj.p0, b_obj.p1)
                clr_n = float(np.linalg.norm(p_n - c_n)) - (a_obj.radius_m + b_obj.radius_m)
            if clr_n < min(clr0, safety_m) - 5e-4:
                return False
        return True

    if pair_checks and not _nonlinear_safe(1.0):
        lo_a, hi_a = 0.0, 1.0
        for _ in range(14):
            mid = 0.5 * (lo_a + hi_a)
            if _nonlinear_safe(mid):
                lo_a = mid
            else:
                hi_a = mid
        dq_act = dq_act * lo_a
        backed_off = True

    return dq_act, backed_off


def solve_bimanual_qp_ik_step(
    q_left: np.ndarray,
    q_right: np.ndarray,
    q_lo_left: np.ndarray,
    q_hi_left: np.ndarray,
    q_lo_right: np.ndarray,
    q_hi_right: np.ndarray,
    q_rest_left: np.ndarray,
    q_rest_right: np.ndarray,
    J_left_6x7: np.ndarray,
    J_right_6x7: np.ndarray,
    dx_left_6: np.ndarray,
    dx_right_6: np.ndarray,
    w_left: float = 1.0,
    w_right: float = 1.0,
    rot_weight: float = 0.72,
    damping: float = 0.045,
    null_gain: float = 0.07,
    max_step_rad: float = 0.16,
    left_spheres: Sequence[CollisionSphere] = (),
    right_spheres: Sequence[CollisionSphere] = (),
    body_obstacles: Sequence[StaticObstacleCapsule] = H2_BODY_OBSTACLES,
    arm_arm_influence_m: float = 0.070,
    arm_arm_safety_m: float = 0.018,
    arm_torso_influence_m: float = 0.065,
    arm_torso_safety_m: float = 0.020,
    damper_gain: float = 0.55,
    freeze_left: bool = False,
    freeze_right: bool = False,
) -> BimanualQPIKResult:
    """Solve one collision-safe QP-IK step with frozen-arm variable elimination & predictive barriers."""
    zeros7 = np.zeros(7, dtype=np.float64)

    # 1. Finite-value firewall: never allow NaN/Inf to poison joint targets
    arr_inputs = (
        q_left, q_right, q_lo_left, q_hi_left, q_lo_right, q_hi_right,
        q_rest_left, q_rest_right, J_left_6x7, J_right_6x7, dx_left_6, dx_right_6,
    )
    if not _validate_ik_inputs(arr_inputs, (*left_spheres, *right_spheres)):
        return BimanualQPIKResult(zeros7.copy(), zeros7.copy(), 0, True, 999.0, 999.0, 0)

    min_aa0, min_at0 = _measure_pair_clearances(left_spheres, right_spheres, body_obstacles, zeros7, zeros7)
    aa_mm = round(min_aa0 * 1000.0, 1) if min_aa0 < 9.0 else 999.0
    at_mm = round(min_at0 * 1000.0, 1) if min_at0 < 9.0 else 999.0
    if freeze_left and freeze_right:
        return BimanualQPIKResult(zeros7.copy(), zeros7.copy(), 0, False, aa_mm, at_mm, 0)

    # 2. Assemble reduced QP over active arm(s) only
    w_vec = np.array([1.0, 1.0, 1.0, rot_weight, rot_weight, rot_weight], dtype=np.float64)
    lam_total = (damping ** 2) + 8e-4
    H_blocks, g_parts, lb_parts, ub_parts = [], [], [], []
    if not freeze_left:
        Hs, gs, lbs, ubs = _build_arm_qp_block(
            np.asarray(q_left, dtype=np.float64), q_lo_left, q_hi_left, q_rest_left,
            J_left_6x7, dx_left_6, w_left, w_vec, lam_total, null_gain, max_step_rad,
        )
        H_blocks.append(Hs)
        g_parts.append(gs)
        lb_parts.append(lbs)
        ub_parts.append(ubs)
    if not freeze_right:
        Hs, gs, lbs, ubs = _build_arm_qp_block(
            np.asarray(q_right, dtype=np.float64), q_lo_right, q_hi_right, q_rest_right,
            J_right_6x7, dx_right_6, w_right, w_vec, lam_total, null_gain, max_step_rad,
        )
        H_blocks.append(Hs)
        g_parts.append(gs)
        lb_parts.append(lbs)
        ub_parts.append(ubs)

    n_act = 7 * len(H_blocks)
    H_act = np.zeros((n_act, n_act), dtype=np.float64)
    for bi, Hb in enumerate(H_blocks):
        H_act[7 * bi : 7 * (bi + 1), 7 * bi : 7 * (bi + 1)] = Hb
    g_act, lb_act, ub_act = np.concatenate(g_parts), np.concatenate(lb_parts), np.concatenate(ub_parts)

    left_slice = slice(0, 7) if not freeze_left else None
    right_slice = (slice(7, 14) if not freeze_left else slice(0, 7)) if not freeze_right else None

    def _unpack_dq(dq_vec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        dqL = dq_vec[left_slice].copy() if left_slice is not None else zeros7.copy()
        dqR = dq_vec[right_slice].copy() if right_slice is not None else zeros7.copy()
        return dqL, dqR

    # 3. Predictive unconstrained step + active collision barrier assembly
    L_free = np.linalg.cholesky(0.5 * (H_act + H_act.T))
    dq_free_act = np.clip(-np.linalg.solve(L_free.T, np.linalg.solve(L_free, g_act)), lb_act, ub_act)
    dqL_free, dqR_free = _unpack_dq(dq_free_act)
    C_ineq, u_ineq, pair_checks = _collect_collision_barriers(
        n_act=n_act,
        left_slice=left_slice,
        right_slice=right_slice,
        dq_free_act=dq_free_act,
        dqL_free=dqL_free,
        dqR_free=dqR_free,
        left_spheres=left_spheres,
        right_spheres=right_spheres,
        body_obstacles=body_obstacles,
        arm_arm_influence_m=arm_arm_influence_m,
        arm_arm_safety_m=arm_arm_safety_m,
        arm_torso_influence_m=arm_torso_influence_m,
        arm_torso_safety_m=arm_torso_safety_m,
        damper_gain=damper_gain,
    )

    # 4. Solve QP and verify post-solve linear & nonlinear clearance safety
    n_coll = 0 if u_ineq is None else len(u_ineq)
    dq_act, iters, collision_active = solve_strictly_convex_qp(
        H=H_act, g=g_act, lb=lb_act, ub=ub_act,
        C_ineq=C_ineq, u_ineq=u_ineq, soft_rows=n_coll, slack_reg=1e-5,
    )
    dq_act, backed_off = _enforce_post_solve_safety(dq_act, C_ineq, u_ineq, pair_checks, _unpack_dq)

    dq_left, dq_right = _unpack_dq(dq_act)
    if not (np.all(np.isfinite(dq_left)) and np.all(np.isfinite(dq_right))):
        dq_left, dq_right, backed_off = zeros7.copy(), zeros7.copy(), True

    return BimanualQPIKResult(
        dq_left=dq_left,
        dq_right=dq_right,
        active_collision_constraints=n_coll,
        collision_guarded=bool(collision_active or backed_off),
        min_arm_arm_mm=aa_mm,
        min_arm_torso_mm=at_mm,
        dual_iters=iters,
    )
