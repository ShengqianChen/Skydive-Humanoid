"""Strict causal milestone evaluator for Isaac Lab H2 Lab Organizer (benchmark grader ONLY).

Isolated cleanly from the zero-privilege RGB-D GraspQP cerebellum and tactile Slip-Guard:
none of the ground-truth object queries in this module are ever called during grasping or control!
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from ..robot import SIDES
from .config import (
    DRAWER_POS,
    M1_OPEN_THRESHOLD,
    M2_OPEN_MIN,
    M2_SETTLE_HOLD_S,
    M3_CLOSE_THRESHOLD,
    MODES,
    OBJECT_PRIMITIVES,
    quat_wxyz_to_rot,
)


def get_gt_objects_world(
    objects: dict[str, Any],
    drawer: Any,
    drawer_pos: np.ndarray = DRAWER_POS,
    include_handle: bool = False,
) -> dict[str, tuple[np.ndarray, Rotation]]:
    """Read ground-truth object poses for benchmark grading ONLY."""
    out: dict[str, tuple[np.ndarray, Rotation]] = {}
    for name, obj in objects.items():
        pos = obj.data.root_pos_w[0].cpu().numpy().astype(np.float64)
        quat = obj.data.root_quat_w[0].cpu().numpy().astype(np.float64)
        out[name] = (pos, quat_wxyz_to_rot(quat))
    if include_handle:
        drawer_q = float(drawer.data.joint_pos[0, 0].item())
        p_handle = np.array(
            [float(drawer_pos[0]) - 0.194 - drawer_q, float(drawer_pos[1]), 0.076],
            dtype=np.float64,
        )
        out["drawer_handle"] = (p_handle, Rotation.from_euler("x", math.pi / 2.0))
    return out


def object_surface_dists_m(
    obj_name: str,
    pts_w: np.ndarray,
    objs_w: dict[str, tuple[np.ndarray, Rotation]],
) -> np.ndarray:
    """Analytical signed surface distance (m) from world points to a box or cylinder primitive."""
    pos_o, rot_o = objs_w[obj_name]
    p_loc = rot_o.inv().apply(pts_w - pos_o)
    kind, dims = OBJECT_PRIMITIVES[obj_name]
    if kind == "box":
        half = np.asarray(dims, dtype=np.float64)
        q = np.abs(p_loc) - half
        outside = np.linalg.norm(np.maximum(q, 0.0), axis=-1)
        inside = np.minimum(np.max(q, axis=-1), 0.0)
        return outside + inside
    radius, half_h = float(dims[0]), float(dims[1])
    d_rad = np.linalg.norm(p_loc[:, :2], axis=-1) - radius
    d_z = np.abs(p_loc[:, 2]) - half_h
    outside = np.hypot(np.maximum(d_rad, 0.0), np.maximum(d_z, 0.0))
    inside = np.minimum(np.maximum(d_rad, d_z), 0.0)
    return outside + inside


def contacting_fingers_for(
    env: Any,
    side: str,
    obj_name: str,
    objs_w: dict[str, tuple[np.ndarray, Rotation]] | None = None,
    tol_m: float = 0.016,
) -> list[str]:
    """Return finger codes (TH/FF/MF/RF/LF) within tol_m of obj_name (for release verification in grading)."""
    objs = objs_w if objs_w is not None else get_gt_objects_world(env.objects, env.drawer, env.DRAWER_POS, include_handle=(obj_name == "drawer_handle"))
    if obj_name not in objs or obj_name not in OBJECT_PRIMITIVES:
        return []
    tips_w = env.robot.data.body_pos_w[0, env.all_tip_body_idxs[side]].cpu().numpy().astype(np.float64)
    dists = object_surface_dists_m(obj_name, tips_w, objs)
    codes = ("TH", "FF", "MF", "RF", "LF")
    return [codes[i] for i in range(5) if float(dists[i]) <= tol_m]


def evaluate_lab_milestones(env: Any, dt: float = 0.0) -> dict[str, Any]:
    """Evaluate strict 3-step causal milestones (M1 open -> M2 settled in open drawer -> M3 closed).

    - Distractors must rest stably on the workbench surface (0.008 <= z <= 0.065m, speed <= 0.12 m/s,
      outside drawer, and untouched by either hand).
    - M2 is an independent historical causal milestone (`env.m2_latched`) that can ONLY be earned while
      the drawer is STILL open (`drawer_q >= M2_OPEN_MIN`) with targets placed, released, and continuously
      settled for `M2_SETTLE_HOLD_S` seconds. Therefore M2 and M3 can never pass simultaneously from an
      object that only stops moving after the drawer is slammed shut!
    """
    drawer_q = float(env.drawer.data.joint_pos[0, 0].item())

    tray_cx = float(env.DRAWER_POS[0]) - 0.004 - drawer_q
    tray_cy = float(env.DRAWER_POS[1])
    objs_w = get_gt_objects_world(env.objects, env.drawer, env.DRAWER_POS, include_handle=False)

    def _obj_speed(obj_name: str) -> float:
        obj_data = getattr(env.objects[obj_name], "data", None)
        lin_vel = getattr(obj_data, "root_lin_vel_w", None)
        if lin_vel is None:
            return 0.0
        return float(np.linalg.norm(lin_vel[0].cpu().numpy()))

    def _is_in_drawer(obj_name: str) -> bool:
        p = objs_w[obj_name][0]
        return (
            abs(float(p[0]) - tray_cx) <= 0.088
            and abs(float(p[1]) - tray_cy) <= 0.092
            and 0.015 <= float(p[2]) <= 0.115
        )

    def _is_resting_on_workbench(obj_name: str) -> bool:
        p = objs_w[obj_name][0]
        on_surface = (
            0.14 <= float(p[0]) <= 1.08
            and -0.60 <= float(p[1]) <= 0.60
            and 0.008 <= float(p[2]) <= 0.065
        )
        settled = _obj_speed(obj_name) <= 0.12
        untouched = all(len(contacting_fingers_for(env, sd, obj_name, objs_w, tol_m=0.014)) == 0 for sd in SIDES)
        return bool(on_surface and settled and untouched)

    in_drawer = {name: _is_in_drawer(name) for name in env.objects}
    on_workbench = {name: _is_resting_on_workbench(name) for name in env.objects}
    mode = MODES[env.mode_id]
    targets_in = all(in_drawer[t] for t in mode["targets"])
    distractors_out = all((not in_drawer[d]) and on_workbench[d] for d in mode["distractors"])
    targets_released = all(
        len(contacting_fingers_for(env, sd, t, objs_w, tol_m=0.014)) == 0
        and not (env.holding[sd] and len(contacting_fingers_for(env, sd, t, objs_w, tol_m=0.035)) > 0)
        for sd in SIDES
        for t in mode["targets"]
    )
    targets_settled = all(_obj_speed(t) <= 0.12 for t in mode["targets"])

    if drawer_q >= M1_OPEN_THRESHOLD:
        env.m1_opened = True

    if not hasattr(env, "m2_settle_s"):
        env.m2_settle_s = 0.0
    if not hasattr(env, "m2_latched"):
        env.m2_latched = False

    # Revoke historical M2 latch immediately if a target leaves the drawer or is re-grasped/touched!
    if env.m2_latched and (not targets_in or not targets_released):
        env.m2_latched = False
        env.m2_settle_s = 0.0

    drawer_open_for_m2 = drawer_q >= M2_OPEN_MIN
    m2_open_ok = bool(env.m1_opened and drawer_open_for_m2 and targets_in and targets_released and targets_settled and distractors_out)
    if dt > 0.0:
        if m2_open_ok:
            env.m2_settle_s = float(env.m2_settle_s) + float(dt)
            if env.m2_settle_s >= M2_SETTLE_HOLD_S:
                env.m2_latched = True
        else:
            env.m2_settle_s = 0.0

    # M2 requires BOTH the active open-drawer continuous-settle latch AND ongoing integrity of targets/distractors!
    env.m2_sorted = bool(env.m2_latched and targets_in and targets_released and targets_settled and distractors_out)
    env.m3_closed = bool(env.m1_opened and env.m2_sorted and drawer_q <= M3_CLOSE_THRESHOLD)

    if env.m3_closed and not env.success:
        env.success = True
        env.last_message = "🎉 全部 3 步双臂里程碑圆满达成！目标已妥善收入抽屉并闭合，任务完成 ✓"

    s = env.active_side
    p_grasp, _ = env.get_grasp_pose_w(s)
    p_idx_tip = env.robot.data.body_pos_w[0, env.index_tip_body_idx[s]].cpu().numpy()
    hands_xyz = {
        sd: [round(float(v) * 1000.0, 1) for v in env.get_grasp_pose_w(sd)[0]]
        for sd in SIDES
    }
    grasp_by_side = {
        sd: {
            "solver_ok": bool(env.solver_ok[sd]),
            "contact_ok": bool(env.contact_ok[sd]),
            "holding": bool(env.holding[sd]),
            "target_object": env.held_object[sd],
            "contact_fingers": env._sense_tactile_contacts(sd, min_force_n=0.05),
        }
        for sd in SIDES
    }

    # Agent-visible telemetry strictly EXCLUDES ground-truth 3D object coordinates (`objects_xyz_mm`)!
    return {
        "drawer_open_mm": round(drawer_q * 1000.0, 1),
        "in_drawer": in_drawer,
        "on_workbench": on_workbench,
        "targets_released": bool(targets_released),
        "targets_settled": bool(targets_settled),
        "distractors_safe": bool(distractors_out),
        "used_sides": sorted(env.used_sides),
        "bimanual_used": len(env.used_sides) == 2,
        "m1_opened": bool(env.m1_opened),
        "m2_latched": bool(env.m2_latched),
        "m2_settle_s": round(min(float(env.m2_settle_s), M2_SETTLE_HOLD_S), 3),
        "m2_sorted": bool(env.m2_sorted),
        "m3_closed": bool(env.m3_closed),
        "milestones_done": int(env.m1_opened) + int(env.m2_sorted) + int(env.m3_closed),
        "grasp_state": grasp_by_side[s],
        "grasp_state_by_side": grasp_by_side,
        "grasp_xyz_mm": [round(float(v) * 1000.0, 1) for v in p_grasp],
        "index_tip_xyz_mm": [round(float(v) * 1000.0, 1) for v in p_idx_tip],
        "hands_grasp_xyz_mm": hands_xyz,
    }


def get_grader_state(env: Any) -> dict[str, Any]:
    """Internal benchmark grader telemetry ONLY (isolated from agent-visible `/api/state`)."""
    objs_w = get_gt_objects_world(env.objects, env.drawer, env.DRAWER_POS, include_handle=False)
    drawer_q = float(env.drawer.data.joint_pos[0, 0].item())
    return {
        "drawer_open_mm": round(drawer_q * 1000.0, 1),
        "objects_xyz_mm": {
            k: [round(float(v) * 1000.0, 1) for v in objs_w[k][0].tolist()]
            for k in env.objects
        },
        "m1_opened": bool(env.m1_opened),
        "m2_latched": bool(getattr(env, "m2_latched", False)),
        "m2_settle_s": round(float(getattr(env, "m2_settle_s", 0.0)), 3),
        "m2_sorted": bool(env.m2_sorted),
        "m3_closed": bool(env.m3_closed),
        "success": bool(env.success),
    }
