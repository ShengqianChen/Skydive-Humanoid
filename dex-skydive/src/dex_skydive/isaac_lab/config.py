"""Configuration, unified action constants, Sharpa presets, and math helpers for Isaac Lab H2 environment."""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from ..action_spec import (
    GEAR_BY_CODE,
    UNIFIED_GEARS,
    UNIFIED_PRESET_KEYS,
    UNIFIED_PRESET_LABELS,
    UNIFIED_WORKSPACE_BOUNDS,
)

FINGER_SUFFIX_MAP: dict[str, dict[str, list[str]]] = {
    "TH": {"flex": ["thumb_CMC_FE", "thumb_MCP_FE", "thumb_IP"], "abd": ["thumb_CMC_AA", "thumb_MCP_AA"]},
    "FF": {"flex": ["index_MCP_FE", "index_PIP", "index_DIP"], "abd": ["index_MCP_AA"]},
    "MF": {"flex": ["middle_MCP_FE", "middle_PIP", "middle_DIP"], "abd": ["middle_MCP_AA"]},
    "RF": {"flex": ["ring_MCP_FE", "ring_PIP", "ring_DIP"], "abd": ["ring_MCP_AA"]},
    "LF": {"flex": ["pinky_MCP_FE", "pinky_PIP", "pinky_DIP"], "abd": ["pinky_MCP_AA"]},
}

# Verified anatomically identical flexion/adduction signs across BOTH Left & Right wave_01 Sharpa hands!
HAND_PRESETS_SUFFIX: dict[str, dict[str, dict[str, float]]] = {
    "open": {
        "open": {
            "thumb_CMC_FE": 0.45, "thumb_CMC_AA": -0.22, "thumb_MCP_FE": 0.05, "thumb_MCP_AA": -0.10, "thumb_IP": 0.05,
            "index_MCP_FE": 0.04, "index_MCP_AA": 0.06, "index_PIP": 0.04, "index_DIP": 0.02,
            "middle_MCP_FE": 0.04, "middle_MCP_AA": 0.00, "middle_PIP": 0.04, "middle_DIP": 0.02,
            "ring_MCP_FE": 0.05, "ring_MCP_AA": -0.05, "ring_PIP": 0.05, "ring_DIP": 0.02,
            "pinky_CMC": 0.02, "pinky_MCP_FE": 0.06, "pinky_MCP_AA": -0.08, "pinky_PIP": 0.06, "pinky_DIP": 0.03,
        },
        "closed": {
            "thumb_CMC_FE": 1.15, "thumb_CMC_AA": 0.12, "thumb_MCP_FE": 0.45, "thumb_MCP_AA": 0.08, "thumb_IP": 0.55,
            "index_MCP_FE": 1.05, "index_MCP_AA": 0.0, "index_PIP": 1.15, "index_DIP": 0.75,
            "middle_MCP_FE": 1.08, "middle_MCP_AA": 0.0, "middle_PIP": 1.18, "middle_DIP": 0.78,
            "ring_MCP_FE": 1.10, "ring_MCP_AA": 0.0, "ring_PIP": 1.20, "ring_DIP": 0.80,
            "pinky_CMC": 0.16, "pinky_MCP_FE": 1.12, "pinky_MCP_AA": 0.0, "pinky_PIP": 1.20, "pinky_DIP": 0.80,
        },
    },
    "pinch": {
        "open": {
            "thumb_CMC_FE": 1.15, "thumb_CMC_AA": -0.04, "thumb_MCP_FE": 0.05, "thumb_MCP_AA": 0.02, "thumb_IP": 0.08,
            "index_MCP_FE": 0.35, "index_MCP_AA": 0.04, "index_PIP": 0.48, "index_DIP": 0.28,
            "middle_MCP_FE": 0.38, "middle_MCP_AA": -0.02, "middle_PIP": 0.50, "middle_DIP": 0.30,
            "ring_MCP_FE": 0.95, "ring_MCP_AA": -0.08, "ring_PIP": 1.15, "ring_DIP": 0.70,
            "pinky_CMC": 0.14, "pinky_MCP_FE": 1.00, "pinky_MCP_AA": -0.08, "pinky_PIP": 1.20, "pinky_DIP": 0.75,
        },
        "closed": {
            "thumb_CMC_FE": 1.62, "thumb_CMC_AA": 0.24, "thumb_MCP_FE": 0.52, "thumb_MCP_AA": 0.16, "thumb_IP": 0.62,
            "index_MCP_FE": 1.18, "index_MCP_AA": 0.02, "index_PIP": 1.10, "index_DIP": 0.58,
            "middle_MCP_FE": 1.15, "middle_MCP_AA": 0.00, "middle_PIP": 1.08, "middle_DIP": 0.56,
            "ring_MCP_FE": 1.20, "ring_MCP_AA": -0.06, "ring_PIP": 1.25, "ring_DIP": 0.80,
            "pinky_CMC": 0.18, "pinky_MCP_FE": 1.22, "pinky_MCP_AA": -0.06, "pinky_PIP": 1.28, "pinky_DIP": 0.82,
        },
    },
    "power": {
        "open": {
            "thumb_CMC_FE": 0.90, "thumb_CMC_AA": -0.22, "thumb_MCP_FE": -0.05, "thumb_MCP_AA": -0.06, "thumb_IP": 0.04,
            "index_MCP_FE": 0.18, "index_MCP_AA": 0.08, "index_PIP": 0.34, "index_DIP": 0.20,
            "middle_MCP_FE": 0.18, "middle_MCP_AA": 0.00, "middle_PIP": 0.36, "middle_DIP": 0.20,
            "ring_MCP_FE": 0.18, "ring_MCP_AA": -0.05, "ring_PIP": 0.36, "ring_DIP": 0.20,
            "pinky_CMC": 0.05, "pinky_MCP_FE": 0.20, "pinky_MCP_AA": -0.08, "pinky_PIP": 0.38, "pinky_DIP": 0.22,
        },
        "closed": {
            "thumb_CMC_FE": 1.38, "thumb_CMC_AA": 0.26, "thumb_MCP_FE": 0.66, "thumb_MCP_AA": 0.16, "thumb_IP": 0.64,
            "index_MCP_FE": 0.96, "index_MCP_AA": 0.02, "index_PIP": 0.92, "index_DIP": 0.52,
            "middle_MCP_FE": 0.98, "middle_MCP_AA": 0.00, "middle_PIP": 0.94, "middle_DIP": 0.54,
            "ring_MCP_FE": 0.98, "ring_MCP_AA": -0.02, "ring_PIP": 0.94, "ring_DIP": 0.54,
            "pinky_CMC": 0.14, "pinky_MCP_FE": 1.00, "pinky_MCP_AA": -0.04, "pinky_PIP": 0.96, "pinky_DIP": 0.55,
        },
    },
    "hook": {
        "open": {
            "thumb_CMC_FE": 0.20, "thumb_CMC_AA": -0.32, "thumb_MCP_FE": -0.18, "thumb_MCP_AA": -0.15, "thumb_IP": 0.02,
            "index_MCP_FE": 0.12, "index_MCP_AA": 0.02, "index_PIP": 0.38, "index_DIP": 0.32,
            "middle_MCP_FE": 0.12, "middle_MCP_AA": 0.00, "middle_PIP": 0.40, "middle_DIP": 0.34,
            "ring_MCP_FE": 0.12, "ring_MCP_AA": -0.02, "ring_PIP": 0.40, "ring_DIP": 0.34,
            "pinky_CMC": 0.04, "pinky_MCP_FE": 0.14, "pinky_MCP_AA": -0.04, "pinky_PIP": 0.40, "pinky_DIP": 0.34,
        },
        "closed": {
            "thumb_CMC_FE": 0.30, "thumb_CMC_AA": -0.25, "thumb_MCP_FE": 0.00, "thumb_MCP_AA": -0.10, "thumb_IP": 0.10,
            "index_MCP_FE": 0.48, "index_MCP_AA": 0.00, "index_PIP": 1.25, "index_DIP": 0.95,
            "middle_MCP_FE": 0.48, "middle_MCP_AA": 0.00, "middle_PIP": 1.28, "middle_DIP": 0.98,
            "ring_MCP_FE": 0.48, "ring_MCP_AA": 0.00, "ring_PIP": 1.28, "ring_DIP": 0.98,
            "pinky_CMC": 0.10, "pinky_MCP_FE": 0.50, "pinky_MCP_AA": 0.00, "pinky_PIP": 1.26, "pinky_DIP": 0.96,
        },
    },
    "poke": {
        "open": {
            "thumb_CMC_FE": 0.85, "thumb_CMC_AA": 0.05, "thumb_MCP_FE": 0.32, "thumb_MCP_AA": 0.05, "thumb_IP": 0.42,
            "index_MCP_FE": -0.02, "index_MCP_AA": 0.00, "index_PIP": 0.02, "index_DIP": 0.02,
            "middle_MCP_FE": 1.02, "middle_MCP_AA": 0.00, "middle_PIP": 1.22, "middle_DIP": 0.82,
            "ring_MCP_FE": 1.05, "ring_MCP_AA": 0.00, "ring_PIP": 1.24, "ring_DIP": 0.84,
            "pinky_CMC": 0.12, "pinky_MCP_FE": 1.05, "pinky_MCP_AA": 0.00, "pinky_PIP": 1.24, "pinky_DIP": 0.84,
        },
        "closed": {
            "thumb_CMC_FE": 0.98, "thumb_CMC_AA": 0.08, "thumb_MCP_FE": 0.45, "thumb_MCP_AA": 0.08, "thumb_IP": 0.55,
            "index_MCP_FE": 0.04, "index_MCP_AA": 0.00, "index_PIP": 0.05, "index_DIP": 0.04,
            "middle_MCP_FE": 1.15, "middle_MCP_AA": 0.00, "middle_PIP": 1.32, "middle_DIP": 0.90,
            "ring_MCP_FE": 1.18, "ring_MCP_AA": 0.00, "ring_PIP": 1.34, "ring_DIP": 0.92,
            "pinky_CMC": 0.14, "pinky_MCP_FE": 1.18, "pinky_MCP_AA": 0.00, "pinky_PIP": 1.34, "pinky_DIP": 0.92,
        },
    },
}

PRESET_KEYS: dict[str, str] = dict(UNIFIED_PRESET_KEYS)
PRESET_LABELS: dict[str, str] = dict(UNIFIED_PRESET_LABELS)

# Derived directly from `action_spec.py` so MuJoCo (8765) & Isaac Lab (8766) share identical step sizes!
STEP_GEARS: dict[str, dict[str, Any]] = {
    code: {
        "key": g.key,
        "label": g.label,
        "pos_m": g.pos_m,
        "pos_mm": g.pos_mm,
        "rot_deg": g.rot_deg,
        "curl": g.curl_step,
        "finger_rad": g.trim_rad,
    }
    for code, g in GEAR_BY_CODE.items()
}
GEAR_KEY_TO_CODE: dict[str, str] = {g.key: g.code for g in UNIFIED_GEARS.values()}

MODES: dict[str, dict[str, Any]] = {
    "standard": {
        "title": "双臂标准整理（左开屉 · 右分拣）",
        "targets": ["orange_cube"],
        "distractors": ["gray_cube", "blue_cyl"],
        "desc": "1) 切左臂([)拉开左侧抽屉；2) 切右臂(])用 GraspQP 仅将【橙色测试块】放入抽屉（避开灰/蓝干扰物）；3) 推合抽屉闭合即完成！",
    },
    "dual_sort": {
        "title": "双臂进阶分拣（橙块 + 蓝柱）",
        "targets": ["orange_cube", "blue_cyl"],
        "distractors": ["gray_cube"],
        "desc": "1) 切左臂([)拉开抽屉；2) 协同双臂将【橙色测试块】与【蓝色定位柱】都放入抽屉（避开灰色干扰块）；3) 推合抽屉闭合即完成！",
    },
}

DRAWER_POS = np.array([0.59, +0.14, 0.0], dtype=np.float64)

WORKSPACE_BOUNDS: dict[str, tuple[np.ndarray, np.ndarray]] = {
    s: (np.array(lo, dtype=np.float64), np.array(hi, dtype=np.float64))
    for s, (lo, hi) in UNIFIED_WORKSPACE_BOUNDS.items()
}

M1_OPEN_THRESHOLD = 0.125
M2_OPEN_MIN = 0.095
M2_SETTLE_HOLD_S = 0.15
M3_CLOSE_THRESHOLD = 0.032
DROP_CONTACT_LOSS_STEPS = 12

# Exact primitive half-extents / cylinder dims used ONLY by the benchmark evaluator
OBJECT_PRIMITIVES: dict[str, tuple[str, tuple[float, ...]]] = {
    "orange_cube": ("box", (0.023, 0.023, 0.023)),
    "gray_cube": ("box", (0.023, 0.023, 0.023)),
    "blue_cyl": ("cyl", (0.019, 0.032)),
    "drawer_handle": ("cyl", (0.009, 0.065)),
}

ARM_COLLISION_LINKS: tuple[tuple[str, float], ...] = (
    ("elbow_link", 0.050),
    ("wrist_roll_link", 0.045),
    ("wrist_yaw_link", 0.042),
    ("hand_C_MC", 0.046),
)


def quat_wxyz_to_rot(q: np.ndarray) -> Rotation:
    return Rotation.from_quat([float(q[1]), float(q[2]), float(q[3]), float(q[0])])


def rot_to_quat_wxyz(r: Rotation) -> np.ndarray:
    xyzw = r.as_quat()
    return np.array([xyzw[3], xyzw[0], xyzw[1], xyzw[2]], dtype=np.float64)


def lookat_quat_ros_wxyz(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> tuple[float, float, float, float]:
    """Compute world quaternion (w, x, y, z) for Isaac Lab Camera with `convention='ros'` (+Z fwd, +X right, +Y down)."""
    fwd = target - eye
    fwd = fwd / max(float(np.linalg.norm(fwd)), 1e-8)
    right = np.cross(fwd, up)
    if np.linalg.norm(right) < 1e-6:
        right = np.cross(fwd, np.array([1.0, 0.0, 0.0]))
    right = right / max(float(np.linalg.norm(right)), 1e-8)
    down = np.cross(fwd, right)
    down = down / max(float(np.linalg.norm(down)), 1e-8)
    R = np.column_stack([right, down, fwd])
    q = rot_to_quat_wxyz(Rotation.from_matrix(R))
    return (float(q[0]), float(q[1]), float(q[2]), float(q[3]))
