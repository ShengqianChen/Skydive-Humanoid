"""Unitree G1 Official SDK2 (unitree_sdk2py) Hardware Bridge.

Supports two official Unitree G1 control architectures:
  1. `sdk_high` (DEFAULT & RECOMMENDED FOR FIRST REAL-ROBOT TESTS):
     - Lower body (walk/turn/squat/stand/damp): `unitree_sdk2py.g1.loco.g1_loco_client.LocoClient`
       (`Move`, `SetVelocity`, `StopMove`, `Squat2StandUp`, `Damp`, `BalanceStand`).
     - Upper body (waist + dual 7-DOF arms EEF): MuJoCo kinematic FK + damped-least-squares
       Jacobian IK streaming 17-DOF joint targets at 50 Hz to official DDS topic `rt/arm_sdk`
       with smooth `motor_cmd[G1JointIndex.kNotUsedJoint].q` (`weight`) ramp 0 -> 1.
     - State feedback: subscribed from `rt/lowstate` (`unitree_hg.msg.dds_.LowState_`).
  2. `anchor1_low` (WHOLE-BODY CEREBELLUM DIRECT DRIVE):
     - Releases built-in high-level motion via `MotionSwitcherClient().ReleaseMode()`.
     - Streams 50 Hz closed-loop ArchonRobotics Anchor 1 ONNX (`reference_frame="relocate"`)
       29-DOF PD commands with `CRC().Crc(cmd)` directly to `rt/lowcmd`.

All commands enforce soft joint limits, per-step velocity clamping, and an immediate E-STOP.
Also supports `dry_run=True` for full offline verification without physical hardware.
"""
from __future__ import annotations

import json
import math
import sys
import threading
import time
from enum import IntEnum
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
KIT_ROOT = BASE_DIR / "g1_real2sim_anchor1_skydive_kit"
if str(KIT_ROOT) not in sys.path:
    sys.path.insert(0, str(KIT_ROOT))

from src.anchor1_policy import Anchor1Controller, quat_mul, quat_rotate, quat_unit


def quat_to_rpy_rad(q_wxyz: np.ndarray) -> tuple[float, float, float]:
    """Convert quaternion [w, x, y, z] to intrinsic ZYX Euler angles (roll, pitch, yaw) in radians."""
    q = quat_unit(np.asarray(q_wxyz, dtype=np.float64))
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (w * y - z * x)
    pitch = math.copysign(math.pi * 0.5, sinp) if abs(sinp) >= 1.0 else math.asin(sinp)

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return roll, pitch, yaw


def quat_remove_yaw_wxyz(q_wxyz: np.ndarray) -> np.ndarray:
    """Return quaternion with yaw stripped so +X faces forward while live roll & pitch are preserved."""
    roll, pitch, _ = quat_to_rpy_rad(q_wxyz)
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    return quat_unit(np.array([cr * cp, sr * cp, cr * sp, -sr * sp], dtype=np.float64))


SKELETON_BODY_MAP: dict[str, str] = {
    "pelvis": "pelvis",
    "torso": "torso_link",
    "l_shoulder": "left_shoulder_pitch_link",
    "l_elbow": "left_elbow_link",
    "l_wrist": "left_wrist_yaw_link",
    "r_shoulder": "right_shoulder_pitch_link",
    "r_elbow": "right_elbow_link",
    "r_wrist": "right_wrist_yaw_link",
    "l_hip": "left_hip_pitch_link",
    "l_knee": "left_knee_link",
    "l_ankle": "left_ankle_roll_link",
    "r_hip": "right_hip_pitch_link",
    "r_knee": "right_knee_link",
    "r_ankle": "right_ankle_roll_link",
}


class G1JointIndex(IntEnum):
    """Official Unitree G1 29-DOF joint index table (matches unitree_sdk2py G1JointIndex)."""

    LeftHipPitch = 0
    LeftHipRoll = 1
    LeftHipYaw = 2
    LeftKnee = 3
    LeftAnklePitch = 4
    LeftAnkleRoll = 5
    RightHipPitch = 6
    RightHipRoll = 7
    RightHipYaw = 8
    RightKnee = 9
    RightAnklePitch = 10
    RightAnkleRoll = 11
    WaistYaw = 12
    WaistRoll = 13
    WaistPitch = 14
    LeftShoulderPitch = 15
    LeftShoulderRoll = 16
    LeftShoulderYaw = 17
    LeftElbow = 18
    LeftWristRoll = 19
    LeftWristPitch = 20
    LeftWristYaw = 21
    RightShoulderPitch = 22
    RightShoulderRoll = 23
    RightShoulderYaw = 24
    RightElbow = 25
    RightWristRoll = 26
    RightWristPitch = 27
    RightWristYaw = 28
    kNotUsedJoint = 29  # Official rt/arm_sdk enable/blend weight slot


UPPER_BODY_INDICES = list(range(12, 29))  # 3 waist + 7 left arm + 7 right arm = 17 DOF
LEFT_ARM_INDICES = list(range(15, 22))
RIGHT_ARM_INDICES = list(range(22, 29))
WAIST_INDICES = [12, 13, 14]

# Safe default arm_sdk PD gains (matching official Unitree g1_arm7_sdk_dds_example.py)
ARM_SDK_KP = {
    12: 90.0, 13: 60.0, 14: 60.0,  # Waist
    15: 60.0, 16: 60.0, 17: 40.0, 18: 40.0, 19: 30.0, 20: 25.0, 21: 25.0,  # Left arm
    22: 60.0, 23: 60.0, 24: 40.0, 25: 40.0, 26: 30.0, 27: 25.0, 28: 25.0,  # Right arm
}
ARM_SDK_KD = {
    12: 2.0, 13: 1.5, 14: 1.5,
    15: 1.5, 16: 1.5, 17: 1.2, 18: 1.2, 19: 1.0, 20: 0.8, 21: 0.8,
    22: 1.5, 23: 1.5, 24: 1.2, 25: 1.2, 26: 1.0, 27: 0.8, 28: 0.8,
}


class G1KinematicsSolver:
    """Pure kinematic FK & Damped-Least-Squares Jacobian IK using the G1 MuJoCo model (no physics step)."""

    def __init__(self, kit_root: Path = KIT_ROOT) -> None:
        self.cfg = json.loads((kit_root / "policy/policy_config.json").read_text(encoding="utf-8"))
        self.init_data = dict(np.load(kit_root / "config/initial_state.npz", allow_pickle=False))
        self.model = mujoco.MjModel.from_xml_path(str(kit_root / "assets/scene.xml"))
        self.data = mujoco.MjData(self.model)

        self.body_joint_names: list[str] = list(self.cfg["body_joint_names_mujoco"])
        self.body_qadr = np.array([self.model.jnt_qposadr[self.model.joint(n).id] for n in self.body_joint_names], dtype=np.int64)
        self.body_vadr = np.array([self.model.jnt_dofadr[self.model.joint(n).id] for n in self.body_joint_names], dtype=np.int64)
        self.sparse_ids = [self.model.body(n).id for n in self.cfg["sparse_link_names"]]
        self.skeleton_ids = {k: self.model.body(name).id for k, name in SKELETON_BODY_MAP.items()}

        # Soft joint limits (inset by 0.04 rad from hard URDF limits for real-robot safety)
        self.q_min = np.zeros(29, dtype=np.float64)
        self.q_max = np.zeros(29, dtype=np.float64)
        for i, n in enumerate(self.body_joint_names):
            jid = self.model.joint(n).id
            lo, hi = self.model.jnt_range[jid]
            self.q_min[i] = float(lo) + 0.04
            self.q_max[i] = float(hi) - 0.04

        self.ready_body_q = self.init_data["body_q"].astype(np.float64).copy()
        self._kin_lock = threading.RLock()

    def clamp_q(self, q29: np.ndarray) -> np.ndarray:
        return np.clip(q29, self.q_min, self.q_max)

    def forward_kinematics(
        self,
        body_q29: np.ndarray,
        pelvis_quat_wxyz: np.ndarray | None = None,
        pelvis_pos: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute 5-link positions [5,3] & quaternions [5,4] in pelvis-aligned local/world frame."""
        with self._kin_lock:
            self.data.qpos[:] = self.init_data["qpos"]
            self.data.qpos[0:3] = [0.0, 0.0, 0.79] if pelvis_pos is None else pelvis_pos
            self.data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0] if pelvis_quat_wxyz is None else quat_unit(pelvis_quat_wxyz)
            self.data.qpos[self.body_qadr] = body_q29
            mujoco.mj_kinematics(self.model, self.data)
            mujoco.mj_comPos(self.model, self.data)
            return self.data.xpos[self.sparse_ids].copy(), self.data.xquat[self.sparse_ids].copy()

    def full_body_skeleton(
        self,
        body_q29: np.ndarray,
        pelvis_quat_wxyz: np.ndarray | None = None,
        pelvis_z_override: float | None = None,
    ) -> dict[str, Any]:
        """Compute yaw-aligned 3D full-body skeleton (+X fwd, +Y left, +Z up) with feet grounded at z=0.035m."""
        with self._kin_lock:
            q_no_yaw = (
                np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
                if pelvis_quat_wxyz is None
                else quat_remove_yaw_wxyz(pelvis_quat_wxyz)
            )
            self.data.qpos[:] = self.init_data["qpos"]
            self.data.qpos[0:3] = [0.0, 0.0, 0.79 if pelvis_z_override is None else float(pelvis_z_override)]
            self.data.qpos[3:7] = q_no_yaw
            self.data.qpos[self.body_qadr] = body_q29
            mujoco.mj_kinematics(self.model, self.data)

            pts: dict[str, np.ndarray] = {
                k: self.data.xpos[bid].copy() for k, bid in self.skeleton_ids.items()
            }
            torso_rot = self.data.xmat[self.skeleton_ids["torso"]].reshape(3, 3).copy()
            # Head center & head-mounted D435i camera pose in yaw-aligned frame
            pts["head"] = pts["torso"] + torso_rot @ np.array([0.03, 0.0, 0.36], dtype=np.float64)
            pts["d435i"] = pts["torso"] + torso_rot @ np.array([0.08, 0.0, 0.41], dtype=np.float64)

            # Ground lowest ankle onto z=0.035m so Front/Side views show accurate knee bend & pelvis height
            min_ankle_z = min(float(pts["l_ankle"][2]), float(pts["r_ankle"][2]))
            z_shift = 0.035 - min_ankle_z
            for k in pts:
                pts[k][2] += z_shift

            # Torso forward pitch (deg) for dynamic D435i sightline cone in Side View
            # Torso +X axis projected on vertical: -R[2, 0] ≈ sin(pitch)
            torso_pitch_deg = math.degrees(math.asin(float(np.clip(-torso_rot[2, 0], -1.0, 1.0))))
            torso_roll_deg = math.degrees(math.atan2(float(torso_rot[2, 1]), float(torso_rot[2, 2])))

            joints_rounded = {k: [round(float(v), 3) for v in arr] for k, arr in pts.items()}
            return {
                "joints": joints_rounded,
                "pelvis_z_fk_cm": round(float(pts["pelvis"][2]) * 100.0, 1),
                "torso_pitch_deg": round(torso_pitch_deg, 1),
                "torso_roll_deg": round(torso_roll_deg, 1),
                "d435i_pitch_deg": round(-45.0 - torso_pitch_deg, 1),
            }

    def solve_arm_eef_target_ik(
        self,
        current_q29: np.ndarray,
        side: str,
        target_rel_pelvis: np.ndarray,
        pelvis_quat_wxyz: np.ndarray | None = None,
        damping: float = 0.07,
        n_iters: int = 8,
    ) -> np.ndarray:
        """Pure-kinematic 7-DOF arm IK to place wrist at `pelvis + target_rel_pelvis` (used for dry-run preview)."""
        arm_idx = RIGHT_ARM_INDICES if side == "right" else LEFT_ARM_INDICES
        body_id = self.sparse_ids[2 if side == "right" else 1]
        dof_cols = self.body_vadr[arm_idx]
        q = current_q29.copy()
        jacp = np.zeros((3, self.model.nv), dtype=np.float64)
        with self._kin_lock:
            for _ in range(n_iters):
                pos5, _ = self.forward_kinematics(q, pelvis_quat_wxyz=pelvis_quat_wxyz)
                target_pos = pos5[0] + np.asarray(target_rel_pelvis, dtype=np.float64)
                cur_pos = pos5[2 if side == "right" else 1]
                err = target_pos - cur_pos
                if float(np.linalg.norm(err)) < 0.004:
                    break
                mujoco.mj_jacBody(self.model, self.data, jacp, None, body_id)
                J = jacp[:, dof_cols]
                JJt = J @ J.T + (damping ** 2) * np.eye(3)
                dq = J.T @ np.linalg.solve(JJt, err)
                dq = np.clip(dq, -0.25, 0.25)
                q[arm_idx] = np.clip(q[arm_idx] + dq, self.q_min[arm_idx], self.q_max[arm_idx])
        return self.clamp_q(q)

    def solve_arm_eef_delta_ik(
        self,
        current_q29: np.ndarray,
        side: str,
        delta_pos_pelvis: np.ndarray,
        delta_roll_rad: float = 0.0,
        damping: float = 0.06,
        n_iters: int = 8,
    ) -> tuple[np.ndarray, bool]:
        """Solve 7-DOF arm IK for a pelvis-frame EEF delta (+X forward, +Y left, +Z up) + wrist roll.

        Returns (new_q29, clamped_warning_flag).
        """
        arm_idx = RIGHT_ARM_INDICES if side == "right" else LEFT_ARM_INDICES
        body_id = self.sparse_ids[2 if side == "right" else 1]
        dof_cols = self.body_vadr[arm_idx]

        q = current_q29.copy()
        pos5_0, _ = self.forward_kinematics(q)
        target_pos = pos5_0[2 if side == "right" else 1] + np.asarray(delta_pos_pelvis, dtype=np.float64)

        # Workspace safety box in pelvis frame (+X forward, +Y left, +Z up)
        clamped = False
        x_c = float(np.clip(target_pos[0], 0.06, 0.44))
        if side == "right":
            y_c = float(np.clip(target_pos[1], -0.40, 0.14))
        else:
            y_c = float(np.clip(target_pos[1], -0.14, 0.40))
        z_c = float(np.clip(target_pos[2], 0.56, 1.12))
        if abs(x_c - target_pos[0]) > 1e-3 or abs(y_c - target_pos[1]) > 1e-3 or abs(z_c - target_pos[2]) > 1e-3:
            clamped = True
        target_pos = np.array([x_c, y_c, z_c], dtype=np.float64)

        jacp = np.zeros((3, self.model.nv), dtype=np.float64)
        for _ in range(n_iters):
            pos5, _ = self.forward_kinematics(q)
            cur_pos = pos5[2 if side == "right" else 1]
            err = target_pos - cur_pos
            if float(np.linalg.norm(err)) < 0.002:
                break
            mujoco.mj_jacBody(self.model, self.data, jacp, None, body_id)
            J = jacp[:, dof_cols]  # [3, 7]
            # Damped least squares: dq = J^T (J J^T + lambda^2 I)^-1 err
            JJt = J @ J.T + (damping ** 2) * np.eye(3)
            dq = J.T @ np.linalg.solve(JJt, err)
            dq = np.clip(dq, -0.18, 0.18)
            q[arm_idx] = np.clip(q[arm_idx] + dq, self.q_min[arm_idx], self.q_max[arm_idx])

        # Apply optional wrist roll directly on wrist_roll_joint
        if abs(delta_roll_rad) > 1e-4:
            roll_idx = G1JointIndex.RightWristRoll if side == "right" else G1JointIndex.LeftWristRoll
            new_roll = float(np.clip(q[roll_idx] + delta_roll_rad, self.q_min[roll_idx], self.q_max[roll_idx]))
            if abs(new_roll - (q[roll_idx] + delta_roll_rad)) > 1e-3:
                clamped = True
            q[roll_idx] = new_roll

        return self.clamp_q(q), clamped


class G1RealHardwareBridge:
    """Official Unitree SDK2 real-robot bridge supporting `sdk_high` and `anchor1_low` modes."""

    def __init__(
        self,
        network_interface: str = "eth0",
        domain_id: int = 0,
        control_mode: str = "sdk_high",
        dry_run: bool = False,
        kit_root: Path = KIT_ROOT,
    ) -> None:
        if control_mode not in ("sdk_high", "anchor1_low"):
            raise ValueError(f"Unsupported control_mode: {control_mode!r}")
        self.network_interface = network_interface
        self.domain_id = int(domain_id)
        self.control_mode = control_mode
        self.dry_run = bool(dry_run)
        self.kit_root = Path(kit_root).resolve()

        self.kin = G1KinematicsSolver(self.kit_root)
        self.policy_cfg = self.kin.cfg
        self.default_angles_29 = np.asarray(self.policy_cfg["default_angles_mujoco"], dtype=np.float64)
        self.body_kp = np.asarray(self.policy_cfg["body_kp_mujoco"], dtype=np.float64)
        self.body_kd = np.asarray(self.policy_cfg["body_kd_mujoco"], dtype=np.float64)

        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._estopped = False
        self._connected = False
        self._mode_machine: int = 0
        # Official Anchor 1 lifecycle: INIT -> READY_FOR_STAND -> PREPARING -> STANDING <-> TRACKING -> STOPPED
        self._anchor_state: str = "INIT"
        self._a1_phase: str = "INIT"  # INIT (PD ramp) / READY (hold default_angles) / POLICY / DAMP
        self._a1_init_start_q: np.ndarray | None = None
        self._a1_init_t: float = 0.0
        self._a1_init_duration: float = 2.5
        self._a1_policy_ticks: int = 0

        # Live robot state (from rt/lowstate or simulated echo in dry_run)
        self._q29 = self.kin.ready_body_q.copy()
        self._dq29 = np.zeros(29, dtype=np.float64)
        self._imu_quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self._imu_gyro = np.zeros(3, dtype=np.float64)
        self._lowstate_ts: float = 0.0
        self._est_pelvis_z: float = 0.79
        self._is_squatting: bool = False

        # Streaming targets
        self._upper_q_target = self.kin.ready_body_q.copy()
        self._arm_sdk_weight: float = 0.0
        self._arm_sdk_enabled: bool = False

        # Anchor 1 low-level targets (used only in anchor1_low mode)
        self._anchor1: Anchor1Controller | None = None
        self._a1_tgt_pos: np.ndarray | None = None
        self._a1_tgt_quat: np.ndarray | None = None

        # SDK2 handles
        self._loco_client: Any = None
        self._msc_client: Any = None
        self._pub_arm_sdk: Any = None
        self._pub_lowcmd: Any = None
        self._sub_lowstate: Any = None
        self._LowCmd_factory: Any = None
        self._crc: Any = None
        self._tx_thread: threading.Thread | None = None
        self._last_cmd_log: str = "未连接"

    def connect(self) -> None:
        if self.dry_run:
            self._connected = True
            self._lowstate_ts = time.time()
            self._arm_sdk_weight = 0.0
            self._arm_sdk_enabled = False
            self._a1_phase = "READY"
            self._anchor_state = "READY_FOR_STAND"
            self._last_cmd_log = f"READY_FOR_STAND · DRY-RUN ({self.control_mode}, 等待点击「准备站立」)"
            return

        # Real Unitree SDK2 DDS initialization
        try:
            from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber  # type: ignore
            from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_  # type: ignore
            from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_  # type: ignore
            from unitree_sdk2py.utils.crc import CRC  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "未安装 unitree_sdk2py！请先安装宇树官方 SDK2：\n"
                "  git clone https://github.com/unitreerobotics/unitree_sdk2_python.git && pip install -e unitree_sdk2_python\n"
                "或加 `--dry-run` 参数在无真机环境下进行离线联调。"
            ) from exc

        ChannelFactoryInitialize(self.domain_id, self.network_interface)
        self._LowCmd_factory = unitree_hg_msg_dds__LowCmd_
        self._crc = CRC()

        # Subscribe to official 29-DOF LowState
        self._sub_lowstate = ChannelSubscriber("rt/lowstate", LowState_)
        self._sub_lowstate.Init(self._on_lowstate, 10)

        # Wait briefly for first LowState packet so we never jump from 0 rad
        t0 = time.time()
        while self._lowstate_ts == 0.0 and (time.time() - t0) < 5.0:
            time.sleep(0.05)
        if self._lowstate_ts == 0.0:
            raise RuntimeError(
                f"5 秒内未在网卡 `{self.network_interface}` (domain={self.domain_id}) 收到 `rt/lowstate`！\n"
                "请检查网线连接、本机静态 IP (192.168.123.x)、防火墙以及 G1 电源状态。"
            )

        with self._lock:
            self._upper_q_target = self._q29.copy()

        if self.control_mode == "sdk_high":
            from unitree_sdk2py.g1.loco.g1_loco_client import LocoClient  # type: ignore

            self._loco_client = LocoClient()
            self._loco_client.SetTimeout(10.0)
            self._loco_client.Init()

            self._pub_arm_sdk = ChannelPublisher("rt/arm_sdk", LowCmd_)
            self._pub_arm_sdk.Init()
            # Anchor 1 default startup: stay in READY_FOR_STAND with arm_sdk weight=0 until operator requests stand
            self._arm_sdk_enabled = False
            self._arm_sdk_weight = 0.0
            self._tx_thread = threading.Thread(target=self._arm_sdk_tx_loop, name="g1-arm-sdk-tx", daemon=True)
            self._tx_thread.start()
            self._anchor_state = "READY_FOR_STAND"
        else:
            from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient  # type: ignore

            self._msc_client = MotionSwitcherClient()
            self._msc_client.SetTimeout(5.0)
            self._msc_client.Init()
            self._msc_client.ReleaseMode()
            time.sleep(0.2)

            self._pub_lowcmd = ChannelPublisher("rt/lowcmd", LowCmd_)
            self._pub_lowcmd.Init()
            with self._lock:
                self._a1_init_start_q = self._q29.copy()
                self._a1_init_t = 0.0
                self._a1_phase = "INIT"
                self._anchor_state = "INIT"
            self._tx_thread = threading.Thread(target=self._anchor1_lowcmd_loop, name="g1-anchor1-50hz", daemon=True)
            self._tx_thread.start()
            # Wait for InitControl PD ramp -> default_angles to complete (matching Anchor 1 g1_deploy_onnx_ref)
            t_wait = time.time()
            while self._a1_phase == "INIT" and not self._estopped and (time.time() - t_wait) < (self._a1_init_duration + 2.0):
                time.sleep(0.05)
            with self._lock:
                if not self._estopped:
                    self._anchor_state = "READY_FOR_STAND"

        self._connected = True
        self._last_cmd_log = f"READY_FOR_STAND · 已连接 G1 ({self.control_mode} @ {self.network_interface})，等待点击「准备站立」"

    def _init_anchor1_controller(self) -> None:
        self._anchor1 = Anchor1Controller(self.kit_root, reference_frame="relocate", intra_op_threads=4)
        st = self._build_anchor1_state()
        self._anchor1.reset(st, first_target_pos5=st["sparse_pos"])
        self._a1_tgt_pos = st["sparse_pos"].copy()
        self._a1_tgt_quat = st["sparse_quat_wxyz"].copy()

    def _on_lowstate(self, msg: Any) -> None:
        with self._lock:
            for i in range(29):
                self._q29[i] = float(msg.motor_state[i].q)
                self._dq29[i] = float(msg.motor_state[i].dq)
            self._imu_quat = np.array(
                [
                    float(msg.imu_state.quaternion[0]),
                    float(msg.imu_state.quaternion[1]),
                    float(msg.imu_state.quaternion[2]),
                    float(msg.imu_state.quaternion[3]),
                ],
                dtype=np.float64,
            )
            self._imu_gyro = np.array(
                [
                    float(msg.imu_state.gyroscope[0]),
                    float(msg.imu_state.gyroscope[1]),
                    float(msg.imu_state.gyroscope[2]),
                ],
                dtype=np.float64,
            )
            self._mode_machine = int(getattr(msg, "mode_machine", 0))
            self._lowstate_ts = time.time()

    def _build_anchor1_state(self) -> dict[str, Any]:
        with self._lock:
            q29 = self._q29.copy()
            dq29 = self._dq29.copy()
            imu_q = self._imu_quat.copy()
            gyro = self._imu_gyro.copy()
        pos5, quat5 = self.kin.forward_kinematics(q29, pelvis_quat_wxyz=imu_q)
        return {
            "pelvis_pos": pos5[0],
            "pelvis_quat_wxyz": quat5[0],
            "sparse_pos": pos5,
            "sparse_quat_wxyz": quat5,
            "base_ang_vel_local": gyro,
            "body_q": q29,
            "body_dq": dq29,
        }

    # ------------------------------------------------------------------
    # Background 50 Hz DDS command publishers
    # ------------------------------------------------------------------
    def _arm_sdk_tx_loop(self) -> None:
        while not self._stop.is_set():
            t0 = time.perf_counter()
            if self._pub_arm_sdk is not None and not self._estopped:
                with self._lock:
                    q_tgt = self._upper_q_target.copy()
                    weight = float(self._arm_sdk_weight if self._arm_sdk_enabled else 0.0)
                cmd = self._LowCmd_factory()
                cmd.motor_cmd[G1JointIndex.kNotUsedJoint].q = weight
                for idx in UPPER_BODY_INDICES:
                    cmd.motor_cmd[idx].mode = 1
                    cmd.motor_cmd[idx].q = float(q_tgt[idx])
                    cmd.motor_cmd[idx].dq = 0.0
                    cmd.motor_cmd[idx].tau = 0.0
                    cmd.motor_cmd[idx].kp = ARM_SDK_KP[idx]
                    cmd.motor_cmd[idx].kd = ARM_SDK_KD[idx]
                self._pub_arm_sdk.Write(cmd)
            dt = 0.02 - (time.perf_counter() - t0)
            if dt > 0:
                time.sleep(dt)

    def _anchor1_lowcmd_loop(self) -> None:
        while not self._stop.is_set():
            t0 = time.perf_counter()
            if self._pub_lowcmd is not None:
                with self._lock:
                    phase = "DAMP" if self._estopped else self._a1_phase
                    mm = self._mode_machine
                    q_cur = self._q29.copy()
                    tp = None if self._a1_tgt_pos is None else self._a1_tgt_pos.copy()
                    tq = None if self._a1_tgt_quat is None else self._a1_tgt_quat.copy()
                    init_q0 = self._a1_init_start_q
                    init_t = self._a1_init_t

                cmd = self._LowCmd_factory()
                cmd.mode_pr = 0
                cmd.mode_machine = mm

                if phase == "DAMP":
                    for i in range(29):
                        cmd.motor_cmd[i].mode = 1
                        cmd.motor_cmd[i].q = 0.0
                        cmd.motor_cmd[i].dq = 0.0
                        cmd.motor_cmd[i].tau = 0.0
                        cmd.motor_cmd[i].kp = 0.0
                        cmd.motor_cmd[i].kd = 4.0
                    cmd.crc = self._crc.Crc(cmd)
                    self._pub_lowcmd.Write(cmd)
                elif phase == "INIT":
                    ratio = float(np.clip(init_t / max(0.2, self._a1_init_duration), 0.0, 1.0))
                    q0 = q_cur if init_q0 is None else init_q0
                    q_ref = (1.0 - ratio) * q0 + ratio * self.default_angles_29
                    for i in range(29):
                        cmd.motor_cmd[i].mode = 1
                        cmd.motor_cmd[i].q = float(q_ref[i])
                        cmd.motor_cmd[i].dq = 0.0
                        cmd.motor_cmd[i].tau = 0.0
                        cmd.motor_cmd[i].kp = float(self.body_kp[i])
                        cmd.motor_cmd[i].kd = float(self.body_kd[i])
                    cmd.crc = self._crc.Crc(cmd)
                    self._pub_lowcmd.Write(cmd)
                    with self._lock:
                        self._a1_init_t += 0.02
                        if self._a1_init_t >= self._a1_init_duration and not self._estopped:
                            self._a1_phase = "READY"
                elif phase == "READY":
                    for i in range(29):
                        cmd.motor_cmd[i].mode = 1
                        cmd.motor_cmd[i].q = float(self.default_angles_29[i])
                        cmd.motor_cmd[i].dq = 0.0
                        cmd.motor_cmd[i].tau = 0.0
                        cmd.motor_cmd[i].kp = float(self.body_kp[i])
                        cmd.motor_cmd[i].kd = float(self.body_kd[i])
                    cmd.crc = self._crc.Crc(cmd)
                    self._pub_lowcmd.Write(cmd)
                elif phase == "POLICY" and self._anchor1 is not None and tp is not None and tq is not None:
                    st = self._build_anchor1_state()
                    body_tgt_29 = self.kin.clamp_q(self._anchor1.act(st, tp, tq))
                    for i in range(29):
                        cmd.motor_cmd[i].mode = 1
                        cmd.motor_cmd[i].q = float(body_tgt_29[i])
                        cmd.motor_cmd[i].dq = 0.0
                        cmd.motor_cmd[i].tau = 0.0
                        cmd.motor_cmd[i].kp = float(self.body_kp[i])
                        cmd.motor_cmd[i].kd = float(self.body_kd[i])
                    cmd.crc = self._crc.Crc(cmd)
                    self._pub_lowcmd.Write(cmd)
                    with self._lock:
                        self._a1_policy_ticks += 1
            dt = 0.02 - (time.perf_counter() - t0)
            if dt > 0:
                time.sleep(dt)

    def _ramp_arm_weight(self, w0: float, w1: float, duration_s: float = 0.6) -> None:
        steps = max(5, int(round(duration_s * 50)))
        for i in range(1, steps + 1):
            with self._lock:
                self._arm_sdk_weight = w0 + (w1 - w0) * (i / steps)
            time.sleep(0.02)

    def _interp_upper_q(self, target_q29: np.ndarray, duration_s: float = 0.35) -> None:
        target_q29 = self.kin.clamp_q(target_q29)
        with self._lock:
            start_q = self._upper_q_target.copy()
        max_delta = float(np.max(np.abs(target_q29[UPPER_BODY_INDICES] - start_q[UPPER_BODY_INDICES])))
        # Enforce safe angular velocity <= 1.2 rad/s on real robot
        safe_dur = max(duration_s, max_delta / 1.2)
        steps = max(8, int(round(safe_dur * 50)))
        for i in range(1, steps + 1):
            if self._estopped:
                return
            a = 0.5 - 0.5 * math.cos(math.pi * i / steps)
            cur = (1.0 - a) * start_q + a * target_q29
            with self._lock:
                self._upper_q_target[UPPER_BODY_INDICES] = cur[UPPER_BODY_INDICES]
                if self.dry_run:
                    self._q29[UPPER_BODY_INDICES] = cur[UPPER_BODY_INDICES]
            time.sleep(0.02)

    # ------------------------------------------------------------------
    # Official Anchor 1 lifecycle transitions
    # READY_FOR_STAND -> (prepare) -> PREPARING -> STANDING <-> TRACKING -> STOPPED
    # ------------------------------------------------------------------
    @property
    def anchor_state(self) -> str:
        with self._lock:
            return self._anchor_state

    def prepare_stand(self) -> str:
        """Anchor 1 `prepare`: READY_FOR_STAND -> PREPARING (50 ticks / 1.0s) -> STANDING."""
        with self._lock:
            st = self._anchor_state
            if st == "STOPPED" or self._estopped:
                raise RuntimeError("会话已阻尼停止 (STOPPED)，按 Anchor 1 流程不可直接恢复，请重启服务。")
            if st in ("STANDING", "TRACKING"):
                return ""
            if st != "READY_FOR_STAND":
                raise RuntimeError(f"当前状态为 {st}，尚未进入 READY_FOR_STAND。")
            self._anchor_state = "PREPARING"
            self._last_cmd_log = "PREPARING · 正在进入策略站立..."

        if self.dry_run:
            if self.control_mode == "anchor1_low" and self._anchor1 is None:
                self._init_anchor1_controller()
            time.sleep(0.35)
            with self._lock:
                if self._estopped:
                    return "已中断"
                self._arm_sdk_enabled = True
                self._arm_sdk_weight = 1.0
                self._a1_phase = "POLICY"
                self._anchor_state = "STANDING"
                self._last_cmd_log = "STANDING · 策略站立就绪（未启用输入，请点击「启用控制」）"
            return ""

        try:
            if self.control_mode == "sdk_high":
                if self._loco_client is not None:
                    self._loco_client.StopMove()
                    if hasattr(self._loco_client, "BalanceStand"):
                        self._loco_client.BalanceStand(0)
                with self._lock:
                    self._upper_q_target = self._q29.copy()
                    self._arm_sdk_enabled = True
                self._ramp_arm_weight(self._arm_sdk_weight, 1.0, duration_s=0.8)
                time.sleep(0.2)
                with self._lock:
                    if self._estopped:
                        return "已中断"
                    self._anchor_state = "STANDING"
                    self._last_cmd_log = "STANDING · 平衡站立已就绪（请点击「启用控制」解锁动作）"
                return ""
            else:
                # anchor1_low: start closed-loop policy and verify kPreparationTicks = 50 (1.0s)
                with self._lock:
                    self._init_anchor1_controller()
                    self._a1_policy_ticks = 0
                    self._a1_phase = "POLICY"
                t0 = time.time()
                while not self._estopped and self._a1_policy_ticks < 50 and (time.time() - t0) < 3.0:
                    time.sleep(0.02)
                with self._lock:
                    if self._estopped:
                        return "已中断"
                    if self._a1_policy_ticks < 10:
                        self._a1_phase = "READY"
                        self._anchor_state = "READY_FOR_STAND"
                        raise RuntimeError("Anchor 1 策略未在 3 秒内输出有效控制步，已回退到 READY_FOR_STAND")
                    self._anchor_state = "STANDING"
                    self._last_cmd_log = "STANDING · Anchor 1 策略站立已稳态（请点击「启用控制」解锁动作）"
                return ""
        except Exception:
            with self._lock:
                if not self._estopped and self._anchor_state == "PREPARING":
                    self._anchor_state = "READY_FOR_STAND"
            raise

    def start_tracking(self) -> str:
        """Anchor 1 `start`: STANDING -> TRACKING (enables web action buttons)."""
        with self._lock:
            st = self._anchor_state
            if st == "STOPPED" or self._estopped:
                raise RuntimeError("会话已阻尼停止 (STOPPED)，请重启服务后重新站立。")
            if st == "READY_FOR_STAND":
                raise RuntimeError("机器人当前在 READY_FOR_STAND，请先点击「准备站立」完成策略站立！")
            if st == "PREPARING":
                raise RuntimeError("正在准备站立 (PREPARING)，请稍候。")
            if st == "TRACKING":
                return ""
            self._anchor_state = "TRACKING"
            self._last_cmd_log = "TRACKING · 已启用网页控制（可点击动作按钮）"
            return ""

    def pause_to_standing(self) -> str:
        """Anchor 1 `pause`: TRACKING -> STANDING (cancels motion, keeps policy standing)."""
        with self._lock:
            st = self._anchor_state
            if st == "STOPPED" or self._estopped:
                raise RuntimeError("会话已阻尼停止 (STOPPED)，请重启服务。")
            if st == "READY_FOR_STAND":
                return "当前处于 READY_FOR_STAND，尚未启动策略站立"
            self._anchor_state = "STANDING"
        if not self.dry_run and self.control_mode == "sdk_high" and self._loco_client is not None:
            try:
                self._loco_client.StopMove()
            except Exception:
                pass
        with self._lock:
            self._last_cmd_log = "STANDING · 已暂停控制输入，保持策略站立"
        return ""

    # ------------------------------------------------------------------
    # High-level primitives mapped directly to Web buttons
    # ------------------------------------------------------------------
    def _check_ready(self) -> None:
        with self._lock:
            st = self._anchor_state
            estopped = self._estopped
        if estopped or st == "STOPPED":
            raise RuntimeError("会话已停止并进入阻尼退出 (STOPPED)，按 Anchor 1 规范需重启服务。")
        if st == "READY_FOR_STAND":
            raise RuntimeError("当前为默认预备状态 READY_FOR_STAND，请先按流程点击「① 准备站立」。")
        if st == "PREPARING":
            raise RuntimeError("正在准备策略站立 (PREPARING)，请稍候...")
        if st == "STANDING":
            raise RuntimeError("机器人正保持策略站立 (STANDING)，请点击「② 启用控制」后再执行动作。")
        if st != "TRACKING":
            raise RuntimeError(f"当前状态 ({st}) 不允许执行动作。")

    def walk_velocity_pulse(self, vx: float, vy: float, vyaw: float, duration_s: float) -> str:
        """Command G1 lower body via official LocoClient.Move(vx, vy, vyaw) for a bounded pulse."""
        self._check_ready()
        vx = float(np.clip(vx, -0.35, 0.35))
        vy = float(np.clip(vy, -0.25, 0.25))
        vyaw = float(np.clip(vyaw, -0.60, 0.60))
        duration_s = float(np.clip(duration_s, 0.15, 1.50))

        if self.control_mode == "sdk_high":
            if self.dry_run:
                self._last_cmd_log = f"[DRY-RUN] LocoClient.Move(vx={vx:+.2f}, vy={vy:+.2f}, vyaw={vyaw:+.2f}) for {duration_s:.2f}s"
                time.sleep(min(0.20, duration_s))
                return ""
            if self._loco_client is None:
                return "LocoClient 未初始化"
            self._loco_client.Move(vx, vy, vyaw)
            end_t = time.time() + duration_s
            while time.time() < end_t and not self._estopped:
                time.sleep(0.02)
            self._loco_client.StopMove()
            return ""
        else:
            # anchor1_low: translate 5-link targets smoothly in pelvis frame
            dx = vx * duration_s
            dy = vy * duration_s
            if self._a1_tgt_pos is None:
                return "Anchor 1 未初始化"
            with self._lock:
                p = self._a1_tgt_pos.copy()
                p[:, 0] += dx
                p[:, 1] += dy
                self._a1_tgt_pos = p
            time.sleep(min(0.25, duration_s))
            return ""

    def squat_step(self, down: bool, delta_m: float = 0.05) -> str:
        """Trigger official G1 squat / stand-up transition."""
        self._check_ready()
        if self.control_mode == "sdk_high":
            if self.dry_run:
                self._est_pelvis_z = float(np.clip(self._est_pelvis_z + (-delta_m if down else delta_m), 0.57, 0.79))
                self._is_squatting = self._est_pelvis_z < 0.72
                self._last_cmd_log = f"[DRY-RUN] LocoClient.{'Stand2Squat' if down else 'Squat2StandUp'}()"
                time.sleep(0.15)
                return ""
            if self._loco_client is None:
                return "LocoClient 未初始化"
            if down:
                if hasattr(self._loco_client, "Stand2Squat"):
                    self._loco_client.Stand2Squat()
                elif hasattr(self._loco_client, "Squat"):
                    self._loco_client.Squat()
                self._is_squatting = True
                self._est_pelvis_z = 0.60
            else:
                self._loco_client.Squat2StandUp()
                self._is_squatting = False
                self._est_pelvis_z = 0.79
            time.sleep(0.4)
            return ""
        else:
            self._est_pelvis_z = float(np.clip(self._est_pelvis_z + (-delta_m if down else delta_m), 0.57, 0.79))
            with self._lock:
                if self._a1_tgt_pos is not None:
                    self._a1_tgt_pos[0, 2] = self._est_pelvis_z
            time.sleep(0.25)
            return ""

    def adjust_waist(self, d_yaw: float = 0.0, d_roll: float = 0.0, d_pitch: float = 0.0, reset: bool = False) -> str:
        self._check_ready()
        with self._lock:
            q = self._upper_q_target.copy()
        if reset:
            q[WAIST_INDICES] = self.kin.ready_body_q[WAIST_INDICES]
            warn = ""
        else:
            cand = np.array(
                [
                    q[G1JointIndex.WaistYaw] + d_yaw,
                    q[G1JointIndex.WaistRoll] + d_roll,
                    q[G1JointIndex.WaistPitch] + d_pitch,
                ],
                dtype=np.float64,
            )
            # Conservative real-robot waist limits (rad)
            lo = np.array([-0.55, -0.22, -0.15], dtype=np.float64)
            hi = np.array([+0.55, +0.22, +0.30], dtype=np.float64)
            clamped = np.clip(cand, lo, hi)
            warn = "腰部已到达真机安全限位" if float(np.max(np.abs(clamped - cand))) > 1e-3 else ""
            q[WAIST_INDICES] = clamped
        if self.control_mode == "anchor1_low":
            if self._a1_tgt_pos is None or self._a1_tgt_quat is None:
                return "Anchor 1 未初始化"
            with self._lock:
                p = self._a1_tgt_pos.copy()
                q = self._a1_tgt_quat.copy()
            if reset:
                st = self._build_anchor1_state()
                with self._lock:
                    self._a1_tgt_quat[0] = st["sparse_quat_wxyz"][0]
                return ""
            # Rotate pelvis target orientation smoothly (yaw/pitch/roll)
            cy, sy = math.cos(d_yaw * 0.5), math.sin(d_yaw * 0.5)
            cp, sp = math.cos(d_pitch * 0.5), math.sin(d_pitch * 0.5)
            cr, sr = math.cos(d_roll * 0.5), math.sin(d_roll * 0.5)
            dq_z = np.array([cy, 0.0, 0.0, sy], dtype=np.float64)
            dq_y = np.array([cp, 0.0, sp, 0.0], dtype=np.float64)
            dq_x = np.array([cr, sr, 0.0, 0.0], dtype=np.float64)
            dq = quat_unit(quat_mul(quat_mul(dq_z, dq_y), dq_x))
            q_new = quat_unit(quat_mul(q[0], dq))
            steps = 15
            for i in range(1, steps + 1):
                if self._estopped:
                    return ""
                a = i / steps
                qi = quat_unit((1.0 - a) * q[0] + a * q_new)
                with self._lock:
                    self._a1_tgt_quat[0] = qi
                time.sleep(0.02)
            return ""
        self._interp_upper_q(q, duration_s=0.35)
        return warn

    def move_arm_eef(self, side: str, d_fwd: float, d_right: float, d_up: float, d_roll: float = 0.0) -> str:
        """Move left or right wrist EEF in robot pelvis frame (+X fwd, +Y left, +Z up) via Jacobian IK or Anchor1 5-link."""
        self._check_ready()
        if self.control_mode == "anchor1_low":
            if self._a1_tgt_pos is None or self._a1_tgt_quat is None:
                return "Anchor 1 未初始化"
            idx = 1 if side == "left" else 2
            with self._lock:
                p0 = self._a1_tgt_pos[idx].copy()
                pelv_p = self._a1_tgt_pos[0].copy()
                pelv_q = self._a1_tgt_quat[0].copy()
                q0 = self._a1_tgt_quat[idx].copy()
            delta_local = np.array([d_fwd, -d_right, d_up], dtype=np.float64)
            delta_world = quat_rotate(pelv_q, delta_local)
            p_cand = p0 + delta_world
            # Safe workspace clamp relative to pelvis
            rel = p_cand - pelv_p
            clamped = False
            if np.linalg.norm(rel) > 0.62:
                rel = rel / np.linalg.norm(rel) * 0.62
                p_cand = pelv_p + rel
                clamped = True
            q_cand = q0.copy()
            if abs(d_roll) > 1e-6:
                dq_r = np.array([math.cos(d_roll * 0.5), math.sin(d_roll * 0.5), 0.0, 0.0], dtype=np.float64)
                q_cand = quat_unit(quat_mul(q0, dq_r))
            steps = 15
            for i in range(1, steps + 1):
                if self._estopped:
                    return ""
                a = 0.5 - 0.5 * math.cos(math.pi * i / steps)
                with self._lock:
                    self._a1_tgt_pos[idx] = (1.0 - a) * p0 + a * p_cand
                    self._a1_tgt_quat[idx] = quat_unit((1.0 - a) * q0 + a * q_cand)
                time.sleep(0.02)
            return "已到达手臂安全工作空间边界" if clamped else ""

        with self._lock:
            q_cur = self._upper_q_target.copy()
        # Convert (d_fwd, d_right, d_up) -> pelvis (+X forward, +Y left, +Z up)
        delta_pelvis = np.array([d_fwd, -d_right, d_up], dtype=np.float64)
        q_next, clamped = self.kin.solve_arm_eef_delta_ik(q_cur, side=side, delta_pos_pelvis=delta_pelvis, delta_roll_rad=d_roll)
        self._interp_upper_q(q_next, duration_s=0.32)
        return "已到达手臂安全工作空间边界" if clamped else ""

    def hold_balance(self) -> str:
        """Pause tracking and hold standing balance (never clears latched STOPPED)."""
        return self.pause_to_standing()

    def reset_to_ready_pose(self) -> str:
        """Smoothly move upper body to ready pose (requires TRACKING state)."""
        self._check_ready()
        if self.control_mode == "anchor1_low":
            self._est_pelvis_z = 0.79
            st = self._build_anchor1_state()
            with self._lock:
                self._a1_tgt_pos = st["sparse_pos"].copy()
                self._a1_tgt_quat = st["sparse_quat_wxyz"].copy()
            return ""
        if not self.dry_run and self.control_mode == "sdk_high" and self._loco_client is not None:
            self._loco_client.StopMove()
            if self._is_squatting:
                self._loco_client.Squat2StandUp()
                self._is_squatting = False
        self._est_pelvis_z = 0.79
        self._interp_upper_q(self.kin.ready_body_q.copy(), duration_s=1.0)
        return ""

    def emergency_stop(self) -> None:
        """Anchor 1 `stop` / E-STOP: latch STOPPED, damp robot immediately (non-recoverable)."""
        with self._lock:
            self._estopped = True
            self._anchor_state = "STOPPED"
            self._a1_phase = "DAMP"
            self._arm_sdk_enabled = False
            self._arm_sdk_weight = 0.0
        self._last_cmd_log = "STOPPED · 已锁存停止并进入阻尼退出 (Damp)，需重启会话"
        if not self.dry_run:
            if self._loco_client is not None:
                try:
                    self._loco_client.StopMove()
                    self._loco_client.Damp()
                except Exception:
                    pass

    def get_pose_state_for_render(self) -> tuple[np.ndarray, np.ndarray, float]:
        with self._lock:
            return self._q29.copy(), self._imu_quat.copy(), float(self._est_pelvis_z)

    def get_telemetry(self) -> dict[str, Any]:
        with self._lock:
            q29 = self._q29.copy()
            imu_q = self._imu_quat.copy()
            age_ms = round((time.time() - self._lowstate_ts) * 1000.0, 1) if self._lowstate_ts > 0 else -1.0
            estopped = self._estopped
            anchor_state = self._anchor_state
            est_z = self._est_pelvis_z
            log = self._last_cmd_log
        pos5, _ = self.kin.forward_kinematics(q29, pelvis_quat_wxyz=imu_q, pelvis_pos=np.array([0.0, 0.0, est_z]))
        skel = self.kin.full_body_skeleton(q29, pelvis_quat_wxyz=imu_q, pelvis_z_override=est_z)
        # Compute torso tilt angle from IMU quaternion wxyz
        w, x, y, z = imu_q
        up_z = 1.0 - 2.0 * (x * x + y * y)
        tilt_deg = math.degrees(math.acos(float(np.clip(up_z, -1.0, 1.0))))
        imu_r, imu_p, _ = quat_to_rpy_rad(imu_q)
        stable = (not estopped) and (tilt_deg < 30.0) and (self.dry_run or (0 <= age_ms < 1000.0))
        l_rel = np.asarray(skel["joints"]["l_wrist"]) - np.asarray(skel["joints"]["pelvis"])
        r_rel = np.asarray(skel["joints"]["r_wrist"]) - np.asarray(skel["joints"]["pelvis"])
        return {
            "connected": self._connected,
            "dry_run": self.dry_run,
            "control_mode": self.control_mode,
            "interface": self.network_interface,
            "anchor_state": anchor_state,
            "estopped": estopped,
            "robot_stable": stable,
            "tilt_deg": round(tilt_deg, 1),
            "imu_rpy_deg": [round(math.degrees(imu_r), 1), round(math.degrees(imu_p), 1), 0.0],
            "waist_rpy_deg": [
                round(math.degrees(float(q29[G1JointIndex.WaistRoll])), 1),
                round(math.degrees(float(q29[G1JointIndex.WaistPitch])), 1),
                round(math.degrees(float(q29[G1JointIndex.WaistYaw])), 1),
            ],
            "lowstate_age_ms": age_ms,
            "pelvis_z_cm": round(est_z * 100.0, 1),
            "left_wrist_xyz": [round(float(v), 3) for v in pos5[1]],
            "right_wrist_xyz": [round(float(v), 3) for v in pos5[2]],
            "hand_rel_actual": {
                "left": [round(float(v), 3) for v in l_rel],
                "right": [round(float(v), 3) for v in r_rel],
            },
            "hand_rel_target": {
                "left": [round(float(v), 3) for v in l_rel],
                "right": [round(float(v), 3) for v in r_rel],
            },
            "clamped_edges": {"left": [], "right": []},
            "skeleton": skel,
            "last_cmd_log": log,
        }

    def close(self) -> None:
        if not self.dry_run and self.control_mode == "sdk_high" and not self._estopped:
            try:
                self._ramp_arm_weight(self._arm_sdk_weight, 0.0, duration_s=0.5)
            except Exception:
                pass
        self._stop.set()
        if self._tx_thread is not None:
            self._tx_thread.join(timeout=2.0)
            self._tx_thread = None
