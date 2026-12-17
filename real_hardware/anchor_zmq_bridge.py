"""Official ArchonRobotics Anchor 1 C++ Controller ZMQ Bridge (Decoupled Architecture).

Architecture (Plan A - Safety-First Real-Robot Separation):
  Process 1 (Real-Time C++, `chrt -f 10`, TensorRT GPU, 500 Hz LowCommandWriter):
    Official `/home/unitree/anchor/deploy/deploy.sh real <iface> --controller-mode hybrid ...`
    Owns ALL DDS motor commands (`rt/lowcmd`), official 200 ms `SparseStartupHold`,
    100 ms watchdog, and `kd=8` damping exit.

  Process 2 (This Web/Camera Python Process):
    Streams D435i RGB + Depth (OpenCV INPAINT_NS) and sends ONLY high-level local ZMQ
    commands to Process 1:
      - `tcp://127.0.0.1:5559` (JSON-v1 REQ/REP):
          `status`, `prepare`, `start`, `pause`, `stop`, `switch_mode`
      - `tcp://127.0.0.1:5556` (ZMQ PUB, topic `pose`, protocol-v5):
          50 Hz 5-frame causal window of 5 sparse links (`Hips, LeftHand, RightHand, LeftFoot, RightFoot`)
          in `relocate` frame.
      - Optional READ-ONLY `rt/lowstate` DDS subscription for UI telemetry (`tilt_deg`, wrist XYZ).

Unified 5-link `teleop` tracking:
  Entering `teleop` directly on `start_tracking()` keeps locomotion (4-phase bipedal stepping
  & turning), waist posture, squat, and dual-arm EEF in ONE continuous 5-link frame — so
  walking/turning NEVER switches into Planner and NEVER drops raised arms!

ZERO motor commands (`rt/lowcmd` / `rt/arm_sdk`) are ever written by this bridge.
"""
from __future__ import annotations

from collections import OrderedDict, deque
import json
import math
import queue
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np

try:
    import zmq
except ImportError:  # pragma: no cover - checked at runtime
    zmq = None  # type: ignore[assignment]

from real_hardware.g1_sdk2_bridge import G1JointIndex, G1KinematicsSolver, KIT_ROOT, quat_to_rpy_rad

DEFAULT_CONTROL_ENDPOINT = "tcp://127.0.0.1:5559"
DEFAULT_POSE_BIND_IP = "127.0.0.1"
DEFAULT_POSE_PORT = 5556
DEFAULT_POSE_TOPIC = "pose"

MAX_MESSAGE_BYTES = 2048
START_STATUS_MAX_AGE_S = 0.75
ZMQ_HEADER_SIZE = 1280
SPARSE_WINDOW_FRAMES = 5
VALID_CTRL_STATES = {"INIT", "READY", "PREPARING", "WAIT_SOURCE", "TRACKING", "STANDING", "STOPPED"}
VALID_CTRL_ACTIONS = {
    "start", "prepare", "pause", "eof", "stop",
    "switch_mode", "toggle_pause", "planner_input",
}

# Exact official ArchonRobotics Anchor 1 symmetric upright standing pose
# (from deploy/src/g1/g1_deploy_onnx_ref/include/policy_parameters.hpp::default_angles).
# Guarantees waist_yaw=waist_roll=waist_pitch=0 and 100% left-right symmetry on startup.
ANCHOR1_DEFAULT_ANGLES = np.array([
    -0.312, 0.0, 0.0, 0.669, -0.363, 0.0,  # left leg
    -0.312, 0.0, 0.0, 0.669, -0.363, 0.0,  # right leg
    0.0, 0.0, 0.0,                         # waist_yaw, waist_roll, waist_pitch (strictly upright)
    0.2, 0.2, 0.0, 0.6, 0.0, 0.0, 0.0,     # left arm (symmetric)
    0.2, -0.2, 0.0, 0.6, 0.0, 0.0, 0.0,    # right arm (symmetric)
], dtype=np.float64)

# Symmetric tabletop-visible hand offsets relative to pelvis (in body frame: +X fwd, +Y left, +Z up).
# Keeps torso 100% upright while placing both Revo2Touch hands clearly inside the 70.4°x43.2° D435i RGB FoV.
D435I_VISIBLE_LEFT_HAND_REL = np.array([0.23, +0.16, +0.05], dtype=np.float64)   # wrist z ≈ 0.84m
D435I_VISIBLE_RIGHT_HAND_REL = np.array([0.23, -0.16, +0.05], dtype=np.float64)  # wrist z ≈ 0.84m


def _natural_hand_quat_body(rel: np.ndarray, side: str, user_roll: float = 0.0) -> np.ndarray:
    """Compute strictly mirror-symmetric natural manipulation wrist orientation in body frame.

    Unlike resting default_angles (where wrists point +44° downward at the thighs), tabletop
    manipulation needs level wrists (~0° pitch at z_rel=0.05) that smoothly pitch upward
    (negative pitch in +X fwd / +Y left / +Z up) as the arm raises, so the wrist & fingers
    lift cleanly and symmetrically without fighting the Anchor 1 RL policy.
    """
    z_rel = float(rel[2])
    pitch = float(np.clip(-1.45 * (z_rel - 0.04), -0.58, 0.26))
    roll = float(user_roll)
    yaw = 0.0
    return _euler_xyz_to_quat_wxyz(roll, pitch, yaw)


def _clamp_hand_to_d435i_frustum_detail(
    rel: np.ndarray, side: str, waist_pitch_rad: float = 0.0
) -> tuple[np.ndarray, bool, list[str]]:
    """Clamp pelvis-relative wrist target [x, y, z] inside head D435i RGB frustum and return hit edges."""
    raw = np.asarray(rel, dtype=np.float64)
    edges: list[str] = []
    pitch_z_shift = -0.18 * max(0.0, float(waist_pitch_rad))

    x = float(np.clip(raw[0], 0.14, 0.48))
    if raw[0] < 0.14 - 1e-3:
        edges.append("x_min")
    elif raw[0] > 0.48 + 1e-3:
        edges.append("x_max")

    y_outer = min(0.32, 0.15 + 0.42 * x)
    if side == "right":
        y = float(np.clip(raw[1], -y_outer, 0.06))
        if raw[1] < -y_outer - 1e-3:
            edges.append("y_out")
        elif raw[1] > 0.06 + 1e-3:
            edges.append("y_in")
    else:
        y = float(np.clip(raw[1], -0.06, y_outer))
        if raw[1] > y_outer + 1e-3:
            edges.append("y_out")
        elif raw[1] < -0.06 - 1e-3:
            edges.append("y_in")

    z_lo = -0.10 + pitch_z_shift
    z_hi = 0.38 + pitch_z_shift
    z = float(np.clip(raw[2], z_lo, z_hi))
    if raw[2] < z_lo - 1e-3:
        edges.append("z_min")
    elif raw[2] > z_hi + 1e-3:
        edges.append("z_max")

    # When raising a hand high (z > 0.16), ensure x >= 0.22 so it stays inside the upper D435i sightline
    if z > 0.16 and x < 0.22:
        x = 0.22
        if "x_min" not in edges:
            edges.append("x_min")

    out = np.array([x, y, z], dtype=np.float64)
    clamped = float(np.linalg.norm(out - raw)) > 1e-3
    return out, clamped, edges


def _clamp_hand_to_d435i_frustum(rel: np.ndarray, side: str, waist_pitch_rad: float = 0.0) -> tuple[np.ndarray, bool]:
    out, clamped, _ = _clamp_hand_to_d435i_frustum_detail(rel, side, waist_pitch_rad)
    return out, clamped


# Mapping from official C++ Anchor 1 states to Web UI 5-stage badge states
CPP_TO_UI_STATE = {
    "INIT": "INIT",
    "READY": "READY_FOR_STAND",
    "PREPARING": "PREPARING",
    "WAIT_SOURCE": "STANDING",
    "STANDING": "STANDING",
    "TRACKING": "TRACKING",
    "STOPPED": "STOPPED",
}


def _quat_normalize_wxyz(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    n = float(np.linalg.norm(q))
    if n < 1e-8 or not np.isfinite(n):
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return q / n


def _quat_mul_wxyz(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], dtype=np.float64)


def _axis_angle_wxyz(axis: tuple[float, float, float], angle_rad: float) -> np.ndarray:
    ax = np.asarray(axis, dtype=np.float64)
    n = float(np.linalg.norm(ax))
    if n < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    ax = ax / n
    s = math.sin(angle_rad * 0.5)
    return np.array([math.cos(angle_rad * 0.5), ax[0] * s, ax[1] * s, ax[2] * s], dtype=np.float64)


def _euler_xyz_to_quat_wxyz(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    return _quat_normalize_wxyz(np.array([
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ], dtype=np.float64))


def _quat_slerp_wxyz(q0: np.ndarray, q1: np.ndarray, alpha: float) -> np.ndarray:
    q0 = _quat_normalize_wxyz(q0)
    q1 = _quat_normalize_wxyz(q1)
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    dot = min(1.0, max(-1.0, dot))
    if dot > 0.9995:
        return _quat_normalize_wxyz(q0 + alpha * (q1 - q0))
    theta0 = math.acos(dot)
    sin_t0 = math.sin(theta0)
    s0 = math.sin((1.0 - alpha) * theta0) / sin_t0
    s1 = math.sin(alpha * theta0) / sin_t0
    return _quat_normalize_wxyz(s0 * q0 + s1 * q1)


def _rotate_xy_vec(vec3: np.ndarray, yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([
        c * vec3[0] - s * vec3[1],
        s * vec3[0] + c * vec3[1],
        vec3[2],
    ], dtype=np.float64)


def _rotate_xy_around(point3: np.ndarray, pivot3: np.ndarray, d_yaw: float) -> np.ndarray:
    rel = point3 - pivot3
    c, s = math.cos(d_yaw), math.sin(d_yaw)
    return np.array([
        pivot3[0] + c * rel[0] - s * rel[1],
        pivot3[1] + s * rel[0] + c * rel[1],
        point3[2],
    ], dtype=np.float64)


def _pack_sparse_v5_window(
    position_window: np.ndarray,
    quaternion_wxyz_window: np.ndarray,
    frame_indices: np.ndarray,
    topic: str = DEFAULT_POSE_TOPIC,
) -> bytes:
    """Pack a protocol-v5 5-frame sparse pose window matching ArchonRobotics/anchor exactly."""
    pos = np.ascontiguousarray(position_window, dtype="<f4")
    quat = np.ascontiguousarray(quaternion_wxyz_window, dtype="<f4")
    fidx = np.ascontiguousarray(frame_indices, dtype="<i8")
    if pos.shape != (SPARSE_WINDOW_FRAMES, 5, 3):
        raise ValueError(f"Invalid sparse_position shape: {pos.shape}")
    if quat.shape != (SPARSE_WINDOW_FRAMES, 5, 4):
        raise ValueError(f"Invalid sparse_orientation shape: {quat.shape}")
    if fidx.shape != (SPARSE_WINDOW_FRAMES,):
        raise ValueError(f"Invalid frame_index shape: {fidx.shape}")

    norms = np.linalg.norm(quat, axis=-1, keepdims=True)
    quat = np.ascontiguousarray(quat / np.maximum(norms, 1e-8), dtype="<f4")

    fields = [
        {"name": "sparse_position", "dtype": "f32", "shape": list(pos.shape)},
        {"name": "sparse_orientation", "dtype": "f32", "shape": list(quat.shape)},
        {"name": "frame_index", "dtype": "i64", "shape": list(fidx.shape)},
    ]
    header_obj = {"v": 5, "endian": "le", "count": 1, "fields": fields}
    header_json = json.dumps(header_obj, separators=(",", ":")).encode("utf-8")
    if len(header_json) > ZMQ_HEADER_SIZE:
        raise ValueError(f"Protocol v5 header exceeds {ZMQ_HEADER_SIZE} bytes")
    header_bytes = header_json.ljust(ZMQ_HEADER_SIZE, b"\x00")
    return topic.encode("utf-8") + header_bytes + pos.tobytes() + quat.tobytes() + fidx.tobytes()


class _ControlClientV1:
    """Single-threaded JSON-v1 REQ/REP client for Anchor 1's tcp://127.0.0.1:5559 port."""

    def __init__(self, endpoint: str = DEFAULT_CONTROL_ENDPOINT, timeout_ms: int = 200) -> None:
        if zmq is None:
            raise RuntimeError("pyzmq is required for anchor1_zmq mode (pip install pyzmq)")
        self.endpoint = str(endpoint)
        self.timeout_ms = int(timeout_ms)
        self._ctx = zmq.Context()
        self._sock: Any = None
        self._client_id = str(uuid.uuid4())
        self._seq = 0
        self._statuses: OrderedDict[tuple[str, int, int], float] = OrderedDict()

    def _drop(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close(linger=0)
            except Exception:
                pass
            self._sock = None
        self._statuses.clear()

    def _connect(self) -> None:
        if self._sock is None:
            sock = self._ctx.socket(zmq.REQ)
            sock.setsockopt(zmq.LINGER, 0)
            sock.setsockopt(zmq.SNDHWM, 1)
            sock.setsockopt(zmq.RCVHWM, 1)
            sock.setsockopt(zmq.IMMEDIATE, 1)
            sock.setsockopt(zmq.MAXMSGSIZE, MAX_MESSAGE_BYTES)
            sock.connect(self.endpoint)
            self._sock = sock

    def _exchange(self, payload: dict[str, Any]) -> dict[str, Any]:
        raw = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8")
        deadline = time.monotonic() + self.timeout_ms / 1000.0

        def rem_ms() -> int:
            return max(0, int((deadline - time.monotonic()) * 1000))

        try:
            self._connect()
            if not self._sock.poll(rem_ms(), zmq.POLLOUT):
                raise TimeoutError(f"Anchor 1 C++ 控制器无响应 ({self.endpoint})")
            self._sock.send(raw, flags=zmq.NOBLOCK)
            if not self._sock.poll(rem_ms(), zmq.POLLIN):
                raise TimeoutError(f"Anchor 1 C++ 控制器回复超时 ({self.endpoint})")
            data = self._sock.recv(flags=zmq.NOBLOCK)
            reply = json.loads(data.decode("utf-8"))
            if not isinstance(reply, dict) or reply.get("v") != 1 or reply.get("state") not in VALID_CTRL_STATES:
                raise RuntimeError(f"Invalid Anchor 1 reply: {reply!r}")
        except Exception:
            self._drop()
            raise

        key = (str(reply["controller_session"]), int(reply["revision"]), int(reply["status_seq"]))
        self._statuses[key] = time.monotonic()
        while len(self._statuses) > 128:
            self._statuses.popitem(last=False)
        return reply

    def status(self) -> dict[str, Any]:
        return self._exchange({"v": 1, "action": "status"})

    def command(
        self,
        action: str,
        *,
        status: dict[str, Any] | None = None,
        planner_input: list[Any] | None = None,
    ) -> dict[str, Any]:
        if action not in VALID_CTRL_ACTIONS:
            raise ValueError(f"Unsupported Anchor 1 control action: {action}")
        st = self.status() if status is None else status
        key = (str(st["controller_session"]), int(st["revision"]), int(st["status_seq"]))
        ts = self._statuses.get(key)
        if ts is None or (time.monotonic() - ts > START_STATUS_MAX_AGE_S):
            st = self.status()
            key = (str(st["controller_session"]), int(st["revision"]), int(st["status_seq"]))
        self._seq += 1
        payload: dict[str, Any] = {
            "v": 1,
            "action": action,
            "id": f"{self._client_id}:{self._seq}",
            "controller_session": key[0],
            "revision": key[1],
            "status_seq": key[2],
        }
        if action == "planner_input":
            payload["input"] = planner_input
        for attempt in range(2):
            try:
                return self._exchange(payload)
            except TimeoutError:
                if attempt:
                    raise
        raise RuntimeError("Unreachable retry state")

    def close(self) -> None:
        self._drop()
        try:
            self._ctx.term()
        except Exception:
            pass


class AnchorZmqBridge:
    """Drop-in replacement for G1RealHardwareBridge talking to official C++ Anchor 1 over ZMQ."""

    def __init__(
        self,
        network_interface: str = "enP8p1s0",
        domain_id: int = 0,
        control_endpoint: str = DEFAULT_CONTROL_ENDPOINT,
        pose_bind_ip: str = DEFAULT_POSE_BIND_IP,
        pose_port: int = DEFAULT_POSE_PORT,
        pose_topic: str = DEFAULT_POSE_TOPIC,
        dry_run: bool = False,
        kit_root: Path = KIT_ROOT,
        max_prepare_tilt_deg: float = 8.0,
    ) -> None:
        self.network_interface = network_interface
        self.domain_id = domain_id
        self.control_mode = "anchor1_zmq"
        self.control_endpoint = control_endpoint
        self.pose_bind_ip = pose_bind_ip
        self.pose_port = int(pose_port)
        self.pose_topic = pose_topic
        self.dry_run = bool(dry_run)
        self.max_prepare_tilt_deg = float(max_prepare_tilt_deg)

        self.kin = G1KinematicsSolver(kit_root=kit_root)
        # Canonical upright symmetric standing 5-link pose matching C++ SparseStartupHold
        # (Hips, LeftHand, RightHand, LeftFoot, RightFoot)
        base_pos5, base_quat5 = self.kin.forward_kinematics(
            ANCHOR1_DEFAULT_ANGLES,
            pelvis_quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
            pelvis_pos=np.array([0.0, 0.0, 0.79], dtype=np.float64),
        )
        self._base_pos5 = base_pos5.copy()
        self._base_quat5 = base_quat5.copy()
        # Body-frame nominal relative offsets from pelvis (yaw = 0)
        self._base_rel_l_hand = self._base_pos5[1] - self._base_pos5[0]
        self._base_rel_r_hand = self._base_pos5[2] - self._base_pos5[0]
        self._base_rel_l_foot = self._base_pos5[3] - self._base_pos5[0]
        self._base_rel_r_foot = self._base_pos5[4] - self._base_pos5[0]
        self._base_foot_z = float(0.5 * (self._base_pos5[3, 2] + self._base_pos5[4, 2]))

        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._connected = False
        self._estopped = False

        # Live C++ controller mirror state
        self._cpp_connected = False
        self._cpp_state = "READY" if self.dry_run else "INIT"
        self._cpp_input_mode = "planner"
        self._cpp_requested_run = False
        self._cpp_source_ready = True if self.dry_run else False
        self._cpp_mode_switching = True
        self._cpp_session = "dry-run-session" if self.dry_run else ""
        self._cpp_last_error = ""
        self._anchor_state = "READY_FOR_STAND"
        self._last_cmd_log = "等待连接官方 C++ Anchor 1 控制器 (tcp://127.0.0.1:5559)"

        # Optional read-only rt/lowstate telemetry mirror (NEVER writes DDS!)
        self._q29 = self.kin.ready_body_q.copy()
        self._imu_quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self._lowstate_ts = 0.0
        self._lowstate_sub: Any = None

        # Unified virtual-world 5-link pose state (used for walking, turning, squat, waist & arms!)
        self._pelvis_xy = np.zeros(2, dtype=np.float64)
        self._est_pelvis_z = 0.79
        self._heading_yaw = 0.0
        self._step_counter = 0
        self._waist_rpy = np.zeros(3, dtype=np.float64)  # [roll, pitch, yaw]
        self._left_hand_delta = np.zeros(3, dtype=np.float64)  # body-frame (+X fwd, +Y left, +Z up)
        self._right_hand_delta = np.zeros(3, dtype=np.float64)
        self._left_wrist_roll = 0.0
        self._right_wrist_roll = 0.0
        self._last_render_q29: np.ndarray = ANCHOR1_DEFAULT_ANGLES.copy()
        self._last_render_imu: np.ndarray = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self._last_render_z: float = 0.79
        self._clamped_edges: dict[str, list[str]] = {"left": [], "right": []}

        # Active 5-link pose and exact 50 Hz frame trajectory queue
        self._cur_pos5 = self._base_pos5.copy()
        self._cur_quat5 = self._base_quat5.copy()
        self._traj_queue: deque[tuple[np.ndarray, np.ndarray]] = deque()
        self._pose_frame_idx = 0
        self._pose_win_pos: deque[np.ndarray] = deque(maxlen=SPARSE_WINDOW_FRAMES)
        self._pose_win_quat: deque[np.ndarray] = deque(maxlen=SPARSE_WINDOW_FRAMES)
        self._pose_win_idx: deque[int] = deque(maxlen=SPARSE_WINDOW_FRAMES)
        self._pose_packets_sent = 0

        # Control request queue processed on the single ZMQ REQ owner thread
        self._req_q: queue.Queue[tuple[str, dict[str, Any], queue.Queue]] = queue.Queue()
        self._ctrl_thread: threading.Thread | None = None
        self._pose_thread: threading.Thread | None = None

    # ------------------------------------------------------------------
    # Lifecycle & connection
    # ------------------------------------------------------------------
    def connect(self) -> None:
        if self._connected:
            return

        if not self.dry_run:
            # 1. Read-only rt/lowstate subscriber for telemetry (NEVER writes DDS!)
            try:
                from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
                from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_

                ChannelFactoryInitialize(self.domain_id, self.network_interface)
                self._lowstate_sub = ChannelSubscriber("rt/lowstate", LowState_)
                self._lowstate_sub.Init(self._on_lowstate, 10)
            except Exception as exc:
                self._last_cmd_log = f"只读 rt/lowstate 未连接（不影响 ZMQ 控制）: {exc}"

            if zmq is None:
                raise RuntimeError("anchor1_zmq 模式需要 pyzmq，请执行 pip install pyzmq")

            # 2. Start 50 Hz sparse protocol-v5 pose publisher (tcp://127.0.0.1:5556)
            self._pose_thread = threading.Thread(
                target=self._pose_pub_loop, name="anchor-zmq-pose-pub", daemon=True
            )
            self._pose_thread.start()

            # 3. Start dedicated JSON-v1 control thread (tcp://127.0.0.1:5559)
            self._ctrl_thread = threading.Thread(
                target=self._control_loop, name="anchor-zmq-ctrl", daemon=True
            )
            self._ctrl_thread.start()

            deadline = time.monotonic() + 1.5
            while time.monotonic() < deadline and not self._cpp_connected:
                time.sleep(0.05)
        else:
            self._cpp_connected = True
            self._cpp_state = "READY"
            self._anchor_state = "READY_FOR_STAND"
            self._last_cmd_log = "DRY-RUN anchor1_zmq 就绪（请先点击「① 准备站立」）"

        self._connected = True

    def _on_lowstate(self, msg: Any) -> None:
        q = np.array([msg.motor_state[i].q for i in range(29)], dtype=np.float64)
        imu_q = np.array(msg.imu_state.quaternion[:4], dtype=np.float64)
        with self._lock:
            self._q29 = q
            self._imu_quat = _quat_normalize_wxyz(imu_q)
            self._lowstate_ts = time.time()

    # ------------------------------------------------------------------
    # Background threads (ZMQ PUB 5556 & ZMQ REQ/REP 5559)
    # ------------------------------------------------------------------
    def _pose_pub_loop(self) -> None:
        ctx = zmq.Context()
        sock = ctx.socket(zmq.PUB)
        sock.setsockopt(zmq.LINGER, 0)
        sock.setsockopt(zmq.SNDHWM, 4)
        try:
            sock.bind(f"tcp://{self.pose_bind_ip}:{self.pose_port}")
        except Exception as exc:
            with self._lock:
                self._cpp_last_error = f"ZMQ pose PUB bind :{self.pose_port} 失败: {exc}"
            sock.close(linger=0)
            ctx.term()
            return

        dt = 0.02  # Exact 50 Hz
        try:
            while not self._stop.is_set():
                t0 = time.monotonic()
                with self._lock:
                    if self._traj_queue:
                        nxt_p, nxt_q = self._traj_queue.popleft()
                        self._cur_pos5 = nxt_p
                        self._cur_quat5 = nxt_q
                    cur_p = self._cur_pos5.copy()
                    cur_q = self._cur_quat5.copy()

                self._pose_win_pos.append(cur_p.astype(np.float32))
                self._pose_win_quat.append(cur_q.astype(np.float32))
                self._pose_win_idx.append(self._pose_frame_idx)
                self._pose_frame_idx += 1

                if len(self._pose_win_idx) == SPARSE_WINDOW_FRAMES:
                    pkt = _pack_sparse_v5_window(
                        np.stack(self._pose_win_pos, axis=0),
                        np.stack(self._pose_win_quat, axis=0),
                        np.asarray(self._pose_win_idx, dtype=np.int64),
                        topic=self.pose_topic,
                    )
                    try:
                        sock.send(pkt, flags=zmq.NOBLOCK)
                        self._pose_packets_sent += 1
                    except Exception:
                        pass

                rem = dt - (time.monotonic() - t0)
                if rem > 0:
                    self._stop.wait(rem)
        finally:
            sock.close(linger=0)
            ctx.term()

    def _update_status_mirror(self, reply: dict[str, Any]) -> None:
        cpp_state = str(reply.get("state", "INIT"))
        ui_state = CPP_TO_UI_STATE.get(cpp_state, "INIT")
        with self._lock:
            self._cpp_connected = True
            self._cpp_last_error = ""
            self._cpp_state = cpp_state
            self._cpp_input_mode = str(reply.get("input_mode", "planner"))
            self._cpp_requested_run = bool(reply.get("requested_run", False))
            self._cpp_source_ready = bool(reply.get("source_ready", False))
            self._cpp_mode_switching = bool(reply.get("mode_switching", False))
            self._cpp_session = str(reply.get("controller_session", ""))
            if cpp_state == "STOPPED":
                self._estopped = True
            self._anchor_state = "STOPPED" if self._estopped else ui_state

    def _control_loop(self) -> None:
        client = _ControlClientV1(self.control_endpoint, timeout_ms=200)
        tick_s = 0.025  # 40 Hz
        last_status: dict[str, Any] | None = None
        last_status_ts = 0.0

        try:
            while not self._stop.is_set():
                t0 = time.monotonic()

                need_poll = (last_status is None) or (t0 - last_status_ts >= (0.08 if self._cpp_connected else 0.3))
                if need_poll or not self._req_q.empty():
                    try:
                        last_status = client.status()
                        last_status_ts = time.monotonic()
                        self._update_status_mirror(last_status)
                    except Exception as exc:
                        last_status = None
                        with self._lock:
                            self._cpp_connected = False
                            self._cpp_last_error = str(exc)

                while not self._req_q.empty():
                    action, kwargs, resp_q = self._req_q.get_nowait()
                    try:
                        if last_status is None:
                            last_status = client.status()
                            last_status_ts = time.monotonic()
                            self._update_status_mirror(last_status)
                        reply = client.command(
                            action,
                            status=last_status,
                            planner_input=kwargs.get("planner_input"),
                        )
                        last_status = reply
                        last_status_ts = time.monotonic()
                        self._update_status_mirror(reply)
                        resp_q.put((True, reply))
                    except Exception as exc:
                        last_status = None
                        with self._lock:
                            self._cpp_connected = False
                            self._cpp_last_error = str(exc)
                        resp_q.put((False, exc))

                rem = tick_s - (time.monotonic() - t0)
                if rem > 0:
                    self._stop.wait(rem)
        finally:
            client.close()

    def _send_ctrl(self, action: str, timeout_s: float = 3.0, **kwargs: Any) -> dict[str, Any]:
        if self.dry_run:
            return self._dry_run_ctrl(action)
        resp_q: queue.Queue = queue.Queue(maxsize=1)
        self._req_q.put((action, kwargs, resp_q))
        try:
            ok, payload = resp_q.get(timeout=timeout_s)
        except queue.Empty:
            raise TimeoutError(f"发送 Anchor 1 指令 `{action}` 超时 ({timeout_s}s)")
        if not ok:
            raise payload
        return payload

    def _dry_run_ctrl(self, action: str) -> dict[str, Any]:
        with self._lock:
            if action == "stop":
                self._estopped = True
                self._cpp_state = "STOPPED"
                self._cpp_requested_run = False
                self._anchor_state = "STOPPED"
                return {"accepted": True, "reason": "dry_run_stop", "state": "STOPPED", "input_mode": self._cpp_input_mode}
            if self._estopped:
                return {"accepted": False, "reason": "stopped", "state": "STOPPED", "input_mode": self._cpp_input_mode}
            if action == "prepare":
                self._cpp_state = "STANDING"
                self._anchor_state = "STANDING"
                return {"accepted": True, "reason": "dry_run_prepare", "state": "STANDING", "input_mode": self._cpp_input_mode}
            if action == "start":
                self._cpp_state = "TRACKING"
                self._cpp_requested_run = True
                self._anchor_state = "TRACKING"
                return {"accepted": True, "reason": "dry_run_start", "state": "TRACKING", "input_mode": self._cpp_input_mode}
            if action == "pause":
                self._cpp_state = "STANDING"
                self._cpp_requested_run = False
                self._anchor_state = "STANDING"
                return {"accepted": True, "reason": "dry_run_pause", "state": "STANDING", "input_mode": self._cpp_input_mode}
            if action == "switch_mode":
                self._cpp_input_mode = "teleop" if self._cpp_input_mode == "planner" else "planner"
                self._cpp_state = "TRACKING"
                self._cpp_requested_run = True
                self._anchor_state = "TRACKING"
                return {"accepted": True, "reason": "dry_run_switch", "state": "TRACKING", "input_mode": self._cpp_input_mode}
        return {"accepted": True, "reason": "dry_run_ok", "state": self._cpp_state, "input_mode": self._cpp_input_mode}

    # ------------------------------------------------------------------
    # Unified 5-link pose kinematics & smooth 50 Hz trajectory helpers
    # ------------------------------------------------------------------
    def _compose_standing_pose5_locked(self) -> tuple[np.ndarray, np.ndarray]:
        """Compute full 5-link pose in virtual world frame at current pelvis XY, height, yaw, waist & hands."""
        yaw = self._heading_yaw
        q_heading = _axis_angle_wxyz((0.0, 0.0, 1.0), yaw)
        pelvis = np.array([self._pelvis_xy[0], self._pelvis_xy[1], self._est_pelvis_z], dtype=np.float64)

        # Body-frame hand offsets clamped inside head D435i wide-angle RGB frustum
        waist_pitch = float(self._waist_rpy[1])
        l_rel, _ = _clamp_hand_to_d435i_frustum(self._base_rel_l_hand + self._left_hand_delta, "left", waist_pitch)
        r_rel, _ = _clamp_hand_to_d435i_frustum(self._base_rel_r_hand + self._right_hand_delta, "right", waist_pitch)

        pos5 = np.zeros((5, 3), dtype=np.float64)
        pos5[0] = pelvis
        pos5[1] = pelvis + _rotate_xy_vec(l_rel, yaw)
        pos5[2] = pelvis + _rotate_xy_vec(r_rel, yaw)
        # Feet grounded on floor under current pelvis XY + yaw
        lf_xy = _rotate_xy_vec(self._base_rel_l_foot, yaw)
        rf_xy = _rotate_xy_vec(self._base_rel_r_foot, yaw)
        pos5[3] = np.array([pelvis[0] + lf_xy[0], pelvis[1] + lf_xy[1], self._base_foot_z], dtype=np.float64)
        pos5[4] = np.array([pelvis[0] + rf_xy[0], pelvis[1] + rf_xy[1], self._base_foot_z], dtype=np.float64)

        quat5 = np.zeros((5, 4), dtype=np.float64)
        q_waist = _euler_xyz_to_quat_wxyz(
            float(self._waist_rpy[0]),
            float(self._waist_rpy[1]),
            float(self._waist_rpy[2]),
        )
        quat5[0] = _quat_normalize_wxyz(_quat_mul_wxyz(q_heading, _quat_mul_wxyz(q_waist, self._base_quat5[0])))
        q_l_body = _natural_hand_quat_body(l_rel, "left", self._left_wrist_roll)
        quat5[1] = _quat_normalize_wxyz(_quat_mul_wxyz(q_heading, q_l_body))

        q_r_body = _natural_hand_quat_body(r_rel, "right", self._right_wrist_roll)
        quat5[2] = _quat_normalize_wxyz(_quat_mul_wxyz(q_heading, q_r_body))

        quat5[3] = _quat_normalize_wxyz(_quat_mul_wxyz(q_heading, self._base_quat5[3]))
        quat5[4] = _quat_normalize_wxyz(_quat_mul_wxyz(q_heading, self._base_quat5[4]))
        return pos5, quat5

    def _compose_canonical_entry_pose5_locked(self) -> tuple[np.ndarray, np.ndarray]:
        """Exact canonical default_angles pose (unclamped) for 0-error entry into C++ teleop."""
        return self._base_pos5.copy(), self._base_quat5.copy()

    def _reset_virtual_pose_locked(self) -> None:
        self._traj_queue.clear()
        self._pelvis_xy[:] = 0.0
        self._est_pelvis_z = 0.79
        self._heading_yaw = 0.0
        self._waist_rpy[:] = 0.0
        self._left_hand_delta[:] = 0.0
        self._right_hand_delta[:] = 0.0
        self._left_wrist_roll = 0.0
        self._right_wrist_roll = 0.0
        self._clamped_edges = {"left": [], "right": []}
        pos5, quat5 = self._compose_canonical_entry_pose5_locked()
        self._cur_pos5 = pos5
        self._cur_quat5 = quat5

    def _move_hands_to_d435i_visible_ready(self) -> None:
        """Smoothly bring both hands forward & inward into D435i RGB view while keeping torso upright."""
        with self._lock:
            self._left_hand_delta = D435I_VISIBLE_LEFT_HAND_REL - self._base_rel_l_hand
            self._right_hand_delta = D435I_VISIBLE_RIGHT_HAND_REL - self._base_rel_r_hand
            p_tgt, q_tgt = self._compose_standing_pose5_locked()
            self._enqueue_interp_locked(self._cur_pos5.copy(), self._cur_quat5.copy(), p_tgt, q_tgt, steps=24, settle=4)
        self._wait_traj_done(timeout_s=2.0)

    def _enqueue_interp_locked(
        self,
        p0: np.ndarray,
        q0: np.ndarray,
        p1: np.ndarray,
        q1: np.ndarray,
        steps: int,
        settle: int = 0,
    ) -> tuple[np.ndarray, np.ndarray]:
        n = max(1, int(steps))
        for i in range(1, n + 1):
            a = 0.5 - 0.5 * math.cos(math.pi * i / n)
            pi = (1.0 - a) * p0 + a * p1
            qi = np.stack([_quat_slerp_wxyz(q0[k], q1[k], a) for k in range(5)], axis=0)
            self._traj_queue.append((pi, qi))
        for _ in range(max(0, int(settle))):
            self._traj_queue.append((p1.copy(), q1.copy()))
        return p1.copy(), q1.copy()

    def _wait_traj_done(self, timeout_s: float = 4.0) -> None:
        if self.dry_run:
            with self._lock:
                if self._traj_queue:
                    p_last, q_last = self._traj_queue[-1]
                    self._cur_pos5 = p_last
                    self._cur_quat5 = q_last
                    self._traj_queue.clear()
            return
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            with self._lock:
                if not self._traj_queue:
                    return
            time.sleep(0.02)

    def _compute_tilt_deg(self) -> float:
        with self._lock:
            w, x, y, z = self._imu_quat
        up_z = 1.0 - 2.0 * (x * x + y * y)
        return math.degrees(math.acos(float(np.clip(up_z, -1.0, 1.0))))

    def _check_ready(self) -> None:
        if not self._connected:
            raise RuntimeError("AnchorZmqBridge 尚未 connect()")
        if self._estopped or self._anchor_state == "STOPPED":
            raise RuntimeError("机器人已处于 STOPPED（阻尼锁存）状态，请重新启动会话")
        if not self.dry_run and not self._cpp_connected:
            raise RuntimeError(f"未连接到官方 C++ Anchor 1 控制器 ({self.control_endpoint})，请先启动 deploy.sh")
        if self._anchor_state in ("INIT", "READY_FOR_STAND", "PREPARING"):
            raise RuntimeError("机器人尚未完成站立准备：请先点击「① 准备站立」再「② 启用控制」")
        if self._anchor_state != "TRACKING":
            raise RuntimeError("机器人正处于 STANDING 保护站立状态：请先点击「② 启用控制」后再执行动作")

    def _ensure_teleop_mode(self) -> None:
        """Ensure official C++ controller is in unified 5-link `teleop` mode (never drops raised hands)."""
        if self._cpp_input_mode == "teleop":
            return
        if not self._cpp_mode_switching:
            raise RuntimeError(f"当前 C++ 控制器未开启 hybrid/teleop 模式（当前: {self._cpp_input_mode}）")
        reply = self._send_ctrl("switch_mode")
        if not reply.get("accepted"):
            raise RuntimeError(f"切换到 Anchor 1 teleop 模式被拒绝: {reply.get('reason')}")
        if not self.dry_run:
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                with self._lock:
                    if self._cpp_input_mode == "teleop" and self._cpp_state == "TRACKING":
                        return
                time.sleep(0.03)

    # ------------------------------------------------------------------
    # Official Anchor 1 Lifecycle Commands
    # ------------------------------------------------------------------
    def prepare_stand(self) -> str:
        """Stage 1: READY_FOR_STAND -> PREPARING -> STANDING via official C++ SparseStartupHold."""
        if not self._connected:
            raise RuntimeError("AnchorZmqBridge 尚未 connect()")
        if self._estopped or self._anchor_state == "STOPPED":
            raise RuntimeError("STOPPED 状态已锁存，需重启 C++ 控制器与网页服务")
        if not self.dry_run and not self._cpp_connected:
            raise RuntimeError(
                f"未检测到官方 C++ Anchor 1 控制器 ({self.control_endpoint})，请先在 G1 上启动官方控制器"
            )
        if self._anchor_state == "STANDING":
            return "机器人已处于官方策略站立 (STANDING)"
        if self._anchor_state == "TRACKING":
            return "机器人已在控制中 (TRACKING)"

        if not self.dry_run and self._lowstate_ts > 0 and (time.time() - self._lowstate_ts) < 1.0:
            tilt_deg = self._compute_tilt_deg()
            if tilt_deg > self.max_prepare_tilt_deg:
                raise RuntimeError(
                    f"安全拦截：当前机身倾角 {tilt_deg:.1f}° > {self.max_prepare_tilt_deg:.0f}°！"
                    "请先将机器人双脚平放落地、吊绳放松仅留保护余量、机身扶正后再点击「① 准备站立」"
                )

        with self._lock:
            self._reset_virtual_pose_locked()

        reply = self._send_ctrl("prepare")
        if not reply.get("accepted"):
            raise RuntimeError(f"C++ 控制器拒绝准备站立 (prepare): {reply.get('reason')}")

        if not self.dry_run:
            deadline = time.monotonic() + 8.0
            while time.monotonic() < deadline:
                with self._lock:
                    st = self._cpp_state
                if st == "STANDING":
                    break
                if st == "STOPPED":
                    raise RuntimeError("准备站立过程中 C++ 控制器触发了保护停止 (STOPPED)，请检查 controller.log")
                time.sleep(0.05)

        self._last_cmd_log = "STANDING · 官方 C++ Anchor 1 策略站立已就绪（点击「② 启用控制」解锁全身控制）"
        return ""

    def start_tracking(self) -> str:
        """Stage 2: STANDING -> TRACKING directly into unified 5-link `teleop` mode."""
        if not self._connected:
            raise RuntimeError("AnchorZmqBridge 尚未 connect()")
        if self._estopped or self._anchor_state == "STOPPED":
            raise RuntimeError("STOPPED 状态已锁存，需重启会话")
        if self._anchor_state in ("INIT", "READY_FOR_STAND", "PREPARING"):
            raise RuntimeError("请先点击「① 准备站立」并等待站稳后再启用控制")
        if self._anchor_state == "TRACKING":
            self._ensure_teleop_mode()
            return ""

        # Reset virtual pose to canonical standing so C++ hybrid_pose_accepted_ (<=0.25m) always passes
        with self._lock:
            self._reset_virtual_pose_locked()

        # Wait briefly so at least 1 fresh 5-frame window at canonical standing is delivered on 5556
        if not self.dry_run:
            time.sleep(0.15)

        # In official hybrid mode:
        #   - From initial STANDING (input_mode=="planner"), `switch_mode` enters TRACKING directly in `teleop`!
        #   - If resuming from paused teleop (input_mode=="teleop"), `start` resumes TRACKING in `teleop`!
        with self._lock:
            action = "switch_mode" if (self._cpp_mode_switching and self._cpp_input_mode != "teleop") else "start"
        reply = self._send_ctrl(action)
        if not reply.get("accepted"):
            # Fallback: try `start` then `switch_mode`
            reply2 = self._send_ctrl("start")
            if not reply2.get("accepted"):
                raise RuntimeError(f"C++ 控制器拒绝启用控制 ({action}): {reply.get('reason')}")
            self._ensure_teleop_mode()

        if not self.dry_run:
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                with self._lock:
                    if self._cpp_state == "TRACKING" and self._cpp_input_mode == "teleop":
                        break
                time.sleep(0.03)

        # Smoothly bring both hands into the D435i wide-angle camera view so hands are immediately visible!
        self._move_hands_to_d435i_visible_ready()
        self._last_cmd_log = "TRACKING (teleop 5-link) · 双手已平滑进入 D435i 视野，全身控制已解锁"
        return ""

    def pause_to_standing(self) -> str:
        """Stage 3: TRACKING -> STANDING via official C++ `pause` command."""
        if self._estopped or self._anchor_state == "STOPPED":
            raise RuntimeError("STOPPED 状态已锁存，无法恢复站立，请重启会话")
        if self._anchor_state in ("INIT", "READY_FOR_STAND", "PREPARING"):
            return "机器人尚未进入站立状态"
        reply = self._send_ctrl("pause")
        if not reply.get("accepted") and reply.get("state") != "STANDING":
            raise RuntimeError(f"暂停指令被拒绝: {reply.get('reason')}")
        with self._lock:
            self._reset_virtual_pose_locked()
        self._last_cmd_log = "STANDING · 已暂停输入，官方 C++ 保持策略站立"
        return ""

    # ------------------------------------------------------------------
    # High-level Web Button Actions (ALL in unified 5-link teleop frame!)
    # ------------------------------------------------------------------
    def walk_velocity_pulse(self, vx: float, vy: float, vyaw: float, duration_s: float = 0.6) -> str:
        """Execute discrete bipedal step or in-place turn via 5-link teleop trajectory.

        Keeps raised arms at their EXACT current body-relative height & offset (ZERO arm drop!).
        """
        self._check_ready()
        self._ensure_teleop_mode()

        # In-place turn
        if abs(vyaw) > 1e-4 and abs(vx) < 1e-4 and abs(vy) < 1e-4:
            d_yaw_rad = float(np.clip(vyaw * duration_s, -0.50, 0.50))
            return self._execute_bipedal_turn(d_yaw_rad)

        # Planar translation step (+d_fwd forward, +d_right right)
        d_fwd = float(np.clip(vx * duration_s, -0.34, 0.34))
        d_right = float(np.clip(-vy * duration_s, -0.32, 0.32))
        return self._execute_bipedal_step(d_fwd, d_right)

    def _execute_bipedal_step(self, d_fwd: float, d_right: float) -> str:
        """4-phase alternating-foot bipedal stepping trajectory preserving exact raised-hand offsets."""
        with self._lock:
            yaw = self._heading_yaw
            fwd = np.array([math.cos(yaw), math.sin(yaw), 0.0], dtype=np.float64)
            right = np.array([math.sin(yaw), -math.cos(yaw), 0.0], dtype=np.float64)
            delta = d_fwd * fwd + d_right * right

            if abs(d_right) >= abs(d_fwd):
                first_foot = 4 if d_right >= 0 else 3
            else:
                first_foot = 4 if (self._step_counter % 2 == 0) else 3
            second_foot = 3 if first_foot == 4 else 4
            self._step_counter += 1

            p_cur = self._cur_pos5.copy()
            q_cur = self._cur_quat5.copy()
            lift_h = 0.055

            # 4-phase stepping (same proven structure as Skydive_G1_Web MuJoCo Anchor 1, paced for real G1)
            phases = [
                (first_foot, +lift_h, 0.35, 11, 0),
                (first_foot, -lift_h, 0.30, 11, 2),
                (second_foot, +lift_h, 0.20, 11, 0),
                (second_foot, -lift_h, 0.15, 11, 5),
            ]
            for foot_idx, lift_z, body_frac, n_steps, n_settle in phases:
                p_nxt = p_cur.copy()
                p_nxt[foot_idx] = p_nxt[foot_idx] + 0.5 * delta + np.array([0.0, 0.0, lift_z], dtype=np.float64)
                # Keep grounded z exact when landing
                if lift_z < 0.0:
                    p_nxt[foot_idx, 2] = self._base_foot_z
                # Pelvis + BOTH hands translate together -> raised hands NEVER drop!
                p_nxt[0] = p_nxt[0] + body_frac * delta
                p_nxt[1] = p_nxt[1] + body_frac * delta
                p_nxt[2] = p_nxt[2] + body_frac * delta
                p_cur, q_cur = self._enqueue_interp_locked(p_cur, q_cur, p_nxt, q_cur, steps=n_steps, settle=n_settle)

            self._pelvis_xy = self._pelvis_xy + delta[:2]
            self._last_cmd_log = (
                f"5点步态迈步 fwd={d_fwd*100:+.0f}cm right={d_right*100:+.0f}cm (保持当前手臂高度)"
            )

        self._wait_traj_done(timeout_s=3.5)
        return ""

    def _execute_bipedal_turn(self, d_yaw_rad: float) -> str:
        """4-phase alternating-foot in-place turning trajectory preserving exact raised-hand offsets."""
        with self._lock:
            p0 = self._cur_pos5.copy()
            q0 = self._cur_quat5.copy()
            pivot = p0[0].copy()
            dq = _axis_angle_wxyz((0.0, 0.0, 1.0), d_yaw_rad)
            first_foot = 3 if d_yaw_rad > 0 else 4
            second_foot = 4 if first_foot == 3 else 3

            final_pos = p0.copy()
            final_quat = q0.copy()
            for k in range(5):
                final_pos[k] = _rotate_xy_around(p0[k], pivot, d_yaw_rad)
                final_quat[k] = _quat_normalize_wxyz(_quat_mul_wxyz(dq, q0[k]))
            final_pos[3, 2] = self._base_foot_z
            final_pos[4, 2] = self._base_foot_z

            lift_h = 0.050
            p_cur, q_cur = p0.copy(), q0.copy()

            # Phase 1: lift & turn leading foot
            p1, q1 = p_cur.copy(), q_cur.copy()
            p1[first_foot] = 0.5 * (p0[first_foot] + final_pos[first_foot]) + np.array([0.0, 0.0, lift_h])
            q1[first_foot] = _quat_slerp_wxyz(q0[first_foot], final_quat[first_foot], 0.5)
            for k in (0, 1, 2):
                p1[k] = 0.65 * p0[k] + 0.35 * final_pos[k]
                q1[k] = _quat_slerp_wxyz(q0[k], final_quat[k], 0.35)
            p_cur, q_cur = self._enqueue_interp_locked(p_cur, q_cur, p1, q1, steps=11, settle=0)

            # Phase 2: land leading foot
            p2, q2 = p_cur.copy(), q_cur.copy()
            p2[first_foot] = final_pos[first_foot]
            q2[first_foot] = final_quat[first_foot]
            for k in (0, 1, 2):
                p2[k] = 0.35 * p0[k] + 0.65 * final_pos[k]
                q2[k] = _quat_slerp_wxyz(q0[k], final_quat[k], 0.65)
            p_cur, q_cur = self._enqueue_interp_locked(p_cur, q_cur, p2, q2, steps=11, settle=2)

            # Phase 3: lift & turn trailing foot
            p3, q3 = p_cur.copy(), q_cur.copy()
            p3[second_foot] = 0.5 * (p0[second_foot] + final_pos[second_foot]) + np.array([0.0, 0.0, lift_h])
            q3[second_foot] = _quat_slerp_wxyz(q0[second_foot], final_quat[second_foot], 0.5)
            for k in (0, 1, 2):
                p3[k] = 0.15 * p0[k] + 0.85 * final_pos[k]
                q3[k] = _quat_slerp_wxyz(q0[k], final_quat[k], 0.85)
            p_cur, q_cur = self._enqueue_interp_locked(p_cur, q_cur, p3, q3, steps=11, settle=0)

            # Phase 4: land trailing foot & settle
            self._enqueue_interp_locked(p_cur, q_cur, final_pos, final_quat, steps=11, settle=5)

            self._heading_yaw += d_yaw_rad
            self._last_cmd_log = f"5点原地转向 {math.degrees(d_yaw_rad):+.0f}° (保持当前手臂高度)"

        self._wait_traj_done(timeout_s=3.5)
        return ""

    def squat_step(self, down: bool, delta_m: float = 0.05) -> str:
        """Adjust pelvis height smoothly in unified 5-link teleop frame."""
        self._check_ready()
        self._ensure_teleop_mode()
        with self._lock:
            new_z = self._est_pelvis_z + (-delta_m if down else +delta_m)
            clamped = not (0.58 <= new_z <= 0.80)
            self._est_pelvis_z = float(np.clip(new_z, 0.58, 0.80))
            p_tgt, q_tgt = self._compose_standing_pose5_locked()
            self._enqueue_interp_locked(self._cur_pos5.copy(), self._cur_quat5.copy(), p_tgt, q_tgt, steps=14, settle=2)
            self._last_cmd_log = f"Teleop 骨盆高度目标 -> {self._est_pelvis_z * 100:.1f} cm"
        self._wait_traj_done(timeout_s=2.0)
        return "已到达安全下蹲/站立高度极限 (58~80cm)" if clamped else ""

    def adjust_waist(self, d_yaw: float = 0.0, d_roll: float = 0.0, d_pitch: float = 0.0, reset: bool = False) -> str:
        """Adjust torso/pelvis orientation smoothly in unified 5-link teleop frame."""
        self._check_ready()
        self._ensure_teleop_mode()
        with self._lock:
            if reset:
                self._waist_rpy[:] = 0.0
                clamped = False
            else:
                new_r = self._waist_rpy[0] + d_roll
                new_p = self._waist_rpy[1] + d_pitch
                new_y = self._waist_rpy[2] + d_yaw
                clamped = not (-0.25 <= new_r <= 0.25 and -0.15 <= new_p <= 0.55 and -0.50 <= new_y <= 0.50)
                self._waist_rpy[0] = float(np.clip(new_r, -0.25, 0.25))
                self._waist_rpy[1] = float(np.clip(new_p, -0.15, 0.55))
                self._waist_rpy[2] = float(np.clip(new_y, -0.50, 0.50))
            p_tgt, q_tgt = self._compose_standing_pose5_locked()
            self._enqueue_interp_locked(self._cur_pos5.copy(), self._cur_quat5.copy(), p_tgt, q_tgt, steps=14, settle=2)
            self._last_cmd_log = (
                f"Teleop 腰部目标 r={math.degrees(self._waist_rpy[0]):+.0f}° "
                f"p={math.degrees(self._waist_rpy[1]):+.0f}° y={math.degrees(self._waist_rpy[2]):+.0f}°"
            )
        self._wait_traj_done(timeout_s=2.0)
        return "已到达腰部安全限位" if clamped else ""

    def move_arm_eef(
        self,
        side: str,
        dx: float,
        dy_right_pos: float,
        dz: float,
        d_roll: float = 0.0,
    ) -> str:
        """Move LeftHand or RightHand target in body frame (+X fwd, +Y left, +Z up) via 5-link ZMQ."""
        self._check_ready()
        self._ensure_teleop_mode()
        delta_body = np.array([dx, -dy_right_pos, dz], dtype=np.float64)
        with self._lock:
            waist_pitch = float(self._waist_rpy[1])
            if side == "right":
                raw_rel = self._base_rel_r_hand + self._right_hand_delta + delta_body
                clamped_rel, clamped, edges = _clamp_hand_to_d435i_frustum_detail(raw_rel, "right", waist_pitch)
                self._right_hand_delta = clamped_rel - self._base_rel_r_hand
                self._right_wrist_roll = float(np.clip(self._right_wrist_roll + d_roll, -1.2, 1.2))
                self._clamped_edges["right"] = edges
            else:
                raw_rel = self._base_rel_l_hand + self._left_hand_delta + delta_body
                clamped_rel, clamped, edges = _clamp_hand_to_d435i_frustum_detail(raw_rel, "left", waist_pitch)
                self._left_hand_delta = clamped_rel - self._base_rel_l_hand
                self._left_wrist_roll = float(np.clip(self._left_wrist_roll + d_roll, -1.2, 1.2))
                self._clamped_edges["left"] = edges

            p_tgt, q_tgt = self._compose_standing_pose5_locked()
            self._enqueue_interp_locked(self._cur_pos5.copy(), self._cur_quat5.copy(), p_tgt, q_tgt, steps=18, settle=3)
            idx = 2 if side == "right" else 1
            self._last_cmd_log = (
                f"Teleop {'右' if side == 'right' else '左'}手末端 -> "
                f"[{p_tgt[idx, 0]:.2f}, {p_tgt[idx, 1]:.2f}, {p_tgt[idx, 2]:.2f}] m"
            )
        self._wait_traj_done(timeout_s=2.0)
        return "已到达 D435i 相机可视工作空间边界（确保末端灵巧手保持在视野内）" if clamped else ""

    def hold_balance(self) -> str:
        """Settle cleanly at the current 5-link pose without leaving TRACKING or dropping arms."""
        self._check_ready()
        self._ensure_teleop_mode()
        with self._lock:
            p_cur = self._cur_pos5.copy()
            q_cur = self._cur_quat5.copy()
            self._traj_queue.clear()
            for _ in range(10):
                self._traj_queue.append((p_cur.copy(), q_cur.copy()))
            self._last_cmd_log = "原地稳站保持（TRACKING 激活，保持当前手臂与机身姿态）"
        self._wait_traj_done(timeout_s=1.0)
        return ""

    def reset_to_ready_pose(self) -> str:
        """Smoothly return upper-body & squat targets to symmetric D435i-visible ready pose."""
        self._check_ready()
        self._ensure_teleop_mode()
        with self._lock:
            self._est_pelvis_z = 0.79
            self._waist_rpy[:] = 0.0
            self._left_hand_delta = D435I_VISIBLE_LEFT_HAND_REL - self._base_rel_l_hand
            self._right_hand_delta = D435I_VISIBLE_RIGHT_HAND_REL - self._base_rel_r_hand
            self._left_wrist_roll = 0.0
            self._right_wrist_roll = 0.0
            self._clamped_edges = {"left": [], "right": []}
            p_tgt, q_tgt = self._compose_standing_pose5_locked()
            self._enqueue_interp_locked(self._cur_pos5.copy(), self._cur_quat5.copy(), p_tgt, q_tgt, steps=25, settle=4)
            self._last_cmd_log = "已平滑复位至直立可视准备姿（双手位于 D435i 视野内）"
        self._wait_traj_done(timeout_s=2.5)
        return ""

    def emergency_stop(self) -> None:
        """Latch STOPPED and immediately send official `stop` (kd=8 damping) to C++ controller."""
        with self._lock:
            self._estopped = True
            self._anchor_state = "STOPPED"
            self._traj_queue.clear()
            self._last_cmd_log = "STOPPED · 已向官方 C++ Anchor 1 发送阻尼退出指令 (kd=8)"
        try:
            self._send_ctrl("stop", timeout_s=1.0)
        except Exception:
            pass

    def _build_preview_q29(
        self,
        est_z: float,
        waist_rpy: np.ndarray,
        l_rel: np.ndarray,
        r_rel: np.ndarray,
        l_roll: float,
        r_roll: float,
    ) -> np.ndarray:
        """Synthesize a smooth kinematic 29-DOF pose for dry-run / no-lowstate full-body visualization."""
        q = ANCHOR1_DEFAULT_ANGLES.copy()
        # Squat bend mapped onto symmetric hips, knees & ankles
        squat_drop = max(0.0, 0.79 - float(est_z))
        d_knee = min(1.05, squat_drop * 4.4)
        for hip_i, knee_i, ankle_i in (
            (G1JointIndex.LeftHipPitch, G1JointIndex.LeftKnee, G1JointIndex.LeftAnklePitch),
            (G1JointIndex.RightHipPitch, G1JointIndex.RightKnee, G1JointIndex.RightAnklePitch),
        ):
            q[hip_i] -= 0.52 * d_knee
            q[knee_i] += d_knee
            q[ankle_i] -= 0.48 * d_knee
        # Waist roll / pitch / yaw
        q[G1JointIndex.WaistRoll] = float(waist_rpy[0])
        q[G1JointIndex.WaistPitch] = float(waist_rpy[1])
        q[G1JointIndex.WaistYaw] = float(waist_rpy[2])
        q = self.kin.clamp_q(q)
        # Solve lightweight 7-DOF IK for left & right wrist targets
        q = self.kin.solve_arm_eef_target_ik(q, "left", l_rel, n_iters=6)
        q = self.kin.solve_arm_eef_target_ik(q, "right", r_rel, n_iters=6)
        q[G1JointIndex.LeftWristRoll] = float(np.clip(q[G1JointIndex.LeftWristRoll] + l_roll, -1.2, 1.2))
        q[G1JointIndex.RightWristRoll] = float(np.clip(q[G1JointIndex.RightWristRoll] + r_roll, -1.2, 1.2))
        return self.kin.clamp_q(q)

    def get_pose_state_for_render(self) -> tuple[np.ndarray, np.ndarray, float]:
        with self._lock:
            return self._last_render_q29.copy(), self._last_render_imu.copy(), float(self._last_render_z)

    def get_telemetry(self) -> dict[str, Any]:
        with self._lock:
            q29 = self._q29.copy()
            imu_q = self._imu_quat.copy()
            lowstate_active = self._lowstate_ts > 0 and (time.time() - self._lowstate_ts) < 2.0
            age_ms = round((time.time() - self._lowstate_ts) * 1000.0, 1) if self._lowstate_ts > 0 else -1.0
            estopped = self._estopped
            anchor_state = self._anchor_state
            est_z = self._est_pelvis_z
            cpp_connected = self._cpp_connected
            cpp_state = self._cpp_state
            cpp_mode = self._cpp_input_mode
            cpp_err = self._cpp_last_error
            log = self._last_cmd_log
            cur_pos5 = self._cur_pos5.copy()
            waist_rpy = self._waist_rpy.copy()
            l_roll = self._left_wrist_roll
            r_roll = self._right_wrist_roll
            l_tgt_rel, _ = _clamp_hand_to_d435i_frustum(
                self._base_rel_l_hand + self._left_hand_delta, "left", float(waist_rpy[1])
            )
            r_tgt_rel, _ = _clamp_hand_to_d435i_frustum(
                self._base_rel_r_hand + self._right_hand_delta, "right", float(waist_rpy[1])
            )
            clamped_edges = {
                "left": list(self._clamped_edges["left"]),
                "right": list(self._clamped_edges["right"]),
            }

        if lowstate_active:
            pos5, _ = self.kin.forward_kinematics(
                q29, pelvis_quat_wxyz=imu_q, pelvis_pos=np.array([0.0, 0.0, est_z])
            )
            skel = self.kin.full_body_skeleton(q29, pelvis_quat_wxyz=imu_q, pelvis_z_override=est_z)
            render_q29 = q29
            waist_rpy_deg = [
                round(math.degrees(float(q29[G1JointIndex.WaistRoll])), 1),
                round(math.degrees(float(q29[G1JointIndex.WaistPitch])), 1),
                round(math.degrees(float(q29[G1JointIndex.WaistYaw])), 1),
            ]
        else:
            preview_q29 = self._build_preview_q29(est_z, waist_rpy, l_tgt_rel, r_tgt_rel, l_roll, r_roll)
            pos5 = cur_pos5
            skel = self.kin.full_body_skeleton(preview_q29, pelvis_quat_wxyz=imu_q, pelvis_z_override=est_z)
            render_q29 = preview_q29
            waist_rpy_deg = [round(math.degrees(float(v)), 1) for v in waist_rpy]

        with self._lock:
            self._last_render_q29 = render_q29.copy()
            self._last_render_imu = imu_q.copy()
            self._last_render_z = float(est_z)

        l_act_rel = np.asarray(skel["joints"]["l_wrist"]) - np.asarray(skel["joints"]["pelvis"])
        r_act_rel = np.asarray(skel["joints"]["r_wrist"]) - np.asarray(skel["joints"]["pelvis"])

        w, x, y, z = imu_q
        up_z = 1.0 - 2.0 * (x * x + y * y)
        tilt_deg = math.degrees(math.acos(float(np.clip(up_z, -1.0, 1.0))))
        imu_r, imu_p, _ = quat_to_rpy_rad(imu_q)
        stable = (not estopped) and (tilt_deg < 30.0) and (self.dry_run or cpp_connected)

        if not self.dry_run and not cpp_connected and cpp_err:
            log = f"等待官方 C++ Anchor 1 ({self.control_endpoint}): {cpp_err}"

        pitch_z_shift = -0.18 * max(0.0, float(waist_rpy[1]))
        return {
            "connected": self._connected and (self.dry_run or cpp_connected),
            "dry_run": self.dry_run,
            "control_mode": f"anchor1_zmq({cpp_mode})",
            "interface": self.network_interface,
            "anchor_state": anchor_state,
            "cpp_state": cpp_state,
            "cpp_input_mode": cpp_mode,
            "cpp_connected": cpp_connected,
            "estopped": estopped,
            "robot_stable": stable,
            "tilt_deg": round(tilt_deg, 1),
            "imu_rpy_deg": [round(math.degrees(imu_r), 1), round(math.degrees(imu_p), 1), 0.0],
            "waist_rpy_deg": waist_rpy_deg,
            "lowstate_age_ms": age_ms,
            "pelvis_z_cm": round(est_z * 100.0, 1),
            "left_wrist_xyz": [round(float(v), 3) for v in pos5[1]],
            "right_wrist_xyz": [round(float(v), 3) for v in pos5[2]],
            "hand_rel_actual": {
                "left": [round(float(v), 3) for v in l_act_rel],
                "right": [round(float(v), 3) for v in r_act_rel],
            },
            "hand_rel_target": {
                "left": [round(float(v), 3) for v in l_tgt_rel],
                "right": [round(float(v), 3) for v in r_tgt_rel],
            },
            "clamped_edges": clamped_edges,
            "workspace_bounds": {
                "x_min": 0.14,
                "x_max": 0.48,
                "y_base": 0.15,
                "y_slope": 0.42,
                "y_max": 0.32,
                "z_lo": round(-0.10 + pitch_z_shift, 3),
                "z_hi": round(0.38 + pitch_z_shift, 3),
            },
            "skeleton": skel,
            "last_cmd_log": log,
        }

    def close(self) -> None:
        self._stop.set()
        if self._ctrl_thread is not None:
            self._ctrl_thread.join(timeout=2.0)
            self._ctrl_thread = None
        if self._pose_thread is not None:
            self._pose_thread.join(timeout=2.0)
            self._pose_thread = None
