"""Dexterous hand driver abstraction for real Unitree G1 deployments.

Supported backends (--hand-type):
  - brainco : BrainCo Revo2 / Revo2Touch 6-DOF hands driven directly over USB RS-485
              via `libbc_stark_sdk.so` (faithfully matching NVIDIA GEAR-SONIC's
              `revo2_hands.hpp` initialization, normalized 0..1000 positions/speeds,
              2-stage thumb-first closing, tactile contact detection & adaptive current hold).
              Falls back to Unitree DDS `rt/brainco/*/cmd` if Stark SDK is unavailable.
  - dex3    : Unitree official Dex3-1 7-DOF force-controlled hands via unitree_sdk2py DDS
              topics `rt/dex3/left/cmd` and `rt/dex3/right/cmd` (`HandCmd_`).
  - inspire : Inspire RH56 6-DOF hands via Unitree DDS bridge `rt/inspire/cmd` (`MotorCmds_`).
  - mock    : Offline dry-run driver (logs commands without touching hardware).
"""
from __future__ import annotations

import ctypes
import math
import os
from pathlib import Path
import threading
import time
from typing import Any

import numpy as np

# Calibrated 6-DOF BrainCo presets (radians, used only for DDS fallback)
BRAINCO_PRESETS_RAD: dict[str, np.ndarray] = {
    "open": np.array([1.25, 0.00, 0.00, 0.00, 0.00, 0.00], dtype=np.float64),
    "half": np.array([1.32, 0.04, 0.22, 0.24, 0.22, 0.18], dtype=np.float64),
    "grasp": np.array([1.43, 0.37, 0.68, 0.78, 0.76, 0.61], dtype=np.float64),
}

# Unitree Dex3-1 7-DOF presets
DEX3_LEFT_PRESETS_RAD: dict[str, np.ndarray] = {
    "open": np.array([0.00, 0.40, 0.15, 0.00, 0.00, 0.00, 0.00], dtype=np.float64),
    "half": np.array([0.05, 0.20, -0.20, -0.55, -0.45, -0.55, -0.45], dtype=np.float64),
    "grasp": np.array([0.05, 0.10, -0.55, -1.05, -0.95, -1.05, -0.95], dtype=np.float64),
}

DEX3_RIGHT_PRESETS_RAD: dict[str, np.ndarray] = {
    "open": np.array([0.00, -0.40, -0.15, 0.00, 0.00, 0.00, 0.00], dtype=np.float64),
    "half": np.array([-0.05, -0.20, 0.20, 0.55, 0.45, 0.55, 0.45], dtype=np.float64),
    "grasp": np.array([-0.05, -0.10, 0.55, 1.05, 0.95, 1.05, 0.95], dtype=np.float64),
}

# Inspire RH56 normalized [0=closed, 1=open] presets
INSPIRE_PRESETS_NORM: dict[str, np.ndarray] = {
    "open": np.array([1.0, 1.0, 1.0, 1.0, 1.0, 0.85], dtype=np.float64),
    "half": np.array([0.65, 0.65, 0.65, 0.65, 0.70, 0.75], dtype=np.float64),
    "grasp": np.array([0.22, 0.22, 0.22, 0.25, 0.35, 0.65], dtype=np.float64),
}

# Default SONIC BrainCo Revo2 serial ports & Modbus slave IDs on Unitree G1
DEFAULT_REVO2_LEFT_PORT = "/dev/serial/by-id/usb-FTDI_USB__-__Serial_Converter_FTB6G6V8-if01-port0"
DEFAULT_REVO2_RIGHT_PORT = "/dev/serial/by-id/usb-FTDI_USB__-__Serial_Converter_FTB6G6V8-if02-port0"
DEFAULT_REVO2_LEFT_ID = 0x7E   # 126
DEFAULT_REVO2_RIGHT_ID = 0x7F  # 127
DEFAULT_REVO2_BAUDRATE = 460800

STARK_LIB_CANDIDATES = (
    "/home/unitree/GR00T-WholeBodyControl/external_dependencies/brainco-hand-sdk/dist/shared/linux/libbc_stark_sdk.so",
    "/home/unitree/brainco-hand-sdk/dist/shared/linux/libbc_stark_sdk.so",
    "/usr/local/lib/libbc_stark_sdk.so",
    "libbc_stark_sdk.so",
)


def _pack_dex3_ris_mode(motor_id: int, status: int = 0x01, timeout: int = 0) -> int:
    """Pack Unitree Dex3-1 RIS_Mode bitfield (id:4 | status:3 | timeout:1)."""
    return (motor_id & 0x0F) | ((status & 0x07) << 4) | ((timeout & 0x01) << 7)


# ---------------------------------------------------------------------------
# ctypes bindings matching SONIC's `stark-sdk.h` / `revo2_hands.hpp`
# ---------------------------------------------------------------------------
class _CDeviceConfig(ctypes.Structure):
    _fields_ = [
        ("protocol", ctypes.c_uint8),
        ("port_name", ctypes.c_char_p),
        ("baudrate", ctypes.c_uint32),
        ("slave_id", ctypes.c_uint8),
    ]


class _CDeviceInfo(ctypes.Structure):
    _fields_ = [
        ("sku_type", ctypes.c_uint8),
        ("hand_type", ctypes.c_uint8),
        ("hardware_type", ctypes.c_uint8),
        ("serial_number", ctypes.c_char_p),
        ("firmware_version", ctypes.c_char_p),
        ("hardware_version", ctypes.c_char_p),
    ]


class _CTouchFingerItem(ctypes.Structure):
    _fields_ = [
        ("normal_force1", ctypes.c_uint16),
        ("normal_force2", ctypes.c_uint16),
        ("normal_force3", ctypes.c_uint16),
        ("tangential_force1", ctypes.c_uint16),
        ("tangential_force2", ctypes.c_uint16),
        ("tangential_force3", ctypes.c_uint16),
        ("tangential_direction1", ctypes.c_uint16),
        ("tangential_direction2", ctypes.c_uint16),
        ("tangential_direction3", ctypes.c_uint16),
        ("self_proximity1", ctypes.c_uint32),
        ("self_proximity2", ctypes.c_uint32),
        ("mutual_proximity", ctypes.c_uint32),
        ("status", ctypes.c_uint16),
    ]


class _CTouchFingerData(ctypes.Structure):
    _fields_ = [("items", _CTouchFingerItem * 5)]


class _CMotorStatusData(ctypes.Structure):
    _fields_ = [
        ("positions", ctypes.c_uint16 * 6),
        ("speeds", ctypes.c_int16 * 6),
        ("currents", ctypes.c_int16 * 6),
        ("states", ctypes.c_uint8 * 6),
    ]


def _load_stark_lib() -> ctypes.CDLL | None:
    env_lib = os.environ.get("BRAINCO_STARK_SDK_LIB", "").strip()
    candidates = ([env_lib] if env_lib else []) + list(STARK_LIB_CANDIDATES)
    for path in candidates:
        if not path:
            continue
        if "/" in path and not Path(path).is_file():
            continue
        try:
            lib = ctypes.CDLL(path)
        except OSError:
            continue

        # Configure exact C ABI signatures from stark-sdk.h
        lib.init_logging.argtypes = [ctypes.c_uint8]
        lib.init_logging.restype = None

        lib.auto_detect_modbus_revo2.argtypes = [ctypes.c_char_p, ctypes.c_bool]
        lib.auto_detect_modbus_revo2.restype = ctypes.POINTER(_CDeviceConfig)

        lib.free_device_config.argtypes = [ctypes.POINTER(_CDeviceConfig)]
        lib.free_device_config.restype = None

        lib.modbus_open.argtypes = [ctypes.c_char_p, ctypes.c_uint32]
        lib.modbus_open.restype = ctypes.c_void_p

        lib.modbus_close.argtypes = [ctypes.c_void_p]
        lib.modbus_close.restype = None

        lib.stark_get_device_info.argtypes = [ctypes.c_void_p, ctypes.c_uint8]
        lib.stark_get_device_info.restype = ctypes.POINTER(_CDeviceInfo)

        lib.device_info_is_touch.argtypes = [ctypes.POINTER(_CDeviceInfo)]
        lib.device_info_is_touch.restype = ctypes.c_bool

        lib.free_device_info.argtypes = [ctypes.POINTER(_CDeviceInfo)]
        lib.free_device_info.restype = None

        lib.stark_set_hardware_type.argtypes = [ctypes.c_void_p, ctypes.c_uint8, ctypes.c_uint8]
        lib.stark_set_hardware_type.restype = None

        lib.stark_set_finger_unit_mode.argtypes = [ctypes.c_void_p, ctypes.c_uint8, ctypes.c_uint8]
        lib.stark_set_finger_unit_mode.restype = None

        lib.stark_enable_touch_sensor.argtypes = [ctypes.c_void_p, ctypes.c_uint8, ctypes.c_uint8]
        lib.stark_enable_touch_sensor.restype = None

        lib.stark_get_touch_status.argtypes = [ctypes.c_void_p, ctypes.c_uint8]
        lib.stark_get_touch_status.restype = ctypes.POINTER(_CTouchFingerData)

        lib.free_touch_finger_data.argtypes = [ctypes.POINTER(_CTouchFingerData)]
        lib.free_touch_finger_data.restype = None

        lib.stark_set_finger_positions.argtypes = [
            ctypes.c_void_p, ctypes.c_uint8, ctypes.POINTER(ctypes.c_uint16), ctypes.c_size_t
        ]
        lib.stark_set_finger_positions.restype = None

        lib.stark_set_finger_positions_and_speeds.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint8,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_size_t,
        ]
        lib.stark_set_finger_positions_and_speeds.restype = None

        lib.stark_set_finger_currents.argtypes = [
            ctypes.c_void_p, ctypes.c_uint8, ctypes.POINTER(ctypes.c_int16), ctypes.c_size_t
        ]
        lib.stark_set_finger_currents.restype = None

        lib.stark_get_motor_status.argtypes = [ctypes.c_void_p, ctypes.c_uint8]
        lib.stark_get_motor_status.restype = ctypes.POINTER(_CMotorStatusData)

        lib.free_motor_status_data.argtypes = [ctypes.POINTER(_CMotorStatusData)]
        lib.free_motor_status_data.restype = None

        return lib
    return None


class BaseHandDriver:
    """Common interface for dual dexterous hand drivers."""

    hand_type: str = "mock"

    def __init__(self, dry_run: bool = False) -> None:
        self.dry_run = bool(dry_run)
        self._lock = threading.Lock()
        self.left_preset: str = "open"
        self.right_preset: str = "open"

    def init(self) -> None:
        pass

    def set_preset(self, side: str, preset: str, duration_s: float = 0.45) -> str:
        raise NotImplementedError

    def stop_and_release(self) -> None:
        pass

    def get_hand_telemetry(self) -> dict[str, Any]:
        """Return per-hand 5-finger closure & tactile status for the visual proprioception HUD."""
        preset_closure = {
            "open": [4, 4, 4, 4, 4],
            "half": [45, 45, 48, 48, 45],
            "grasp": [78, 86, 95, 95, 92],
        }
        preset_labels = {
            "open": ("open", "张开"),
            "half": ("half", "预弯"),
            "grasp": ("grasp_no_sensor", "已闭合 (无触觉)"),
        }
        with self._lock:
            lp = self.left_preset
            rp = self.right_preset

        def _make_side(preset: str) -> dict[str, Any]:
            code, label = preset_labels.get(preset, ("open", "张开"))
            return {
                "enabled": True,
                "tactile_enabled": False,
                "preset": preset,
                "finger_closure_5": list(preset_closure.get(preset, [0, 0, 0, 0, 0])),
                "touch_normals_5": [0, 0, 0, 0, 0],
                "contact_fingers": 0,
                "status_code": code,
                "status_label": label,
            }

        return {
            "hand_type": self.hand_type,
            "left": _make_side(lp),
            "right": _make_side(rp),
        }

    def close(self) -> None:
        pass


class MockHandDriver(BaseHandDriver):
    hand_type = "mock"

    def set_preset(self, side: str, preset: str, duration_s: float = 0.45) -> str:
        if preset not in ("open", "half", "grasp"):
            raise ValueError(f"Unknown gripper preset: {preset}")
        time.sleep(min(0.15, duration_s))
        with self._lock:
            if side == "left":
                self.left_preset = preset
            else:
                self.right_preset = preset
        return ""


class Dex3HandDriver(BaseHandDriver):
    """Official Unitree Dex3-1 7-DOF hand controller over unitree_sdk2py DDS."""

    hand_type = "dex3"

    def __init__(self, dry_run: bool = False, kp: float = 1.5, kd: float = 0.1) -> None:
        super().__init__(dry_run=dry_run)
        self.kp = float(kp)
        self.kd = float(kd)
        self._pub_left: Any = None
        self._pub_right: Any = None
        self._HandCmd_factory: Any = None
        self._left_q = DEX3_LEFT_PRESETS_RAD["open"].copy()
        self._right_q = DEX3_RIGHT_PRESETS_RAD["open"].copy()

    def init(self) -> None:
        if self.dry_run:
            return
        from unitree_sdk2py.core.channel import ChannelPublisher  # type: ignore
        from unitree_sdk2py.idl.default import unitree_hg_msg_dds__HandCmd_  # type: ignore
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import HandCmd_  # type: ignore

        self._HandCmd_factory = unitree_hg_msg_dds__HandCmd_
        self._pub_left = ChannelPublisher("rt/dex3/left/cmd", HandCmd_)
        self._pub_left.Init()
        self._pub_right = ChannelPublisher("rt/dex3/right/cmd", HandCmd_)
        self._pub_right.Init()
        self._write_hand("left", self._left_q)
        self._write_hand("right", self._right_q)

    def _write_hand(self, side: str, q7: np.ndarray, mode_status: int = 0x01) -> None:
        if self.dry_run:
            return
        cmd = self._HandCmd_factory()
        for i in range(7):
            cmd.motor_cmd[i].mode = _pack_dex3_ris_mode(i, status=mode_status, timeout=0)
            cmd.motor_cmd[i].q = float(q7[i])
            cmd.motor_cmd[i].dq = 0.0
            cmd.motor_cmd[i].tau = 0.0
            cmd.motor_cmd[i].kp = self.kp if mode_status == 0x01 else 0.0
            cmd.motor_cmd[i].kd = self.kd if mode_status == 0x01 else 0.05
        pub = self._pub_left if side == "left" else self._pub_right
        if pub is not None:
            pub.Write(cmd)

    def set_preset(self, side: str, preset: str, duration_s: float = 0.45) -> str:
        table = DEX3_LEFT_PRESETS_RAD if side == "left" else DEX3_RIGHT_PRESETS_RAD
        if preset not in table:
            raise ValueError(f"Unknown Dex3 preset: {preset}")
        phases = ("half", "grasp") if preset == "grasp" else (preset,)
        for ph in phases:
            q_end = table[ph]
            q_start = (self._left_q if side == "left" else self._right_q).copy()
            steps = max(8, int(round(duration_s * 50 / len(phases))))
            for i in range(1, steps + 1):
                a = 0.5 - 0.5 * math.cos(math.pi * i / steps)
                q_cur = (1.0 - a) * q_start + a * q_end
                self._write_hand(side, q_cur)
                time.sleep(0.02)
            if side == "left":
                self._left_q = q_end.copy()
            else:
                self._right_q = q_end.copy()
        with self._lock:
            if side == "left":
                self.left_preset = preset
            else:
                self.right_preset = preset
        return ""

    def stop_and_release(self) -> None:
        self._write_hand("left", self._left_q, mode_status=0x00)
        self._write_hand("right", self._right_q, mode_status=0x00)


class _Revo2Side:
    """Single BrainCo Revo2 hand context mirroring SONIC's `Revo2Hands::HandContext`."""

    def __init__(self, side: str, port: str, slave_id: int, baudrate: int) -> None:
        self.side = side
        self.port = port
        self.slave_id = int(slave_id)
        self.baudrate = int(baudrate)
        self.handle: ctypes.c_void_p | None = None
        self.enabled = False
        self.tactile_enabled = False
        self.hardware_type = 10  # STARK_HARDWARE_TYPE_REVO2_BASIC
        self.serial_number = ""
        self.firmware_version = ""
        self.lock = threading.Lock()
        self.io_lock = threading.Lock()
        self.target_preset = "open"
        self.cmd_gen = 0
        self.last_cmd_ts = 0.0
        self.stop_event = threading.Event()
        self.wake_event = threading.Event()
        self.worker: threading.Thread | None = None
        self.tel_cache: dict[str, Any] | None = None
        self.tel_cache_ts: float = 0.0


class BrainCoHandDriver(BaseHandDriver):
    """BrainCo Revo2 / Revo2Touch 6-DOF hand driver in Parallel-Gripper Mode (via `libbc_stark_sdk.so`).

    Uses `libbc_stark_sdk.so` over USB RS-485 directly:
      - Left : `/dev/serial/by-id/usb-FTDI_USB__-__Serial_Converter_FTB6G6V8-if01-port0` (id 0x7e / 126)
      - Right: `/dev/serial/by-id/usb-FTDI_USB__-__Serial_Converter_FTB6G6V8-if02-port0` (id 0x7f / 127)
      - Baud : 460800, FINGER_UNIT_MODE_NORMALIZED (0..1000)
      - Parallel-Gripper kinematics:
          * open  : Thumb pre-opposed (`ch1=820`) forming a wide C-shaped 2-jaw gripper opening;
                    all 5 flexion channels fully open (`0`), eliminating sideways thumb sweep!
          * half  : Uniform synchronous mid-pinch (~42% closure) with thumb staying opposed.
          * grasp : Zero-delay uniform opposing pinch across thumb + all 4 aligned fingers,
                    transitioning immediately into tactile adaptive current hold on >=2 finger contact.
    """

    hand_type = "brainco"
    # Parallel-gripper presets [ThumbBend, ThumbOppose, Index, Middle, Ring, Pinky] in 0..1000
    GRIPPER_OPEN_POS = [0, 820, 0, 0, 0, 0]
    GRIPPER_HALF_POS = [260, 850, 400, 420, 420, 400]
    GRIPPER_GRASP_POS = [600, 850, 900, 920, 920, 900]
    GRIPPER_OPEN_SPD = [450, 500, 450, 450, 450, 450]
    GRIPPER_HALF_SPD = [350, 500, 350, 350, 350, 350]
    GRIPPER_GRASP_SPD = [320, 500, 320, 320, 320, 320]

    def __init__(
        self,
        dry_run: bool = False,
        left_port: str = DEFAULT_REVO2_LEFT_PORT,
        right_port: str = DEFAULT_REVO2_RIGHT_PORT,
        left_id: int = DEFAULT_REVO2_LEFT_ID,
        right_id: int = DEFAULT_REVO2_RIGHT_ID,
        baudrate: int = DEFAULT_REVO2_BAUDRATE,
    ) -> None:
        super().__init__(dry_run=dry_run)
        self._lib: ctypes.CDLL | None = None
        self._sides: dict[str, _Revo2Side] = {
            "left": _Revo2Side("left", left_port, left_id, baudrate),
            "right": _Revo2Side("right", right_port, right_id, baudrate),
        }
        self._use_dds_fallback = False
        self._pub_left: Any = None
        self._pub_right: Any = None
        self._HandCmd_factory: Any = None
        self._left_q = BRAINCO_PRESETS_RAD["open"].copy()
        self._right_q = BRAINCO_PRESETS_RAD["open"].copy()

    @staticmethod
    def _ratio_to_positions(ratio: float, num_fingers: int = 5) -> list[int]:
        """Exact port of SONIC `Revo2Hands::ratioToPositions`."""
        r = max(0.0, min(1.0, float(ratio)))
        if num_fingers <= 0 or r <= 0.0:
            return [0, 0, 0, 0, 0, 0]
        pos = [0, 0, 0, 0, 0, 0]
        pos[0] = int(round(500.0 * r))
        pos[1] = int(round(750.0 * r))
        if num_fingers >= 2:
            pos[2] = int(round(850.0 * r))
        if num_fingers >= 3:
            pos[3] = int(round(1000.0 * r))
        if num_fingers >= 4:
            pos[4] = int(round(1000.0 * r))
        if num_fingers >= 5:
            pos[5] = int(round(1000.0 * r))
        return pos

    def _u16_arr(self, vals: list[int]):
        return (ctypes.c_uint16 * 6)(*[max(0, min(1000, int(v))) for v in vals])

    def _i16_arr(self, vals: list[int]):
        return (ctypes.c_int16 * 6)(*[max(-1000, min(1000, int(v))) for v in vals])

    def _stark_apply_open(self, ctx: _Revo2Side) -> None:
        with ctx.io_lock:
            if self._lib is None or not ctx.handle:
                return
            # Parallel-gripper open: exit adaptive current hold, keep thumb pre-opposed in C-jaw ready pose
            z_cur = self._i16_arr([0, 0, 0, 0, 0, 0])
            self._lib.stark_set_finger_currents(ctx.handle, ctx.slave_id, z_cur, 6)
            o_pos = self._u16_arr(self.GRIPPER_OPEN_POS)
            o_spd = self._u16_arr(self.GRIPPER_OPEN_SPD)
            self._lib.stark_set_finger_positions_and_speeds(ctx.handle, ctx.slave_id, o_pos, o_spd, 6)

    def _stark_read_touch_normals(self, ctx: _Revo2Side) -> list[int] | None:
        with ctx.io_lock:
            if self._lib is None or not ctx.handle or not ctx.tactile_enabled:
                return None
            ptr = self._lib.stark_get_touch_status(ctx.handle, ctx.slave_id)
            if not ptr:
                return None
            try:
                return [int(ptr.contents.items[i].normal_force1) for i in range(5)]
            finally:
                self._lib.free_touch_finger_data(ptr)

    def _stark_read_motor_positions(self, ctx: _Revo2Side) -> list[int] | None:
        with ctx.io_lock:
            if self._lib is None or not ctx.handle:
                return None
            ptr = self._lib.stark_get_motor_status(ctx.handle, ctx.slave_id)
            if not ptr:
                return None
            try:
                return [int(ptr.contents.positions[i]) for i in range(6)]
            finally:
                self._lib.free_motor_status_data(ptr)

    def get_hand_telemetry(self) -> dict[str, Any]:
        """Rate-limited (0.4s cache) 5-finger closure & tactile status for both Revo2Touch hands."""
        if self.dry_run or self._use_dds_fallback or self._lib is None:
            return super().get_hand_telemetry()

        now = time.monotonic()
        out: dict[str, Any] = {"hand_type": self.hand_type}
        for side in ("left", "right"):
            ctx = self._sides[side]
            with ctx.lock:
                preset = ctx.target_preset
                last_cmd_ts = ctx.last_cmd_ts
                cached = ctx.tel_cache
                cached_ts = ctx.tel_cache_ts

            if not ctx.enabled:
                out[side] = {
                    "enabled": False,
                    "tactile_enabled": False,
                    "preset": preset,
                    "finger_closure_5": [0, 0, 0, 0, 0],
                    "touch_normals_5": [0, 0, 0, 0, 0],
                    "contact_fingers": 0,
                    "status_code": "offline",
                    "status_label": "未连接 (离线)",
                }
                continue

            if cached is not None and (now - cached_ts) < 0.40:
                out[side] = dict(cached)
                continue

            pos6 = self._stark_read_motor_positions(ctx)
            normals5 = self._stark_read_touch_normals(ctx) if ctx.tactile_enabled else None

            if pos6 is not None:
                # Thumb bar tracks flexion pinch (ch0, 0..600 -> 0..100%) since ch1 stays pre-opposed in C-jaw open!
                closure5 = [
                    round(min(100.0, pos6[0] / 6.0), 1),
                    round(min(100.0, pos6[2] / 10.0), 1),
                    round(min(100.0, pos6[3] / 10.0), 1),
                    round(min(100.0, pos6[4] / 10.0), 1),
                    round(min(100.0, pos6[5] / 10.0), 1),
                ]
            else:
                fallback = {"open": [4, 4, 4, 4, 4], "half": [45, 45, 48, 48, 45], "grasp": [78, 86, 95, 95, 92]}
                closure5 = list(fallback.get(preset, [0, 0, 0, 0, 0]))

            touch5 = list(normals5) if normals5 is not None else [0, 0, 0, 0, 0]
            contact_fingers = sum(1 for n in touch5 if n > 10)
            elapsed_since_cmd = now - last_cmd_ts

            if preset == "open":
                if contact_fingers >= 1:
                    status_code, status_label = "touch", f"张开 · 轻触 ({contact_fingers}指)"
                else:
                    status_code, status_label = "open", "张开"
            elif preset == "half":
                if contact_fingers >= 2:
                    status_code, status_label = "grasped", f"预弯接触 ({contact_fingers}指)"
                elif contact_fingers == 1:
                    status_code, status_label = "touch", "预弯 · 轻触 (1指)"
                else:
                    status_code, status_label = "half", "预弯"
            else:  # grasp
                if not ctx.tactile_enabled:
                    status_code, status_label = "grasp_no_sensor", "已包握 (无触觉)"
                elif contact_fingers >= 2:
                    status_code, status_label = "grasped", f"稳固抓握 ({contact_fingers}指受力)"
                elif contact_fingers == 1:
                    status_code, status_label = "touch", "轻触接触 (1指受力)"
                elif elapsed_since_cmd < 1.3:
                    status_code, status_label = "closing", "正在闭合..."
                else:
                    status_code, status_label = "empty_grasp", "疑似抓空 (无受力)"

            entry = {
                "enabled": True,
                "tactile_enabled": bool(ctx.tactile_enabled),
                "preset": preset,
                "finger_closure_5": closure5,
                "touch_normals_5": touch5,
                "contact_fingers": int(contact_fingers),
                "status_code": status_code,
                "status_label": status_label,
            }
            with ctx.lock:
                ctx.tel_cache = entry
                ctx.tel_cache_ts = now
            out[side] = dict(entry)
        return out

    def _init_stark_side(self, ctx: _Revo2Side) -> None:
        assert self._lib is not None
        resolved_port = ctx.port
        resolved_id = ctx.slave_id
        resolved_baud = ctx.baudrate

        cfg_ptr = self._lib.auto_detect_modbus_revo2(ctx.port.encode("utf-8"), True)
        if cfg_ptr:
            try:
                cfg = cfg_ptr.contents
                if cfg.port_name:
                    resolved_port = cfg.port_name.decode("utf-8", errors="ignore")
                resolved_id = int(cfg.slave_id)
                resolved_baud = int(cfg.baudrate)
                print(
                    f"[Revo2Hands] {ctx.side} auto-detected {resolved_port} "
                    f"id=0x{resolved_id:02x} baud={resolved_baud}",
                    flush=True,
                )
            finally:
                self._lib.free_device_config(cfg_ptr)
        else:
            print(
                f"[Revo2Hands] {ctx.side} auto-detect failed, falling back to "
                f"{resolved_port} id=0x{resolved_id:02x} baud={resolved_baud}",
                flush=True,
            )

        ctx.port = resolved_port
        ctx.slave_id = resolved_id
        ctx.baudrate = resolved_baud
        handle = self._lib.modbus_open(resolved_port.encode("utf-8"), resolved_baud)
        if not handle:
            print(f"[Revo2Hands] {ctx.side} disabled: failed to open {resolved_port}", flush=True)
            return
        ctx.handle = handle
        time.sleep(0.12)

        hw_type = 10  # STARK_HARDWARE_TYPE_REVO2_BASIC
        responded = False
        for _ in range(3):
            info_ptr = self._lib.stark_get_device_info(handle, resolved_id)
            if info_ptr:
                try:
                    info = info_ptr.contents
                    hw_type = int(info.hardware_type)
                    ctx.tactile_enabled = bool(self._lib.device_info_is_touch(info_ptr))
                    ctx.serial_number = info.serial_number.decode("utf-8", errors="ignore") if info.serial_number else ""
                    ctx.firmware_version = info.firmware_version.decode("utf-8", errors="ignore") if info.firmware_version else ""
                    responded = True
                    print(
                        f"[Revo2Hands] {ctx.side} SN={ctx.serial_number} fw={ctx.firmware_version} "
                        f"hw_type={hw_type} tactile={ctx.tactile_enabled}",
                        flush=True,
                    )
                    break
                finally:
                    self._lib.free_device_info(info_ptr)
            time.sleep(0.1)

        if not responded:
            print(
                f"[Revo2Hands] {ctx.side} hand did NOT respond on {resolved_port} (id=0x{resolved_id:02x}); "
                "marking disabled (check cable/power).",
                flush=True,
            )
            self._lib.modbus_close(handle)
            ctx.handle = None
            ctx.enabled = False
            return

        ctx.hardware_type = hw_type
        self._lib.stark_set_hardware_type(handle, resolved_id, hw_type)
        self._lib.stark_set_finger_unit_mode(handle, resolved_id, 0)  # FINGER_UNIT_MODE_NORMALIZED
        time.sleep(0.05)

        if ctx.tactile_enabled:
            self._lib.stark_enable_touch_sensor(handle, resolved_id, 0x1F)
            time.sleep(0.25)

        ctx.enabled = True
        self._stark_apply_open(ctx)
        ctx.worker = threading.Thread(target=self._run_side_worker, args=(ctx,), name=f"revo2-{ctx.side}", daemon=True)
        ctx.worker.start()

    def _run_side_worker(self, ctx: _Revo2Side) -> None:
        """Dedicated per-hand worker implementing SONIC's open / half / tactile-adaptive grasp."""
        assert self._lib is not None
        last_gen = -1

        while not ctx.stop_event.is_set():
            ctx.wake_event.wait(timeout=0.2)
            ctx.wake_event.clear()
            if ctx.stop_event.is_set():
                break

            with ctx.lock:
                gen = ctx.cmd_gen
                preset = ctx.target_preset
            if gen == last_gen:
                continue
            last_gen = gen

            if preset == "open":
                # SONIC open: zero currents + open positions with 3 retries over 300ms
                for _ in range(3):
                    self._stark_apply_open(ctx)
                    if ctx.stop_event.wait(0.10):
                        return
                    with ctx.lock:
                        if ctx.cmd_gen != gen:
                            break
                continue

            if preset == "half":
                # Parallel-gripper half pinch (~42% uniform closure, thumb stays opposed)
                with ctx.io_lock:
                    if not ctx.handle:
                        continue
                    z_cur = self._i16_arr([0, 0, 0, 0, 0, 0])
                    self._lib.stark_set_finger_currents(ctx.handle, ctx.slave_id, z_cur, 6)
                    pos = self._u16_arr(self.GRIPPER_HALF_POS)
                    spd = self._u16_arr(self.GRIPPER_HALF_SPD)
                    self._lib.stark_set_finger_positions_and_speeds(ctx.handle, ctx.slave_id, pos, spd, 6)
                continue

            if preset == "grasp":
                # Parallel-gripper synchronous opposing pinch (zero sideways thumb sweep, uniform 4-finger speed)
                with ctx.io_lock:
                    if not ctx.handle:
                        continue
                    z_cur = self._i16_arr([0, 0, 0, 0, 0, 0])
                    self._lib.stark_set_finger_currents(ctx.handle, ctx.slave_id, z_cur, 6)
                    pos_arr = self._u16_arr(self.GRIPPER_GRASP_POS)
                    spd_arr = self._u16_arr(self.GRIPPER_GRASP_SPD)
                    self._lib.stark_set_finger_positions_and_speeds(ctx.handle, ctx.slave_id, pos_arr, spd_arr, 6)

                # Tactile contact monitoring -> adaptive current hold (180 mA light / 500 mA firm)
                if ctx.tactile_enabled:
                    t_start = time.monotonic()
                    while not ctx.stop_event.is_set() and (time.monotonic() - t_start) < 1.6:
                        if ctx.stop_event.wait(0.06):
                            return
                        with ctx.lock:
                            if ctx.cmd_gen != gen:
                                break
                        normals = self._stark_read_touch_normals(ctx)
                        if normals is not None:
                            contacted = [n for n in normals if n > 10]
                            if len(contacted) >= 2:
                                avg_n = sum(contacted) // len(contacted)
                                base_cur = 500 if avg_n > 150 else 180
                                with ctx.io_lock:
                                    if ctx.handle:
                                        cur_arr = self._i16_arr([base_cur, 500, base_cur, base_cur, base_cur, base_cur])
                                        self._lib.stark_set_finger_currents(ctx.handle, ctx.slave_id, cur_arr, 6)
                                with ctx.lock:
                                    ctx.tel_cache_ts = 0.0
                                print(
                                    f"[Revo2Hands] {ctx.side} parallel-gripper tactile hold ({len(contacted)} fingers, "
                                    f"avg={avg_n}) -> adaptive current {base_cur} mA",
                                    flush=True,
                                )
                                break

    def init(self) -> None:
        if self.dry_run:
            return

        lib = _load_stark_lib()
        if lib is not None:
            self._lib = lib
            self._lib.init_logging(1)  # LOG_LEVEL_WARN
            self._init_stark_side(self._sides["left"])
            self._init_stark_side(self._sides["right"])
            if self._sides["left"].enabled or self._sides["right"].enabled:
                print(
                    f"[Revo2Hands] SONIC Stark RS-485 driver active "
                    f"(left={self._sides['left'].enabled}, right={self._sides['right'].enabled})",
                    flush=True,
                )
                return

        # Fallback to DDS if libbc_stark_sdk.so is absent or no RS-485 hand opened
        self._use_dds_fallback = True
        try:
            from unitree_sdk2py.core.channel import ChannelPublisher  # type: ignore
            from unitree_sdk2py.idl.default import unitree_hg_msg_dds__HandCmd_  # type: ignore
            from unitree_sdk2py.idl.unitree_hg.msg.dds_ import HandCmd_  # type: ignore

            self._HandCmd_factory = unitree_hg_msg_dds__HandCmd_
            self._pub_left = ChannelPublisher("rt/brainco/left/cmd", HandCmd_)
            self._pub_left.Init()
            self._pub_right = ChannelPublisher("rt/brainco/right/cmd", HandCmd_)
            self._pub_right.Init()
            self._write_dds("left", self._left_q)
            self._write_dds("right", self._right_q)
        except Exception as exc:
            print(f"[Revo2Hands] Fallback DDS init warning: {exc}", flush=True)

    def _write_dds(self, side: str, q6: np.ndarray) -> None:
        if self.dry_run or self._HandCmd_factory is None:
            return
        cmd = self._HandCmd_factory()
        for i in range(6):
            cmd.motor_cmd[i].mode = 1
            cmd.motor_cmd[i].q = float(q6[i])
            cmd.motor_cmd[i].dq = 0.0
            cmd.motor_cmd[i].kp = 25.0
            cmd.motor_cmd[i].kd = 1.5
        pub = self._pub_left if side == "left" else self._pub_right
        if pub is not None:
            pub.Write(cmd)

    def set_preset(self, side: str, preset: str, duration_s: float = 0.45) -> str:
        if side not in ("left", "right"):
            raise ValueError(f"Unknown hand side: {side}")
        if preset not in ("open", "half", "grasp"):
            raise ValueError(f"Unknown BrainCo preset: {preset}")

        if self.dry_run:
            time.sleep(min(0.12, duration_s))
            with self._lock:
                if side == "left":
                    self.left_preset = preset
                else:
                    self.right_preset = preset
            return ""

        if not self._use_dds_fallback and self._lib is not None:
            ctx = self._sides[side]
            if not ctx.enabled:
                return f"{'左' if side == 'left' else '右'}手 Revo2 串口未连接 ({ctx.port})"
            with ctx.lock:
                ctx.target_preset = preset
                ctx.cmd_gen += 1
                ctx.last_cmd_ts = time.monotonic()
                ctx.tel_cache_ts = 0.0
            ctx.wake_event.set()
            with self._lock:
                if side == "left":
                    self.left_preset = preset
                else:
                    self.right_preset = preset
            return ""

        # DDS fallback path
        phases = ("half", "grasp") if preset == "grasp" else (preset,)
        for ph in phases:
            q_end = BRAINCO_PRESETS_RAD[ph]
            q_start = (self._left_q if side == "left" else self._right_q).copy()
            steps = max(8, int(round(duration_s * 50 / len(phases))))
            for i in range(1, steps + 1):
                a = 0.5 - 0.5 * math.cos(math.pi * i / steps)
                self._write_dds(side, (1.0 - a) * q_start + a * q_end)
                time.sleep(0.02)
            if side == "left":
                self._left_q = q_end.copy()
            else:
                self._right_q = q_end.copy()
        with self._lock:
            if side == "left":
                self.left_preset = preset
            else:
                self.right_preset = preset
        return ""

    def stop_and_release(self) -> None:
        if self.dry_run:
            return
        if not self._use_dds_fallback and self._lib is not None:
            for side, ctx in self._sides.items():
                if ctx.enabled:
                    with ctx.lock:
                        ctx.target_preset = "open"
                        ctx.cmd_gen += 1
                    ctx.wake_event.set()
            with self._lock:
                self.left_preset = "open"
                self.right_preset = "open"

    def close(self) -> None:
        if not self._use_dds_fallback and self._lib is not None:
            for ctx in self._sides.values():
                ctx.stop_event.set()
                ctx.wake_event.set()
                if ctx.worker is not None:
                    ctx.worker.join(timeout=2.0)
                    ctx.worker = None
                with ctx.io_lock:
                    if ctx.handle:
                        try:
                            z_cur = self._i16_arr([0, 0, 0, 0, 0, 0])
                            self._lib.stark_set_finger_currents(ctx.handle, ctx.slave_id, z_cur, 6)
                            z_pos = self._u16_arr([0, 0, 0, 0, 0, 0])
                            self._lib.stark_set_finger_positions(ctx.handle, ctx.slave_id, z_pos, 6)
                            self._lib.modbus_close(ctx.handle)
                        except Exception:
                            pass
                        ctx.handle = None
                ctx.enabled = False


class InspireHandDriver(BaseHandDriver):
    """Inspire RH56 6-DOF hand driver via Unitree DDS bridge (`rt/inspire/cmd`, MotorCmds_)."""

    hand_type = "inspire"

    def __init__(self, dry_run: bool = False) -> None:
        super().__init__(dry_run=dry_run)
        self._pub: Any = None
        self._left_norm = INSPIRE_PRESETS_NORM["open"].copy()
        self._right_norm = INSPIRE_PRESETS_NORM["open"].copy()

    def init(self) -> None:
        if self.dry_run:
            return
        from unitree_sdk2py.core.channel import ChannelPublisher  # type: ignore
        from unitree_sdk2py.idl.unitree_go.msg.dds_ import MotorCmds_, MotorCmd_  # type: ignore

        self._MotorCmds_cls = MotorCmds_
        self._MotorCmd_cls = MotorCmd_
        self._pub = ChannelPublisher("rt/inspire/cmd", MotorCmds_)
        self._pub.Init()
        self._write_both()

    def _write_both(self) -> None:
        if self.dry_run or self._pub is None:
            return
        vals = np.concatenate([self._right_norm, self._left_norm], axis=0)
        msg = self._MotorCmds_cls(cmds=[self._MotorCmd_cls(q=float(v)) for v in vals])
        self._pub.Write(msg)

    def set_preset(self, side: str, preset: str, duration_s: float = 0.45) -> str:
        if preset not in INSPIRE_PRESETS_NORM:
            raise ValueError(f"Unknown Inspire preset: {preset}")
        end = INSPIRE_PRESETS_NORM[preset]
        start = (self._left_norm if side == "left" else self._right_norm).copy()
        steps = max(8, int(round(duration_s * 50)))
        for i in range(1, steps + 1):
            a = 0.5 - 0.5 * math.cos(math.pi * i / steps)
            cur = (1.0 - a) * start + a * end
            if side == "left":
                self._left_norm = cur
            else:
                self._right_norm = cur
            self._write_both()
            time.sleep(0.02)
        with self._lock:
            if side == "left":
                self.left_preset = preset
            else:
                self.right_preset = preset
        return ""


def create_hand_driver(hand_type: str, dry_run: bool = False) -> BaseHandDriver:
    ht = hand_type.lower().strip()
    if ht in ("mock", "none"):
        return MockHandDriver(dry_run=True)
    if ht == "dex3":
        return Dex3HandDriver(dry_run=dry_run)
    if ht == "brainco":
        return BrainCoHandDriver(dry_run=dry_run)
    if ht == "inspire":
        return InspireHandDriver(dry_run=dry_run)
    raise ValueError(f"Unsupported hand_type: {hand_type!r} (choose dex3, brainco, inspire, mock)")
