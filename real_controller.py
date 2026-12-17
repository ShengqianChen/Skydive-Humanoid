"""Real-robot controller dropping directly into Skydive_G1_Web in place of MuJoCo simulation.

Replaces:
  - Simulated koda_front RGB + Depth  ->  Real Intel RealSense D435i (RGB + unaligned Depth + OpenCV INPAINT_NS)
  - Simulated MuJoCo Anchor 1 stepping ->  Real Unitree G1 via official unitree_sdk2py
                                           (LocoClient + rt/arm_sdk Jacobian IK, OR Anchor 1 -> rt/lowcmd)
  - Simulated BrainCo hand PD         ->  Real Dexterous Hand driver (Dex3-1 / BrainCo / Inspire / Mock)

Exposes the exact same `execute_action`, `get_status_dict`, `render_jpeg`, `render_depth_jpeg`,
`reset`, and `close` interface as `G1AbstractRobotController`.
"""
from __future__ import annotations

import base64
import math
import threading
import time
from pathlib import Path
from typing import Any

from real_hardware.anchor_zmq_bridge import AnchorZmqBridge, DEFAULT_CONTROL_ENDPOINT, DEFAULT_POSE_PORT
from real_hardware.d435i_camera import D435iCamera
from real_hardware.dex_hand_driver import BaseHandDriver, create_hand_driver
from real_hardware.g1_pose_renderer import G1PoseRenderer
from real_hardware.g1_sdk2_bridge import G1RealHardwareBridge

STEP_SIZE_PROFILES: dict[str, dict[str, float]] = {
    "fine": {"eef_m": 0.05, "walk_xy_m": 0.20, "walk_yaw_deg": 15.0, "waist_rad": 0.10, "squat_m": 0.05},
    "medium": {"eef_m": 0.07, "walk_xy_m": 0.26, "walk_yaw_deg": 22.0, "waist_rad": 0.15, "squat_m": 0.08},
    "large": {"eef_m": 0.10, "walk_xy_m": 0.32, "walk_yaw_deg": 30.0, "waist_rad": 0.22, "squat_m": 0.12},
}


class RealG1RobotController:
    """Thread-safe real Unitree G1 + RealSense D435i discrete button controller."""

    def __init__(
        self,
        network_interface: str = "eth0",
        domain_id: int = 0,
        control_mode: str = "anchor1_zmq",
        hand_type: str = "dex3",
        camera_mode: str = "real",
        camera_serial: str = "",
        dry_run: bool = False,
        kit_root: Path | None = None,
        anchor_control_endpoint: str = DEFAULT_CONTROL_ENDPOINT,
        anchor_pose_port: int = DEFAULT_POSE_PORT,
        show_operator_bar: bool = False,
    ) -> None:
        self._lock = threading.RLock()
        self.backend = "real"
        self.scene_name = "real"
        self.dry_run = bool(dry_run)
        self.show_operator_bar = bool(show_operator_bar)
        self.on_control_step = None

        self.camera = D435iCamera(
            width=640,
            height=480,
            fps=30,
            serial=camera_serial,
            mock=(camera_mode == "mock"),
            depth_min_m=0.0,
            depth_max_m=2.0,
            inpaint_radius=0,
        )
        resolved_kit = kit_root or (Path(__file__).resolve().parent / "g1_real2sim_anchor1_skydive_kit")
        if control_mode == "anchor1_zmq":
            self.bridge: Any = AnchorZmqBridge(
                network_interface=network_interface,
                domain_id=domain_id,
                control_endpoint=anchor_control_endpoint,
                pose_port=anchor_pose_port,
                dry_run=dry_run,
                kit_root=resolved_kit,
            )
        else:
            self.bridge = G1RealHardwareBridge(
                network_interface=network_interface,
                domain_id=domain_id,
                control_mode=control_mode,
                dry_run=dry_run,
                kit_root=resolved_kit,
            )
        self.hands: BaseHandDriver = create_hand_driver(hand_type=hand_type, dry_run=dry_run)
        try:
            self.pose_renderer: G1PoseRenderer | None = G1PoseRenderer(kit_root=resolved_kit, width=340, height=230)
        except Exception as exc:
            print(f"[RealG1] 3D MuJoCo pose renderer unavailable (SVG fallback active): {exc}", flush=True)
            self.pose_renderer = None
        self._pose_b64_cache: dict[str, str] = {}
        self._pose_b64_ts: float = 0.0

        self.step_profile: str = "medium"
        self.action_count: int = 0
        self.history: list[dict[str, Any]] = []
        self.last_action_label: str = "真机初始化中..."
        self.last_action_warning: str = ""
        self.last_receipt: dict[str, str] = {
            "level": "info",
            "text": (
                "等待操作指令 · 请按流程准备站立并启用控制"
                if self.show_operator_bar
                else "Skydive 极简安全模式 · 阻尼与启停由人工终端控制 (scripts/operator_cli.py)"
            ),
        }
        self._start_ts = time.time()

        # Connect hardware components
        self.camera.start()
        self.bridge.connect()
        self.hands.init()
        mode_tag = "DRY-RUN 联调" if self.dry_run else f"真机 {control_mode}"
        self.last_action_label = (
            f"READY_FOR_STAND ({mode_tag} · 请先点击「① 准备站立」)"
            if self.show_operator_bar
            else f"READY_FOR_STAND ({mode_tag} · 等待人工终端启用控制)"
        )

    @property
    def left_gripper_state(self) -> str:
        return self.hands.left_preset

    @property
    def right_gripper_state(self) -> str:
        return self.hands.right_preset

    def reset(self) -> dict[str, Any]:
        with self._lock:
            warn = self.bridge.reset_to_ready_pose()
            self.hands.set_preset("left", "open", duration_s=0.35)
            self.hands.set_preset("right", "open", duration_s=0.35)
            self.action_count = 0
            self.history = []
            self.last_action_label = "真机已回初始准备姿 (双手张开)"
            self.last_action_warning = warn
            self.last_receipt = {
                "level": "warn" if warn else "ok",
                "text": f"回初始准备姿完成（双手张开，位于 D435i 视野内）" + (f" · {warn}" if warn else ""),
            }
            return self.get_status_dict()

    def execute_action(self, action_id: str) -> dict[str, Any]:
        with self._lock:
            t0 = time.perf_counter()
            prof = STEP_SIZE_PROFILES[self.step_profile]
            eef = prof["eef_m"]
            w_xy = prof["walk_xy_m"]
            w_yaw_deg = prof["walk_yaw_deg"]
            w_yaw_rad = math.radians(w_yaw_deg)
            waist_r = prof["waist_rad"]
            squat_dz = prof["squat_m"]

            warn = ""
            label = action_id

            # Emergency Stop / Anchor 1 STOP (always allowed immediately, latches STOPPED)
            if action_id in ("estop", "anchor_stop"):
                self.bridge.emergency_stop()
                self.hands.stop_and_release()
                self.last_action_label = "STOPPED · 已触发阻尼退出 (Damp)"
                self.last_action_warning = "按 Anchor 1 流程，STOPPED 状态已锁存，需重新启动服务会话后才可再次控制"
                self.last_receipt = {"level": "error", "text": "已触发阻尼急停 STOPPED（状态已锁存）"}
                return self.get_status_dict()

            # Official Anchor 1 lifecycle transitions
            if action_id == "anchor_prepare":
                warn = self.bridge.prepare_stand()
                self.last_action_label = "STANDING · 策略站立已就绪（点击「② 启用控制」解锁动作）"
                self.last_action_warning = warn
                self.last_receipt = {"level": "ok", "text": "① 准备站立完成 (STANDING) · 请点击「② 启用控制」"}
                return self.get_status_dict()

            if action_id == "anchor_start":
                warn = self.bridge.start_tracking()
                self.last_action_label = "TRACKING · 已启用网页控制"
                self.last_action_warning = warn
                self.last_receipt = {"level": "ok", "text": "② 已进入 TRACKING · 双手已移入 D435i 视野"}
                return self.get_status_dict()

            if action_id == "anchor_pause":
                warn = self.bridge.pause_to_standing()
                self.last_action_label = "STANDING · 已暂停输入，保持策略站立"
                self.last_action_warning = warn
                self.last_receipt = {"level": "info", "text": "已暂停控制输入，保持策略站立 (STANDING)"}
                return self.get_status_dict()

            # Step profile switching
            if action_id in ("step_fine", "step_medium", "step_large"):
                self.step_profile = action_id.replace("step_", "")
                names = {"fine": "精细 (5cm)", "medium": "标准 (7cm)", "large": "大步 (10cm)"}
                self.last_action_label = f"步幅切换为: {names[self.step_profile]}"
                self.last_action_warning = ""
                self.last_receipt = {"level": "info", "text": f"步幅档位已切换为 {names[self.step_profile]}"}
                return self.get_status_dict()

            # Ignore sim-only scene switching gracefully in real mode
            if action_id in ("scene_drawer", "scene_plate"):
                self.last_action_label = "真机模式（无需切换仿真场景）"
                self.last_action_warning = ""
                return self.get_status_dict()

            if action_id == "reset":
                return self.reset()

            before_tel = self.bridge.get_telemetry()

            if action_id == "hold":
                warn = self.bridge.hold_balance()
                label = "保持原地稳站"

            # 1. Locomotion (Lower body -> LocoClient.Move / Anchor1 5-link)
            elif action_id == "walk_forward":
                v = 0.16
                warn = self.bridge.walk_velocity_pulse(vx=+v, vy=0.0, vyaw=0.0, duration_s=w_xy / v)
                label = f"下肢前进 ({int(w_xy*100)}cm)"
            elif action_id == "walk_backward":
                v = 0.16
                warn = self.bridge.walk_velocity_pulse(vx=-v, vy=0.0, vyaw=0.0, duration_s=w_xy / v)
                label = f"下肢后退 ({int(w_xy*100)}cm)"
            elif action_id == "walk_left":
                v = 0.14
                warn = self.bridge.walk_velocity_pulse(vx=0.0, vy=+v, vyaw=0.0, duration_s=w_xy / v)
                label = f"下肢左移 ({int(w_xy*100)}cm)"
            elif action_id == "walk_right":
                v = 0.14
                warn = self.bridge.walk_velocity_pulse(vx=0.0, vy=-v, vyaw=0.0, duration_s=w_xy / v)
                label = f"下肢右移 ({int(w_xy*100)}cm)"
            elif action_id == "turn_left":
                w = 0.35
                warn = self.bridge.walk_velocity_pulse(vx=0.0, vy=0.0, vyaw=+w, duration_s=w_yaw_rad / w)
                label = f"下肢左转 ({int(w_yaw_deg)}°)"
            elif action_id == "turn_right":
                w = 0.35
                warn = self.bridge.walk_velocity_pulse(vx=0.0, vy=0.0, vyaw=-w, duration_s=w_yaw_rad / w)
                label = f"下肢右转 ({int(w_yaw_deg)}°)"
            elif action_id in ("squat_down", "waist_down"):
                warn = self.bridge.squat_step(down=True, delta_m=squat_dz)
                label = f"下蹲 (-{int(squat_dz*100)}cm)"
            elif action_id in ("squat_up", "waist_up"):
                warn = self.bridge.squat_step(down=False, delta_m=squat_dz)
                label = f"起身 (+{int(squat_dz*100)}cm)"

            # 2. Waist (Torso -> rt/arm_sdk waist joints 12..14)
            elif action_id == "waist_forward":
                warn = self.bridge.adjust_waist(d_pitch=+waist_r)
                label = "腰部前倾弯腰"
            elif action_id == "waist_backward":
                warn = self.bridge.adjust_waist(d_pitch=-waist_r)
                label = "腰部后仰起身"
            elif action_id == "waist_left":
                warn = self.bridge.adjust_waist(d_yaw=+waist_r * 1.4)
                label = "腰部左转"
            elif action_id == "waist_right":
                warn = self.bridge.adjust_waist(d_yaw=-waist_r * 1.4)
                label = "腰部右转"
            elif action_id == "waist_roll_left":
                warn = self.bridge.adjust_waist(d_roll=-waist_r)
                label = "腰部左侧倾"
            elif action_id == "waist_roll_right":
                warn = self.bridge.adjust_waist(d_roll=+waist_r)
                label = "腰部右侧倾"
            elif action_id == "waist_reset":
                warn = self.bridge.adjust_waist(reset=True)
                label = "腰部回正"

            # 3. Right Arm EEF (-> Jacobian IK + rt/arm_sdk)
            elif action_id == "right_forward":
                warn = self.bridge.move_arm_eef("right", +eef, 0.0, 0.0)
                label = f"右臂前伸 (+{int(eef*100)}cm)"
            elif action_id == "right_backward":
                warn = self.bridge.move_arm_eef("right", -eef, 0.0, 0.0)
                label = f"右臂收回 (-{int(eef*100)}cm)"
            elif action_id == "right_left":
                warn = self.bridge.move_arm_eef("right", 0.0, -eef, 0.0)
                label = f"右臂左移 (-{int(eef*100)}cm)"
            elif action_id == "right_right":
                warn = self.bridge.move_arm_eef("right", 0.0, +eef, 0.0)
                label = f"右臂右移 (+{int(eef*100)}cm)"
            elif action_id == "right_up":
                warn = self.bridge.move_arm_eef("right", 0.0, 0.0, +eef)
                label = f"右臂抬高 (+{int(eef*100)}cm)"
            elif action_id == "right_down":
                warn = self.bridge.move_arm_eef("right", 0.0, 0.0, -eef)
                label = f"右臂放低 (-{int(eef*100)}cm)"
            elif action_id == "right_roll_in":
                warn = self.bridge.move_arm_eef("right", 0.0, 0.0, 0.0, d_roll=-0.22)
                label = "右腕内旋"
            elif action_id == "right_roll_out":
                warn = self.bridge.move_arm_eef("right", 0.0, 0.0, 0.0, d_roll=+0.22)
                label = "右腕外旋"

            # 4. Left Arm EEF (-> Jacobian IK + rt/arm_sdk)
            elif action_id == "left_forward":
                warn = self.bridge.move_arm_eef("left", +eef, 0.0, 0.0)
                label = f"左臂前伸 (+{int(eef*100)}cm)"
            elif action_id == "left_backward":
                warn = self.bridge.move_arm_eef("left", -eef, 0.0, 0.0)
                label = f"左臂收回 (-{int(eef*100)}cm)"
            elif action_id == "left_left":
                warn = self.bridge.move_arm_eef("left", 0.0, -eef, 0.0)
                label = f"左臂左移 (-{int(eef*100)}cm)"
            elif action_id == "left_right":
                warn = self.bridge.move_arm_eef("left", 0.0, +eef, 0.0)
                label = f"左臂右移 (+{int(eef*100)}cm)"
            elif action_id == "left_up":
                warn = self.bridge.move_arm_eef("left", 0.0, 0.0, +eef)
                label = f"左臂抬高 (+{int(eef*100)}cm)"
            elif action_id == "left_down":
                warn = self.bridge.move_arm_eef("left", 0.0, 0.0, -eef)
                label = f"左臂放低 (-{int(eef*100)}cm)"
            elif action_id == "left_roll_in":
                warn = self.bridge.move_arm_eef("left", 0.0, 0.0, 0.0, d_roll=+0.22)
                label = "左腕内旋"
            elif action_id == "left_roll_out":
                warn = self.bridge.move_arm_eef("left", 0.0, 0.0, 0.0, d_roll=-0.22)
                label = "左腕外旋"

            # 5. Real Dexterous Hands (also gated by Anchor 1 TRACKING state)
            elif action_id == "right_open":
                self.bridge._check_ready()
                warn = self.hands.set_preset("right", "open")
                label = "右手张开"
            elif action_id == "right_half":
                self.bridge._check_ready()
                warn = self.hands.set_preset("right", "half")
                label = "右手预弯"
            elif action_id == "right_grasp":
                self.bridge._check_ready()
                warn = self.hands.set_preset("right", "grasp")
                label = "右手包握"
            elif action_id == "left_open":
                self.bridge._check_ready()
                warn = self.hands.set_preset("left", "open")
                label = "左手张开"
            elif action_id == "left_half":
                self.bridge._check_ready()
                warn = self.hands.set_preset("left", "half")
                label = "左手预弯"
            elif action_id == "left_grasp":
                self.bridge._check_ready()
                warn = self.hands.set_preset("left", "grasp")
                label = "左手包握"
            else:
                raise ValueError(f"Unknown action_id: {action_id}")

            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            self.action_count += 1
            self.last_action_label = label
            self.last_action_warning = warn
            after_tel = self.bridge.get_telemetry()
            hand_tel = self.hands.get_hand_telemetry()
            self.last_receipt = self._build_action_receipt(action_id, label, warn, before_tel, after_tel, hand_tel)
            self.history.append({
                "idx": self.action_count,
                "action_id": action_id,
                "label": label,
                "ms": elapsed_ms,
                "warn": warn,
            })
            if len(self.history) > 30:
                self.history = self.history[-30:]

            return self.get_status_dict()

    @staticmethod
    def _build_action_receipt(
        action_id: str,
        label: str,
        warn: str,
        before_tel: dict[str, Any],
        after_tel: dict[str, Any],
        hand_tel: dict[str, Any],
    ) -> dict[str, str]:
        """Build a concise VLM-readable execution receipt comparing command vs measured state."""
        if action_id in ("right_grasp", "left_grasp", "right_open", "left_open", "right_half", "left_half"):
            side = "right" if action_id.startswith("right_") else "left"
            side_cn = "右手" if side == "right" else "左手"
            ht = hand_tel.get(side, {})
            if warn:
                return {"level": "warn", "text": f"{label} · {warn}"}
            code = ht.get("status_code", "")
            if action_id.endswith("_grasp"):
                if code == "grasped":
                    return {"level": "ok", "text": f"{side_cn}稳固抓握 ({ht.get('contact_fingers', 0)}指受力)"}
                if code == "touch":
                    return {"level": "warn", "text": f"{side_cn}仅 1 指轻触，建议微调手部位置后重抓"}
                if code == "empty_grasp":
                    return {"level": "warn", "text": f"{side_cn}闭合完成但无触觉受力（疑似抓空）"}
                if code == "closing":
                    return {"level": "ok", "text": f"{side_cn}正在包握闭合（实时监测指尖触觉）"}
            return {"level": "ok", "text": f"{label}完成 · 状态: {ht.get('status_label', ht.get('preset', ''))}"}

        if action_id.startswith(("right_", "left_")):
            side = "right" if action_id.startswith("right_") else "left"
            b_rel = (before_tel.get("hand_rel_actual") or {}).get(side)
            a_rel = (after_tel.get("hand_rel_actual") or {}).get(side)
            edges = (after_tel.get("clamped_edges") or {}).get(side, [])
            edge_names = {
                "x_max": "前边界", "x_min": "近边界", "y_out": "外侧视野边界",
                "y_in": "内侧边界", "z_max": "上边界", "z_min": "下边界",
            }
            if b_rel and a_rel:
                dx = (a_rel[0] - b_rel[0]) * 100.0
                dy = (a_rel[1] - b_rel[1]) * 100.0
                dz = (a_rel[2] - b_rel[2]) * 100.0
                pos_str = f"现({a_rel[0]*100:.0f},{a_rel[1]*100:+.0f},{a_rel[2]*100:+.0f})cm"
                d_str = f"实测Δ({dx:+.1f},{dy:+.1f},{dz:+.1f})cm"
            else:
                pos_str, d_str = "", ""
            if warn or edges:
                hit = "、".join(edge_names.get(e, e) for e in edges) if edges else "视野边界"
                return {"level": "warn", "text": f"{label}已触及 D435i {hit} · {pos_str}".strip()}
            return {"level": "ok", "text": f"{label} → {d_str} · {pos_str}".strip()}

        if action_id in ("squat_down", "squat_up", "waist_down", "waist_up"):
            z_cm = after_tel.get("pelvis_z_cm", 79.0)
            if warn:
                return {"level": "warn", "text": f"{label}已到限位 · 当前骨盆 {z_cm:.1f}cm"}
            return {"level": "ok", "text": f"{label}完成 → 当前骨盆高度 {z_cm:.1f}cm"}

        if action_id.startswith("waist_"):
            wr = after_tel.get("waist_rpy_deg", [0.0, 0.0, 0.0])
            if warn:
                return {"level": "warn", "text": f"{label}已达腰部限位 · 俯仰{wr[1]:+.0f}° 转腰{wr[2]:+.0f}°"}
            return {"level": "ok", "text": f"{label} → 侧倾{wr[0]:+.0f}° 前倾{wr[1]:+.0f}° 转腰{wr[2]:+.0f}°"}

        if warn:
            return {"level": "warn", "text": f"{label} · {warn}"}
        return {"level": "ok", "text": f"{label}完成 · 机身倾角 {after_tel.get('tilt_deg', 0.0):.1f}°"}

    def get_status_dict(self) -> dict[str, Any]:
        with self._lock:
            tel = self.bridge.get_telemetry()
            cam = self.camera.status()
            hand_tel = self.hands.get_hand_telemetry()
            prof = STEP_SIZE_PROFILES[self.step_profile]
            return {
                "backend": "real",
                "scene_name": "real",
                "action_count": self.action_count,
                "sim_time_s": round(time.time() - self._start_ts, 2),
                "step_profile": self.step_profile,
                "step_cm": int(prof["eef_m"] * 100),
                "walk_cm": int(prof["walk_xy_m"] * 100),
                "squat_cm": int(prof["squat_m"] * 100),
                "pelvis_z_cm": tel["pelvis_z_cm"],
                "left_gripper": self.hands.left_preset,
                "right_gripper": self.hands.right_preset,
                "last_action": self.last_action_label,
                "warning": self.last_action_warning or cam.get("error", ""),
                "proprio": {
                    "skeleton": tel.get("skeleton"),
                    "imu_rpy_deg": tel.get("imu_rpy_deg", [0.0, 0.0, 0.0]),
                    "waist_rpy_deg": tel.get("waist_rpy_deg", [0.0, 0.0, 0.0]),
                    "tilt_deg": tel.get("tilt_deg", 0.0),
                    "pelvis_z_cm": tel["pelvis_z_cm"],
                    "hand_rel_actual": tel.get("hand_rel_actual"),
                    "hand_rel_target": tel.get("hand_rel_target"),
                    "clamped_edges": tel.get("clamped_edges", {"left": [], "right": []}),
                    "workspace_bounds": tel.get("workspace_bounds"),
                    "hands": hand_tel,
                    "last_receipt": self.last_receipt,
                },
                "hardware": {
                    **tel,
                    "hand_type": self.hands.hand_type,
                    "show_operator_bar": self.show_operator_bar,
                    "camera": cam,
                },
                "task": {
                    "scene": "real",
                    "success": False,
                    "robot_stable": tel["robot_stable"],
                    "wrapped": [],
                    "can_lifted": False,
                    "stage_text": (
                        "STOPPED · 已阻尼退出（请重启会话）" if tel.get("anchor_state") == "STOPPED"
                        else f"Anchor 1 [{tel.get('anchor_state', 'READY_FOR_STAND')}] · {tel['control_mode']} · {self.hands.hand_type} · D435i {cam['fps']}fps"
                    ),
                },
                "history": self.history[-8:],
            }

    def render_jpeg(self, view: str = "head", width: int = 640, height: int = 400, quality: int = 84) -> bytes:
        return self.camera.render_rgb_jpeg(width=width, height=height, quality=quality)

    def render_depth_jpeg(self, width: int = 640, height: int = 400, quality: int = 84) -> bytes:
        return self.camera.render_depth_jpeg(width=width, height=height, quality=quality)

    def render_pose_views_b64(self, force: bool = False) -> dict[str, str]:
        """Render live 3D MuJoCo G1 Front & Side views (must be called on SimWorker GL thread)."""
        if self.pose_renderer is None:
            return {}
        now = time.monotonic()
        if not force and self._pose_b64_cache and (now - self._pose_b64_ts) < 0.35:
            return dict(self._pose_b64_cache)
        with self._lock:
            q29, imu_q, est_z = self.bridge.get_pose_state_for_render()
            hand_tel = self.hands.get_hand_telemetry()
            l_cl = (hand_tel.get("left") or {}).get("finger_closure_5")
            r_cl = (hand_tel.get("right") or {}).get("finger_closure_5")
            self.pose_renderer.update_pose(
                q29,
                pelvis_quat_wxyz=imu_q,
                pelvis_z=est_z,
                left_closure_5=l_cl,
                right_closure_5=r_cl,
            )
            pair = self.pose_renderer.render_front_and_side(quality=84)
            if pair is None:
                return {}
            f_jpg, s_jpg = pair
            self._pose_b64_cache = {
                "pose_front": "data:image/jpeg;base64," + base64.b64encode(f_jpg).decode("ascii"),
                "pose_side": "data:image/jpeg;base64," + base64.b64encode(s_jpg).decode("ascii"),
            }
            self._pose_b64_ts = now
            return dict(self._pose_b64_cache)

    def close(self) -> None:
        if self.pose_renderer is not None:
            self.pose_renderer.close()
        try:
            self.hands.stop_and_release()
            self.hands.close()
        finally:
            try:
                self.bridge.close()
            finally:
                self.camera.close()
