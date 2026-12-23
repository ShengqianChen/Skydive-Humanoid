"""Unified cross-simulator action space, step gears, hand presets, prompt builder, and payload validation.

Shared verbatim by BOTH:
  - MuJoCo 3.5 Unitree H2 + Dual Sharpa environment (port 8765)
  - NVIDIA Isaac Lab 2.3 RTX Unitree H2 + Dual Sharpa environment (port 8766)

Guarantees that the exact same Skydive policy / key sequence has identical semantics across both engines.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import numpy as np

ACTION_SPEC_VERSION = "v2-unified"

ControlMode = Literal["left", "right", "both"]
CONTROL_MODES: tuple[ControlMode, ...] = ("left", "right", "both")

CONTROL_MODE_LABELS: dict[ControlMode, str] = {
    "left": "左臂 + 左手 (L)",
    "right": "右臂 + 右手 (R)",
    "both": "双臂同步协同 (L+R)",
}


@dataclass(frozen=True)
class UnifiedGear:
    key: str            # "1" | "2" | "3"
    code: str           # "fine" | "std" | "fast"
    label: str
    pos_mm: float
    rot_deg: float
    curl_step: float
    trim_rad: float

    @property
    def pos_m(self) -> float:
        return self.pos_mm / 1000.0


# Identical precision gears on BOTH MuJoCo (8765) and Isaac Lab (8766)
UNIFIED_GEARS: dict[str, UnifiedGear] = {
    "1": UnifiedGear(key="1", code="fine", label="精细", pos_mm=10.0, rot_deg=5.0, curl_step=0.08, trim_rad=0.08),
    "2": UnifiedGear(key="2", code="std", label="标准", pos_mm=25.0, rot_deg=12.0, curl_step=0.18, trim_rad=0.16),
    "3": UnifiedGear(key="3", code="fast", label="快速", pos_mm=60.0, rot_deg=26.0, curl_step=0.35, trim_rad=0.28),
}

GEAR_BY_CODE: dict[str, UnifiedGear] = {g.code: g for g in UNIFIED_GEARS.values()}

# Identical 5 dexterous hand presets & key bindings across BOTH MuJoCo and Isaac Lab
UNIFIED_PRESET_KEYS: dict[str, str] = {
    "y": "open",
    "7": "pinch",
    "8": "power",
    "9": "hook",
    "0": "poke",
}

UNIFIED_PRESET_LABELS: dict[str, str] = {
    "open": "全张开",
    "pinch": "二指捏",
    "power": "五指握",
    "hook": "勾握",
    "poke": "食指按压",
}

# Backward-compatible preset alias (old MuJoCo API callers passing "tripod")
PRESET_ALIASES: dict[str, str] = {
    "tripod": "pinch",
}

# Unified 3D translation & fingertip-centered rotation key specs shared by MuJoCo & Isaac Lab
TRANSLATION_KEY_SPECS: dict[str, tuple[tuple[float, float, float], str]] = {
    "w": ((+1.0, 0.0, 0.0), "前移 +X"),
    "s": ((-1.0, 0.0, 0.0), "后退 -X"),
    "a": ((0.0, +1.0, 0.0), "左移 +Y"),
    "d": ((0.0, -1.0, 0.0), "右移 -Y"),
    "e": ((0.0, 0.0, +1.0), "上升 +Z"),
    "q": ((0.0, 0.0, -1.0), "下降 -Z"),
}

ROTATION_KEY_SPECS: dict[str, tuple[tuple[float, float, float], str]] = {
    "i": ((0.0, -1.0, 0.0), "抬头 Pitch-"),
    "k": ((0.0, +1.0, 0.0), "低头 Pitch+"),
    "j": ((0.0, 0.0, +1.0), "左偏 Yaw+"),
    "l": ((0.0, 0.0, -1.0), "右偏 Yaw-"),
    "u": ((+1.0, 0.0, 0.0), "左滚 Roll+"),
    "o": ((-1.0, 0.0, 0.0), "右滚 Roll-"),
}

# Shared canonical action aliases across BOTH MuJoCo (:8765) and Isaac Lab (:8766)
GRASP_ACTION_ALIASES: frozenset[str] = frozenset({"space", "smart_grasp", "grasp", "graspqp_grasp"})
RELEASE_ACTION_ALIASES: frozenset[str] = frozenset({"c", "release", "soft_place", "place"})
HOLD_ACTION_ALIASES: frozenset[str] = frozenset({"esc", "escape", "hold"})
UNDO_ACTION_ALIASES: frozenset[str] = frozenset({"p", "undo"})
UPRIGHT_ACTION_ALIASES: frozenset[str] = frozenset({"v", "align_upright", "upright"})
BIMANUAL_NARROW_ALIASES: frozenset[str] = frozenset({"n", "bimanual_narrow", "narrow"})
BIMANUAL_WIDEN_ALIASES: frozenset[str] = frozenset({"m", "bimanual_widen", "widen"})

# Shared ergonomic workspace bounds over the Unitree H2 workbench (overlapping cleanly in center y in [-0.15, +0.15])
UNIFIED_WORKSPACE_BOUNDS: dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]] = {
    "left": ((0.21, -0.15, 0.018), (0.62, +0.38, 0.420)),
    "right": ((0.21, -0.38, 0.018), (0.62, +0.16, 0.420)),
}


def build_skydive_prompt(
    *,
    engine_label: str,
    peer_engine_hint: str,
    task_title: str,
    task_goal: str,
    extra_cerebellum_keys: str = "",
) -> str:
    """Build the unified Skydive system prompt shared by MuJoCo and Isaac Lab."""
    extra_suffix = f" · {extra_cerebellum_keys}" if extra_cerebellum_keys else ""
    return (
        f"你正在通过 3 路机载 RGB-D 传感器（1 路头部第一人称 Ego 视角 + 左右 2 路腕部视角，均配像素级对齐深度图）"
        f"操控 {engine_label} 中的宇树 **Unitree H2 双臂人形机器人 (2×7-DoF 机械臂) + 左右双 Sharpa Wave 22-DoF 灵巧手**"
        f"（共 58 活动自由度 · 统一动作规范 {ACTION_SPEC_VERSION}）。\n"
        f"当前任务：{task_title}\n"
        f"任务目标：{task_goal}\n\n"
        f"【机载 RGB-D 视角说明】\n"
        f"- 第 1 行：Ego 头部第一人称 RGB | 对齐深度图（25–135cm，近红远蓝，方向天然对齐 W前/S后/A左/D右）\n"
        f"- 第 2 行：左腕下掌心 RGB | 对齐深度图（4–65cm，近红远蓝，观察左手掌心与物体接触）\n"
        f"- 第 3 行：右腕下掌心 RGB | 对齐深度图（4–65cm，近红远蓝，观察右手掌心与物体接触）\n\n"
        f"【核心架构与抓取要点】\n"
        f"- 双臂 14-DoF 全部由你（Skydive）通过 14-DoF 防自碰 QP-IK 操控（自动拦截双臂互碰与臂-躯干碰撞）；\n"
        f"- 左右双 22-DoF 灵巧手均挂载 **RGB-D 开源 leggedrobotics/graspqp** 纯手部小脑"
        f"（按 Space 时固定当前手腕，由 3 路机载深度图重建局部几何并求解 22 轴力封闭抓取，经真实触觉接触验证）；\n"
        f"- **抓取对准要点：抓取时使得被抓取物体在掌心方便抓取**（先结合腕下掌心视角与深度图，将目标物体居中对齐到掌心正下方合适高度，再按 Space 触发固定手腕 GraspQP 力封闭抓取）。\n\n"
        f"【统一跨仿真器键位（与 {peer_engine_hint} 完全一致）】\n"
        f"- 控制臂切换：`[` 左臂 L · `]` 右臂 R · `\\` 双臂同步协同 (L+R)（切单臂时另一只手保持原有持握防滑！）\n"
        f"- 步长档位：1 精细(10mm/5°) · 2 标准(25mm/12°) · 3 快速(60mm/26°) · Tab 切换 World/Tool\n"
        f"- 平移与双臂协同：W 前(+X) / S 后(-X) / A 左(+Y) / D 右(-Y) / E 上(+Z) / Q 下(-Z) · N 双臂靠拢 / M 双臂分开\n"
        f"- 绕指尖转腕：I/K 抬头低头 · J/L 左偏右偏 · U/O 滚转\n"
        f"- 统一五指手型：Y 全张开 · 7 二指捏 · 8 五指握 · 9 勾握 · 0 食指按压 · Z 松 / X 紧\n"
        f"- GraspQP 手部小脑：Space 力封闭抓稳 · C 原地柔顺放手{extra_suffix} · P 撤销 · Esc 保持 · Shift+R 重置"
    )


def resolve_preset_name(raw: str) -> str | None:
    key = raw.strip().lower()
    if key in UNIFIED_PRESET_KEYS:
        return UNIFIED_PRESET_KEYS[key]
    if key in PRESET_ALIASES:
        return PRESET_ALIASES[key]
    if key in UNIFIED_PRESET_LABELS:
        return key
    return None


def validate_seed(seed: Any) -> tuple[int, np.random.Generator]:
    """Strictly validate a non-negative integer seed and build its RNG before any state mutation."""
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValueError(f"seed 必须为非负整数（收到 {seed!r}）")
    s = int(seed)
    if s < 0:
        raise ValueError(f"seed 必须为非负整数（收到 {s}）")
    return s, np.random.default_rng(s)


def parse_vec3_finite(
    raw: Any,
    field: str,
    default: tuple[float, float, float] = (0.0, 0.0, 0.0),
    max_abs: float | None = None,
) -> np.ndarray:
    """Strictly parse a 3D numeric vector, rejecting None/bool/string/wrong-len/NaN/Inf."""
    if raw is None:
        return np.array(default, dtype=np.float64)
    if isinstance(raw, (str, bytes, dict)) or not hasattr(raw, "__len__"):
        raise ValueError(f"{field} 必须是长度为 3 的数值数组")
    items = list(raw)
    if len(items) != 3:
        raise ValueError(f"{field} 长度必须为 3（收到 {len(items)}）")
    vals: list[float] = []
    for idx, item in enumerate(items):
        if item is None or isinstance(item, bool) or not isinstance(item, (int, float, np.number)):
            raise ValueError(f"{field}[{idx}] 必须为有限数值（收到 {item!r}）")
        fv = float(item)
        if not np.isfinite(fv):
            raise ValueError(f"{field}[{idx}] 不能为 NaN 或 Inf")
        if max_abs is not None and abs(fv) > max_abs:
            raise ValueError(f"{field}[{idx}] 超出允许范围 ±{max_abs}")
        vals.append(fv)
    return np.array(vals, dtype=np.float64)


def parse_bimanual_delta_payload(
    payload: dict[str, Any] | None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Validate and parse `bimanual_delta` payload for both MuJoCo and Isaac Lab."""
    if payload is None:
        payload = {}
    if not isinstance(payload, dict):
        raise ValueError("bimanual_delta payload 必须是 JSON 对象")
    pos_deltas: dict[str, np.ndarray] = {}
    rot_deltas_deg: dict[str, np.ndarray] = {}
    for side in ("left", "right"):
        if side in payload and payload[side] is None:
            raise ValueError(f"{side} 不能为 null")
        if f"{side}_rot_deg" in payload and payload[f"{side}_rot_deg"] is None:
            raise ValueError(f"{side}_rot_deg 不能为 null")
        pos_deltas[side] = parse_vec3_finite(payload.get(side), field=side, max_abs=0.50)
        rot_deltas_deg[side] = parse_vec3_finite(payload.get(f"{side}_rot_deg"), field=f"{side}_rot_deg", max_abs=180.0)
    return pos_deltas, rot_deltas_deg


def atomic_write_json(path: Path, data: Any) -> None:
    """Atomically write UTF-8 JSON via a sibling temporary file + os.replace()."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp_path, path)


class GraderTraceWriter:
    """Server-only atomic benchmark trace writer with unique per-episode filenames.

    Guarantees that re-running the same seed in a new episode never overwrites an earlier log,
    and writes atomically via temp-file rename so interrupted runs never leave truncated JSON.
    """

    def __init__(self, log_dir: str | Path | None, prefix: str = "grader") -> None:
        self.log_dir = Path(log_dir) if log_dir else None
        self.prefix = prefix
        self._run_stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self._episode_idx = 0
        self._current_path: Path | None = None
        if self.log_dir is not None:
            self.log_dir.mkdir(parents=True, exist_ok=True)

    @property
    def current_path(self) -> Path | None:
        return self._current_path

    def start_episode(self, task_or_mode: str, seed: int) -> Path | None:
        if self.log_dir is None:
            return None
        self._episode_idx += 1
        safe_tag = "".join(ch if (ch.isalnum() or ch in ("-", "_")) else "_" for ch in str(task_or_mode))
        self._current_path = self.log_dir / (
            f"{self.prefix}_{self._run_stamp}_ep{self._episode_idx:03d}_{safe_tag}_seed{int(seed)}.json"
        )
        return self._current_path

    def write(self, gt_trace: dict[str, Any], *, new_episode: bool = False) -> Path | None:
        if self.log_dir is None:
            return None
        tag = str(gt_trace.get("mode_id") or gt_trace.get("task_id") or "episode")
        seed = int(gt_trace.get("seed", 0))
        if new_episode or self._current_path is None:
            self.start_episode(tag, seed)
        assert self._current_path is not None
        atomic_write_json(self._current_path, gt_trace)
        return self._current_path
