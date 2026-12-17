"""Intel RealSense D435i RGB + Depth camera driver (official pyrealsense2 API).

Features:
  - Official rs.pipeline + rs.config streaming RGB (rgb8) and Depth (z16) without RGB-D alignment.
  - Reads hardware depth_scale from device.first_depth_sensor().get_depth_scale().
  - Raw unaligned metric depth: NO librealsense SDK post-processing filters and NO hole-filling/inpainting.
  - Pseudocolor visualization over [0.0, 2.0] m without cropping or policy normalization.
  - Background capture thread so Web HTTP requests always grab the latest frame with ~0 ms wait.
  - Built-in mock mode (--camera mock) for offline dry-run verification without physical USB camera.
"""
from __future__ import annotations

import io
import math
import threading
import time
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

try:
    import cv2  # type: ignore
except ImportError:
    cv2 = None

try:
    import pyrealsense2 as rs  # type: ignore
except ImportError:
    rs = None


def inpaint_depth_fullres(raw_depth_m: np.ndarray, radius: int = 3) -> np.ndarray:
    """Fill zero-depth holes at native resolution with OpenCV Navier-Stokes inpainting (r=3).

    Matches TrustLoco C++ DepthProcessor::inpaint_fullres:
      mask = (raw_depth_m == 0.0) -> uint16 quantization (0..10m -> 0..65535)
      -> cv2.inpaint(..., radius=3, cv2.INPAINT_NS) -> float32 meters.
    """
    if cv2 is None:
        raise RuntimeError(
            "未安装 opencv-python，无法执行原分辨率 OpenCV INPAINT_NS 补洞！请执行 `pip install opencv-python`。"
        )
    raw = np.asarray(raw_depth_m, dtype=np.float32)
    mask = cv2.compare(raw, 0.0, cv2.CMP_EQ)
    nz = int(cv2.countNonZero(mask))
    if nz == 0 or nz == mask.size:
        return raw.copy()

    scale = np.float32(65535.0) / np.float32(10.0)
    scaled = np.clip(raw * scale, 0.0, 65535.0)
    depth_u16 = cv2.addWeighted(scaled, 1.0, scaled, 0.0, 0.0, dtype=cv2.CV_16U)
    inpainted_u16 = cv2.inpaint(depth_u16, mask, int(radius), cv2.INPAINT_NS)
    inpainted_m = cv2.addWeighted(
        inpainted_u16,
        float(np.float32(1.0) / scale),
        inpainted_u16,
        0.0,
        0.0,
        dtype=cv2.CV_32F,
    )
    return inpainted_m


def colorize_depth_meters(
    depth_m: np.ndarray,
    d_min: float = 0.0,
    d_max: float = 2.0,
    legend_title: str = "D435i Depth (m): Near -> Far",
) -> Image.Image:
    """Colorize metric depth [H, W] float32 in meters into a crisp Turbo-like PIL Image with scale bar."""
    height, width = depth_m.shape[:2]
    valid = np.isfinite(depth_m) & (depth_m > 0.0)
    t = np.clip((depth_m - d_min) / max(1e-6, d_max - d_min), 0.0, 1.0)

    stops_x = np.array([0.0, 0.20, 0.42, 0.65, 0.85, 1.0], dtype=np.float32)
    stops_rgb = np.array(
        [
            [239, 68, 68],   # very near: red
            [250, 165, 38],  # near: orange-amber
            [250, 232, 72],  # mid-near: bright yellow
            [52, 211, 153],  # mid: emerald/teal
            [56, 130, 246],  # far: blue
            [30, 41, 82],    # far limit: deep navy
        ],
        dtype=np.float32,
    )

    rgb = np.zeros((height, width, 3), dtype=np.uint8)
    for ch in range(3):
        rgb[..., ch] = np.interp(t, stops_x, stops_rgb[:, ch]).astype(np.uint8)
    rgb[~valid] = np.array([15, 23, 42], dtype=np.uint8)

    im = Image.fromarray(rgb)
    draw = ImageDraw.Draw(im)
    bar_x0, bar_y0, bar_w, bar_h = 14, max(20, height - 30), min(210, width - 40), 10
    draw.rectangle([bar_x0 - 6, bar_y0 - 14, bar_x0 + bar_w + 18, bar_y0 + bar_h + 14], fill=(10, 15, 28))
    for i in range(bar_w):
        u = i / max(1, bar_w - 1)
        c = tuple(int(np.interp(u, stops_x, stops_rgb[:, ch])) for ch in range(3))
        draw.line([(bar_x0 + i, bar_y0), (bar_x0 + i, bar_y0 + bar_h)], fill=c)
    draw.text((bar_x0, bar_y0 - 12), legend_title, fill=(226, 232, 240))
    for frac in (0.0, 0.33, 0.67, 1.0):
        val = d_min + frac * (d_max - d_min)
        tx = bar_x0 + int(frac * (bar_w - 18))
        draw.text((tx, bar_y0 + bar_h + 2), f"{val:.2f}", fill=(148, 163, 184))
    return im


class D435iCamera:
    """Thread-safe Intel RealSense D435i RGB + raw unaligned metric depth streamer (no hole-filling)."""

    def __init__(
        self,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        serial: str = "",
        mock: bool = False,
        depth_min_m: float = 0.0,
        depth_max_m: float = 2.0,
        inpaint_radius: int = 0,
    ) -> None:
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self.serial = serial.strip()
        self.mock = bool(mock)
        self.depth_min_m = float(depth_min_m)
        self.depth_max_m = float(depth_max_m)
        self.inpaint_radius = int(inpaint_radius)

        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

        self._pipeline: Any = None
        self._depth_scale: float = 0.001
        self._color_res: tuple[int, int, int] = (self.width, self.height, self.fps)
        self._depth_res: tuple[int, int, int] = (self.width, self.height, self.fps)
        self._rgb_fov_deg: tuple[float, float] = (70.4, 43.2)

        self._latest_rgb: np.ndarray | None = None
        self._latest_depth_m: np.ndarray | None = None
        self._frame_count: int = 0
        self._last_frame_ts: float = 0.0
        self._measured_fps: float = 0.0
        self._camera_model: str = "Mock RealSense" if self.mock else "Intel D455 / D435i"
        self._rotate_180: bool = False
        self._device_name: str = "Mock D435i (Offline Dry-Run)" if self.mock else "Intel RealSense"
        self._error: str = ""

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        if not self.mock:
            self._init_realsense()
        else:
            self._generate_mock_frame()
        self._thread = threading.Thread(target=self._capture_loop, name="d435i-capture", daemon=True)
        self._thread.start()

    def _init_realsense(self) -> None:
        if rs is None:
            raise RuntimeError(
                "未安装 pyrealsense2！请执行 `pip install pyrealsense2`，"
                "或使用 `--camera mock` 进行离线联调测试。"
            )

        # Auto-select Intel RealSense D455 over D435i when multiple RealSense cameras are connected
        selected_serial = self.serial
        is_d455 = False
        try:
            ctx = rs.context()
            devs = list(ctx.query_devices())
            if selected_serial:
                for d in devs:
                    if d.get_info(rs.camera_info.serial_number) == selected_serial:
                        is_d455 = "455" in d.get_info(rs.camera_info.name)
                        break
            else:
                for d in devs:
                    if "455" in d.get_info(rs.camera_info.name):
                        selected_serial = d.get_info(rs.camera_info.serial_number)
                        is_d455 = True
                        break
                if not selected_serial and devs:
                    selected_serial = devs[0].get_info(rs.camera_info.serial_number)
                    is_d455 = "455" in devs[0].get_info(rs.camera_info.name)
        except Exception:
            pass

        if is_d455:
            # D455 on USB 2.1 (~35 MB/s ceiling): 640x480@15 RGB + 640x480@15 Depth uses ~22 MB/s,
            # giving rock-solid zero-stall streaming, 3x sharper RGB (79.5°x64.0°), exact 4:3 match
            # with Depth (78.4°x62.9°), and 1:1 match with the 15 fps web MJPEG stream.
            profile_candidates = [
                ((640, 480, 15), (640, 480, 15)),
                ((424, 240, 30), (640, 360, 30)),
                ((424, 240, 15), (480, 270, 15)),
                ((self.width, self.height, self.fps), (self.width, self.height, self.fps)),
            ]
        else:
            # D435i: 70.0° full wide-angle RGB at 30fps + full-VFoV unaligned Depth (640x480@30)
            profile_candidates = [
                ((424, 240, 30), (640, 480, 30)),
                ((424, 240, 30), (640, 480, 15)),
                ((1280, 720, 15), (640, 480, 15)),
                ((1280, 720, 10), (640, 480, 15)),
                ((self.width, self.height, self.fps), (self.width, self.height, self.fps)),
            ]
        pipeline = None
        profile = None
        last_err: Exception | None = None
        for (cw, ch, cfps), (dw, dh, dfps) in profile_candidates:
            p_try = rs.pipeline()
            cfg_try = rs.config()
            if selected_serial:
                cfg_try.enable_device(selected_serial)
            cfg_try.enable_stream(rs.stream.depth, dw, dh, rs.format.z16, dfps)
            cfg_try.enable_stream(rs.stream.color, cw, ch, rs.format.rgb8, cfps)
            try:
                prof_try = p_try.start(cfg_try)
                pipeline = p_try
                profile = prof_try
                self._color_res = (cw, ch, cfps)
                self._depth_res = (dw, dh, dfps)
                break
            except Exception as exc:
                last_err = exc
                try:
                    p_try.stop()
                except Exception:
                    pass
        if pipeline is None or profile is None:
            raise RuntimeError(f"无法启动 RealSense 视频流: {last_err}")

        try:
            c_intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
            hfov = 2.0 * math.degrees(math.atan2(c_intr.width * 0.5, c_intr.fx))
            vfov = 2.0 * math.degrees(math.atan2(c_intr.height * 0.5, c_intr.fy))
            self._rgb_fov_deg = (round(hfov, 1), round(vfov, 1))
        except Exception:
            pass

        device = profile.get_device()
        try:
            name = device.get_info(rs.camera_info.name)
            sn = device.get_info(rs.camera_info.serial_number)
            is_d455 = "455" in name
            self._rotate_180 = is_d455  # D455 is physically mounted inverted (180°) on G1 head
            self._camera_model = "Intel D455" if is_d455 else "Intel D435i"
            self._device_name = (
                f"{name} (S/N: {sn}) {self._color_res[0]}x{self._color_res[1]}@{self._color_res[2]} "
                f"FoV {self._rgb_fov_deg[0]}°x{self._rgb_fov_deg[1]}°"
                + (" [180°正像]" if self._rotate_180 else "")
            )
        except Exception:
            self._rotate_180 = is_d455
            self._camera_model = "Intel D455" if is_d455 else "Intel D435i"
            self._device_name = self._camera_model

        depth_sensor = device.first_depth_sensor()
        self._depth_scale = float(depth_sensor.get_depth_scale())

        # Hardware ISP brightness boost on RGB sensor (gentle on D455, stronger on D435i)
        try:
            for sensor in device.query_sensors():
                if "RGB" in sensor.get_info(rs.camera_info.name):
                    if sensor.supports(rs.option.enable_auto_exposure):
                        sensor.set_option(rs.option.enable_auto_exposure, 1.0)
                    if sensor.supports(rs.option.enable_auto_white_balance):
                        sensor.set_option(rs.option.enable_auto_white_balance, 1.0)
                    if sensor.supports(rs.option.backlight_compensation):
                        sensor.set_option(rs.option.backlight_compensation, 1.0)
                    if sensor.supports(rs.option.brightness):
                        sensor.set_option(rs.option.brightness, 8.0 if is_d455 else 22.0)
                    if sensor.supports(rs.option.gamma):
                        sensor.set_option(rs.option.gamma, 300.0 if is_d455 else 340.0)
                    break
        except Exception:
            pass

        self._pipeline = pipeline

        # Warm up first valid frameset (skip dark auto-exposure settle frames)
        for _ in range(20):
            frames = self._pipeline.wait_for_frames(timeout_ms=3000)
            c = frames.get_color_frame()
            d = frames.get_depth_frame()
            if c and d:
                self._store_frames(c, d)

    def _store_frames(self, color_frame: Any, depth_frame: Any) -> None:
        rgb = np.asanyarray(color_frame.get_data())
        depth_raw = np.asanyarray(depth_frame.get_data())
        if self._rotate_180:
            rgb = rgb[::-1, ::-1].copy()
            depth_raw = depth_raw[::-1, ::-1]
        else:
            rgb = rgb.copy()
        depth_m = depth_raw.astype(np.float32) * self._depth_scale
        now = time.time()
        with self._lock:
            if self._last_frame_ts > 0.0:
                dt = max(1e-3, now - self._last_frame_ts)
                inst_fps = 1.0 / dt
                self._measured_fps = 0.85 * self._measured_fps + 0.15 * inst_fps if self._measured_fps > 0 else inst_fps
            self._latest_rgb = rgb
            self._latest_depth_m = depth_m
            self._frame_count += 1
            self._last_frame_ts = now
            self._error = ""

    def _generate_mock_frame(self) -> None:
        """Synthesize a clean tabletop-like RGB + metric depth frame for offline dry-run verification."""
        h, w = self.height, self.width
        t = time.time()
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        # Synthetic tabletop gradient depth: near bottom (~0.45m) to far top (~1.05m)
        depth_m = 1.05 - 0.60 * (yy / max(1, h - 1))
        # Synthetic red can cylinder silhouette at center-right
        cx = int(w * 0.56 + 12.0 * math.sin(t * 0.8))
        cy = int(h * 0.58)
        can_mask = ((xx - cx) ** 2 / (32.0 ** 2) + (yy - cy) ** 2 / (52.0 ** 2)) <= 1.0
        depth_m[can_mask] = 0.52

        rgb = np.zeros((h, w, 3), dtype=np.uint8)
        rgb[..., 0] = np.clip(145 - 35 * (yy / h), 0, 255).astype(np.uint8)
        rgb[..., 1] = np.clip(132 - 30 * (yy / h), 0, 255).astype(np.uint8)
        rgb[..., 2] = np.clip(88 - 25 * (yy / h), 0, 255).astype(np.uint8)
        rgb[: int(h * 0.24), :, :] = (32, 41, 58)
        depth_m[: int(h * 0.24), :] = 1.60
        rgb[can_mask] = (210, 42, 52)

        im = Image.fromarray(rgb)
        draw = ImageDraw.Draw(im)
        draw.rectangle([12, 12, 370, 56], fill=(15, 23, 42))
        draw.text((20, 20), "MOCK D435i STREAM (OFFLINE DRY-RUN)", fill=(56, 189, 248))
        draw.text((20, 38), f"Frame #{self._frame_count + 1} | Connect RealSense D435i USB3 for live feed", fill=(203, 213, 225))
        rgb = np.asarray(im)

        now = time.time()
        with self._lock:
            self._latest_rgb = rgb
            self._latest_depth_m = depth_m
            self._frame_count += 1
            self._last_frame_ts = now
            self._measured_fps = 15.0
            self._error = ""

    def _capture_loop(self) -> None:
        consecutive_errors = 0
        while not self._stop.is_set():
            if self.mock:
                self._generate_mock_frame()
                self._stop.wait(1.0 / 15.0)
                continue
            try:
                frames = self._pipeline.wait_for_frames(timeout_ms=1500)
                c = frames.get_color_frame()
                d = frames.get_depth_frame()
                if c and d:
                    self._store_frames(c, d)
                    consecutive_errors = 0
            except Exception as exc:
                consecutive_errors += 1
                with self._lock:
                    self._error = f"{self._camera_model} 采图异常: {exc}"
                if consecutive_errors >= 3:
                    # Auto-recover stalled RealSense USB pipeline
                    try:
                        if self._pipeline is not None:
                            self._pipeline.stop()
                            self._pipeline = None
                        self._stop.wait(0.4)
                        if not self._stop.is_set():
                            self._init_realsense()
                            consecutive_errors = 0
                    except Exception:
                        self._stop.wait(1.0)
                else:
                    self._stop.wait(0.2)

    def get_latest_frames(self) -> tuple[np.ndarray, np.ndarray]:
        with self._lock:
            if self._latest_rgb is None or self._latest_depth_m is None:
                blank_rgb = np.zeros((self.height, self.width, 3), dtype=np.uint8)
                blank_d = np.zeros((self.height, self.width), dtype=np.float32)
                return blank_rgb, blank_d
            return self._latest_rgb.copy(), self._latest_depth_m.copy()

    def render_rgb_jpeg(self, width: int = 640, height: int = 400, quality: int = 84) -> bytes:
        rgb, _ = self.get_latest_frames()
        im = Image.fromarray(rgb)
        # Preserve native wide-angle aspect ratio (never crop or stretch out the hands!)
        target_w = int(width)
        if im.width > target_w:
            target_h = max(1, int(round(im.height * (target_w / im.width))))
            im = im.resize((target_w, target_h), Image.Resampling.BILINEAR)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=quality)
        return buf.getvalue()

    def render_depth_jpeg(self, width: int = 640, height: int = 400, quality: int = 84) -> bytes:
        _, depth_m = self.get_latest_frames()
        short_name = "D455" if "455" in self._camera_model else "D435i"
        im = colorize_depth_meters(
            depth_m,
            d_min=self.depth_min_m,
            d_max=self.depth_max_m,
            legend_title=f"{short_name} Depth (m): Near -> Far",
        )
        target_w = int(width)
        if im.width > target_w:
            target_h = max(1, int(round(im.height * (target_w / im.width))))
            im = im.resize((target_w, target_h), Image.Resampling.BILINEAR)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=quality)
        return buf.getvalue()

    def status(self) -> dict[str, Any]:
        with self._lock:
            age_ms = round((time.time() - self._last_frame_ts) * 1000.0, 1) if self._last_frame_ts > 0 else -1.0
            return {
                "model": self._camera_model,
                "device": self._device_name,
                "mock": self.mock,
                "fps": round(self._measured_fps, 1),
                "frames": self._frame_count,
                "age_ms": age_ms,
                "depth_scale": self._depth_scale,
                "aligned": False,
                "sdk_filters": False,
                "inpaint": "Raw Depth (无补洞)",
                "depth_range_m": [self.depth_min_m, self.depth_max_m],
                "rgb_res": list(self._color_res),
                "depth_res": list(self._depth_res),
                "rgb_fov_deg": list(self._rgb_fov_deg),
                "error": self._error,
            }

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._pipeline is not None:
            try:
                self._pipeline.stop()
            except Exception:
                pass
            self._pipeline = None
