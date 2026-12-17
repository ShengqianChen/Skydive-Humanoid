"""Unified HTTP server for Skydive Unitree G1 Web Control Panel (Simulation & Real Robot).

Backends:
  --backend sim  (default): MuJoCo Real2Sim + ArchonRobotics Anchor 1 + ThirdViewRecorder.
  --backend real          : Real Intel RealSense D435i (RGB + Depth, OpenCV INPAINT_NS) +
                            Real Unitree G1 via unitree_sdk2py (sdk_high or anchor1_low) +
                            Real Dexterous Hand (dex3 / brainco / inspire / mock).

Examples:
  # 1. Original simulation mode (preserves all Skydive_G1_Web sim features)
  python server.py --backend sim --scene drawer

  # 2. Real Unitree G1 + D435i (recommended safe high-level LocoClient + rt/arm_sdk + Dex3-1)
  python server.py --backend real --iface eth0 --control-mode sdk_high --hand-type dex3 --camera real

  # 3. Real Unitree G1 + D435i (Anchor 1 whole-body ONNX direct drive -> rt/lowcmd)
  python server.py --backend real --iface eth0 --control-mode anchor1_low --hand-type brainco --camera real

  # 4. Offline dry-run verification without physical G1 or D435i connected
  python server.py --backend real --dry-run --camera mock --hand-type mock
"""
from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import os
import queue
import re
import secrets
import shutil
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse

from robot_controller import G1AbstractRobotController
from third_view import DIRECTORY, ThirdViewRecorder

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
OPERATOR_TOKEN_FILE = BASE_DIR / ".operator_token"
OPERATOR_ONLY_ACTIONS = frozenset({"estop", "anchor_stop", "anchor_prepare", "anchor_start", "anchor_pause"})


class SimWorker:
    """Dedicated single-thread executor owning MuJoCo/OpenGL (sim) or real hardware controller."""

    def __init__(self, backend: str = "sim", **kwargs: Any) -> None:
        self.backend = backend
        self.kwargs = kwargs
        self._tasks: queue.Queue[tuple[Callable[[Any], Any], queue.Queue]] = queue.Queue()
        self._ready = threading.Event()
        self._init_error: Exception | None = None
        self._stop = False
        self._controller_ref: Any = None  # direct ref for out-of-band E-STOP
        self._thread = threading.Thread(target=self._run, name=f"g1-{backend}-worker", daemon=True)
        self._thread.start()
        self._ready.wait()
        if self._init_error is not None:
            raise self._init_error

    def _run(self) -> None:
        ctrl: Any = None
        try:
            if self.backend == "real":
                from real_controller import RealG1RobotController

                ctrl = RealG1RobotController(
                    network_interface=self.kwargs.get("iface", "eth0"),
                    domain_id=int(self.kwargs.get("domain_id", 0)),
                    control_mode=self.kwargs.get("control_mode", "anchor1_zmq"),
                    hand_type=self.kwargs.get("hand_type", "dex3"),
                    camera_mode=self.kwargs.get("camera_mode", "real"),
                    camera_serial=self.kwargs.get("camera_serial", ""),
                    dry_run=bool(self.kwargs.get("dry_run", False)),
                    anchor_control_endpoint=self.kwargs.get("anchor_control_endpoint", "tcp://127.0.0.1:5559"),
                    anchor_pose_port=int(self.kwargs.get("anchor_pose_port", 5556)),
                    show_operator_bar=bool(self.kwargs.get("show_operator_bar", False)),
                )
                ctrl.recorder = None
            else:
                ctrl = G1AbstractRobotController(
                    reference_frame=self.kwargs.get("reference_frame", "global"),
                    scene_name=self.kwargs.get("scene_name", "drawer"),
                )
                ctrl.recorder = ThirdViewRecorder()
                # Warm up OpenGL renderer on this dedicated thread
                _ = ctrl.render_jpeg("head", 640, 400, 82)
                _ = ctrl.render_depth_jpeg(640, 400, 84)
            self._controller_ref = ctrl
        except Exception as exc:
            self._init_error = exc
            self._ready.set()
            return

        self._ready.set()
        try:
            while not self._stop:
                try:
                    fn, resp_q = self._tasks.get(timeout=0.2)
                except queue.Empty:
                    continue
                try:
                    res = fn(ctrl)
                    resp_q.put((True, res))
                except Exception as exc:
                    resp_q.put((False, exc))
        finally:
            if ctrl is not None:
                if getattr(ctrl, "recorder", None) is not None:
                    ctrl.recorder.finish()
                ctrl.close()

    def trigger_immediate_estop(self) -> None:
        """Out-of-band immediate hardware E-STOP that bypasses any queued action."""
        ctrl = self._controller_ref
        if ctrl is not None and self.backend == "real":
            try:
                ctrl.bridge.emergency_stop()
                ctrl.hands.stop_and_release()
            except Exception:
                pass

    def call(self, fn: Callable[[Any], Any]) -> Any:
        resp_q: queue.Queue = queue.Queue(maxsize=1)
        self._tasks.put((fn, resp_q))
        ok, payload = resp_q.get()
        if not ok:
            raise payload
        return payload

    def stop(self) -> None:
        self._stop = True
        self._thread.join(timeout=5.0)


def build_snapshot_payload(controller: Any, include_images: bool = True) -> dict[str, Any]:
    status = controller.get_status_dict()
    if "backend" not in status:
        status["backend"] = "sim"
    rec = getattr(controller, "recorder", None)
    status["recording"] = rec.status() if rec is not None else None
    images: dict[str, str] = {}
    if include_images:
        head_jpg = controller.render_jpeg("head", 640, 400, 82)
        depth_jpg = controller.render_depth_jpeg(640, 400, 84)
        images["head"] = "data:image/jpeg;base64," + base64.b64encode(head_jpg).decode("ascii")
        images["depth"] = "data:image/jpeg;base64," + base64.b64encode(depth_jpg).decode("ascii")
    render_pose_fn = getattr(controller, "render_pose_views_b64", None)
    if callable(render_pose_fn):
        try:
            images.update(render_pose_fn(force=include_images))
        except Exception:
            pass
    if images:
        status["images"] = images
    return status


def perform(controller: Any, action_id: str) -> dict[str, Any]:
    recorder = getattr(controller, "recorder", None)
    if recorder is not None:
        if action_id == "video_stop":
            recorder.finish()
            return build_snapshot_payload(controller)
        if action_id == "video_start":
            if recorder.error:
                recorder.finish()
            recorder.start()
            return build_snapshot_payload(controller)
        if action_id in ("reset", "scene_drawer", "scene_plate"):
            recorder.finish(keep_active=True)
            controller.execute_action(action_id)
            return build_snapshot_payload(controller)

        controller.on_control_step = recorder.sample
        try:
            controller.execute_action(action_id)
        finally:
            controller.on_control_step = None
        return build_snapshot_payload(controller)

    # Real robot mode (no MuJoCo third-view recorder)
    if action_id in ("video_start", "video_stop"):
        return build_snapshot_payload(controller)
    controller.execute_action(action_id)
    return build_snapshot_payload(controller)


class RobotWebHandler(BaseHTTPRequestHandler):
    worker: SimWorker  # injected on class
    operator_token: str = ""
    allow_web_operator_actions: bool = False

    def _is_valid_operator(self) -> bool:
        tok = self.headers.get("X-Operator-Token", "").strip()
        return bool(self.operator_token) and secrets.compare_digest(tok, self.operator_token)

    def log_message(self, fmt: str, *args: Any) -> None:
        # Quiet high-frequency live camera frame polling logs
        msg = fmt % args
        if "/api/frames" in msg:
            return
        print(f"[WEB] {self.address_string()} {msg}", flush=True)

    def _send_json(self, payload: dict[str, Any], code: int = HTTPStatus.OK) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _send_bytes(self, data: bytes, content_type: str, code: int = HTTPStatus.OK) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _stream_camera(self, view: str) -> None:
        controller = self.worker._controller_ref
        if controller is None or self.worker.backend != "real":
            self._send_json({"error": "Live camera stream is available in real mode."},
                            HTTPStatus.SERVICE_UNAVAILABLE)
            return

        boundary = b"--frame\r\n"
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
        self.send_header("Pragma", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()

        frame_period = 1.0 / 15.0
        try:
            while True:
                started = time.monotonic()
                if view == "head":
                    jpg = controller.render_jpeg("head", 640, 400, 72)
                else:
                    jpg = controller.render_depth_jpeg(640, 400, 72)
                self.wfile.write(
                    boundary
                    + b"Content-Type: image/jpeg\r\n"
                    + f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii")
                    + jpg
                    + b"\r\n"
                )
                self.wfile.flush()
                delay = frame_period - (time.monotonic() - started)
                if delay > 0:
                    time.sleep(delay)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            return

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/favicon.ico":
            self.send_response(HTTPStatus.NO_CONTENT)
            self.end_headers()
            return

        if path.startswith("/recordings/"):
            name = path.removeprefix("/recordings/")
            clip = DIRECTORY / name
            if (not re.fullmatch(r"G1-(drawer|plate)-[0-9]{8}-[0-9]{6}-[a-f0-9]{6}\.mp4", name)
                    or not clip.is_file() or clip.is_symlink()):
                self.send_error(404)
                return
            with clip.open("rb") as f:
                self.send_response(200)
                self.send_header("Content-Type", "video/mp4")
                self.send_header("Content-Length", str(clip.stat().st_size))
                self.send_header("Content-Disposition", f'attachment; filename="{name}"')
                self.end_headers()
                shutil.copyfileobj(f, self.wfile)
            return

        if path == "/api/status":
            payload = self.worker.call(lambda c: build_snapshot_payload(c, include_images=False))
            self._send_json(payload)
            return

        if path in ("/api/state", "/api/frames"):
            payload = self.worker.call(build_snapshot_payload)
            self._send_json(payload)
            return

        if path == "/api/camera/head.mjpg":
            self._stream_camera("head")
            return

        if path == "/api/camera/depth.mjpg":
            self._stream_camera("depth")
            return

        if path in ("/api/camera/head.jpg", "/api/camera/head"):
            jpg = self.worker.call(lambda c: c.render_jpeg("head", 640, 400, 82))
            self._send_bytes(jpg, "image/jpeg")
            return

        if path in ("/api/camera/depth.jpg", "/api/camera/depth"):
            jpg = self.worker.call(lambda c: c.render_depth_jpeg(640, 400, 84))
            self._send_bytes(jpg, "image/jpeg")
            return

        rel = "index.html" if path in ("/", "") else path.lstrip("/")
        file_path = (STATIC_DIR / rel).resolve()
        if not str(file_path).startswith(str(STATIC_DIR.resolve())) or not file_path.is_file():
            self._send_json({"error": "Not Found"}, HTTPStatus.NOT_FOUND)
            return

        ctype, _ = mimetypes.guess_type(str(file_path))
        if ctype is None:
            ctype = "application/octet-stream"
        if ctype.startswith("text/") or ctype in ("application/javascript", "application/json"):
            ctype += "; charset=utf-8"
        self._send_bytes(file_path.read_bytes(), ctype)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        length = int(self.headers.get("Content-Length", "0"))
        body_raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
            body = json.loads(body_raw.decode("utf-8")) if body_raw else {}
        except Exception:
            self._send_json({"error": "Invalid JSON body"}, HTTPStatus.BAD_REQUEST)
            return

        if parsed.path == "/api/operator":
            if not self._is_valid_operator():
                self._send_json(
                    {"error": "无人工终端权限 (missing/invalid X-Operator-Token)"},
                    HTTPStatus.FORBIDDEN,
                )
                return
            op_action = str(body.get("action", "")).strip()
            op_map = {
                "prepare": "anchor_prepare",
                "start": "anchor_start",
                "pause": "anchor_pause",
                "stop": "anchor_stop",
                "reset": "reset",
            }
            if op_action == "status":
                payload = self.worker.call(lambda c: build_snapshot_payload(c, include_images=False))
                self._send_json(payload)
                return
            if op_action not in op_map:
                self._send_json({"error": f"Unknown operator action: {op_action!r}"}, HTTPStatus.BAD_REQUEST)
                return
            mapped = op_map[op_action]
            if mapped == "anchor_stop":
                self.worker.trigger_immediate_estop()
            try:
                payload = self.worker.call(lambda c: perform(c, mapped))
                self._send_json(payload)
            except Exception as exc:
                self._send_json({"error": f"Operator error: {exc}"}, HTTPStatus.INTERNAL_SERVER_ERROR)
            return

        if parsed.path == "/api/reset":
            payload = self.worker.call(lambda c: perform(c, "reset"))
            self._send_json(payload)
            return

        if parsed.path == "/api/estop":
            if not (self.allow_web_operator_actions or self._is_valid_operator()):
                self._send_json(
                    {"error": "安全拦截：网页端已禁用阻尼急停（防 Skydive 无吊装误触摔机），请通过人工终端 scripts/operator_cli.py 控制"},
                    HTTPStatus.FORBIDDEN,
                )
                return
            self.worker.trigger_immediate_estop()
            payload = self.worker.call(lambda c: perform(c, "estop"))
            self._send_json(payload)
            return

        if parsed.path == "/api/action":
            action_id = str(body.get("action", "")).strip()
            if not action_id:
                self._send_json({"error": "Missing 'action'"}, HTTPStatus.BAD_REQUEST)
                return
            if action_id in OPERATOR_ONLY_ACTIONS and not (self.allow_web_operator_actions or self._is_valid_operator()):
                self._send_json(
                    {"error": f"安全拦截：网页端已禁用 `{action_id}`（防 Skydive 误触），请使用人工终端 scripts/operator_cli.py"},
                    HTTPStatus.FORBIDDEN,
                )
                return
            if action_id in ("estop", "anchor_stop"):
                # Bypass queue immediately for hardware safety
                self.worker.trigger_immediate_estop()
            try:
                payload = self.worker.call(lambda c: perform(c, action_id))
                self._send_json(payload)
            except ValueError as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            except Exception as exc:
                self._send_json({"error": f"Execution error: {exc}"}, HTTPStatus.INTERNAL_SERVER_ERROR)
            return

        self._send_json({"error": "Not Found"}, HTTPStatus.NOT_FOUND)


def main() -> None:
    ap = argparse.ArgumentParser(description="Unitree G1 Skydive Web Controller (Sim + Real Hardware)")
    ap.add_argument("--backend", choices=("sim", "real"), default="sim", help="sim=MuJoCo, real=Unitree G1 + D435i")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--open-browser", action="store_true", help="Open the panel after the server starts")

    # Simulation-only options
    ap.add_argument("--frame", choices=("global", "relocate"), default="global")
    ap.add_argument("--scene", choices=("drawer", "plate"), default="drawer")

    # Real-robot hardware options
    ap.add_argument("--iface", default="eth0", help="Network interface connected to Unitree G1 (e.g. eth0, enp2s0)")
    ap.add_argument("--domain-id", type=int, default=0, help="CycloneDDS domain ID (Unitree default=0)")
    ap.add_argument("--control-mode", choices=("anchor1_zmq", "sdk_high", "anchor1_low"), default="anchor1_zmq",
                    help="anchor1_zmq=官方C++ Anchor1 TensorRT解耦控制(推荐), sdk_high=LocoClient+rt/arm_sdk, anchor1_low=Python实验直驱")
    ap.add_argument("--anchor-control-endpoint", default="tcp://127.0.0.1:5559",
                    help="Official Anchor 1 C++ JSON-v1 REQ/REP endpoint (for anchor1_zmq)")
    ap.add_argument("--anchor-pose-port", type=int, default=5556,
                    help="Official Anchor 1 C++ protocol-v5 sparse pose PUB port (for anchor1_zmq)")
    ap.add_argument("--hand-type", choices=("dex3", "brainco", "inspire", "mock"), default="dex3",
                    help="Dexterous hand hardware type")
    ap.add_argument("--camera", choices=("real", "mock"), default="real",
                    help="D435i camera source (real=pyrealsense2 USB3, mock=offline synthetic stream)")
    ap.add_argument("--camera-serial", default="", help="Optional RealSense D435i serial number")
    ap.add_argument("--dry-run", action="store_true",
                    help="Run real backend without sending DDS commands to physical motors")
    ap.add_argument("--show-operator-bar", action="store_true",
                    help="Show Anchor 1 lifecycle & STOP buttons in browser UI (disabled by default for Skydive safety!)")
    args = ap.parse_args()

    if args.backend == "real":
        print(
            f"[INIT] Starting REAL Unitree G1 backend (mode={args.control_mode}, hand={args.hand_type}, "
            f"iface={args.iface}, camera={args.camera}, dry_run={args.dry_run}, "
            f"show_operator_bar={args.show_operator_bar})...",
            flush=True,
        )
        worker = SimWorker(
            backend="real",
            iface=args.iface,
            domain_id=args.domain_id,
            control_mode=args.control_mode,
            hand_type=args.hand_type,
            camera_mode=args.camera,
            camera_serial=args.camera_serial,
            dry_run=args.dry_run,
            anchor_control_endpoint=args.anchor_control_endpoint,
            anchor_pose_port=args.anchor_pose_port,
            show_operator_bar=args.show_operator_bar,
        )
    else:
        print(
            f"[INIT] Loading Real2Sim G1 MuJoCo env (scene={args.scene}) + "
            f"ArchonRobotics Anchor 1 ({args.frame}) on dedicated GL thread...",
            flush=True,
        )
        worker = SimWorker(backend="sim", reference_frame=args.frame, scene_name=args.scene)

    op_token = secrets.token_hex(24)
    try:
        OPERATOR_TOKEN_FILE.write_text(op_token, encoding="utf-8")
        try:
            os.chmod(OPERATOR_TOKEN_FILE, 0o600)
        except OSError:
            pass
    except Exception as exc:
        print(f"[WARN] Could not write operator token file: {exc}", flush=True)

    RobotWebHandler.worker = worker
    RobotWebHandler.operator_token = op_token
    RobotWebHandler.allow_web_operator_actions = bool(args.show_operator_bar)
    server = ThreadingHTTPServer((args.host, args.port), RobotWebHandler)
    url = f"http://{args.host}:{server.server_port}/"
    print(f"[READY] G1 Skydive Web Control Panel running at {url}", flush=True)
    if args.backend == "real" and not args.show_operator_bar:
        print(
            "[SAFETY] Skydive 极简安全模式已启用：网页已隐藏并禁用阻尼/启停按钮；"
            "请另开终端运行 `python scripts/operator_cli.py` 人工控制站立/启停。",
            flush=True,
        )
    try:
        if args.open_browser:
            import webbrowser
            webbrowser.open(url)
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[STOP] Shutting down server...", flush=True)
    finally:
        server.server_close()
        worker.stop()
        try:
            OPERATOR_TOKEN_FILE.unlink(missing_ok=True)
        except Exception:
            pass


if __name__ == "__main__":
    main()
