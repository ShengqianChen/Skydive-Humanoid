"""Zero-dependency local HTTP server for Skydive Unitree G1 Anchor 1 Web Control Panel.

All MuJoCo physics & OpenGL/GLFW rendering run strictly on a single dedicated OS thread
(SimWorker) to avoid Windows WGL cross-thread context invalidation.
A separate video worker renders third-person frames from the same joint states.

Usage:
    python server.py --host 127.0.0.1 --port 8765
"""
from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import queue
import re
import shutil
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse

from robot_controller import G1AbstractRobotController
from third_view import DIRECTORY, ThirdViewRecorder

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"


class SimWorker:
    """Dedicated single-thread executor owning the MuJoCo env and OpenGL/GLFW renderer."""

    def __init__(self, reference_frame: str = "global", scene_name: str = "drawer") -> None:
        self.reference_frame = reference_frame
        self.scene_name = scene_name
        self._tasks: queue.Queue[tuple[Callable[[G1AbstractRobotController], Any], queue.Queue]] = queue.Queue()
        self._ready = threading.Event()
        self._init_error: Exception | None = None
        self._stop = False
        self._thread = threading.Thread(target=self._run, name="mujoco-gl-worker", daemon=True)
        self._thread.start()
        self._ready.wait()
        if self._init_error is not None:
            raise self._init_error

    def _run(self) -> None:
        ctrl: G1AbstractRobotController | None = None
        try:
            ctrl = G1AbstractRobotController(reference_frame=self.reference_frame, scene_name=self.scene_name)
            ctrl.recorder = ThirdViewRecorder()
            # Warm up OpenGL renderer on this dedicated thread
            _ = ctrl.render_jpeg("head", 640, 400, 82)
            _ = ctrl.render_depth_jpeg(640, 400, 84)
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
                ctrl.recorder.finish()
                ctrl.close()

    def call(self, fn: Callable[[G1AbstractRobotController], Any]) -> Any:
        resp_q: queue.Queue = queue.Queue(maxsize=1)
        self._tasks.put((fn, resp_q))
        ok, payload = resp_q.get()
        if not ok:
            raise payload
        return payload

    def stop(self) -> None:
        self._stop = True
        self._thread.join()


def build_snapshot_payload(controller: G1AbstractRobotController) -> dict[str, Any]:
    status = controller.get_status_dict()
    head_jpg = controller.render_jpeg("head", 640, 400, 82)
    depth_jpg = controller.render_depth_jpeg(640, 400, 84)
    status["recording"] = controller.recorder.status()
    status["images"] = {
        "head": "data:image/jpeg;base64," + base64.b64encode(head_jpg).decode("ascii"),
        "depth": "data:image/jpeg;base64," + base64.b64encode(depth_jpg).decode("ascii"),
    }
    return status


def perform(controller, action_id):
    recorder = controller.recorder
    if action_id == "video_stop":
        recorder.finish()
    elif action_id == "video_start":
        if recorder.error:
            recorder.finish()
        recorder.start()
    elif action_id in ("reset", "scene_drawer", "scene_plate"):
        # Finalize the old take before the model changes. Skip initialization frames.
        recorder.finish(keep_active=True)
        controller.execute_action(action_id)
    else:
        controller.on_control_step = recorder.sample
        try:
            controller.execute_action(action_id)
        finally:
            controller.on_control_step = None
    return build_snapshot_payload(controller)


class RobotWebHandler(BaseHTTPRequestHandler):
    worker: SimWorker  # injected on class

    def log_message(self, fmt: str, *args: Any) -> None:
        print(f"[WEB] {self.address_string()} {fmt % args}", flush=True)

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

        if path == "/api/state":
            payload = self.worker.call(build_snapshot_payload)
            self._send_json(payload)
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
        if not file_path.is_relative_to(STATIC_DIR.resolve()) or not file_path.is_file():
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
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length < 0:
                raise ValueError
        except ValueError:
            self._send_json({"error": "Invalid Content-Length"}, HTTPStatus.BAD_REQUEST)
            return
        if length > 16_384:
            self._send_json({"error": "Request body too large"}, 413)
            return
        body_raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
            body = json.loads(body_raw.decode("utf-8")) if body_raw else {}
            if not isinstance(body, dict):
                raise ValueError
        except (ValueError, RecursionError):
            self._send_json({"error": "Invalid JSON body"}, HTTPStatus.BAD_REQUEST)
            return

        if parsed.path == "/api/reset":
            payload = self.worker.call(lambda c: perform(c, "reset"))
            self._send_json(payload)
            return

        if parsed.path == "/api/action":
            action_id = str(body.get("action", "")).strip()
            if not action_id:
                self._send_json({"error": "Missing 'action'"}, HTTPStatus.BAD_REQUEST)
                return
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
    ap = argparse.ArgumentParser(description="Unitree G1 Anchor 1 Skydive Web Controller")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--frame", choices=("global", "relocate"), default="global")
    ap.add_argument("--scene", choices=("drawer", "plate"), default="drawer")
    ap.add_argument("--open-browser", action="store_true", help="Open the panel after the server starts")
    args = ap.parse_args()

    print(f"[INIT] Loading Real2Sim G1 MuJoCo env (scene={args.scene}) + ArchonRobotics Anchor 1 ({args.frame}) on dedicated GL thread...", flush=True)
    worker = SimWorker(reference_frame=args.frame, scene_name=args.scene)
    RobotWebHandler.worker = worker

    server = ThreadingHTTPServer((args.host, args.port), RobotWebHandler)
    url = f"http://{args.host}:{server.server_port}/"
    print(f"[READY] G1 Skydive Web Control Panel running at {url}", flush=True)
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


if __name__ == "__main__":
    main()
