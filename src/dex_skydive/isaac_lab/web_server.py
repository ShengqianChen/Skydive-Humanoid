"""FastAPI + Main-Thread Isaac Sim 5.1 RTX Web Server for Unitree H2 + Dual Sharpa Lab Organizer (Skydive RUA).

Serves a crisp 2x2 quad-view RTX MJPEG stream, SSE telemetry, and synchronous command execution
on port 8766 (accessible via SSH tunnel on localhost:8766).
"""

import argparse
import asyncio
import json
import os
import queue
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from dex_skydive.action_spec import GraderTraceWriter
from dex_skydive.depth_vis import encode_depth_png16, encode_rgb_jpeg
from dex_skydive.robot import DEPTH_RANGE_M, ONBOARD_CAMERAS

COMMAND_TIMEOUT_S = 12.0
STATIC_DIR = Path(__file__).resolve().parent / "static"
VIEW_CAM_NAMES = tuple(c for base in ONBOARD_CAMERAS for c in (base, f"{base}_depth"))


class CmdReq(BaseModel):
    action: str = Field(..., min_length=1, max_length=40)
    value: Optional[str] = None
    payload: Optional[dict[str, Any]] = None


@dataclass
class _FrameSnapshot:
    """Version-pinned RGB-D snapshot so off-lock encoding can never pollute a newer frame."""

    seq: int = 0
    composite: bytes = b""
    frames: dict[str, bytes] = field(default_factory=dict)
    rgb_imgs: dict[str, Any] = field(default_factory=dict)
    depth_imgs: dict[str, Any] = field(default_factory=dict)
    depths_m: dict[str, Any] = field(default_factory=dict)
    depths_png16: dict[str, bytes] = field(default_factory=dict)


class LabBridge:
    """Thread-safe bridge between main-thread Isaac Sim RTX loop and background FastAPI server."""

    def __init__(self) -> None:
        self.cmd_q: queue.Queue[dict[str, Any]] = queue.Queue()
        self._lock = threading.Lock()
        self._frame_cond = threading.Condition(self._lock)
        self._state_cond = threading.Condition(self._lock)
        self._frame_seq = 0
        self._state_seq = 0
        self._snapshot: _FrameSnapshot = _FrameSnapshot(seq=0)
        self._state: dict[str, Any] = {"ready": False}
        self._prompt: str = ""
        self._meta: dict[str, Any] = {}
        self._trace: dict[str, Any] = {}
        self.stop_event = threading.Event()

    def set_meta(self, meta: dict[str, Any]) -> None:
        with self._lock:
            self._meta = meta

    def get_meta(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._meta)

    def publish(
        self,
        state: dict[str, Any],
        prompt: str,
        jpeg: Optional[bytes] = None,
        rgb_imgs: Optional[dict[str, Any]] = None,
        depth_imgs: Optional[dict[str, Any]] = None,
        depths_m: Optional[dict[str, Any]] = None,
        trace: Optional[dict[str, Any]] = None,
    ) -> None:
        with self._lock:
            if jpeg is not None:
                self._frame_seq += 1
                self._snapshot = _FrameSnapshot(
                    seq=self._frame_seq,
                    composite=jpeg,
                    rgb_imgs=dict(rgb_imgs if rgb_imgs is not None else self._snapshot.rgb_imgs),
                    depth_imgs=dict(depth_imgs if depth_imgs is not None else self._snapshot.depth_imgs),
                    depths_m=dict(depths_m if depths_m is not None else self._snapshot.depths_m),
                )
                self._frame_cond.notify_all()
            st = dict(state)
            st["frame_seq"] = self._frame_seq
            self._state = st
            self._prompt = prompt
            if trace is not None:
                self._trace = trace
            self._state_seq += 1
            self._state_cond.notify_all()

    def get_state(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._state)

    def get_trace(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._trace)

    def get_prompt(self) -> str:
        with self._lock:
            return self._prompt

    def get_frame(self, cam: Optional[str] = None) -> bytes:
        with self._lock:
            snap = self._snapshot
            if cam is None:
                return snap.composite
            cached = snap.frames.get(cam)
            if cached is not None:
                return cached
            if cam.endswith("_depth"):
                img = snap.depth_imgs.get(cam.removesuffix("_depth"))
            else:
                img = snap.rgb_imgs.get(cam)
        if img is None:
            return b""
        jpg = encode_rgb_jpeg(img, quality=86)
        with self._lock:
            if self._snapshot is snap:
                snap.frames[cam] = jpg
        return jpg

    def get_depth_png16(self, cam: str) -> bytes:
        with self._lock:
            snap = self._snapshot
            cached = snap.depths_png16.get(cam)
            if cached is not None:
                return cached
            depth_m = snap.depths_m.get(cam)
        if depth_m is None:
            return b""
        png = encode_depth_png16(depth_m)
        with self._lock:
            if self._snapshot is snap:
                snap.depths_png16[cam] = png
        return png

    def wait_frame(self, last_seq: int, timeout: float = 1.0) -> tuple[int, bytes]:
        with self._frame_cond:
            if self._frame_seq == last_seq:
                self._frame_cond.wait(timeout=timeout)
            return self._frame_seq, self._snapshot.composite

    def wait_state(self, last_seq: int, timeout: float = 1.0) -> tuple[int, dict[str, Any]]:
        with self._state_cond:
            if self._state_seq == last_seq:
                self._state_cond.wait(timeout=timeout)
            return self._state_seq, dict(self._state)


def build_fastapi(bridge: LabBridge) -> FastAPI:
    app = FastAPI(title="Unitree H2 + Dual Sharpa Isaac Lab RTX × Skydive RUA", version="0.3.0")
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/")
    async def index():
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/meta")
    async def api_meta():
        return bridge.get_meta()

    @app.get("/api/state")
    async def api_state():
        return bridge.get_state()

    @app.get("/api/prompt")
    async def api_prompt():
        return PlainTextResponse(bridge.get_prompt())

    @app.get("/api/trace")
    async def api_trace():
        trace = bridge.get_trace()
        if not trace:
            raise HTTPException(status_code=503, detail="Trace not ready yet")
        sanitized = {k: v for k, v in trace.items() if k != "grader"}
        return JSONResponse(
            content=sanitized,
            headers={"Content-Disposition": f'attachment; filename="trace_isaac_{sanitized.get("mode_id", "std")}_seed{sanitized.get("seed", 0)}.json"'},
        )

    @app.post("/api/cmd")
    async def api_cmd(req: CmdReq):
        done = threading.Event()
        cancelled = threading.Event()
        cmd = {
            "action": req.action,
            "value": req.value,
            "payload": req.payload,
            "done": done,
            "cancelled": cancelled,
        }
        bridge.cmd_q.put(cmd)
        if not await asyncio.to_thread(done.wait, COMMAND_TIMEOUT_S):
            cancelled.set()
            raise HTTPException(status_code=504, detail="指令超时，已自动取消排队执行，请检查当前姿态后再操作")
        if "result" not in cmd:
            raise HTTPException(status_code=500, detail="指令执行失败，请检查仿真日志")
        return cmd["result"]

    @app.get("/api/frame")
    async def api_frame():
        jpeg = bridge.get_frame()
        if not jpeg:
            raise HTTPException(status_code=503, detail="Frame not ready yet")
        return Response(content=jpeg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.get("/api/frame/{cam}")
    async def api_frame_cam(cam: str):
        if cam not in VIEW_CAM_NAMES:
            raise HTTPException(status_code=404, detail=f"Unknown camera: {cam}. Valid: {VIEW_CAM_NAMES}")
        jpeg = bridge.get_frame(cam)
        if not jpeg:
            raise HTTPException(status_code=503, detail="Frame not ready yet")
        return Response(content=jpeg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.get("/api/depth/{cam}")
    async def api_depth_cam(cam: str):
        if cam not in ONBOARD_CAMERAS:
            raise HTTPException(status_code=404, detail=f"Unknown depth camera: {cam}. Valid: {ONBOARD_CAMERAS}")
        png = bridge.get_depth_png16(cam)
        if not png:
            raise HTTPException(status_code=503, detail="Depth not ready yet")
        near_m, far_m = DEPTH_RANGE_M[cam]
        return Response(
            content=png,
            media_type="image/png",
            headers={
                "Cache-Control": "no-store",
                "X-Depth-Scale-M": "0.001",
                "X-Depth-Range-M": f"{near_m},{far_m}",
            },
        )

    @app.get("/api/stream")
    async def api_stream(request: Request):
        async def gen():
            last_seq = -1
            yield b"--frame\r\n"
            while not bridge.stop_event.is_set():
                if await request.is_disconnected():
                    break
                seq, jpeg = await asyncio.to_thread(bridge.wait_frame, last_seq, 2.0)
                if jpeg and seq != last_seq:
                    last_seq = seq
                    # Trailing boundary forces Chromium to decode & paint the frame immediately!
                    yield (
                        b"Content-Type: image/jpeg\r\n"
                        b"Content-Length: " + str(len(jpeg)).encode("ascii") + b"\r\n\r\n"
                        + jpeg
                        + b"\r\n--frame\r\n"
                    )

        return StreamingResponse(
            gen(),
            media_type="multipart/x-mixed-replace; boundary=frame",
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/api/events")
    async def api_events(request: Request):
        async def gen():
            last_seq = -1
            while not bridge.stop_event.is_set():
                if await request.is_disconnected():
                    break
                seq, st = await asyncio.to_thread(bridge.wait_state, last_seq, 2.0)
                if seq != last_seq:
                    last_seq = seq
                    yield f"data: {json.dumps(st, ensure_ascii=False)}\n\n"

        return StreamingResponse(
            gen(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return app


def main() -> int:
    parser = argparse.ArgumentParser(description="Unitree H2 + Dual Sharpa Isaac Lab RTX Skydive Cockpit")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--mode", default="standard", choices=["standard", "dual_sort"])
    parser.add_argument("--cam-w", type=int, default=640)
    parser.add_argument("--cam-h", type=int, default=480)
    parser.add_argument(
        "--grader-log-dir",
        default=os.environ.get("DEX_GRADER_LOG_DIR", ""),
        help="Optional server-only directory to persist full benchmark grader traces (never exposed via HTTP).",
    )
    args = parser.parse_args()

    # Do NOT force privacy telemetry consent; require explicit user acceptance for NVIDIA Omniverse EULA.
    if os.environ.get("OMNI_KIT_ACCEPT_EULA", "").upper() not in ("YES", "Y", "1", "TRUE"):
        raise SystemExit(
            "NVIDIA Isaac Sim requires explicit Omniverse EULA acceptance. "
            "Review https://docs.omniverse.nvidia.com/platform/latest/common/NVIDIA_Omniverse_License_Agreement.html "
            "and export OMNI_KIT_ACCEPT_EULA=YES before launching."
        )
    os.environ.setdefault("PRIVACY_CONSENT", "N")

    from isaaclab.app import AppLauncher

    print(f"[h2-dual-sharpa-rtx] Launching Isaac Sim 5.1 headless RTX RGB-D (3x {args.cam_w}x{args.cam_h} Ego+L/R Wrist)...", flush=True)
    app_launcher = AppLauncher(headless=True, enable_cameras=True)
    simulation_app = app_launcher.app

    # Balanced low-latency crisp RTX settings (fast interactive framerate with zero denoiser lag)
    import carb.settings
    rtx = carb.settings.get_settings()
    rtx.set("/rtx/post/aa/op", 3)                  # DLSS/DLAA pipeline
    rtx.set("/rtx/post/dlss/execMode", 2)          # 2 = Quality (sharp + faster than full DLAA)
    rtx.set("/rtx/reflections/enabled", True)      # Metallic reflections on H2 & steel handle
    rtx.set("/rtx/ambientOcclusion/enabled", True)  # Crisp contact shadows under blocks and drawer
    rtx.set("/rtx/indirectDiffuse/enabled", False) # Avoid multi-frame GI denoiser lag during teleop!

    from dex_skydive.isaac_lab.lab_env import MODES, PRESET_LABELS, H2DualSharpaLabEnv

    env = H2DualSharpaLabEnv(mode=args.mode, cam_w=args.cam_w, cam_h=args.cam_h)
    bridge = LabBridge()
    bridge.set_meta(
        {
            "modes": [{"id": k, "title": v["title"], "desc": v["desc"]} for k, v in MODES.items()],
            "presets": [{"id": k, "label": v} for k, v in PRESET_LABELS.items()],
        }
    )

    grader_writer = GraderTraceWriter(args.grader_log_dir or None, prefix="grader_isaac")

    def _publish_bundle(
        state: dict[str, Any],
        quality: int = 82,
        settle_renders: int = 2,
        persist_grader: bool = False,
        new_episode: bool = False,
    ) -> None:
        bundle = env.render_rgbd_bundle(quality=quality, settle_renders=settle_renders)
        bridge.publish(
            state,
            env.get_skydive_prompt(),
            jpeg=bundle["composite"],
            rgb_imgs=bundle["rgb_imgs"],
            depth_imgs=bundle["depth_imgs"],
            depths_m=bundle["depths_m"],
            trace=env.export_trace(include_grader=False),
        )
        if persist_grader:
            grader_writer.write(env.export_grader_trace(), new_episode=new_episode)

    # Warm up RTX shaders & temporal denoiser so first RGB-D frame is razor-sharp immediately
    _publish_bundle(env.get_state(), quality=84, settle_renders=6, persist_grader=True, new_episode=True)

    import uvicorn

    fastapi_app = build_fastapi(bridge)

    def run_http() -> None:
        uvicorn.run(fastapi_app, host=args.host, port=args.port, log_level="warning")

    http_thread = threading.Thread(target=run_http, name="h2-dual-sharpa-http", daemon=True)
    http_thread.start()
    print(f"[h2-dual-sharpa-rtx] Cockpit READY on http://{args.host}:{args.port}", flush=True)

    def stream_mid_frame() -> None:
        # Never block mid-animation substeps on synchronous disk persistence.
        _publish_bundle(env.get_state(), quality=78, settle_renders=1, persist_grader=False)

    try:
        while simulation_app.is_running() and not bridge.stop_event.is_set():
            try:
                cmd = bridge.cmd_q.get(timeout=0.05)
            except queue.Empty:
                # Stay completely idle with ZERO GPU/CPU burn when no command is pending!
                continue

            cancelled = cmd.get("cancelled")
            if cancelled is not None and cancelled.is_set():
                continue

            try:
                state = env.execute_command(
                    cmd["action"],
                    cmd["value"],
                    payload=cmd.get("payload"),
                    on_frame=stream_mid_frame,
                )
                act_norm = "space" if cmd["action"] == " " else str(cmd["action"]).strip().lower()
                is_new_ep = act_norm in ("reset", "shift+r", "mode") and bool(state.get("command_ok", True))
                # Non-motion commands (gear / frame / side switch) skip RTX render and re-composite in <8ms!
                settle = 2 if env.last_cmd_moved else 0
                _publish_bundle(
                    state,
                    quality=82,
                    settle_renders=settle,
                    persist_grader=True,
                    new_episode=is_new_ep,
                )
                cmd["result"] = bridge.get_state()
            except Exception as exc:
                print(f"[h2-sharpa-rtx] Command error: {exc}", flush=True)
            finally:
                cmd["done"].set()
    finally:
        bridge.stop_event.set()
        os._exit(0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
