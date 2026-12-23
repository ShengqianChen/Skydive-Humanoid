"""FastAPI server exposing MJPEG camera feeds, SSE state stream, and RUA action API."""
from __future__ import annotations

import asyncio
import concurrent.futures
import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, StrictInt

from ..core.session import CAM_NAMES, SimSession
from ..envs.registry import DEFAULT_TASK_ID
from ..robot import DEPTH_RANGE_M, ONBOARD_CAMERAS

STATIC_DIR = Path(__file__).resolve().parent / "static"


class ActionRequest(BaseModel):
    action: str = Field(..., min_length=1, max_length=32)
    payload: dict[str, Any] = Field(default_factory=dict)


class ResetRequest(BaseModel):
    task_id: str | None = None
    seed: StrictInt | None = None


def create_app(
    task_id: str = DEFAULT_TASK_ID,
    seed: int = 0,
    render_width: int = 480,
    render_height: int = 360,
    target_fps: float = 15.0,
    live_physics: bool = True,
    grader_log_dir: str | None = None,
) -> FastAPI:
    session_holder: dict[str, SimSession] = {}

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        session_holder["sim"] = SimSession(
            task_id=task_id,
            seed=seed,
            render_width=render_width,
            render_height=render_height,
            target_fps=target_fps,
            live_physics=live_physics,
            grader_log_dir=grader_log_dir,
        )
        try:
            yield
        finally:
            sim = session_holder.pop("sim", None)
            if sim is not None:
                sim.close()

    app = FastAPI(title="DexSkydive RUA Cockpit", version="0.1.0", lifespan=lifespan)
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    def get_sim() -> SimSession:
        sim = session_holder.get("sim")
        if sim is None:
            raise HTTPException(status_code=503, detail="Simulation session not ready")
        return sim

    @app.get("/")
    async def index():
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/tasks")
    async def api_tasks():
        return {"tasks": get_sim().tasks()}

    @app.get("/api/state")
    async def api_state():
        return get_sim().state()

    @app.get("/api/prompt")
    async def api_prompt():
        return PlainTextResponse(get_sim().prompt())

    @app.get("/api/trace")
    async def api_trace():
        try:
            trace = await asyncio.to_thread(get_sim().export_trace)
        except (concurrent.futures.TimeoutError, TimeoutError) as exc:
            raise HTTPException(status_code=504, detail="导出轨迹超时，请稍后重试") from exc
        sanitized = {k: v for k, v in trace.items() if k != "grader"}
        return JSONResponse(
            content=sanitized,
            headers={"Content-Disposition": f'attachment; filename="trace_{sanitized["task_id"]}_seed{sanitized["seed"]}.json"'},
        )

    @app.post("/api/action")
    async def api_action(req: ActionRequest):
        try:
            st = await asyncio.to_thread(get_sim().action, req.action, req.payload)
            return st
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except (concurrent.futures.TimeoutError, TimeoutError) as exc:
            raise HTTPException(status_code=504, detail="指令超时，已自动取消排队执行") from exc

    @app.post("/api/reset")
    async def api_reset(req: ResetRequest):
        try:
            st = await asyncio.to_thread(get_sim().reset, req.task_id, req.seed)
            return st
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except (concurrent.futures.TimeoutError, TimeoutError) as exc:
            raise HTTPException(status_code=504, detail="重置超时，请稍后重试") from exc

    @app.get("/api/frame/{cam}")
    async def api_frame(cam: str):
        if cam not in CAM_NAMES:
            raise HTTPException(status_code=404, detail=f"Unknown camera: {cam}")
        try:
            jpeg = get_sim().get_frame(cam)
        except KeyError as exc:
            raise HTTPException(status_code=503, detail=f"Frame not ready for camera: {cam}") from exc
        if not jpeg:
            raise HTTPException(status_code=503, detail=f"Frame not ready for camera: {cam}")
        return Response(
            content=jpeg,
            media_type="image/jpeg",
            headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
        )

    @app.get("/api/depth/{cam}")
    async def api_depth(cam: str):
        if cam not in ONBOARD_CAMERAS:
            raise HTTPException(status_code=404, detail=f"Unknown depth camera: {cam}")
        png = get_sim().get_depth_png16(cam)
        if not png:
            raise HTTPException(status_code=503, detail="Depth frame not ready")
        near_m, far_m = DEPTH_RANGE_M[cam]
        return Response(
            content=png,
            media_type="image/png",
            headers={
                "Cache-Control": "no-store, no-cache, must-revalidate",
                "X-Depth-Scale-M": "0.001",
                "X-Depth-Range-M": f"{near_m},{far_m}",
            },
        )

    @app.get("/api/stream/{cam}")
    async def api_stream(cam: str, request: Request):
        if cam not in CAM_NAMES:
            raise HTTPException(status_code=404, detail=f"Unknown camera: {cam}")
        sim = get_sim()

        async def mjpeg_gen():
            last_seq = -1
            yield b"--frame\r\n"
            while True:
                if await request.is_disconnected():
                    break
                seq, jpeg = await asyncio.to_thread(sim.wait_next_frame, cam, last_seq, 2.0)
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
            mjpeg_gen(),
            media_type="multipart/x-mixed-replace; boundary=frame",
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/api/events")
    async def api_events(request: Request):
        sim = get_sim()

        async def sse_gen():
            last_seq = -1
            while True:
                if await request.is_disconnected():
                    break
                seq, st = await asyncio.to_thread(sim.wait_next_state, last_seq, 2.0)
                if seq != last_seq:
                    last_seq = seq
                    yield f"data: {json.dumps(st, ensure_ascii=False)}\n\n"

        return StreamingResponse(
            sse_gen(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return app
