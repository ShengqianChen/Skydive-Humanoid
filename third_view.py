"""Background third-person recording in simulation time, independent of screen capture."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import queue
import shutil
import subprocess
import threading
import uuid

import mujoco as mj
import numpy as np

DIRECTORY = Path(__file__).resolve().parent / "recordings"
WIDTH, HEIGHT, FPS = 1280, 720, 25


def third_camera(scene, pelvis):
    """Keep the hands, table and feet in frame, following the robot to the drawer."""
    cam = mj.MjvCamera()
    cam.type = mj.mjtCamera.mjCAMERA_FREE
    x, y = pelvis[:2]
    if scene == "drawer":
        cam.azimuth, cam.elevation, cam.distance = -69, -23, 2.15
        cam.lookat[:] = (0.70 * x - 0.32, 0.68 * y - 0.07, 0.71)
    else:
        cam.azimuth, cam.elevation, cam.distance = -68, -22, 1.98
        cam.lookat[:] = (0.7 * x + 0.095, 0.68 * y - 0.03, 0.72)
    return cam


class ThirdViewRecorder:
    """The simulation queues only joint positions. A private renderer encodes them."""

    def __init__(self, directory=DIRECTORY):
        self.directory = Path(directory)
        self.ffmpeg = shutil.which("ffmpeg")
        if not self.ffmpeg and Path("/opt/homebrew/bin/ffmpeg").is_file():
            self.ffmpeg = "/opt/homebrew/bin/ffmpeg"
        if not self.ffmpeg:
            try:
                from imageio_ffmpeg import get_ffmpeg_exe
                self.ffmpeg = get_ffmpeg_exe()
            except (ImportError, RuntimeError, OSError):
                pass
        self.active = False
        self.error = ""
        self.latest = None
        self._thread = None
        self._ticks = 0
        self._pending = None
        self.start()

    def start(self):
        if not self.ffmpeg:
            self.error = "未找到 FFmpeg，第三视角录像未启动"
            return
        if not self.active:
            self.active = True
            self.error = ""

    def status(self):
        return dict(
            active=self.active and not self.error,
            seconds=self._ticks / 50,
            error=self.error,
            latest=self.latest,
        )

    def sample(self, controller):
        if not self.active or self.error:
            return
        if self._thread is None:
            try:
                self.directory.mkdir(parents=True, exist_ok=True)
                stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
                self._path = (
                    self.directory
                    / f"G1-{controller.scene_name}-{stamp}-{uuid.uuid4().hex[:6]}.mp4"
                )
                self._frames = queue.Queue(maxsize=500)
                self._thread = threading.Thread(
                    target=self._encode,
                    args=(controller.env.model, controller.scene_name),
                    name="third-view-video",
                    daemon=True,
                )
                self._thread.start()
            except Exception as exc:
                self._thread = None
                self.error = f"启动录像失败：{exc}"
                return
        self._ticks += 1
        self._pending = controller.env.data.qpos.copy()
        if self._ticks % 2 == 0:
            self._push(self._pending)
            self._pending = None

    def _push(self, item):
        while self._thread.is_alive():
            try:
                self._frames.put(item, timeout=0.2)
                return
            except queue.Full:
                continue

    def finish(self, *, keep_active=False):
        if self._thread is not None:
            if self._pending is not None:
                self._push(self._pending)
            self._push(None)
            self._thread.join()
            self._thread = None
            self._pending = None
            self._ticks = 0
        self.active = keep_active and self.active and not self.error

    def _encode(self, model, scene):
        partial = self._path.with_suffix(".part.mp4")
        args = [
            self.ffmpeg,
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{WIDTH}x{HEIGHT}",
            "-framerate",
            str(FPS),
            "-i",
            "pipe:0",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "17",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(partial),
        ]
        try:
            # The model is immutable during a clip. Never read the simulator's live MjData.
            data = mj.MjData(model)
            with mj.Renderer(model, height=HEIGHT, width=WIDTH) as renderer:
                with subprocess.Popen(
                    args, stdin=subprocess.PIPE, start_new_session=True
                ) as encoder:
                    while True:
                        frame = self._frames.get()
                        if frame is None:
                            break
                        data.qpos[:] = frame
                        mj.mj_forward(model, data)
                        cam = third_camera(scene, frame[:3])
                        renderer.update_scene(data, camera=cam)
                        renderer.scene.flags[mj.mjtRndFlag.mjRND_REFLECTION] = 0
                        rgb = renderer.render()
                        encoder.stdin.write(np.ascontiguousarray(rgb))
                if encoder.returncode != 0:
                    raise RuntimeError(f"FFmpeg 退出码 {encoder.returncode}")
            partial.replace(self._path)
            self.latest = self._path.name
        except Exception as exc:
            self.error = f"第三视角录像失败：{exc}"
            print(self.error, flush=True)
