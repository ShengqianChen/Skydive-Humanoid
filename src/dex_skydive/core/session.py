"""Thread-safe MuJoCo simulation and rendering session manager.

All MuJoCo physics steps and offscreen mj.Renderer calls execute exclusively on
one dedicated worker thread, guaranteeing OpenGL/EGL context affinity on both
Linux (NVIDIA EGL) and macOS (Apple Silicon).
"""
from __future__ import annotations

import queue
import threading
import time
from concurrent.futures import Future
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..action_spec import GraderTraceWriter, validate_seed
from ..depth_vis import encode_depth_png16, encode_rgb_jpeg
from ..envs.base import BaseDexterousTask
from ..envs.registry import DEFAULT_TASK_ID, TASKS, create_task, list_tasks
from ..robot import ONBOARD_CAMERAS

CAM_NAMES = ("rgbd",) + tuple(c for base in ONBOARD_CAMERAS for c in (base, f"{base}_depth"))


@dataclass
class _FrameSnapshot:
    """Version-pinned RGB-D bundle so off-lock encoding can NEVER overwrite a newer frame's cache."""

    seq: int = 0
    frames: dict[str, bytes] = field(default_factory=dict)
    rgb_imgs: dict[str, Any] = field(default_factory=dict)
    depth_imgs: dict[str, Any] = field(default_factory=dict)
    depths_m: dict[str, Any] = field(default_factory=dict)
    depths_png16: dict[str, bytes] = field(default_factory=dict)


class SimSession:
    """Dedicated single-thread simulation + rendering loop with non-blocking snapshots."""

    def __init__(
        self,
        task_id: str = DEFAULT_TASK_ID,
        seed: int = 0,
        render_width: int = 480,
        render_height: int = 360,
        target_fps: float = 15.0,
        live_physics: bool = True,
        grader_log_dir: str | None = None,
    ) -> None:
        if task_id not in TASKS:
            raise ValueError(f"Unknown task '{task_id}'. Available: {list(TASKS)}")
        valid_seed, _ = validate_seed(seed)
        self.render_width = int(render_width)
        self.render_height = int(render_height)
        self.target_fps = max(2.0, float(target_fps))
        self.live_physics = bool(live_physics)
        self._grader_writer = GraderTraceWriter(grader_log_dir or None, prefix="grader_mujoco")

        self._cmd_q: queue.Queue[tuple[str, dict[str, Any], Future[Any], threading.Event]] = queue.Queue()
        self._stop_event = threading.Event()
        self._ready_event = threading.Event()
        self._init_error: BaseException | None = None

        self._lock = threading.Lock()
        self._state_seq = 0
        self._frame_seq = 0
        self._latest_state: dict[str, Any] = {}
        self._snapshot: _FrameSnapshot = _FrameSnapshot(seq=0)
        self._latest_prompt: str = ""
        self._frame_cond = threading.Condition(self._lock)
        self._state_cond = threading.Condition(self._lock)

        self._initial_task_id = task_id
        self._initial_seed = valid_seed

        self._thread = threading.Thread(target=self._worker_loop, name="dex-skydive-sim", daemon=True)
        self._thread.start()
        if not self._ready_event.wait(timeout=60.0):
            self._stop_event.set()
            raise TimeoutError("Simulation worker did not initialize within 60 seconds")
        if self._init_error is not None:
            raise RuntimeError(f"Simulation worker failed to initialize: {self._init_error}") from self._init_error

    def _publish(self, env: BaseDexterousTask, render: bool = True) -> dict[str, Any]:
        st = env.state()
        prompt = env.skydive_prompt()
        frames: dict[str, bytes] | None = None
        rgb_imgs: dict[str, Any] | None = None
        depth_imgs: dict[str, Any] | None = None
        depths_m: dict[str, Any] | None = None
        if render:
            if "render_views" in env.__dict__:
                frames = env.render_views()
            else:
                bundle = env.render_rgbd_fast()
                frames = {"rgbd": bundle["composite"]}
                rgb_imgs = bundle["rgb_imgs"]
                depth_imgs = bundle["depth_imgs"]
                depths_m = bundle["depths_m"]
        with self._lock:
            if render and frames is not None:
                self._frame_seq += 1
                self._snapshot = _FrameSnapshot(
                    seq=self._frame_seq,
                    frames=dict(frames),
                    rgb_imgs=dict(rgb_imgs or {}),
                    depth_imgs=dict(depth_imgs or {}),
                    depths_m=dict(depths_m or {}),
                    depths_png16={},
                )
                self._frame_cond.notify_all()
            st = dict(st)
            st["frame_seq"] = self._frame_seq
            self._latest_state = st
            self._latest_prompt = prompt
            self._state_seq += 1
            self._state_cond.notify_all()
        return st

    def _worker_loop(self) -> None:
        env: BaseDexterousTask | None = None
        try:
            env = create_task(
                task_id=self._initial_task_id,
                seed=self._initial_seed,
                render_width=self.render_width,
                render_height=self.render_height,
            )
            self._publish(env)
            self._grader_writer.write(env.export_grader_trace(), new_episode=True)
        except BaseException as exc:
            self._init_error = exc
            self._ready_event.set()
            if env is not None:
                env.close()
            return
        self._ready_event.set()

        frame_interval = 1.0 / self.target_fps
        deadline = time.monotonic() + frame_interval
        last_qpos = env.data.qpos.copy()
        last_stable = env.stable_seconds
        try:
            while not self._stop_event.is_set():
                # Consume each command once, in FIFO order, skipping commands already timed out by caller.
                wait = min(0.05, max(0.0, deadline - time.monotonic()))
                try:
                    kind, args, fut, cancelled = self._cmd_q.get(timeout=wait)
                except queue.Empty:
                    if time.monotonic() >= deadline:
                        deadline = time.monotonic() + frame_interval
                        if self.live_physics:
                            env.advance(steps=1)
                            moved = float(np.max(np.abs(env.data.qpos - last_qpos))) > 2e-4
                            stable_changed = abs(env.stable_seconds - last_stable) > 1e-4
                            if moved:
                                last_qpos = env.data.qpos.copy()
                                last_stable = env.stable_seconds
                                self._publish(env, render=True)
                            elif stable_changed:
                                last_stable = env.stable_seconds
                                self._publish(env, render=False)
                    continue

                if cancelled.is_set():
                    continue

                try:
                    if kind == "action":
                        env.apply_command(args["action"], args.get("payload"))
                        last_qpos = env.data.qpos.copy()
                        last_stable = env.stable_seconds
                        res = self._publish(env, render=True)
                        self._grader_writer.write(env.export_grader_trace(), new_episode=False)
                    elif kind == "reset":
                        task_id = args.get("task_id") or env.task_id
                        seed = args.get("seed", env.seed)
                        if task_id == env.task_id:
                            env.reset(seed=seed)
                        else:
                            replacement = create_task(
                                task_id=task_id, seed=seed,
                                render_width=self.render_width, render_height=self.render_height,
                            )
                            env.close()
                            env = replacement
                        last_qpos = env.data.qpos.copy()
                        last_stable = env.stable_seconds
                        res = self._publish(env, render=True)
                        self._grader_writer.write(env.export_grader_trace(), new_episode=True)
                    elif kind == "trace":
                        res = env.export_trace(include_grader=False)
                    else:
                        raise ValueError(f"Unknown internal command: {kind}")
                    if not cancelled.is_set():
                        fut.set_result(res)
                except Exception as exc:
                    if not cancelled.is_set():
                        fut.set_exception(exc)
                if time.monotonic() >= deadline:
                    deadline = time.monotonic() + frame_interval
        finally:
            env.close()

    def _call(self, kind: str, args: dict[str, Any], timeout: float = 15.0) -> Any:
        fut: Future[Any] = Future()
        cancelled = threading.Event()
        self._cmd_q.put((kind, args, fut, cancelled))
        try:
            return fut.result(timeout=timeout)
        except Exception:
            cancelled.set()
            raise

    def tasks(self) -> list[dict[str, str]]:
        return list_tasks()

    def action(self, action: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        return self._call("action", {"action": action, "payload": payload or {}})

    def reset(self, task_id: str | None = None, seed: int | None = None) -> dict[str, Any]:
        args: dict[str, Any] = {}
        if task_id is not None:
            if task_id not in TASKS:
                raise ValueError(f"Unknown task '{task_id}'. Available: {list(TASKS)}")
            args["task_id"] = task_id
        if seed is not None:
            valid_seed, _ = validate_seed(seed)
            args["seed"] = valid_seed
        return self._call("reset", args)

    def export_trace(self) -> dict[str, Any]:
        return self._call("trace", {})

    def state(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._latest_state)

    def prompt(self) -> str:
        with self._lock:
            return self._latest_prompt

    def get_frame(self, cam: str) -> bytes:
        if cam not in CAM_NAMES:
            raise KeyError(f"Unknown camera '{cam}'. Valid: {CAM_NAMES}")
        with self._lock:
            snap = self._snapshot
            cached = snap.frames.get(cam)
            if cached is not None:
                return cached
            if cam.endswith("_depth"):
                img = snap.depth_imgs.get(cam.removesuffix("_depth"))
            else:
                img = snap.rgb_imgs.get(cam)
        if img is None:
            raise KeyError(f"Frame not available for camera '{cam}'")
        jpg = encode_rgb_jpeg(img, quality=84)
        with self._lock:
            if self._snapshot is snap:
                snap.frames[cam] = jpg
        return jpg

    def get_depth_png16(self, cam: str) -> bytes:
        if cam not in ONBOARD_CAMERAS:
            raise KeyError(f"Unknown depth camera '{cam}'. Valid: {ONBOARD_CAMERAS}")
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

    def wait_next_frame(self, cam: str, last_seq: int, timeout: float = 1.0) -> tuple[int, bytes]:
        if cam not in CAM_NAMES:
            raise KeyError(f"Unknown camera '{cam}'")
        with self._frame_cond:
            if self._frame_seq == last_seq:
                self._frame_cond.wait(timeout=timeout)
            seq = self._frame_seq
        if seq == last_seq:
            return seq, b""
        return seq, self.get_frame(cam)

    def wait_next_state(self, last_seq: int, timeout: float = 1.0) -> tuple[int, dict[str, Any]]:
        with self._state_cond:
            if self._state_seq == last_seq:
                self._state_cond.wait(timeout=timeout)
            return self._state_seq, dict(self._latest_state)

    def close(self) -> None:
        self._stop_event.set()
        self._thread.join(timeout=5.0)
