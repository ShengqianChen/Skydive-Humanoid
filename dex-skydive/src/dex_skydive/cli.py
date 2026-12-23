"""CLI entry point for DexSkydive (auto-selects EGL on Linux GPUs before importing MuJoCo)."""
from __future__ import annotations

import argparse
import os
import platform
from pathlib import Path


def _configure_gl_backend() -> str:
    """Select NVIDIA EGL automatically on Linux GPU hosts before importing mujoco."""
    if os.environ.get("MUJOCO_GL"):
        return os.environ["MUJOCO_GL"]
    if platform.system() == "Linux":
        if Path("/usr/share/glvnd/egl_vendor.d/10_nvidia.json").is_file():
            os.environ["MUJOCO_GL"] = "egl"
            return "egl"
        os.environ["MUJOCO_GL"] = "osmesa"
        return "osmesa"
    return "default"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="dex-skydive",
        description="Unitree H2 + dual Sharpa Wave (22-DoF) RUA playground for OpenAI Skydive",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("tasks", help="List available dexterous manipulation tasks")

    serve_p = sub.add_parser("serve", help="Start the Skydive-friendly web cockpit server")
    serve_p.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    serve_p.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    serve_p.add_argument("--task", default="stand_pin", help="Initial task id (default: stand_pin)")
    serve_p.add_argument("--seed", type=int, default=0, help="Initial random seed")
    serve_p.add_argument("--width", type=int, default=560, help="Per-camera render width")
    serve_p.add_argument("--height", type=int, default=420, help="Per-camera render height")
    serve_p.add_argument("--fps", type=float, default=15.0, help="Target camera FPS")
    serve_p.add_argument(
        "--grader-log-dir",
        default=os.environ.get("DEX_GRADER_LOG_DIR", ""),
        help="Optional server-only directory to persist full benchmark grader traces (never exposed via HTTP)",
    )

    args = parser.parse_args(argv)

    if args.command == "tasks":
        from .envs.registry import list_tasks

        for item in list_tasks():
            print(f"{item['task_id']:14s} | {item['task_title']} — {item['goal']}")
        return 0

    if args.command == "serve":
        gl = _configure_gl_backend()
        import uvicorn

        from .web.server import create_app

        print(f"[dex-skydive] MUJOCO_GL={gl} | task={args.task} | http://{args.host}:{args.port}")
        app = create_app(
            task_id=args.task,
            seed=args.seed,
            render_width=args.width,
            render_height=args.height,
            target_fps=args.fps,
            grader_log_dir=args.grader_log_dir or None,
        )
        uvicorn.run(app, host=args.host, port=args.port, log_level="info")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
