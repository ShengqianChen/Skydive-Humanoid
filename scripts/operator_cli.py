#!/usr/bin/env python3
"""Human Operator Terminal CLI for Unitree G1 Anchor 1 Lifecycle Control.

In Skydive Safe Mode (default), the browser UI hides and blocks all lifecycle & STOP/Damp
buttons so Skydive VLM can NEVER accidentally drop an un-hoisted G1 into damping mode.

The human operator uses this local terminal script (authenticated via `.operator_token`)
to safely control:
  - prepare : ① 准备站立 (READY_FOR_STAND -> STANDING)
  - start   : ② 启用网页控制 (STANDING -> TRACKING, 双手移入 D435i 视野，解锁 Skydive)
  - pause   : 稳站暂停 (TRACKING -> STANDING，保持 50Hz RL 平衡站立、不卸力不摔倒，锁定网页)
  - stop    : 阻尼退出 (Damp, 需二次确认 YES，无吊装时请先由人工扶稳机身!)
  - status  : 查看当前状态、倾角与骨盆高度

Usage:
  python scripts/operator_cli.py                   # Interactive terminal menu
  python scripts/operator_cli.py status            # One-shot status check
  python scripts/operator_cli.py prepare           # Stage 1: prepare stand
  python scripts/operator_cli.py start             # Stage 2: enable web tracking
  python scripts/operator_cli.py pause             # Safe standing lock (RL balance ON)
  python scripts/operator_cli.py stop --yes        # Damping exit (requires --yes or interactive YES)
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
TOKEN_FILE = BASE_DIR / ".operator_token"


def load_token(token_arg: str = "") -> str:
    if token_arg.strip():
        return token_arg.strip()
    if not TOKEN_FILE.is_file():
        raise FileNotFoundError(
            f"未找到本地令牌文件 {TOKEN_FILE}。\n"
            "请确认 `server.py` 已经在本机启动（默认与 server.py 在同一目录生成 .operator_token）。"
        )
    return TOKEN_FILE.read_text(encoding="utf-8").strip()


def call_operator(url: str, token: str, action: str, timeout_s: float = 15.0) -> dict:
    endpoint = url.rstrip("/") + "/api/operator"
    data = json.dumps({"action": action}).encode("utf-8")
    req = urllib.request.Request(
        endpoint,
        data=data,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "X-Operator-Token": token,
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="ignore")
        try:
            err = json.loads(body).get("error", body)
        except Exception:
            err = body
        raise RuntimeError(f"HTTP {exc.code}: {err}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"无法连接本机控制台 ({endpoint}): {exc.reason}") from exc


def print_status(payload: dict) -> None:
    hw = payload.get("hardware") or {}
    st = hw.get("anchor_state", "UNKNOWN")
    mode = hw.get("control_mode", payload.get("backend", "unknown"))
    tilt = hw.get("tilt_deg", "--")
    pelv = payload.get("pelvis_z_cm", "--")
    last_act = payload.get("last_action", "")
    warn = payload.get("warning", "")
    print(f"  [状态] Anchor={st} | 模式={mode} | 机身倾角={tilt}° | 骨盆高度={pelv}cm")
    print(f"  [最近] {last_act}")
    if warn:
        print(f"  [提示] ⚠ {warn}")


def run_interactive(url: str, token: str) -> None:
    print("=" * 68)
    print("  Unitree G1 · 人工安全终端控制台 (Skydive 极简网页防护模式)")
    print("=" * 68)
    print("  [1 / p] ① 准备站立 (READY -> STANDING)")
    print("  [2 / s] ② 启用网页控制 (STANDING -> TRACKING，解锁 Skydive)")
    print("  [3 / o] ③ 安全稳站锁定 (TRACKING -> STANDING，保持 RL 平衡不摔倒)")
    print("  [4 / x] ⛔ 阻尼退出 STOP (Damp，无吊装请先人工扶稳！需输入 YES)")
    print("  [r]     刷新实时状态")
    print("  [q]     退出本终端工具（不影响机器人与网页服务运行）")
    print("-" * 68)

    try:
        print_status(call_operator(url, token, "status"))
    except Exception as exc:
        print(f"  [错误] {exc}")

    while True:
        try:
            cmd = input("\noperator> ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print("\n已退出人工终端工具（机器人保持当前状态）。")
            return

        if cmd in ("q", "quit", "exit"):
            print("已退出人工终端工具（机器人保持当前状态）。")
            return
        if cmd in ("", "r", "status"):
            action = "status"
        elif cmd in ("1", "p", "prepare"):
            action = "prepare"
        elif cmd in ("2", "s", "start"):
            action = "start"
        elif cmd in ("3", "o", "pause", "lock"):
            action = "pause"
        elif cmd in ("4", "x", "stop", "damp"):
            confirm = input("  ⚠ 警告：阻尼模式电机将卸力！无吊装时请务必先人工扶稳机身！输入 YES 确认: ").strip()
            if confirm != "YES":
                print("  已取消阻尼退出，机器人保持当前平衡状态。")
                continue
            action = "stop"
        else:
            print("  未知指令，请输入 1/2/3/4/r/q")
            continue

        try:
            res = call_operator(url, token, action)
            print_status(res)
        except Exception as exc:
            print(f"  [执行失败] {exc}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Unitree G1 Human Operator Lifecycle CLI")
    ap.add_argument("command", nargs="?", choices=("status", "prepare", "start", "pause", "stop"),
                    help="One-shot command (omit to open interactive menu)")
    ap.add_argument("--url", default="http://127.0.0.1:8765", help="Local server.py base URL")
    ap.add_argument("--token", default="", help="Override operator token (default: read .operator_token)")
    ap.add_argument("--yes", action="store_true", help="Confirm dangerous `stop` (Damp) in non-interactive mode")
    args = ap.parse_args()

    try:
        token = load_token(args.token)
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    if not args.command:
        run_interactive(args.url, token)
        return 0

    if args.command == "stop" and not args.yes:
        print("[BLOCKED] `stop` 会触发电机阻尼卸力，无吊装极易摔机！如已人工扶稳，请加 `--yes` 确认。", file=sys.stderr)
        return 2

    try:
        res = call_operator(args.url, token, args.command)
        print_status(res)
        return 0
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
