"""Minimal Python HTTP agent example for DexSkydive (works on both MuJoCo :8765 and Isaac Lab :8766).

Usage:
    # Against MuJoCo cockpit (:8765)
    python examples/agent_client.py --url http://127.0.0.1:8765 --engine mujoco

    # Against NVIDIA Isaac Lab RTX cockpit (:8766)
    python examples/agent_client.py --url http://127.0.0.1:8766 --engine isaac
"""
from __future__ import annotations

import argparse
from io import BytesIO
from typing import Any

import httpx
import numpy as np
from PIL import Image


class DexSkydiveClient:
    """Thin synchronous client covering synchronized RGB-D sensing, unified actions, and trace export."""

    def __init__(self, base_url: str, engine: str = "isaac", timeout: float = 15.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.engine = engine
        self._client = httpx.Client(base_url=self.base_url, timeout=timeout)

    def close(self) -> None:
        self._client.close()

    def get_state(self) -> dict[str, Any]:
        resp = self._client.get("/api/state")
        resp.raise_for_status()
        return resp.json()

    def get_prompt(self) -> str:
        resp = self._client.get("/api/prompt")
        resp.raise_for_status()
        return resp.text

    def get_rgbd(self, cam: str = "right_wrist") -> tuple[np.ndarray, np.ndarray]:
        """Fetch pixel-aligned RGB (H,W,3 uint8) and metric depth in meters (H,W float32)."""
        rgb_resp = self._client.get(f"/api/frame/{cam}")
        rgb_resp.raise_for_status()
        rgb = np.asarray(Image.open(BytesIO(rgb_resp.content)).convert("RGB"))

        depth_resp = self._client.get(f"/api/depth/{cam}")
        depth_resp.raise_for_status()
        depth_mm = np.asarray(Image.open(BytesIO(depth_resp.content)), dtype=np.uint16)
        depth_m = depth_mm.astype(np.float32) / 1000.0
        return rgb, depth_m

    def step(self, action: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        """Execute one unified `v2-unified` action across either MuJoCo or Isaac Lab."""
        endpoint = "/api/action" if self.engine == "mujoco" else "/api/cmd"
        body: dict[str, Any] = {"action": action, "payload": payload or {}}
        resp = self._client.post(endpoint, json=body)
        resp.raise_for_status()
        return resp.json()

    def get_trace(self) -> dict[str, Any]:
        resp = self._client.get("/api/trace")
        resp.raise_for_status()
        return resp.json()


def main() -> None:
    parser = argparse.ArgumentParser(description="Minimal DexSkydive Python agent demo")
    parser.add_argument("--url", default="http://127.0.0.1:8766", help="Cockpit base URL")
    parser.add_argument("--engine", default="isaac", choices=["isaac", "mujoco"])
    args = parser.parse_args()

    agent = DexSkydiveClient(args.url, engine=args.engine)
    try:
        state = agent.get_state()
        print("Connected:", state.get("engine"), "| spec:", state.get("action_spec_version"))

        # 1. Inspect onboard right-wrist RGB-D observation
        rgb, depth_m = agent.get_rgbd("right_wrist")
        valid = depth_m[depth_m > 0]
        med_cm = float(np.median(valid) * 100.0) if len(valid) > 0 else float("nan")
        print(f"right_wrist RGB={rgb.shape} | median depth={med_cm:.1f} cm")

        # 2. Switch to fine gear, run a synchronized 14-DoF dual-arm delta, and query GraspQP
        agent.step("1")
        st = agent.step(
            "bimanual_delta",
            payload={"left": [0.015, 0.0, 0.0], "right": [0.015, 0.0, -0.010]},
        )
        print("After bimanual_delta:", st.get("last_message"))

        st = agent.step("space")
        print("After GraspQP attempt:", st.get("last_message"))

        # 3. Export replayable episode trace
        trace = agent.get_trace()
        print("Exported sanitized trace steps:", len(trace.get("action_log", [])))
    finally:
        agent.close()


if __name__ == "__main__":
    main()
