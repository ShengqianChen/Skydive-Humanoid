"""Minimal zero-extra-dependency Python HTTP agent example for DexSkydive.

Works out of the box after `pip install -e .` (uses only stdlib `urllib` + `numpy` + `Pillow`),
against BOTH MuJoCo (:8765) and NVIDIA Isaac Lab RTX (:8766).

Usage:
    # Against MuJoCo cockpit (:8765)
    python examples/agent_client.py --url http://127.0.0.1:8765 --engine mujoco

    # Against NVIDIA Isaac Lab RTX cockpit (:8766)
    python examples/agent_client.py --url http://127.0.0.1:8766 --engine isaac
"""
from __future__ import annotations

import argparse
import json
import urllib.request
from io import BytesIO
from typing import Any

import numpy as np
from PIL import Image


class DexSkydiveClient:
    """Thin synchronous client covering synchronized RGB-D sensing, unified actions, and trace export."""

    def __init__(self, base_url: str, engine: str = "isaac", timeout: float = 15.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.engine = engine
        self.timeout = float(timeout)

    def close(self) -> None:
        return None

    def _request(self, method: str, path: str, body: dict[str, Any] | None = None) -> bytes:
        url = f"{self.base_url}{path}"
        data = None if body is None else json.dumps(body).encode("utf-8")
        headers = {"Content-Type": "application/json"} if data is not None else {}
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return resp.read()

    def get_state(self) -> dict[str, Any]:
        return json.loads(self._request("GET", "/api/state").decode("utf-8"))

    def get_prompt(self) -> str:
        return self._request("GET", "/api/prompt").decode("utf-8")

    def get_rgbd(self, cam: str = "right_wrist") -> tuple[np.ndarray, np.ndarray]:
        """Fetch pixel-aligned RGB (H,W,3 uint8) and metric depth in meters (H,W float32)."""
        rgb_bytes = self._request("GET", f"/api/frame/{cam}")
        rgb = np.asarray(Image.open(BytesIO(rgb_bytes)).convert("RGB"))

        depth_bytes = self._request("GET", f"/api/depth/{cam}")
        depth_mm = np.asarray(Image.open(BytesIO(depth_bytes)), dtype=np.uint16)
        depth_m = depth_mm.astype(np.float32) / 1000.0
        return rgb, depth_m

    def step(self, action: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        """Execute one unified `v2-unified` action across either MuJoCo or Isaac Lab."""
        endpoint = "/api/action" if self.engine == "mujoco" else "/api/cmd"
        body: dict[str, Any] = {"action": action, "payload": payload or {}}
        return json.loads(self._request("POST", endpoint, body=body).decode("utf-8"))

    def get_trace(self) -> dict[str, Any]:
        return json.loads(self._request("GET", "/api/trace").decode("utf-8"))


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
        print("After bimanual_delta:", st.get("last_message"), "| ok:", st.get("command_ok"))

        st = agent.step("space")
        print("After GraspQP attempt:", st.get("last_message"))

        # 3. Export replayable episode trace
        trace = agent.get_trace()
        print("Exported sanitized trace steps:", len(trace.get("action_log", [])))
    finally:
        agent.close()


if __name__ == "__main__":
    main()
