"""H2 registry and full MuJoCo / GraspQP integration tests."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from dex_skydive.envs.registry import create_task, list_tasks
from dex_skydive.robot import DEFAULT_H2_DESC_DIR, DEFAULT_SHARPA_WAVE01_DIR
from dex_skydive.web.server import create_app


def test_task_registry_contains_first_release_tasks():
    ids = {t["task_id"] for t in list_tasks()}
    assert {"stand_pin", "pick_place"}.issubset(ids)


@pytest.fixture
def h2_assets():
    if not (Path(DEFAULT_H2_DESC_DIR) / "H2.urdf").is_file() or not Path(DEFAULT_SHARPA_WAVE01_DIR).is_dir():
        pytest.skip(f"Full simulation requires H2 ({DEFAULT_H2_DESC_DIR}) and wave_01 ({DEFAULT_SHARPA_WAVE01_DIR}) assets")


@pytest.mark.parametrize("task_id", ["stand_pin", "pick_place"])
def test_env_compile_reset_and_render(task_id: str, h2_assets):
    env = create_task(task_id=task_id, seed=0, render_width=240, render_height=180)
    try:
        st = env.state()
        assert st["task_id"] == task_id
        assert st["success"] is False
        assert set(st["contacts"].keys()) == {"TH", "FF", "MF", "RF", "LF"}

        frames, depths = env.render_rgbd(jpeg_quality=75)
        assert set(frames.keys()) == {
            "rgbd",
            "ego", "ego_depth",
            "left_wrist", "left_wrist_depth",
            "right_wrist", "right_wrist_depth",
        }
        for cam, data in frames.items():
            assert len(data) > 1500, f"Camera {cam} frame suspiciously small"
            assert data[:2] == b"\xff\xd8", f"Camera {cam} not JPEG"
        assert set(depths.keys()) == {"ego", "left_wrist", "right_wrist"}
        for cam, png in depths.items():
            assert png[:8] == b"\x89PNG\r\n\x1a\n", f"Depth {cam} not PNG"
    finally:
        env.close()


def test_layered_control_directions_and_undo(h2_assets):
    env = create_task("stand_pin", seed=0, render_width=160, render_height=120)
    try:
        p0 = np.array(env.state()["controller"]["pos_xyz_mm"])

        # Gear 2 = 25mm: W (+X), D (-Y), E (+Z)
        st_w = env.apply_command("w")
        p_w = np.array(st_w["controller"]["pos_xyz_mm"])
        assert p_w[0] - p0[0] > 12.0

        st_d = env.apply_command("d")
        p_d = np.array(st_d["controller"]["pos_xyz_mm"])
        assert p_d[1] - p_w[1] < -12.0

        st_e = env.apply_command("e")
        p_e = np.array(st_e["controller"]["pos_xyz_mm"])
        assert p_e[2] - p_d[2] > 12.0

        # Synchronized bimanual mode (`\`) + symmetric span (`n`/`m`) + 14-DoF QP-IK telemetry
        st_both = env.apply_command("\\")
        assert st_both["control_mode"] == "both"
        both0 = st_both["controller"]["both_pos_xyz_mm"]
        st_n = env.apply_command("n")
        both1 = st_n["controller"]["both_pos_xyz_mm"]
        assert both1["left"][1] < both0["left"][1] - 4.0
        assert both1["right"][1] > both0["right"][1] + 4.0
        assert st_n["ik_status"]["solver"] == "bimanual_qp_ik_14dof"
        env.apply_command("]")

        # Synergy preset + curl + single finger trim
        st_p = env.apply_command("7")
        assert st_p["controller"]["preset"] == "pinch"
        c0 = st_p["controller"]["curl_pct"]
        st_x = env.apply_command("x")
        assert st_x["controller"]["curl_pct"] > c0

        # Undo restores previous curl
        st_u = env.apply_command("p")
        assert pytest.approx(st_u["controller"]["curl_pct"], abs=1e-3) == c0

        # Finger selection & trim
        env.apply_command("select_finger", {"finger": "TH"})
        st_trim = env.apply_command("g")
        assert st_trim["controller"]["selected_finger"] == "TH"

        # Hold preserves current measured pose without crashing
        st_hold = env.apply_command("esc")
        assert "Hold" in st_hold["last_message"]

        cb = st_hold["cerebellum"]
        assert "GraspQP" in cb["solver"]
        assert cb["active_side"] == "right"
        assert set(cb["slip_guard_both"]) == {"left", "right"}

        arm_targets = {side: q.copy() for side, q in env.controller.arm_target_q.items()}
        st_sp = env.apply_command("space")
        assert "GraspQP" in st_sp["last_message"]
        for side, q in arm_targets.items():
            np.testing.assert_array_equal(env.controller.arm_target_q[side], q)
        assert "手腕" in env.apply_command("v")["last_message"]
        assert "松手" in env.apply_command("c")["last_message"]
    finally:
        env.close()


def test_fastapi_endpoints_and_task_switching(h2_assets):
    app = create_app(
        task_id="stand_pin",
        seed=0,
        render_width=240,
        render_height=180,
        target_fps=10.0,
        live_physics=False,
    )
    with TestClient(app) as client:
        r = client.get("/")
        assert r.status_code == 200
        assert "Unitree H2 + Dual Sharpa" in r.text

        tasks = client.get("/api/tasks").json()["tasks"]
        assert len(tasks) >= 2

        st = client.get("/api/state").json()
        assert st["task_id"] == "stand_pin"

        # Execute action
        st2 = client.post("/api/action", json={"action": "w"}).json()
        assert st2["step_count"] == 1

        # Fetch composite sheet, single RGB/Depth frames, and raw 16-bit mm Depth PNG
        for cam in ("rgbd", "ego", "ego_depth", "left_wrist", "left_wrist_depth", "right_wrist", "right_wrist_depth"):
            f = client.get(f"/api/frame/{cam}")
            assert f.status_code == 200
            assert f.headers["content-type"] == "image/jpeg"
            assert f.content[:2] == b"\xff\xd8"
        for base in ("ego", "left_wrist", "right_wrist"):
            d = client.get(f"/api/depth/{base}")
            assert d.status_code == 200
            assert d.headers["content-type"] == "image/png"
            assert d.content[:8] == b"\x89PNG\r\n\x1a\n"

        # Switch to pick_place
        st3 = client.post("/api/reset", json={"task_id": "pick_place", "seed": 1}).json()
        assert st3["task_id"] == "pick_place"
        assert st3["seed"] == 1

        # Skydive prompt & trace export
        prompt_text = client.get("/api/prompt").text
        assert "Sharpa" in prompt_text
        trace = client.get("/api/trace").json()
        assert trace["task_id"] == "pick_place"
