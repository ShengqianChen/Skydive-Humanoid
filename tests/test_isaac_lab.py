"""CPU regression tests for Isaac Lab command bridge, undo/hold, causal milestones, replay, and grasp verification."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient
from scipy.spatial.transform import Rotation

from conftest import load_lab_env_module, make_fake_isaac_env
from dex_skydive.action_spec import ACTION_SPEC_VERSION
from dex_skydive.isaac_lab import web_server
from dex_skydive.robot import SIDES


@pytest.mark.parametrize("status", [200, 500, 504])
def test_isaac_command_never_returns_unrelated_state(monkeypatch, status):
    bridge = web_server.LabBridge()
    bridge.publish({"step": 0}, "", trace={"engine": "isaac_lab", "mode_id": "standard", "seed": 0, "action_log": []})
    captured: list[dict] = []

    def submit(cmd):
        captured.append(cmd)
        assert cmd["action"] == " "
        if status == 200:
            cmd["result"] = {"step": 1}
        if status != 504:
            cmd["done"].set()

    monkeypatch.setattr(web_server, "COMMAND_TIMEOUT_S", 0.01)
    monkeypatch.setattr(bridge.cmd_q, "put", submit)
    with TestClient(web_server.build_fastapi(bridge)) as client:
        response = client.post("/api/cmd", json={"action": " "})
        assert response.status_code == status
        if status == 200:
            assert response.json() == {"step": 1}
        if status == 504:
            assert captured[0]["cancelled"].is_set() is True
        tr = client.get("/api/trace")
        assert tr.status_code == 200
        assert tr.json()["engine"] == "isaac_lab"


def test_isaac_undo_preserves_hold_and_esc_locks_measured_joints(monkeypatch):
    lab_mod = load_lab_env_module(monkeypatch)
    env = make_fake_isaac_env(lab_mod)

    q_lock = np.linspace(0.2, 0.8, 22)
    env.slip_guard_active["right"] = True
    env.locked_hand_q["right"] = q_lock.copy()
    env.solver_ok["right"] = True
    env.contact_ok["right"] = True
    env.holding["right"] = True
    env.held_object["right"] = "orange_cube"
    env.hand_q_cmd["right"] = q_lock.copy()

    env.execute_command("w")
    env.execute_command("p")
    assert env.slip_guard_active["right"] is True
    assert env.holding["right"] is True
    assert env.held_object["right"] == "orange_cube"
    np.testing.assert_allclose(env.hand_q_cmd["right"], q_lock)

    env.arm_q_cmd["right"] = np.full(7, 1.25)
    env.robot.data.joint_pos._arr[0, env.arm_idx["right"]] = np.full(7, 0.35)
    env.hand_q_cmd["left"] = np.full(22, 0.90)
    env.robot.data.joint_pos._arr[0, env.hand_idx["left"]] = np.full(22, 0.12)

    env.execute_command("esc")
    np.testing.assert_allclose(env.arm_q_cmd["right"], 0.35)
    np.testing.assert_allclose(env.hand_q_cmd["left"], 0.12)
    np.testing.assert_allclose(env.hand_q_cmd["right"], q_lock)


def test_isaac_strict_causal_milestones_and_replayable_trace(monkeypatch):
    lab_mod = load_lab_env_module(monkeypatch)
    env = make_fake_isaac_env(lab_mod)

    tray_x_closed = float(env.DRAWER_POS[0]) - 0.004
    tray_y = float(env.DRAWER_POS[1])
    env.objects["orange_cube"].data.root_pos_w._arr[0] = [tray_x_closed, tray_y, 0.045]
    ev_a = env._evaluate_milestones(dt=0.20)
    assert ev_a["m1_opened"] is False
    assert ev_a["m2_latched"] is False
    assert ev_a["m2_sorted"] is False
    assert ev_a["m3_closed"] is False

    env.drawer.data.joint_pos._arr[0, 0] = 0.16
    tray_x_open = float(env.DRAWER_POS[0]) - 0.004 - 0.16
    env.objects["orange_cube"].data.root_pos_w._arr[0] = [tray_x_open, tray_y, 0.045]
    env.robot.data.body_pos_w._arr[0, 5] = [tray_x_open, tray_y, 0.045]
    ev_b = env._evaluate_milestones(dt=0.20)
    assert ev_b["m1_opened"] is True
    assert ev_b["targets_released"] is False
    assert ev_b["m2_latched"] is False

    env.robot.data.body_pos_w._arr[0, 5:10] = [0.45, -0.05, 0.30]
    env.objects["gray_cube"].data.root_pos_w._arr[0] = [0.52, -0.16, 0.300]
    ev_c1 = env._evaluate_milestones(dt=0.20)
    assert ev_c1["targets_released"] is True
    assert ev_c1["distractors_safe"] is False
    assert ev_c1["m2_latched"] is False

    env.objects["gray_cube"].data.root_pos_w._arr[0] = [0.52, -0.16, -0.40]
    ev_c2 = env._evaluate_milestones(dt=0.20)
    assert ev_c2["distractors_safe"] is False
    assert ev_c2["m2_sorted"] is False

    env.objects["gray_cube"].data.root_pos_w._arr[0] = [0.52, -0.16, 0.024]
    env.objects["orange_cube"].data.root_lin_vel_w._arr[0] = [0.30, 0.0, 0.0]
    env._evaluate_milestones(dt=0.20)
    env.drawer.data.joint_pos._arr[0, 0] = 0.015
    env.objects["orange_cube"].data.root_pos_w._arr[0] = [float(env.DRAWER_POS[0]) - 0.004 - 0.015, tray_y, 0.045]
    env.objects["orange_cube"].data.root_lin_vel_w._arr[0] = [0.0, 0.0, 0.0]
    ev_c3 = env._evaluate_milestones(dt=0.30)
    assert ev_c3["m2_latched"] is False
    assert ev_c3["m3_closed"] is False
    assert env.success is False

    env.drawer.data.joint_pos._arr[0, 0] = 0.16
    env.objects["orange_cube"].data.root_pos_w._arr[0] = [tray_x_open, tray_y, 0.045]
    for _ in range(3):
        ev_d = env._evaluate_milestones(dt=0.05)
    assert ev_d["m2_latched"] is True
    assert ev_d["m2_sorted"] is True
    assert ev_d["m3_closed"] is False

    # Pulling target back out revokes M2 latch
    env.objects["orange_cube"].data.root_pos_w._arr[0] = [0.45, -0.05, 0.024]
    ev_out = env._evaluate_milestones(dt=0.05)
    assert ev_out["m2_latched"] is False
    assert ev_out["m2_sorted"] is False
    env.objects["orange_cube"].data.root_pos_w._arr[0] = [tray_x_open, tray_y, 0.045]
    env.objects["orange_cube"].data.root_lin_vel_w._arr[0] = [0.30, 0.0, 0.0]
    env._evaluate_milestones(dt=0.05)
    env.drawer.data.joint_pos._arr[0, 0] = 0.015
    env.objects["orange_cube"].data.root_pos_w._arr[0] = [float(env.DRAWER_POS[0]) - 0.004 - 0.015, tray_y, 0.045]
    env.objects["orange_cube"].data.root_lin_vel_w._arr[0] = [0.0, 0.0, 0.0]
    ev_cheat = env._evaluate_milestones(dt=0.20)
    assert ev_cheat["m2_latched"] is False
    assert env.success is False

    # Re-earn M2 cleanly in open drawer, then close -> SUCCESS
    env.drawer.data.joint_pos._arr[0, 0] = 0.16
    env.objects["orange_cube"].data.root_pos_w._arr[0] = [tray_x_open, tray_y, 0.045]
    for _ in range(3):
        env._evaluate_milestones(dt=0.05)
    env.drawer.data.joint_pos._arr[0, 0] = 0.015
    env.objects["orange_cube"].data.root_pos_w._arr[0] = [float(env.DRAWER_POS[0]) - 0.004 - 0.015, tray_y, 0.045]
    ev_e = env._evaluate_milestones(dt=0.05)
    assert ev_e["m3_closed"] is True
    assert env.success is True

    # API trace & state boundary: neither get_state() nor default export_trace() exposes grader GT coordinates!
    assert "objects_xyz_mm" not in env.get_state()
    assert "grader" not in env.export_trace()
    assert "objects_xyz_mm" in env.get_grader_state()
    assert "objects_xyz_mm" in env.export_grader_trace()["grader"]

    env_orig = make_fake_isaac_env(lab_mod)
    for act, val, pay in (
        ("preset", None, {"preset": "pinch"}),
        ("select_side", None, {"side": "left"}),
        ("1", None, None),
        ("tab", None, None),
        ("n", None, None),
        ("bimanual_delta", None, {"left": [0.01, 0.0, 0.01], "right": [-0.01, 0.0, 0.0]}),
        ("p", None, None),
        ("select_finger", None, {"finger": "TH"}),
    ):
        env_orig.execute_command(act, val, payload=pay)
    trace = env_orig.export_trace()

    env_replay = make_fake_isaac_env(lab_mod)
    for row in trace["action_log"]:
        st_r = env_replay.execute_command(row["action"], row.get("value"), payload=row.get("payload"))
        assert "未知指令" not in st_r["last_message"]
    assert env_replay.preset == env_orig.preset
    assert env_replay.control_mode == env_orig.control_mode
    assert env_replay.active_side == env_orig.active_side
    assert env_replay.gear == env_orig.gear
    assert env_replay.frame_mode == env_orig.frame_mode
    assert env_replay.selected_finger == env_orig.selected_finger
    for sd in SIDES:
        np.testing.assert_allclose(env_replay.target_pos[sd], env_orig.target_pos[sd])


def test_isaac_single_arm_bimanual_action_undo_restores_both_arms(monkeypatch):
    lab_mod = load_lab_env_module(monkeypatch)
    env = make_fake_isaac_env(lab_mod)
    assert env.control_mode == "right"

    pL0, pR0 = env.target_pos["left"].copy(), env.target_pos["right"].copy()
    env.execute_command("n")
    assert env.target_pos["left"][1] == pytest.approx(pL0[1] - 0.0125)
    assert env.target_pos["right"][1] == pytest.approx(pR0[1] + 0.0125)
    env.execute_command("p")
    np.testing.assert_allclose(env.target_pos["left"], pL0)
    np.testing.assert_allclose(env.target_pos["right"], pR0)

    env.execute_command("bimanual_delta", payload={"left": [0.01, -0.02, 0.0], "right": [-0.01, 0.02, 0.0]})
    env.execute_command("p")
    np.testing.assert_allclose(env.target_pos["left"], pL0)
    np.testing.assert_allclose(env.target_pos["right"], pR0)


def test_isaac_cross_reset_trace_replay_exact_parity(monkeypatch):
    lab_mod = load_lab_env_module(monkeypatch)

    def _attach_light_reset(env):
        init_pos = {s: env.target_pos[s].copy() for s in SIDES}

        def _light_reset(seed=None, mode=None):
            if seed is not None:
                env.seed = int(seed)
            if mode is not None and mode in lab_mod.MODES:
                env.mode_id = mode
            env.control_mode = "right"
            env.active_side = "right"
            env.gear = "std"
            env.frame_mode = "world"
            env.selected_finger = "FF"
            for s in SIDES:
                env.target_pos[s] = init_pos[s].copy()
                env.target_rot[s] = Rotation.identity()
                env.preset[s] = "open"
                env.curl[s] = 0.05
            env.undo_stack.clear()
            env.step_count = 0
            env.action_log = [
                {
                    "step": 0,
                    "t": 0.0,
                    "action": "reset",
                    "value": env.mode_id,
                    "seed": env.seed,
                    "payload": {
                        "mode": env.mode_id,
                        "seed": env.seed,
                        "gear": env.gear,
                        "frame_mode": env.frame_mode,
                        "selected_finger": env.selected_finger,
                        "control_mode": env.control_mode,
                        "active_side": env.active_side,
                    },
                }
            ]

        env.reset = _light_reset
        return env

    env_orig = _attach_light_reset(make_fake_isaac_env(lab_mod))
    env_orig.execute_command("3")
    env_orig.execute_command("tab")
    env_orig.execute_command("finger", "TH")
    env_orig.execute_command("mode", "dual_sort")
    env_orig.execute_command("w")
    assert (env_orig.mode_id, env_orig.gear, env_orig.frame_mode, env_orig.selected_finger) == (
        "dual_sort", "std", "world", "FF"
    )
    trace = env_orig.export_trace()

    env_replay = _attach_light_reset(make_fake_isaac_env(lab_mod))
    for row in trace["action_log"]:
        env_replay.execute_command(row["action"], row.get("value"), payload=row.get("payload"))
    assert env_replay.mode_id == env_orig.mode_id
    assert env_replay.seed == env_orig.seed
    assert env_replay.gear == env_orig.gear
    assert env_replay.frame_mode == env_orig.frame_mode
    assert env_replay.selected_finger == env_orig.selected_finger
    np.testing.assert_allclose(env_replay.target_pos["right"], env_orig.target_pos["right"])


def test_isaac_synchronized_bimanual_mode_span_and_delta(monkeypatch):
    lab_mod = load_lab_env_module(monkeypatch)
    env = make_fake_isaac_env(lab_mod)

    st_both = env.execute_command("\\")
    assert st_both["control_mode"] == "both"
    assert st_both["action_spec_version"] == ACTION_SPEC_VERSION

    pL0, pR0 = env.target_pos["left"].copy(), env.target_pos["right"].copy()
    st_w = env.execute_command("w")
    assert env.target_pos["left"][0] == pytest.approx(pL0[0] + 0.025)
    assert env.target_pos["right"][0] == pytest.approx(pR0[0] + 0.025)
    assert st_w["bimanual_used"] is True

    yL0, yR0 = env.target_pos["left"][1], env.target_pos["right"][1]
    env.execute_command("n")
    assert env.target_pos["left"][1] == pytest.approx(yL0 - 0.0125)
    assert env.target_pos["right"][1] == pytest.approx(yR0 + 0.0125)
    env.execute_command("m")
    assert env.target_pos["left"][1] == pytest.approx(yL0)
    assert env.target_pos["right"][1] == pytest.approx(yR0)

    pL1, pR1 = env.target_pos["left"].copy(), env.target_pos["right"].copy()
    env.execute_command("bimanual_delta", payload={"left": [0.01, 0.0, 0.02], "right": [-0.01, -0.01, 0.0]})
    assert env.target_pos["left"][0] == pytest.approx(pL1[0] + 0.01)
    assert env.target_pos["left"][2] == pytest.approx(pL1[2] + 0.02)
    assert env.target_pos["right"][0] == pytest.approx(pR1[0] - 0.01)
    assert env.target_pos["right"][1] == pytest.approx(pR1[1] - 0.01)

    env.execute_command("p")
    np.testing.assert_allclose(env.target_pos["left"], pL1)
    np.testing.assert_allclose(env.target_pos["right"], pR1)


@pytest.mark.parametrize("preset_name", ["power", "hook"])
def test_isaac_grasp_contact_verification_and_drop_detection(monkeypatch, preset_name):
    lab_mod = load_lab_env_module(monkeypatch)
    env = make_fake_isaac_env(lab_mod)
    env.preset["right"] = preset_name

    perceived_pts = np.array(
        [
            [0.45, -0.05 - 0.023, 0.024],
            [0.45, -0.05 + 0.023, 0.024],
            [0.45, -0.05, 0.046],
        ],
        dtype=np.float64,
    )
    q_dummy = np.zeros(22, dtype=np.float64)
    env.hand_cerebellum.solve_grasp_from_rgbd.return_value = SimpleNamespace(
        success=True,
        target_object="RGB-D感知目标(180点)",
        q_pregrasp=q_dummy,
        q_contact=q_dummy,
        q_hold=q_dummy,
        e_fc=0.06,
        e_dis_mm=1.1,
        e_pen_mm=0.0,
        solve_ms=55.0,
        perception_ms=8.0,
        perceived_points_w=perceived_pts,
        message="ok",
    )

    env.robot.data.body_pos_w._arr[0, 5] = [0.42, -0.05, 0.25]
    env.robot.data.body_pos_w._arr[0, 6] = [0.48, -0.05, 0.25]
    env.hand_contact_sensors["right"].data.net_forces_w._arr[:] = 0.0
    msg = env.smart_grasp("right")
    assert env.solver_ok["right"] is True
    assert env.contact_ok["right"] is False
    assert env.holding["right"] is False
    assert "未检测到有效物理触觉接触" in msg

    env.robot.data.body_pos_w._arr[0, 5] = [0.20, 0.20, 0.25]
    env.robot.data.body_pos_w._arr[0, 6] = [0.20, 0.25, 0.25]
    env.robot.data.body_pos_w._arr[0, 7] = [0.20, 0.30, 0.25]
    env.robot.data.body_pos_w._arr[0, 8] = [0.45, -0.05 - 0.023, 0.024]
    env.robot.data.body_pos_w._arr[0, 9] = [0.45, -0.05 + 0.023, 0.024]
    env.hand_contact_sensors["right"].data.net_forces_w._arr[:] = 0.0
    env.hand_contact_sensors["right"].data.net_forces_w._arr[0, 0] = [0.0, +1.2, 0.2]
    env.hand_contact_sensors["right"].data.net_forces_w._arr[0, 1] = [0.0, -1.2, 0.2]
    msg_disjoint = env.smart_grasp("right")
    assert env.holding["right"] is False
    assert "交集=[]" in msg_disjoint

    if preset_name != "hook":
        env.robot.data.body_pos_w._arr[0, 5] = [0.45, -0.050 - 0.008, 0.024]
        env.robot.data.body_pos_w._arr[0, 6] = [0.45, -0.050 + 0.008, 0.024]
        env.robot.data.body_pos_w._arr[0, 7] = [0.45, -0.050 + 0.056, 0.024]
        env.robot.data.body_pos_w._arr[0, 8] = [0.20, 0.20, 0.25]
        env.robot.data.body_pos_w._arr[0, 9] = [0.20, 0.25, 0.25]
        env.hand_contact_sensors["right"].data.net_forces_w._arr[:] = 0.0
        env.hand_contact_sensors["right"].data.net_forces_w._arr[0, 0] = [0.0, +1.2, 0.2]
        env.hand_contact_sensors["right"].data.net_forces_w._arr[0, 1] = [0.0, -1.2, 0.2]
        env.smart_grasp("right")
        assert env.holding["right"] is False

        env.slip_guard_active["right"] = True
        env.holding["right"] = True
        env.locked_hand_q["right"] = np.zeros(22)
        for _ in range(env.DROP_CONTACT_LOSS_STEPS + 2):
            env._tick_slip_guard()
        assert env.slip_guard_active["right"] is False
        assert env.holding["right"] is False

    env.target_pos["right"] = np.array([0.45, -0.05, 0.05])
    env.robot.data.body_pos_w._arr[0, 5] = [0.45, -0.05 - 0.028, 0.024]
    env.robot.data.body_pos_w._arr[0, 6] = [0.45, -0.05 + 0.028, 0.024]
    env.hand_contact_sensors["right"].data.net_forces_w._arr[:] = 0.0
    env.hand_contact_sensors["right"].data.net_forces_w._arr[0, 0] = [0.0, +1.2, 0.2]
    env.hand_contact_sensors["right"].data.net_forces_w._arr[0, 1] = [0.0, -1.2, 0.2]
    msg_ok = env.smart_grasp("right")
    assert env.holding["right"] is True
    assert env.slip_guard_active["right"] is True
    assert "RGB-D 力封闭抓稳" in msg_ok

    env.hand_contact_sensors["right"].data.net_forces_w._arr[:] = 0.0
    if preset_name != "hook":
        env.hand_contact_sensors["right"].data.net_forces_w._arr[0, 4] = [0.0, 0.15, 0.0]
    for _ in range(env.DROP_CONTACT_LOSS_STEPS + 1):
        env._tick_slip_guard()
    assert env.slip_guard_active["right"] is False
    assert env.holding["right"] is False
    assert env.contact_ok["right"] is False
    assert env.held_object["right"] is None


def test_isaac_api_trace_strips_grader_and_never_leaks_objects_xyz(monkeypatch):
    bridge = web_server.LabBridge()
    # Even if a caller publishes a dict containing `grader`, HTTP `/api/trace` must strip it!
    bridge.publish(
        {"step": 1},
        "",
        trace={
            "engine": "isaac_lab",
            "mode_id": "standard",
            "seed": 0,
            "action_log": [{"step": 0, "action": "reset"}],
            "grader": {"objects_xyz_mm": {"orange_cube": [450.0, -50.0, 24.0]}},
        },
    )
    with TestClient(web_server.build_fastapi(bridge)) as client:
        resp = client.get("/api/trace")
        assert resp.status_code == 200
        body = resp.json()
        assert "grader" not in body
        assert "objects_xyz_mm" not in resp.text


def test_isaac_invalid_seed_preserves_state_and_subsequent_reset(monkeypatch):
    lab_mod = load_lab_env_module(monkeypatch)
    env = make_fake_isaac_env(lab_mod)
    env.seed = 3
    env.mode_id = "standard"

    with pytest.raises(ValueError):
        env.reset(seed=-1)
    assert env.seed == 3
    assert env.mode_id == "standard"

    st_bad = env.execute_command("reset", payload={"seed": -1})
    assert "参数无效" in st_bad["last_message"]
    assert env.seed == 3
    assert env.last_cmd_moved is False


def test_isaac_unknown_command_preserves_used_sides_and_full_undo_stack(monkeypatch):
    lab_mod = load_lab_env_module(monkeypatch)
    env = make_fake_isaac_env(lab_mod)

    # Fill undo stack to its 25-entry cap using right arm only
    for _ in range(25):
        env.execute_command("w")
    assert len(env.undo_stack) == 25
    assert env.used_sides == {"right"}
    step_before = env.step_count

    # Switch to left arm and send an unknown command -> MUST NOT pollute used_sides, bimanual_used, or undo_stack!
    env.execute_command("[")
    st_bad = env.execute_command("bad_cmd")
    assert "未知指令" in st_bad["last_message"]
    assert env.used_sides == {"right"}
    assert st_bad["bimanual_used"] is False
    assert len(env.undo_stack) == 25
    assert env.step_count == step_before


def test_isaac_long_episode_trace_exceeds_400_without_truncation(monkeypatch):
    lab_mod = load_lab_env_module(monkeypatch)
    env = make_fake_isaac_env(lab_mod)
    env.action_log.append({"step": 0, "t": 0.0, "action": "reset", "value": "standard", "payload": {"mode": "standard", "seed": 0}})

    env.execute_command("3")  # fast gear
    for i in range(420):
        env.execute_command("tab" if i % 2 == 0 else "3")

    trace = env.export_trace()
    assert len(trace["action_log"]) == 422  # reset + gear 3 + 420 commands (not truncated at 400!)
    assert trace["action_log"][0]["action"] == "reset"
    assert trace["action_log"][1]["action"] == "3"

    env_replay = make_fake_isaac_env(lab_mod)
    for row in trace["action_log"][1:]:
        env_replay.execute_command(row["action"], row.get("value"), payload=row.get("payload"))
    assert env_replay.gear == "fast"
    assert env_replay.frame_mode == env.frame_mode


def test_isaac_cross_engine_aliases_command_ok_and_frontend_keymap(monkeypatch):
    from pathlib import Path

    lab_mod = load_lab_env_module(monkeypatch)
    env = make_fake_isaac_env(lab_mod)

    # Shared aliases including MuJoCo's historical `graspqp_grasp` and `release`
    st_rel = env.execute_command("release")
    assert st_rel["command_ok"] is True
    assert env.action_log[-1]["action"] == "c"

    st_bad = env.execute_command("nonexistent_action")
    assert st_bad["command_ok"] is False

    st_bad_fg = env.execute_command("select_finger", payload={"finger": "NOPE"})
    assert st_bad_fg["command_ok"] is False

    html = (Path(__file__).resolve().parents[1] / "src/dex_skydive/isaac_lab/static/index.html").read_text(encoding="utf-8")
    for k in ('"f"', '"g"', '"r"', '"t"'):
        assert k in html
    assert 'send("reset", "next")' not in html


def test_atomic_grader_trace_writer_preserves_same_seed_episodes(tmp_path):
    import json

    from dex_skydive.action_spec import GraderTraceWriter

    writer = GraderTraceWriter(tmp_path, prefix="grader_isaac")
    p1 = writer.write({"mode_id": "standard", "seed": 0, "step_count": 1, "grader": {"success": False}}, new_episode=True)
    p1_upd = writer.write({"mode_id": "standard", "seed": 0, "step_count": 2, "grader": {"success": True}}, new_episode=False)
    p2 = writer.write({"mode_id": "standard", "seed": 0, "step_count": 0, "grader": {"success": False}}, new_episode=True)

    assert p1 is not None and p2 is not None
    assert p1 == p1_upd
    assert p1 != p2
    assert json.loads(p1.read_text(encoding="utf-8"))["step_count"] == 2
    assert json.loads(p2.read_text(encoding="utf-8"))["step_count"] == 0
    assert list(tmp_path.glob("*.tmp")) == []
