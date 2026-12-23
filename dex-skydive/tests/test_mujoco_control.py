"""CPU regression tests for MuJoCo bimanual control, grasp authenticity, settle timing, and web session safety."""
from __future__ import annotations

import threading
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
from fastapi.testclient import TestClient

from dex_skydive.action_spec import ACTION_SPEC_VERSION
from dex_skydive.core import session
from dex_skydive.robot import SIDES
from dex_skydive.web.server import create_app


@pytest.mark.parametrize("key,side,other", [("[", "left", "right"), ("]", "right", "left")])
def test_active_arm_and_fixed_wrist(task, key, side, other):
    ctrl = task.controller
    task.apply_command(key)
    other_q = ctrl.arm_target_q[other].copy()
    x0 = ctrl.target_pos[side][0]
    task.apply_command("w")
    assert ctrl.target_pos[side][0] == pytest.approx(x0 + 0.025)
    np.testing.assert_array_equal(ctrl.arm_target_q[other], other_q)
    arm_q = ctrl.arm_target_q[side].copy()
    assert task.apply_command(" ")["last_message"] == "out of reach"
    assert task.cerebellum.dual_graspqp.solve_grasp_from_rgbd.call_args.kwargs["side"] == side
    np.testing.assert_array_equal(ctrl.arm_target_q[side], arm_q)
    np.testing.assert_array_equal(ctrl.arm_target_q[other], other_q)


def test_mujoco_synchronized_bimanual_mode_span_and_inplace_release(task):
    ctrl = task.controller
    st_both = task.apply_command("\\")
    assert st_both["control_mode"] == "both"
    assert st_both["action_spec_version"] == ACTION_SPEC_VERSION

    pL0, pR0 = ctrl.target_pos["left"].copy(), ctrl.target_pos["right"].copy()
    task.apply_command("w")
    assert ctrl.target_pos["left"][0] == pytest.approx(pL0[0] + 0.025, abs=1e-4)
    assert ctrl.target_pos["right"][0] == pytest.approx(pR0[0] + 0.025, abs=1e-4)

    yL0, yR0 = ctrl.target_pos["left"][1], ctrl.target_pos["right"][1]
    task.apply_command("n")
    assert ctrl.target_pos["left"][1] == pytest.approx(yL0 - 0.0125, abs=1e-4)
    assert ctrl.target_pos["right"][1] == pytest.approx(yR0 + 0.0125, abs=1e-4)
    task.apply_command("m")
    assert ctrl.target_pos["left"][1] == pytest.approx(yL0, abs=1e-4)
    assert ctrl.target_pos["right"][1] == pytest.approx(yR0, abs=1e-4)

    pL1, pR1 = ctrl.target_pos["left"].copy(), ctrl.target_pos["right"].copy()
    task.apply_command("bimanual_delta", {"left": [0.010, 0.0, 0.015], "right": [-0.010, 0.0, -0.010]})
    assert ctrl.target_pos["left"][0] == pytest.approx(pL1[0] + 0.010, abs=1e-4)
    assert ctrl.target_pos["left"][2] == pytest.approx(pL1[2] + 0.015, abs=1e-4)
    assert ctrl.target_pos["right"][0] == pytest.approx(pR1[0] - 0.010, abs=1e-4)
    assert ctrl.target_pos["right"][2] == pytest.approx(pR1[2] - 0.010, abs=1e-4)

    zL_before, zR_before = ctrl.target_pos["left"][2], ctrl.target_pos["right"][2]
    st_rel = task.apply_command("c")
    assert "原地柔顺松手" in st_rel["last_message"]
    assert ctrl.target_pos["left"][2] == pytest.approx(zL_before, abs=1e-3)
    assert ctrl.target_pos["right"][2] == pytest.approx(zR_before, abs=1e-3)


@pytest.mark.parametrize("action", ["8", "x", "g"])
def test_manual_control_and_undo_preserve_opposite_hand(monkeypatch, task, action):
    cb = task.cerebellum
    monkeypatch.setattr(
        task,
        "sense_contacts",
        lambda side=None: {"TH": "object", "FF": "object", "MF": "none", "RF": "none", "LF": "none"},
    )
    for side in SIDES:
        cb.slip_guard_active[side] = True
        cb.holding[side] = True
        cb.contact_ok[side] = True
        cb.locked_hand_q[side] = task.controller.hand_target_q[side].copy()
    task.apply_command("[")
    task.apply_command(action)
    assert cb.slip_guard_active == {"left": False, "right": True}
    assert cb.locked_hand_q["left"] is None
    np.testing.assert_array_equal(task.controller.hand_target_q["left"], task.controller.compute_hand_target("left"))
    task.undo()
    assert all(cb.slip_guard_active.values())


@pytest.mark.parametrize("preset_key", ["7", "8", "9"])
def test_mujoco_grasp_rejects_zero_physical_contact_even_when_solver_succeeds(monkeypatch, task, preset_key):
    cb = task.cerebellum
    q_dummy = np.zeros(22, dtype=np.float64)
    cb.dual_graspqp.solve_grasp_from_rgbd.return_value = SimpleNamespace(
        success=True,
        target_object="RGB-D感知目标(120点)",
        q_pregrasp=q_dummy,
        q_contact=q_dummy,
        q_hold=q_dummy,
        e_fc=0.05,
        e_dis_mm=1.0,
        e_pen_mm=0.0,
        solve_ms=42.0,
        message="ok",
    )
    monkeypatch.setattr(cb, "_tip_span_mm", lambda side, *a, **k: 62.0)
    monkeypatch.setattr(
        task,
        "sense_contacts",
        lambda side=None: {"TH": "none", "FF": "none", "MF": "none", "RF": "none", "LF": "none"},
    )

    task.apply_command(preset_key)
    st = task.apply_command(" ")
    gs = st["cerebellum"]["grasp_state"]
    assert gs["solver_ok"] is True
    assert gs["contact_ok"] is False
    assert gs["holding"] is False
    assert cb.slip_guard_active["right"] is False
    assert "未检测到有效接触" in st["last_message"]

    monkeypatch.setattr(
        task,
        "sense_contacts",
        lambda side=None: {"TH": "object", "FF": "object", "MF": "none", "RF": "none", "LF": "none"},
    )
    st_ok = task.apply_command(" ")
    gs_ok = st_ok["cerebellum"]["grasp_state"]
    assert gs_ok["solver_ok"] is True
    assert gs_ok["contact_ok"] is True
    assert gs_ok["holding"] is True
    assert gs_ok["target_object"] == "RGB-D感知目标(120点)"
    assert cb.slip_guard_active["right"] is True


def test_mujoco_slip_guard_detects_dropped_object_and_releases(monkeypatch, task):
    cb = task.cerebellum
    cb.slip_guard_active["right"] = True
    cb.holding["right"] = True
    cb.contact_ok["right"] = True
    cb.held_object["right"] = "cube_body"
    cb.locked_hand_q["right"] = task.controller.hand_target_q["right"].copy()

    monkeypatch.setattr(
        task,
        "sense_contacts",
        lambda side=None: {"TH": "none", "FF": "object", "MF": "none", "RF": "none", "LF": "none"},
    )
    task.advance(steps=cb.DROP_CONTACT_LOSS_TICKS + 2)
    assert cb.slip_guard_active["right"] is False
    assert cb.holding["right"] is False
    assert cb.contact_ok["right"] is False
    assert cb.held_object["right"] is None
    assert "脱手" in cb.mode_label["right"]


def test_mujoco_grasp_rejects_disjoint_tactile_and_perceived_fingers(monkeypatch, task):
    cb = task.cerebellum
    q_dummy = np.zeros(22, dtype=np.float64)
    perceived_pts = np.array([[0.45, -0.10, 0.024], [0.45, -0.06, 0.024]], dtype=np.float64)
    cb.dual_graspqp.solve_grasp_from_rgbd.return_value = SimpleNamespace(
        success=True,
        target_object="RGB-D感知目标(150点)",
        q_pregrasp=q_dummy,
        q_contact=q_dummy,
        q_hold=q_dummy,
        e_fc=0.05,
        e_dis_mm=1.2,
        e_pen_mm=0.0,
        solve_ms=40.0,
        perceived_points_w=perceived_pts,
        message="ok",
    )
    monkeypatch.setattr(
        task,
        "sense_contacts",
        lambda side=None: {"TH": "object", "FF": "object", "MF": "none", "RF": "none", "LF": "none"},
    )
    monkeypatch.setattr(
        cb,
        "_fingertip_positions_w",
        lambda side: np.array(
            [
                [0.20, 0.20, 0.20],
                [0.20, 0.25, 0.20],
                [0.20, 0.30, 0.20],
                [0.45, -0.10, 0.024],
                [0.45, -0.06, 0.024],
            ],
            dtype=np.float64,
        ),
    )
    task.apply_command("8")
    st = task.apply_command(" ")
    assert st["grasp_state"]["holding"] is False
    assert st["grasp_state"]["contact_ok"] is False
    assert cb.slip_guard_active["right"] is False


def test_mujoco_grasp_rejects_hovering_finger_span_and_runs_opposite_reflex_during_release(monkeypatch, task):
    cb = task.cerebellum
    q_dummy = np.zeros(22, dtype=np.float64)
    perceived_pts = np.array([[0.45, -0.10, 0.024], [0.45, -0.084, 0.024]], dtype=np.float64)
    cb.dual_graspqp.solve_grasp_from_rgbd.return_value = SimpleNamespace(
        success=True,
        target_object="RGB-D感知目标(150点)",
        q_pregrasp=q_dummy,
        q_contact=q_dummy,
        q_hold=q_dummy,
        e_fc=0.05,
        e_dis_mm=1.2,
        e_pen_mm=0.0,
        solve_ms=40.0,
        perceived_points_w=perceived_pts,
        message="ok",
    )
    monkeypatch.setattr(
        task,
        "sense_contacts",
        lambda side=None: {"TH": "object", "FF": "object", "MF": "none", "RF": "none", "LF": "none"},
    )
    monkeypatch.setattr(
        cb,
        "_fingertip_positions_w",
        lambda side: np.array(
            [
                [0.45, -0.100, 0.024],
                [0.45, -0.084, 0.024],
                [0.45, -0.036, 0.024],
                [0.45, -0.020, 0.050],
                [0.45, -0.010, 0.050],
            ],
            dtype=np.float64,
        ),
    )
    task.apply_command("8")
    st_small = task.apply_command(" ")
    assert st_small["grasp_state"]["holding"] is False
    assert cb.slip_guard_active["right"] is False

    cb.slip_guard_active["left"] = True
    cb.holding["left"] = True
    cb.contact_ok["left"] = True
    cb.held_object["left"] = "cube_body"
    cb.locked_hand_q["left"] = task.controller.hand_target_q["left"].copy()
    monkeypatch.setattr(
        task,
        "sense_contacts",
        lambda side=None: {"TH": "none", "FF": "none", "MF": "none", "RF": "none", "LF": "none"},
    )
    task.apply_command("]")
    task.apply_command("c")
    assert cb.holding["left"] is False
    assert cb.slip_guard_active["left"] is False


def test_mujoco_stability_timer_matches_per_step_evaluation(task):
    jid = task.model.joint("cube_freejoint").id
    qadr = task.model.jnt_qposadr[jid]
    dadr = task.model.jnt_dofadr[jid]

    def _setup_entering_on_step_10():
        task.reset(seed=0)
        task.data.qpos[qadr : qadr + 3] = [0.43, -0.040, 0.0235]
        task.data.qpos[qadr + 3 : qadr + 7] = [1.0, 0.0, 0.0, 0.0]
        task.data.qvel[dadr : dadr + 6] = [0.0, 0.50, 0.0, 0.0, 0.0, 0.0]
        mujoco.mj_forward(task.model, task.data)
        task.stable_seconds = 0.0

    _setup_entering_on_step_10()
    task.advance(steps=10)
    stable_batch = task.stable_seconds

    _setup_entering_on_step_10()
    for _ in range(10):
        task.advance(steps=1)
    stable_single = task.stable_seconds

    assert stable_batch == pytest.approx(0.02, abs=1e-6)
    assert stable_batch == pytest.approx(stable_single, abs=1e-6)


def test_rotation_ik_clamps_unreachable_target_rot(monkeypatch, task):
    ctrl = task.controller
    r_before = ctrl.target_rot["right"]
    monkeypatch.setattr(ctrl, "solve_arm_ik", lambda side, p, r, iters=30: (ctrl.arm_target_q[side].copy(), 0.0, 0.45))
    msg, moved = ctrl.apply_action("i")
    assert moved is True
    assert "限位" in msg
    rot_diff = float(np.linalg.norm((ctrl.target_rot["right"] * r_before.inv()).as_rotvec()))
    assert rot_diff < 1e-3


def test_api_keeps_task_after_invalid_reset(monkeypatch, task):
    task.render_views = lambda: {"ego": b"frame"}
    real_create = session.create_task
    monkeypatch.setattr(session, "create_task", lambda **kw: task if kw["task_id"] == task.task_id else real_create(**kw))
    with TestClient(create_app(task_id=task.task_id, live_physics=False)) as client:
        assert "Unitree H2" in client.get("/").text
        assert client.post("/api/reset", json={"task_id": "missing"}).status_code == 400
        for action in ("[", "7", "x", "]"):
            assert client.post("/api/action", json={"action": action}).status_code == 200
        trace = client.get("/api/trace").json()
        assert [item["action"] for item in trace["action_log"]] == ["reset", "[", "7", "x", "]"]
        assert trace["state"]["controller"]["active_side"] == "right"

        assert client.post("/api/reset", json={"task_id": task.task_id, "seed": trace["seed"]}).status_code == 200
        for item in trace["action_log"][1:]:
            resp = client.post("/api/action", json={"action": item["action"], "payload": item.get("payload") or {}})
            assert resp.status_code == 200
        st_replay = client.get("/api/state").json()
        assert st_replay["controller"]["active_side"] == trace["state"]["controller"]["active_side"]
        assert st_replay["controller"]["presets_by_side"] == trace["state"]["controller"]["presets_by_side"]
        assert st_replay["controller"]["curl_pct"] == trace["state"]["controller"]["curl_pct"]


def test_mujoco_session_timeout_skips_queued_command(monkeypatch, task):
    task.render_views = lambda: {"ego": b"frame"}
    block_first = threading.Event()
    first_started = threading.Event()
    executed: list[str] = []
    real_apply = task.apply_command

    def tracked_apply(action, payload=None):
        executed.append(action)
        if action == "w":
            first_started.set()
            block_first.wait(timeout=3.0)
        return real_apply(action, payload)

    monkeypatch.setattr(task, "apply_command", tracked_apply)
    monkeypatch.setattr(session, "create_task", lambda **kw: task)

    sess = session.SimSession(task_id=task.task_id, live_physics=False)
    try:
        t = threading.Thread(target=sess.action, args=("w",))
        t.start()
        assert first_started.wait(timeout=2.0)

        with pytest.raises(TimeoutError):
            sess._call("action", {"action": "d", "payload": {}}, timeout=0.05)

        block_first.set()
        t.join(timeout=2.0)
        sess.action("]")
        assert "d" not in executed
        assert executed == ["w", "]"]
    finally:
        sess.close()


def test_mujoco_invalid_seed_preserves_state_and_physics(task):
    task.apply_command("w")
    qpos_before = task.data.qpos.copy()
    seed_before = task.seed
    step_before = task.step_count

    with pytest.raises(ValueError):
        task.reset(seed=-1)

    assert task.seed == seed_before
    assert task.step_count == step_before
    np.testing.assert_array_equal(task.data.qpos, qpos_before)
    # Subsequent default reset() must still succeed cleanly!
    st = task.reset()
    assert st["seed"] == seed_before


def test_mujoco_long_episode_trace_not_truncated_and_replays_exact(task):
    task.reset(seed=0)
    task.apply_command("3")  # switch to fast gear before 210 commands
    for i in range(210):
        task.apply_command("tab" if i % 2 == 0 else "3")

    assert len(task.action_log) == 212  # reset + gear switch + 210 actions (never truncated at 200!)
    assert task.action_log[0]["action"] == "reset"
    assert task.action_log[1]["action"] == "3"
    assert task.controller.gear == "3"
    assert len(task.state()["recent_log"]) == 4  # HUD stays compact at 4 entries

    saved_log = list(task.action_log)
    task.reset(seed=0)
    assert task.controller.gear == "2"
    for row in saved_log[1:]:
        task.apply_command(row["action"], row.get("payload") or {})
    assert task.controller.gear == "3"


def test_mujoco_state_and_trace_hide_gt_geometry_and_persist_server_grader_logs(monkeypatch, task, tmp_path):
    import json

    st = task.state()
    assert "dist_target_mm" not in st["metrics"]
    assert "cube_z_mm" not in st["metrics"]
    assert "tilt_deg" not in st["metrics"]
    assert "objects_xyz_mm" not in st
    assert "grader" not in task.export_trace()

    gt = task.get_grader_state()
    assert "objects_xyz_mm" in gt and "dist_target_mm" in gt and "cube_z_mm" in gt
    assert "objects_xyz_mm" in task.export_grader_trace()["grader"]

    task.render_views = lambda: {"rgbd": b"\xff\xd8stub"}
    monkeypatch.setattr(session, "create_task", lambda **kw: task)
    with TestClient(create_app(task_id=task.task_id, live_physics=False, grader_log_dir=str(tmp_path))) as client:
        assert client.post("/api/action", json={"action": "w"}).status_code == 200
        tr = client.get("/api/trace").json()
        assert "grader" not in tr
        assert "dist_target_mm" not in tr["state"]["metrics"]
        assert "objects_xyz_mm" not in json.dumps(tr)

        # Resetting same seed starts a new episode log instead of overwriting the first one
        assert client.post("/api/reset", json={"task_id": task.task_id, "seed": 0}).status_code == 200

    files = sorted(tmp_path.glob("grader_mujoco_*.json"))
    assert len(files) == 2
    assert json.loads(files[0].read_text(encoding="utf-8"))["step_count"] == 1
    assert "objects_xyz_mm" in json.loads(files[0].read_text(encoding="utf-8"))["grader"]
    assert json.loads(files[1].read_text(encoding="utf-8"))["step_count"] == 0


def test_mujoco_full_history_not_evicted_by_non_motion_or_invalid_commands_and_release_alias(task):
    task.reset(seed=0)
    for i in range(30):
        task.history.append({"marker": i})
    step_before = task.step_count

    for act, pay, expected_ok in (
        ("1", None, True),
        ("[", None, True),
        ("tab", None, True),
        ("bad_cmd", None, False),
        ("select_finger", {"finger": "ZZ"}, False),
        ("bimanual_delta", {"right": [None, 0, 0]}, False),
    ):
        st = task.apply_command(act, pay)
        assert st["command_ok"] is expected_ok
        assert len(task.history) == 30
        assert task.history[0]["marker"] == 0
        assert task.step_count == step_before

    # Cross-simulator alias parity: "release" works and logs canonical "c" with control_mode
    st_rel = task.apply_command("release")
    assert st_rel["command_ok"] is True
    assert "松手" in st_rel["last_message"]
    assert task.action_log[-1]["action"] == "c"
    assert "control_mode" in task.action_log[-1]
    assert task.action_log[0]["seed"] == 0
    assert task.action_log[0]["control_mode"] == "right"


def test_mujoco_http_error_codes_and_bool_seed_rejected(monkeypatch):
    import concurrent.futures

    from dex_skydive.web import server as mj_srv

    class FakeSim:
        def __init__(self, *a, **kw):
            pass

        def close(self):
            pass

        def action(self, action, payload=None):
            raise concurrent.futures.TimeoutError("busy")

        def get_frame(self, cam):
            raise KeyError(cam)

        def export_trace(self):
            raise concurrent.futures.TimeoutError("busy")

        def reset(self, task_id=None, seed=None):
            return {"seed": seed}

    monkeypatch.setattr(mj_srv, "SimSession", FakeSim)
    with TestClient(mj_srv.create_app(), raise_server_exceptions=False) as client:
        assert client.post("/api/action", json={"action": "w"}).status_code == 504
        assert client.get("/api/trace").status_code == 504
        assert client.get("/api/frame/rgbd").status_code == 503
        # Boolean seed must be rejected (HTTP 422), never silently coerced to 1
        assert client.post("/api/reset", json={"seed": True}).status_code == 422


def test_mujoco_align_upright_syncs_fk_when_clamped_or_guarded(monkeypatch, task):
    from scipy.spatial.transform import Rotation

    ctrl = task.controller
    task.initial_grasp_rpy_deg = (0.0, 85.0, 0.0)
    r_before = ctrl.target_rot["right"]

    def _blocked_ik(side, p, r, iters=30):
        ctrl.last_ik_status["collision_guarded"] = True
        return ctrl.arm_target_q[side].copy(), 0.0, 0.5

    monkeypatch.setattr(ctrl, "solve_arm_ik", _blocked_ik)
    msg = task.cerebellum.align_upright("right")
    assert "防自碰已限位" in msg
    r_goal = Rotation.from_euler("xyz", task.initial_grasp_rpy_deg, degrees=True)
    # Target rotation must stay synced to actual FK (not overwritten with unreachable 85° goal!)
    assert float(np.linalg.norm((ctrl.target_rot["right"] * r_before.inv()).as_rotvec())) < 0.05
    assert float(np.linalg.norm((ctrl.target_rot["right"] * r_goal.inv()).as_rotvec())) > 0.30
