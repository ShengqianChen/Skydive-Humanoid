"""Tests for unified cross-simulator action spec, Skydive prompt rules, payload validation, and 14-DoF QP-IK."""
from __future__ import annotations

import numpy as np
import pytest

from conftest import load_lab_env_module, make_fake_isaac_env
from dex_skydive.action_spec import UNIFIED_GEARS, UNIFIED_PRESET_KEYS, resolve_preset_name
from dex_skydive.bimanual_ik import H2_BODY_OBSTACLES, CollisionSphere, solve_bimanual_qp_ik_step
from dex_skydive.core.controller import GEARS as MJ_GEARS
from dex_skydive.core.controller import PRESET_KEYS as MJ_PRESET_KEYS
from dex_skydive.isaac_lab import config as isaac_cfg


def test_unified_action_space_parity():
    assert set(MJ_GEARS.keys()) == {"1", "2", "3"}
    for key, ug in UNIFIED_GEARS.items():
        mj_g = MJ_GEARS[key]
        is_g = isaac_cfg.STEP_GEARS[ug.code]
        assert mj_g.pos_mm == pytest.approx(ug.pos_mm)
        assert is_g["pos_mm"] == pytest.approx(ug.pos_mm)
        assert mj_g.rot_deg == pytest.approx(ug.rot_deg)
        assert is_g["rot_deg"] == pytest.approx(ug.rot_deg)
    assert MJ_PRESET_KEYS == UNIFIED_PRESET_KEYS
    assert isaac_cfg.PRESET_KEYS == UNIFIED_PRESET_KEYS
    assert resolve_preset_name("tripod") == "pinch"


def test_skydive_prompts_include_palm_alignment_guidance_both_engines(monkeypatch, task):
    expected_phrase = "抓取时使得被抓取物体在掌心方便抓取"
    mj_prompt = task.skydive_prompt()
    assert expected_phrase in mj_prompt
    assert "v2-unified" in mj_prompt

    lab_mod = load_lab_env_module(monkeypatch)
    isaac_env = make_fake_isaac_env(lab_mod)
    isaac_prompt = isaac_env.get_skydive_prompt()
    assert expected_phrase in isaac_prompt
    assert "v2-unified" in isaac_prompt


def test_bimanual_qp_ik_avoids_arm_arm_and_arm_torso_collision():
    q0 = np.zeros(7)
    lo, hi = np.full(7, -2.0), np.full(7, 2.0)
    J6 = np.zeros((6, 7))
    J6[:3, :3] = np.eye(3)

    # 1. Arm-arm self-collision barrier under real single-arm weights (freeze_right=True, w_right=0.0)
    sL = CollisionSphere("L_hand", "left", np.array([0.42, +0.060, 0.15]), 0.050, J6[:3])
    sR = CollisionSphere("R_hand", "right", np.array([0.42, -0.060, 0.15]), 0.050, J6[:3])
    res_aa = solve_bimanual_qp_ik_step(
        q0, q0, lo, hi, lo, hi, q0, q0,
        J6, J6,
        np.array([0.020, -0.040, 0.0, 0.0, 0.0, 0.0]),
        np.zeros(6),
        w_left=1.0,
        w_right=0.0,
        left_spheres=[sL],
        right_spheres=[sR],
        body_obstacles=(),
        freeze_right=True,
    )
    assert res_aa.collision_guarded is True
    assert res_aa.active_collision_constraints == 1
    assert res_aa.dual_iters <= 20
    np.testing.assert_array_equal(res_aa.dq_right, np.zeros(7))
    assert res_aa.dq_left[0] > 0.015  # tangential +X slide preserved
    new_clearance_aa = float(np.linalg.norm((sL.pos_w + res_aa.dq_left[:3]) - sR.pos_w)) - 0.100
    assert new_clearance_aa >= 0.018

    # 2. Fast symmetric approach starting outside the 70mm influence radius (72mm start, -50mm each)
    sL_far = CollisionSphere("L_hand", "left", np.array([0.42, +0.086, 0.15]), 0.050, J6[:3])
    sR_far = CollisionSphere("R_hand", "right", np.array([0.42, -0.086, 0.15]), 0.050, J6[:3])
    res_fast = solve_bimanual_qp_ik_step(
        q0, q0, lo, hi, lo, hi, q0, q0,
        J6, J6,
        np.array([0.0, -0.050, 0.0, 0.0, 0.0, 0.0]),
        np.array([0.0, +0.050, 0.0, 0.0, 0.0, 0.0]),
        left_spheres=[sL_far],
        right_spheres=[sR_far],
        body_obstacles=(),
    )
    assert res_fast.collision_guarded is True
    assert res_fast.active_collision_constraints == 1
    new_clearance_fast = (
        float(np.linalg.norm((sL_far.pos_w + res_fast.dq_left[:3]) - (sR_far.pos_w + res_fast.dq_right[:3]))) - 0.100
    )
    assert new_clearance_fast >= 0.018

    # 3. Arm-torso self-collision barrier under real single-arm weights
    sL_torso = CollisionSphere("L_hand", "left", np.array([0.185, 0.0, 0.25]), 0.050, J6[:3])
    res_at = solve_bimanual_qp_ik_step(
        q0, q0, lo, hi, lo, hi, q0, q0,
        J6, J6,
        np.array([-0.050, 0.0, +0.020, 0.0, 0.0, 0.0]),
        np.zeros(6),
        w_left=1.0,
        w_right=0.0,
        left_spheres=[sL_torso],
        right_spheres=[],
        body_obstacles=H2_BODY_OBSTACLES,
        freeze_right=True,
    )
    assert res_at.collision_guarded is True
    assert res_at.active_collision_constraints >= 1
    assert res_at.dq_left[2] > 0.015  # tangential +Z lift preserved
    assert res_at.dq_left[0] > -0.008  # inward -X crash into chest blocked


def test_invalid_bimanual_delta_payload_rejected_cleanly_both_engines(monkeypatch, task):
    # 1. Direct QP-IK finite-value firewall
    q0 = np.zeros(7)
    lo, hi = np.full(7, -2.0), np.full(7, 2.0)
    J6 = np.zeros((6, 7))
    J6[:3, :3] = np.eye(3)
    res_nan = solve_bimanual_qp_ik_step(
        q0, q0, lo, hi, lo, hi, q0, q0, J6, J6,
        np.array([np.nan, 0.0, 0.0, 0.0, 0.0, 0.0]), np.zeros(6),
    )
    assert np.all(np.isfinite(res_nan.dq_left)) and np.all(np.isfinite(res_nan.dq_right))
    np.testing.assert_array_equal(res_nan.dq_left, np.zeros(7))

    # 2. MuJoCo rejects null/NaN/wrong-length without exception, NaN pollution, or step/undo mutation
    qL0 = task.controller.arm_target_q["left"].copy()
    qR0 = task.controller.arm_target_q["right"].copy()
    step0, undo0 = task.step_count, len(task.history)
    for bad_payload in ({"right": [None, 0, 0]}, {"left": [float("nan"), 0, 0]}, {"left": [0.01, 0.02]}):
        st_bad = task.apply_command("bimanual_delta", bad_payload)
        assert "参数无效" in st_bad["last_message"]
        assert task.step_count == step0
        assert len(task.history) == undo0
        np.testing.assert_array_equal(task.controller.arm_target_q["left"], qL0)
        np.testing.assert_array_equal(task.controller.arm_target_q["right"], qR0)

    # 3. Isaac Lab rejects null/NaN/wrong-length cleanly without polluting joints, undo stack, or step_count
    lab_mod = load_lab_env_module(monkeypatch)
    env = make_fake_isaac_env(lab_mod)
    aqL0, aqR0 = env.arm_q_cmd["left"].copy(), env.arm_q_cmd["right"].copy()
    tpL0, tpR0 = env.target_pos["left"].copy(), env.target_pos["right"].copy()
    for bad_payload in ({"right": [None, 0, 0]}, {"left": [float("inf"), 0, 0]}, {"right": [0.1]}):
        st_ibad = env.execute_command("bimanual_delta", payload=bad_payload)
        assert "参数无效" in st_ibad["last_message"]
        assert env.step_count == 0
        assert len(env.undo_stack) == 0
        assert env.last_cmd_moved is False
        assert np.all(np.isfinite(env.arm_q_cmd["left"])) and np.all(np.isfinite(env.arm_q_cmd["right"]))
        np.testing.assert_array_equal(env.arm_q_cmd["left"], aqL0)
        np.testing.assert_array_equal(env.arm_q_cmd["right"], aqR0)
        np.testing.assert_array_equal(env.target_pos["left"], tpL0)
        np.testing.assert_array_equal(env.target_pos["right"], tpR0)


def test_validate_seed_rejects_invalid_values():
    from dex_skydive.action_spec import validate_seed

    s, rng = validate_seed(7)
    assert s == 7 and rng is not None
    for bad in (-1, -99, True, False, 1.5, "0", None):
        with pytest.raises(ValueError):
            validate_seed(bad)


def test_dex_isaac_root_env_overrides_all_default_paths(monkeypatch):
    import importlib

    import dex_skydive.robot as robot_mod

    monkeypatch.setenv("DEX_ISAAC_ROOT", "/mnt/custom_ssd/isaac")
    reloaded = importlib.reload(robot_mod)
    try:
        assert reloaded.DEFAULT_ISAAC_ROOT == "/mnt/custom_ssd/isaac"
        assert reloaded.DEFAULT_H2_DESC_DIR.startswith("/mnt/custom_ssd/isaac/assets/")
        assert reloaded.DEFAULT_SHARPA_WAVE01_DIR.startswith("/mnt/custom_ssd/isaac/assets/")
        assert reloaded.DEFAULT_H2_MJCF_OUT_DIR == "/mnt/custom_ssd/isaac/h2_dual_sharpa_mjcf"
        assert reloaded.DEFAULT_H2_USD_ASSET_DIR == "/mnt/custom_ssd/isaac/h2_sharpa_assets"
        assert reloaded.DEFAULT_GRASPQP_DUAL_CACHE == "/mnt/custom_ssd/isaac/graspqp_dual_sharpa"
    finally:
        monkeypatch.delenv("DEX_ISAAC_ROOT", raising=False)
        importlib.reload(robot_mod)


def test_agent_client_example_requires_no_extra_http_dependency():
    import ast
    from pathlib import Path

    example_path = Path(__file__).resolve().parents[1] / "examples" / "agent_client.py"
    tree = ast.parse(example_path.read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert "httpx" not in imported
    assert "requests" not in imported
    assert "urllib" in imported
