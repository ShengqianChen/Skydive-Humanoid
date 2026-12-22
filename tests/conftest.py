"""Shared lightweight CPU test fixtures and stubs for MuJoCo & Isaac Lab regression suites."""
from __future__ import annotations

import importlib
import sys
import types
from types import SimpleNamespace
from unittest.mock import Mock

import mujoco
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from dex_skydive.core.cerebellum import SharpaCerebellum
from dex_skydive.envs.pick_place import PickPlaceTask
from dex_skydive.robot import ARM_JOINTS_BY_SIDE, HAND_JOINTS_BY_SIDE, SIDES


def build_stub_h2_model(_env) -> mujoco.MjModel:
    """Minimal 58-DoF kinematic MuJoCo rig verifying controller indexing & IK routing on CPU."""
    bodies, drives = [], []
    for side, y in zip(SIDES, (0.16, -0.11)):
        arm, hand = ARM_JOINTS_BY_SIDE[side], HAND_JOINTS_BY_SIDE[side]
        assert (len(arm), len(hand)) == (7, 22)
        bodies.append(f'<body name="h2/{side}_hand_C_MC" pos=".42 {y} .12">')
        for i, name in enumerate(arm + hand):
            axis = ("1 0 0", "0 1 0", "0 0 1")[i % 3]
            kind = "slide" if i < 3 else "hinge"
            bodies.append(f'<body><joint name="h2/{name}" type="{kind}" axis="{axis}"/><geom size=".01"/>')
            drives.append(f'<position name="h2/{name}_ctrl" joint="h2/{name}" kp="50"/>')
            if i == 6:
                bodies.append(f'<site name="h2/{side}_grasp_site"/>')
        bodies.append("</body>" * (len(arm + hand) + 1))
    return mujoco.MjModel.from_xml_string(
        f"""
        <mujoco>
          <compiler angle="radian"/>
          <option gravity="0 0 0"/>
          <default>
            <joint range="-3 3" damping="1" armature=".01"/>
            <geom contype="0" conaffinity="0"/>
          </default>
          <worldbody>
            <geom name="table_top" size=".01"/>
            <body name="cube_body"><freejoint name="cube_freejoint"/><geom name="cube_geom" size=".02"/></body>
            {''.join(bodies)}
          </worldbody>
          <actuator>{''.join(drives)}</actuator>
        </mujoco>
        """
    )


@pytest.fixture
def task(monkeypatch):
    """Lightweight CPU PickPlaceTask backed by the 58-DoF stub rig and mocked GraspQP solver."""
    solver = Mock()
    solver.hand.return_value.last_telemetry = {}
    solver.solve_grasp_from_rgbd.return_value = SimpleNamespace(success=False, message="out of reach")

    def init_hand(self, env, device):
        self.env = env
        self.dual_graspqp = solver
        self._init_state()

    monkeypatch.setattr(PickPlaceTask, "_build_model", build_stub_h2_model)
    monkeypatch.setattr(SharpaCerebellum, "__init__", init_hand)
    env = PickPlaceTask()
    yield env
    env.close()


class FakeTensor:
    """Minimal NumPy-backed tensor shim so Isaac Lab logic runs cleanly on CPU-only CI runners."""

    def __init__(self, arr: np.ndarray) -> None:
        self._arr = np.asarray(arr, dtype=np.float64)

    def cpu(self) -> FakeTensor:
        return self

    def numpy(self) -> np.ndarray:
        return self._arr

    def item(self) -> float:
        return float(self._arr.reshape(-1)[0])

    def __getitem__(self, idx):
        return FakeTensor(self._arr[idx])


def load_lab_env_module(monkeypatch):
    """Import real `lab_env.py`, stubbing GPU-only packages only when Isaac Lab is absent."""
    mod_name = "dex_skydive.isaac_lab.lab_env"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    try:
        return importlib.import_module(mod_name)
    except ModuleNotFoundError:
        stub_names = [
            "torch",
            "isaaclab",
            "isaaclab.sim",
            "isaaclab.actuators",
            "isaaclab.assets",
            "isaaclab.sensors",
            "dex_skydive.graspqp_hand",
            "dex_skydive.isaac_lab.assets_builder",
        ]
        for name in stub_names:
            m = types.ModuleType(name)
            if name == "torch":
                m.Tensor = FakeTensor
            elif name == "isaaclab.actuators":
                m.ImplicitActuatorCfg = object
            elif name == "isaaclab.assets":
                m.Articulation = object
                m.ArticulationCfg = object
                m.RigidObject = object
                m.RigidObjectCfg = object
            elif name == "isaaclab.sensors":
                m.Camera = object
                m.CameraCfg = object
                m.ContactSensor = object
                m.ContactSensorCfg = object
            elif name == "dex_skydive.graspqp_hand":
                m.DualSharpaGraspQPCerebellum = object
            elif name == "dex_skydive.isaac_lab.assets_builder":
                m.DEFAULT_LEFT_SHARPA_USD = ""
                m.DEFAULT_RIGHT_SHARPA_USD = ""
                m.ensure_all_assets = lambda: {}
                m.spawn_textured_quad = lambda *a, **k: None
            monkeypatch.setitem(sys.modules, name, m)
        mod = importlib.import_module(mod_name)
        monkeypatch.setitem(sys.modules, mod_name, mod)
        return mod


def make_fake_isaac_env(lab_mod):
    """Construct a deterministic CPU instance of `H2DualSharpaLabEnv` for unit tests."""
    env = lab_mod.H2DualSharpaLabEnv.__new__(lab_mod.H2DualSharpaLabEnv)
    env.mode_id = "standard"
    env.seed = 0
    env.control_mode = "right"
    env.active_side = "right"
    env.gear = "std"
    env.frame_mode = "world"
    env.selected_finger = "FF"
    env.step_count = 0
    env.sim_time = 0.0
    env.dt = 1.0 / 60.0
    env.last_cmd_moved = False
    env.last_message = ""
    env.last_ik_status = {"solver": "bimanual_qp_ik_14dof", "collision_guarded": False, "min_arm_arm_mm": 220.0}
    env.undo_stack = []
    env.action_log = []
    env.used_sides = set()
    env.m1_opened = False
    env.m2_latched = False
    env.m2_settle_s = 0.0
    env.m2_sorted = False
    env.m3_closed = False
    env.success = False

    env.preset = {"left": "open", "right": "power"}
    env.curl = {"left": 0.05, "right": 0.05}
    env.finger_trim = {s: {n: 0.0 for n in HAND_JOINTS_BY_SIDE[s]} for s in SIDES}
    env.arm_idx = {"left": list(range(0, 7)), "right": list(range(7, 14))}
    env.hand_idx = {"left": list(range(14, 36)), "right": list(range(36, 58))}
    env.q_lo = np.full(58, -3.0, dtype=np.float64)
    env.q_hi = np.full(58, +3.0, dtype=np.float64)
    env.arm_q_cmd = {"left": np.zeros(7, dtype=np.float64), "right": np.zeros(7, dtype=np.float64)}
    env.hand_q_cmd = {"left": np.zeros(22, dtype=np.float64), "right": np.zeros(22, dtype=np.float64)}
    env.target_pos = {"left": np.array([0.42, 0.16, 0.16]), "right": np.array([0.45, -0.05, 0.12])}
    env.target_rot = {"left": Rotation.identity(), "right": Rotation.identity()}

    env.slip_guard_active = {"left": False, "right": False}
    env.locked_hand_q = {"left": None, "right": None}
    env.solver_ok = {"left": False, "right": False}
    env.contact_ok = {"left": False, "right": False}
    env.holding = {"left": False, "right": False}
    env.held_object = {"left": None, "right": None}
    env._lost_contact_steps = {"left": 0, "right": 0}
    env.grasp_status = {"left": "待命", "right": "待命"}

    env.all_tip_body_idxs = {"left": [0, 1, 2, 3, 4], "right": [5, 6, 7, 8, 9]}
    env.thumb_tip_body_idx = {"left": 0, "right": 5}
    env.index_tip_body_idx = {"left": 1, "right": 6}
    env.palm_body_idx = {"left": 0, "right": 5}
    env.arm_link_body_idxs = {"left": [], "right": []}
    env.tactile_sensor_idxs = {
        "left": {"TH": [0], "FF": [1], "MF": [2], "RF": [3], "LF": [4]},
        "right": {"TH": [0], "FF": [1], "MF": [2], "RF": [3], "LF": [4]},
    }
    env.hand_contact_sensors = {
        s: SimpleNamespace(data=SimpleNamespace(net_forces_w=FakeTensor(np.zeros((1, 5, 3), dtype=np.float64))))
        for s in SIDES
    }

    joint_pos = np.zeros((1, 58), dtype=np.float64)
    body_pos = np.zeros((1, 10, 3), dtype=np.float64)
    body_pos[0, 0:5] = np.array([0.42, 0.20, 0.25])
    body_pos[0, 5:10] = np.array([0.45, -0.05, 0.25])
    env.robot = SimpleNamespace(data=SimpleNamespace(joint_pos=FakeTensor(joint_pos), body_pos_w=FakeTensor(body_pos)))
    env.drawer = SimpleNamespace(data=SimpleNamespace(joint_pos=FakeTensor(np.array([[0.0]]))))

    def _mk_obj(xyz):
        return SimpleNamespace(
            data=SimpleNamespace(
                root_pos_w=FakeTensor(np.array([xyz], dtype=np.float64)),
                root_quat_w=FakeTensor(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float64)),
                root_lin_vel_w=FakeTensor(np.array([[0.0, 0.0, 0.0]], dtype=np.float64)),
            )
        )

    env.objects = {
        "orange_cube": _mk_obj([0.45, -0.05, 0.024]),
        "blue_cyl": _mk_obj([0.41, -0.16, 0.0325]),
        "gray_cube": _mk_obj([0.52, -0.16, 0.024]),
    }

    fake_hand_cb = Mock()
    fake_hand_cb.hand.return_value.last_telemetry = {}
    fake_hand_cb.left.last_telemetry = {}
    fake_hand_cb.right.last_telemetry = {}
    env.hand_cerebellum = fake_hand_cb

    env.get_depth_observations = lambda: []
    env.get_robot_self_capsules = lambda side: []
    env.get_grasp_pose_w = lambda side: (env.target_pos[side].copy(), env.target_rot[side])
    env._get_palm_pose_w = lambda side: (env.target_pos[side].copy(), env.target_rot[side])
    env._compute_hand_targets = lambda side, preset=None, curl=None: np.full(22, 0.1, dtype=np.float64)
    env._apply_targets_and_step = lambda n_steps=1: None
    env._move_to_target = lambda side, gp, gr, substeps=5, on_frame=None, guard_collision=True: (
        env.target_pos.__setitem__(side, np.asarray(gp, dtype=np.float64).copy()) or False
    )

    def _fake_move_both(goals_pos, goals_rot, active_sides, substeps=5, on_frame=None, guard_collision=True):
        for sd in active_sides:
            env.target_pos[sd] = np.asarray(goals_pos[sd], dtype=np.float64).copy()
            env.target_rot[sd] = goals_rot[sd]
        return False

    env._move_arms_to_targets = _fake_move_both
    return env
