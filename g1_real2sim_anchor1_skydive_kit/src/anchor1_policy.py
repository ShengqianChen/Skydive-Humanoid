"""Standalone Archon Robotics (源策未来) Anchor 1 ONNX whole-body controller.

Runs with NumPy and ONNX Runtime on the CPU. The self-test checks the
maximum absolute error against the Anchor 1 numerical fixture.

Supports both reference modes:
  - reference_frame="relocate" (recommended for real robot / Skydive / teleop):
      Targets are expressed relative to the previous frame's pelvis anchor,
      making control invariant to global XY drift.
  - reference_frame="global" (simulation benchmark default):
      Targets are aligned by initial session XY origin (Z height preserved).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort


KIT_ROOT = Path(__file__).resolve().parent.parent


def quat_unit(q: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(q, axis=-1, keepdims=True)
    return q / np.clip(n, 1e-12, None)


def quat_conj(q: np.ndarray) -> np.ndarray:
    out = q.copy()
    out[..., 1:] = -out[..., 1:]
    return out


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], axis=-1)


def quat_rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    w = q[..., :1]
    u = q[..., 1:]
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def quat_to_rot6d_rows(q: np.ndarray) -> np.ndarray:
    """First two rows of rotation matrix, row-major (matches sparse_observation.cpp)."""
    q = quat_unit(q)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack([
        1.0 - 2.0 * (y * y + z * z),
        2.0 * (x * y - w * z),
        2.0 * (x * z + w * y),
        2.0 * (x * y + w * z),
        1.0 - 2.0 * (x * x + z * z),
        2.0 * (y * z - w * x),
    ], axis=-1)


def build_sparse_obs_v1(
    ref_pos_win: np.ndarray,
    ref_quat_win: np.ndarray,
    robot_pos5: np.ndarray,
    robot_quat5: np.ndarray,
    reference_frame: str = "relocate",
    human_origin: np.ndarray | None = None,
    robot_origin: np.ndarray | None = None,
) -> np.ndarray:
    """Build exact 324-dim Anchor 1 sparse observation (matches sparse_observation.cpp)."""
    root_quat = quat_unit(robot_quat5[0])
    inv_root = quat_conj(root_quat)

    if reference_frame == "global":
        root_pos = robot_pos5[0]
        r_pos_fk = robot_pos5
        h_org = np.zeros(3) if human_origin is None else human_origin
        r_org = np.zeros(3) if robot_origin is None else robot_origin
        tgt_pos = (ref_pos_win[1:5] - h_org[None, None, :]) + r_org[None, None, :]
        tgt_quat = quat_unit(ref_quat_win[1:5])
    elif reference_frame == "relocate":
        root_pos = np.zeros(3, dtype=np.float64)
        r_pos_fk = robot_pos5 - robot_pos5[0:1]
        anchor_hips = ref_pos_win[0, 0]
        tgt_pos = ref_pos_win[1:5] - anchor_hips[None, None, :]
        tgt_quat = quat_unit(ref_quat_win[1:5])
    else:
        raise ValueError(f"Unknown reference_frame: {reference_frame!r} (use 'relocate' or 'global')")

    p_rel = tgt_pos - root_pos[None, None, :]
    blk1 = quat_rotate(np.broadcast_to(inv_root, (4, 5, 4)), p_rel).reshape(60)

    p_err = tgt_pos[:, 1:5, :] - r_pos_fk[None, 1:5, :]
    blk2 = quat_rotate(np.broadcast_to(inv_root, (4, 4, 4)), p_err).reshape(48)

    q_pelv_rel = quat_mul(np.broadcast_to(inv_root, (4, 4)), tgt_quat[:, 0, :])
    blk3 = quat_to_rot6d_rows(q_pelv_rel).reshape(24)

    q_ee_rel = quat_mul(np.broadcast_to(inv_root, (4, 4, 4)), tgt_quat[:, 1:5, :])
    blk4 = quat_to_rot6d_rows(q_ee_rel).reshape(96)

    inv_r_ee = quat_conj(quat_unit(robot_quat5[1:5]))
    q_ee_err = quat_mul(np.broadcast_to(inv_r_ee[None, :, :], (4, 4, 4)), tgt_quat[:, 1:5, :])
    blk5 = quat_to_rot6d_rows(q_ee_err).reshape(96)

    out = np.concatenate([blk1, blk2, blk3, blk4, blk5], axis=0).astype(np.float32)
    assert out.shape == (324,)
    return out


class Anchor1Controller:
    """50 Hz whole-body tracking controller powered by ArchonRobotics Anchor 1 ONNX."""

    def __init__(
        self,
        kit_root: str | Path | None = None,
        reference_frame: str = "relocate",
        error_source: str = "reference",
        intra_op_threads: int = 2,
    ) -> None:
        self.root = KIT_ROOT if kit_root is None else Path(kit_root).resolve()
        self.cfg = json.loads((self.root / "policy/policy_config.json").read_text(encoding="utf-8"))
        self.reference_frame = reference_frame
        self.error_source_val = 1.0 if error_source == "reference" else 0.0

        self.isaaclab_to_mujoco = np.asarray(self.cfg["isaaclab_to_mujoco"], dtype=np.int64)
        self.mujoco_to_isaaclab = np.argsort(self.isaaclab_to_mujoco)
        self.default_angles_mj = np.asarray(self.cfg["default_angles_mujoco"], dtype=np.float64)
        self.action_scale_mj = np.asarray(self.cfg["action_scale_mujoco"], dtype=np.float64)
        self.clip_low, self.clip_high = map(float, self.cfg["action_clip"])
        self.history_len = int(self.cfg["history_length"])

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = int(intra_op_threads)
        opts.inter_op_num_threads = 1
        self.enc = ort.InferenceSession(str(self.root / "policy/encoder.onnx"), opts, providers=["CPUExecutionProvider"])
        self.dec = ort.InferenceSession(str(self.root / "policy/decoder.onnx"), opts, providers=["CPUExecutionProvider"])
        self.enc_in = self.enc.get_inputs()[0].name
        self.dec_in = self.dec.get_inputs()[0].name

        self.hist: np.ndarray | None = None
        self.last_act_il: np.ndarray | None = None
        self.human_origin: np.ndarray | None = None
        self.robot_origin: np.ndarray | None = None
        self.init_sparse_pos: np.ndarray | None = None
        self.init_sparse_quat: np.ndarray | None = None
        self.prev_target_pos5: np.ndarray | None = None
        self.prev_target_quat5: np.ndarray | None = None

    def self_test(self) -> float:
        """Verify ONNX encoder + decoder against official Anchor 1 numeric_fixture.npz."""
        fx = np.load(self.root / "policy/numeric_fixture.npz", allow_pickle=False)
        max_diff = 0.0
        for i in range(len(fx["encoder_input"])):
            tok = self.enc.run(None, {self.enc_in: fx["encoder_input"][i : i + 1]})[0]
            max_diff = max(max_diff, float(np.max(np.abs(tok[0] - fx["native_token"][i]))))
            for src in ("reference", "reconstructed"):
                obs = fx[f"decoder_{src}_input"][i : i + 1].copy()
                obs[:, :64] = tok
                act = self.dec.run(["action"], {self.dec_in: obs})[0]
                max_diff = max(max_diff, float(np.max(np.abs(act[0] - fx[f"{src}_native_action"][i]))))
        assert max_diff < 1e-4, f"Anchor 1 ONNX numeric parity failed: max_diff={max_diff}"
        return max_diff

    def _make_proprio_frame(self, state: dict[str, Any], last_act_il: np.ndarray) -> np.ndarray:
        b_quat = quat_unit(state["pelvis_quat_wxyz"])
        inv_bq = quat_conj(b_quat)
        grav_local = quat_rotate(inv_bq, np.array([0.0, 0.0, -1.0], dtype=np.float64))
        ang_vel_local = np.asarray(state["base_ang_vel_local"], dtype=np.float64)
        q_rel_il = (np.asarray(state["body_q"], dtype=np.float64) - self.default_angles_mj)[self.mujoco_to_isaaclab]
        dq_il = np.asarray(state["body_dq"], dtype=np.float64)[self.mujoco_to_isaaclab]
        return np.concatenate([ang_vel_local, q_rel_il, dq_il, last_act_il, grav_local], axis=0)

    def reset(
        self,
        env_state: dict[str, Any],
        first_target_pos5: np.ndarray | None = None,
    ) -> None:
        """Initialize controller state and 10-frame proprio history from env.reset() state."""
        q0_mj = np.asarray(env_state["body_q"], dtype=np.float64)
        self.last_act_il = ((q0_mj - self.default_angles_mj) / self.action_scale_mj)[self.mujoco_to_isaaclab]
        pf0 = self._make_proprio_frame(env_state, self.last_act_il)
        self.hist = np.tile(pf0[None, :], (self.history_len, 1))

        self.init_sparse_pos = np.asarray(env_state["sparse_pos"], dtype=np.float64).copy()
        self.init_sparse_quat = np.asarray(env_state["sparse_quat_wxyz"], dtype=np.float64).copy()
        self.prev_target_pos5 = self.init_sparse_pos.copy() if first_target_pos5 is None else np.asarray(first_target_pos5, dtype=np.float64).copy()
        self.prev_target_quat5 = self.init_sparse_quat.copy()

        ref0 = self.init_sparse_pos if first_target_pos5 is None else np.asarray(first_target_pos5, dtype=np.float64)
        self.human_origin = np.array([ref0[0, 0], ref0[0, 1], 0.0], dtype=np.float64)
        self.robot_origin = np.array([env_state["pelvis_pos"][0], env_state["pelvis_pos"][1], 0.0], dtype=np.float64)

    def act(
        self,
        env_state: dict[str, Any],
        target_pos: np.ndarray,
        target_quat_wxyz: np.ndarray,
    ) -> np.ndarray:
        """Compute 29-DOF body joint position targets (MuJoCo order).

        Args:
            env_state: dict returned by Real2SimG1Env.reset() / step().
            target_pos:
                - [5, 3] single-frame target for [pelvis, L_wrist, R_wrist, L_ankle, R_ankle], OR
                - [4, 5, 3] lookahead targets [t, t+1, t+2, t+3], OR
                - [5, 5, 3] full Anchor 1 window [anchor(t-1), t, t+1, t+2, t+3].
            target_quat_wxyz: matching [5, 4], [4, 5, 4], or [5, 5, 4] WXYZ quaternions.
        Returns:
            body_target_29 (np.ndarray float64, shape (29,), MuJoCo joint order).
        """
        if self.hist is None or self.last_act_il is None:
            self.reset(env_state)

        p = np.asarray(target_pos, dtype=np.float64)
        q = np.asarray(target_quat_wxyz, dtype=np.float64)
        if p.shape == (5, 3) and q.shape == (5, 4):
            pos_win = np.concatenate([self.prev_target_pos5[None], np.repeat(p[None], 4, axis=0)], axis=0)
            quat_win = np.concatenate([self.prev_target_quat5[None], np.repeat(q[None], 4, axis=0)], axis=0)
            next_anchor_p, next_anchor_q = p.copy(), q.copy()
        elif p.shape == (4, 5, 3) and q.shape == (4, 5, 4):
            pos_win = np.concatenate([self.prev_target_pos5[None], p], axis=0)
            quat_win = np.concatenate([self.prev_target_quat5[None], q], axis=0)
            next_anchor_p, next_anchor_q = p[0].copy(), q[0].copy()
        elif p.shape == (5, 5, 3) and q.shape == (5, 5, 4):
            pos_win, quat_win = p, q
            next_anchor_p, next_anchor_q = p[1].copy(), q[1].copy()
        else:
            raise ValueError(f"Unsupported target shapes: pos={p.shape}, quat={q.shape}")

        cur_pf = self._make_proprio_frame(env_state, self.last_act_il)
        self.hist = np.concatenate([self.hist[1:], cur_pf[None, :]], axis=0)
        proprio930 = np.concatenate([
            self.hist[:, 0:3].reshape(-1),
            self.hist[:, 3:32].reshape(-1),
            self.hist[:, 32:61].reshape(-1),
            self.hist[:, 61:90].reshape(-1),
            self.hist[:, 90:93].reshape(-1),
        ], axis=0).astype(np.float32)

        sp324 = build_sparse_obs_v1(
            pos_win,
            quat_win,
            np.asarray(env_state["sparse_pos"], dtype=np.float64),
            np.asarray(env_state["sparse_quat_wxyz"], dtype=np.float64),
            reference_frame=self.reference_frame,
            human_origin=self.human_origin,
            robot_origin=self.robot_origin,
        )
        enc_in = np.concatenate([np.zeros(3, dtype=np.float32), sp324], axis=0)[None, :]
        tok64 = self.enc.run(None, {self.enc_in: enc_in})[0][0]
        dec_in = np.concatenate([tok64, sp324, proprio930, np.array([self.error_source_val], dtype=np.float32)], axis=0)[None, :]
        raw_act = self.dec.run(["action"], {self.dec_in: dec_in})[0][0].astype(np.float64)
        act_il = np.clip(raw_act, self.clip_low, self.clip_high)

        self.last_act_il = act_il
        self.prev_target_pos5 = next_anchor_p
        self.prev_target_quat5 = next_anchor_q
        return self.default_angles_mj + act_il[self.isaaclab_to_mujoco] * self.action_scale_mj

    def act_upper_body(
        self,
        env_state: dict[str, Any],
        left_wrist_pos: np.ndarray,
        left_wrist_quat_wxyz: np.ndarray,
        right_wrist_pos: np.ndarray,
        right_wrist_quat_wxyz: np.ndarray,
        pelvis_pos: np.ndarray | None = None,
        pelvis_quat_wxyz: np.ndarray | None = None,
    ) -> np.ndarray:
        """Convenience wrapper when upstream policy (e.g. Skydive) commands dual wrists (+ optional pelvis)
        while keeping both ankles anchored at the initial standing stance."""
        if self.init_sparse_pos is None:
            self.reset(env_state)
        tgt_pos = self.init_sparse_pos.copy()
        tgt_quat = self.init_sparse_quat.copy()
        if pelvis_pos is not None:
            tgt_pos[0] = pelvis_pos
        if pelvis_quat_wxyz is not None:
            tgt_quat[0] = pelvis_quat_wxyz
        tgt_pos[1] = left_wrist_pos
        tgt_quat[1] = left_wrist_quat_wxyz
        tgt_pos[2] = right_wrist_pos
        tgt_quat[2] = right_wrist_quat_wxyz
        return self.act(env_state, tgt_pos, tgt_quat)
