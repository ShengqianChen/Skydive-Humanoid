"""CPU regression tests for RGB-D depth visualization, version-pinned caching, and zero-privilege reconstruction."""
from __future__ import annotations

import threading
from io import BytesIO

import numpy as np
import pytest
from PIL import Image

from dex_skydive.core import session
from dex_skydive.depth_vis import colorize_depth_m, encode_depth_png16
from dex_skydive.isaac_lab import web_server
from dex_skydive.rgbd_perception import (
    DepthCameraObservation,
    estimate_table_z,
    reconstruct_target_from_rgbd,
)
from dex_skydive.robot import ONBOARD_CAMERAS


def test_depth_colorize_and_16bit_png_roundtrip():
    depth_m = np.full((180, 240), 0.42, dtype=np.float32)
    depth_m[0, 0] = np.nan
    depth_m[10, 20] = 0.123
    vis = colorize_depth_m(depth_m, near_m=0.05, far_m=0.65, draw_legend=True)
    assert vis.shape == (180, 240, 3) and vis.dtype == np.uint8
    assert tuple(vis[0, 0]) == (18, 22, 30)

    png_bytes = encode_depth_png16(depth_m)
    assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"
    arr = np.array(Image.open(BytesIO(png_bytes)))
    assert arr.shape == (180, 240)
    assert arr[0, 0] == 0
    assert arr[10, 20] == 123
    assert arr[90, 120] == 420
    assert set(ONBOARD_CAMERAS) == {"ego", "left_wrist", "right_wrist"}


def test_rgbd_depth_cache_immune_to_stale_overwrite_both_bridges(monkeypatch):
    """Slow off-lock encoding of seq=1 (100mm) must never overwrite seq=2 (400mm) cache."""
    d1 = np.full((8, 8), 0.100, dtype=np.float32)
    d2 = np.full((8, 8), 0.400, dtype=np.float32)

    entered_seq1 = threading.Event()
    release_seq1 = threading.Event()
    real_encode = encode_depth_png16

    def slow_seq1_encode(arr):
        if float(arr[0, 0]) < 0.2:
            entered_seq1.set()
            release_seq1.wait(timeout=3.0)
        return real_encode(arr)

    monkeypatch.setattr(web_server, "encode_depth_png16", slow_seq1_encode)
    bridge = web_server.LabBridge()
    bridge.publish({"step": 1}, "", jpeg=b"j1", depths_m={"ego": d1})

    t1 = threading.Thread(target=bridge.get_depth_png16, args=("ego",))
    t1.start()
    assert entered_seq1.wait(timeout=2.0)
    bridge.publish({"step": 2}, "", jpeg=b"j2", depths_m={"ego": d2})
    release_seq1.set()
    t1.join(timeout=2.0)

    arr_latest = np.array(Image.open(BytesIO(bridge.get_depth_png16("ego"))))
    assert int(arr_latest[0, 0]) == 400

    entered_seq1.clear()
    release_seq1.clear()
    monkeypatch.setattr(session, "encode_depth_png16", slow_seq1_encode)
    sess = session.SimSession.__new__(session.SimSession)
    sess._lock = threading.Lock()
    sess._frame_seq = 1
    sess._snapshot = session._FrameSnapshot(seq=1, depths_m={"ego": d1})

    t2 = threading.Thread(target=sess.get_depth_png16, args=("ego",))
    t2.start()
    assert entered_seq1.wait(timeout=2.0)
    with sess._lock:
        sess._frame_seq = 2
        sess._snapshot = session._FrameSnapshot(seq=2, depths_m={"ego": d2})
    release_seq1.set()
    t2.join(timeout=2.0)

    arr_mj = np.array(Image.open(BytesIO(sess.get_depth_png16("ego"))))
    assert int(arr_mj[0, 0]) == 400


def test_zero_privilege_rgbd_perception_cube_handle_and_empty_air():
    """Verify depth back-projection, proprioceptive self-masking, tabletop 2.5D completion & empty rejection."""
    H, W = 120, 160
    fx = fy = 140.0
    cx, cy = (W - 1) / 2.0, (H - 1) / 2.0
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)

    cam_pos = np.array([0.45, -0.05, 0.50], dtype=np.float64)
    rot_w_cam = np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
    vv, uu = np.indices((H, W), dtype=np.float64)

    def _ray_xy_at_z(z_plane: float):
        depth = cam_pos[2] - z_plane
        xc = (uu - cx) * depth / fx
        yc = (vv - cy) * depth / fy
        pts = np.stack([xc, yc, np.full_like(xc, depth)], axis=-1) @ rot_w_cam.T + cam_pos
        return pts[..., 0], pts[..., 1], depth

    depth = np.full((H, W), 0.50, dtype=np.float32)
    x_top, y_top, d_top = _ray_xy_at_z(0.046)
    depth[(np.abs(x_top - 0.45) <= 0.023) & (np.abs(y_top - (-0.05)) <= 0.023)] = float(d_top)

    x_fg, y_fg, d_fg = _ray_xy_at_z(0.090)
    depth[(np.abs(x_fg - 0.45) <= 0.008) & (np.abs(y_fg - (-0.105)) <= 0.008)] = float(d_fg)

    cam = DepthCameraObservation(name="ego", depth_m=depth, K=K, pos_w=cam_pos, rot_w_cam=rot_w_cam)
    assert estimate_table_z([cam]) == pytest.approx(0.0, abs=0.003)

    finger_cap = (np.array([0.45, -0.105, 0.08]), np.array([0.45, -0.105, 0.11]), 0.018)
    target = reconstruct_target_from_rgbd(
        cameras=[cam],
        cage_pos_w=np.array([0.45, -0.05, 0.05]),
        mode="power",
        self_capsules=[finger_cap],
    )
    assert target is not None and target.is_tabletop is True
    np.testing.assert_allclose(target.center_w, [0.45, -0.05, 0.0235], atol=0.004)
    np.testing.assert_allclose(target.extent_m, [0.046, 0.046, 0.045], atol=0.005)
    assert len(target.verts_local) >= 60 and len(target.faces) >= 100

    empty_target = reconstruct_target_from_rgbd(
        cameras=[cam],
        cage_pos_w=np.array([0.45, +0.20, 0.15]),
        mode="power",
        self_capsules=[finger_cap],
    )
    assert empty_target is None

    depth_h = np.full((H, W), 0.50, dtype=np.float32)
    x_bar, y_bar, d_bar = _ray_xy_at_z(0.085)
    depth_h[(np.abs(x_bar - 0.40) <= 0.009) & (np.abs(y_bar - (-0.05)) <= 0.055)] = float(d_bar)
    cam_h = DepthCameraObservation(name="ego", depth_m=depth_h, K=K, pos_w=cam_pos, rot_w_cam=rot_w_cam)
    handle_target = reconstruct_target_from_rgbd(
        cameras=[cam_h],
        cage_pos_w=np.array([0.40, -0.05, 0.078]),
        mode="hook",
    )
    assert handle_target is not None and handle_target.is_tabletop is False
    assert handle_target.center_w[2] > 0.065
    assert handle_target.extent_m[2] < 0.028
