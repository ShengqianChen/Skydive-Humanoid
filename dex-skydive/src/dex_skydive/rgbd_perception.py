"""Zero-privilege onboard RGB-D point-cloud perception for GraspQP 22-DoF hand grasping.

Reconstructs a local watertight 3D object mesh directly from calibrated onboard RGB-D cameras
(``ego``, ``left_wrist``, ``right_wrist``) + robot proprioceptive FK self-masking, using ZERO
simulator ground-truth object poses, ZERO object IDs, and ZERO ground-truth CAD meshes.

Pure NumPy + SciPy implementation so it runs identically in MuJoCo, Isaac Lab, and CPU unit tests.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
from scipy.spatial import ConvexHull, cKDTree


@dataclass
class DepthCameraObservation:
    """Single onboard calibrated RGB-D camera snapshot in ROS optical convention (+X right, +Y down, +Z fwd)."""

    name: str
    depth_m: np.ndarray        # (H, W) float32 metric Z-depth (distance to image plane, meters)
    K: np.ndarray              # (3, 3) pinhole intrinsics [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]
    pos_w: np.ndarray          # (3,) camera optical center in world/robot-base frame (from robot FK)
    rot_w_cam: np.ndarray      # (3, 3) camera-to-world rotation matrix (ROS optical convention)
    near_m: float = 0.025
    far_m: float = 2.000


@dataclass
class PerceivedGraspTarget:
    """Zero-privilege 3D object mesh & point cloud segmented around the active hand's grasp cage."""

    center_w: np.ndarray       # (3,) reconstructed geometric center in world frame
    verts_local: np.ndarray    # (V, 3) float32 watertight outward-normal mesh vertices in center_w frame
    faces: np.ndarray          # (F, 3) int32 triangle indices
    points_w: np.ndarray       # (N, 3) float64 cleaned observed surface points in world frame
    point_count: int
    dist_to_cage_m: float
    extent_m: np.ndarray       # (3,) reconstructed XYZ dimensions (meters)
    is_tabletop: bool
    table_z_w: float
    perception_ms: float


def estimate_table_z(
    cameras: Sequence[DepthCameraObservation],
    default_z: float = 0.0,
) -> float:
    """Estimate workbench plane Z height purely from the Ego head depth map (zero privilege)."""
    ego = next((c for c in cameras if c.name == "ego"), None)
    if ego is None:
        return float(default_z)
    d = np.asarray(ego.depth_m, dtype=np.float32)
    if d.ndim != 2 or d.size == 0:
        return float(default_z)

    stride = 4 if d.shape[1] >= 320 else 2
    ds = d[::stride, ::stride]
    H, W = ds.shape
    fx, fy = float(ego.K[0, 0]), float(ego.K[1, 1])
    cx, cy = float(ego.K[0, 2]), float(ego.K[1, 2])
    vv, uu = np.indices((H, W), dtype=np.float32)
    uu = uu * stride
    vv = vv * stride

    valid = np.isfinite(ds) & (ds >= max(ego.near_m, 0.15)) & (ds <= min(ego.far_m, 2.0))
    if int(valid.sum()) < 80:
        return float(default_z)

    z_c = ds[valid]
    x_c = (uu[valid] - cx) * z_c / fx
    y_c = (vv[valid] - cy) * z_c / fy
    pts_w = np.stack([x_c, y_c, z_c], axis=-1) @ np.asarray(ego.rot_w_cam, dtype=np.float32).T + np.asarray(ego.pos_w, dtype=np.float32)

    # Workbench surface region in front of H2 near calibrated floor/table reference
    mask = (
        (pts_w[:, 0] >= 0.24) & (pts_w[:, 0] <= 0.85)
        & (pts_w[:, 1] >= -0.42) & (pts_w[:, 1] <= 0.42)
        & (pts_w[:, 2] >= default_z - 0.035) & (pts_w[:, 2] <= default_z + 0.025)
    )
    z_band = pts_w[mask, 2]
    if len(z_band) < 60:
        return float(default_z)

    # 2mm histogram mode accurately recovers the dominant flat tabletop plane even with objects on it
    bins = np.arange(default_z - 0.036, default_z + 0.028, 0.002, dtype=np.float32)
    hist, edges = np.histogram(z_band, bins=bins)
    peak = int(np.argmax(hist))
    if hist[peak] < 25:
        return float(default_z)
    lo, hi = float(edges[peak]), float(edges[peak + 1])
    inliers = z_band[(z_band >= lo - 0.002) & (z_band <= hi + 0.002)]
    return float(np.median(inliers)) if len(inliers) > 0 else float(default_z)


def backproject_depth_roi(
    cam: DepthCameraObservation,
    roi_center_w: np.ndarray,
    roi_radius_m: float,
    z_min_w: float,
    stride: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Back-project one calibrated depth map into world 3D points & unit viewing rays inside the ROI."""
    d = np.asarray(cam.depth_m, dtype=np.float32)
    if d.ndim != 2 or d.size == 0:
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.float64)

    st = stride if stride is not None else (2 if d.shape[1] >= 400 else 1)
    ds = d[::st, ::st]
    H, W = ds.shape
    fx, fy = float(cam.K[0, 0]), float(cam.K[1, 1])
    cx, cy = float(cam.K[0, 2]), float(cam.K[1, 2])
    if fx <= 1e-6 or fy <= 1e-6:
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.float64)

    valid = np.isfinite(ds) & (ds >= cam.near_m) & (ds <= cam.far_m)
    if not np.any(valid):
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.float64)

    vv, uu = np.nonzero(valid)
    z_c = ds[vv, uu].astype(np.float64)
    x_c = (uu.astype(np.float64) * st - cx) * z_c / fx
    y_c = (vv.astype(np.float64) * st - cy) * z_c / fy
    pts_cam = np.stack([x_c, y_c, z_c], axis=-1)

    pos_w = np.asarray(cam.pos_w, dtype=np.float64)
    rot_w = np.asarray(cam.rot_w_cam, dtype=np.float64)
    pts_w = pts_cam @ rot_w.T + pos_w

    center = np.asarray(roi_center_w, dtype=np.float64)
    diff = pts_w - center
    keep = (np.einsum("ij,ij->i", diff, diff) <= roi_radius_m * roi_radius_m) & (pts_w[:, 2] >= z_min_w)
    if not np.any(keep):
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.float64)

    pts_roi = pts_w[keep]
    rays = pts_roi - pos_w
    norms = np.linalg.norm(rays, axis=-1, keepdims=True)
    rays = rays / np.maximum(norms, 1e-8)
    return pts_roi, rays


def mask_points_by_capsules(
    pts_w: np.ndarray,
    capsules: Sequence[tuple[np.ndarray, np.ndarray, float]],
) -> np.ndarray:
    """Return boolean keep mask removing points inside any proprioceptive robot link capsule (p0, p1, r)."""
    n = len(pts_w)
    keep = np.ones(n, dtype=bool)
    if n == 0 or not capsules:
        return keep
    for p0_raw, p1_raw, radius in capsules:
        r = float(radius)
        if r <= 0.0:
            continue
        p0 = np.asarray(p0_raw, dtype=np.float64)
        p1 = np.asarray(p1_raw, dtype=np.float64)
        ab = p1 - p0
        ab2 = float(np.dot(ab, ab))
        ap = pts_w - p0
        if ab2 < 1e-10:
            d2 = np.einsum("ij,ij->i", ap, ap)
        else:
            t = np.clip((ap @ ab) / ab2, 0.0, 1.0)
            closest = p0 + t[:, None] * ab
            diff = pts_w - closest
            d2 = np.einsum("ij,ij->i", diff, diff)
        keep &= d2 > (r * r)
    return keep


def _voxel_downsample(pts: np.ndarray, rays: np.ndarray, voxel_m: float) -> tuple[np.ndarray, np.ndarray]:
    if len(pts) == 0:
        return pts, rays
    keys = np.floor(pts / voxel_m).astype(np.int64)
    _, inv, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    n_vox = len(counts)
    out_pts = np.zeros((n_vox, 3), dtype=np.float64)
    out_rays = np.zeros((n_vox, 3), dtype=np.float64)
    np.add.at(out_pts, inv, pts)
    np.add.at(out_rays, inv, rays)
    out_pts /= counts[:, None]
    r_norm = np.linalg.norm(out_rays, axis=-1, keepdims=True)
    out_rays /= np.maximum(r_norm, 1e-8)
    return out_pts, out_rays


def _connected_clusters(pts: np.ndarray, link_radius_m: float) -> list[np.ndarray]:
    n = len(pts)
    if n == 0:
        return []
    tree = cKDTree(pts)
    pairs = tree.query_pairs(r=link_radius_m)
    parent = np.arange(n, dtype=np.int32)

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = int(parent[x])
        return x

    for i, j in pairs:
        ri, rj = _find(i), _find(j)
        if ri != rj:
            parent[rj] = ri

    groups: dict[int, list[int]] = {}
    for idx in range(n):
        groups.setdefault(_find(idx), []).append(idx)
    return [np.asarray(idxs, dtype=np.int64) for idxs in groups.values()]


def _subdivide_watertight(
    verts: np.ndarray,
    faces: np.ndarray,
    max_edge_m: float = 0.007,
    max_faces: int = 1600,
) -> tuple[np.ndarray, np.ndarray]:
    """Uniformly 1-to-4 subdivide triangles until edge length <= max_edge_m while preserving watertightness."""
    v = np.asarray(verts, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int32)
    for _ in range(5):
        if len(f) * 4 > max_faces:
            break
        e01 = np.linalg.norm(v[f[:, 1]] - v[f[:, 0]], axis=-1)
        e12 = np.linalg.norm(v[f[:, 2]] - v[f[:, 1]], axis=-1)
        e20 = np.linalg.norm(v[f[:, 0]] - v[f[:, 2]], axis=-1)
        longest = float(max(e01.max(), e12.max(), e20.max()))
        if longest <= max_edge_m and len(v) >= 110:
            break

        edge_mid: dict[tuple[int, int], int] = {}
        new_verts = list(v)
        new_faces: list[tuple[int, int, int]] = []

        def _mid(a: int, b: int) -> int:
            key = (a, b) if a < b else (b, a)
            idx = edge_mid.get(key)
            if idx is None:
                idx = len(new_verts)
                new_verts.append(0.5 * (v[a] + v[b]))
                edge_mid[key] = idx
            return idx

        for a, b, c in f:
            ai, bi, ci = int(a), int(b), int(c)
            ab = _mid(ai, bi)
            bc = _mid(bi, ci)
            ca = _mid(ci, ai)
            new_faces.append((ai, ab, ca))
            new_faces.append((ab, bi, bc))
            new_faces.append((ca, bc, ci))
            new_faces.append((ab, bc, ca))

        v = np.asarray(new_verts, dtype=np.float64)
        f = np.asarray(new_faces, dtype=np.int32)
    return v.astype(np.float32), f.astype(np.int32)


def _build_outward_hull_mesh(pts_local: np.ndarray, max_edge_m: float = 0.007) -> tuple[np.ndarray, np.ndarray] | None:
    """Build a strictly watertight, outward-normal triangulated convex hull mesh from local 3D points."""
    if len(pts_local) < 8:
        return None
    try:
        hull = ConvexHull(pts_local, qhull_options="QJ")
    except Exception:
        return None
    if hull.volume < 1e-7:
        return None

    used = np.unique(hull.simplices.reshape(-1))
    remap = np.full(len(pts_local), -1, dtype=np.int32)
    remap[used] = np.arange(len(used), dtype=np.int32)
    verts = pts_local[used].copy()
    faces = remap[hull.simplices].astype(np.int32)

    # Guarantee strictly outward triangle winding relative to interior centroid
    interior = verts.mean(axis=0)
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    normals = np.cross(v1 - v0, v2 - v0)
    centers = (v0 + v1 + v2) / 3.0
    flip = np.einsum("ij,ij->i", normals, centers - interior) < 0.0
    faces[flip] = faces[flip][:, [0, 2, 1]]

    return _subdivide_watertight(verts, faces, max_edge_m=max_edge_m)


def _collect_and_filter_roi_points(
    cameras: Sequence[DepthCameraObservation],
    cage: np.ndarray,
    *,
    mode: str,
    tz: float,
    self_capsules: Sequence[tuple[np.ndarray, np.ndarray, float]],
    hand_sdf_filter: Callable[[np.ndarray], np.ndarray] | None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Back-project ROI points from all cameras, remove robot self-geometry, downsample, and denoise."""
    roi_r = 0.056 if mode == "hook" else 0.135
    z_min = tz + 0.006

    pts_list: list[np.ndarray] = []
    ray_list: list[np.ndarray] = []
    for cam in cameras:
        p, r = backproject_depth_roi(cam, cage, roi_radius_m=roi_r, z_min_w=z_min)
        if len(p) > 0:
            pts_list.append(p)
            ray_list.append(r)
    if not pts_list:
        return None

    pts_all = np.concatenate(pts_list, axis=0)
    rays_all = np.concatenate(ray_list, axis=0)

    # Apply fast capsule masking, then 3mm voxel downsample before exact GPU hand-mesh SDF filtering
    if self_capsules:
        keep = mask_points_by_capsules(pts_all, self_capsules)
        pts_all = pts_all[keep]
        rays_all = rays_all[keep]
    if len(pts_all) < 12:
        return None

    pts_v, rays_v = _voxel_downsample(pts_all, rays_all, voxel_m=0.003)
    if len(pts_v) < 10:
        return None

    if hand_sdf_filter is not None:
        keep_h = np.asarray(hand_sdf_filter(pts_v), dtype=bool)
        pts_v = pts_v[keep_h]
        rays_v = rays_v[keep_h]
    if len(pts_v) < 10:
        return None

    # Radius outlier removal to discard stray depth edges
    tree = cKDTree(pts_v)
    min_nbrs = 3 if mode == "hook" else 4
    inlier = tree.query_ball_point(pts_v, r=0.015, return_length=True) >= min_nbrs
    pts_c = pts_v[inlier]
    rays_c = rays_v[inlier]
    if len(pts_c) < 10:
        return None
    return pts_c, rays_c


def _select_nearest_object_cluster(
    pts_c: np.ndarray,
    rays_c: np.ndarray,
    cage: np.ndarray,
    *,
    mode: str,
    tz: float,
) -> tuple[np.ndarray, np.ndarray, float] | None:
    """Cluster denoised ROI points, pick the graspable cluster closest to the palm cage, and isolate local patch."""
    clusters = _connected_clusters(pts_c, link_radius_m=0.015)
    min_pts = 10 if mode == "hook" else 14
    max_min_dist = 0.080 if mode == "hook" else 0.095
    max_cent_dist = 0.115

    best_idx: np.ndarray | None = None
    best_score = 1e9
    best_dist = 1e9

    for idxs in clusters:
        if len(idxs) < min_pts:
            continue
        cp = pts_c[idxs]
        p_min, p_max = cp.min(axis=0), cp.max(axis=0)
        span = p_max - p_min
        if float(np.linalg.norm(span)) < 0.016:
            continue
        # Reject flat desk mats / coasters / low tray rims (<22mm above tabletop)
        if float(p_max[2]) < tz + 0.022:
            continue
        if float(span[2]) < 0.007 and float(p_min[2]) < tz + 0.040:
            continue

        min_d = float(np.linalg.norm(cp - cage, axis=-1).min())
        cent_d = float(np.linalg.norm(0.5 * (p_min + p_max) - cage))
        if min_d > max_min_dist or cent_d > max_cent_dist:
            continue

        score = 0.65 * min_d + 0.35 * cent_d
        if score < best_score:
            best_score, best_idx, best_dist = score, idxs, min_d

    if best_idx is None:
        return None

    obj_pts, obj_rays = pts_c[best_idx], rays_c[best_idx]

    # Isolate local graspable patch when a cluster merges into a large fixture (e.g. handle + cabinet wall)
    span_xy = obj_pts[:, :2].max(axis=0) - obj_pts[:, :2].min(axis=0)
    max_span_lim = 0.115 if mode == "hook" else 0.145
    if float(span_xy.max()) > max_span_lim:
        seed_pt = obj_pts[int(np.argmin(np.linalg.norm(obj_pts - cage, axis=-1)))]
        patch_r = 0.046 if mode == "hook" else 0.075
        local_mask = np.linalg.norm(obj_pts - seed_pt, axis=-1) <= patch_r
        if int(local_mask.sum()) >= 10:
            obj_pts, obj_rays = obj_pts[local_mask], obj_rays[local_mask]

    return obj_pts, obj_rays, best_dist


def _complete_object_surface(
    obj_pts: np.ndarray,
    obj_rays: np.ndarray,
    *,
    mode: str,
    tz: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Complete partial depth views via 2.5D tabletop support or modest ray-thickening for elevated handles."""
    min_z = float(obj_pts[:, 2].min())
    is_tabletop = (mode != "hook") and (min_z <= tz + 0.085)

    if is_tabletop:
        z_floor = tz + 0.001
        bottom_pts = obj_pts.copy()
        bottom_pts[:, 2] = z_floor
        mid_pts = obj_pts.copy()
        mid_pts[:, 2] = 0.5 * (obj_pts[:, 2] + z_floor)
        completed = np.concatenate([obj_pts, mid_pts, bottom_pts], axis=0)
    else:
        back_thick = 0.015
        mid_pts = obj_pts + (0.5 * back_thick) * obj_rays
        back_pts = obj_pts + back_thick * obj_rays
        completed = np.concatenate([obj_pts, mid_pts, back_pts], axis=0)

    c_min, c_max = completed.min(axis=0), completed.max(axis=0)
    center_w = 0.5 * (c_min + c_max)
    extent_m = c_max - c_min

    if float(extent_m.min()) < 0.006:
        jitter = np.array(
            [[0.004, 0, 0], [-0.004, 0, 0], [0, 0.004, 0], [0, -0.004, 0], [0, 0, 0.004], [0, 0, -0.004]]
        )
        completed = np.concatenate([completed, center_w + jitter], axis=0)
        c_min, c_max = completed.min(axis=0), completed.max(axis=0)
        center_w = 0.5 * (c_min + c_max)
        extent_m = c_max - c_min

    return completed, center_w, extent_m, is_tabletop


def reconstruct_target_from_rgbd(
    cameras: Sequence[DepthCameraObservation],
    cage_pos_w: np.ndarray,
    mode: str = "power",
    self_capsules: Sequence[tuple[np.ndarray, np.ndarray, float]] = (),
    hand_sdf_filter: Callable[[np.ndarray], np.ndarray] | None = None,
    table_z_w: float | None = None,
    default_table_z: float = 0.0,
) -> PerceivedGraspTarget | None:
    """Segment & reconstruct the target object inside the grasp cage purely from onboard RGB-D depth maps.

    Args:
        cameras: Calibrated onboard depth observations (``ego``, ``left_wrist``, ``right_wrist``).
        cage_pos_w: World 3D position of the active hand's grasp cage center (from robot FK).
        mode: Hand grasp preset (``power``, ``pinch``, ``tripod``, ``hook``, ``open``).
        self_capsules: Proprioceptive robot link capsules ``(p0_w, p1_w, radius_m)`` to filter out.
        hand_sdf_filter: Optional callback ``(pts_w: (N,3)) -> keep_mask: (N,) bool`` using exact
            proprioceptive active-hand mesh SDF for sub-millimeter finger self-masking.
        table_z_w: Optional calibrated tabletop height; when None, estimated directly from ``ego`` depth.
        default_table_z: Fallback workbench height if ``ego`` sees too few table pixels.

    Returns:
        ``PerceivedGraspTarget`` with watertight mesh in local centroid frame, or ``None`` if empty air.
    """
    t0 = time.perf_counter()
    cage = np.asarray(cage_pos_w, dtype=np.float64)
    tz = float(table_z_w) if table_z_w is not None else estimate_table_z(cameras, default_z=default_table_z)

    filtered = _collect_and_filter_roi_points(
        cameras, cage, mode=mode, tz=tz, self_capsules=self_capsules, hand_sdf_filter=hand_sdf_filter
    )
    if filtered is None:
        return None
    pts_c, rays_c = filtered

    selected = _select_nearest_object_cluster(pts_c, rays_c, cage, mode=mode, tz=tz)
    if selected is None:
        return None
    obj_pts, obj_rays, best_dist = selected

    completed, center_w, extent_m, is_tabletop = _complete_object_surface(obj_pts, obj_rays, mode=mode, tz=tz)
    mesh = _build_outward_hull_mesh(completed - center_w, max_edge_m=0.007)
    if mesh is None:
        return None
    verts_local, faces = mesh

    return PerceivedGraspTarget(
        center_w=center_w,
        verts_local=verts_local,
        faces=faces,
        points_w=obj_pts,
        point_count=len(obj_pts),
        dist_to_cage_m=float(best_dist),
        extent_m=extent_m,
        is_tabletop=bool(is_tabletop),
        table_z_w=float(tz),
        perception_ms=(time.perf_counter() - t0) * 1000.0,
    )


def surface_distances_to_points(query_pts_w: np.ndarray, surface_pts_w: np.ndarray) -> np.ndarray:
    """Compute Euclidean distance (meters) from each query point to the nearest perceived RGB-D surface point."""
    q = np.asarray(query_pts_w, dtype=np.float64)
    if surface_pts_w is None or len(surface_pts_w) == 0:
        return np.full(len(q), 9.9, dtype=np.float64)
    tree = cKDTree(np.asarray(surface_pts_w, dtype=np.float64))
    dists, _ = tree.query(q, k=1)
    return np.asarray(dists, dtype=np.float64)
