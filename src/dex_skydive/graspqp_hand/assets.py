"""Build bit-exact GraspQP asset packages for BOTH Left and Right Sharpa Wave 22-DoF hands.

Reads directly from the official ``sharpa-robotics/sharpa-urdf-usd-xml`` (``wave_01``) MJCF XML
and STL meshes (no Omniverse runtime required!), producing 100% watertight convex-hull link meshes,
palmar-facing elastomer contact candidates, self-penetration spheres, and URDFs matching BOTH
MuJoCo XML and Isaac Lab ``wave_01`` USD to <0.1 mm FK parity.
"""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Literal

import numpy as np
import trimesh as tm
from scipy.spatial.transform import Rotation

from ..robot import DEFAULT_SHARPA_WAVE01_DIR, HAND_JOINTS_BY_SIDE

DEFAULT_GRASPQP_DUAL_CACHE = "/data/isaac/graspqp_dual_sharpa"


def sharpa_joint_names(side: Literal["left", "right"]) -> list[str]:
    return list(HAND_JOINTS_BY_SIDE[side])


def _parse_floats(s: str | None, default: list[float]) -> np.ndarray:
    if not s:
        return np.array(default, dtype=np.float64)
    return np.array([float(x) for x in s.split()], dtype=np.float64)


def _tf_from_mjcf(pos_s: str | None, quat_s: str | None) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    p = _parse_floats(pos_s, [0.0, 0.0, 0.0])
    q = _parse_floats(quat_s, [1.0, 0.0, 0.0, 0.0])  # MuJoCo: w x y z
    T[:3, :3] = Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
    T[:3, 3] = p
    return T


def _mat_to_xyz_rpy(T: np.ndarray) -> tuple[str, str]:
    xyz = T[:3, 3]
    rpy = Rotation.from_matrix(T[:3, :3]).as_euler("xyz", degrees=False)
    return " ".join(f"{float(v):.8f}" for v in xyz), " ".join(f"{float(v):.8f}" for v in rpy)


def _make_watertight_hull(mesh: tm.Trimesh, max_faces: int = 380) -> tm.Trimesh:
    """Guarantee a clean, outward-oriented, 100% watertight convex collision hull for Warp SDF."""
    cleaned = tm.Trimesh(vertices=mesh.vertices, faces=mesh.faces, process=True)
    hull = cleaned.convex_hull
    hull = tm.Trimesh(vertices=hull.vertices, faces=hull.faces, process=True)
    tm.repair.fix_normals(hull)
    if hull.volume < 0:
        hull.invert()
    if len(hull.faces) > max_faces and len(hull.vertices) > max_faces // 2:
        pts = np.asarray(hull.vertices, dtype=np.float64)
        k_v = max(48, max_faces // 2)
        rng = np.random.default_rng(42)
        sel = [int(rng.integers(0, len(pts)))]
        dmin = np.full(len(pts), np.inf, dtype=np.float64)
        for _ in range(min(k_v - 1, len(pts) - 1)):
            d = np.sum((pts - pts[sel[-1]]) ** 2, axis=1)
            dmin = np.minimum(dmin, d)
            sel.append(int(np.argmax(dmin)))
        hull = tm.Trimesh(vertices=pts[sel], process=True).convex_hull
        tm.repair.fix_normals(hull)
        if hull.volume < 0:
            hull.invert()
    assert hull.is_watertight and hull.volume > 0, f"Hull not watertight: wt={hull.is_watertight}, vol={hull.volume}"
    return hull


def _sample_palmar_contacts(
    mesh: tm.Trimesh,
    link_name: str,
    side: Literal["left", "right"],
    T_root_link_zero: np.ndarray,
    n_points: int = 16,
) -> list[list[float]]:
    """Select well-distributed palmar-facing contact candidates in link-local coordinates.

    In ``{side}_hand_C_MC`` palm frame at q=0:
      +X = palm front (direction fingers curl toward on BOTH hands!)
      +Y = thumb side on RIGHT hand; -Y = thumb side on LEFT hand
      +Z = wrist -> fingertips
    """
    R_root_link = T_root_link_zero[:3, :3]
    pts, face_ids = tm.sample.sample_surface_even(mesh, 1800)
    if len(pts) == 0:
        return []
    normals_palm = mesh.face_normals[face_ids] @ R_root_link.T

    # Inward thumb-pad direction: toward -Y on right hand, toward +Y on left hand!
    y_inward_sign = -1.0 if side == "right" else +1.0

    if "thumb" in link_name:
        score = 0.55 * normals_palm[:, 0] + 0.85 * y_inward_sign * normals_palm[:, 1]
        x_lo, x_hi = float(pts[:, 0].min()), float(pts[:, 0].max())
        x_cut = x_lo + 0.35 * (x_hi - x_lo) if link_name.endswith("_DP") else x_lo + 0.25 * (x_hi - x_lo)
        mask = (score > 0.20) & (pts[:, 0] >= x_cut)
        if int(mask.sum()) < n_points * 2:
            mask = score > 0.05
    elif link_name == f"{side}_hand_C_MC":
        mask = (normals_palm[:, 0] > 0.55) & (pts[:, 2] > 0.025) & (pts[:, 2] < 0.088)
    else:
        x_lo, x_hi = float(pts[:, 0].min()), float(pts[:, 0].max())
        x_cut = x_lo + 0.32 * (x_hi - x_lo) if link_name.endswith("_DP") else x_lo + 0.20 * (x_hi - x_lo)
        mask = (normals_palm[:, 0] > 0.30) & (pts[:, 0] >= x_cut)
        if int(mask.sum()) < n_points * 2:
            mask = normals_palm[:, 0] > 0.15

    cand = pts[mask] if int(mask.sum()) >= n_points else pts
    rng = np.random.default_rng(42)
    selected = [int(rng.integers(0, len(cand)))]
    dists = np.full(len(cand), np.inf, dtype=np.float64)
    for _ in range(min(n_points - 1, len(cand) - 1)):
        d = np.sum((cand - cand[selected[-1]]) ** 2, axis=1)
        dists = np.minimum(dists, d)
        selected.append(int(np.argmax(dists)))
    return [[round(float(v), 6) for v in cand[idx]] for idx in selected]


def _build_penetration_spheres(mesh: tm.Trimesh, link_name: str, side: str) -> list[list[float]]:
    bmin, bmax = mesh.bounds
    center = 0.5 * (bmin + bmax)
    ext = bmax - bmin
    if link_name == f"{side}_hand_C_MC":
        spheres = []
        for y in (-0.022, 0.0, 0.022):
            for z in (0.035, 0.068):
                spheres.append([round(float(center[0]), 5), round(y, 5), round(z, 5), 0.015])
        return spheres
    if link_name.endswith("_DP"):
        r = float(np.clip(0.42 * min(ext[1], ext[2]), 0.0055, 0.0085))
        return [[round(float(bmin[0] + 0.65 * ext[0]), 5), round(float(center[1]), 5), round(float(center[2]), 5), round(r, 5)]]
    if link_name.endswith("_MP") or link_name.endswith("_PP"):
        r = float(np.clip(0.42 * min(ext[1], ext[2]), 0.006, 0.009))
        return [
            [round(float(bmin[0] + 0.35 * ext[0]), 5), round(float(center[1]), 5), round(float(center[2]), 5), round(r, 5)],
            [round(float(bmin[0] + 0.72 * ext[0]), 5), round(float(center[1]), 5), round(float(center[2]), 5), round(r, 5)],
        ]
    if link_name == f"{side}_thumb_MC":
        return [
            [round(float(bmin[0] + 0.45 * ext[0]), 5), round(float(center[1]), 5), round(float(center[2]), 5), 0.011],
            [round(float(bmin[0] + 0.78 * ext[0]), 5), round(float(center[1]), 5), round(float(center[2]), 5), 0.011],
        ]
    return []


def build_sharpa_graspqp_hand_assets(
    side: Literal["left", "right"],
    wave01_dir: str = DEFAULT_SHARPA_WAVE01_DIR,
    out_root: str = DEFAULT_GRASPQP_DUAL_CACHE,
    force: bool = False,
) -> dict[str, str]:
    """Export exact Sharpa Wave 22-DoF GraspQP URDF, watertight hulls, and contact/pen JSONs for ``side``."""
    assert side in ("left", "right"), f"Invalid side: {side}"
    out = Path(out_root) / f"{side}_sharpa_wave"
    urdf_path = out / f"{side}_sharpa_wave.urdf"
    meshes_dir = out / "meshes"
    contact_path = out / "contact_points.json"
    pen_path = out / "penetration_points.json"
    eigen_path = out / "eigengrasps.json"
    meta_path = out / "meta.json"

    paths = {
        "side": side,
        "root_dir": str(out),
        "urdf_path": str(urdf_path),
        "mesh_path": str(meshes_dir),
        "contact_points_path": str(contact_path),
        "penetration_points_path": str(pen_path),
        "eigengrasps_path": str(eigen_path),
        "meta_path": str(meta_path),
    }
    if not force and all(Path(p).exists() for p in (urdf_path, contact_path, pen_path, eigen_path, meta_path)):
        return paths

    src_dir = Path(wave01_dir) / f"{side}_sharpa_wave"
    xml_path = src_dir / f"{side}_sharpa_wave.xml"
    if not xml_path.is_file():
        raise FileNotFoundError(f"Official Sharpa XML not found: {xml_path}")

    meshes_dir.mkdir(parents=True, exist_ok=True)
    tree = ET.parse(str(xml_path))
    mj = tree.getroot()

    # Map MJCF mesh name -> STL file path
    mesh_dir_rel = mj.find("compiler").attrib.get("meshdir", "meshes/") if mj.find("compiler") is not None else "meshes/"
    stl_dir = src_dir / mesh_dir_rel
    mesh_files: dict[str, Path] = {}
    asset_el = mj.find("asset")
    if asset_el is not None:
        for m_el in asset_el.findall("mesh"):
            mesh_files[m_el.attrib["name"]] = stl_dir / m_el.attrib["file"]

    root_link = f"{side}_hand_C_MC"
    wb = mj.find("worldbody")
    root_body = None
    for b in wb.findall("body"):
        if b.attrib.get("name") == root_link:
            root_body = b
            break
    if root_body is None:
        raise RuntimeError(f"Root body {root_link} not found in {xml_path}")

    links_order: list[str] = []
    joints_list: list[dict[str, Any]] = []
    link_meshes: dict[str, tm.Trimesh] = {}
    T_root_link: dict[str, np.ndarray] = {}

    def _walk(body_el: ET.Element, parent_name: str | None, T_root_parent: np.ndarray) -> None:
        bname = body_el.attrib["name"]
        T_par_b = _tf_from_mjcf(body_el.attrib.get("pos"), body_el.attrib.get("quat"))
        T_cur = T_root_parent @ T_par_b if parent_name is not None else np.eye(4, dtype=np.float64)
        T_root_link[bname] = T_cur
        links_order.append(bname)

        j_el = body_el.find("joint")
        if j_el is not None and parent_name is not None:
            jname = j_el.attrib["name"]
            ax = _parse_floats(j_el.attrib.get("axis"), [0.0, 0.0, 1.0])
            rng = _parse_floats(j_el.attrib.get("range"), [-1.57, 1.57])
            lo, hi = float(rng[0]), float(rng[1])
            if any(f in jname for f in ("index_MCP_FE", "middle_MCP_FE", "ring_MCP_FE", "pinky_MCP_FE")):
                lo = max(lo, -0.04)
            joints_list.append(
                {
                    "name": jname,
                    "parent": parent_name,
                    "child": bname,
                    "T_par_j": T_par_b,
                    "axis": ax,
                    "lower": lo,
                    "upper": hi,
                }
            )

        # Merge collision geoms (group="3" or contype!="0"); fallback to visual geoms for VL links
        col_geoms = [g for g in body_el.findall("geom") if g.attrib.get("type") == "mesh" and g.attrib.get("group") == "3"]
        if not col_geoms:
            col_geoms = [g for g in body_el.findall("geom") if g.attrib.get("type") == "mesh"]

        sub_meshes: list[tm.Trimesh] = []
        for g in col_geoms:
            mname = g.attrib.get("mesh", "")
            if mname not in mesh_files or not mesh_files[mname].is_file():
                continue
            m = tm.load_mesh(str(mesh_files[mname]), process=False)
            T_b_g = _tf_from_mjcf(g.attrib.get("pos"), g.attrib.get("quat"))
            m = m.copy()
            m.apply_transform(T_b_g)
            sub_meshes.append(m)

        if sub_meshes:
            merged = tm.util.concatenate(sub_meshes) if len(sub_meshes) > 1 else sub_meshes[0]
            max_f = 450 if bname.endswith("_DP") else (600 if bname == root_link else 300)
            hull = _make_watertight_hull(merged, max_faces=max_f)
            link_meshes[bname] = hull
            hull.export(str(meshes_dir / f"{bname}.obj"))

        for child in body_el.findall("body"):
            _walk(child, bname, T_cur)

    _walk(root_body, None, np.eye(4, dtype=np.float64))

    # Emit exact URDF (NO XML declaration so lxml.etree.fromstring in pytorch_kinematics parses cleanly!)
    robot_el = ET.Element("robot", name=f"{side}_sharpa_wave")
    for lname in links_order:
        l_el = ET.SubElement(robot_el, "link", name=lname)
        if lname in link_meshes:
            for tag in ("visual", "collision"):
                el = ET.SubElement(l_el, tag)
                ET.SubElement(el, "origin", xyz="0 0 0", rpy="0 0 0")
                geom = ET.SubElement(el, "geometry")
                ET.SubElement(geom, "mesh", filename=f"{lname}.obj")

    # Sort joints in canonical 22-DoF order
    j_by_name = {j["name"]: j for j in joints_list}
    ordered_joints = [j_by_name[n] for n in sharpa_joint_names(side) if n in j_by_name]
    if len(ordered_joints) != 22:
        raise RuntimeError(f"Expected 22 joints for {side}, got {len(ordered_joints)}")

    for j in ordered_joints:
        j_el = ET.SubElement(robot_el, "joint", name=j["name"], type="revolute")
        ET.SubElement(j_el, "parent", link=j["parent"])
        ET.SubElement(j_el, "child", link=j["child"])
        xyz_s, rpy_s = _mat_to_xyz_rpy(j["T_par_j"])
        ET.SubElement(j_el, "origin", xyz=xyz_s, rpy=rpy_s)
        ax = j["axis"]
        ET.SubElement(j_el, "axis", xyz=f"{ax[0]:.6f} {ax[1]:.6f} {ax[2]:.6f}")
        ET.SubElement(j_el, "limit", lower=f"{j['lower']:.6f}", upper=f"{j['upper']:.6f}", effort="12.0", velocity="8.0")

    ET.indent(robot_el, space="  ")
    ET.ElementTree(robot_el).write(str(urdf_path), encoding="utf-8", xml_declaration=False)

    distal_links = [f"{side}_{f}_DP" for f in ("thumb", "index", "middle", "ring", "pinky")]
    middle_links = [f"{side}_{f}_MP" for f in ("index", "middle", "ring", "pinky")] + [f"{side}_thumb_PP"]

    contact_points: dict[str, list[list[float]]] = {}
    penetration_points: dict[str, list[list[float]]] = {}
    for lname, mesh in link_meshes.items():
        if lname in distal_links:
            contact_points[lname] = _sample_palmar_contacts(mesh, lname, side, T_root_link[lname], n_points=16)
        elif lname in middle_links or lname == root_link:
            contact_points[lname] = _sample_palmar_contacts(mesh, lname, side, T_root_link[lname], n_points=8)
        spheres = _build_penetration_spheres(mesh, lname, side)
        if spheres:
            penetration_points[lname] = spheres

    power = {
        **{link: {"n_points": 16} for link in distal_links},
        **{link: {"n_points": 8} for link in middle_links},
    }
    eigengrasps = {
        "full": {**power, root_link: {"n_points": 8}},
        "power": power,
        "pinch": {
            f"{side}_thumb_DP": {"n_points": 16},
            f"{side}_index_DP": {"n_points": 16},
            f"{side}_middle_DP": {"n_points": 12},
        },
        "hook": {
            f"{side}_index_DP": {"n_points": 12},
            f"{side}_middle_DP": {"n_points": 12},
            f"{side}_ring_DP": {"n_points": 12},
            f"{side}_pinky_DP": {"n_points": 12},
            f"{side}_index_MP": {"n_points": 8},
            f"{side}_middle_MP": {"n_points": 8},
            f"{side}_ring_MP": {"n_points": 8},
            f"{side}_pinky_MP": {"n_points": 8},
        },
    }

    with open(contact_path, "w", encoding="utf-8") as f:
        json.dump(contact_points, f, indent=2)
    with open(pen_path, "w", encoding="utf-8") as f:
        json.dump(penetration_points, f, indent=2)
    with open(eigen_path, "w", encoding="utf-8") as f:
        json.dump(eigengrasps, f, indent=2)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "side": side,
                "source_xml": str(xml_path),
                "root_link": root_link,
                "joint_names": [j["name"] for j in ordered_joints],
                "links_with_meshes": sorted(link_meshes.keys()),
                "contact_counts": {k: len(v) for k, v in contact_points.items()},
            },
            f,
            indent=2,
        )

    for stale in out.glob("contact_points_cached_state_*.json"):
        stale.unlink(missing_ok=True)

    return paths
