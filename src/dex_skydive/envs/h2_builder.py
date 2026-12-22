"""Build the unified Unitree H2 + Dual-Arm (Left & Right) Sharpa Wave 22-DoF MuJoCo XML.

Combines:
  - Official Unitree H2 humanoid (``unitreerobotics/unitree_ros/robots/h2_description/H2.urdf``)
    with full standing body (legs, pelvis, torso, head pitched toward the workbench) and both
    7-DoF arms (14 active arm DoFs).
  - Official Left & Right Sharpa Wave 22-DoF hands (``sharpa-robotics/sharpa-urdf-usd-xml/wave_01``)
    welded onto ``left_wrist_yaw_link`` and ``right_wrist_yaw_link`` at ergonomic 112 deg palm-down
    angles (44 active finger DoFs; 58 total active manipulation DoFs).

Outputs a self-contained, standalone MuJoCo MJCF file at
``/data/isaac/h2_dual_sharpa_mjcf/h2_dual_sharpa.xml`` ready to be included or attached into any
MuJoCo task environment.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from ..robot import (
    ACTIVE_ARM_JOINTS,
    DEFAULT_H2_DESC_DIR,
    DEFAULT_SHARPA_WAVE01_DIR,
    FIXED_POSTURE_Q,
    GRASP_SITE_LOCAL,
    WRIST_CAM_LOCAL,
    WRIST_MOUNT_PITCH_DEG,
    WRIST_MOUNT_POS,
)

DEFAULT_H2_MJCF_OUT_DIR = "/data/isaac/h2_dual_sharpa_mjcf"


def _fmt_vec(v: np.ndarray | list[float] | tuple[float, ...]) -> str:
    return " ".join(f"{float(x):.6f}" for x in v)


def _rpy_to_quat_wxyz(rpy: list[float]) -> np.ndarray:
    q = Rotation.from_euler("xyz", rpy, degrees=False).as_quat()  # x y z w
    return np.array([q[3], q[0], q[1], q[2]], dtype=np.float64)


def _lookat_xyaxes(eye: tuple[float, float, float], tgt: tuple[float, float, float], up_ref: tuple[float, float, float]) -> str:
    """Compute MuJoCo camera xyaxes='rx ry rz ux uy uz' looking from eye toward tgt."""
    fwd = np.asarray(tgt, dtype=np.float64) - np.asarray(eye, dtype=np.float64)
    fwd = fwd / max(float(np.linalg.norm(fwd)), 1e-8)
    right = np.cross(fwd, np.asarray(up_ref, dtype=np.float64))
    right = right / max(float(np.linalg.norm(right)), 1e-8)
    up = np.cross(right, fwd)
    up = up / max(float(np.linalg.norm(up)), 1e-8)
    return _fmt_vec(np.concatenate([right, up]))


def _h2_link_rgba(link_name: str) -> str:
    """Unitree H2 signature colorway: satin titanium silver armor & face + matte carbon joints/pelvis."""
    if any(tok in link_name for tok in ("pelvis", "waist", "ankle_pitch", "hip_pitch", "wrist_pitch", "wrist_yaw")):
        return "0.16 0.18 0.21 1"
    if "head" in link_name:
        return "0.75 0.78 0.82 1"
    if "torso" in link_name:
        return "0.78 0.80 0.84 1"
    return "0.72 0.75 0.79 1"


def _copy_sharpa_subtree(
    src_xml: Path,
    side: str,
    asset_el: ET.Element,
    actuator_el: ET.Element,
    contact_el: ET.Element,
) -> ET.Element:
    """Parse official wave_01/{side}_sharpa_wave.xml and return its root body element + register assets/actuators."""
    tree = ET.parse(str(src_xml))
    root = tree.getroot()
    src_meshes = src_xml.parent / "meshes"

    # 1. Copy mesh assets with unique {side}_ prefix & absolute file paths
    mesh_rename: dict[str, str] = {}
    src_asset = root.find("asset")
    if src_asset is not None:
        for m in src_asset.findall("mesh"):
            orig_name = m.attrib["name"]
            new_name = f"sw_{side}_{orig_name}"
            mesh_rename[orig_name] = new_name
            stl_path = (src_meshes / m.attrib["file"]).resolve()
            ET.SubElement(asset_el, "mesh", name=new_name, file=str(stl_path))

    # 2. Clone root body ({side}_hand_C_MC) and style/rename meshes
    wb = root.find("worldbody")
    hand_root = None
    for b in wb.findall("body"):
        if b.attrib.get("name") == f"{side}_hand_C_MC":
            hand_root = b
            break
    if hand_root is None:
        raise RuntimeError(f"Root body {side}_hand_C_MC not found in {src_xml}")

    # Apply wrist mount offset & 112-deg ergonomic palm-down rotation
    q_mount = _rpy_to_quat_wxyz([0.0, math.radians(WRIST_MOUNT_PITCH_DEG), 0.0])
    hand_root.attrib["pos"] = _fmt_vec(WRIST_MOUNT_POS)
    hand_root.attrib["quat"] = _fmt_vec(q_mount)

    # Add grasp site on palm body for DLS-IK and GraspQP telemetry
    ET.SubElement(
        hand_root,
        "site",
        name=f"{side}_grasp_site",
        pos=_fmt_vec(GRASP_SITE_LOCAL[side]),
        size="0.004",
        rgba="0.15 0.85 1.0 0.55" if side == "right" else "0.95 0.60 0.15 0.55",
        group="4",
    )

    # Rigidly mounted palmar under-wrist RGB-D camera looking across palm & fingertips at object interaction
    w_eye, w_tgt = WRIST_CAM_LOCAL[side]
    ET.SubElement(
        hand_root,
        "camera",
        name=f"{side}_wrist_cam",
        pos=_fmt_vec(w_eye),
        xyaxes=_lookat_xyaxes(w_eye, w_tgt, (-1.0, 0.0, 0.0)),
        fovy="70",
    )

    for el in hand_root.iter():
        if el.tag == "body":
            el.attrib["gravcomp"] = "1"
        elif el.tag == "geom":
            if "mesh" in el.attrib and el.attrib["mesh"] in mesh_rename:
                el.attrib["mesh"] = mesh_rename[el.attrib["mesh"]]
            gname = el.attrib.get("name", "")
            grp = el.attrib.get("group", "")
            if "elastomer" in gname and grp == "1":
                if "thumb" in gname or "TH" in el.attrib.get("mesh", ""):
                    el.attrib["rgba"] = "0.95 0.45 0.14 1"
                elif "index" in gname:
                    el.attrib["rgba"] = "0.14 0.78 0.90 1"
                else:
                    el.attrib["rgba"] = "0.18 0.84 0.36 1"
            elif grp == "1":
                el.attrib["rgba"] = "0.86 0.88 0.91 1"
            if grp == "3":
                # High-friction silicone elastomer grip + smooth contact compliance
                if "elastomer" in gname:
                    el.attrib["friction"] = "1.70 0.020 0.006"
                    el.attrib["solref"] = "0.014 1.0"
                    el.attrib["solimp"] = "0.92 0.98 0.001"
                else:
                    el.attrib["friction"] = "1.20 0.015 0.004"
            # Remove class attribute so standalone XML doesn't rely on external class scoping
            el.attrib.pop("class", None)
        elif el.tag == "joint":
            # Clamp 4-finger MCP_FE lower limit to -0.04 rad (anti-hyperextension)
            jn = el.attrib.get("name", "")
            if any(f in jn for f in ("index_MCP_FE", "middle_MCP_FE", "ring_MCP_FE", "pinky_MCP_FE")):
                parts = [float(x) for x in el.attrib.get("range", "-0.17 1.57").split()]
                el.attrib["range"] = f"{max(parts[0], -0.04):.6f} {parts[1]:.6f}"
            jclass = el.attrib.pop("class", "")
            if jclass == "CMC_joint":
                el.attrib.update({"armature": "0.0032", "frictionloss": "0.10", "damping": "0.04"})
            elif jclass == "MCP_joint":
                el.attrib.update({"armature": "0.0026", "frictionloss": "0.06", "damping": "0.03"})
            elif jclass == "PIP_joint":
                el.attrib.update({"armature": "0.0008", "frictionloss": "0.015", "damping": "0.015"})
            elif jclass == "DIP_joint":
                el.attrib.update({"armature": "0.0006", "frictionloss": "0.008", "damping": "0.010"})
            else:
                el.attrib.update({"armature": "0.0005", "frictionloss": "0.012", "damping": "0.015"})

    # 3. Copy position actuators with crisp, realistic human-like finger compliance
    src_act = root.find("actuator")
    if src_act is not None:
        for a in src_act.findall("position"):
            jn = a.attrib["joint"]
            kp = float(a.attrib.get("kp", "2.0"))
            if any(tok in jn for tok in ("PIP", "DIP", "IP")):
                kp = max(kp, 3.2)
            elif "MCP" in jn:
                kp = max(kp, 5.5)
            else:
                kp = max(kp, 6.5)
            ET.SubElement(
                actuator_el,
                "position",
                name=a.attrib["name"],
                joint=jn,
                kp=f"{kp:.2f}",
                dampratio="1.0",
                forcerange="-10.5 10.5",
                inheritrange="1.0",
            )

    # 4. Copy internal hand contact exclusions + wrist-to-palm exclusion
    ET.SubElement(contact_el, "exclude", body1=f"{side}_wrist_yaw_link", body2=f"{side}_hand_C_MC")
    ET.SubElement(contact_el, "exclude", body1=f"{side}_wrist_pitch_link", body2=f"{side}_hand_C_MC")
    src_con = root.find("contact")
    if src_con is not None:
        for ex in src_con.findall("exclude"):
            ET.SubElement(contact_el, "exclude", body1=ex.attrib["body1"], body2=ex.attrib["body2"])

    return hand_root


def build_h2_dual_sharpa_mjcf(
    h2_desc_dir: str = DEFAULT_H2_DESC_DIR,
    sharpa_wave01_dir: str = DEFAULT_SHARPA_WAVE01_DIR,
    out_dir: str = DEFAULT_H2_MJCF_OUT_DIR,
    force: bool = False,
) -> Path:
    """Generate and save ``h2_dual_sharpa.xml`` (Unitree H2 + Left & Right Sharpa Wave 22-DoF)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    xml_out = out / "h2_dual_sharpa.xml"
    newest_src = max(
        Path(__file__).stat().st_mtime,
        (Path(__file__).resolve().parent.parent / "robot.py").stat().st_mtime,
    )
    if xml_out.is_file() and not force and xml_out.stat().st_mtime >= newest_src:
        return xml_out

    h2_dir = Path(h2_desc_dir)
    urdf_path = h2_dir / "H2.urdf"
    if not urdf_path.is_file():
        raise FileNotFoundError(f"Unitree H2 URDF not found: {urdf_path}")

    urdf = ET.parse(str(urdf_path)).getroot()

    # Parse URDF links & joints
    links_by_name: dict[str, ET.Element] = {link.attrib["name"]: link for link in urdf.findall("link")}
    children_of: dict[str, list[dict[str, Any]]] = {}
    for j in urdf.findall("joint"):
        nm = j.attrib["name"]
        ch = j.find("child").attrib["link"]
        # Replace H2 stub hands with Left & Right Sharpa Wave 22-DoF!
        if ch in ("left_hand_link", "right_hand_link") or nm in ("left_hand_joint", "right_hand_joint"):
            continue
        par = j.find("parent").attrib["link"]
        orig = j.find("origin")
        xyz = [float(x) for x in orig.attrib.get("xyz", "0 0 0").split()] if orig is not None else [0.0, 0.0, 0.0]
        rpy = [float(x) for x in orig.attrib.get("rpy", "0 0 0").split()] if orig is not None else [0.0, 0.0, 0.0]
        ax_el = j.find("axis")
        ax = [float(x) for x in ax_el.attrib.get("xyz", "0 0 1").split()] if ax_el is not None else [0.0, 0.0, 1.0]
        lim = j.find("limit")
        lo = float(lim.attrib.get("lower", "-3.14")) if lim is not None else -3.14
        hi = float(lim.attrib.get("upper", "3.14")) if lim is not None else 3.14
        children_of.setdefault(par, []).append(
            {"name": nm, "type": j.attrib["type"], "parent": par, "child": ch, "xyz": xyz, "rpy": rpy, "axis": ax, "lo": lo, "hi": hi}
        )

    mj = ET.Element("mujoco", model="unitree_h2_dual_sharpa")
    ET.SubElement(mj, "compiler", angle="radian", autolimits="true")
    asset_el = ET.SubElement(mj, "asset")
    wb_el = ET.SubElement(mj, "worldbody")
    actuator_el = ET.SubElement(mj, "actuator")
    contact_el = ET.SubElement(mj, "contact")

    registered_meshes: set[str] = set()

    def _register_h2_mesh(mesh_rel: str) -> str:
        stl_path = (h2_dir / mesh_rel).resolve()
        mname = f"h2_{stl_path.stem}"
        if mname not in registered_meshes:
            ET.SubElement(asset_el, "mesh", name=mname, file=str(stl_path))
            registered_meshes.add(mname)
        return mname

    # Build H2 body tree recursively (pelvis anchored at 0,0,0 — parent scene places pelvis at standing height!)
    def _build_body(parent_el: ET.Element, link_name: str, joint_info: dict[str, Any] | None) -> None:
        attrs = {"name": link_name, "gravcomp": "1"}
        if joint_info is not None:
            attrs["pos"] = _fmt_vec(joint_info["xyz"])
            q_orig = Rotation.from_euler("xyz", joint_info["rpy"], degrees=False)
            # Bake fixed non-arm posture angles (like head_pitch=+0.42) right into body orientation!
            if joint_info["type"] == "revolute" and joint_info["name"] not in ACTIVE_ARM_JOINTS:
                q_fix = FIXED_POSTURE_Q.get(joint_info["name"], 0.0)
                if abs(q_fix) > 1e-6:
                    q_orig = q_orig * Rotation.from_rotvec(np.array(joint_info["axis"]) * q_fix)
            q_xyzw = q_orig.as_quat()
            attrs["quat"] = _fmt_vec([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]])
        else:
            attrs["pos"] = "0 0 0"

        b_el = ET.SubElement(parent_el, "body", **attrs)

        # Inertial from URDF
        l_urdf = links_by_name.get(link_name)
        if l_urdf is not None:
            iner = l_urdf.find("inertial")
            if iner is not None:
                m_el = iner.find("mass")
                mass = max(float(m_el.attrib.get("value", "0.2")), 0.05) if m_el is not None else 0.2
                orig = iner.find("origin")
                ixyz = orig.attrib.get("xyz", "0 0 0") if orig is not None else "0 0 0"
                # Stable diagonal inertia fallback if URDF off-diagonals are poorly conditioned
                ET.SubElement(b_el, "inertial", pos=ixyz, mass=f"{mass:.5f}", diaginertia="0.004 0.004 0.004")

            # Visual mesh (group 1, non-colliding)
            rgba = _h2_link_rgba(link_name)
            for vis in l_urdf.findall("visual"):
                g = vis.find("geometry")
                m = g.find("mesh") if g is not None else None
                if m is None or "filename" not in m.attrib:
                    continue
                mname = _register_h2_mesh(m.attrib["filename"])
                v_orig = vis.find("origin")
                v_xyz = v_orig.attrib.get("xyz", "0 0 0") if v_orig is not None else "0 0 0"
                v_rpy = [float(x) for x in v_orig.attrib.get("rpy", "0 0 0").split()] if v_orig is not None else [0.0, 0.0, 0.0]
                ET.SubElement(
                    b_el,
                    "geom",
                    name=f"{link_name}_vis",
                    type="mesh",
                    mesh=mname,
                    pos=v_xyz,
                    quat=_fmt_vec(_rpy_to_quat_wxyz(v_rpy)),
                    rgba=rgba,
                    group="1",
                    contype="0",
                    conaffinity="0",
                    density="0",
                )

            # Lightweight forearm/wrist collision capsules only on arm links (keep torso/legs visual-only so zero self-lock!)
            if any(tok in link_name for tok in ("elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")):
                col = l_urdf.find("collision")
                g = col.find("geometry") if col is not None else None
                m = g.find("mesh") if g is not None else None
                if m is not None and "filename" in m.attrib:
                    mname = _register_h2_mesh(m.attrib["filename"])
                    ET.SubElement(
                        b_el,
                        "geom",
                        name=f"{link_name}_col",
                        type="mesh",
                        mesh=mname,
                        group="3",
                        contype="1",
                        conaffinity="1",
                        rgba="0.5 0.5 0.5 0.3",
                    )

        # Active arm revolute joints ONLY (14 arm DoFs!)
        if joint_info is not None and joint_info["name"] in ACTIVE_ARM_JOINTS:
            jn = joint_info["name"]
            is_wrist = "wrist" in jn
            ET.SubElement(
                b_el,
                "joint",
                name=jn,
                type="hinge",
                axis=_fmt_vec(joint_info["axis"]),
                range=f"{joint_info['lo']:.6f} {joint_info['hi']:.6f}",
                armature="0.025" if not is_wrist else "0.012",
                damping="3.5" if not is_wrist else "1.8",
            )
            kp = 180.0 if is_wrist else (360.0 if "shoulder" in jn else 280.0)
            frc = 80.0 if is_wrist else 180.0
            ET.SubElement(
                actuator_el,
                "position",
                name=f"{jn}_ctrl",
                joint=jn,
                kp=f"{kp:.1f}",
                dampratio="1.0",
                forcerange=f"{-frc:.1f} {frc:.1f}",
                inheritrange="1.0",
            )
            ET.SubElement(contact_el, "exclude", body1=joint_info["parent"], body2=link_name)

        # Add H2 egocentric head camera on head_yaw_link looking down at workbench!
        if link_name == "head_yaw_link":
            ET.SubElement(
                b_el,
                "camera",
                name="h2_head_cam",
                pos="0.095 0.0 0.010",
                xyaxes="0 -1 0 0.38 0 0.925",
                fovy="54",
            )

        # Weld Left & Right Sharpa Wave 22-DoF onto wrist_yaw_links!
        if link_name in ("left_wrist_yaw_link", "right_wrist_yaw_link"):
            side = link_name.removesuffix("_wrist_yaw_link")
            ET.SubElement(
                b_el,
                "geom",
                name=f"{side}_wrist_collar",
                type="cylinder",
                pos="0.044 0 0",
                quat="0.707107 0 0.707107 0",
                size="0.032 0.016",
                rgba="0.14 0.16 0.20 1",
                group="1",
                contype="0",
                conaffinity="0",
            )
            hand = f"{side}_sharpa_wave"
            hand_xml = Path(sharpa_wave01_dir) / hand / f"{hand}.xml"
            b_el.append(_copy_sharpa_subtree(hand_xml, side, asset_el, actuator_el, contact_el))

        for ch in children_of.get(link_name, []):
            _build_body(b_el, ch["child"], ch)

    _build_body(wb_el, "pelvis", None)

    ET.indent(mj, space="  ")
    ET.ElementTree(mj).write(str(xml_out), encoding="utf-8", xml_declaration=False)
    return xml_out


if __name__ == "__main__":
    import mujoco

    p = build_h2_dual_sharpa_mjcf(force=True)
    m = mujoco.MjModel.from_xml_path(str(p))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    print(f"BUILT & COMPILED {p} OK! nq={m.nq}, nv={m.nv}, nu={m.nu}, nbody={m.nbody}")
    for s in ("left_grasp_site", "right_grasp_site"):
        sid = m.site(s).id
        print(f"  {s:18s}: pos={np.round(d.site_xpos[sid]*1000, 1)} mm")
