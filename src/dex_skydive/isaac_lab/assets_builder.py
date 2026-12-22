"""Build the H2 dual-Sharpa articulation and tabletop lab drawer for Isaac Lab."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import trimesh as tm
from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade
from scipy.spatial.transform import Rotation

from ..robot import (
    ACTIVE_ARM_JOINTS,
    DEFAULT_H2_DESC_DIR,
    DEFAULT_SHARPA_WAVE01_DIR,
    FIXED_POSTURE_Q,
    WRIST_MOUNT_PITCH_DEG,
    WRIST_MOUNT_POS,
)

DEFAULT_LEFT_SHARPA_USD = f"{DEFAULT_SHARPA_WAVE01_DIR}/left_sharpa_wave/left_sharpa_wave/left_sharpa_wave.usd"
DEFAULT_RIGHT_SHARPA_USD = f"{DEFAULT_SHARPA_WAVE01_DIR}/right_sharpa_wave/right_sharpa_wave/right_sharpa_wave.usd"


def _make_pbr_material(
    stage: Usd.Stage,
    path: str,
    color: tuple[float, float, float],
    roughness: float = 0.45,
    metallic: float = 0.0,
    emissive: tuple[float, float, float] | None = None,
) -> UsdShade.Material:
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, f"{path}/PreviewSurface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(metallic))
    if emissive is not None:
        shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*emissive))
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return mat


def _bind_mat(prim: Usd.Prim, mat: UsdShade.Material) -> None:
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat)


def _add_box_geom(
    stage: Usd.Stage,
    path: str,
    size_xyz: tuple[float, float, float],
    pos_xyz: tuple[float, float, float],
    mat: UsdShade.Material,
    collider: bool = True,
    friction_mat_path: str | None = None,
) -> UsdGeom.Cube:
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    xf = UsdGeom.Xformable(cube.GetPrim())
    xf.AddTranslateOp().Set(Gf.Vec3d(*pos_xyz))
    xf.AddScaleOp().Set(Gf.Vec3f(*size_xyz))
    _bind_mat(cube.GetPrim(), mat)
    if collider:
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        physx_col = PhysxSchema.PhysxCollisionAPI.Apply(cube.GetPrim())
        physx_col.CreateContactOffsetAttr(0.002)
        physx_col.CreateRestOffsetAttr(0.0)
        if friction_mat_path:
            UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(
                UsdShade.Material(stage.GetPrimAtPath(friction_mat_path)),
                UsdShade.Tokens.weakerThanDescendants,
                "physics",
            )
    return cube


def _add_cyl_geom(
    stage: Usd.Stage,
    path: str,
    radius: float,
    height: float,
    pos_xyz: tuple[float, float, float],
    axis: str,
    mat: UsdShade.Material,
    collider: bool = True,
    rot_xyz_deg: tuple[float, float, float] | None = None,
    friction_mat_path: str | None = None,
) -> UsdGeom.Cylinder:
    cyl = UsdGeom.Cylinder.Define(stage, path)
    cyl.CreateRadiusAttr(float(radius))
    cyl.CreateHeightAttr(float(height))
    cyl.CreateAxisAttr(axis)
    xf = UsdGeom.Xformable(cyl.GetPrim())
    xf.AddTranslateOp().Set(Gf.Vec3d(*pos_xyz))
    if rot_xyz_deg is not None:
        xf.AddRotateXYZOp().Set(Gf.Vec3f(*rot_xyz_deg))
    _bind_mat(cyl.GetPrim(), mat)
    if collider:
        UsdPhysics.CollisionAPI.Apply(cyl.GetPrim())
        physx_col = PhysxSchema.PhysxCollisionAPI.Apply(cyl.GetPrim())
        physx_col.CreateContactOffsetAttr(0.002)
        physx_col.CreateRestOffsetAttr(0.0)
        if friction_mat_path:
            UsdShade.MaterialBindingAPI.Apply(cyl.GetPrim()).Bind(
                UsdShade.Material(stage.GetPrimAtPath(friction_mat_path)),
                UsdShade.Tokens.weakerThanDescendants,
                "physics",
            )
    return cyl


def _add_trimesh_usd(
    stage: Usd.Stage,
    prim_path: str,
    stl_path: Path,
    T_local: np.ndarray,
    mat: UsdShade.Material,
) -> None:
    """Emit a clean triangulated UsdGeom.Mesh from an STL file transformed by T_local."""
    mesh_tm = tm.load_mesh(str(stl_path), process=False)
    if isinstance(mesh_tm, tm.Scene):
        mesh_tm = tm.util.concatenate(list(mesh_tm.geometry.values()))
    verts = np.asarray(mesh_tm.vertices, dtype=np.float64)
    faces = np.asarray(mesh_tm.faces, dtype=np.int32)
    v_h = np.hstack([verts, np.ones((len(verts), 1), dtype=np.float64)])
    v_t = (T_local @ v_h.T).T[:, :3]

    usd_m = UsdGeom.Mesh.Define(stage, prim_path)
    usd_m.CreatePointsAttr([Gf.Vec3f(float(p[0]), float(p[1]), float(p[2])) for p in v_t])
    usd_m.CreateFaceVertexCountsAttr([3] * len(faces))
    usd_m.CreateFaceVertexIndicesAttr(faces.reshape(-1).tolist())
    usd_m.CreateSubdivisionSchemeAttr("none")
    _bind_mat(usd_m.GetPrim(), mat)


def _set_xform_from_mat(prim: Usd.Prim, T: np.ndarray) -> None:
    xf = UsdGeom.Xformable(prim)
    xf.ClearXformOpOrder()
    p = T[:3, 3]
    q = Rotation.from_matrix(T[:3, :3]).as_quat()  # x y z w

    t_attr = prim.GetAttribute("xformOp:translate")
    t_prec = UsdGeom.XformOp(t_attr).GetPrecision() if (t_attr and t_attr.IsValid()) else UsdGeom.XformOp.PrecisionDouble
    t_op = xf.AddTranslateOp(t_prec)
    t_op.Set(Gf.Vec3f(float(p[0]), float(p[1]), float(p[2])) if t_prec == UsdGeom.XformOp.PrecisionFloat else Gf.Vec3d(float(p[0]), float(p[1]), float(p[2])))

    o_attr = prim.GetAttribute("xformOp:orient")
    o_prec = UsdGeom.XformOp(o_attr).GetPrecision() if (o_attr and o_attr.IsValid()) else UsdGeom.XformOp.PrecisionDouble
    o_op = xf.AddOrientOp(o_prec)
    o_op.Set(Gf.Quatf(float(q[3]), float(q[0]), float(q[1]), float(q[2])) if o_prec == UsdGeom.XformOp.PrecisionFloat else Gf.Quatd(float(q[3]), float(q[0]), float(q[1]), float(q[2])))


def build_h2_dual_sharpa_usd(
    out_path: str | Path,
    h2_desc_dir: str = DEFAULT_H2_DESC_DIR,
    left_sharpa_usd: str = DEFAULT_LEFT_SHARPA_USD,
    right_sharpa_usd: str = DEFAULT_RIGHT_SHARPA_USD,
) -> Path:
    """Compose a unified 58-DoF Unitree H2 (2x7 arm) + Dual Sharpa Wave (2x22 hand) Articulation USD."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.unlink()

    h2_dir = Path(h2_desc_dir)
    urdf_path = h2_dir / "H2.urdf"
    if not urdf_path.is_file():
        raise FileNotFoundError(f"Unitree H2 URDF not found: {urdf_path}")

    urdf = ET.parse(str(urdf_path)).getroot()
    links_by_name = {link.attrib["name"]: link for link in urdf.findall("link")}
    joints_by_child: dict[str, dict] = {}
    children_of: dict[str, list[dict]] = {}
    for j in urdf.findall("joint"):
        nm = j.attrib["name"]
        ch = j.find("child").attrib["link"]
        if ch in ("left_hand_link", "right_hand_link") or nm in ("left_hand_joint", "right_hand_joint"):
            continue
        par = j.find("parent").attrib["link"]
        orig = j.find("origin")
        xyz = np.array([float(x) for x in orig.attrib.get("xyz", "0 0 0").split()], dtype=np.float64) if orig is not None else np.zeros(3)
        rpy = np.array([float(x) for x in orig.attrib.get("rpy", "0 0 0").split()], dtype=np.float64) if orig is not None else np.zeros(3)
        ax_el = j.find("axis")
        ax = np.array([float(x) for x in ax_el.attrib.get("xyz", "0 0 1").split()], dtype=np.float64) if ax_el is not None else np.array([0.0, 0.0, 1.0])
        lim = j.find("limit")
        lo = float(lim.attrib.get("lower", "-3.14")) if lim is not None else -3.14
        hi = float(lim.attrib.get("upper", "3.14")) if lim is not None else 3.14
        info = {"name": nm, "type": j.attrib["type"], "parent": par, "child": ch, "xyz": xyz, "rpy": rpy, "axis": ax, "lo": lo, "hi": hi}
        joints_by_child[ch] = info
        children_of.setdefault(par, []).append(info)

    # Compute zero-pose T_pelvis_link for every H2 link (with head_pitch=+0.42 rad looking at workbench!)
    T_pelvis: dict[str, np.ndarray] = {"pelvis": np.eye(4, dtype=np.float64)}
    queue = ["pelvis"]
    while queue:
        par = queue.pop(0)
        for info in children_of.get(par, []):
            Tl = np.eye(4, dtype=np.float64)
            Tl[:3, :3] = Rotation.from_euler("xyz", info["rpy"], degrees=False).as_matrix()
            Tl[:3, 3] = info["xyz"]
            if info["name"] in FIXED_POSTURE_Q:
                Tr = np.eye(4, dtype=np.float64)
                Tr[:3, :3] = Rotation.from_rotvec(info["axis"] * FIXED_POSTURE_Q[info["name"]]).as_matrix()
                Tl = Tl @ Tr
            T_pelvis[info["child"]] = T_pelvis[par] @ Tl
            queue.append(info["child"])

    # Determine which links are active arm bodies vs baked rigidly onto /H2/pelvis
    active_links: set[str] = set()
    for info in joints_by_child.values():
        if info["name"] in ACTIVE_ARM_JOINTS:
            active_links.add(info["child"])

    stage = Usd.Stage.CreateNew(str(out))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)

    h2_root = UsdGeom.Xform.Define(stage, "/H2").GetPrim()
    stage.SetDefaultPrim(h2_root)
    UsdPhysics.ArticulationRootAPI.Apply(h2_root)
    physx_art = PhysxSchema.PhysxArticulationAPI.Apply(h2_root)
    physx_art.CreateEnabledSelfCollisionsAttr(True)
    physx_art.CreateSolverPositionIterationCountAttr(24)
    physx_art.CreateSolverVelocityIterationCountAttr(4)

    # Signature Unitree H2 PBR materials
    mat_silver = _make_pbr_material(stage, "/H2/Looks/H2TitaniumSilver", (0.76, 0.79, 0.83), roughness=0.28, metallic=0.68)
    mat_torso = _make_pbr_material(stage, "/H2/Looks/H2TorsoPearl", (0.84, 0.86, 0.89), roughness=0.24, metallic=0.52)
    mat_carbon = _make_pbr_material(stage, "/H2/Looks/H2MatteCarbon", (0.14, 0.16, 0.19), roughness=0.42, metallic=0.30)
    mat_head = _make_pbr_material(stage, "/H2/Looks/H2SilverHead", (0.74, 0.77, 0.82), roughness=0.20, metallic=0.80)
    mat_collar = _make_pbr_material(stage, "/H2/Looks/SharpaWristCollar", (0.12, 0.14, 0.18), roughness=0.28, metallic=0.82)

    def _mat_for_link(lname: str) -> UsdShade.Material:
        if "head" in lname:
            return mat_head
        if any(t in lname for t in ("pelvis", "waist", "ankle_pitch", "hip_pitch", "wrist_pitch", "wrist_yaw")):
            return mat_carbon
        if "torso" in lname:
            return mat_torso
        return mat_silver

    # 1. Rigidly anchored standing base body /H2/pelvis (contains all static torso, legs, head visual meshes!)
    pelvis_prim = UsdGeom.Xform.Define(stage, "/H2/pelvis").GetPrim()
    _set_xform_from_mat(pelvis_prim, np.eye(4, dtype=np.float64))
    UsdPhysics.RigidBodyAPI.Apply(pelvis_prim)
    mass_p = UsdPhysics.MassAPI.Apply(pelvis_prim)
    mass_p.CreateMassAttr(32.0)
    UsdGeom.Xform.Define(stage, "/H2/pelvis/visuals")

    for lname, T_pl in T_pelvis.items():
        if lname in active_links:
            continue
        l_urdf = links_by_name.get(lname)
        if l_urdf is None:
            continue
        for vi, vis in enumerate(l_urdf.findall("visual")):
            g = vis.find("geometry")
            m = g.find("mesh") if g is not None else None
            if m is None or "filename" not in m.attrib:
                continue
            stl_p = (h2_dir / m.attrib["filename"]).resolve()
            if not stl_p.is_file():
                continue
            v_orig = vis.find("origin")
            v_xyz = np.array([float(x) for x in v_orig.attrib.get("xyz", "0 0 0").split()]) if v_orig is not None else np.zeros(3)
            v_rpy = np.array([float(x) for x in v_orig.attrib.get("rpy", "0 0 0").split()]) if v_orig is not None else np.zeros(3)
            Tv = np.eye(4, dtype=np.float64)
            Tv[:3, :3] = Rotation.from_euler("xyz", v_rpy).as_matrix()
            Tv[:3, 3] = v_xyz
            _add_trimesh_usd(stage, f"/H2/pelvis/visuals/{lname}_{vi}", stl_p, T_pl @ Tv, _mat_for_link(lname))

    # Fixed world anchor joint on /H2/pelvis
    UsdGeom.Scope.Define(stage, "/H2/joints")
    root_fj = UsdPhysics.FixedJoint.Define(stage, "/H2/joints/root_fixed_joint")
    root_fj.CreateBody1Rel().SetTargets(["/H2/pelvis"])
    root_fj.CreateLocalPos0Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
    root_fj.CreateLocalRot0Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
    root_fj.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
    root_fj.CreateLocalRot1Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))

    # 2. Active 14-DoF Left & Right Arm Rigid Bodies + RevoluteJoints
    # Keep deterministic topological order (left_shoulder_pitch..wrist_yaw, right_shoulder_pitch..wrist_yaw)
    joint_to_child = {info["name"]: info["child"] for info in joints_by_child.values()}

    for jn in ACTIVE_ARM_JOINTS:
        ch = joint_to_child[jn]
        info = joints_by_child[ch]
        body_path = f"/H2/{ch}"
        b_prim = UsdGeom.Xform.Define(stage, body_path).GetPrim()
        _set_xform_from_mat(b_prim, T_pelvis[ch])
        UsdPhysics.RigidBodyAPI.Apply(b_prim)
        rb_physx = PhysxSchema.PhysxRigidBodyAPI.Apply(b_prim)
        rb_physx.CreateDisableGravityAttr(True)
        m_api = UsdPhysics.MassAPI.Apply(b_prim)
        l_urdf = links_by_name[ch]
        iner = l_urdf.find("inertial")
        mass_v = float(iner.find("mass").attrib.get("value", "0.5")) if (iner is not None and iner.find("mass") is not None) else 0.5
        m_api.CreateMassAttr(max(mass_v, 0.15))

        for vi, vis in enumerate(l_urdf.findall("visual")):
            g = vis.find("geometry")
            m = g.find("mesh") if g is not None else None
            if m is None or "filename" not in m.attrib:
                continue
            stl_p = (h2_dir / m.attrib["filename"]).resolve()
            if not stl_p.is_file():
                continue
            v_orig = vis.find("origin")
            v_xyz = np.array([float(x) for x in v_orig.attrib.get("xyz", "0 0 0").split()]) if v_orig is not None else np.zeros(3)
            v_rpy = np.array([float(x) for x in v_orig.attrib.get("rpy", "0 0 0").split()]) if v_orig is not None else np.zeros(3)
            Tv = np.eye(4, dtype=np.float64)
            Tv[:3, :3] = Rotation.from_euler("xyz", v_rpy).as_matrix()
            Tv[:3, 3] = v_xyz
            _add_trimesh_usd(stage, f"{body_path}/visual_{vi}", stl_p, Tv, _mat_for_link(ch))

        # Wrist adapter collar on wrist_yaw_links
        if ch in ("left_wrist_yaw_link", "right_wrist_yaw_link"):
            _add_cyl_geom(
                stage,
                f"{body_path}/sharpa_adapter_collar",
                radius=0.032,
                height=0.030,
                pos_xyz=(0.044, 0.0, 0.0),
                axis="X",
                mat=mat_collar,
                collider=False,
            )

        # Connect revolute joint to parent body (pelvis for shoulder_pitch, else parent arm link!)
        par_body_name = info["parent"] if info["parent"] in active_links else "pelvis"
        T_par_ch = np.linalg.inv(T_pelvis[par_body_name]) @ T_pelvis[ch]
        p0 = T_par_ch[:3, 3]
        q0 = Rotation.from_matrix(T_par_ch[:3, :3]).as_quat()  # x y z w

        rj = UsdPhysics.RevoluteJoint.Define(stage, f"/H2/joints/{jn}")
        rj.CreateBody0Rel().SetTargets([f"/H2/{par_body_name}"])
        rj.CreateBody1Rel().SetTargets([body_path])
        rj.CreateLocalPos0Attr().Set(Gf.Vec3f(float(p0[0]), float(p0[1]), float(p0[2])))
        rj.CreateLocalRot0Attr().Set(Gf.Quatf(float(q0[3]), float(q0[0]), float(q0[1]), float(q0[2])))
        rj.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
        rj.CreateLocalRot1Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
        ax = info["axis"]
        ax_tok = "X" if abs(ax[0]) > 0.5 else ("Y" if abs(ax[1]) > 0.5 else "Z")
        rj.CreateAxisAttr(ax_tok)
        rj.CreateLowerLimitAttr(float(math.degrees(info["lo"])))
        rj.CreateUpperLimitAttr(float(math.degrees(info["hi"])))

        # Default angular drive (overridden cleanly by Isaac Lab ImplicitActuatorCfg)
        drv = UsdPhysics.DriveAPI.Apply(rj.GetPrim(), "angular")
        drv.CreateTypeAttr("force")
        drv.CreateStiffnessAttr(300.0)
        drv.CreateDampingAttr(30.0)

    # 3. High-friction silicone physics material shared by BOTH Left & Right Sharpa Wave 22-DoF hands!
    finger_pmat = UsdShade.Material.Define(stage, "/H2/Looks/SharpaSiliconeGrip")
    fpm_api = UsdPhysics.MaterialAPI.Apply(finger_pmat.GetPrim())
    fpm_api.CreateStaticFrictionAttr(2.4)
    fpm_api.CreateDynamicFrictionAttr(2.1)
    fpm_api.CreateRestitutionAttr(0.01)

    # 4. Reference & weld BOTH Left and Right official wave_01 Sharpa Wave USDs!
    T_wrist_hand = np.eye(4, dtype=np.float64)
    T_wrist_hand[:3, :3] = Rotation.from_euler("y", WRIST_MOUNT_PITCH_DEG, degrees=True).as_matrix()
    T_wrist_hand[:3, 3] = WRIST_MOUNT_POS
    q_wh = Rotation.from_matrix(T_wrist_hand[:3, :3]).as_quat()  # x y z w

    for side, usd_src in (("left", left_sharpa_usd), ("right", right_sharpa_usd)):
        hand_root_path = f"/H2/{side}_sharpa_hand"
        wrist_body_path = f"/H2/{side}_wrist_yaw_link"
        hand_prim = stage.DefinePrim(hand_root_path, "Xform")
        hand_prim.GetReferences().AddReference(usd_src)
        _set_xform_from_mat(hand_prim, T_pelvis[f"{side}_wrist_yaw_link"] @ T_wrist_hand)

        # Deactivate standalone world anchor root_joint & strip nested ArticulationRootAPI!
        rjoint = stage.GetPrimAtPath(f"{hand_root_path}/root_joint")
        if rjoint and rjoint.IsValid():
            if rjoint.HasAPI(UsdPhysics.ArticulationRootAPI):
                rjoint.RemoveAPI(UsdPhysics.ArticulationRootAPI)
            rjoint.SetActive(False)
        if hand_prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            hand_prim.RemoveAPI(UsdPhysics.ArticulationRootAPI)
        if hand_prim.HasAPI(PhysxSchema.PhysxArticulationAPI):
            hand_prim.RemoveAPI(PhysxSchema.PhysxArticulationAPI)

        # Weld wrist_yaw_link -> {side}_hand_C_MC
        mj = UsdPhysics.FixedJoint.Define(stage, f"/H2/joints/{side}_sharpa_mount_joint")
        mj.CreateBody0Rel().SetTargets([wrist_body_path])
        mj.CreateBody1Rel().SetTargets([f"{hand_root_path}/{side}_hand_C_MC"])
        mj.CreateLocalPos0Attr().Set(Gf.Vec3f(*WRIST_MOUNT_POS))
        mj.CreateLocalRot0Attr().Set(Gf.Quatf(float(q_wh[3]), float(q_wh[0]), float(q_wh[1]), float(q_wh[2])))
        mj.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
        mj.CreateLocalRot1Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))

        # Disable adjacent wrist/palm & palm/thumb-base hull graze; disable gravity on finger links (pure grip physics!)
        for wl in (f"/H2/{side}_wrist_pitch_link", wrist_body_path):
            wp = stage.GetPrimAtPath(wl)
            if wp and wp.IsValid():
                UsdPhysics.FilteredPairsAPI.Apply(wp).CreateFilteredPairsRel().AddTarget(f"{hand_root_path}/{side}_hand_C_MC")
        palm_p = stage.GetPrimAtPath(f"{hand_root_path}/{side}_hand_C_MC")
        if palm_p and palm_p.IsValid():
            pf = UsdPhysics.FilteredPairsAPI.Apply(palm_p)
            for adj in (f"{side}_thumb_CMC_VL", f"{side}_thumb_MC", f"{side}_pinky_MC"):
                pf.CreateFilteredPairsRel().AddTarget(f"{hand_root_path}/{adj}")

        # Bind high-friction silicone physics material + cushion offsets to ALL 26 colliders of this hand!
        UsdShade.MaterialBindingAPI.Apply(hand_prim).Bind(
            finger_pmat, UsdShade.Tokens.strongerThanDescendants, "physics"
        )
        for child in hand_prim.GetChildren():
            if not child.IsValid():
                continue
            if child.GetName().startswith(f"{side}_"):
                UsdShade.MaterialBindingAPI.Apply(child).Bind(
                    finger_pmat, UsdShade.Tokens.strongerThanDescendants, "physics"
                )
                if child.HasAPI(UsdPhysics.RigidBodyAPI):
                    PhysxSchema.PhysxRigidBodyAPI.Apply(child).CreateDisableGravityAttr(True)
            col_child = child.GetChild("collisions")
            if col_child and col_child.IsValid():
                if col_child.IsInstance():
                    col_child.SetInstanceable(False)
                for p in Usd.PrimRange(col_child):
                    if p.HasAPI(UsdPhysics.CollisionAPI):
                        pc = PhysxSchema.PhysxCollisionAPI.Apply(p)
                        pc.CreateContactOffsetAttr(0.0025)
                        pc.CreateRestOffsetAttr(0.0006)
                        UsdShade.MaterialBindingAPI.Apply(p).Bind(
                            finger_pmat, UsdShade.Tokens.strongerThanDescendants, "physics"
                        )

    stage.GetRootLayer().Save()
    return out


def build_lab_drawer_usd(out_path: str | Path) -> Path:
    """Build a precision tabletop lab drawer cabinet Articulation USD (slides along -X from 0..0.18m)."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.unlink()

    stage = Usd.Stage.CreateNew(str(out))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)

    root = UsdGeom.Xform.Define(stage, "/LabDrawer")
    stage.SetDefaultPrim(root.GetPrim())
    UsdPhysics.ArticulationRootAPI.Apply(root.GetPrim())
    physx_art = PhysxSchema.PhysxArticulationAPI.Apply(root.GetPrim())
    physx_art.CreateEnabledSelfCollisionsAttr(False)
    physx_art.CreateSolverPositionIterationCountAttr(16)
    physx_art.CreateSolverVelocityIterationCountAttr(2)

    # High-friction physics material for drawer interior & handle
    pmat_prim = UsdShade.Material.Define(stage, "/LabDrawer/Looks/GripPhysicsMat")
    pm_api = UsdPhysics.MaterialAPI.Apply(pmat_prim.GetPrim())
    pm_api.CreateStaticFrictionAttr(1.2)
    pm_api.CreateDynamicFrictionAttr(1.0)
    pm_api.CreateRestitutionAttr(0.05)

    # PBR materials
    mat_shell = _make_pbr_material(stage, "/LabDrawer/Looks/AnodizedShell", (0.20, 0.23, 0.28), roughness=0.35, metallic=0.72)
    mat_top = _make_pbr_material(stage, "/LabDrawer/Looks/SlateTop", (0.14, 0.16, 0.20), roughness=0.42, metallic=0.35)
    mat_tray = _make_pbr_material(stage, "/LabDrawer/Looks/WarmOak", (0.62, 0.45, 0.28), roughness=0.52, metallic=0.05)
    mat_liner = _make_pbr_material(stage, "/LabDrawer/Looks/GreenLiner", (0.13, 0.50, 0.36), roughness=0.68, metallic=0.0)
    mat_handle = _make_pbr_material(stage, "/LabDrawer/Looks/BrushedSteel", (0.82, 0.85, 0.90), roughness=0.22, metallic=0.92)

    # Outer cabinet shell dimensions: depth_x=0.22, width_y=0.24, height_z=0.125 (base sits at z=0)
    shell = UsdGeom.Xform.Define(stage, "/LabDrawer/cabinet_shell")
    UsdPhysics.RigidBodyAPI.Apply(shell.GetPrim())
    mass_s = UsdPhysics.MassAPI.Apply(shell.GetPrim())
    mass_s.CreateMassAttr(5.0)

    # Fixed anchor joint holding cabinet shell firmly to workbench world
    anchor = UsdPhysics.FixedJoint.Define(stage, "/LabDrawer/cabinet_anchor_joint")
    anchor.CreateBody1Rel().SetTargets(["/LabDrawer/cabinet_shell"])
    anchor.CreateLocalPos0Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
    anchor.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))

    # Cabinet shell geometry (open at -X front face)
    t = 0.012
    # Bottom plate
    _add_box_geom(stage, "/LabDrawer/cabinet_shell/bottom", (0.22, 0.24, t), (0.0, 0.0, t / 2), mat_shell)
    # Top cover
    _add_box_geom(stage, "/LabDrawer/cabinet_shell/top", (0.22, 0.24, t), (0.0, 0.0, 0.125 - t / 2), mat_top)
    # Back wall (+X)
    _add_box_geom(stage, "/LabDrawer/cabinet_shell/back", (t, 0.24, 0.125), (0.11 - t / 2, 0.0, 0.0625), mat_shell)
    # Left wall (+Y)
    _add_box_geom(stage, "/LabDrawer/cabinet_shell/left", (0.22, t, 0.125), (0.0, 0.12 - t / 2, 0.0625), mat_shell)
    # Right wall (-Y)
    _add_box_geom(stage, "/LabDrawer/cabinet_shell/right", (0.22, t, 0.125), (0.0, -0.12 + t / 2, 0.0625), mat_shell)

    # Sliding drawer tray body (moves along -X when pulled open!)
    drawer = UsdGeom.Xform.Define(stage, "/LabDrawer/drawer_tray")
    UsdPhysics.RigidBodyAPI.Apply(drawer.GetPrim())
    mass_d = UsdPhysics.MassAPI.Apply(drawer.GetPrim())
    mass_d.CreateMassAttr(0.45)

    # Drawer tray dimensions: inner cavity ~0.184m (X) x 0.186m (Y) x 0.072m deep
    wt = 0.010
    z_floor = 0.016
    h_wall = 0.076
    z_wall_c = z_floor + h_wall / 2.0
    # Floor + bright green high-contrast interior liner pad
    _add_box_geom(stage, "/LabDrawer/drawer_tray/floor", (0.20, 0.206, 0.008), (-0.004, 0.0, z_floor), mat_tray, True, "/LabDrawer/Looks/GripPhysicsMat")
    _add_box_geom(stage, "/LabDrawer/drawer_tray/liner", (0.178, 0.184, 0.003), (-0.004, 0.0, z_floor + 0.0055), mat_liner, False)
    # Drawer front fascia plate (at x = -0.114, flush in front of cabinet opening)
    _add_box_geom(stage, "/LabDrawer/drawer_tray/front_panel", (0.014, 0.228, 0.096), (-0.114, 0.0, 0.062), mat_tray, True, "/LabDrawer/Looks/GripPhysicsMat")
    # Back, left, right inner walls (lower than top ceiling so objects drop right in when open!)
    _add_box_geom(stage, "/LabDrawer/drawer_tray/wall_back", (wt, 0.206, h_wall), (0.092, 0.0, z_wall_c), mat_tray, True, "/LabDrawer/Looks/GripPhysicsMat")
    _add_box_geom(stage, "/LabDrawer/drawer_tray/wall_left", (0.20, wt, h_wall), (-0.004, 0.098, z_wall_c), mat_tray, True, "/LabDrawer/Looks/GripPhysicsMat")
    _add_box_geom(stage, "/LabDrawer/drawer_tray/wall_right", (0.20, wt, h_wall), (-0.004, -0.098, z_wall_c), mat_tray, True, "/LabDrawer/Looks/GripPhysicsMat")

    # Ergonomic Brushed-Steel U-Handle projecting cleanly forward (-X) clear of cabinet roof:
    # Horizontal bar centered at x = -0.194 (70mm clear finger/knuckle pocket behind bar!), length 130mm along Y, z = 0.076m
    _add_cyl_geom(stage, "/LabDrawer/drawer_tray/handle_bar", 0.009, 0.130, (-0.194, 0.0, 0.076), "Y", mat_handle, True, None, "/LabDrawer/Looks/GripPhysicsMat")
    _add_cyl_geom(stage, "/LabDrawer/drawer_tray/handle_post_l", 0.0065, 0.076, (-0.156, 0.058, 0.076), "X", mat_handle, True)
    _add_cyl_geom(stage, "/LabDrawer/drawer_tray/handle_post_r", 0.0065, 0.076, (-0.156, -0.058, 0.076), "X", mat_handle, True)

    # Prismatic slide joint: positive joint position q in [0.0, 0.185] pulls drawer OUT toward -X!
    slide = UsdPhysics.PrismaticJoint.Define(stage, "/LabDrawer/drawer_slide_joint")
    slide.CreateAxisAttr("X")
    slide.CreateBody0Rel().SetTargets(["/LabDrawer/cabinet_shell"])
    slide.CreateBody1Rel().SetTargets(["/LabDrawer/drawer_tray"])
    # Rotate joint frame 180 deg around Z so joint +X axis points along cabinet -X (outward pull = +q!)
    slide.CreateLocalPos0Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
    slide.CreateLocalRot0Attr().Set(Gf.Quatf(0.0, 0.0, 0.0, 1.0))
    slide.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
    slide.CreateLocalRot1Attr().Set(Gf.Quatf(0.0, 0.0, 0.0, 1.0))
    slide.CreateLowerLimitAttr(0.0)
    slide.CreateUpperLimitAttr(0.185)
    # Gentle smooth rail damping (stays put wherever Skydive pulls/pushes it!)
    drv = UsdPhysics.DriveAPI.Apply(slide.GetPrim(), "linear")
    drv.CreateTypeAttr("force")
    drv.CreateStiffnessAttr(0.0)
    drv.CreateDampingAttr(22.0)
    drv.CreateMaxForceAttr(60.0)

    stage.GetRootLayer().Save()
    return out


def ensure_all_assets(
    asset_dir: str | Path,
    h2_desc_dir: str = DEFAULT_H2_DESC_DIR,
    left_sharpa_usd: str = DEFAULT_LEFT_SHARPA_USD,
    right_sharpa_usd: str = DEFAULT_RIGHT_SHARPA_USD,
) -> dict[str, Path]:
    """Build (or rebuild) all USD assets + high-res PBR workbench textures for Unitree H2 + Dual Sharpa."""
    root = Path(asset_dir)
    root.mkdir(parents=True, exist_ok=True)
    tex = build_lab_textures(root / "textures")
    return {
        "robot": build_h2_dual_sharpa_usd(
            root / "h2_dual_sharpa.usd",
            h2_desc_dir=h2_desc_dir,
            left_sharpa_usd=left_sharpa_usd,
            right_sharpa_usd=right_sharpa_usd,
        ),
        "drawer": build_lab_drawer_usd(root / "lab_drawer.usd"),
        **tex,
    }


def build_lab_textures(tex_dir: Path) -> dict[str, Path]:
    """Generate crisp 1024x1024 PBR albedo textures (precision ESD grid mat & natural oak wood)."""
    import numpy as np
    from PIL import Image, ImageDraw

    tex_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)

    # 1. Precision dark-slate ESD laboratory cutting mat with crisp 5cm grid & subtle rubber grain
    esd_path = tex_dir / "esd_mat_grid.png"
    W, H = 1024, 1024
    noise = rng.integers(-5, 6, size=(H, W, 1), dtype=np.int16)
    base = np.zeros((H, W, 3), dtype=np.int16)
    base[:, :, 0] = 36
    base[:, :, 1] = 43
    base[:, :, 2] = 54
    img = Image.fromarray(np.clip(base + noise, 0, 255).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(img)
    # 16 major grid cells (~5.8cm each across 0.94m mat) + subtle 1cm sub-grid
    step_minor = W / 64.0
    for i in range(65):
        pos = int(round(i * step_minor))
        if i % 4 == 0:
            draw.line([(pos, 0), (pos, H)], fill=(78, 94, 116), width=2)
            draw.line([(0, pos), (W, pos)], fill=(78, 94, 116), width=2)
        else:
            draw.line([(pos, 0), (pos, H)], fill=(48, 57, 71), width=1)
            draw.line([(0, pos), (W, pos)], fill=(48, 57, 71), width=1)
    # Crisp outer border frame
    draw.rectangle([4, 4, W - 5, H - 5], outline=(112, 134, 162), width=4)
    img.save(esd_path)

    # 2. Natural brushed oak wood workbench grain texture
    oak_path = tex_dir / "oak_wood.png"
    y_idx = np.linspace(0, 1, H)[:, None]
    x_idx = np.linspace(0, 1, W)[None, :]
    grain = (
        np.sin(y_idx * 95.0 + np.sin(x_idx * 8.0) * 1.4) * 10.0
        + np.sin(y_idx * 240.0 + np.cos(x_idx * 14.0) * 0.8) * 5.0
        + rng.normal(0.0, 3.0, size=(H, W))
    )
    oak = np.stack(
        [
            np.clip(182 + grain, 90, 235),
            np.clip(144 + grain * 0.85, 70, 205),
            np.clip(102 + grain * 0.65, 50, 165),
        ],
        axis=-1,
    ).astype(np.uint8)
    Image.fromarray(oak, mode="RGB").save(oak_path)

    return {"tex_esd": esd_path, "tex_oak": oak_path}


def spawn_textured_quad(
    stage: Usd.Stage,
    prim_path: str,
    center_xyz: tuple[float, float, float],
    size_xy: tuple[float, float],
    texture_path: str | Path,
    roughness: float = 0.65,
    metallic: float = 0.04,
) -> None:
    """Spawn a clean UV-mapped horizontal quad mesh with a UsdPreviewSurface PBR texture."""
    mesh = UsdGeom.Mesh.Define(stage, prim_path)
    cx, cy, cz = center_xyz
    hx, hy = size_xy[0] * 0.5, size_xy[1] * 0.5
    mesh.CreatePointsAttr(
        [
            Gf.Vec3f(cx - hx, cy - hy, cz),
            Gf.Vec3f(cx + hx, cy - hy, cz),
            Gf.Vec3f(cx + hx, cy + hy, cz),
            Gf.Vec3f(cx - hx, cy + hy, cz),
        ]
    )
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    mesh.CreateNormalsAttr([Gf.Vec3f(0.0, 0.0, 1.0)] * 4)
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    primvars = UsdGeom.PrimvarsAPI(mesh.GetPrim())
    st = primvars.CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    st.Set([Gf.Vec2f(0.0, 0.0), Gf.Vec2f(1.0, 0.0), Gf.Vec2f(1.0, 1.0), Gf.Vec2f(0.0, 1.0)])

    mat_path = f"{prim_path}/PbrMat"
    mat = UsdShade.Material.Define(stage, mat_path)
    shader = UsdShade.Shader.Define(stage, f"{mat_path}/PreviewSurface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(metallic))

    st_reader = UsdShade.Shader.Define(stage, f"{mat_path}/stReader")
    st_reader.CreateIdAttr("UsdPrimvarReader_float2")
    st_reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")

    tex_shader = UsdShade.Shader.Define(stage, f"{mat_path}/DiffuseTex")
    tex_shader.CreateIdAttr("UsdUVTexture")
    tex_shader.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(str(texture_path))
    tex_shader.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
    tex_shader.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
    tex_shader.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
    tex_shader.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st_reader.ConnectableAPI(), "result")

    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tex_shader.ConnectableAPI(), "rgb")
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)

