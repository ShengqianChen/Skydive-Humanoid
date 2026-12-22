"""Unified Fixed-Wrist Left & Right Sharpa Wave 22-DoF Cerebellum powered by ETH RSL GraspQP.

Used identically by BOTH:
  - MuJoCo XML Unitree H2 + Dual Sharpa environment (port 8765)
  - NVIDIA Isaac Lab 2.3 RTX Unitree H2 + Dual Sharpa environment (port 8766)

Strictly hand-only (22 DoFs per hand) and ZERO-PRIVILEGE by default:
  - ``solve_grasp_from_rgbd(...)`` perceives target 3D geometry strictly from onboard RGB-D depth maps
    (``ego``, ``left_wrist``, ``right_wrist``) + proprioceptive FK/hand-mesh self-masking, builds an
    in-memory Warp SDF BVH in ~2ms, and runs ETH RSL ``leggedrobotics/graspqp`` Force-Closure QP.
  - NEVER moves or aims either Unitree H2 arm, and NEVER queries simulator ground-truth object poses!
"""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Optional, Sequence

import numpy as np
import torch
import trimesh as tm
import warp as wp
from scipy.spatial.transform import Rotation

import pytorch_kinematics as pk
import pytorch_kinematics.transforms as pk_tf
from graspqp.core import HandModel, ObjectModel
from graspqp.metrics import GraspSpanMetricFactory

from ..rgbd_perception import DepthCameraObservation, reconstruct_target_from_rgbd
from ..robot import GRASP_SITE_LOCAL
from .assets import (
    DEFAULT_GRASPQP_DUAL_CACHE,
    DEFAULT_SHARPA_WAVE01_DIR,
    build_sharpa_graspqp_hand_assets,
    sharpa_joint_names,
)


def _patch_pk_exact_revolute() -> None:
    """Remove legacy +-0.01 rad bias in forked pytorch_kinematics so FK matches MuJoCo & USD to <0.1 mm."""
    if getattr(pk.frame.Frame.get_transform, "_sharpa_exact_patched", False):
        return

    def _exact_get_transform(self, theta):
        dtype = self.joint.axis.dtype
        d = self.joint.axis.device
        if self.joint.joint_type == "revolute":
            quat = torch.cat([torch.cos(theta / 2), torch.sin(theta / 2) * self.joint.axis], -1)
            t = pk_tf.Transform3d(rot=quat, dtype=dtype, device=d)
        elif self.joint.joint_type == "prismatic":
            t = pk_tf.Transform3d(pos=theta * self.joint.axis, dtype=dtype, device=d)
        elif self.joint.joint_type == "fixed":
            t = pk_tf.Transform3d(default_batch_size=theta.shape[0], dtype=dtype, device=d)
        else:
            raise ValueError(f"Unsupported joint type {self.joint.joint_type}.")
        return self.joint.offset.compose(t)

    _exact_get_transform._sharpa_exact_patched = True  # type: ignore[attr-defined]
    pk.frame.Frame.get_transform = _exact_get_transform


def _rotmat_to_ortho6d(R: torch.Tensor) -> torch.Tensor:
    return torch.cat([R[..., :, 0], R[..., :, 1]], dim=-1)


@dataclass
class GraspQPResult:
    side: str
    success: bool
    target_object: Optional[str]
    mode: str
    q_pregrasp: Optional[np.ndarray]  # (22,)
    q_contact: Optional[np.ndarray]   # (22,)
    q_hold: Optional[np.ndarray]      # (22,)
    e_fc: float
    e_dis_mm: float
    e_pen_mm: float
    e_spen_mm: float
    contact_count: int
    solve_ms: float
    message: str
    perceived_points_w: Optional[np.ndarray] = None
    perceived_center_w: Optional[np.ndarray] = None
    perception_ms: float = 0.0


class GraspQPSharpaHand:
    """Real-time GPU GraspQP hand-only cerebellum for ONE Sharpa Wave 22-DoF hand (left or right)."""

    def __init__(
        self,
        side: Literal["left", "right"],
        wave01_dir: str = DEFAULT_SHARPA_WAVE01_DIR,
        cache_root: str = DEFAULT_GRASPQP_DUAL_CACHE,
        device: str = "cuda:0",
        batch_size: int = 12,
        friction: float = 0.65,
        shared_obj_cache: Optional[dict[str, tuple[ObjectModel, ObjectModel]]] = None,
    ) -> None:
        _patch_pk_exact_revolute()
        assert side in ("left", "right")
        self.side: Literal["left", "right"] = side
        self.device = str(device)
        self.batch_size = int(batch_size)
        self.stage2_batch = min(4, self.batch_size)
        self.friction = float(friction)
        self.canon_joint_names = sharpa_joint_names(side)

        # Nominal fingertip grasp cage center in {side}_hand_C_MC palm frame (exact Y mirror!)
        self.cage_offset_palm = np.array(GRASP_SITE_LOCAL[side], dtype=np.float64)

        self.paths = build_sharpa_graspqp_hand_assets(
            side=side, wave01_dir=wave01_dir, out_root=cache_root, force=False
        )
        self.hand_model = HandModel(
            mjcf_path=self.paths["urdf_path"],
            mesh_path=self.paths["mesh_path"],
            contact_points_path=self.paths["contact_points_path"],
            penetration_points_path=self.paths["penetration_points_path"],
            device=self.device,
            n_surface_points=384,
            use_collision_if_possible=True,
        )

        self.hm_joint_names = list(self.hand_model.chain.get_joint_parameter_names())
        self._hm_to_canon = [self.hm_joint_names.index(n) for n in self.canon_joint_names]
        self._canon_to_hm = [self.canon_joint_names.index(n) for n in self.hm_joint_names]

        self.q_lo = self.hand_model.joints_lower.detach().clone()
        self.q_hi = self.hand_model.joints_upper.detach().clone()

        self.link_cand_ranges: dict[str, tuple[int, int]] = {}
        cursor = 0
        for lname in self.hand_model.mesh:
            n_c = len(self.hand_model.mesh[lname]["contact_candidates"])
            if n_c > 0:
                self.link_cand_ranges[lname] = (cursor, cursor + n_c)
                cursor += n_c

        s = side
        pinch = [f"{s}_{finger}_DP" for finger in ("thumb", "index", "middle") for _ in range(2)]
        power = [*pinch, f"{s}_ring_DP", f"{s}_pinky_DP"]
        self.mode_slots: dict[str, list[str]] = {
            "power": power,
            "open": power,
            "tripod": pinch,
            "pinch": pinch,
            "hook": [
                f"{s}_index_DP", f"{s}_middle_DP", f"{s}_ring_DP", f"{s}_pinky_DP",
                f"{s}_index_MP", f"{s}_middle_MP", f"{s}_ring_MP", f"{s}_pinky_MP",
            ],
        }

        self.finger_joint_groups_hm: dict[str, list[int]] = {
            "TH": [i for i, jn in enumerate(self.hm_joint_names) if jn.startswith(f"{s}_thumb_")],
            "FF": [i for i, jn in enumerate(self.hm_joint_names) if jn.startswith(f"{s}_index_")],
            "MF": [i for i, jn in enumerate(self.hm_joint_names) if jn.startswith(f"{s}_middle_")],
            "RF": [i for i, jn in enumerate(self.hm_joint_names) if jn.startswith(f"{s}_ring_")],
            "LF": [i for i, jn in enumerate(self.hm_joint_names) if jn.startswith(f"{s}_pinky_")],
        }
        self.finger_tip_links = {
            "TH": f"{s}_thumb_DP",
            "FF": f"{s}_index_DP",
            "MF": f"{s}_middle_DP",
            "RF": f"{s}_ring_DP",
            "LF": f"{s}_pinky_DP",
        }

        self.metric_dexgrasp = GraspSpanMetricFactory.create(GraspSpanMetricFactory.MetricType.DEXGRASP)
        self._graspqp_metrics: dict[int, Any] = {}

        self._obj_cache_dir = Path(cache_root) / "scene_objects"
        self._obj_cache_dir.mkdir(parents=True, exist_ok=True)
        # Shared cache used only for warmup or explicit offline benchmarks
        self._shared_objs: dict[str, tuple[ObjectModel, ObjectModel]] = (
            shared_obj_cache if shared_obj_cache is not None else {}
        )

        self.reset_telemetry()

    def reset_telemetry(self) -> None:
        self.last_telemetry: dict[str, Any] = {
            "side": self.side,
            "solver": "GraspQP (ETH RSL Warp-SDF + qpth Force-Closure)",
            "perception": "Onboard 3x RGB-D Point Cloud (Zero-Privilege)",
            "dof": f"Sharpa Wave {self.side.upper()} 22-DoF (Fixed-Wrist)",
            "last_object": None,
            "last_e_fc": None,
            "last_e_dis_mm": None,
            "last_e_pen_mm": None,
            "last_solve_ms": None,
            "last_perception_ms": None,
            "last_perceived_pts": 0,
            "last_contacts": 0,
            "last_ok": None,
        }

    def _get_graspqp_metric(self, n_contacts: int):
        if n_contacts not in self._graspqp_metrics:
            self._graspqp_metrics[n_contacts] = GraspSpanMetricFactory.create(
                GraspSpanMetricFactory.MetricType.GRASPQP,
                solver_kwargs={"friction": self.friction, "max_limit": 20.0, "n_cone_vecs": 4},
            )
        return self._graspqp_metrics[n_contacts]

    def register_box(self, name: str, size_xyz: tuple[float, float, float]) -> None:
        if name not in self._shared_objs:
            self.register_trimesh(name, tm.creation.box(extents=size_xyz))

    def register_cylinder(self, name: str, radius: float, height: float) -> None:
        if name not in self._shared_objs:
            self.register_trimesh(name, tm.creation.cylinder(radius=radius, height=height, sections=36))

    def register_trimesh(self, name: str, mesh: tm.Trimesh) -> None:
        if name in self._shared_objs:
            return
        verts, faces = tm.remesh.subdivide_to_size(mesh.vertices, mesh.faces, max_edge=0.0045)
        mesh = tm.Trimesh(vertices=verts, faces=faces, process=True)
        obj_dir = self._obj_cache_dir / name / "coacd"
        obj_dir.mkdir(parents=True, exist_ok=True)
        mesh.export(str(obj_dir / "decomposed.obj"))
        om = ObjectModel(str(self._obj_cache_dir), batch_size_each=self.batch_size, scale=1.0, num_samples=384, device=self.device)
        om.initialize([name], extension=".obj")
        om_s2 = ObjectModel(str(self._obj_cache_dir), batch_size_each=self.stage2_batch, scale=1.0, num_samples=384, device=self.device)
        om_s2.initialize([name], extension=".obj")
        self._shared_objs[name] = (om, om_s2)

    def _build_in_memory_object_models(
        self,
        verts_local: np.ndarray,
        faces: np.ndarray,
        num_samples: int = 384,
    ) -> tuple[ObjectModel, ObjectModel]:
        """Construct Stage-1 & Stage-2 Warp SDF ObjectModels directly in GPU RAM (~2ms, zero disk I/O)."""
        verts_f32 = np.ascontiguousarray(verts_local, dtype=np.float32)
        faces_i32 = np.ascontiguousarray(faces, dtype=np.int32)

        # Area-weighted uniform surface sampling for object-to-hand penetration checks & CoG
        v0 = verts_f32[faces_i32[:, 0]]
        v1 = verts_f32[faces_i32[:, 1]]
        v2 = verts_f32[faces_i32[:, 2]]
        areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=-1)
        area_sum = float(areas.sum())
        probs = areas / area_sum if area_sum > 1e-12 else np.full(len(faces_i32), 1.0 / len(faces_i32))

        rng = np.random.default_rng(42)
        tri_idx = rng.choice(len(faces_i32), size=num_samples, p=probs)
        r1 = np.sqrt(rng.random(num_samples, dtype=np.float32))
        r2 = rng.random(num_samples, dtype=np.float32)
        surf_np = (
            (1.0 - r1)[:, None] * v0[tri_idx]
            + (r1 * (1.0 - r2))[:, None] * v1[tri_idx]
            + (r1 * r2)[:, None] * v2[tri_idx]
        )
        surf_t = torch.as_tensor(surf_np, dtype=torch.float32, device=self.device)

        verts_wp = wp.from_numpy(verts_f32, device=self.device, dtype=wp.vec3)
        faces_wp = wp.from_numpy(np.ascontiguousarray(faces_i32.reshape(-1)), device=self.device, dtype=wp.int32)
        wp_mesh = wp.Mesh(points=verts_wp, indices=faces_wp, support_winding_number=True)
        tm_mesh = tm.Trimesh(vertices=verts_f32, faces=faces_i32, process=False)

        def _wrap(bs: int) -> ObjectModel:
            om = ObjectModel(str(self._obj_cache_dir), batch_size_each=bs, scale=1.0, num_samples=num_samples, device=self.device)
            om.sdf_library = "WARP"
            om.use_winding_number = True
            om.object_code_list = ["perceived_object"]
            om.object_mesh_list = [tm_mesh]
            om.object_face_verts_list = [wp_mesh]
            om.object_scale_tensor = torch.ones((1, bs), dtype=torch.float32, device=self.device)
            om.surface_points_tensor = surf_t.unsqueeze(0).expand(bs, -1, -1).contiguous()
            om._cog = None
            # Keep Warp device buffers alive for the lifetime of the ObjectModel!
            om._wp_keepalive = (verts_wp, faces_wp)  # type: ignore[attr-defined]
            return om

        return _wrap(self.batch_size), _wrap(self.stage2_batch)

    def _make_active_hand_sdf_filter(
        self,
        palm_pos_w: np.ndarray,
        palm_rot_w: Rotation,
        q_cur_canon: np.ndarray,
        margin_m: float = 0.007,
    ):
        """Exact proprioceptive active-hand mesh SDF filter (removes robot's own 21 hand links to sub-mm precision)."""
        p_palm = np.asarray(palm_pos_w, dtype=np.float64)
        R_palm = palm_rot_w.as_matrix()
        q_cur_hm = np.array([q_cur_canon[i] for i in self._canon_to_hm], dtype=np.float32)

        def _filter(pts_w: np.ndarray) -> np.ndarray:
            if len(pts_w) == 0:
                return np.ones(0, dtype=bool)
            pts_palm = (pts_w - p_palm) @ R_palm
            with torch.no_grad():
                wrist_id = torch.tensor([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]], dtype=torch.float32, device=self.device)
                q_t = torch.tensor(q_cur_hm[None, :], dtype=torch.float32, device=self.device)
                pose = torch.cat([wrist_id, q_t], dim=-1)
                cidx = self._build_initial_contact_indices("power", 1)
                self.hand_model.set_parameters(pose, contact_point_indices=cidx)
                pts_t = torch.as_tensor(pts_palm[None, :, :], dtype=torch.float32, device=self.device)
                # Positive = inside robot hand, negative = outside surface distance
                sdf = self.hand_model.cal_distance(pts_t)[0]
                return (sdf < -margin_m).cpu().numpy()

        return _filter

    def _build_initial_contact_indices(self, mode: str, B: int) -> torch.Tensor:
        slots = self.mode_slots.get(mode, self.mode_slots["power"])
        idx = torch.zeros((B, len(slots)), dtype=torch.long, device=self.device)
        for s_i, lname in enumerate(slots):
            lo, hi = self.link_cand_ranges[lname]
            idx[:, s_i] = lo + (torch.arange(B, device=self.device) % (hi - lo))
        return idx

    def _eval_all_contact_candidates(self) -> tuple[torch.Tensor, torch.Tensor]:
        pts_list, nrm_list = [], []
        rot = self.hand_model.global_rotation
        trans = self.hand_model.global_translation.unsqueeze(1)
        for lname, data in self.hand_model.mesh.items():
            c_pts = data["contact_candidates"]
            if len(c_pts) == 0:
                continue
            tf = self.hand_model.current_status[lname]
            p = tf.transform_points(c_pts) @ rot.transpose(1, 2) + trans
            n = torch.einsum("bij,nj->bni", tf.get_matrix()[:, :3, :3], data["normal_candidates"]) @ rot.transpose(1, 2)
            n = n / (n.norm(dim=-1, keepdim=True) + 1e-8)
            pts_list.append(p)
            nrm_list.append(n)
        return torch.cat(pts_list, dim=1), torch.cat(nrm_list, dim=1)

    @torch.no_grad()
    def _snap_contact_indices_to_surface(
        self,
        object_model: ObjectModel,
        mode: str,
        up_normal_obj: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        slots = self.mode_slots.get(mode, self.mode_slots["power"])
        B = self.hand_model.hand_pose.shape[0]
        all_pts, all_nrm = self._eval_all_contact_candidates()
        dist, obj_nrm = object_model.cal_distance(all_pts)
        outward_nrm = torch.where(dist.unsqueeze(-1) > 0.0, -obj_nrm, obj_nrm)
        align = (1.0 - (-outward_nrm * all_nrm).sum(dim=-1)).clamp(min=0.0)
        top_pen = torch.zeros_like(dist)
        if up_normal_obj is not None and mode != "hook":
            n_up = torch.einsum("bni,i->bn", outward_nrm, up_normal_obj)
            top_pen = 0.035 * torch.relu(n_up - 0.55)
        cand_cost = (torch.relu(-dist) + 2.5 * torch.relu(dist)) * (0.4 + align) + top_pen

        new_idx = torch.zeros((B, len(slots)), dtype=torch.long, device=self.device)
        used_per_link: dict[str, list[torch.Tensor]] = {}
        for s_i, lname in enumerate(slots):
            lo, hi = self.link_cand_ranges[lname]
            sub_cost = cand_cost[:, lo:hi].clone()
            for prev_local in used_per_link.get(lname, []):
                sub_cost.scatter_(1, prev_local.unsqueeze(1), 1e4)
            best_local = torch.argmin(sub_cost, dim=1)
            used_per_link.setdefault(lname, []).append(best_local)
            new_idx[:, s_i] = lo + best_local
        return new_idx

    def _make_initial_seeds(self, q_cur_hm: np.ndarray, mode: str, B: int) -> torch.Tensor:
        q0 = torch.tensor(q_cur_hm, dtype=torch.float32, device=self.device)
        # Anatomically identical flexion/adduction signs verified on BOTH left & right wave_01 XML!
        anchors_canon = [
            [1.15, 0.08, 0.32, 0.06, 0.35,  0.55, 0.04, 0.65, 0.35,  0.58, 0.00, 0.68, 0.36,  0.58, -0.02, 0.68, 0.36,  0.08, 0.60, -0.04, 0.68, 0.36],
            [1.02, -0.04, 0.18, 0.00, 0.25, 0.38, 0.08, 0.52, 0.28,  0.40, 0.00, 0.54, 0.30,  0.40, -0.04, 0.54, 0.30,  0.06, 0.42, -0.06, 0.56, 0.30],
            [1.35, 0.16, 0.45, 0.10, 0.48,  0.72, 0.02, 0.78, 0.42,  0.74, 0.00, 0.80, 0.44,  0.74, -0.02, 0.80, 0.44,  0.10, 0.76, -0.04, 0.80, 0.44],
            [1.32, 0.10, 0.28, 0.08, 0.38,  0.65, 0.04, 0.72, 0.38,  0.68, 0.00, 0.74, 0.40,  1.05, -0.06, 1.15, 0.65,  0.14, 1.08, -0.06, 1.18, 0.68],
            [1.22, 0.24, 0.38, 0.14, 0.40,  0.58, -0.10, 0.70, 0.38, 0.60, -0.08, 0.70, 0.38,  0.60, -0.08, 0.70, 0.38,  0.08, 0.62, -0.08, 0.70, 0.38],
            [1.08, -0.18, 0.22, -0.10, 0.32, 0.52, 0.16, 0.64, 0.34, 0.55, 0.10, 0.66, 0.36,  0.55, 0.06, 0.66, 0.36,  0.06, 0.58, 0.04, 0.66, 0.36],
        ]
        if mode in ("pinch", "tripod"):
            anchors_canon = [anchors_canon[3], anchors_canon[2], anchors_canon[0], anchors_canon[4], anchors_canon[5], anchors_canon[1]]

        anchors = [torch.tensor([a[i] for i in self._canon_to_hm], dtype=torch.float32, device=self.device) for a in anchors_canon]
        gen = torch.Generator(device=self.device)
        gen.manual_seed(42)
        seeds = torch.zeros((B, 22), dtype=torch.float32, device=self.device)
        seeds[0] = 0.5 * q0 + 0.5 * anchors[0]
        for b in range(1, B):
            base = anchors[(b - 1) % len(anchors)]
            noise = torch.randn(22, generator=gen, device=self.device) * (0.06 if b < len(anchors) + 1 else 0.16)
            seeds[b] = base + noise
        return torch.clamp(seeds, self.q_lo + 0.02, self.q_hi - 0.02)

    def _compute_energy_terms(
        self,
        object_model: ObjectModel,
        energy_fnc,
        table_normal_obj: torch.Tensor,
        table_offset_obj: float,
        mode: str,
        q_anchor: torch.Tensor,
    ) -> tuple[dict[str, torch.Tensor], Optional[torch.Tensor], torch.Tensor, torch.Tensor]:
        hm = self.hand_model
        distance, contact_normal = object_model.cal_distance(hm.contact_points)
        outward_normal = torch.where(distance.unsqueeze(-1) > 0.0, -contact_normal, contact_normal)
        align_err = (1.0 - torch.sum((-outward_normal) * hm.contact_normals, dim=-1)).clamp(min=0.0)
        pen_contact = torch.relu(distance)
        gap_contact = torch.relu(-distance)
        e_dis = (torch.exp(0.55 * align_err) * (gap_contact + 4.5 * pen_contact)).sum(dim=-1)

        if mode != "hook":
            n_up_c = torch.einsum("bni,i->bn", outward_normal, table_normal_obj)
            e_dis = e_dis + 0.025 * torch.relu(n_up_c - 0.50).sum(dim=-1)

        e_fc, lam = energy_fnc(
            contact_pts=hm.contact_points,
            contact_normals=outward_normal,
            sdf=distance,
            cog=object_model.cog,
            with_solution=True,
            svd_gain=0.1,
        )

        q = hm.hand_pose[:, 9:]
        e_joints = torch.relu(q - self.q_hi).sum(dim=-1) + torch.relu(self.q_lo - q).sum(dim=-1)

        obj_pts = object_model.surface_points_tensor
        e_pen_o2h = torch.relu(hm.cal_distance(obj_pts)).sum(dim=-1)
        surf_pts = hm.get_surface_points()
        surf_obj_sdf, _ = object_model.cal_distance(surf_pts)
        e_pen = e_pen_o2h + 1.5 * torch.relu(surf_obj_sdf).sum(dim=-1)

        e_spen = hm.self_penetration()
        z_world = torch.einsum("bni,i->bn", surf_pts, table_normal_obj) + table_offset_obj
        e_table = torch.relu(0.004 - z_world).sum(dim=-1)

        if mode in ("pinch", "tripod"):
            e_prior = ((q - q_anchor.unsqueeze(0)) ** 2).mean(dim=-1)
        else:
            e_prior = (q[:, [1, 3, 6, 10, 14, 19]] ** 2).mean(dim=-1)

        return (
            {"E_dis": e_dis, "E_fc": e_fc, "E_pen": e_pen, "E_spen": e_spen, "E_joints": e_joints, "E_table": e_table, "E_prior": e_prior},
            lam,
            distance,
            outward_normal,
        )

    def _run_stage1_wrapping(
        self,
        object_model: ObjectModel,
        wrist_fixed: torch.Tensor,
        q_cur_hm: np.ndarray,
        eff_mode: str,
        table_normal_obj: torch.Tensor,
        table_offset_obj: float,
        stage1_iters: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Stage 1: Optimize B=12 diverse 22-DoF seeds against Warp SDF, then select Top-K candidates."""
        B = self.batch_size
        q_var = self._make_initial_seeds(q_cur_hm, eff_mode, B).clone().detach().requires_grad_(True)
        q_anchor = q_var[0].detach().clone()
        contact_idx = self._build_initial_contact_indices(eff_mode, B)

        opt1 = torch.optim.Adam([q_var], lr=0.060)
        for it in range(stage1_iters):
            opt1.zero_grad(set_to_none=True)
            hand_pose = torch.cat([wrist_fixed, q_var], dim=-1)
            self.hand_model.set_parameters(hand_pose, contact_point_indices=contact_idx)
            if it % 9 == 0:
                contact_idx = self._snap_contact_indices_to_surface(
                    object_model, eff_mode, up_normal_obj=table_normal_obj
                )
                self.hand_model.set_parameters(hand_pose, contact_point_indices=contact_idx)

            losses, _, _, _ = self._compute_energy_terms(
                object_model, self.metric_dexgrasp, table_normal_obj, table_offset_obj, eff_mode, q_anchor
            )
            e_tot = (
                120.0 * losses["E_dis"] + 5.5 * losses["E_fc"] + 320.0 * losses["E_pen"]
                + 45.0 * losses["E_spen"] + 60.0 * losses["E_joints"]
                + 180.0 * losses["E_table"] + 1.0 * losses["E_prior"]
            )
            e_tot.sum().backward()
            q_var.grad = self.hand_model.hand_pose.grad[:, 9:].detach().clone()
            torch.nn.utils.clip_grad_norm_([q_var], max_norm=3.0)
            opt1.step()
            with torch.no_grad():
                q_var.clamp_(self.q_lo + 0.005, self.q_hi - 0.005)

        with torch.no_grad():
            hand_pose = torch.cat([wrist_fixed, q_var], dim=-1)
            self.hand_model.set_parameters(hand_pose, contact_point_indices=contact_idx)
            s1_l, _, _, _ = self._compute_energy_terms(
                object_model, self.metric_dexgrasp, table_normal_obj, table_offset_obj, eff_mode, q_anchor
            )
            s1_score = (
                120.0 * s1_l["E_dis"] + 4.0 * s1_l["E_fc"] + 350.0 * s1_l["E_pen"]
                + 50.0 * s1_l["E_spen"] + 180.0 * s1_l["E_table"]
            )
            K = self.stage2_batch
            topk = torch.topk(s1_score, k=K, largest=False).indices
            q_s2 = q_var[topk].detach().clone().requires_grad_(True)
            wrist_s2 = wrist_fixed[:K].contiguous()
            cidx_s2 = contact_idx[topk].contiguous()
        return q_s2, wrist_s2, cidx_s2, q_anchor

    def _run_stage2_force_closure(
        self,
        object_model_s2: ObjectModel,
        wrist_s2: torch.Tensor,
        q_s2: torch.Tensor,
        cidx_s2: torch.Tensor,
        q_anchor: torch.Tensor,
        eff_mode: str,
        table_normal_obj: torch.Tensor,
        table_offset_obj: float,
        stage2_iters: int,
    ) -> tuple[torch.Tensor, torch.Tensor, Any]:
        """Stage 2: Refine Top-K candidates with true ETH RSL GraspQP (qpth) friction-cone force closure."""
        graspqp_metric = self._get_graspqp_metric(cidx_s2.shape[1])
        opt2 = torch.optim.Adam([q_s2], lr=0.025)
        for it in range(stage2_iters):
            opt2.zero_grad(set_to_none=True)
            hand_pose = torch.cat([wrist_s2, q_s2], dim=-1)
            self.hand_model.set_parameters(hand_pose, contact_point_indices=cidx_s2)
            if it == 0 or it == stage2_iters // 2:
                cidx_s2 = self._snap_contact_indices_to_surface(
                    object_model_s2, eff_mode, up_normal_obj=table_normal_obj
                )
                self.hand_model.set_parameters(hand_pose, contact_point_indices=cidx_s2)

            losses, _, _, _ = self._compute_energy_terms(
                object_model_s2, graspqp_metric, table_normal_obj, table_offset_obj, eff_mode, q_anchor
            )
            e_tot = (
                150.0 * losses["E_dis"] + 9.0 * losses["E_fc"] + 380.0 * losses["E_pen"]
                + 55.0 * losses["E_spen"] + 80.0 * losses["E_joints"]
                + 220.0 * losses["E_table"] + 0.8 * losses["E_prior"]
            )
            e_tot.sum().backward()
            q_s2.grad = self.hand_model.hand_pose.grad[:, 9:].detach().clone()
            torch.nn.utils.clip_grad_norm_([q_s2], max_norm=2.0)
            opt2.step()
            with torch.no_grad():
                q_s2.clamp_(self.q_lo + 0.005, self.q_hi - 0.005)
        return q_s2, cidx_s2, graspqp_metric

    def _compute_balanced_preload(
        self,
        q_best_hm: np.ndarray,
        best_b: int,
        n_contacts: int,
        lam: Optional[torch.Tensor],
        dist_c: torch.Tensor,
        obj_nrm_c: torch.Tensor,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute per-finger Cartesian-normalized J_f^T f_qp* pre-grasp, contact, and preload joint targets."""
        c_pts_best = self.hand_model.contact_points[best_b]
        inward_nrm = (-obj_nrm_c[best_b]).detach()
        if lam is not None and lam.ndim >= 2:
            lam_b = lam[best_b].detach().reshape(n_contacts, -1).clamp(min=0.0).sum(dim=-1)
            w_contact = (
                (lam_b / (lam_b.max() + 1e-6)).clamp(min=0.45, max=1.0)
                if float(lam_b.sum().item()) > 1e-5
                else torch.ones(n_contacts, device=self.device)
            )
        else:
            w_contact = torch.ones(n_contacts, device=self.device)
        w_contact = w_contact * (dist_c[best_b].detach().abs() < 0.016).float()

        virtual_work = (c_pts_best * (inward_nrm * w_contact.unsqueeze(-1))).sum()
        grad_q = torch.autograd.grad(virtual_work, self.hand_model.hand_pose, retain_graph=False)[0][
            best_b, 9:
        ].detach().cpu().numpy()

        lo_np, hi_np = self.q_lo.cpu().numpy(), self.q_hi.cpu().numpy()
        dq_preload_hm = np.zeros(22, dtype=np.float64)
        dq_open_hm = np.zeros(22, dtype=np.float64)
        with torch.no_grad():
            fk_base = self.hand_model.chain.forward_kinematics(
                torch.tensor(q_best_hm[None, :], dtype=torch.float32, device=self.device)
            )
            for fg, j_idxs in self.finger_joint_groups_hm.items():
                g_fg = grad_q[j_idxs]
                gn = float(np.linalg.norm(g_fg))
                if gn < 1e-6:
                    continue
                unit_dir = g_fg / gn
                q_probe = q_best_hm.copy()
                q_probe[j_idxs] = np.clip(q_probe[j_idxs] + 0.10 * unit_dir, lo_np[j_idxs], hi_np[j_idxs])
                fk_probe = self.hand_model.chain.forward_kinematics(
                    torch.tensor(q_probe[None, :], dtype=torch.float32, device=self.device)
                )
                ln = self.finger_tip_links[fg]
                mm_per_01rad = float(
                    np.linalg.norm(
                        fk_probe[ln].get_matrix()[0, :3, 3].cpu().numpy()
                        - fk_base[ln].get_matrix()[0, :3, 3].cpu().numpy()
                    )
                    * 1000.0
                )
                scale_in = float(np.clip(0.10 * ((11.5 if fg == "TH" else 11.0) / max(mm_per_01rad, 2.5)), 0.04, 0.28))
                scale_out = float(np.clip(0.10 * (16.0 / max(mm_per_01rad, 2.5)), 0.08, 0.38))
                dq_preload_hm[j_idxs] = scale_in * unit_dir
                dq_open_hm[j_idxs] = -scale_out * unit_dir

        q_pre_hm = np.clip(q_best_hm + dq_open_hm, lo_np, hi_np)
        q_hold_hm = np.clip(q_best_hm + dq_preload_hm, lo_np, hi_np)
        return (
            np.array([q_pre_hm[i] for i in self._hm_to_canon], dtype=np.float64),
            np.array([q_best_hm[i] for i in self._hm_to_canon], dtype=np.float64),
            np.array([q_hold_hm[i] for i in self._hm_to_canon], dtype=np.float64),
        )

    def _update_telemetry(
        self,
        *,
        obj_label: str,
        e_fc: float,
        dis_mm: float,
        pen_mm: float,
        solve_ms: float,
        perception_ms: float,
        n_pts: int,
        contacts: int,
        ok: bool,
    ) -> None:
        self.last_telemetry.update(
            {
                "last_object": obj_label,
                "last_e_fc": round(e_fc, 3),
                "last_e_dis_mm": round(dis_mm, 1),
                "last_e_pen_mm": round(pen_mm, 1),
                "last_solve_ms": round(solve_ms, 1),
                "last_perception_ms": round(perception_ms, 1),
                "last_perceived_pts": n_pts,
                "last_contacts": contacts,
                "last_ok": ok,
            }
        )

    def _solve_for_object_model(
        self,
        t0: float,
        obj_label: str,
        object_model: ObjectModel,
        object_model_s2: ObjectModel,
        p_obj_w: np.ndarray,
        R_obj_w: np.ndarray,
        p_palm_w: np.ndarray,
        R_palm_w: np.ndarray,
        q_cur_canon: np.ndarray,
        eff_mode: str,
        table_z_w: float,
        stage1_iters: int,
        stage2_iters: int,
        perceived_points_w: Optional[np.ndarray] = None,
        perception_ms: float = 0.0,
    ) -> GraspQPResult:
        side_cn = "左手" if self.side == "left" else "右手"
        p_palm_in_obj = R_obj_w.T @ (p_palm_w - p_obj_w)
        R_palm_in_obj = R_obj_w.T @ R_palm_w
        table_normal_obj = torch.tensor(R_obj_w.T @ np.array([0.0, 0.0, 1.0]), dtype=torch.float32, device=self.device)
        table_offset_obj = float(p_obj_w[2] - table_z_w)

        B = self.batch_size
        t_fixed = torch.tensor(p_palm_in_obj, dtype=torch.float32, device=self.device).unsqueeze(0).expand(B, 3).contiguous()
        R_fixed = torch.tensor(R_palm_in_obj, dtype=torch.float32, device=self.device).unsqueeze(0).expand(B, 3, 3)
        wrist_fixed = torch.cat([t_fixed, _rotmat_to_ortho6d(R_fixed)], dim=-1).contiguous()
        q_cur_hm = np.array([q_cur_canon[i] for i in self._canon_to_hm], dtype=np.float32)

        # Stage 1 & Stage 2 fixed-wrist 22-DoF optimization
        q_s2, wrist_s2, cidx_s2, q_anchor = self._run_stage1_wrapping(
            object_model, wrist_fixed, q_cur_hm, eff_mode, table_normal_obj, table_offset_obj, stage1_iters
        )
        q_s2, cidx_s2, graspqp_metric = self._run_stage2_force_closure(
            object_model_s2, wrist_s2, q_s2, cidx_s2, q_anchor, eff_mode, table_normal_obj, table_offset_obj, stage2_iters
        )

        # Final candidate evaluation & opposing-contact check
        n_contacts = cidx_s2.shape[1]
        q_eval = q_s2.detach().clone().requires_grad_(True)
        self.hand_model.set_parameters(torch.cat([wrist_s2, q_eval], dim=-1), contact_point_indices=cidx_s2)
        losses, lam, dist_c, obj_nrm_c = self._compute_energy_terms(
            object_model_s2, graspqp_metric, table_normal_obj, table_offset_obj, eff_mode, q_anchor
        )

        with torch.no_grad():
            mean_dis_m = dist_c.abs().mean(dim=-1)
            pen_o2h = torch.relu(self.hand_model.cal_distance(object_model_s2.surface_points_tensor)).max(dim=-1).values
            surf_sdf_f, _ = object_model_s2.cal_distance(self.hand_model.get_surface_points())
            max_pen_m = torch.maximum(pen_o2h, torch.relu(surf_sdf_f).max(dim=-1).values)
            contact_mask = (dist_c > -0.011) & (dist_c < 0.006)
            n_good = contact_mask.sum(dim=-1)

            slots = self.mode_slots[eff_mode]
            th_cols = [i for i, link in enumerate(slots) if "thumb" in link]
            fg_cols = [i for i, link in enumerate(slots) if "thumb" not in link]
            if th_cols and eff_mode != "hook":
                n_up_eval = torch.einsum("bni,i->bn", obj_nrm_c, table_normal_obj)
                lateral_mask = contact_mask & (n_up_eval < 0.72)
                th_ok = contact_mask[:, th_cols].any(dim=-1)
                fg_ok = contact_mask[:, fg_cols].sum(dim=-1) >= 2
                horiz_opp = (obj_nrm_c[:, th_cols, :].mean(dim=1) * obj_nrm_c[:, fg_cols, :].mean(dim=1)).sum(dim=-1) < 0.35
                opposing_ok = th_ok & fg_ok & (lateral_mask.sum(dim=-1) >= 3) & horiz_opp
            else:
                opposing_ok = contact_mask[:, fg_cols].sum(dim=-1) >= 3

            score = (
                150.0 * losses["E_dis"] + 5.0 * losses["E_fc"] + 400.0 * losses["E_pen"]
                + 60.0 * losses["E_spen"] + 250.0 * losses["E_table"]
                + torch.where(opposing_ok, torch.zeros_like(losses["E_fc"]), torch.full_like(losses["E_fc"], 50.0))
            )
            best_b = int(torch.argmin(score).item())
            best_e_fc = float(losses["E_fc"][best_b].item())
            best_dis_mm = float(mean_dis_m[best_b].item() * 1000.0)
            best_pen_mm = float(max_pen_m[best_b].item() * 1000.0)
            best_spen_mm = float(losses["E_spen"][best_b].item() * 1000.0)
            best_contacts = int(n_good[best_b].item())
            best_opposing = bool(opposing_ok[best_b].item())

        n_pts = 0 if perceived_points_w is None else int(len(perceived_points_w))
        e_fc_lim = 12.0 if eff_mode == "hook" else 2.8
        valid = bool(best_opposing and best_dis_mm < 15.0 and best_pen_mm < 11.0 and best_e_fc < e_fc_lim)
        if not valid:
            ms = (time.perf_counter() - t0) * 1000.0
            self._update_telemetry(
                obj_label=obj_label, e_fc=best_e_fc, dis_mm=best_dis_mm, pen_mm=best_pen_mm,
                solve_ms=ms, perception_ms=perception_ms, n_pts=n_pts, contacts=best_contacts, ok=False,
            )
            return GraspQPResult(
                side=self.side, success=False, target_object=obj_label, mode=eff_mode,
                q_pregrasp=None, q_contact=None, q_hold=None,
                e_fc=best_e_fc, e_dis_mm=best_dis_mm, e_pen_mm=best_pen_mm, e_spen_mm=best_spen_mm,
                contact_count=best_contacts, solve_ms=ms,
                message=f"GraspQP {side_cn} 未在当前腕姿下找到力封闭解（{obj_label} · {best_contacts}/{n_contacts}点 · 均距 {best_dis_mm:.1f}mm · E_fc={best_e_fc:.2f}），请微调手臂后重抓！",
                perceived_points_w=perceived_points_w, perceived_center_w=p_obj_w.copy(), perception_ms=perception_ms,
            )

        q_best_hm = q_eval[best_b].detach().cpu().numpy().astype(np.float64)
        q_pre_canon, q_cnt_canon, q_hld_canon = self._compute_balanced_preload(
            q_best_hm, best_b, n_contacts, lam, dist_c, obj_nrm_c
        )
        ms = (time.perf_counter() - t0) * 1000.0
        self._update_telemetry(
            obj_label=obj_label, e_fc=best_e_fc, dis_mm=best_dis_mm, pen_mm=best_pen_mm,
            solve_ms=ms, perception_ms=perception_ms, n_pts=n_pts, contacts=best_contacts, ok=True,
        )
        return GraspQPResult(
            side=self.side, success=True, target_object=obj_label, mode=eff_mode,
            q_pregrasp=q_pre_canon, q_contact=q_cnt_canon, q_hold=q_hld_canon,
            e_fc=best_e_fc, e_dis_mm=best_dis_mm, e_pen_mm=best_pen_mm, e_spen_mm=best_spen_mm,
            contact_count=best_contacts, solve_ms=ms,
            message=f"GraspQP {side_cn} 22-DoF 力封闭抓稳 ✓（{obj_label} · {best_contacts}点 · E_fc={best_e_fc:.2f} · 贴面 {best_dis_mm:.1f}mm · 穿模 {best_pen_mm:.1f}mm · {ms:.0f}ms）",
            perceived_points_w=perceived_points_w, perceived_center_w=p_obj_w.copy(), perception_ms=perception_ms,
        )

    def solve_grasp_from_rgbd(
        self,
        palm_pos_w: np.ndarray,
        palm_rot_w: Rotation,
        q_cur_canon: np.ndarray,
        cameras: Sequence[DepthCameraObservation],
        self_capsules: Sequence[tuple[np.ndarray, np.ndarray, float]] = (),
        mode: str = "power",
        table_z_w: Optional[float] = None,
        stage1_iters: int = 22,
        stage2_iters: int = 6,
    ) -> GraspQPResult:
        """Zero-privilege fixed-wrist 22-DoF Force-Closure grasp directly from onboard RGB-D depth maps."""
        t0 = time.perf_counter()
        eff_mode = mode if mode in self.mode_slots else "power"
        side_cn = "左手" if self.side == "left" else "右手"

        p_palm_w = np.asarray(palm_pos_w, dtype=np.float64)
        R_palm_w = palm_rot_w.as_matrix()
        p_cage_w = p_palm_w + R_palm_w @ self.cage_offset_palm

        hand_filter = self._make_active_hand_sdf_filter(p_palm_w, palm_rot_w, q_cur_canon, margin_m=0.007)
        target = reconstruct_target_from_rgbd(
            cameras=cameras,
            cage_pos_w=p_cage_w,
            mode=eff_mode,
            self_capsules=self_capsules,
            hand_sdf_filter=hand_filter,
            table_z_w=table_z_w,
            default_table_z=0.0,
        )

        if target is None:
            ms = (time.perf_counter() - t0) * 1000.0
            self.last_telemetry.update(
                {
                    "last_object": None,
                    "last_e_fc": None,
                    "last_e_dis_mm": None,
                    "last_e_pen_mm": 0.0,
                    "last_solve_ms": round(ms, 1),
                    "last_perception_ms": round(ms, 1),
                    "last_perceived_pts": 0,
                    "last_contacts": 0,
                    "last_ok": False,
                }
            )
            return GraspQPResult(
                side=self.side, success=False, target_object=None, mode=eff_mode,
                q_pregrasp=None, q_contact=None, q_hold=None,
                e_fc=999.0, e_dis_mm=999.0, e_pen_mm=0.0, e_spen_mm=0.0,
                contact_count=0, solve_ms=ms,
                message=f"GraspQP {side_cn} 22-DoF 视觉感知为空握（掌心附近未检测到有效物体点云），请先对准目标再抓！",
                perception_ms=ms,
            )

        om_s1, om_s2 = self._build_in_memory_object_models(target.verts_local, target.faces, num_samples=384)
        label = f"RGB-D感知目标({target.point_count}点)"
        return self._solve_for_object_model(
            t0=t0,
            obj_label=label,
            object_model=om_s1,
            object_model_s2=om_s2,
            p_obj_w=target.center_w,
            R_obj_w=np.eye(3, dtype=np.float64),
            p_palm_w=p_palm_w,
            R_palm_w=R_palm_w,
            q_cur_canon=q_cur_canon,
            eff_mode=eff_mode,
            table_z_w=target.table_z_w,
            stage1_iters=stage1_iters,
            stage2_iters=stage2_iters,
            perceived_points_w=target.points_w,
            perception_ms=target.perception_ms,
        )

    def solve_grasp(
        self,
        palm_pos_w: np.ndarray,
        palm_rot_w: Rotation,
        q_cur_canon: np.ndarray,
        objects_world: dict[str, tuple[np.ndarray, Rotation]],
        mode: str = "power",
        table_z_w: float = 0.0,
        stage1_iters: int = 22,
        stage2_iters: int = 6,
    ) -> GraspQPResult:
        """Solve fixed-wrist 22-DoF Force-Closure grasp against pre-registered meshes (used for warmup/offline tests)."""
        t0 = time.perf_counter()
        eff_mode = mode if mode in self.mode_slots else "power"
        side_cn = "左手" if self.side == "left" else "右手"

        p_palm_w = np.asarray(palm_pos_w, dtype=np.float64)
        R_palm_w = palm_rot_w.as_matrix()
        p_cage_w = p_palm_w + R_palm_w @ self.cage_offset_palm

        best_obj: Optional[str] = None
        best_dist = 1e9
        for name, (p_o, _r_o) in objects_world.items():
            if name not in self._shared_objs:
                continue
            d = float(np.linalg.norm(np.asarray(p_o, dtype=np.float64) - p_cage_w))
            if d < best_dist:
                best_dist = d
                best_obj = name

        if best_obj is None or best_dist > 0.110:
            ms = (time.perf_counter() - t0) * 1000.0
            self.last_telemetry.update(
                {"last_object": None, "last_e_fc": None, "last_e_dis_mm": round(best_dist * 1000.0, 1), "last_e_pen_mm": 0.0, "last_solve_ms": round(ms, 1), "last_contacts": 0, "last_ok": False}
            )
            return GraspQPResult(
                side=self.side, success=False, target_object=None, mode=eff_mode,
                q_pregrasp=None, q_contact=None, q_hold=None,
                e_fc=999.0, e_dis_mm=best_dist * 1000.0, e_pen_mm=0.0, e_spen_mm=0.0,
                contact_count=0, solve_ms=ms,
                message=f"GraspQP {side_cn} 22-DoF 检测为空握（最近物体距掌心 {best_dist * 1000:.0f}mm > 110mm），请先对准目标再抓！",
            )

        p_obj_w, r_obj_w = objects_world[best_obj]
        object_model, object_model_s2 = self._shared_objs[best_obj]
        return self._solve_for_object_model(
            t0=t0,
            obj_label=best_obj,
            object_model=object_model,
            object_model_s2=object_model_s2,
            p_obj_w=np.asarray(p_obj_w, dtype=np.float64),
            R_obj_w=r_obj_w.as_matrix(),
            p_palm_w=p_palm_w,
            R_palm_w=R_palm_w,
            q_cur_canon=q_cur_canon,
            eff_mode=eff_mode,
            table_z_w=table_z_w,
            stage1_iters=stage1_iters,
            stage2_iters=stage2_iters,
        )


class DualSharpaGraspQPCerebellum:
    """Manages BOTH Left and Right Sharpa Wave 22-DoF zero-privilege RGB-D GraspQP hand cerebellums."""

    def __init__(
        self,
        wave01_dir: str = DEFAULT_SHARPA_WAVE01_DIR,
        cache_root: str = DEFAULT_GRASPQP_DUAL_CACHE,
        device: str = "cuda:0",
        batch_size: int = 12,
        friction: float = 0.65,
    ) -> None:
        self._shared_objs: dict[str, tuple[ObjectModel, ObjectModel]] = {}
        self.left = GraspQPSharpaHand("left", wave01_dir=wave01_dir, cache_root=cache_root, device=device, batch_size=batch_size, friction=friction, shared_obj_cache=self._shared_objs)
        self.right = GraspQPSharpaHand("right", wave01_dir=wave01_dir, cache_root=cache_root, device=device, batch_size=batch_size, friction=friction, shared_obj_cache=self._shared_objs)

    def hand(self, side: Literal["left", "right"]) -> GraspQPSharpaHand:
        return self.left if side == "left" else self.right

    def register_box(self, name: str, size_xyz: tuple[float, float, float]) -> None:
        self.right.register_box(name, size_xyz)

    def register_cylinder(self, name: str, radius: float, height: float) -> None:
        self.right.register_cylinder(name, radius, height)

    def register_trimesh(self, name: str, mesh: tm.Trimesh) -> None:
        self.right.register_trimesh(name, mesh)

    def solve_grasp_from_rgbd(
        self,
        side: Literal["left", "right"],
        palm_pos_w: np.ndarray,
        palm_rot_w: Rotation,
        q_cur_canon: np.ndarray,
        cameras: Sequence[DepthCameraObservation],
        self_capsules: Sequence[tuple[np.ndarray, np.ndarray, float]] = (),
        mode: str = "power",
        table_z_w: Optional[float] = None,
        stage1_iters: int = 22,
        stage2_iters: int = 6,
    ) -> GraspQPResult:
        return self.hand(side).solve_grasp_from_rgbd(
            palm_pos_w=palm_pos_w,
            palm_rot_w=palm_rot_w,
            q_cur_canon=q_cur_canon,
            cameras=cameras,
            self_capsules=self_capsules,
            mode=mode,
            table_z_w=table_z_w,
            stage1_iters=stage1_iters,
            stage2_iters=stage2_iters,
        )

    def solve_grasp(
        self,
        side: Literal["left", "right"],
        palm_pos_w: np.ndarray,
        palm_rot_w: Rotation,
        q_cur_canon: np.ndarray,
        objects_world: dict[str, tuple[np.ndarray, Rotation]],
        mode: str = "power",
        table_z_w: float = 0.0,
        stage1_iters: int = 22,
        stage2_iters: int = 6,
    ) -> GraspQPResult:
        return self.hand(side).solve_grasp(
            palm_pos_w=palm_pos_w,
            palm_rot_w=palm_rot_w,
            q_cur_canon=q_cur_canon,
            objects_world=objects_world,
            mode=mode,
            table_z_w=table_z_w,
            stage1_iters=stage1_iters,
            stage2_iters=stage2_iters,
        )

    def warmup(self, obj_name: str = "warmup_cube") -> None:
        if obj_name not in self._shared_objs:
            self.register_box(obj_name, (0.046, 0.046, 0.046))
        z_ax = np.array([0.45, 0.0, -0.893])
        z_ax /= np.linalg.norm(z_ax)
        R_p = Rotation.from_matrix(np.column_stack([np.cross([0, 1, 0], z_ax), [0, 1, 0], z_ax]))
        q0 = np.zeros(22, dtype=np.float64)
        for side in ("left", "right"):
            h = self.hand(side)
            objs = {obj_name: (R_p.apply(h.cage_offset_palm), Rotation.identity())}
            for m in ("power", "pinch"):
                try:
                    h.solve_grasp(np.zeros(3), R_p, q0, objs, mode=m, stage1_iters=2, stage2_iters=1)
                except Exception as exc:
                    warnings.warn(f"GraspQP warmup failed ({side}, {m}): {exc}", RuntimeWarning, stacklevel=2)
            h.reset_telemetry()
