"""Scene construction, onboard RGB-D cameras, and per-hand tactile ContactSensors for Isaac Lab H2."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import Articulation, ArticulationCfg, RigidObject, RigidObjectCfg
from isaaclab.sensors import Camera, CameraCfg, ContactSensor, ContactSensorCfg

from ..depth_vis import colorize_depth_m, compose_rgbd_sheet
from ..rgbd_perception import DepthCameraObservation
from ..robot import (
    ARM_JOINTS_BY_SIDE,
    ARM_REST_Q,
    DEPTH_RANGE_M,
    EGO_CAM_EYE_W,
    EGO_CAM_TARGET_W,
    ONBOARD_CAMERAS,
    SIDES,
    WRIST_CAM_LOCAL,
)
from .assets_builder import spawn_textured_quad
from .config import DRAWER_POS, HAND_PRESETS_SUFFIX, lookat_quat_ros_wxyz, quat_wxyz_to_rot


def build_lab_backdrop(sim: Any, assets: dict[str, Path]) -> None:
    """Spawn studio lighting, lab floor (z=-0.99m), oak workbench, ESD mat, and sorting pad."""
    dome_cfg = sim_utils.DomeLightCfg(intensity=1350.0, color=(0.94, 0.96, 1.0))
    dome_cfg.func("/World/DomeLight", dome_cfg)
    dl_cfg = sim_utils.DistantLightCfg(intensity=2200.0, color=(1.0, 0.98, 0.94), angle=1.5)
    dl_cfg.func("/World/KeyLight", dl_cfg, orientation=(0.86, -0.35, 0.30, 0.20))

    floor_cfg = sim_utils.CuboidCfg(
        size=(6.0, 6.0, 0.04),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.76, 0.79, 0.83), roughness=0.72),
        collision_props=sim_utils.CollisionPropertiesCfg(),
    )
    floor_cfg.func("/World/LabFloor", floor_cfg, translation=(0.5, 0.0, -1.01))

    wall_cfg = sim_utils.CuboidCfg(
        size=(0.06, 5.0, 2.8),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.82, 0.85, 0.89), roughness=0.78),
    )
    wall_cfg.func("/World/LabBackWall", wall_cfg, translation=(1.45, 0.0, 0.40))

    table_cfg = sim_utils.CuboidCfg(
        size=(0.90, 1.16, 0.045),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.64, 0.49, 0.33), roughness=0.52, metallic=0.05),
        collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=0.002, rest_offset=0.0),
        physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=1.2, dynamic_friction=1.0, restitution=0.02),
    )
    table_cfg.func("/World/WorkbenchTop", table_cfg, translation=(0.61, 0.0, -0.0225))

    leg_mat = sim_utils.PreviewSurfaceCfg(diffuse_color=(0.18, 0.20, 0.24), roughness=0.40, metallic=0.75)
    for li, (lx, ly) in enumerate(((0.22, -0.52), (0.22, +0.52), (1.00, -0.52), (1.00, +0.52))):
        leg_cfg = sim_utils.CuboidCfg(size=(0.055, 0.055, 0.945), visual_material=leg_mat)
        leg_cfg.func(f"/World/WorkbenchLeg_{li}", leg_cfg, translation=(lx, ly, -0.5175))

    stage = sim.stage
    spawn_textured_quad(stage, "/World/OakTopVeneer", (0.61, 0.0, 0.0004), (0.90, 1.16), assets["tex_oak"], roughness=0.48, metallic=0.04)
    spawn_textured_quad(stage, "/World/ESDGridMat", (0.52, 0.0, 0.0012), (0.70, 0.86), assets["tex_esd"], roughness=0.62, metallic=0.06)

    # Shifted -90mm Y so right-hand thumb stays cleanly clear of the open left drawer!
    sort_pad_cfg = sim_utils.CuboidCfg(
        size=(0.24, 0.22, 0.0008),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.18, 0.27, 0.38), roughness=0.55, metallic=0.10),
    )
    sort_pad_cfg.func("/World/SortingPad", sort_pad_cfg, translation=(0.465, -0.205, 0.0016))


def spawn_h2_robot(assets: dict[str, Path]) -> Articulation:
    """Spawn standing Unitree H2 + Dual Sharpa Wave 58-DoF articulation with contact sensors enabled."""
    init_joint_pos: dict[str, float] = {}
    for side in SIDES:
        for i, jn in enumerate(ARM_JOINTS_BY_SIDE[side]):
            init_joint_pos[jn] = float(ARM_REST_Q[side][i])
        for suf, val in HAND_PRESETS_SUFFIX["open"]["open"].items():
            init_joint_pos[f"{side}_{suf}"] = float(val)

    robot_cfg = ArticulationCfg(
        prim_path="/World/H2Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(assets["robot"]),
            activate_contact_sensors=True,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=True,
                max_depenetration_velocity=5.0,
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=True,
                solver_position_iteration_count=24,
                solver_velocity_iteration_count=4,
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.01),
            joint_pos=init_joint_pos,
        ),
        actuators={
            "h2_shoulders_elbows": ImplicitActuatorCfg(
                joint_names_expr=["(left|right)_(shoulder|elbow)_.*"],
                effort_limit_sim=220.0, velocity_limit_sim=2.6, stiffness=560.0, damping=76.0,
            ),
            "h2_wrists": ImplicitActuatorCfg(
                joint_names_expr=["(left|right)_wrist_.*"],
                effort_limit_sim=110.0, velocity_limit_sim=3.0, stiffness=420.0, damping=55.0,
            ),
            "dual_sharpa_hands": ImplicitActuatorCfg(
                joint_names_expr=["(left|right)_(thumb|index|middle|ring|pinky)_.*"],
                effort_limit_sim=10.5, velocity_limit_sim=7.0, stiffness=22.0, damping=2.2,
            ),
        },
    )
    return Articulation(robot_cfg)


def spawn_drawer(assets: dict[str, Path]) -> Articulation:
    """Spawn the left-side tabletop lab drawer."""
    return Articulation(
        ArticulationCfg(
            prim_path="/World/Drawer",
            spawn=sim_utils.UsdFileCfg(usd_path=str(assets["drawer"])),
            init_state=ArticulationCfg.InitialStateCfg(pos=tuple(DRAWER_POS.tolist())),
            actuators={"rail": ImplicitActuatorCfg(joint_names_expr=["drawer_slide_joint"], stiffness=0.0, damping=22.0)},
        )
    )


def spawn_sorting_objects() -> dict[str, RigidObject]:
    """Spawn the 3 rigid tabletop sorting objects (Orange Cube, Blue Cylinder, Gray Distractor)."""
    grip_mat = sim_utils.RigidBodyMaterialCfg(static_friction=2.0, dynamic_friction=1.8, restitution=0.01)
    return {
        "orange_cube": RigidObject(
            RigidObjectCfg(
                prim_path="/World/ObjOrangeCube",
                spawn=sim_utils.CuboidCfg(
                    size=(0.046, 0.046, 0.046),
                    rigid_props=sim_utils.RigidBodyPropertiesCfg(max_depenetration_velocity=5.0),
                    mass_props=sim_utils.MassPropertiesCfg(mass=0.075),
                    collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=0.0025, rest_offset=0.0005),
                    physics_material=grip_mat,
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.95, 0.42, 0.08), roughness=0.30, metallic=0.20),
                ),
                init_state=RigidObjectCfg.InitialStateCfg(pos=(0.445, -0.145, 0.024)),
            )
        ),
        "blue_cyl": RigidObject(
            RigidObjectCfg(
                prim_path="/World/ObjBlueCyl",
                spawn=sim_utils.CylinderCfg(
                    radius=0.019,
                    height=0.064,
                    rigid_props=sim_utils.RigidBodyPropertiesCfg(max_depenetration_velocity=5.0),
                    mass_props=sim_utils.MassPropertiesCfg(mass=0.058),
                    collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=0.0025, rest_offset=0.0005),
                    physics_material=grip_mat,
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.14, 0.46, 0.94), roughness=0.26, metallic=0.45),
                ),
                init_state=RigidObjectCfg.InitialStateCfg(pos=(0.415, -0.245, 0.033)),
            )
        ),
        "gray_cube": RigidObject(
            RigidObjectCfg(
                prim_path="/World/ObjGrayCube",
                spawn=sim_utils.CuboidCfg(
                    size=(0.046, 0.046, 0.046),
                    rigid_props=sim_utils.RigidBodyPropertiesCfg(max_depenetration_velocity=5.0),
                    mass_props=sim_utils.MassPropertiesCfg(mass=0.095),
                    collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=0.0025, rest_offset=0.0005),
                    physics_material=grip_mat,
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.30, 0.33, 0.37), roughness=0.48, metallic=0.35),
                ),
                init_state=RigidObjectCfg.InitialStateCfg(pos=(0.520, -0.245, 0.024)),
            )
        ),
    }


def build_onboard_cameras(
    cam_w: int,
    cam_h: int,
) -> tuple[dict[str, Camera], dict[str, tuple[np.ndarray, np.ndarray]], dict[str, float]]:
    """Spawn the 3 onboard Unitree H2 RGB-D cameras: 1 Ego Head + 2 palmar under-wrist (L & R)."""
    ego_eye = np.asarray(EGO_CAM_EYE_W, dtype=np.float64)
    ego_tgt = np.asarray(EGO_CAM_TARGET_W, dtype=np.float64)
    specs = {
        "ego": (ego_eye, ego_tgt, np.array([0.0, 0.0, 1.0]), 14.5, (0.04, 8.0)),
        "left_wrist": (np.array([0.26, +0.20, 0.30]), np.array([0.42, +0.15, 0.06]), np.array([0.0, 0.0, 1.0]), 11.5, (0.02, 4.0)),
        "right_wrist": (np.array([0.26, -0.20, 0.30]), np.array([0.42, -0.15, 0.06]), np.array([0.0, 0.0, 1.0]), 11.5, (0.02, 4.0)),
    }
    cams: dict[str, Camera] = {}
    cam_poses_ros: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    cam_focals: dict[str, float] = {}
    for name, (eye, tgt, up, focal, clip) in specs.items():
        q_ros = lookat_quat_ros_wxyz(eye, tgt, up)
        cam_poses_ros[name] = (eye.copy(), quat_wxyz_to_rot(np.asarray(q_ros, dtype=np.float64)).as_matrix())
        cam_focals[name] = float(focal)
        cfg = CameraCfg(
            prim_path=f"/World/Cam_{name}",
            update_period=0.0,
            height=cam_h,
            width=cam_w,
            data_types=["rgb", "distance_to_image_plane"],
            spawn=sim_utils.PinholeCameraCfg(focal_length=focal, horizontal_aperture=20.955, clipping_range=clip),
            offset=CameraCfg.OffsetCfg(pos=tuple(eye.tolist()), rot=q_ros, convention="ros"),
        )
        cams[name] = Camera(cfg)
    return cams, cam_poses_ros, cam_focals


def build_hand_contact_sensors() -> dict[str, ContactSensor]:
    """Per-hand tactile ContactSensors covering all 5 distal tips + silicone elastomers + thumb_PP (0.000N in air!)."""
    return {
        side: ContactSensor(
            ContactSensorCfg(
                prim_path=f"/World/H2Robot/{side}_sharpa_hand/{side}_((thumb|index|middle|ring|pinky)_(DP|elastomer)|thumb_PP)",
                update_period=0.0,
                history_length=1,
            )
        )
        for side in SIDES
    }


def update_wrist_cameras(env: Any) -> None:
    """Rigidly update BOTH Left & Right palmar under-wrist RGB-D cameras from their palm frames."""
    for side in SIDES:
        p_palm, r_palm = env._get_palm_pose_w(side)
        eye_l, tgt_l = WRIST_CAM_LOCAL[side]
        eye = p_palm + r_palm.apply(np.asarray(eye_l, dtype=np.float64))
        tgt = p_palm + r_palm.apply(np.asarray(tgt_l, dtype=np.float64))
        up = r_palm.apply(np.array([-1.0, 0.0, 0.0], dtype=np.float64))
        q_ros = lookat_quat_ros_wxyz(eye, tgt, up)
        env._cam_poses_ros[f"{side}_wrist"] = (eye.copy(), quat_wxyz_to_rot(np.asarray(q_ros, dtype=np.float64)).as_matrix())
        env.cameras[f"{side}_wrist"].set_world_poses(
            positions=torch.tensor([eye.tolist()], dtype=torch.float32, device=env.device),
            orientations=torch.tensor([list(q_ros)], dtype=torch.float32, device=env.device),
            convention="ros",
        )


def capture_depth_observations(env: Any) -> list[DepthCameraObservation]:
    """Read calibrated onboard 3x RGB-D depth maps + camera poses (strictly from robot sensors & FK)."""
    update_wrist_cameras(env)
    env.sim.render()
    obs: list[DepthCameraObservation] = []
    for name in ONBOARD_CAMERAS:
        cam = env.cameras[name]
        cam.update(dt=0.0, force_recompute=True)
        depth_m = cam.data.output["distance_to_image_plane"][0].detach().cpu().numpy().astype(np.float32)
        if depth_m.ndim == 3:
            depth_m = depth_m[..., 0]
        K = cam.data.intrinsic_matrices[0].detach().cpu().numpy().astype(np.float64)
        if float(K[0, 0]) <= 1.0:
            H, W = depth_m.shape
            fx = env._cam_focals[name] / 20.955 * float(W)
            K = np.array([[fx, 0.0, (W - 1) / 2.0], [0.0, fx, (H - 1) / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        pos_w, rot_w_cam = env._cam_poses_ros[name]
        obs.append(
            DepthCameraObservation(
                name=name,
                depth_m=depth_m,
                K=K,
                pos_w=pos_w,
                rot_w_cam=rot_w_cam,
                near_m=0.025,
                far_m=2.0,
            )
        )
    return obs


def render_rgbd_bundle(env: Any, quality: int = 82, settle_renders: int = 2) -> dict[str, Any]:
    """Render all 3 onboard RGB-D cameras into a compact 3x2 composite JPEG + raw arrays for lazy per-cam encoding."""
    if settle_renders > 0 or not env._last_rgb_imgs:
        update_wrist_cameras(env)
        for _ in range(max(1, int(settle_renders))):
            env.sim.render()

        rgb_imgs: dict[str, Image.Image] = {}
        depth_imgs: dict[str, Image.Image] = {}
        depths_m: dict[str, np.ndarray] = {}

        for name in ONBOARD_CAMERAS:
            cam = env.cameras[name]
            cam.update(dt=0.0, force_recompute=True)
            rgb = cam.data.output["rgb"][0, :, :, :3].detach().cpu().numpy()
            if rgb.dtype != np.uint8:
                rgb = np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
            depth_m = cam.data.output["distance_to_image_plane"][0].detach().cpu().numpy().astype(np.float32)
            if depth_m.ndim == 3:
                depth_m = depth_m[..., 0]

            near_m, far_m = DEPTH_RANGE_M[name]
            depth_rgb = colorize_depth_m(depth_m, near_m=near_m, far_m=far_m, draw_legend=True)

            rgb_imgs[name] = Image.fromarray(rgb)
            depth_imgs[name] = Image.fromarray(depth_rgb)
            depths_m[name] = depth_m.copy()

        env._last_rgb_imgs = rgb_imgs
        env._last_depth_imgs = depth_imgs
        env._last_depth_m = depths_m

    composite = compose_rgbd_sheet(
        env._last_rgb_imgs,
        env._last_depth_imgs,
        active_side=getattr(env, "control_mode", env.active_side),
        quality=quality,
    )
    return {
        "composite": composite,
        "rgb_imgs": dict(env._last_rgb_imgs),
        "depth_imgs": dict(env._last_depth_imgs),
        "depths_m": dict(env._last_depth_m),
    }
