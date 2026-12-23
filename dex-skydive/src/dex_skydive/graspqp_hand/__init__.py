"""Unified simulator-agnostic Dual-Hand (Left + Right) Sharpa Wave 22-DoF GraspQP Cerebellum.

Shared by BOTH the MuJoCo XML environment (port 8765) and the Isaac Lab RTX environment (port 8766).
Powered by open-source ETH Zurich RSL ``leggedrobotics/graspqp`` (Warp SDF + qpth Force-Closure QP).
"""

from ..rgbd_perception import (
    DepthCameraObservation,
    PerceivedGraspTarget,
    reconstruct_target_from_rgbd,
)
from ..robot import SHARPA_JOINT_SUFFIXES
from .assets import (
    DEFAULT_SHARPA_WAVE01_DIR,
    build_sharpa_graspqp_hand_assets,
    sharpa_joint_names,
)
from .cerebellum import (
    DualSharpaGraspQPCerebellum,
    GraspQPResult,
    GraspQPSharpaHand,
)

__all__ = [
    "DEFAULT_SHARPA_WAVE01_DIR",
    "SHARPA_JOINT_SUFFIXES",
    "sharpa_joint_names",
    "build_sharpa_graspqp_hand_assets",
    "DepthCameraObservation",
    "PerceivedGraspTarget",
    "reconstruct_target_from_rgbd",
    "GraspQPResult",
    "GraspQPSharpaHand",
    "DualSharpaGraspQPCerebellum",
]
