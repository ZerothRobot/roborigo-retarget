# ---------------------------------------------------------------------------
# Migrated from ccrpRepo/robot_retargeter
#   https://github.com/ccrpRepo/robot_retargeter
#   Upstream declares no license. See THIRD_PARTY_NOTICES.md for provenance,
#   attribution and the list of local modifications.
# ---------------------------------------------------------------------------
"""Retarget keypoint motions to a robot and export MuJoCo qpos CSV.

This script loads robot and keypoint settings from a robot YAML config,
runs IK-based retargeting frame by frame, and saves the resulting motion
as a CSV under output_data/robot_motion.

Usage:
    # Run with a specific robot config from terminal
    python scripts/robot_retarget.py --config config/robot/roborigo.yaml

    # Override render_debug from terminal (highest priority)
    python scripts/robot_retarget.py --config config/robot/roborigo.yaml --render-debug

    # Override keypoints_path from terminal by motion stem only
    python scripts/robot_retarget.py --config config/robot/roborigo.yaml --keypoints-name body_check_001__A548_M_from_g1
"""

import argparse
import mink
import mujoco
import mujoco.viewer
import numpy as np
import yaml
import pickle
import time
import csv
import copy
import os
import glfw
from tqdm import tqdm
from scipy.spatial.transform import Rotation as Rot
from roborigo_retarget.collision import build_collision_avoidance_limits
from roborigo_retarget.temporal import FrameFreeJointStepLimit, FrameJointStepLimit

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# Global pause state and keyboard callback
_PAUSED = False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Retarget keypoint motions to a robot from a YAML config."
    )
    parser.add_argument(
        "--config",
        type=str,
        default=os.path.join("config", "robot", "roborigo.yaml"),
        help="Robot YAML config path (default: config/robot/roborigo.yaml)",
    )
    parser.add_argument(
        "--keypoints-name",
        type=str,
        default=None,
        help=(
            "Override keypoints_path by motion stem only. "
            "Example: --keypoints-name body_check_001__A548_M_from_g1 -> "
            "output_data/keypoints/<config_stem>/<name>_keypoints.pkl"
        ),
    )
    parser.add_argument(
        "--posture-profile",
        type=str,
        default="default",
        help="Select a posture profile such as e1, bvh, glb, or robot.",
    )
    render_debug_group = parser.add_mutually_exclusive_group()
    render_debug_group.add_argument(
        "--render-debug",
        dest="render_debug",
        action="store_true",
        help="Force enable MuJoCo debug viewer (overrides YAML render_debug).",
    )
    render_debug_group.add_argument(
        "--no-render-debug",
        dest="render_debug",
        action="store_false",
        help="Force disable MuJoCo debug viewer (overrides YAML render_debug).",
    )
    parser.set_defaults(render_debug=None)
    return parser.parse_args()


def key_callback(keycode: int) -> None:
    """Toggle pause/play with the space key."""
    global _PAUSED
    if keycode == glfw.KEY_SPACE:
        _PAUSED = not _PAUSED


class RobotRetarget:

    LEGACY_CONTACT_CONFIG_TO_NAMES = {
        "foot_end_link": ("left_foot_end", "right_foot_end"),
        "toe_link": ("left_toe", "right_toe"),
        "hand_link": ("left_hand", "right_hand"),
    }

    def __init__(
        self,
        model_path: str,
        keypoint_path: str,
        ik_match_table: dict,
        solver: str = "daqp",
        verbose: bool = False,
        damping: float = 1.0,
        render_debug: bool = False,
        joints_limit_offset_degrees: dict | None = None,
        contact_body_names: list | tuple | dict | None = None,
        contact_position_cost: float = 10.0,
        contact_points: dict | None = None,
        contact_frame_targets: dict | None = None,
        collision_avoidance: dict | None = None,
        ik_max_joint_step_degrees: dict | None = None,
        ik_max_root_step: dict | None = None,
        ik_temporal_posture_cost: float = 0.0,
        ground_clearance_m: float | None = None,
        ground_clearance_contact_aware: bool = False,
        ground_clearance_max_drop_m: float | None = 0.05,
        ground_clearance_postprocess: bool = True,
        arm_posture_cost: float = 0.0,
        posture_cost: dict | None = None,
        posture_target_joint_map: dict | None = None,
        orientation_cost_by_keypoint: dict | None = None,
        virtual_frames: dict | None = None,
        ik_step_size: float | None = None,
        ik_max_iter: int = 50,
        ik_convergence_threshold: float = 0.001,
    ):
        self.xml_file = model_path
        self.keypoint_path = keypoint_path
        self.ik_match_table = ik_match_table
        self.virtual_frames = self._normalize_virtual_frames(virtual_frames)
        self.collision_avoidance = dict(collision_avoidance or {})
        self.model = self._load_model_with_ground(
            self.xml_file,
            ground_geom_name=str(self.collision_avoidance.get("ground_geom", "ground")),
        )
        self.data = mujoco.MjData(self.model)
        self.max_iter = int(ik_max_iter)
        self.ik_step_size = None if ik_step_size is None else float(ik_step_size)
        self.ik_convergence_threshold = float(ik_convergence_threshold)
        self.damping = damping
        self.render_debug = render_debug
        self.joints_limit_offset_degrees = joints_limit_offset_degrees or {}
        self.contact_body_names = self._normalize_contact_body_names(contact_body_names)
        self.contact_points = contact_points or {}
        self.contact_frame_targets = contact_frame_targets or {}
        self.ik_max_joint_step_degrees = ik_max_joint_step_degrees or {}
        self.ik_max_root_step = dict(ik_max_root_step or {})
        self.ik_temporal_posture_cost = float(ik_temporal_posture_cost)
        self.contact_position_cost = float(contact_position_cost)
        self.ground_clearance_m = None if ground_clearance_m is None else float(ground_clearance_m)
        self.ground_clearance_contact_aware = bool(ground_clearance_contact_aware)
        self.ground_clearance_max_drop_m = None if ground_clearance_max_drop_m is None else float(ground_clearance_max_drop_m)
        self.ground_clearance_postprocess = bool(ground_clearance_postprocess)
        self.arm_posture_cost = float(arm_posture_cost)
        self.posture_cost = dict(posture_cost or {})
        self.posture_target_joint_map = dict(posture_target_joint_map or {})
        self.orientation_cost_by_keypoint = dict(orientation_cost_by_keypoint or {})
        self.posture_target_sources = {}
        self.arm_posture_task = None
        self.temporal_posture_task = None
        self.verbose = verbose
        self.solver = solver
        self.human_body_to_task = {}
        self.task_errors = {}
        self.result_pos = []
        self.contact_state_name_to_idx = {}
        self.keypoint_name_to_idx = {}
        self.body_name_to_source_keypoint = {}
        self.body_name_to_contact_task = {}
        self.robot_frame_types = {}
        self.contact_targets = []
        self.current_contact_points = []

        self.robot_motor_names = {}

        self.load_keypoints()
        self.setup_retarget_configuration()
        self._initialize_root_from_first_keypoint()
        self.setup_contact_targets()

    def _normalize_contact_body_names(self, contact_body_names):
        if contact_body_names is None:
            return []
        if isinstance(contact_body_names, dict):
            flattened_body_names = []
            for field_name, contact_names in self.LEGACY_CONTACT_CONFIG_TO_NAMES.items():
                body_names = contact_body_names.get(field_name, [])
                if len(body_names) != len(contact_names):
                    continue
                flattened_body_names.extend(body_names)
            return flattened_body_names
        if isinstance(contact_body_names, (list, tuple)):
            return list(contact_body_names)
        raise TypeError(
            "contact_body_names must be a list/tuple of body names or a legacy contact-body mapping"
        )

    def _normalize_virtual_frames(self, virtual_frames):
        """把配置里的 virtual_frames 归一化为 name -> (parent_body, np.ndarray)。"""
        if not virtual_frames:
            return {}
        if not isinstance(virtual_frames, dict):
            raise TypeError("virtual_frames must be a mapping")
        normalized = {}
        for name, entry in virtual_frames.items():
            if not isinstance(entry, dict) or "parent" not in entry or "pos" not in entry:
                raise ValueError(f"virtual_frames.{name} must contain parent and pos")
            position = np.asarray(entry["pos"], dtype=np.float64)
            if position.shape != (3,):
                raise ValueError(f"virtual_frames.{name}.pos must have 3 values")
            normalized[str(name).strip()] = (str(entry["parent"]).strip(), position)
        return normalized

    def _load_model_with_ground(self, xml_file: str, ground_geom_name: str = "ground") -> mujoco.MjModel:
        """Load the robot XML and add a MuJoCo default-style ground (checker plane + skybox).

        The ground geom is enabled for Mink distance constraints only when configured.
        """
        spec = mujoco.MjSpec.from_file(xml_file)

        # Skip if ground/skybox assets already exist to avoid name conflicts
        existing_tex = {t.name for t in spec.textures}
        existing_mat = {m.name for m in spec.materials}

        if "skybox" not in existing_tex:
            spec.add_texture(
                name="skybox",
                type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
                builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                rgb1=[0.3, 0.5, 0.7],
                rgb2=[0.0, 0.0, 0.0],
                width=512,
                height=512,
            )
        if "groundplane" not in existing_tex:
            spec.add_texture(
                name="groundplane",
                type=mujoco.mjtTexture.mjTEXTURE_2D,
                builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                rgb1=[0.2, 0.3, 0.4],
                rgb2=[0.1, 0.2, 0.3],
                width=300,
                height=300,
            )
        if "groundplane" not in existing_mat:
            spec.add_material(
                name="groundplane",
                textures=["", "groundplane"],
                texrepeat=[5, 5],
                texuniform=True,
                reflectance=0.2,
            )

        # Lighting: main directional light + angled fill light to avoid an overly dark scene
        spec.worldbody.add_light(
            pos=[0, 0, 20.0],
            dir=[0, 0, -1],
            type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
            diffuse=[0.7, 0.7, 0.7],
            specular=[0.3, 0.3, 0.3],
        )
        spec.worldbody.add_light(
            pos=[4, 4, 6.0],
            dir=[-0.5, -0.5, -1],
            type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
            diffuse=[0.4, 0.4, 0.4],
            specular=[0.1, 0.1, 0.1],
        )

        # 添加地面平面；仅在启用距离约束时参与碰撞求解。
        ground = spec.worldbody.add_geom(
            name=ground_geom_name,
            type=mujoco.mjtGeom.mjGEOM_PLANE,
            size=[0, 0, 0.05],
            material="groundplane",
            pos=[0, 0, 0],
        )
        ground.contype = 1 if self.collision_avoidance.get("enabled", False) and self.collision_avoidance.get("ground_enabled", True) else 0
        ground.conaffinity = ground.contype

        # 配置声明的虚拟参考点：不进入机器人资产，只在运行期作为 site 挂到父 body 上。
        for frame_name, (parent_name, local_position) in self.virtual_frames.items():
            parent_body = spec.body(parent_name)
            if parent_body is None:
                raise ValueError(f"Missing virtual frame parent body: {parent_name}")
            parent_body.add_site(
                name=frame_name,
                pos=[float(value) for value in local_position],
                size=[0.004, 0.004, 0.004],
                rgba=[1.0, 0.0, 0.0, 0.0],
            )

        return spec.compile()

    def load_keypoints(self):
        with open(self.keypoint_path, "rb") as f:
                keypoints_data = pickle.load(f)
        self.keypoint_names = keypoints_data["keypoint_names"]
        self.keypoint_name_to_idx = {
            keypoint_name: idx for idx, keypoint_name in enumerate(self.keypoint_names)
        }
        self.keypoints_pos = keypoints_data["positions"] 
        self.keypoints_quat = keypoints_data["quaternions"]  
        source_joint_names = keypoints_data.get("source_joint_names", [])
        source_joint_positions = keypoints_data.get("source_joint_positions")
        if source_joint_positions is not None:
            source_joint_positions = np.asarray(source_joint_positions, dtype=np.float64)
            if source_joint_positions.ndim != 2 or source_joint_positions.shape[0] != len(self.keypoints_pos):
                raise ValueError("Source joint target track shape does not match keypoint frames")
            if source_joint_positions.shape[1] != len(source_joint_names):
                raise ValueError("Source joint target names do not match source joint track width")
            source_joint_index = {name: index for index, name in enumerate(source_joint_names)}
            for target_name, target_spec in self.posture_target_joint_map.items():
                if isinstance(target_spec, str):
                    source_name, scale, offset = target_spec, 1.0, 0.0
                else:
                    source_name = str(target_spec.get("source", ""))
                    scale = float(target_spec.get("scale", 1.0))
                    offset = float(target_spec.get("offset", 0.0))
                target_joint_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, target_name)
                if target_joint_id < 0 or source_name not in source_joint_index:
                    continue
                if int(self.model.jnt_type[target_joint_id]) not in {
                    int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)
                }:
                    continue
                target_qpos_address = int(self.model.jnt_qposadr[target_joint_id])
                source_index = source_joint_index[source_name]
                target_track = source_joint_positions[:, source_index] * scale + offset
                target_lower, target_upper = self.model.jnt_range[target_joint_id]
                target_track = np.clip(target_track, target_lower, target_upper)
                self.posture_target_sources[target_name] = (target_qpos_address, target_track)
        unmatched_targets = set(self.posture_target_joint_map) - set(self.posture_target_sources)
        for target_name in unmatched_targets:
            self.posture_target_joint_map.pop(target_name, None)
            self.posture_cost.pop(target_name, None)
        if unmatched_targets:
            print("[posture target] Missing source joint tracks for mapped joints. Their target posture weights are disabled.")
        self.contact_names = keypoints_data.get("contact_names", [])
        self.contact_state_name_to_idx = {
            contact_name: idx for idx, contact_name in enumerate(self.contact_names)
        }
        self.contact_seq = keypoints_data["contact_states"]
        self.fps = keypoints_data.get("fps", 30)
        self.time_step = 1.0 / self.fps
        self.num_frames = self.keypoints_pos.shape[0]
        self.num_keypoints = self.keypoints_pos.shape[1]

    def setup_retarget_configuration(self):
        self.configuration = mink.Configuration(self.model)

        self.tasks = []
        self.robot_frame_names = []  # Robot body name corresponding to each task

        # Apply offsets to the configured joint limits: raise the lower bound
        self._apply_joints_limit_offset()
        if self.ik_max_joint_step_degrees:
            self._clamp_initial_configuration_to_joint_limits()
        self.ik_limits = [mink.ConfigurationLimit(self.model)]
        self.frame_joint_step_limit = FrameJointStepLimit.from_name_patterns(
            self.model, self.ik_max_joint_step_degrees
        )
        if self.frame_joint_step_limit is not None:
            self.ik_limits.append(self.frame_joint_step_limit)
        self.frame_root_step_limit = FrameFreeJointStepLimit.from_config(
            self.model, self.ik_max_root_step
        )
        if self.frame_root_step_limit is not None:
            self.ik_limits.append(self.frame_root_step_limit)
        self.collision_limits = build_collision_avoidance_limits(
            self.model, self.collision_avoidance
        )
        self.ik_limits.extend(limit for _, limit in self.collision_limits)
        if self.verbose and self.collision_limits:
            summary = [
                f"{name}={len(getattr(limit, 'geom_id_pairs', getattr(limit, 'robot_geom_ids', ())))} pairs"
                for name, limit in self.collision_limits
            ]
            print(f"[collision avoidance] enabled: {', '.join(summary)}")

        posture_weights = dict(self.posture_cost)
        if not posture_weights and self.arm_posture_cost > 0.0:
            # 兼容旧配置：arm_posture_cost 等价于给手臂两组关节同样的权重。
            posture_weights = {"_arm_": self.arm_posture_cost, "elbow_pitch_joint": self.arm_posture_cost}
        if posture_weights:
            posture_cost = np.zeros(self.model.nv, dtype=np.float64)
            for joint_id in range(self.model.njnt):
                joint_name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, joint_id) or ""
                dof_address = int(self.model.jnt_dofadr[joint_id])
                for substring, weight in posture_weights.items():
                    if str(substring) in joint_name:
                        posture_cost[dof_address] = max(posture_cost[dof_address], float(weight))
            if np.any(posture_cost > 0.0):
                self.arm_posture_task = mink.PostureTask(self.model, cost=posture_cost, lm_damping=1.0)

        if self.ik_temporal_posture_cost > 0.0:
            temporal_cost = np.zeros(self.model.nv, dtype=np.float64)
            dof_width = {
                int(mujoco.mjtJoint.mjJNT_HINGE): 1,
                int(mujoco.mjtJoint.mjJNT_SLIDE): 1,
                int(mujoco.mjtJoint.mjJNT_BALL): 3,
            }
            for joint_id in range(self.model.njnt):
                joint_type = int(self.model.jnt_type[joint_id])
                width = dof_width.get(joint_type, 0)
                if width:
                    dof_address = int(self.model.jnt_dofadr[joint_id])
                    temporal_cost[dof_address : dof_address + width] = self.ik_temporal_posture_cost
            if np.any(temporal_cost > 0.0):
                self.temporal_posture_task = mink.PostureTask(
                    self.model, cost=temporal_cost, lm_damping=1.0
                )

        for keypoint_name, entry in self.ik_match_table.items():
            robot_frame, pos_weight, rot_weight = entry
            if pos_weight != 0 or rot_weight != 0:
                frame_type = "site" if robot_frame in self.virtual_frames else "body"
                orientation_cost = float(
                    self.orientation_cost_by_keypoint.get(keypoint_name, rot_weight)
                )
                task = mink.FrameTask(
                    frame_name=robot_frame,
                    frame_type=frame_type,
                    position_cost=pos_weight,
                    orientation_cost=orientation_cost,
                    lm_damping=1,
                )
                # Use the keypoint name as the key for indexing keypoint data in update_targets
                self.human_body_to_task[keypoint_name] = task
                self.body_name_to_source_keypoint[robot_frame] = keypoint_name

                self.tasks.append(task)
                self.robot_frame_names.append(robot_frame)
                self.robot_frame_types[robot_frame] = frame_type
                self.task_errors[task] = []

        if self.arm_posture_task is not None:
            self.tasks.append(self.arm_posture_task)
        if self.temporal_posture_task is not None:
            self.tasks.append(self.temporal_posture_task)

    def _clamp_initial_configuration_to_joint_limits(self) -> None:
        """Keep the first frame reference inside the configured scalar joint limits."""
        qpos = self.configuration.data.qpos.copy()
        changed = []
        scalar_types = {
            int(mujoco.mjtJoint.mjJNT_HINGE),
            int(mujoco.mjtJoint.mjJNT_SLIDE),
        }
        for joint_id in range(self.model.njnt):
            if not self.model.jnt_limited[joint_id] or int(self.model.jnt_type[joint_id]) not in scalar_types:
                continue
            qpos_address = int(self.model.jnt_qposadr[joint_id])
            lower, upper = self.model.jnt_range[joint_id]
            clamped = float(np.clip(qpos[qpos_address], lower, upper))
            if clamped != qpos[qpos_address]:
                joint_name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, joint_id)
                changed.append((joint_name, float(qpos[qpos_address]), clamped))
                qpos[qpos_address] = clamped
        if changed:
            self.configuration.update(qpos)
            if self.verbose:
                for joint_name, previous, current in changed:
                    print(
                        f"[initial joint position] {joint_name} "
                        f"{previous:.4f} -> {current:.4f} rad"
                    )

    def _initialize_root_from_first_keypoint(self) -> None:
        """用首帧 hips_mean 初始化根节点，避免第 0 帧从模型零位大幅追赶。"""
        if not self.ik_max_root_step or "hips_mean" not in self.keypoint_name_to_idx:
            return
        free_joint_id = next(
            (joint_id for joint_id in range(self.model.njnt)
             if int(self.model.jnt_type[joint_id]) == int(mujoco.mjtJoint.mjJNT_FREE)),
            -1,
        )
        if free_joint_id < 0:
            return
        qpos_address = int(self.model.jnt_qposadr[free_joint_id])
        keypoint_index = self.keypoint_name_to_idx["hips_mean"]
        qpos = self.configuration.data.qpos.copy()
        qpos[qpos_address : qpos_address + 3] = self.keypoints_pos[0, keypoint_index]
        qpos[qpos_address + 3 : qpos_address + 7] = self.keypoints_quat[0, keypoint_index]
        self.configuration.update(qpos)
        if self.verbose:
            print(
                "[initial root pose] "
                f"pos={np.round(qpos[qpos_address:qpos_address + 3], 4).tolist()} "
                f"quat_wxyz={np.round(qpos[qpos_address + 3:qpos_address + 7], 4).tolist()}"
            )

    def _build_contact_name_to_frame(self) -> dict:
        """解析源接触名到目标 frame 名称及类型。"""
        mapping = {}
        if self.contact_points:
            for contact_name, spec in self.contact_points.items():
                body_name = self._resolve_contact_point_body(spec)
                if body_name is None:
                    if self.verbose:
                        print(f"[contact target] cannot resolve a target body for {contact_name}")
                    continue
                mapping[str(contact_name)] = (body_name, "body")
        elif self.contact_body_names and len(self.contact_body_names) == len(self.contact_names):
            for body_name, contact_name in zip(self.contact_body_names, self.contact_names):
                mapping[str(contact_name)] = (str(body_name), "body")

        for contact_name, spec in self.contact_frame_targets.items():
            if not isinstance(spec, dict):
                raise ValueError(f"contact_frame_targets.{contact_name} must be a mapping")
            frame_name = str(spec.get("frame", "")).strip()
            frame_type = str(spec.get("frame_type", "")).strip()
            source_keypoint = str(spec.get("source_keypoint", "")).strip()
            if not frame_name or frame_type not in {"body", "site"} or not source_keypoint:
                raise ValueError(
                    f"contact_frame_targets.{contact_name} requires frame, body/site frame_type, and source_keypoint"
                )
            mapping[str(contact_name)] = (frame_name, frame_type)
        return mapping

    def _resolve_contact_point_body(self, spec) -> str | None:
        """从 contact_points 的条目里取出目标 body（支持 {body: ...} / {geom: ...}）。"""
        if isinstance(spec, str):
            return spec
        if not isinstance(spec, dict):
            return None
        if spec.get("body"):
            return str(spec["body"])
        geom_name = spec.get("geom")
        if not geom_name:
            return None
        geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, str(geom_name))
        if geom_id < 0:
            raise ValueError(f"Missing contact geom in MJCF: {geom_name}")
        body_name = mujoco.mj_id2name(
            self.model, mujoco.mjtObj.mjOBJ_BODY, int(self.model.geom_bodyid[geom_id])
        )
        return str(body_name) if body_name else None

    def setup_contact_targets(self):
        if not self.contact_state_name_to_idx:
            return

        name_to_frame = self._build_contact_name_to_frame()
        if not name_to_frame:
            if self.verbose:
                print(
                    "[contact target] skip: no target frame mapping matches the source contacts"
                )
            return

        grouped_state_indices: dict[tuple[str, str], list[int]] = {}
        ordered_frames: list[tuple[str, str]] = []
        for contact_name, contact_state_idx in self.contact_state_name_to_idx.items():
            frame = name_to_frame.get(str(contact_name))
            if frame is None:
                continue
            if frame not in grouped_state_indices:
                grouped_state_indices[frame] = []
                ordered_frames.append(frame)
            grouped_state_indices[frame].append(int(contact_state_idx))

        for frame_name, frame_type in ordered_frames:
            frame_key = (frame_name, frame_type)
            contact_names = [
                name
                for name, idx in self.contact_state_name_to_idx.items()
                if idx in grouped_state_indices[frame_key]
            ]
            frame_spec = next(
                (
                    self.contact_frame_targets[name]
                    for name in contact_names
                    if name in self.contact_frame_targets
                ),
                None,
            )
            body_name = frame_name if frame_type == "body" else None
            source_keypoint_name = (
                str(frame_spec["source_keypoint"])
                if frame_spec is not None
                else self._resolve_body_source_keypoint(str(body_name))
            )
            if source_keypoint_name is None:
                if self.verbose:
                    print(f"[contact target] could not find a source keypoint for {frame_name}")
                continue
            if source_keypoint_name not in self.keypoint_name_to_idx:
                raise ValueError(
                    f"Missing contact source keypoint {source_keypoint_name} for frame {frame_name}"
                )

            state_indices = grouped_state_indices[frame_key]
            position_cost = float(
                frame_spec.get("position_cost", self.contact_position_cost)
                if frame_spec is not None
                else self.contact_position_cost
            )
            task = self._ensure_contact_task(frame_name, frame_type, position_cost)
            self.contact_targets.append(
                {
                    "frame_name": frame_name,
                    "frame_type": frame_type,
                    "body_name": body_name,
                    "contact_names": contact_names,
                    "contact_state_indices": state_indices,
                    "source_keypoint_name": source_keypoint_name,
                    "mean_positions": self._build_contact_mean_positions(
                        contact_state_indices=state_indices,
                        source_keypoint_name=source_keypoint_name,
                    ),
                    "task": task,
                }
            )

        if self.verbose and self.contact_targets:
            summary = [
                f"{'/'.join(item['contact_names'])}->{item['frame_name']}[{item['frame_type']}] "
                f"(src={item['source_keypoint_name']})"
                for item in self.contact_targets
            ]
            print(f"[contact target] enabled: {summary}")

    def _resolve_body_source_keypoint(self, body_name):
        if body_name in self.keypoint_name_to_idx:
            return body_name
        return self.body_name_to_source_keypoint.get(body_name)

    def _ensure_contact_task(self, frame_name, frame_type, position_cost):
        frame_key = (frame_type, frame_name)
        existing_task = self.body_name_to_contact_task.get(frame_key)
        if existing_task is not None:
            return existing_task

        task = mink.FrameTask(
            frame_name=frame_name,
            frame_type=frame_type,
            position_cost=position_cost,
            orientation_cost=0.0,
            lm_damping=1,
        )
        self.body_name_to_contact_task[frame_key] = task
        self.tasks.append(task)
        self.robot_frame_names.append(frame_name)
        self.robot_frame_types[frame_name] = frame_type
        self.task_errors[task] = []
        return task

    def _get_target_pose(self, frame_idx, keypoint_name):
        keypoint_idx = self.keypoint_name_to_idx[keypoint_name]
        target_pos = self.keypoints_pos[frame_idx, keypoint_idx]
        target_quat = self.keypoints_quat[frame_idx, keypoint_idx]
        return target_pos, target_quat

    def _get_frame_pose(self, frame_name, frame_type):
        if frame_type == "body":
            frame_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, frame_name)
            if frame_id < 0:
                raise ValueError(f"Body not found: {frame_name}")
            return self.configuration.data.xpos[frame_id], self.configuration.data.xquat[frame_id]
        if frame_type == "site":
            frame_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, frame_name)
            if frame_id < 0:
                raise ValueError(f"Site not found: {frame_name}")
            quaternion = np.empty(4, dtype=np.float64)
            mujoco.mju_mat2Quat(quaternion, self.configuration.data.site_xmat[frame_id])
            return self.configuration.data.site_xpos[frame_id], quaternion
        raise ValueError(f"Unsupported contact frame type: {frame_type}")

    def _build_contact_mean_positions(self, contact_state_indices, source_keypoint_name):
        mean_positions = np.zeros((self.num_frames, 3), dtype=np.float64)
        contact_states = np.any(
            self.contact_seq[:, list(contact_state_indices)].astype(bool), axis=1
        )
        if not np.any(contact_states):
            return mean_positions

        source_keypoint_idx = self.keypoint_name_to_idx[source_keypoint_name]
        source_positions = np.asarray(
            self.keypoints_pos[:, source_keypoint_idx, :], dtype=np.float64
        )

        frame_idx = 0
        while frame_idx < self.num_frames:
            if not contact_states[frame_idx]:
                frame_idx += 1
                continue

            interval_end = frame_idx + 1
            while interval_end < self.num_frames and contact_states[interval_end]:
                interval_end += 1

            interval_mean = np.mean(source_positions[frame_idx:interval_end], axis=0)
            mean_positions[frame_idx:interval_end] = interval_mean
            frame_idx = interval_end

        return mean_positions

    def _get_contact_locked_position(self, frame_idx, contact_target):
        contact_state_indices = contact_target["contact_state_indices"]
        source_keypoint_name = contact_target["source_keypoint_name"]

        target_pos, _ = self._get_target_pose(frame_idx, source_keypoint_name)
        in_contact = bool(np.any(self.contact_seq[frame_idx, contact_state_indices]))
        if in_contact:
            return contact_target["mean_positions"][frame_idx], True
        return target_pos, False
    
    def _apply_joints_limit_offset(self):
        """Add offsets to the lower/upper limits of matching joints per joints_limit_offset_degrees.

        The key is a joint-name substring (e.g. knee_joint / elbow_joint) and matches all joints
        in the model whose name contains that substring (e.g. left_knee_joint, right_knee_joint).
        The value is [lower_offset_deg, upper_offset_deg]: the lower offset is added to the lower
        bound and the upper offset to the upper bound (positive raises, negative lowers). A single
        scalar value is also supported (applied to the lower bound only).
        """
        if not self.joints_limit_offset_degrees:
            return

        # Collect all joint names in the model
        all_joint_names = []
        for joint_id in range(self.model.njnt):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, joint_id)
            if name is not None:
                all_joint_names.append((joint_id, name))

        for key, offset_deg in self.joints_limit_offset_degrees.items():
            # Support [lower_offset, upper_offset] or a single scalar (lower bound only)
            if isinstance(offset_deg, (list, tuple)):
                if len(offset_deg) != 2:
                    raise ValueError(
                        f"joints_limit_offset_degrees['{key}'] must be two values [lower, upper], "
                        f"got {offset_deg}"
                    )
                lower_offset_rad = np.radians(float(offset_deg[0]))
                upper_offset_rad = np.radians(float(offset_deg[1]))
            else:
                lower_offset_rad = np.radians(float(offset_deg))
                upper_offset_rad = 0.0

            if lower_offset_rad == 0.0 and upper_offset_rad == 0.0:
                continue
            matched = [(jid, name) for jid, name in all_joint_names if key in name]
            if not matched:
                if self.verbose:
                    print(f"[joint limit] no matching joint found: {key}")
                continue
            for joint_id, joint_name in matched:
                lower, upper = self.model.jnt_range[joint_id]
                new_lower = lower + lower_offset_rad
                new_upper = upper + upper_offset_rad
                # Ensure the lower bound does not exceed the upper bound
                if new_lower > new_upper:
                    new_lower, new_upper = new_upper, new_lower
                self.model.jnt_range[joint_id, 0] = new_lower
                self.model.jnt_range[joint_id, 1] = new_upper
                if self.verbose:
                    print(
                        f"[joint limit] {joint_name} range: "
                        f"[{lower:.4f}, {upper:.4f}] -> [{new_lower:.4f}, {new_upper:.4f}] rad"
                    )
 
    def update_targets(self, frame_idx):
        # Record the keypoint targets (pos, quat_wxyz) mapped to tasks for the current frame, for visualization
        self.current_targets = []
        self.current_contact_points = []
        for keypoint_name, task in self.human_body_to_task.items():
            target_pos, target_quat = self._get_target_pose(frame_idx, keypoint_name)
            task.set_target(mink.SE3.from_rotation_and_translation(mink.SO3(target_quat), target_pos))
            robot_frame, pos_weight, rot_weight = self.ik_match_table[keypoint_name]
            self.current_targets.append(
                {
                    "pos": np.asarray(target_pos, dtype=np.float64),
                    "quat": np.asarray(target_quat, dtype=np.float64),
                    "robot_frame": robot_frame,
                    "pos_weight": float(pos_weight),
                    "rot_weight": float(rot_weight),
                }
            )

        for contact_target in self.contact_targets:
            source_keypoint_name = contact_target["source_keypoint_name"]
            target_pos, is_active = self._get_contact_locked_position(frame_idx, contact_target)
            if is_active:
                _, target_quat = self._get_target_pose(frame_idx, source_keypoint_name)
            else:
                target_pos, target_quat = self._get_frame_pose(
                    contact_target["frame_name"], contact_target["frame_type"]
                )
            contact_target["task"].set_target(
                mink.SE3.from_rotation_and_translation(mink.SO3(target_quat), target_pos)
            )
            if is_active:
                self.current_contact_points.append(np.asarray(target_pos, dtype=np.float64))
    
    def error(self):
        return np.linalg.norm(
            np.concatenate(
                [task.cost * task.compute_error(self.configuration) for task in self.tasks]
            )
        )
    
    def _draw_pose(self, scene, pos, quat_wxyz, point_rgba, axis_alpha=1.0,
                   point_radius=0.035, axis_radius=0.005, axis_length=0.08):
        """Draw a pose in the scene: one small sphere + red/green/blue (XYZ) axes. Returns whether it succeeded."""
        max_geoms = len(scene.geoms)
        if scene.ngeom + 4 > max_geoms:
            return False

        pos = np.asarray(pos, dtype=np.float64)
        identity_mat = np.eye(3, dtype=np.float64).reshape(-1)
        axis_colors = (
            np.array([1.0, 0.0, 0.0, axis_alpha], dtype=np.float32),  # X red
            np.array([0.0, 1.0, 0.0, axis_alpha], dtype=np.float32),  # Y green
            np.array([0.0, 0.0, 1.0, axis_alpha], dtype=np.float32),  # Z blue
        )

        # Position sphere
        mujoco.mjv_initGeom(
            scene.geoms[scene.ngeom],
            mujoco.mjtGeom.mjGEOM_SPHERE,
            np.array([point_radius, point_radius, point_radius], dtype=np.float64),
            pos,
            identity_mat,
            np.asarray(point_rgba, dtype=np.float32),
        )
        scene.ngeom += 1

        # Derive the rotation matrix from the quaternion (wxyz); its columns are the axis directions
        rot_mat = np.zeros(9, dtype=np.float64)
        mujoco.mju_quat2Mat(rot_mat, np.asarray(quat_wxyz, dtype=np.float64))
        rot_mat = rot_mat.reshape(3, 3)
        # A cylinder defaults along its local z axis, so rotate each axis to its target direction
        base_to_axis = (
            Rot.from_euler("y", 90, degrees=True).as_matrix(),   # z->x
            Rot.from_euler("x", -90, degrees=True).as_matrix(),  # z->y
            np.eye(3),                                           # z->z
        )
        for axis_idx in range(3):
            axis_world_rot = rot_mat @ base_to_axis[axis_idx]
            axis_dir = rot_mat[:, axis_idx]
            center = pos + axis_dir * (0.5 * axis_length)
            mujoco.mjv_initGeom(
                scene.geoms[scene.ngeom],
                mujoco.mjtGeom.mjGEOM_CYLINDER,
                np.array([axis_radius, 0.5 * axis_length, 0.0], dtype=np.float64),
                center,
                axis_world_rot.reshape(-1),
                axis_colors[axis_idx],
            )
            scene.ngeom += 1
        return True

    def _draw_point(self, scene, pos, point_rgba, point_radius=0.04):
        """Draw only a single spherical point in the scene."""
        max_geoms = len(scene.geoms)
        if scene.ngeom + 1 > max_geoms:
            return False

        pos = np.asarray(pos, dtype=np.float64)
        identity_mat = np.eye(3, dtype=np.float64).reshape(-1)
        mujoco.mjv_initGeom(
            scene.geoms[scene.ngeom],
            mujoco.mjtGeom.mjGEOM_SPHERE,
            np.array([point_radius, point_radius, point_radius], dtype=np.float64),
            pos,
            identity_mat,
            np.asarray(point_rgba, dtype=np.float32),
        )
        scene.ngeom += 1
        return True

    def draw_target_keypoints(self, viewer, point_radius=0.035, axis_radius=0.005, axis_length=0.08, targets=None):
        """Draw the positions and axes of the target keypoints and the corresponding robot bodies.

        - Target keypoint: yellow sphere + full-brightness axes.
        - Robot body: cyan sphere + semi-transparent axes.
        """
        if targets is None:
            targets = getattr(self, "current_targets", None)
        scene = viewer.user_scn
        scene.ngeom = 0

        target_rgba = np.array([1.0, 1.0, 0.0, 0.9], dtype=np.float32)   # yellow
        robot_rgba = np.array([0.0, 1.0, 1.0, 0.9], dtype=np.float32)    # cyan
        contact_rgba = np.array([1.0, 0.0, 0.0, 0.95], dtype=np.float32) # red

        # 1) Target keypoints
        if targets:
            for target in targets:
                if isinstance(target, dict):
                    target_pos = target["pos"]
                    target_quat_wxyz = target["quat"]
                    robot_frame = target.get("robot_frame")
                    pos_weight = target.get("pos_weight", 1.0)
                    rot_weight = target.get("rot_weight", 1.0)
                else:
                    # Backward compatibility with the old (pos, quat) tuple format
                    target_pos, target_quat_wxyz = target
                    robot_frame = None
                    pos_weight = 1.0
                    rot_weight = 1.0

                # Zero position weight: draw the sphere at the corresponding body's position (overlapping)
                if pos_weight == 0 and robot_frame is not None:
                    body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, robot_frame)
                    if body_id >= 0:
                        target_pos = self.configuration.data.xpos[body_id]

                if rot_weight == 0:
                    # Zero orientation weight: show only the sphere, no axes
                    if not self._draw_point(
                        scene, target_pos, target_rgba,
                        point_radius=point_radius,
                    ):
                        break
                else:
                    if not self._draw_pose(
                        scene, target_pos, target_quat_wxyz, target_rgba,
                        axis_alpha=1.0,
                        point_radius=point_radius, axis_radius=axis_radius, axis_length=axis_length,
                    ):
                        break

        # 2) Current position and orientation of the corresponding robot bodies
        for robot_frame in self.robot_frame_names:
            frame_type = self.robot_frame_types.get(robot_frame, "body")
            try:
                frame_pos, frame_quat = self._get_frame_pose(robot_frame, frame_type)
            except ValueError:
                continue
            if not self._draw_pose(
                scene, frame_pos, frame_quat, robot_rgba,
                axis_alpha=0.5,
                point_radius=point_radius, axis_radius=axis_radius, axis_length=axis_length,
            ):
                break

        # 3) Currently active contact points, drawn as red spheres
        for contact_pos in self.current_contact_points:
            if not self._draw_point(
                scene,
                contact_pos,
                contact_rgba,
                point_radius=max(point_radius * 1.5, 0.02),
            ):
                break
    
    def retarget(self):
        global _PAUSED
        viewer = None
        _PAUSED = False
        self.ik_elapsed_seconds = 0.0
        retarget_start = time.perf_counter()

        if self.render_debug:
            viewer = mujoco.viewer.launch_passive(
                self.model, self.configuration.data, key_callback=key_callback
            )
            print("Controls: Space play/pause")

        try:
            for frame_idx in tqdm(range(self.num_frames), desc="Retargeting", unit="frame"):
                start_time = time.time()
                frame_reference = self.configuration.q.copy()
                for qpos_address, target_track in self.posture_target_sources.values():
                    frame_reference[qpos_address] = target_track[frame_idx]
                if self.frame_joint_step_limit is not None:
                    self.frame_joint_step_limit.set_reference(frame_reference)
                if self.frame_root_step_limit is not None:
                    self.frame_root_step_limit.set_reference(frame_reference)
                if self.arm_posture_task is not None:
                    self.arm_posture_task.set_target(frame_reference)
                if self.temporal_posture_task is not None:
                    self.temporal_posture_task.set_target(frame_reference)
                self.update_targets(frame_idx)

                ik_start = time.perf_counter()
                curr_error = self.error()
                dt = self.ik_step_size if self.ik_step_size is not None else self.configuration.model.opt.timestep

                vel = mink.solve_ik(
                    self.configuration, self.tasks, dt, self.solver, self.damping, limits=self.ik_limits
                )
                self.configuration.integrate_inplace(vel, dt)
                next_error = self.error()
                num_iter = 0
                while curr_error - next_error > self.ik_convergence_threshold and num_iter < self.max_iter:
                    curr_error = next_error
                    dt = self.ik_step_size if self.ik_step_size is not None else self.configuration.model.opt.timestep
                    vel = mink.solve_ik(
                        self.configuration, self.tasks, dt, self.solver, self.damping, limits=self.ik_limits
                    )
                    self.configuration.integrate_inplace(vel, dt)
                    next_error = self.error()
                    num_iter += 1
                self.ik_elapsed_seconds += time.perf_counter() - ik_start
                curr_pos = self.configuration.data.qpos.copy()
                self.result_pos.append(curr_pos)

                if viewer is not None:
                    if not viewer.is_running():
                        break
                    mujoco.mj_forward(self.model, self.configuration.data)
                    self.draw_target_keypoints(viewer)
                    viewer.sync()
                    # Stay on the current frame while paused, until unpaused or the window is closed
                    while _PAUSED and viewer.is_running():
                        viewer.sync()
                        time.sleep(0.02)
                    if not viewer.is_running():
                        break
                    end_time = time.time()
                    elapsed = end_time - start_time
                    time.sleep(max(0, self.time_step - elapsed))
                    # time.sleep(0.02)  # reduce CPU usage
                    
        finally:
            if viewer is not None:
                viewer.close()
            if self.verbose:
                elapsed = time.perf_counter() - retarget_start
                completed_frames = len(self.result_pos)
                mean_ik_ms = (
                    1000.0 * self.ik_elapsed_seconds / completed_frames
                    if completed_frames
                    else 0.0
                )
                print(
                    "[retarget timing] "
                    f"frames={completed_frames} wall={elapsed:.3f} s "
                    f"ik={self.ik_elapsed_seconds:.3f} s mean_ik={mean_ik_ms:.3f} ms/frame"
                )
    
    def _foot_geometry_entries_by_side(self):
        """按 left / right 分组收集足端可视 geom，用于落地校正。"""
        names = set()
        for spec in self.contact_points.values():
            body = self._resolve_contact_point_body(spec)
            if body:
                names.add(body)
        for key, entry in (self.ik_match_table or {}).items():
            if "calf" in str(key) or "foot" in str(key) or "ankle" in str(key):
                names.add(str(entry[0]))
        names.update(str(name) for name in self.contact_body_names if "foot" in str(name) or "toe" in str(name) or "ankle" in str(name))
        body_sides = {}
        for name in names:
            body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
            if body_id < 0:
                continue
            if "left" in name:
                body_sides[int(body_id)] = "left"
            elif "right" in name:
                body_sides[int(body_id)] = "right"
        entries = {"left": [], "right": []}
        for geom_id in range(self.model.ngeom):
            side = body_sides.get(int(self.model.geom_bodyid[geom_id]))
            if side is None:
                continue
            if self.model.geom_contype[geom_id] != 0 or self.model.geom_conaffinity[geom_id] != 0:
                continue
            geom_type = int(self.model.geom_type[geom_id])
            if geom_type == int(mujoco.mjtGeom.mjGEOM_MESH):
                mesh_id = int(self.model.geom_dataid[geom_id])
                start = int(self.model.mesh_vertadr[mesh_id])
                count = int(self.model.mesh_vertnum[mesh_id])
                payload = np.asarray(self.model.mesh_vert[start:start + count], dtype=np.float64)
            elif geom_type == int(mujoco.mjtGeom.mjGEOM_SPHERE):
                payload = float(self.model.geom_size[geom_id][0])
            elif geom_type in (int(mujoco.mjtGeom.mjGEOM_CAPSULE), int(mujoco.mjtGeom.mjGEOM_CYLINDER)):
                payload = (float(self.model.geom_size[geom_id][0]), float(self.model.geom_size[geom_id][1]))
            elif geom_type == int(mujoco.mjtGeom.mjGEOM_BOX):
                payload = np.asarray(self.model.geom_size[geom_id], dtype=np.float64)
            else:
                continue
            entries[side].append((geom_id, geom_type, payload))
        return entries

    def _foot_geometry_entries(self):
        """收集足端视觉 geom，用于落地校正。"""
        by_side = self._foot_geometry_entries_by_side()
        return by_side["left"] + by_side["right"]

    @staticmethod
    def _geom_lowest_z(data, geom_id, geom_type, payload):
        rot = data.geom_xmat[geom_id].reshape(3, 3)
        center_z = float(data.geom_xpos[geom_id][2])
        if geom_type == int(mujoco.mjtGeom.mjGEOM_MESH):
            return float((center_z + payload @ rot[2, :]).min())
        if geom_type == int(mujoco.mjtGeom.mjGEOM_SPHERE):
            return center_z - float(payload)
        if geom_type == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
            radius, half_length = payload
            return center_z - abs(rot[2, 2]) * half_length - radius
        if geom_type == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
            radius, half_length = payload
            return center_z - abs(rot[2, 2]) * half_length - radius * float(np.sqrt(max(0.0, 1.0 - rot[2, 2] ** 2)))
        if geom_type == int(mujoco.mjtGeom.mjGEOM_BOX):
            return center_z - float(np.abs(rot[2, :]) @ payload)
        return float("nan")

    def _apply_ground_clearance(self, result):
        """足底落地校正：默认抬根 z；接触感知模式下同时允许小幅下压。

        只在根节点 z 上修正，不改关节角。若某帧至少一只脚被判为接触，则把该脚
        足底最低点对齐到 ``ground_clearance_m``（可上可下，下压量受
        ``ground_clearance_max_drop_m`` 限制）；非接触帧仍只向上抬，避免穿地。
        """
        if not self.ground_clearance_postprocess or self.ground_clearance_m is None:
            return result
        by_side = self._foot_geometry_entries_by_side()
        if not by_side["left"] and not by_side["right"]:
            return result
        data = self.configuration.data
        num_frames = result.shape[0]
        raw = np.zeros(num_frames, dtype=np.float64)
        up_only = np.zeros(num_frames, dtype=np.float64)
        contact_aware = bool(self.ground_clearance_contact_aware) and bool(self.contact_targets)
        side_active = {"left": np.zeros(num_frames, dtype=bool), "right": np.zeros(num_frames, dtype=bool)}
        for target in self.contact_targets:
            if not set(target.get("contact_names", [])) & {
                "left_foot_end", "left_toe", "right_foot_end", "right_toe"
            }:
                continue
            body_name = str(target.get("body_name", ""))
            side = "left" if "left" in body_name else "right" if "right" in body_name else None
            if side is None:
                continue
            for state_index in target.get("contact_state_indices", []):
                side_active[side] |= np.asarray(self.contact_seq[:, int(state_index)], dtype=bool)
        for index in range(num_frames):
            data.qpos[:] = result[index]
            mujoco.mj_forward(self.model, data)
            lows = {}
            for side in ("left", "right"):
                if by_side[side]:
                    lows[side] = min(
                        self._geom_lowest_z(data, geom_id, geom_type, payload)
                        for geom_id, geom_type, payload in by_side[side]
                    )
            if not lows:
                continue
            lowest = min(lows.values())
            up_only[index] = max(0.0, float(self.ground_clearance_m) - lowest)
            active_lows = [lows[side] for side in ("left", "right") if contact_aware and side_active[side][index] and side in lows]
            if active_lows:
                raw[index] = float(self.ground_clearance_m) - min(active_lows)
            else:
                raw[index] = up_only[index]
        if self.ground_clearance_max_drop_m is not None:
            raw = np.maximum(raw, -abs(float(self.ground_clearance_max_drop_m)))
        if contact_aware and num_frames >= 3:
            padded = np.pad(raw, (1, 1), mode="edge")
            smoothed = np.convolve(padded, np.ones(3) / 3.0, mode="valid")
            raw = np.maximum(smoothed, up_only)
        if not np.any(np.abs(raw) > 1e-9):
            return result
        result = result.copy()
        result[:, 2] += raw
        if self.verbose:
            lift = raw[raw > 1e-9]
            drop = raw[raw < -1e-9]
            print(
                "[ground clearance] "
                f"contact_aware={contact_aware} "
                f"corrected={int(np.count_nonzero(np.abs(raw) > 1e-9))} "
                f"lift_frames={int(lift.size)} max_lift={float(lift.max()) if lift.size else 0.0:.4f} m "
                f"drop_frames={int(drop.size)} max_drop={float(-drop.min()) if drop.size else 0.0:.4f} m "
                f"mean_abs={float(np.mean(np.abs(raw))):.4f} m p95_abs={float(np.percentile(np.abs(raw), 95)):.4f} m"
            )
        return result

    def save_results_as_csv(self, output_path):
        if len(self.result_pos) == 0:
            raise ValueError("No retarget results to save. Run retarget() first.")

        # [num_frame, num_joint], the first 7 dims are posXYZ + quat(wxyz)
        result = np.asarray(self.result_pos, dtype=np.float64)
        if result.ndim != 2 or result.shape[1] < 7:
            raise ValueError(
                f"result_pos shape must be [num_frame, num_joint>=7], got {result.shape}"
            )

        result = self._apply_ground_clearance(result)

        # Reorder the first-7-column quaternion from wxyz (cols 3..6) to xyzw
        result_xyzw = result.copy()
        result_xyzw[:, 3:7] = result[:, [4, 5, 6, 3]]

        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        with open(output_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerows(result_xyzw.tolist())

        if self.verbose:
            print(f"Saved retarget results to: {output_path} (shape={result_xyzw.shape})")



if  __name__ == "__main__":
    args = parse_args()
    workspace_root = os.path.abspath(os.path.join(SCRIPT_DIR,"..", "robot", ".."))
    config_path = os.path.expanduser(args.config)
    if not os.path.isabs(config_path):
        config_path = os.path.join(workspace_root, config_path)

    print("mujoco version: ", mujoco.__version__)
    with open(config_path, "r") as file:
        config = yaml.safe_load(file)
    ik_match_table = config.get("ik_match_table", {})
    robot_xml_path = config.get("robot_xml_path", "")
    keypoints_path = config.get("keypoints_path", "")
    keypoints_idx = config.get("keypoints_idx","")

    config_name = os.path.splitext(os.path.basename(config_path))[0]
    if args.keypoints_name:
        keypoints_path = os.path.join(
            "output_data",
            "keypoints",
            config_name,
            f"{args.keypoints_name}_keypoints.pkl",
        )

    if robot_xml_path and not os.path.isabs(robot_xml_path):
        robot_xml_path = os.path.join(workspace_root, robot_xml_path)
    if keypoints_path and not os.path.isabs(keypoints_path):
        keypoints_path = os.path.join(workspace_root, keypoints_path)

    verbose_mode = config.get("verbose", False)
    config_render_debug = bool(config.get("render_debug", False))
    render_debug = config_render_debug if args.render_debug is None else bool(args.render_debug)
    joints_limit_offset_degrees = config.get("joints_limit_offset_degrees", {})
    contact_body_names = config.get("contact_links")
    if contact_body_names is None:
        contact_body_names = {
            field_name: config.get(field_name, [])
            for field_name in RobotRetarget.LEGACY_CONTACT_CONFIG_TO_NAMES
        }
    contact_points = config.get("contact_points")
    contact_frame_targets = config.get("contact_frame_targets")
    collision_avoidance = config.get("collision_avoidance") or {}
    ik_max_joint_step_degrees = config.get("ik_max_joint_step_degrees") or {}
    ik_max_root_step = config.get("ik_max_root_step") or {}
    ik_temporal_posture_cost = float(config.get("ik_temporal_posture_cost", 0.0))
    ground_clearance_m = config.get("ground_clearance_m")
    contact_position_cost = config.get("contact_pos_fixed_factor", 10.0)
    posture_cost = dict(config.get("posture_cost") or {})
    posture_by_source = config.get("posture_cost_by_source") or {}
    profile_cost = posture_by_source.get(args.posture_profile) or {} if isinstance(posture_by_source, dict) else {}
    if isinstance(profile_cost, dict):
        posture_cost.update({str(key): float(value) for key, value in profile_cost.items()})
    posture_targets_by_source = config.get("posture_target_joint_map_by_source") or {}
    posture_target_joint_map = dict(posture_targets_by_source.get(args.posture_profile) or {})
    orientation_costs_by_source = config.get("ik_orientation_cost_by_source") or {}
    orientation_cost_by_keypoint = dict(orientation_costs_by_source.get(args.posture_profile) or {})
    virtual_frames = config.get("virtual_frames")
    ik_step_size = config.get("ik_step_size")
    ik_max_iter = int(config.get("ik_max_iter", 50))
    ik_convergence_threshold = float(config.get("ik_convergence_threshold", 0.001))
    if verbose_mode:
        print(
            "[ik] "
            f"step_size={ik_step_size if ik_step_size is not None else 'model.timestep'} "
            f"max_iter={ik_max_iter} convergence_threshold={ik_convergence_threshold} "
            f"posture_profile={args.posture_profile} "
            f"posture_groups={list((posture_cost or {}).keys())} "
            f"joint_step_limits={ik_max_joint_step_degrees} "
            f"root_step_limit={ik_max_root_step} "
            f"virtual_frames={list((virtual_frames or {}).keys())}"
        )
    
    robot_retarget = RobotRetarget(
        model_path=robot_xml_path,
        keypoint_path=keypoints_path,
        ik_match_table=ik_match_table,
        solver="daqp",
        verbose=verbose_mode,
        render_debug=render_debug,
        joints_limit_offset_degrees=joints_limit_offset_degrees,
        contact_body_names=contact_body_names,
        contact_position_cost=contact_position_cost,
        contact_points=contact_points,
        contact_frame_targets=contact_frame_targets,
        collision_avoidance=collision_avoidance,
        ik_max_joint_step_degrees=ik_max_joint_step_degrees,
        ik_max_root_step=ik_max_root_step,
        ik_temporal_posture_cost=ik_temporal_posture_cost,
        ground_clearance_m=ground_clearance_m,
        ground_clearance_contact_aware=bool(config.get("ground_clearance_contact_aware", False)),
        ground_clearance_max_drop_m=config.get("ground_clearance_max_drop_m", 0.05),
        ground_clearance_postprocess=bool(config.get("ground_clearance_postprocess", True)),
        arm_posture_cost=float(config.get("arm_posture_cost", 0.0)),
        posture_cost=posture_cost,
        posture_target_joint_map=posture_target_joint_map,
        orientation_cost_by_keypoint=orientation_cost_by_keypoint,
        virtual_frames=virtual_frames,
        ik_step_size=None if ik_step_size is None else float(ik_step_size),
        ik_max_iter=ik_max_iter,
        ik_convergence_threshold=ik_convergence_threshold,
    )

    robot_retarget.retarget()

    keypoint_stem = os.path.splitext(os.path.basename(keypoints_path))[0]
    if keypoint_stem.endswith("_keypoints"):
        keypoint_stem = keypoint_stem[: -len("_keypoints")]
    output_csv = os.path.join(
        workspace_root,
        "output_data/robot_motion",
        f"{keypoint_stem}_{config_name}.csv",
    )
    robot_retarget.save_results_as_csv(output_csv)
