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
    python scripts/robot_retarget.py --config config/robot/origo.yaml

    # Override render_debug from terminal (highest priority)
    python scripts/robot_retarget.py --config config/robot/origo.yaml --render-debug

    # Override keypoints_path from terminal by motion stem only
    python scripts/robot_retarget.py --config config/robot/origo.yaml --keypoints-name body_check_001__A548_M_from_g1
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
        default=os.path.join("config", "robot", "origo.yaml"),
        help="Robot YAML config path (default: config/robot/origo.yaml)",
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
        help="Select an optional posture_cost_by_source profile (e.g. bvh, glb, robot).",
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
        ground_clearance_m: float | None = None,
        ground_clearance_contact_aware: bool = False,
        ground_clearance_max_drop_m: float | None = 0.05,
        arm_posture_cost: float = 0.0,
        posture_cost: dict | None = None,
        virtual_frames: dict | None = None,
        ik_step_size: float | None = None,
        ik_max_iter: int = 50,
        ik_convergence_threshold: float = 0.001,
    ):
        self.xml_file = model_path
        self.keypoint_path = keypoint_path
        self.ik_match_table = ik_match_table
        self.virtual_frames = self._normalize_virtual_frames(virtual_frames)
        self.model = self._load_model_with_ground(self.xml_file)
        self.data = mujoco.MjData(self.model)
        self.max_iter = int(ik_max_iter)
        self.ik_step_size = None if ik_step_size is None else float(ik_step_size)
        self.ik_convergence_threshold = float(ik_convergence_threshold)
        self.damping = damping
        self.render_debug = render_debug
        self.joints_limit_offset_degrees = joints_limit_offset_degrees or {}
        self.contact_body_names = self._normalize_contact_body_names(contact_body_names)
        self.contact_points = contact_points or {}
        self.contact_position_cost = float(contact_position_cost)
        self.ground_clearance_m = None if ground_clearance_m is None else float(ground_clearance_m)
        self.ground_clearance_contact_aware = bool(ground_clearance_contact_aware)
        self.ground_clearance_max_drop_m = None if ground_clearance_max_drop_m is None else float(ground_clearance_max_drop_m)
        self.arm_posture_cost = float(arm_posture_cost)
        self.posture_cost = dict(posture_cost or {})
        self.arm_posture_task = None
        self.verbose = verbose
        self.solver = solver
        self.human_body_to_task = {}
        self.task_errors = {}
        self.result_pos = []
        self.contact_state_name_to_idx = {}
        self.keypoint_name_to_idx = {}
        self.body_name_to_source_keypoint = {}
        self.body_name_to_contact_task = {}
        self.contact_targets = []
        self.current_contact_points = []

        self.robot_motor_names = {}

        self.setup_retarget_configuration()
        self.load_keypoints()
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

    def _load_model_with_ground(self, xml_file: str) -> mujoco.MjModel:
        """Load the robot XML and add a MuJoCo default-style ground (checker plane + skybox).

        The ground geom has collision disabled (contype/conaffinity=0) and serves only as a
        visual reference; it does not affect mink IK's pure kinematic solving.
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

        # Add the (infinite) ground plane, collision disabled, for visualization only
        ground = spec.worldbody.add_geom(
            name="ground",
            type=mujoco.mjtGeom.mjGEOM_PLANE,
            size=[0, 0, 0.05],
            material="groundplane",
            pos=[0, 0, 0],
        )
        ground.contype = 0
        ground.conaffinity = 0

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
        self.ik_limits = [mink.ConfigurationLimit(self.model)]
        # VELOCITY_LIMITS = {k: 3*np.pi for k in self.robot_motor_names.keys()}
        # self.ik_limits.append(mink.VelocityLimit(self.model, VELOCITY_LIMITS)) 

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

        for keypoint_name, entry in self.ik_match_table.items():
            robot_frame, pos_weight, rot_weight = entry
            if pos_weight != 0 or rot_weight != 0:
                frame_type = "site" if robot_frame in self.virtual_frames else "body"
                task = mink.FrameTask(
                    frame_name=robot_frame,
                    frame_type=frame_type,
                    position_cost=pos_weight,
                    orientation_cost=rot_weight,
                    lm_damping=1,
                )
                # Use the keypoint name as the key for indexing keypoint data in update_targets
                self.human_body_to_task[keypoint_name] = task
                self.body_name_to_source_keypoint[robot_frame] = keypoint_name

                self.tasks.append(task)
                self.robot_frame_names.append(robot_frame)
                self.task_errors[task] = []

        if self.arm_posture_task is not None:
            self.tasks.append(self.arm_posture_task)

    def _build_contact_name_to_body(self) -> dict:
        """解析「源接触名 -> 目标 body」。

        优先使用配置里的 ``contact_points``（接触名 -> 接触点；接触点可以直接给出
        body，也可以用 MJCF 里的球体 geom 表示，此时 body 由 geom 反查）；未声明时
        回落到上游的「contact_links 与 contact_names 等长、按顺序逐一配对」。
        """
        mapping = {}
        if self.contact_points:
            for contact_name, spec in self.contact_points.items():
                body_name = self._resolve_contact_point_body(spec)
                if body_name is None:
                    if self.verbose:
                        print(f"[contact target] cannot resolve a target body for {contact_name}")
                    continue
                mapping[str(contact_name)] = body_name
            return mapping

        if self.contact_body_names and len(self.contact_body_names) == len(self.contact_names):
            for body_name, contact_name in zip(self.contact_body_names, self.contact_names):
                mapping[str(contact_name)] = str(body_name)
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

        name_to_body = self._build_contact_name_to_body()
        if not name_to_body:
            if self.verbose:
                print(
                    "[contact target] skip: robot contact_links count "
                    f"{len(self.contact_body_names)} != keypoint contact_names count "
                    f"{len(self.contact_names)}, and no contact_points mapping is declared"
                )
            return

        # 按目标 body 分组：多个源接触名可以指向同一个 body（Origo 的足跟 / 足尖都
        # 挂在踝体上），每个 body 只建一个 FrameTask，接触状态取各接触名的逻辑或。
        grouped_state_indices: dict[str, list[int]] = {}
        ordered_body_names: list[str] = []
        for contact_name, contact_state_idx in self.contact_state_name_to_idx.items():
            body_name = name_to_body.get(str(contact_name))
            if body_name is None:
                continue
            if body_name not in grouped_state_indices:
                grouped_state_indices[body_name] = []
                ordered_body_names.append(body_name)
            grouped_state_indices[body_name].append(int(contact_state_idx))

        for body_name in ordered_body_names:
            source_keypoint_name = self._resolve_body_source_keypoint(body_name)
            if source_keypoint_name is None:
                if self.verbose:
                    print(f"[contact target] could not find a source keypoint for {body_name}")
                continue

            task = self._ensure_contact_task(body_name)
            state_indices = grouped_state_indices[body_name]
            self.contact_targets.append(
                {
                    "body_name": body_name,
                    "contact_names": [
                        name
                        for name, idx in self.contact_state_name_to_idx.items()
                        if idx in state_indices
                    ],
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
                f"{'/'.join(item['contact_names'])}->{item['body_name']} "
                f"(src={item['source_keypoint_name']})"
                for item in self.contact_targets
            ]
            print(f"[contact target] enabled: {summary}")

    def _resolve_body_source_keypoint(self, body_name):
        if body_name in self.keypoint_name_to_idx:
            return body_name
        return self.body_name_to_source_keypoint.get(body_name)

    def _ensure_contact_task(self, body_name):
        existing_task = self.body_name_to_contact_task.get(body_name)
        if existing_task is not None:
            return existing_task

        task = mink.FrameTask(
            frame_name=body_name,
            frame_type="body",
            position_cost=self.contact_position_cost,
            orientation_cost=0.0,
            lm_damping=1,
        )
        self.body_name_to_contact_task[body_name] = task
        self.tasks.append(task)
        self.robot_frame_names.append(body_name)
        self.task_errors[task] = []
        return task

    def _get_target_pose(self, frame_idx, keypoint_name):
        keypoint_idx = self.keypoint_name_to_idx[keypoint_name]
        target_pos = self.keypoints_pos[frame_idx, keypoint_idx]
        target_quat = self.keypoints_quat[frame_idx, keypoint_idx]
        return target_pos, target_quat

    def _get_body_pose(self, body_name):
        body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        if body_id < 0:
            raise ValueError(f"Body not found: {body_name}")
        return self.configuration.data.xpos[body_id], self.configuration.data.xquat[body_id]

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
                target_pos, target_quat = self._get_body_pose(contact_target["body_name"])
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
        data = self.configuration.data
        for robot_frame in self.robot_frame_names:
            body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, robot_frame)
            if body_id < 0:
                continue
            body_pos = data.xpos[body_id]
            body_quat = data.xquat[body_id]  # wxyz
            if not self._draw_pose(
                scene, body_pos, body_quat, robot_rgba,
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

        if self.render_debug:
            viewer = mujoco.viewer.launch_passive(
                self.model, self.configuration.data, key_callback=key_callback
            )
            print("Controls: Space play/pause")

        try:
            for frame_idx in tqdm(range(self.num_frames), desc="Retargeting", unit="frame"):
                start_time = time.time()
                if self.arm_posture_task is not None:
                    self.arm_posture_task.set_target(self.configuration.q.copy())
                self.update_targets(frame_idx)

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
        if self.ground_clearance_m is None:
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
    ground_clearance_m = config.get("ground_clearance_m")
    contact_position_cost = config.get("contact_pos_fixed_factor", 10.0)
    posture_cost = dict(config.get("posture_cost") or {})
    posture_by_source = config.get("posture_cost_by_source") or {}
    profile_cost = posture_by_source.get(args.posture_profile) or {} if isinstance(posture_by_source, dict) else {}
    if isinstance(profile_cost, dict):
        posture_cost.update({str(key): float(value) for key, value in profile_cost.items()})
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
        ground_clearance_m=ground_clearance_m,
        ground_clearance_contact_aware=bool(config.get("ground_clearance_contact_aware", False)),
        ground_clearance_max_drop_m=config.get("ground_clearance_max_drop_m", 0.05),
        arm_posture_cost=float(config.get("arm_posture_cost", 0.0)),
        posture_cost=posture_cost,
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
