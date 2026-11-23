# Copyright (c) 2026-2027 zh
"""
内容：
    为逐帧逆运动学提供相对上一帧配置的关节位移约束。
"""

from __future__ import annotations

import mink
import mujoco
import numpy as np


class FrameFreeJointStepLimit(mink.Limit):
    """把自由关节（根节点）的 6 维位姿限制在本帧起始配置附近。"""

    def __init__(
        self,
        model: mujoco.MjModel,
        joint_name: str,
        max_translation: float,
        max_rotation: float,
    ) -> None:
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        if joint_id < 0:
            raise ValueError(f"Unknown free joint in frame step limit: {joint_name}")
        if int(model.jnt_type[joint_id]) != int(mujoco.mjtJoint.mjJNT_FREE):
            raise ValueError(f"Frame free joint step limit requires a free joint: {joint_name}")
        if not np.isfinite(max_translation) or max_translation <= 0.0:
            raise ValueError("Root translation step limit must be positive")
        if not np.isfinite(max_rotation) or max_rotation <= 0.0:
            raise ValueError("Root rotation step limit must be positive")
        self.model = model
        self.dof_adr = int(model.jnt_dofadr[joint_id])
        self.max_translation = float(max_translation)
        self.max_rotation = float(max_rotation)
        self.reference = np.zeros(model.nq, dtype=np.float64)
        self.full_displacement = np.zeros(model.nv, dtype=np.float64)
        self.displacement = np.zeros(6, dtype=np.float64)

    @classmethod
    def from_config(
        cls,
        model: mujoco.MjModel,
        settings: dict[str, object] | None,
    ) -> FrameFreeJointStepLimit | None:
        config = dict(settings or {})
        if not config:
            return None
        joint_name = str(config.get("joint", "root")).strip()
        return cls(
            model=model,
            joint_name=joint_name,
            max_translation=float(config.get("translation_m", 0.06)),
            max_rotation=np.deg2rad(float(config.get("rotation_deg", 10.0))),
        )

    def set_reference(self, qpos: np.ndarray) -> None:
        self.reference[:] = np.asarray(qpos, dtype=np.float64)

    def compute_qp_inequalities(
        self,
        configuration: mink.Configuration,
        dt: float,
    ) -> mink.Constraint:
        if not np.isfinite(dt) or dt <= 0.0:
            raise ValueError(f"Integration timestep must be positive, got {dt}")
        current = configuration.data.qpos
        mujoco.mj_differentiatePos(
            self.model, self.full_displacement, 1.0, self.reference, current
        )
        self.displacement[:] = self.full_displacement[self.dof_adr : self.dof_adr + 6]
        translation = self.displacement[:3]
        rotation = self.displacement[3:6]
        angle = float(np.linalg.norm(rotation))
        max_translation = self.max_translation
        max_rotation = self.max_rotation
        rows = []
        bounds = []
        for axis_index in range(3):
            row = np.zeros(6, dtype=np.float64)
            row[axis_index] = 1.0
            rows.append(row)
            bounds.append(max_translation - translation[axis_index])
            rows.append(-row)
            bounds.append(max_translation + translation[axis_index])
        if angle > 1e-8:
            axis = rotation / angle
            row = np.zeros(6, dtype=np.float64)
            row[3:6] = axis
            rows.append(row)
            bounds.append(max_rotation - angle)
            rows.append(-row)
            bounds.append(max_rotation + angle)
        else:
            for axis_index in range(3):
                row = np.zeros(6, dtype=np.float64)
                row[3 + axis_index] = 1.0
                rows.append(row)
                bounds.append(max_rotation)
                rows.append(-row)
                bounds.append(max_rotation)
        projection = np.eye(self.model.nv, dtype=np.float64)[self.dof_adr : self.dof_adr + 6]
        return mink.Constraint(G=np.asarray(rows) @ projection, h=np.asarray(bounds))


class FrameJointStepLimit(mink.Limit):
    """把关节限制在本帧起始配置附近，防止 IK 子迭代切换到其他解支。"""
    def __init__(
        self,
        model: mujoco.MjModel,
        joint_steps: dict[str, float],
    ) -> None:
        self.model = model
        self.joint_names = tuple(joint_steps)
        self.qpos_indices = np.empty(len(joint_steps), dtype=np.int32)
        self.dof_indices = np.empty(len(joint_steps), dtype=np.int32)
        self.max_steps = np.empty(len(joint_steps), dtype=np.float64)
        for index, (joint_name, max_step) in enumerate(joint_steps.items()):
            joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
            if joint_id < 0:
                raise ValueError(f"Unknown joint in frame step limit: {joint_name}")
            if int(model.jnt_type[joint_id]) != int(mujoco.mjtJoint.mjJNT_HINGE):
                raise ValueError(f"Frame step limit supports hinge joints only: {joint_name}")
            if not np.isfinite(max_step) or max_step <= 0.0:
                raise ValueError(f"Frame step limit must be positive for {joint_name}")
            self.qpos_indices[index] = int(model.jnt_qposadr[joint_id])
            self.dof_indices[index] = int(model.jnt_dofadr[joint_id])
            self.max_steps[index] = float(max_step)
        self.reference = np.zeros(len(joint_steps), dtype=np.float64)

    @classmethod
    def from_name_patterns(
        cls,
        model: mujoco.MjModel,
        max_step_degrees_by_pattern: dict[str, float],
    ) -> FrameJointStepLimit | None:
        joint_steps = {}
        for joint_id in range(model.njnt):
            if int(model.jnt_type[joint_id]) != int(mujoco.mjtJoint.mjJNT_HINGE):
                continue
            joint_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint_id) or ""
            matches = [
                float(max_degrees)
                for pattern, max_degrees in max_step_degrees_by_pattern.items()
                if str(pattern) in joint_name
            ]
            if matches:
                joint_steps[joint_name] = np.deg2rad(min(matches))
        return cls(model, joint_steps) if joint_steps else None

    def set_reference(self, qpos: np.ndarray) -> None:
        self.reference[:] = np.asarray(qpos, dtype=np.float64)[self.qpos_indices]

    def compute_qp_inequalities(
        self,
        configuration: mink.Configuration,
        dt: float,
    ) -> mink.Constraint:
        if not np.isfinite(dt) or dt <= 0.0:
            raise ValueError(f"Integration timestep must be positive, got {dt}")
        current = configuration.data.qpos[self.qpos_indices]
        upper_displacement = self.reference + self.max_steps - current
        lower_displacement = current - self.reference + self.max_steps
        projection = np.eye(self.model.nv, dtype=np.float64)[self.dof_indices]
        return mink.Constraint(
            G=np.vstack((projection, -projection)),
            h=np.concatenate((upper_displacement, lower_displacement)),
        )
