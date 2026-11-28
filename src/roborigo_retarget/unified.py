# Copyright (c) 2026-2027 zh
"""
内容：
    统一骨架到 SMPL 语义节点的规范化：派生点、足尖/手部合成、接触序列。
    输出与 scripts/smpl_replay.py 的 REPLAY_BODY_NAMES 顺序一致。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .naming import (
    CANONICAL_BONES,
    DEFAULT_ALIAS_PATH,
    DERIVED_BONES,
    REPLAY_BODY_NAMES,
    load_aliases,
    resolve_canonical_bones,
)
from .skeleton import SkeletonBundle

_SLOTS = {name: index for index, name in enumerate(REPLAY_BODY_NAMES)}


def _normalize(vector: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vector, axis=-1, keepdims=True)
    return vector / np.maximum(norm, 1e-9)


def _average_quaternions_wxyz(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    dots = np.sum(first * second, axis=-1, keepdims=True)
    second = np.where(dots < 0.0, -second, second)
    averaged = first + second
    return _normalize(averaged).astype(np.float32)




# 与 scripts/smpl_replay.py::BODY_CHILDREN 一致的父子链，用于推断每根骨骼的局部轴
_BODY_CHILDREN = {
    "left_up_leg": "left_leg",
    "left_leg": "left_foot",
    "left_foot": "left_toe",
    "right_up_leg": "right_leg",
    "right_leg": "right_foot",
    "right_foot": "right_toe",
    "spine1": "spine2",
    "spine2": "chest",
    "chest": "neck",
    "neck": "head",
    "left_shoulder": "left_arm",
    "left_arm": "left_fore_arm",
    "left_fore_arm": "left_hand",
    "right_shoulder": "right_arm",
    "right_arm": "right_fore_arm",
    "right_fore_arm": "right_hand",
}


def _quat_rotate_wxyz(quaternion: np.ndarray, vector: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    return Rotation.from_quat(np.asarray(quaternion)[[1, 2, 3, 0]]).apply(vector)


def _quat_from_two_vectors(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    source = source / max(np.linalg.norm(source), 1e-9)
    target = target / max(np.linalg.norm(target), 1e-9)
    cross = np.cross(source, target)
    dot = float(np.clip(np.dot(source, target), -1.0, 1.0))
    if np.linalg.norm(cross) < 1e-9:
        rotation = np.eye(3) if dot > 0 else np.diag([1.0, -1.0, -1.0])
        quaternion = Rotation.from_matrix(rotation).as_quat()
    else:
        axis = cross / np.linalg.norm(cross)
        quaternion = Rotation.from_rotvec(axis * np.arccos(dot)).as_quat()
    return quaternion[[3, 0, 1, 2]]


def _quat_multiply_wxyz(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    rotation = Rotation.from_quat(np.asarray(first)[[1, 2, 3, 0]]) * Rotation.from_quat(
        np.asarray(second)[[1, 2, 3, 0]]
    )
    return rotation.as_quat()[[3, 0, 1, 2]]


def select_reference_frame(
    positions: np.ndarray, quaternions: np.ndarray, fps: float
) -> tuple[int, int]:
    """选择整体线速度与角速度最低的帧，用于姿态校准。"""
    frames = positions.shape[0]
    if frames <= 1:
        return 0, 1
    linear = np.linalg.norm(np.diff(positions.astype(np.float64), axis=0), axis=-1)
    dots = np.sum(quaternions[1:] * quaternions[:-1], axis=-1)
    angular = 2.0 * np.arccos(np.clip(np.abs(dots), 0.0, 1.0))
    linear_score = np.median(linear, axis=1)
    angular_score = np.median(angular, axis=1)
    linear_scale = float(np.median(linear_score[linear_score > 1e-8])) if np.any(linear_score > 1e-8) else 0.0
    angular_scale = float(np.median(angular_score[angular_score > 1e-8])) if np.any(angular_score > 1e-8) else 0.0
    if linear_scale > 0.0:
        linear_score /= linear_scale
    if angular_scale > 0.0:
        angular_score /= angular_scale
    score = linear_score + angular_score
    window = max(1, min(int(round(np.sqrt(score.size))), score.size))
    left = (window - 1) // 2
    padded = np.pad(score, (left, window - 1 - left), mode="edge")
    smoothed = np.convolve(padded, np.ones(window) / window, mode="valid")
    return int(np.argmin(smoothed)), window


def align_link_quaternions(
    positions: np.ndarray, quaternions: np.ndarray, fps: float
) -> tuple[np.ndarray, dict[str, float]]:
    """让每根骨骼的世界姿态编码其子骨方向，消除源骨架局部轴约定差异。"""
    aligned = quaternions.copy()
    reference_frame, window = select_reference_frame(positions, quaternions, fps)
    start = max(0, reference_frame - window // 2)
    stop = min(positions.shape[0], start + window)
    corrections: dict[str, float] = {}
    for parent, child in _BODY_CHILDREN.items():
        parent_index = _SLOTS[parent]
        child_index = _SLOTS[child]
        vectors = positions[start:stop, child_index] - positions[start:stop, parent_index]
        lengths = np.linalg.norm(vectors, axis=-1)
        valid = lengths > 1e-5
        if not np.any(valid):
            continue
        unit = vectors[valid] / lengths[valid, None]
        from scipy.spatial.transform import Rotation

        local = Rotation.from_quat(quaternions[start:stop, parent_index][valid][:, [1, 2, 3, 0]]).inv().apply(unit)
        axis = np.median(local, axis=0)
        norm = float(np.linalg.norm(axis))
        axis = axis / norm if norm > 1e-5 else local[0]
        max_adjustment = 0.0
        for frame_index in range(positions.shape[0]):
            vector = positions[frame_index, child_index] - positions[frame_index, parent_index]
            if np.linalg.norm(vector) < 1e-5:
                continue
            quaternion = aligned[frame_index, parent_index]
            correction = _quat_from_two_vectors(_quat_rotate_wxyz(quaternion, axis), vector)
            angle = 2.0 * np.arccos(np.clip(abs(float(correction[0])), 0.0, 1.0))
            max_adjustment = max(max_adjustment, float(angle))
            aligned[frame_index, parent_index] = _quat_multiply_wxyz(correction, quaternion)
        corrections[parent] = float(np.degrees(max_adjustment))
    return aligned, corrections


def calibrate_keypoint_orientations(
    keypoint_positions: np.ndarray,
    keypoint_quaternions: np.ndarray,
    keypoint_names: list[str],
    fps: float,
    robot_model,
    ik_match_table: dict,
) -> tuple[np.ndarray, dict[str, object]]:
    """把参考帧的关键点姿态对齐到机器人零位，消除源骨架的固定姿态偏差。"""
    import mujoco
    from scipy.spatial.transform import Rotation

    robot_data = mujoco.MjData(robot_model)
    mujoco.mj_forward(robot_model, robot_data)
    target: dict[str, np.ndarray] = {}
    for name in keypoint_names:
        entry = ik_match_table.get(name)
        if not isinstance(entry, (list, tuple)) or len(entry) < 3 or float(entry[2]) <= 0.0:
            continue
        body_id = mujoco.mj_name2id(robot_model, mujoco.mjtObj.mjOBJ_BODY, str(entry[0]))
        if body_id < 0:
            continue
        target[name] = np.asarray(robot_data.xquat[body_id], dtype=np.float64)
    if not target:
        return keypoint_quaternions.copy(), {"calibrated_keypoints": []}
    reference_frame, window = select_reference_frame(keypoint_positions, keypoint_quaternions, fps)
    calibrated = keypoint_quaternions.copy()
    for index, name in enumerate(keypoint_names):
        if name not in target:
            continue
        source = Rotation.from_quat(keypoint_quaternions[reference_frame, index][[1, 2, 3, 0]])
        target_rotation = Rotation.from_quat(target[name][[1, 2, 3, 0]])
        offset = source.inv() * target_rotation
        sequence = Rotation.from_quat(keypoint_quaternions[:, index][:, [1, 2, 3, 0]]) * offset
        calibrated[:, index] = sequence.as_quat()[:, [3, 0, 1, 2]]
    return calibrated, {
        "reference_frame": reference_frame,
        "window_frames": window,
        "calibrated_keypoints": sorted(target),
    }


def _body_forward(positions: np.ndarray) -> np.ndarray:
    lateral = positions[:, _SLOTS["right_up_leg"], :] - positions[:, _SLOTS["left_up_leg"], :]
    lateral_xy = lateral.copy()
    lateral_xy[:, 2] = 0.0
    norm = np.linalg.norm(lateral_xy, axis=1)
    valid = norm > 1e-6
    forward = np.zeros_like(lateral_xy)
    forward[valid, 0] = -lateral_xy[valid, 1] / norm[valid]
    forward[valid, 1] = lateral_xy[valid, 0] / norm[valid]
    return forward


def build_replay_bodies(
    bundle: SkeletonBundle,
    *,
    aliases_path: Path = DEFAULT_ALIAS_PATH,
    sole_offset_m: float = 0.055,
    toe_forward_m: float = 0.12,
    hand_extension_m: float = 0.08,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """把任意骨骼命名映射到 23 个重定向节点（21 语义 + 2 派生）。"""
    aliases = load_aliases(Path(aliases_path))
    resolved, missing = resolve_canonical_bones(bundle.bone_names, aliases)
    if missing:
        details = "; ".join(
            f"{name}（候选：{', '.join(candidates)}）" for name, candidates in missing.items()
        )
        raise ValueError(f"源骨架缺少必需骨骼映射：{details}")

    frames = bundle.positions.shape[0]
    positions = np.zeros((frames, len(REPLAY_BODY_NAMES), 3), dtype=np.float32)
    quaternions = np.zeros((frames, len(REPLAY_BODY_NAMES), 4), dtype=np.float32)
    for canonical, source_index in resolved.items():
        slot = _SLOTS[canonical]
        positions[:, slot] = bundle.positions[:, source_index]
        quaternions[:, slot] = bundle.quaternions[:, source_index]

    forward = _body_forward(positions)
    for side in ("left", "right"):
        toe_name = f"{side}_toe"
        if toe_name not in resolved:
            foot_slot = _SLOTS[f"{side}_foot"]
            toe_slot = _SLOTS[toe_name]
            positions[:, toe_slot] = positions[:, foot_slot] + forward * toe_forward_m
            positions[:, toe_slot, 2] -= sole_offset_m
            quaternions[:, toe_slot] = quaternions[:, foot_slot]

    for side in ("left", "right"):
        hand_name = f"{side}_hand"
        if hand_name not in resolved:
            arm_slot = _SLOTS[f"{side}_arm"]
            fore_slot = _SLOTS[f"{side}_fore_arm"]
            hand_slot = _SLOTS[hand_name]
            direction = _normalize(positions[:, fore_slot] - positions[:, arm_slot])
            positions[:, hand_slot] = positions[:, fore_slot] + direction * hand_extension_m
            quaternions[:, hand_slot] = quaternions[:, fore_slot]

    for derived in DERIVED_BONES:
        left, right = (
            ("left_up_leg", "right_up_leg") if derived == "hips_mean" else ("left_arm", "right_arm")
        )
        slot = _SLOTS[derived]
        left_slot, right_slot = _SLOTS[left], _SLOTS[right]
        positions[:, slot] = 0.5 * (positions[:, left_slot] + positions[:, right_slot])
        quaternions[:, slot] = _average_quaternions_wxyz(
            quaternions[:, left_slot], quaternions[:, right_slot]
        )

    return positions, quaternions, resolved


def windowed_point_speeds(point_positions: np.ndarray, fps: float, window: int) -> np.ndarray:
    if fps <= 0.0:
        raise ValueError(f"帧率必须为正：{fps}")
    if window <= 0:
        raise ValueError(f"窗口必须为正：{window}")
    num_frames = point_positions.shape[0]
    half_window = max(1, window // 2)
    speeds = np.zeros(point_positions.shape[:2], dtype=np.float32)
    for frame_index in range(num_frames):
        start = max(0, frame_index - half_window)
        end = min(num_frames - 1, frame_index + half_window)
        delta = end - start
        if delta <= 0:
            continue
        displacement = point_positions[end, :, :] - point_positions[start, :, :]
        speeds[frame_index, :] = np.linalg.norm(displacement, axis=-1) / (delta / fps)
    return speeds


def contact_sequence(
    positions: np.ndarray,
    *,
    contact_names: tuple[str, ...],
    fps: float,
    sole_offset_m: float,
    vel_window: int,
    vel_threshold: float,
    height_threshold: float,
    toe_forward_m: float = 0.12,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """计算 6 个接触点的世界位置、窗口速度与接触状态。"""
    points = np.zeros((positions.shape[0], len(contact_names), 3), dtype=np.float32)
    for index, name in enumerate(contact_names):
        side = "left" if name.startswith("left") else "right"
        if name.endswith("_foot_end"):
            points[:, index] = positions[:, _SLOTS[f"{side}_foot"]]
            points[:, index, 2] -= sole_offset_m
        elif name.endswith("_toe"):
            toe_slot = _SLOTS[f"{side}_toe"]
            points[:, index] = positions[:, toe_slot]
        elif name.endswith("_hand"):
            points[:, index] = positions[:, _SLOTS[f"{side}_hand"]]
        else:
            raise ValueError(f"未知接触名：{name}")
    speeds = windowed_point_speeds(points, fps=fps, window=vel_window)
    states = np.logical_and(speeds <= float(vel_threshold), points[:, :, 2] <= float(height_threshold))
    return points, speeds, states.astype(np.bool_)
