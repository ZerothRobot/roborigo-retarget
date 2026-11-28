# Copyright (c) 2026-2027 zh
"""
内容：
    统一骨架的接触检测：世界系足底偏移、窗口速度与接触状态。
    口径与 scripts/smpl_replay.py 一致，差异仅在足部参考点不再依赖 SMPL 局部轴。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from .bodies import _SLOTS


def _load_skeleton_settings(path: Path) -> dict:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"骨架配置不存在：{path}")
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    contact_links = payload.get("contact_links")
    if not isinstance(contact_links, (list, tuple)) or not contact_links:
        raise ValueError(f"骨架配置缺少 contact_links：{path}")
    return {
        "contact_links": tuple(str(name) for name in contact_links),
        "vel_window": int(payload.get("contact_vel_calculate_window", 6)),
        "vel_threshold": float(payload.get("contact_vel_threshold", 0.5)),
        "height_threshold": float(payload.get("contact_height_threshold", 0.05)),
    }


def _windowed_point_speeds(point_positions: np.ndarray, fps: float, window: int) -> np.ndarray:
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


def contact_points(
    positions: np.ndarray,
    contact_names: tuple[str, ...],
    sole_offset_m: float,
) -> np.ndarray:
    points = np.zeros((positions.shape[0], len(contact_names), 3), dtype=np.float32)
    for index, name in enumerate(contact_names):
        side = "left" if name.startswith("left") else "right"
        if name.endswith("_foot_end"):
            points[:, index] = positions[:, _SLOTS[f"{side}_foot"]]
            points[:, index, 2] -= sole_offset_m
        elif name.endswith("_toe"):
            points[:, index] = positions[:, _SLOTS[f"{side}_toe"]]
        elif name.endswith("_hand"):
            points[:, index] = positions[:, _SLOTS[f"{side}_hand"]]
        else:
            raise ValueError(f"未知接触名：{name}")
    return points


def unified_contact_sequence(
    positions: np.ndarray,
    fps: float,
    skeleton_config_path: Path,
    sole_offset_m: float = 0.055,
) -> tuple[np.ndarray, np.ndarray]:
    settings = _load_skeleton_settings(Path(skeleton_config_path))
    points = contact_points(positions, settings["contact_links"], sole_offset_m)
    speeds = _windowed_point_speeds(points, fps, settings["vel_window"])
    states = np.logical_and(
        speeds <= settings["vel_threshold"],
        points[:, :, 2] <= settings["height_threshold"],
    )
    return points, states.astype(np.bool_)
