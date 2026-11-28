# Copyright (c) 2026-2027 zh
"""
内容：
    重定向源适配层入口：识别 BVH / glTF / 统一骨架 NPZ，产出 24 个重定向节点
    与接触覆盖，并声明姿态跟踪策略。供 scripts/smpl_replay.py 调用。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .bodies import build_replay_bodies
from .contact import unified_contact_sequence
from .naming import DEFAULT_ALIAS_PATH
from .skeleton import SkeletonBundle
from .sources import load_bundle

UNIFIED_SUFFIXES = {".bvh", ".glb", ".gltf"}
_UNIFIED_NPZ_FIELDS = {"bone_names", "parents", "positions", "quaternions", "framerate"}


@dataclass
class UnifiedMotion:
    positions: np.ndarray
    quaternions: np.ndarray
    fps: float
    orientation_mode: str
    source_format: str


def detect_unified_motion(path: Path) -> bool:
    """判断输入是否由本适配层处理；SMPL-X npz 仍走上游分支。"""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in UNIFIED_SUFFIXES:
        return True
    if suffix != ".npz":
        return False
    try:
        with np.load(path, allow_pickle=False) as data:
            return _UNIFIED_NPZ_FIELDS <= set(data.files)
    except (OSError, ValueError):
        return False


def build_unified_buffers(
    motion_file: Path,
    translation_offset: np.ndarray,
    *,
    aliases_path: Path = DEFAULT_ALIAS_PATH,
) -> UnifiedMotion | None:
    motion_file = Path(motion_file)
    if not detect_unified_motion(motion_file):
        return None
    bundle: SkeletonBundle = load_bundle(motion_file)
    positions, quaternions, _ = build_replay_bodies(
        bundle,
        aliases_path=Path(aliases_path),
    )
    offset = np.asarray(translation_offset, dtype=np.float32).reshape(3)
    if np.any(offset):
        positions = positions + offset
    orientation_mode = "position_only" if bundle.source_format in {"glb", "gltf"} else "tracked"
    return UnifiedMotion(
        positions=positions,
        quaternions=quaternions,
        fps=float(bundle.framerate),
        orientation_mode=orientation_mode,
        source_format=bundle.source_format,
    )


def build_unified_contact(
    motion: UnifiedMotion,
    skeleton_config_path: Path,
    *,
    sole_offset_m: float = 0.055,
) -> tuple[np.ndarray, np.ndarray]:
    return unified_contact_sequence(
        motion.positions,
        motion.fps,
        skeleton_config_path,
        sole_offset_m=sole_offset_m,
    )
