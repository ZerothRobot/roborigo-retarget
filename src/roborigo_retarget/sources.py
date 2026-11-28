# Copyright (c) 2026-2027 zh
"""
内容：
    源动作分发：按扩展名选择 BVH / glTF / 统一骨架 NPZ 解析器，并可选重采样。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .bvh import load_bvh
from .glb import load_glb
from .skeleton import SkeletonBundle

SUPPORTED_EXTENSIONS = {".bvh", ".glb", ".gltf", ".npz"}


def detect_source_format(path: Path) -> str:
    suffix = Path(path).suffix.lower()
    if suffix == ".bvh":
        return "bvh"
    if suffix in {".glb", ".gltf"}:
        return "gltf"
    if suffix == ".npz":
        return "unified"
    raise ValueError(f"不支持的源动作格式：{suffix}")


def load_bundle(
    path: Path,
    *,
    source_format: str = "auto",
    unit: str = "auto",
    up_axis: str = "auto",
    fps: float | None = None,
    clip: int = 0,
) -> SkeletonBundle:
    path = Path(path)
    fmt = detect_source_format(path) if source_format == "auto" else source_format
    if fmt == "bvh":
        bundle = load_bvh(path, unit=unit, up_axis=up_axis)
    elif fmt == "gltf":
        bundle = load_glb(path, target_fps=float(fps) if fps else 30.0, clip=clip)
    elif fmt == "unified":
        bundle = SkeletonBundle.load(path)
    else:
        raise ValueError(f"未知源格式：{source_format}")
    if fps is not None and abs(bundle.framerate - float(fps)) > 1e-6:
        bundle = resample_bundle(bundle, float(fps))
    return bundle


def resample_bundle(bundle: SkeletonBundle, target_fps: float) -> SkeletonBundle:
    if not np.isfinite(target_fps) or target_fps <= 0.0:
        raise ValueError(f"目标帧率无效：{target_fps}")
    source_times = np.arange(bundle.positions.shape[0], dtype=np.float64) / bundle.framerate
    sample_times = np.arange(0.0, source_times[-1] + 0.5 / target_fps, 1.0 / target_fps)
    frames = sample_times.size
    bones = len(bundle.bone_names)
    positions = np.empty((frames, bones, 3), dtype=np.float32)
    for bone_index in range(bones):
        for axis in range(3):
            positions[:, bone_index, axis] = np.interp(
                sample_times, source_times, bundle.positions[:, bone_index, axis]
            )
    quaternions = np.empty((frames, bones, 4), dtype=np.float32)
    clipped = np.clip(sample_times, source_times[0], source_times[-1])
    for bone_index in range(bones):
        rotations = Rotation.from_quat(bundle.quaternions[:, bone_index][:, [1, 2, 3, 0]])
        quaternions[:, bone_index] = Slerp(source_times, rotations)(clipped).as_quat()[
            :, [3, 0, 1, 2]
        ]
    return SkeletonBundle(
        bone_names=list(bundle.bone_names),
        parents=bundle.parents.copy(),
        positions=positions,
        quaternions=quaternions,
        framerate=target_fps,
        source_format=bundle.source_format,
        root_index=bundle.root_index,
    )
