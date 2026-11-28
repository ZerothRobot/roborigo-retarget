# Copyright (c) 2026-2027 zh
"""
内容：
    统一骨架数据契约：BVH / GLB 解析结果的内存表示、NPZ 读写与基本校验。
    位置为世界系、单位米、Z-up；四元数为 wxyz。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class SkeletonBundle:
    bone_names: list[str]
    parents: np.ndarray
    positions: np.ndarray
    quaternions: np.ndarray
    framerate: float
    source_format: str = "unknown"
    root_index: int = 0

    def __post_init__(self) -> None:
        self.bone_names = [str(name) for name in self.bone_names]
        self.parents = np.asarray(self.parents, dtype=np.int32)
        self.positions = np.asarray(self.positions, dtype=np.float32)
        self.quaternions = np.asarray(self.quaternions, dtype=np.float32)
        self.framerate = float(self.framerate)
        self.validate()

    def validate(self) -> None:
        bone_count = len(self.bone_names)
        if bone_count == 0:
            raise ValueError("骨架不包含任何骨骼")
        if self.parents.shape != (bone_count,):
            raise ValueError(f"parents 形状应为 [{bone_count}]，实际 {self.parents.shape}")
        if np.any(self.parents < -1) or np.any(self.parents >= bone_count):
            raise ValueError("parents 含越界索引")
        if self.parents[self.root_index] != -1:
            raise ValueError("root_index 指向的骨骼必须是根骨骼")
        frames = self.positions.shape[0]
        if self.positions.shape != (frames, bone_count, 3):
            raise ValueError(f"positions 形状应为 [帧数, {bone_count}, 3]，实际 {self.positions.shape}")
        if self.quaternions.shape != (frames, bone_count, 4):
            raise ValueError(f"quaternions 形状应为 [帧数, {bone_count}, 4]，实际 {self.quaternions.shape}")
        if frames == 0:
            raise ValueError("骨架不包含任何帧")
        if not np.isfinite(self.positions).all():
            raise ValueError("positions 含非有限值")
        if not np.isfinite(self.quaternions).all():
            raise ValueError("quaternions 含非有限值")
        norms = np.linalg.norm(self.quaternions, axis=-1)
        if np.any(np.abs(norms - 1.0) > 1e-3):
            raise ValueError(f"四元数未归一化，最大偏差 {float(np.abs(norms - 1.0).max()):.6f}")
        if not np.isfinite(self.framerate) or self.framerate <= 0.0:
            raise ValueError(f"帧率无效：{self.framerate}")

    def select(self, start: int = 0, end: int | None = None, stride: int = 1) -> SkeletonBundle:
        if stride < 1:
            raise ValueError(f"stride 必须为正整数，实际 {stride}")
        total = self.positions.shape[0]
        start = max(0, int(start))
        end = total if end is None else min(total, int(end))
        if start >= end:
            raise ValueError(f"帧区间为空：[{start}, {end})")
        indices = np.arange(start, end, stride)
        return SkeletonBundle(
            bone_names=list(self.bone_names),
            parents=self.parents.copy(),
            positions=self.positions[indices].copy(),
            quaternions=self.quaternions[indices].copy(),
            framerate=self.framerate / stride,
            source_format=self.source_format,
            root_index=self.root_index,
        )

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            bone_names=np.asarray(self.bone_names, dtype="U128"),
            parents=self.parents.astype(np.int32),
            positions=self.positions,
            quaternions=self.quaternions,
            framerate=np.asarray(self.framerate, dtype=np.float64),
            up_axis=np.asarray("Z"),
            source_format=np.asarray(self.source_format),
            root_index=np.asarray(self.root_index, dtype=np.int32),
        )

    @classmethod
    def load(cls, path: Path) -> SkeletonBundle:
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"统一骨架文件不存在：{path}")
        with np.load(path, allow_pickle=False) as data:
            missing = {"bone_names", "parents", "positions", "quaternions", "framerate"} - set(data.files)
            if missing:
                raise ValueError(f"统一骨架 NPZ 缺少字段：{sorted(missing)}")
            up_axis = str(np.asarray(data["up_axis"]).item()) if "up_axis" in data.files else "Z"
            if up_axis.upper() != "Z":
                raise ValueError(f"统一骨架必须为 Z-up，实际 {up_axis}")
            return cls(
                bone_names=[str(name) for name in np.asarray(data["bone_names"]).tolist()],
                parents=np.asarray(data["parents"], dtype=np.int32),
                positions=np.asarray(data["positions"], dtype=np.float32),
                quaternions=np.asarray(data["quaternions"], dtype=np.float32),
                framerate=float(np.asarray(data["framerate"]).item()),
                source_format=str(np.asarray(data["source_format"]).item())
                if "source_format" in data.files
                else "unified",
                root_index=int(np.asarray(data["root_index"]).item())
                if "root_index" in data.files
                else 0,
            )
