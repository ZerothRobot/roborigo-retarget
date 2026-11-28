# Copyright (c) 2026-2027 zh
"""
内容：
    BVH 解析：层级、通道顺序、帧率与长度单位，输出统一骨架 bundle。
    只做解析与最小校验，不做骨骼语义映射。
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .skeleton import SkeletonBundle

_OFFSET_PATTERN = re.compile(
    r"^\s*OFFSET\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)", re.IGNORECASE
)
_UNIT_FACTORS = {"m": 1.0, "cm": 0.01, "mm": 0.001}


class _BvhNode:
    def __init__(self, name: str, parent: int) -> None:
        self.name = name
        self.parent = parent
        self.offset = np.zeros(3, dtype=np.float64)
        self.channels: list[str] = []


def infer_bvh_source_unit(path: Path) -> tuple[str, float]:
    """根据非根 OFFSET 的最大模长推断长度单位。"""
    lengths = []
    skipped_root = False
    for line in Path(path).read_text(encoding="utf-8-sig", errors="replace").splitlines():
        if line.strip().upper() == "MOTION":
            break
        match = _OFFSET_PATTERN.match(line)
        if not match:
            continue
        length = float(np.linalg.norm(np.asarray(match.groups(), dtype=np.float64)))
        if not skipped_root:
            skipped_root = True
            continue
        if length > 1e-8:
            lengths.append(length)
    if not lengths:
        raise ValueError("BVH 层级缺少非根 OFFSET，无法自动识别长度单位")
    largest = max(lengths)
    unit = "mm" if largest >= 300.0 else "cm" if largest >= 3.0 else "m"
    return unit, largest


def _parse_hierarchy(tokens: list[str]) -> tuple[list[_BvhNode], int]:
    cursor = 0
    nodes: list[_BvhNode] = []

    def take() -> str:
        nonlocal cursor
        if cursor >= len(tokens):
            raise ValueError("BVH 骨架意外结束")
        value = tokens[cursor]
        cursor += 1
        return value

    def parse_node(parent: int) -> int:
        nonlocal cursor
        node_type = take()
        if node_type not in {"ROOT", "JOINT", "End"}:
            raise ValueError(f"BVH 节点声明无效：{node_type}")
        if node_type == "End":
            if take() != "Site":
                raise ValueError("BVH End Site 声明无效")
            name = f"EndSite_{parent}_{len(nodes)}"
        else:
            name = take()
        if take() != "{":
            raise ValueError(f"BVH 节点 {name} 缺少左花括号")
        index = len(nodes)
        node = _BvhNode(name, parent)
        nodes.append(node)
        while cursor < len(tokens) and tokens[cursor] != "}":
            item = tokens[cursor]
            if item == "OFFSET":
                take()
                node.offset = np.asarray([float(take()), float(take()), float(take())], dtype=np.float64)
            elif item == "CHANNELS":
                take()
                node.channels = [take() for _ in range(int(take()))]
            elif item in {"JOINT", "End"}:
                parse_node(index)
            else:
                raise ValueError(f"BVH 节点 {name} 含未知字段：{item}")
        if take() != "}":
            raise ValueError(f"BVH 节点 {name} 缺少右花括号")
        return index

    if take().upper() != "HIERARCHY":
        raise ValueError("BVH 缺少 HIERARCHY 区段")
    root_index = parse_node(-1)
    return nodes, root_index


def load_bvh(path: Path, *, unit: str = "auto", up_axis: str = "auto") -> SkeletonBundle:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"BVH 文件不存在：{path}")
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    tokens = re.findall(r"[{}]|[^\s{}]+", text)

    motion_index = next(
        (index for index, token in enumerate(tokens) if token.upper() == "MOTION"), None
    )
    if motion_index is None:
        raise ValueError("BVH 缺少 MOTION 区段")
    nodes, root_index = _parse_hierarchy(tokens[:motion_index])

    cursor = motion_index + 1

    def take() -> str:
        nonlocal cursor
        if cursor >= len(tokens):
            raise ValueError("BVH MOTION 段不完整")
        value = tokens[cursor]
        cursor += 1
        return value

    if take().lower() != "frames:":
        raise ValueError("BVH 缺少 Frames 字段")
    frame_count = int(take())
    if take().lower() != "frame":
        raise ValueError("BVH 缺少 Frame Time 字段")
    if take().lower() != "time:":
        raise ValueError("BVH 缺少 Frame Time 字段")
    frame_time = float(take())
    if frame_count <= 0 or frame_time <= 0.0:
        raise ValueError("BVH 帧数与帧间隔必须大于零")

    channel_count = sum(len(node.channels) for node in nodes)
    values = np.asarray([float(value) for value in tokens[cursor:]], dtype=np.float64)
    if values.size != frame_count * channel_count:
        raise ValueError(
            f"BVH 动作值数量 {values.size} 与预期 {frame_count * channel_count} 不符"
        )
    values = values.reshape(frame_count, channel_count)

    if unit == "auto":
        unit, _ = infer_bvh_source_unit(path)
    factor = _UNIT_FACTORS.get(unit.lower())
    if factor is None:
        raise ValueError(f"未知 BVH 长度单位：{unit}")

    frame_total, bone_total = frame_count, len(nodes)
    positions = np.zeros((frame_total, bone_total, 3), dtype=np.float64)
    rotations_xyzw = np.zeros((frame_total, bone_total, 4), dtype=np.float64)
    rotations_xyzw[..., 3] = 1.0

    offset = 0
    for index, node in enumerate(nodes):
        local_position = np.broadcast_to(node.offset * factor, (frame_total, 3)).copy()
        axes: list[str] = []
        angles: list[np.ndarray] = []
        channel_values = values[:, offset : offset + len(node.channels)]
        offset += len(node.channels)
        for channel_index, channel in enumerate(node.channels):
            key = channel.lower()
            if key.endswith("position"):
                local_position[:, "xyz".index(key[0])] = channel_values[:, channel_index] * factor
            elif key.endswith("rotation"):
                axes.append(key[0].upper())
                angles.append(channel_values[:, channel_index])
            else:
                raise ValueError(f"BVH 通道不受支持：{channel}")
        if axes:
            local_rotation = Rotation.from_euler("".join(axes), np.stack(angles, axis=1), degrees=True)
            rotations_xyzw[:, index] = local_rotation.as_quat()
        parent = node.parent
        if parent < 0:
            positions[:, index] = local_position
        else:
            parent_rotation = Rotation.from_quat(rotations_xyzw[:, parent])
            positions[:, index] = positions[:, parent] + parent_rotation.apply(local_position)
            rotations_xyzw[:, index] = (
                parent_rotation * Rotation.from_quat(rotations_xyzw[:, index])
            ).as_quat()

    up = str(up_axis).lower()
    if up == "auto":
        up = "y"
    if up == "y":
        fix = Rotation.from_euler("x", 90.0, degrees=True)
        positions = fix.apply(positions.reshape(-1, 3)).reshape(positions.shape)
        rotations_xyzw = (fix * Rotation.from_quat(rotations_xyzw.reshape(-1, 4))).as_quat()
        rotations_xyzw = rotations_xyzw.reshape(frame_total, bone_total, 4)
    elif up != "z":
        raise ValueError(f"未知 up_axis：{up_axis}")

    parents = np.asarray([node.parent for node in nodes], dtype=np.int32)
    return SkeletonBundle(
        bone_names=[node.name for node in nodes],
        parents=parents,
        positions=positions.astype(np.float32),
        quaternions=rotations_xyzw[..., [3, 0, 1, 2]].astype(np.float32),
        framerate=1.0 / frame_time,
        source_format="bvh",
        root_index=root_index,
    )
