# Copyright (c) 2026-2027 zh
"""
内容：
    glTF 2.0（.glb / .gltf）骨架动画解析：节点层级、skin 关节、动画采样，
    输出统一骨架 bundle（世界系、米、Z-up、wxyz）。
    只取骨架，不处理蒙皮网格。
"""

from __future__ import annotations

import base64
import json
import struct
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .skeleton import SkeletonBundle

_COMPONENT_DTYPES = {
    5120: np.dtype("i1"),
    5121: np.dtype("u1"),
    5122: np.dtype("<i2"),
    5123: np.dtype("<u2"),
    5125: np.dtype("<u4"),
    5126: np.dtype("<f4"),
}
_ACCESSOR_WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
_GLB_MAGIC = b"glTF"


def _read_gltf(path: Path) -> tuple[dict[str, Any], list[bytes]]:
    path = Path(path)
    if path.suffix.lower() == ".gltf":
        return json.loads(path.read_text(encoding="utf-8")), []
    raw = path.read_bytes()
    if len(raw) < 20:
        raise ValueError("GLB 文件头不完整")
    magic, version, total = struct.unpack_from("<4sII", raw)
    if magic != _GLB_MAGIC or version != 2 or total != len(raw):
        raise ValueError("GLB 文件头或版本无效")
    cursor = 12
    document = None
    binary_chunks: list[bytes] = []
    while cursor + 8 <= len(raw):
        length, kind = struct.unpack_from("<II", raw, cursor)
        cursor += 8
        chunk = raw[cursor : cursor + length]
        cursor += length
        if len(chunk) != length:
            raise ValueError("GLB 数据块截断")
        if kind == 0x4E4F534A:
            document = json.loads(chunk.decode("utf-8").rstrip(" \0"))
        elif kind == 0x004E4942:
            binary_chunks.append(chunk)
    if document is None:
        raise ValueError("GLB 缺少 JSON 数据块")
    buffers: list[bytes] = []
    for index, buffer in enumerate(document.get("buffers", [])):
        uri = buffer.get("uri")
        if uri is None:
            if index >= len(binary_chunks):
                raise ValueError("GLB 缺少二进制 buffer")
            payload = binary_chunks[index]
        elif uri.startswith("data:"):
            payload = base64.b64decode(uri.split(",", 1)[1])
        else:
            payload = (path.parent / uri).read_bytes()
        if len(payload) < int(buffer.get("byteLength", 0)):
            raise ValueError(f"glTF buffer {index} 数据长度不足")
        buffers.append(payload)
    return document, buffers


def _read_accessor(document: dict[str, Any], buffers: list[bytes], accessor_index: int) -> np.ndarray:
    accessor = document["accessors"][accessor_index]
    dtype = _COMPONENT_DTYPES[int(accessor["componentType"])]
    width = _ACCESSOR_WIDTH[accessor["type"]]
    count = int(accessor["count"])
    result = np.zeros((count, width), dtype=dtype)
    if "bufferView" in accessor:
        view = document["bufferViews"][accessor["bufferView"]]
        payload = buffers[int(view.get("buffer", 0))]
        offset = int(view.get("byteOffset", 0)) + int(accessor.get("byteOffset", 0))
        stride = int(view.get("byteStride", dtype.itemsize * width))
        for row in range(count):
            begin = offset + row * stride
            result[row] = np.frombuffer(payload, dtype=dtype, count=width, offset=begin)
    if accessor.get("normalized") and dtype.kind in "iu":
        result = result.astype(np.float32) / np.iinfo(dtype).max
    sparse = accessor.get("sparse")
    if sparse:
        indices_accessor = sparse["indices"]
        index_dtype = _COMPONENT_DTYPES[int(indices_accessor["componentType"])]
        index_view = document["bufferViews"][indices_accessor["bufferView"]]
        index_buffer = buffers[int(index_view.get("buffer", 0))]
        index_offset = int(index_view.get("byteOffset", 0)) + int(indices_accessor.get("byteOffset", 0))
        indices = np.frombuffer(
            index_buffer, dtype=index_dtype, count=int(sparse["count"]), offset=index_offset
        ).astype(int)
        values_accessor = sparse["values"]
        value_view = document["bufferViews"][values_accessor["bufferView"]]
        value_buffer = buffers[int(value_view.get("buffer", 0))]
        value_offset = int(value_view.get("byteOffset", 0)) + int(values_accessor.get("byteOffset", 0))
        sparse_values = np.frombuffer(
            value_buffer, dtype=dtype, count=len(indices) * width, offset=value_offset
        ).reshape(-1, width)
        result[indices] = sparse_values
    return result


def _sample_track(
    times: np.ndarray,
    values: np.ndarray,
    sample_times: np.ndarray,
    interpolation: str,
    path: str,
) -> np.ndarray:
    if interpolation == "STEP":
        indices = np.maximum(0, np.searchsorted(times, sample_times, side="right") - 1)
        return values[indices]
    if interpolation == "CUBICSPLINE":
        if len(values) != len(times) * 3:
            raise ValueError("glTF CUBICSPLINE 的关键帧值数量应为三倍")
        triplets = values.reshape(len(times), 3, -1)
        in_tangent, keys, out_tangent = triplets[:, 0], triplets[:, 1], triplets[:, 2]
        result = np.empty((len(sample_times), values.shape[-1]), dtype=np.float64)
        for index, sample_time in enumerate(sample_times):
            if sample_time <= times[0]:
                result[index] = keys[0]
                continue
            if sample_time >= times[-1]:
                result[index] = keys[-1]
                continue
            right = int(np.searchsorted(times, sample_time, side="right"))
            left = right - 1
            duration = times[right] - times[left]
            u = (sample_time - times[left]) / duration
            result[index] = (
                (2 * u**3 - 3 * u**2 + 1) * keys[left]
                + (u**3 - 2 * u**2 + u) * duration * out_tangent[left]
                + (-2 * u**3 + 3 * u**2) * keys[right]
                + (u**3 - u**2) * duration * in_tangent[right]
            )
        if path == "rotation":
            result /= np.clip(np.linalg.norm(result, axis=1, keepdims=True), 1e-12, None)
        return result
    if path == "rotation":
        rotations = Rotation.from_quat(values)
        return Slerp(times, rotations)(np.clip(sample_times, times[0], times[-1])).as_quat()
    return np.stack(
        [np.interp(sample_times, times, values[:, column]) for column in range(values.shape[1])],
        axis=1,
    )


def load_glb(path: Path, *, target_fps: float = 30.0, clip: int = 0) -> SkeletonBundle:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"GLB 文件不存在：{path}")
    document, buffers = _read_gltf(path)
    nodes = document.get("nodes", [])
    animations = document.get("animations", [])
    skins = document.get("skins", [])
    if not nodes or not animations or not skins:
        raise ValueError("GLB/glTF 动作需要节点、skin 与动画片段")
    if not 0 <= clip < len(animations):
        raise ValueError(f"动画片段下标越界：{clip}，共 {len(animations)} 段")
    animation = animations[clip]
    tracks: dict[tuple[int, str], tuple[np.ndarray, np.ndarray, str]] = {}
    all_times: list[float] = []
    for channel in animation.get("channels", []):
        target = channel.get("target", {})
        node_index = target.get("node")
        path_name = target.get("path")
        if node_index is None or path_name not in {"translation", "rotation", "scale"}:
            continue
        sampler = animation["samplers"][channel["sampler"]]
        times = _read_accessor(document, buffers, int(sampler["input"]))[:, 0].astype(np.float64)
        values = _read_accessor(document, buffers, int(sampler["output"])).astype(np.float64)
        tracks[(int(node_index), path_name)] = (
            times,
            values,
            str(sampler.get("interpolation", "LINEAR")),
        )
        all_times.extend(times.tolist())
    if not tracks or not all_times:
        raise ValueError("GLB/glTF 动画没有可采样的 TRS 通道")

    duration = max(all_times)
    fps = float(target_fps)
    sample_times = np.arange(0.0, duration + 0.5 / fps, 1.0 / fps, dtype=np.float64)

    parents = [-1] * len(nodes)
    for parent_index, node in enumerate(nodes):
        for child_index in node.get("children", []):
            if parents[child_index] >= 0:
                raise ValueError("glTF 节点存在多个父节点")
            parents[child_index] = parent_index
    skin_joints = list(map(int, skins[0].get("joints", [])))
    if not skin_joints:
        raise ValueError("glTF skin 不包含关节节点")
    joint_slot = {node_index: slot for slot, node_index in enumerate(skin_joints)}
    joint_parents = np.full(len(skin_joints), -1, dtype=np.int32)
    for slot, node_index in enumerate(skin_joints):
        parent = parents[node_index]
        if parent in joint_slot:
            joint_parents[slot] = joint_slot[parent]
    root_slots = np.flatnonzero(joint_parents < 0)
    root_index = int(root_slots[0]) if root_slots.size else 0

    node_names = [str(node.get("name", f"joint_{index}")) for index, node in enumerate(nodes)]
    positions = np.zeros((len(sample_times), len(skin_joints), 3), dtype=np.float32)
    quaternions = np.zeros((len(sample_times), len(skin_joints), 4), dtype=np.float32)

    base_translation: list[np.ndarray] = []
    base_rotation: list[np.ndarray] = []
    base_scale: list[np.ndarray] = []
    for node in nodes:
        if "matrix" in node:
            matrix = np.asarray(node["matrix"], dtype=np.float64).reshape(4, 4, order="F")
            translation = matrix[:3, 3]
            columns = matrix[:3, :3]
            scale = np.linalg.norm(columns, axis=0)
            if np.any(scale < 1e-12):
                raise ValueError("glTF node matrix 含零缩放")
            rotation = Rotation.from_matrix(columns / scale[None, :]).as_quat()
            base_translation.append(translation)
            base_rotation.append(rotation)
            base_scale.append(scale)
        else:
            base_translation.append(np.asarray(node.get("translation", [0, 0, 0]), dtype=np.float64))
            base_rotation.append(np.asarray(node.get("rotation", [0, 0, 0, 1]), dtype=np.float64))
            base_scale.append(np.asarray(node.get("scale", [1, 1, 1]), dtype=np.float64))

    sampled = {
        key: _sample_track(times, values, sample_times, interpolation, key[1])
        for key, (times, values, interpolation) in tracks.items()
    }
    up_rotation = Rotation.from_euler("x", 90.0, degrees=True)

    for frame_index in range(len(sample_times)):
        local_translation = [
            sampled.get((node_index, "translation"), np.broadcast_to(base_translation[node_index], (len(sample_times), 3)))[frame_index]
            for node_index in range(len(nodes))
        ]
        local_rotation = [
            sampled.get((node_index, "rotation"), np.broadcast_to(base_rotation[node_index], (len(sample_times), 4)))[frame_index]
            for node_index in range(len(nodes))
        ]
        local_scale = [
            sampled.get((node_index, "scale"), np.broadcast_to(base_scale[node_index], (len(sample_times), 3)))[frame_index]
            for node_index in range(len(nodes))
        ]
        global_position: list[np.ndarray | None] = [None] * len(nodes)
        global_rotation: list[Rotation | None] = [None] * len(nodes)
        global_scale: list[np.ndarray | None] = [None] * len(nodes)

        def resolve(node_index: int) -> None:
            if global_position[node_index] is not None:
                return
            parent = parents[node_index]
            local_rot = Rotation.from_quat(local_rotation[node_index])
            local_pos = np.asarray(local_translation[node_index])
            if parent < 0:
                global_position[node_index] = local_pos
                global_rotation[node_index] = local_rot
                global_scale[node_index] = np.asarray(local_scale[node_index])
            else:
                resolve(parent)
                assert global_rotation[parent] is not None and global_scale[parent] is not None
                global_position[node_index] = global_position[parent] + global_rotation[parent].apply(
                    global_scale[parent] * local_pos
                )
                global_rotation[node_index] = global_rotation[parent] * local_rot
                global_scale[node_index] = global_scale[parent] * np.asarray(local_scale[node_index])

        for slot, node_index in enumerate(skin_joints):
            resolve(node_index)
            positions[frame_index, slot] = up_rotation.apply(global_position[node_index])
            quaternions[frame_index, slot] = (up_rotation * global_rotation[node_index]).as_quat()

    return SkeletonBundle(
        bone_names=[node_names[index] for index in skin_joints],
        parents=joint_parents,
        positions=positions,
        quaternions=quaternions[..., [3, 0, 1, 2]],
        framerate=fps,
        source_format="glb" if path.suffix.lower() == ".glb" else "gltf",
        root_index=root_index,
    )
