# Copyright (c) 2026-2027 zh
"""解析 BVH 与 GLB/glTF 动作并生成统一骨架 NPZ。"""

from __future__ import annotations

import base64
import json
import math
import re
import struct
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def infer_bvh_source_unit(path: Path) -> tuple[str, float]:
  """根据 BVH 非根 OFFSET 尺寸推断长度单位。"""
  offset_lengths = []
  pattern = re.compile(r"^\s*OFFSET\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)", re.IGNORECASE)
  root_offset_seen = False
  for line in path.read_text(encoding="utf-8-sig", errors="replace").splitlines():
    if line.strip().upper() == "MOTION":
      break
    match = pattern.match(line)
    if not match:
      continue
    length = float(np.linalg.norm(np.asarray([float(value) for value in match.groups()], dtype=np.float64)))
    if not root_offset_seen:
      root_offset_seen = True
    elif length > 1e-8:
      offset_lengths.append(length)
  if not offset_lengths:
    raise ValueError("BVH 层级缺少非根 OFFSET，无法自动识别长度单位")
  largest = max(offset_lengths)
  unit = "mm" if largest >= 300.0 else "cm" if largest >= 3.0 else "m"
  return unit, largest


class _BvhNode:
  def __init__(self, name: str, parent: int, offset: list[float], channels: list[str]) -> None:
    self.name = name
    self.parent = parent
    self.offset = np.asarray(offset, dtype=np.float64)
    self.channels = channels


def _parse_bvh(path: Path, unit: str) -> tuple[list[_BvhNode], np.ndarray, float]:
  text = path.read_text(encoding="utf-8-sig", errors="replace")
  tokens = re.findall(r"[{}]|[^\s{}]+", text)
  cursor = 0
  nodes: list[_BvhNode] = []

  def take() -> str:
    nonlocal cursor
    if cursor >= len(tokens):
      raise ValueError("BVH 骨架意外结束")
    value = tokens[cursor]
    cursor += 1
    return value

  if take().upper() != "HIERARCHY":
    raise ValueError("BVH 缺少 HIERARCHY 区段")

  def parse_node(parent: int, end_site: bool = False) -> None:
    node_type = take()
    if node_type not in {"ROOT", "JOINT", "End"}:
      raise ValueError(f"BVH 节点声明无效：{node_type}")
    if node_type == "End":
      if take() != "Site":
        raise ValueError("BVH End Site 声明无效")
      name = f"EndSite_{parent}_{len(nodes)}"
      end_site = True
    else:
      name = take()
    if take() != "{":
      raise ValueError(f"BVH 节点 {name} 缺少左花括号")
    index = len(nodes)
    node = _BvhNode(name, parent, [0.0, 0.0, 0.0], [])
    nodes.append(node)
    has_offset = False
    while cursor < len(tokens) and tokens[cursor] != "}":
      item = tokens[cursor]
      if item == "OFFSET":
        take()
        node.offset = np.asarray([float(take()), float(take()), float(take())], dtype=np.float64)
        has_offset = True
      elif item == "CHANNELS":
        take()
        node.channels = [take() for _ in range(int(take()))]
      elif item in {"JOINT", "End"}:
        parse_node(index, end_site=item == "End")
      else:
        raise ValueError(f"BVH 节点 {name} 含未知字段：{item}")
    if take() != "}" or not has_offset:
      raise ValueError(f"BVH 节点 {name} 缺少 OFFSET 或右花括号")

  parse_node(-1)
  if take().upper() != "MOTION":
    raise ValueError("BVH 缺少 MOTION 区段")
  if take().lower() != "frames:":
    raise ValueError("BVH 缺少 Frames 字段")
  frame_count = int(take())
  if take().lower() != "frame":
    raise ValueError("BVH 缺少 Frame Time 字段")
  if take().lower() != "time:":
    raise ValueError("BVH 缺少 Frame Time 字段")
  frame_time = float(take())
  if frame_count <= 0 or frame_time <= 0:
    raise ValueError("BVH 帧数和帧间隔必须大于零")
  channel_count = sum(len(node.channels) for node in nodes)
  values = np.asarray([float(value) for value in tokens[cursor:]], dtype=np.float64)
  if values.size != frame_count * channel_count:
    raise ValueError(f"BVH 动作值数量 {values.size} 与预期 {frame_count * channel_count} 不符")
  return nodes, values.reshape(frame_count, channel_count), 1.0 / frame_time


def _bvh_to_arrays(path: Path, unit: str) -> tuple[list[str], np.ndarray, np.ndarray, float]:
  nodes, values, fps = _parse_bvh(path, unit)
  factor = {"m": 1.0, "cm": 0.01, "mm": 0.001}[unit]
  frames, count = values.shape[0], len(nodes)
  positions = np.zeros((frames, count, 3), dtype=np.float64)
  rotations = np.zeros((frames, count, 4), dtype=np.float64)
  rotations[..., 3] = 1.0
  cursor = 0
  for index, node in enumerate(nodes):
    local_pos = np.broadcast_to(node.offset * factor, (frames, 3)).copy()
    rotation_axes = []
    rotation_values = []
    channel_values = values[:, cursor:cursor + len(node.channels)]
    cursor += len(node.channels)
    for channel_index, channel in enumerate(node.channels):
      key = channel.lower()
      if key.endswith("position"):
        axis = "xyz".index(key[0])
        position_values = channel_values[:, channel_index] * factor
        local_pos[:, axis] = position_values
      elif key.endswith("rotation"):
        rotation_axes.append(key[0].upper())
        rotation_values.append(channel_values[:, channel_index])
      else:
        raise ValueError(f"BVH 通道不受支持：{channel}")
    if rotation_axes:
      euler = np.stack(rotation_values, axis=1)
      rotations[:, index] = Rotation.from_euler("".join(rotation_axes), euler, degrees=True).as_quat()
    parent = node.parent
    if parent < 0:
      positions[:, index] = local_pos
    else:
      parent_rot = Rotation.from_quat(rotations[:, parent])
      positions[:, index] = positions[:, parent] + parent_rot.apply(local_pos)
      rotations[:, index] = (parent_rot * Rotation.from_quat(rotations[:, index])).as_quat()

  # BVH motion in the reference datasets is Y-up; convert the complete world pose to Z-up.
  up_fix = Rotation.from_euler("x", 90.0, degrees=True)
  positions = up_fix.apply(positions.reshape(-1, 3)).reshape(positions.shape)
  rotations = (up_fix * Rotation.from_quat(rotations.reshape(-1, 4))).as_quat().reshape(rotations.shape)
  return [node.name for node in nodes], positions.astype(np.float32), rotations.astype(np.float32), fps


def _read_gltf(path: Path) -> tuple[dict[str, Any], list[bytes]]:
  if path.suffix.lower() == ".gltf":
    document = json.loads(path.read_text(encoding="utf-8"))
    binary_chunks: list[bytes] = []
  else:
    raw = path.read_bytes()
    if len(raw) < 20:
      raise ValueError("GLB 文件头不完整")
    magic, version, total = struct.unpack_from("<4sII", raw)
    if magic != b"glTF" or version != 2 or total != len(raw):
      raise ValueError("GLB 文件头或版本无效")
    cursor = 12
    document = None
    binary_chunks = []
    while cursor + 8 <= len(raw):
      length, kind = struct.unpack_from("<II", raw, cursor)
      cursor += 8
      chunk = raw[cursor:cursor + length]
      cursor += length
      if len(chunk) != length:
        raise ValueError("GLB 数据块截断")
      if kind == 0x4E4F534A:
        document = json.loads(chunk.decode("utf-8").rstrip(" \0"))
      elif kind == 0x004E4942:
        binary_chunks.append(chunk)
    if document is None:
      raise ValueError("GLB 缺少 JSON 数据块")
  buffers = []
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


_COMPONENT_DTYPES = {5120: np.dtype("i1"), 5121: np.dtype("u1"), 5122: np.dtype("<i2"), 5123: np.dtype("<u2"), 5125: np.dtype("<u4"), 5126: np.dtype("<f4")}
_ACCESSOR_WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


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
    maximum = np.iinfo(dtype).max
    result = result.astype(np.float32) / maximum
  sparse = accessor.get("sparse")
  if sparse:
    indices_accessor = sparse["indices"]
    index_dtype = _COMPONENT_DTYPES[int(indices_accessor["componentType"])]
    index_view = document["bufferViews"][indices_accessor["bufferView"]]
    index_buffer = buffers[int(index_view.get("buffer", 0))]
    index_offset = int(index_view.get("byteOffset", 0)) + int(indices_accessor.get("byteOffset", 0))
    indices = np.frombuffer(index_buffer, dtype=index_dtype, count=int(sparse["count"]), offset=index_offset).astype(int)
    values_accessor = sparse["values"]
    value_view = document["bufferViews"][values_accessor["bufferView"]]
    value_buffer = buffers[int(value_view.get("buffer", 0))]
    value_offset = int(value_view.get("byteOffset", 0)) + int(values_accessor.get("byteOffset", 0))
    sparse_values = np.frombuffer(value_buffer, dtype=dtype, count=len(indices) * width, offset=value_offset).reshape(-1, width)
    result[indices] = sparse_values
  return result


def _sample_track(times: np.ndarray, values: np.ndarray, sample_times: np.ndarray, interpolation: str, path: str) -> np.ndarray:
  if interpolation == "STEP":
    indices = np.maximum(0, np.searchsorted(times, sample_times, side="right") - 1)
    return values[indices]
  if interpolation == "CUBICSPLINE":
    if len(values) != len(times) * 3:
      raise ValueError("glTF CUBICSPLINE output count must be three values per keyframe")
    triplets = values.reshape(len(times), 3, -1)
    in_tangent, key_values, out_tangent = triplets[:, 0], triplets[:, 1], triplets[:, 2]
    result = np.empty((len(sample_times), values.shape[-1]), dtype=np.float64)
    for sample_index, sample_time in enumerate(sample_times):
      if sample_time <= times[0]:
        result[sample_index] = key_values[0]
        continue
      if sample_time >= times[-1]:
        result[sample_index] = key_values[-1]
        continue
      right = int(np.searchsorted(times, sample_time, side="right"))
      left = right - 1
      duration = times[right] - times[left]
      u = (sample_time - times[left]) / duration
      h00 = 2 * u ** 3 - 3 * u ** 2 + 1
      h10 = u ** 3 - 2 * u ** 2 + u
      h01 = -2 * u ** 3 + 3 * u ** 2
      h11 = u ** 3 - u ** 2
      result[sample_index] = h00 * key_values[left] + h10 * duration * out_tangent[left] + h01 * key_values[right] + h11 * duration * in_tangent[right]
    if path == "rotation":
      result /= np.clip(np.linalg.norm(result, axis=1, keepdims=True), 1e-12, None)
    return result
  if path == "rotation":
    rotations = Rotation.from_quat(values)
    return Slerp(times, rotations)(np.clip(sample_times, times[0], times[-1])).as_quat()
  return np.stack([np.interp(sample_times, times, values[:, column]) for column in range(values.shape[1])], axis=1)


def _gltf_to_arrays(path: Path, target_fps: float | None) -> tuple[list[str], np.ndarray, np.ndarray, float]:
  document, buffers = _read_gltf(path)
  nodes = document.get("nodes", [])
  animations = document.get("animations", [])
  skins = document.get("skins", [])
  if not nodes or not animations or not skins:
    raise ValueError("GLB/glTF 动作需要节点、骨架 skin 和动画片段")
  animation = animations[0]
  tracks: dict[tuple[int, str], tuple[np.ndarray, np.ndarray, str]] = {}
  all_times = []
  for channel in animation.get("channels", []):
    target = channel.get("target", {})
    node_index = target.get("node")
    path_name = target.get("path")
    if node_index is None or path_name not in {"translation", "rotation", "scale"}:
      continue
    sampler = animation["samplers"][channel["sampler"]]
    times = _read_accessor(document, buffers, int(sampler["input"]))[:, 0].astype(np.float64)
    values = _read_accessor(document, buffers, int(sampler["output"])).astype(np.float64)
    tracks[(int(node_index), path_name)] = (times, values, str(sampler.get("interpolation", "LINEAR")))
    all_times.extend(times.tolist())
  if not tracks or not all_times:
    raise ValueError("GLB/glTF 动画没有可采样的 TRS 通道")
  duration = max(all_times)
  raw_steps = np.diff(np.unique(np.asarray(all_times, dtype=np.float64)))
  detected_fps = 1.0 / float(np.median(raw_steps[raw_steps > 1e-8])) if np.any(raw_steps > 1e-8) else 30.0
  fps = float(target_fps or 60.0)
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
  node_names = [str(node.get("name", f"joint_{index}")) for index, node in enumerate(nodes)]
  selected_names = [node_names[index] for index in skin_joints]
  positions = np.zeros((len(sample_times), len(skin_joints), 3), dtype=np.float32)
  quaternions = np.zeros((len(sample_times), len(skin_joints), 4), dtype=np.float32)

  base_translation = []
  base_rotation = []
  base_scale = []
  for node in nodes:
    if "matrix" in node:
      matrix = np.asarray(node["matrix"], dtype=np.float64).reshape(4, 4, order="F")
      translation = matrix[:3, 3]
      columns = matrix[:3, :3]
      scale = np.linalg.norm(columns, axis=0)
      if np.any(scale < 1e-12):
        raise ValueError("glTF node matrix contains a zero scale")
      rotation = Rotation.from_matrix(columns / scale[None, :]).as_quat()
      base_translation.append(translation)
      base_rotation.append(rotation)
      base_scale.append(scale)
    else:
      base_translation.append(np.asarray(node.get("translation", [0, 0, 0]), dtype=np.float64))
      base_rotation.append(np.asarray(node.get("rotation", [0, 0, 0, 1]), dtype=np.float64))
      base_scale.append(np.asarray(node.get("scale", [1, 1, 1]), dtype=np.float64))
  node_track_values = {}
  for (node_index, path_name), (times, values, interpolation) in tracks.items():
    if path_name == "rotation" and values.shape[1] != 4:
      raise ValueError("glTF rotation channel must have VEC4 values")
    node_track_values[(node_index, path_name)] = _sample_track(times, values, sample_times, interpolation, path_name)

  up_rotation = Rotation.from_euler("x", 90.0, degrees=True)
  for frame_index in range(len(sample_times)):
    local_translation, local_rotation, local_scale = [], [], []
    for node_index in range(len(nodes)):
      local_translation.append(node_track_values.get((node_index, "translation"), np.broadcast_to(base_translation[node_index], (len(sample_times), 3)))[frame_index])
      local_rotation.append(node_track_values.get((node_index, "rotation"), np.broadcast_to(base_rotation[node_index], (len(sample_times), 4)))[frame_index])
      local_scale.append(node_track_values.get((node_index, "scale"), np.broadcast_to(base_scale[node_index], (len(sample_times), 3)))[frame_index])
    global_position = [None] * len(nodes)
    global_rotation = [None] * len(nodes)
    global_scale = [None] * len(nodes)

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
        global_position[node_index] = global_position[parent] + global_rotation[parent].apply(global_scale[parent] * local_pos)
        global_rotation[node_index] = global_rotation[parent] * local_rot
        global_scale[node_index] = global_scale[parent] * np.asarray(local_scale[node_index])

    for joint_index, node_index in enumerate(skin_joints):
      resolve(node_index)
      positions[frame_index, joint_index] = up_rotation.apply(global_position[node_index])
      q = (up_rotation * global_rotation[node_index]).as_quat()
      quaternions[frame_index, joint_index] = q
  return selected_names, positions, quaternions, fps


def import_motion_to_npz(source: Path, output: Path, *, source_unit: str = "auto", target_fps: float | None = None) -> dict[str, Any]:
  """Native BVH/GLB import: parse, sample, and store a unified Z-up skeleton NPZ."""
  source = source.expanduser().resolve()
  output = output.expanduser().resolve()
  if source.suffix.lower() == ".bvh":
    if source_unit == "auto":
      source_unit, largest = infer_bvh_source_unit(source)
    else:
      largest = None
    names, positions, quaternions, fps = _bvh_to_arrays(source, source_unit)
    unit_info = {"method": "maximum_non_root_offset_length" if largest is not None else "user_selected", "largest_offset": largest, "unit": source_unit}
  elif source.suffix.lower() in {".glb", ".gltf"}:
    names, positions, quaternions, fps = _gltf_to_arrays(source, target_fps)
    unit_info = {"method": "glTF_meters", "unit": "m"}
  else:
    raise ValueError(f"Unsupported source motion format: {source.suffix}")
  if target_fps and source.suffix.lower() == ".bvh" and abs(target_fps - fps) > 1e-6:
    source_times = np.arange(len(positions), dtype=np.float64) / fps
    sample_times = np.arange(0.0, source_times[-1] + 0.5 / target_fps, 1.0 / target_fps)
    positions = np.stack([np.interp(sample_times, source_times, positions[:, i, axis]) for i in range(len(names)) for axis in range(3)], axis=1).reshape(len(sample_times), len(names), 3).astype(np.float32)
    quaternions = np.stack([Slerp(source_times, Rotation.from_quat(quaternions[:, i]))(np.clip(sample_times, source_times[0], source_times[-1])).as_quat() for i in range(len(names))], axis=1).astype(np.float32)
    fps = target_fps
  output.parent.mkdir(parents=True, exist_ok=True)
  np.savez_compressed(output, bone_names=np.asarray(names, dtype="U128"), positions=positions, quaternions=quaternions, framerate=np.asarray(fps), up_axis=np.asarray("Z"), source_format=np.asarray(source.suffix.lower().lstrip(".")), source_unit=np.asarray(unit_info["unit"]), source_path=np.asarray(str(source)))
  return {"output": str(output), "frame_count": int(positions.shape[0]), "fps": float(fps), "unit": unit_info}
