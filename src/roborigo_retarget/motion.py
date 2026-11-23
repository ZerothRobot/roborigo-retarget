# Copyright (c) 2026-2027 zh
"""
内容：
    重定向源动作的发现与校验、CSV 读取、机器人识别和关节配置读取。
    只使用 Python 标准库，不依赖 MuJoCo、mink 或 numpy，便于工作流直接调用。
"""

from __future__ import annotations

import csv
import json
import os
import re
import struct
import zipfile
from pathlib import Path
from typing import Any

IGNORED = {".git", ".venv", "node_modules", "__pycache__", "dist", "build", ".roborigo-workflow"}


def read_joint_specs(workspace: Path) -> list[dict[str, Any]]:
  path = workspace / "roborigo-description/config/joints.yaml"
  text = path.read_text(encoding="utf-8")
  blocks = re.findall(r"^\s*- name:\s*([^#\n]+)(.*?)(?=^\s*- name:|^\s*initial_state:|\Z)", text, re.MULTILINE | re.DOTALL)
  specs = []
  for raw_name, block in blocks:
    lower = re.search(r"^\s*lower:\s*([^#\n]+)", block, re.MULTILINE)
    upper = re.search(r"^\s*upper:\s*([^#\n]+)", block, re.MULTILINE)
    axis = re.search(r"^\s*axis:\s*\[([^]]+)\]", block, re.MULTILINE)
    if not lower or not upper or not axis:
      continue
    specs.append({
      "name": raw_name.strip(),
      "lower": float(lower.group(1).strip()),
      "upper": float(upper.group(1).strip()),
      "axis": [float(value.strip()) for value in axis.group(1).split(",")],
    })
  return specs


def joint_names(workspace: Path) -> list[str]:
  return [spec["name"] for spec in read_joint_specs(workspace)]


def robot_names(workspace: Path) -> list[str]:
  names = {"roborigo", "g1"}
  config_root = workspace / "roborigo-retarget/config/robot"
  if config_root.is_dir():
    names.update(path.stem for path in config_root.glob("*.yaml"))
  keypoint_root = workspace / "roborigo-retarget/output_data/keypoints"
  if keypoint_root.is_dir():
    names.update(path.name for path in keypoint_root.iterdir() if path.is_dir())
  asset_root = workspace / "roborigo-retarget/asset/robot"
  if asset_root.is_dir():
    names.update(path.name.replace("_description", "") for path in asset_root.iterdir() if path.is_dir())
  return sorted((name for name in names if name), key=lambda name: (0 if name == "roborigo" else 1 if name == "g1" else 2, name))


def guess_robot(path: Path, robots: list[str]) -> str:
  parent = path.parent.name
  if parent in robots:
    return parent
  stem = path.stem.lower()
  for robot in sorted(robots, key=len, reverse=True):
    if stem.endswith(f"_{robot.lower()}"):
      return robot
  parts = [part.lower() for part in path.parts]
  for robot in sorted(robots, key=len, reverse=True):
    if robot.lower() in parts:
      return robot
  return "unknown"


def _walk(base: Path):
  if base.is_file():
    yield base
    return
  for root, directories, names in os.walk(base):
    directories[:] = [name for name in directories if name not in IGNORED]
    for name in names:
      yield Path(root) / name


def read_qpos_csv(path: Path) -> list[list[float]]:
  rows = []
  with path.open(newline="", encoding="utf-8-sig") as file:
    for row in csv.reader(file):
      if not row:
        continue
      try:
        rows.append([float(value) for value in row])
      except ValueError as error:
        raise ValueError(f"CSV 包含非数值单元格：{path}") from error
  return rows

def _npy_shape(payload: bytes) -> tuple[int, ...] | None:
  if len(payload) < 10 or payload[:6] != b"\x93NUMPY":
    return None
  major = payload[6]
  length_size = 2 if major == 1 else 4
  try:
    length = int.from_bytes(payload[8:8 + length_size], "little")
    header = payload[8 + length_size:8 + length_size + length].decode("latin1")
    match = re.search(r"'shape'\s*:\s*\(([^)]*)\)", header)
    if not match:
      return None
    return tuple(int(value.strip()) for value in match.group(1).split(",") if value.strip())
  except (ValueError, UnicodeDecodeError):
    return None


def validate_source(path: Path, source_type: str, workspace: Path | None = None) -> dict[str, Any]:
  """校验重定向源文件，返回 ok / reason / frame_count，不启动任务。"""
  path = path.resolve()
  result: dict[str, Any] = {"ok": False, "source_type": source_type, "path": str(path), "reason": "", "frame_count": None}
  if not path.is_file():
    result["reason"] = f"源文件不存在：{path}"
    return result
  if source_type == "robot":
    if path.suffix.lower() != ".csv":
      result["reason"] = "源机器人路线需要 .csv 动作文件"
      return result
    try:
      with path.open(newline="", encoding="utf-8-sig") as file:
        row = next(csv.reader(file), None)
      if not row:
        result["reason"] = "CSV 为空"
        return result
      [float(value) for value in row]
    except (OSError, ValueError, StopIteration):
      result["reason"] = "CSV 首行不是数值列，可能不是机器人动作文件"
      return result
    if len(row) < 8:
      result["reason"] = f"CSV 只有 {len(row)} 列，至少需要 7 根位姿 + 1 关节"
      return result
    with path.open(encoding="utf-8-sig") as file:
      frames = sum(1 for _ in file)
    try:
      joint_count = len(read_joint_specs(workspace)) if workspace is not None else 21
    except OSError:
      joint_count = 21
    result.update({"ok": True, "reason": "源机器人 CSV 可读取", "frame_count": frames, "columns": len(row), "previewable": len(row) == 7 + joint_count})
    return result
  if source_type == "bvh":
    if path.suffix.lower() != ".bvh":
      result["reason"] = "BVH 动作需要 .bvh 文件"
      return result
    try:
      with path.open("r", encoding="utf-8-sig", errors="replace") as file:
        header = file.read(2_000_000)
      frames = re.search(r"(?im)^\s*Frames:\s*(\d+)", header)
      frame_time = re.search(r"(?im)^\s*Frame Time:\s*([0-9.eE+-]+)", header)
      if "HIERARCHY" not in header or "MOTION" not in header or not frames or not frame_time:
        raise ValueError("缺少 HIERARCHY、MOTION、Frames 或 Frame Time 字段")
      frame_count = int(frames.group(1))
      timestep = float(frame_time.group(1))
      if frame_count <= 0 or timestep <= 0:
        raise ValueError("帧数和帧间隔必须大于零")
      result.update({"ok": True, "reason": "BVH 层级与动作头可读取", "frame_count": frame_count, "fps": 1.0 / timestep})
    except (OSError, ValueError) as error:
      result["reason"] = f"BVH 格式无效：{error}"
    return result
  if source_type == "glb":
    if path.suffix.lower() not in {".glb", ".gltf"}:
      result["reason"] = "GLB / glTF 动作需要 .glb 或 .gltf 文件"
      return result
    try:
      if path.suffix.lower() == ".gltf":
        document = json.loads(path.read_text(encoding="utf-8"))
      else:
        with path.open("rb") as file:
          header = file.read(12)
          if len(header) != 12:
            raise ValueError("GLB 文件头不完整")
          magic, version, total_length = struct.unpack("<4sII", header)
          if magic != b"glTF" or version != 2 or total_length != path.stat().st_size:
            raise ValueError("GLB 文件头无效或版本不是 2")
          chunk_header = file.read(8)
          if len(chunk_header) != 8:
            raise ValueError("GLB 缺少 JSON 数据块")
          chunk_length, chunk_type = struct.unpack("<II", chunk_header)
          if chunk_type != 0x4E4F534A or chunk_length > total_length - 20:
            raise ValueError("GLB JSON 数据块无效")
          document = json.loads(file.read(chunk_length).decode("utf-8"))
      animations = document.get("animations", [])
      skins = document.get("skins", [])
      if not animations:
        raise ValueError("文件没有动画片段")
      if not skins or not any(skin.get("joints") for skin in skins):
        raise ValueError("文件没有可用的骨架关节")
      result.update({"ok": True, "reason": "带骨架动画的 glTF 可读取", "animation_count": len(animations), "frame_count": None})
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError, struct.error) as error:
      result["reason"] = f"GLB / glTF 格式无效：{error}"
    return result
  if source_type != "smplx":
    result["reason"] = f"未知源类型：{source_type}"
    return result
  if path.suffix.lower() != ".npz":
    result["reason"] = "SMPL 系或统一骨架动作需要 .npz 文件"
    return result
  if workspace is not None and path.is_relative_to((workspace / "roborigo-retarget/asset/smplx").resolve()):
    result["reason"] = "这是 SMPL 系人体模型文件，不是动作序列；请选择动作 NPZ"
    return result
  try:
    with zipfile.ZipFile(path) as archive:
      names = set(archive.namelist())
      if {"shapedirs.npy", "posedirs.npy", "v_template.npy"} <= names:
        result["reason"] = "这是 SMPL 系人体模型文件，不是动作序列；请选择人体动作 NPZ"
        return result
      unified_fields = {"bone_names.npy", "positions.npy", "quaternions.npy", "framerate.npy", "up_axis.npy"}
      if unified_fields <= names:
        positions_shape = _npy_shape(archive.read("positions.npy"))
        quaternions_shape = _npy_shape(archive.read("quaternions.npy"))
        if not positions_shape or len(positions_shape) != 3 or positions_shape[-1] != 3:
          result["reason"] = "统一骨架 NPZ 的 positions 维度无效"
          return result
        if quaternions_shape != (*positions_shape[:2], 4):
          result["reason"] = "统一骨架 NPZ 的 quaternions 维度无效"
          return result
        result.update({"ok": True, "reason": "统一骨架动作 NPZ 可读取", "frame_count": positions_shape[0]})
        return result
      missing = [name for name in ("trans.npy", "root_orient.npy", "pose_body.npy") if name not in names]
      if missing:
        result["reason"] = f"NPZ 缺少 SMPL 系动作字段或统一骨架字段：{', '.join(missing)}"
        return result
      shape = _npy_shape(archive.read("trans.npy"))
      result.update({"ok": True, "reason": "SMPL 系动作 NPZ 可读取", "frame_count": shape[0] if shape else None})
      return result
  except (OSError, zipfile.BadZipFile) as error:
    result["reason"] = f"无法读取 NPZ：{error}"
    return result


def discover_sources(workspace: Path, value: str | None = None) -> dict[str, Any]:
  """列出可作为重定向源的动作文件，供工作台批量队列使用。"""
  workspace = workspace.resolve()
  if value:
    base = Path(value).expanduser()
    base = (workspace / base).resolve() if not base.is_absolute() else base.resolve()
  else:
    base = workspace / "roborigo-retarget/dataset"
  if not base.exists():
    raise ValueError(f"源目录不存在：{base}")
  files = []
  for path in _walk(base):
    suffix = path.suffix.lower()
    if not path.is_file() or suffix not in {".csv", ".npz", ".bvh", ".glb", ".gltf"}:
      continue
    source_type = {".csv": "robot", ".npz": "smplx", ".bvh": "bvh", ".glb": "glb", ".gltf": "glb"}[suffix]
    files.append({
      "name": path.name,
      "path": str(path.relative_to(workspace)) if path.is_relative_to(workspace) else str(path),
      "absolute_path": str(path),
      "source_type": source_type,
      "size": path.stat().st_size,
      "modified": path.stat().st_mtime,
    })
  files.sort(key=lambda item: (item["path"]))
  return {"root": str(base), "files": files, "counts": {
    "total": len(files),
    "csv": sum(1 for item in files if item["source_type"] == "robot"),
    "npz": sum(1 for item in files if item["source_type"] == "smplx"),
    "bvh": sum(1 for item in files if item["source_type"] == "bvh"),
    "glb": sum(1 for item in files if item["source_type"] == "glb"),
  }}
