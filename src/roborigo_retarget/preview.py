# Copyright (c) 2026-2027 zh
"""
内容：
    把重定向后的 CSV 转换为 Web 三维回放 payload。
    payload 包含关节顺序、帧数据、限位、NaN/越限帧和定量指标，供工作流渲染。
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
from pathlib import Path
from typing import Any

from .motion import guess_robot, joint_names, read_joint_specs, read_qpos_csv, robot_names


def _load_metrics(path: Path | None, robot: str) -> dict[str, Any] | None:
  if path is None or not path.is_file():
    return None
  try:
    data = json.loads(path.read_text(encoding="utf-8"))
  except (OSError, json.JSONDecodeError):
    return None
  if isinstance(data, list):
    for item in data:
      if isinstance(item, dict) and item.get("robot") == robot:
        return item
    return data[0] if data and isinstance(data[0], dict) else None
  return data if isinstance(data, dict) else None


def _load_source(path: Path | None, frames: list[dict[str, Any]], total: int) -> dict[str, Any] | None:
  if path is None or not path.is_file():
    return None
  try:
    import numpy as np
    with path.open("rb") as file:
      data = pickle.load(file)
    names = [str(name) for name in data.get("keypoint_names", [])]
    positions = np.asarray(data.get("positions"), dtype=float)
    if not names or positions.ndim != 3 or positions.shape[1] != len(names):
      return None
    source_frames = positions.shape[0]
    if source_frames == 0:
      return None
    hips = names.index("hips_mean") if "hips_mean" in names else 0
    first = frames[0]["root_pos"]
    offset_x = float(first[0]) - float(positions[0, hips, 0])
    offset_y = float(first[1]) - float(positions[0, hips, 1])
    offset_z = -float(positions[0, :, 2].min()) + 0.02
    sampled = []
    for frame in frames:
      index = round(frame["index"] / max(1, total - 1) * (source_frames - 1))
      points = positions[index].copy()
      points[:, 0] += offset_x
      points[:, 1] += offset_y
      points[:, 2] += offset_z
      sampled.append({"index": frame["index"], "positions": [[round(float(value), 5) for value in point] for point in points]})
    contacts = data.get("contact_states")
    contact_frames = []
    if contacts is not None:
      contact_array = np.asarray(contacts)
      if contact_array.ndim == 2 and contact_array.shape[0] == source_frames:
        for frame in frames:
          index = round(frame["index"] / max(1, total - 1) * (source_frames - 1))
          contact_frames.append([bool(value) for value in contact_array[index].tolist()])
    return {
      "keypoints": str(path),
      "names": names,
      "contact_names": [str(name) for name in data.get("contact_names", [])],
      "contact_states": contact_frames,
      "frames": sampled,
    }
  except (OSError, ValueError, pickle.UnpicklingError, ImportError):
    return None


def build_source_preview_payload(
  workspace: Path,
  keypoints_path: Path,
  *,
  robot: str | None = None,
  fps: float | None = None,
  max_frames: int = 240,
) -> dict[str, Any]:
  """为关键点生成与机器人 IK 之间的任务阶段创建同步源骨架预览。"""
  import numpy as np

  workspace = workspace.resolve()
  keypoints_path = keypoints_path.resolve()
  if not keypoints_path.is_file():
    raise ValueError(f"关键点文件不存在：{keypoints_path}")
  with keypoints_path.open("rb") as file:
    data = pickle.load(file)
  names = [str(name) for name in data.get("keypoint_names", [])]
  positions = np.asarray(data.get("positions"), dtype=np.float32)
  if not names or positions.ndim != 3 or positions.shape[1:] != (len(names), 3):
    raise ValueError("关键点文件缺少有效的名称或位置数据")
  total = positions.shape[0]
  preview_fps = float(fps or data.get("fps") or 30.0)
  if total <= 0:
    raise ValueError("关键点文件没有动作帧")
  limit = max(1, int(max_frames))
  step = max(1, math.ceil(total / limit))
  indices = list(range(0, total, step))
  if indices[-1] != total - 1:
    indices.append(total - 1)
  if len(indices) > limit:
    indices = indices[:limit - 1] + [total - 1]

  root_index = names.index("hips_mean") if "hips_mean" in names else 0
  root = np.array([0.0, 0.0, 0.38], dtype=np.float32)
  offset = np.array([
    root[0] - positions[0, root_index, 0],
    root[1] - positions[0, root_index, 1],
    -float(positions[0, :, 2].min()) + 0.02,
  ], dtype=np.float32)
  source_frames = []
  frames = []
  for output_index, source_index in enumerate(indices):
    points = positions[source_index] + offset
    source_frames.append({
      "index": output_index,
      "positions": [[round(float(value), 5) for value in point] for point in points],
    })
    frames.append({
      "index": source_index,
      "root_pos": [round(float(value), 5) for value in root],
      "root_quat": [0.0, 0.0, 0.0, 1.0],
      "joints": [0.0] * len(joint_names(workspace)),
    })

  detected = robot or "roborigo"
  contacts = data.get("contact_states")
  contact_frames = []
  if contacts is not None:
    contact_array = np.asarray(contacts)
    if contact_array.ndim == 2 and contact_array.shape[0] == total:
      contact_frames = [[bool(value) for value in contact_array[index].tolist()] for index in indices]
  return {
    "schema_version": "1.1",
    "kind": "roborigo_human_source_preview",
    "motion": str(keypoints_path),
    "robot": detected,
    "fps": preview_fps,
    "joint_names": joint_names(workspace),
    "joint_limits": {spec["name"]: {"lower": spec["lower"], "upper": spec["upper"]} for spec in read_joint_specs(workspace)},
    "frame_count": total,
    "sampled_count": len(frames),
    "sample_step": step,
    "duration_seconds": total / preview_fps if preview_fps else None,
    "frames": frames,
    "issues": {"nan_frames": [], "nan_frame_count": 0, "limit_violations": [], "limit_violation_count": 0, "issue_frames": []},
    "metrics": None,
    "source": {
      "keypoints": str(keypoints_path),
      "names": names,
      "contact_names": [str(name) for name in data.get("contact_names", [])],
      "contact_states": contact_frames,
      "frames": source_frames,
    },
  }


def build_payload(
  workspace: Path,
  motion_path: Path,
  *,
  robot: str | None = None,
  fps: float = 30.0,
  max_frames: int = 1200,
  metrics_path: Path | None = None,
  keypoints_path: Path | None = None,
) -> dict[str, Any]:
  workspace = workspace.resolve()
  motion_path = motion_path.resolve()
  specs = read_joint_specs(workspace)
  names = [spec["name"] for spec in specs]
  rows = read_qpos_csv(motion_path)
  if not rows:
    raise ValueError("重定向 CSV 为空")
  width = len(rows[0])
  if width != 7 + len(names):
    raise ValueError(f"重定向 CSV 列数 {width} != 7 根位姿 + {len(names)} 关节")
  if any(len(row) != width for row in rows):
    raise ValueError("重定向 CSV 各行列数不一致")

  detected = robot or guess_robot(motion_path, robot_names(workspace))
  total = len(rows)
  if max_frames and int(max_frames) > 0:
    limit = max(1, int(max_frames))
    step = max(1, math.ceil(total / limit))
    indices = list(range(0, total, step))
    if indices[-1] != total - 1:
      indices.append(total - 1)
    if len(indices) > limit:
      indices = indices[: limit - 1] + [total - 1]
  else:
    step = 1
    indices = list(range(total))

  nan_frames = []
  violations = []
  issue_frames = set()
  for index, row in enumerate(rows):
    if not all(math.isfinite(value) for value in row):
      nan_frames.append(index)
      issue_frames.add(index)
    joints = row[7:]
    for position, spec in enumerate(specs):
      value = joints[position]
      if not math.isfinite(value):
        continue
      if value < spec["lower"] - 1e-6 or value > spec["upper"] + 1e-6:
        violations.append({"index": index, "joint": spec["name"], "value": value, "lower": spec["lower"], "upper": spec["upper"]})
        issue_frames.add(index)

  frames = []
  for index in indices:
    row = rows[index]
    frames.append({
      "index": index,
      "root_pos": [round(value, 5) for value in row[:3]],
      "root_quat": [round(value, 5) for value in row[3:7]],
      "joints": [round(value, 5) for value in row[7:]],
    })

  return {
    "schema_version": "1.1",
    "kind": "roborigo_retarget_preview",
    "motion": str(motion_path),
    "robot": detected,
    "fps": float(fps),
    "joint_names": names,
    "joint_limits": {spec["name"]: {"lower": spec["lower"], "upper": spec["upper"]} for spec in specs},
    "frame_count": total,
    "sampled_count": len(frames),
    "sample_step": step,
    "duration_seconds": total / float(fps) if fps else None,
    "frames": frames,
    "issues": {
      "nan_frames": nan_frames[:1000],
      "nan_frame_count": len(nan_frames),
      "limit_violations": violations[:500],
      "limit_violation_count": len(violations),
      "issue_frames": sorted(issue_frames)[:1000],
    },
    "metrics": _load_metrics(metrics_path, detected),
    "source": _load_source(keypoints_path, frames, total),
  }


def main() -> int:
  parser = argparse.ArgumentParser(description="Build a web playback payload for a retargeted CSV.")
  parser.add_argument("--workspace", type=Path, required=True)
  parser.add_argument("--motion", type=Path, default=None)
  parser.add_argument("--source-only", action="store_true")
  parser.add_argument("--robot", default=None)
  parser.add_argument("--fps", type=float, default=None)
  parser.add_argument("--max-frames", type=int, default=0, help="0 表示输出全部帧；正数表示最多采样帧数")
  parser.add_argument("--metrics", type=Path, default=None)
  parser.add_argument("--keypoints", type=Path, default=None)
  parser.add_argument("--output", type=Path, default=None)
  args = parser.parse_args()
  if args.source_only:
    if args.keypoints is None:
      parser.error("--source-only 需要 --keypoints")
    payload = build_source_preview_payload(args.workspace, args.keypoints, robot=args.robot, fps=args.fps, max_frames=args.max_frames)
  else:
    if args.motion is None:
      parser.error("普通回放需要 --motion")
    payload = build_payload(args.workspace, args.motion, robot=args.robot, fps=args.fps, max_frames=args.max_frames, metrics_path=args.metrics, keypoints_path=args.keypoints)
  text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
  if args.output:
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(text, encoding="utf-8")
    print(f"PAYLOAD_PATH={args.output}")
  else:
    print(text)
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
