# Copyright (c) 2026-2027 zh
"""
内容：
    对照 BVH 源骨架与 RoboRigo CSV，统计关节跳变、根朝向差和源手臂姿态变化。
    输出按关节跳变幅度排序的 JSON 诊断报告。

用法：
    python scripts/analyze_retarget_jumps.py \
      --source tests/fixtures/source_motions/LAFAN/dance1_subject2.bvh \
      --motion output_data/robot_motion/copied_lafan_dance1_subject2_20261021_roborigo.csv \
      --report output_data/retarget_diagnostics/copied_lafan_dance1_subject2_20261021/report.json \
      --output output_data/retarget_diagnostics/copied_lafan_dance1_subject2_20261021/jump_analysis.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from roborigo_retarget.importers import _bvh_to_arrays, _gltf_to_arrays, infer_bvh_source_unit

ARM_BONES = ("LeftShoulder", "LeftArm", "LeftForeArm", "RightShoulder", "RightArm", "RightForeArm")


def analyze_root_heading(
  source_index: dict[str, int],
  source_positions: np.ndarray,
  root_quaternions_xyzw: np.ndarray,
) -> dict[str, float | int]:
  """比较源躯干正面与机器人根节点 +X 方向的逐帧夹角。"""
  left_name = next((name for name in ("LeftShoulder", "left_shoulder", "LeftClavicle") if name in source_index), None)
  right_name = next((name for name in ("RightShoulder", "right_shoulder", "RightClavicle") if name in source_index), None)
  hips_name = next((name for name in ("Hips", "hips", "hips_mean", "Pelvis") if name in source_index), None)
  if left_name is None or right_name is None or hips_name is None:
    return {"frame_count": 0, "median_deg": 0.0, "p95_deg": 0.0, "max_deg": 0.0, "frames_over_90_deg": 0}

  left = source_positions[:, source_index[left_name]]
  right = source_positions[:, source_index[right_name]]
  hips = source_positions[:, source_index[hips_name]]
  up = 0.5 * (left + right) - hips
  lateral = right - left
  up_norm = np.linalg.norm(up, axis=1)
  lateral_norm = np.linalg.norm(lateral, axis=1)
  valid = (up_norm > 1e-8) & (lateral_norm > 1e-8)
  source_forward = np.cross(up[valid] / up_norm[valid, None], lateral[valid] / lateral_norm[valid, None])
  forward_norm = np.linalg.norm(source_forward, axis=1)
  valid_indices = np.flatnonzero(valid)[forward_norm > 1e-8]
  source_forward = source_forward[forward_norm > 1e-8] / forward_norm[forward_norm > 1e-8, None]
  robot_forward = Rotation.from_quat(root_quaternions_xyzw[valid_indices]).apply(
    np.tile(np.array([1.0, 0.0, 0.0]), (len(valid_indices), 1))
  )
  angles = np.degrees(np.arccos(np.clip(np.sum(source_forward * robot_forward, axis=1), -1.0, 1.0)))
  if not angles.size:
    return {"frame_count": 0, "median_deg": 0.0, "p95_deg": 0.0, "max_deg": 0.0, "frames_over_90_deg": 0}
  return {
    "frame_count": int(angles.size),
    "median_deg": float(np.median(angles)),
    "p95_deg": float(np.percentile(angles, 95)),
    "max_deg": float(np.max(angles)),
    "frames_over_90_deg": int(np.count_nonzero(angles > 90.0)),
  }


def analyze_root_rotation_steps(root_quaternions_xyzw: np.ndarray) -> dict[str, float | int]:
  """统计根姿态相邻帧旋转，识别根节点自身的方向跳变。"""
  if root_quaternions_xyzw.shape[0] < 2:
    return {"transition_count": 0, "max_deg": 0.0, "p99_deg": 0.0, "steps_over_90_deg": 0}
  rotations = Rotation.from_quat(root_quaternions_xyzw)
  changes = np.degrees((rotations[1:] * rotations[:-1].inv()).magnitude())
  return {
    "transition_count": int(changes.size),
    "max_deg": float(np.max(changes)),
    "p99_deg": float(np.percentile(changes, 99)),
    "steps_over_90_deg": int(np.count_nonzero(changes > 90.0)),
  }


def load_virtual_frames(config_path: Path | None) -> dict[str, dict[str, object]]:
  """读取机器人配置中的 virtual_frames；缺失时返回空映射。"""
  if config_path is None or not config_path.is_file():
    return {}
  import yaml

  config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
  frames = config.get("virtual_frames") or {}
  return frames if isinstance(frames, dict) else {}


def resolve_tip_position(
  model: mujoco.MjModel,
  data: mujoco.MjData,
  side: str,
  tip_body: int,
  virtual_frames: dict[str, dict[str, object]],
) -> np.ndarray | None:
  """优先取真实 body；否则按 virtual_frames 的父 body + 局部偏移解析。"""
  if tip_body >= 0:
    return data.xpos[tip_body]
  spec = virtual_frames.get(f"{side}_forearm_tip")
  if isinstance(spec, dict) and "parent" in spec and "pos" in spec:
    parent_name, local = str(spec["parent"]), np.asarray(spec["pos"], dtype=np.float64)
  elif isinstance(spec, (tuple, list)) and len(spec) == 2:
    parent_name, local = str(spec[0]), np.asarray(spec[1], dtype=np.float64)
  else:
    return None
  parent_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, parent_name)
  if parent_id < 0:
    return None
  return data.xpos[parent_id] + data.xmat[parent_id].reshape(3, 3) @ local


def analyze_arm_limit_reachability(
  source_names: list[str],
  source_positions: np.ndarray,
  robot_motion: np.ndarray,
  model: mujoco.MjModel,
  virtual_frames: dict[str, dict[str, object]] | None = None,
) -> dict[str, dict[str, float | int]]:
  """Compare source elbow bend with the target model's geometric range and limit use."""
  virtual_frames = virtual_frames or {}
  source_index = {name: index for index, name in enumerate(source_names)}
  summaries = {}
  for side, label in (("left", "Left"), ("right", "Right")):
    source_bones = [
      next((name for name in (f"{label}Arm", f"{side}_arm") if name in source_index), None),
      next((name for name in (f"{label}ForeArm", f"{side}_fore_arm") if name in source_index), None),
      next((name for name in (f"{label}Hand", f"{side}_hand") if name in source_index), None),
    ]
    if any(name is None for name in source_bones):
      continue
    shoulder_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{side}_arm_roll_link")
    elbow_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{side}_elbow_pitch_link")
    tip_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{side}_forearm_tip")
    joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{side}_elbow_pitch_joint")
    if min(shoulder_body, elbow_body, joint_id) < 0:
      continue
    if tip_body < 0 and f"{side}_forearm_tip" not in virtual_frames:
      continue

    first, second, third = (source_positions[:, source_index[name]] for name in source_bones)
    upper = second - first
    forearm = third - second
    upper_norm = np.linalg.norm(upper, axis=1)
    forearm_norm = np.linalg.norm(forearm, axis=1)
    valid = (upper_norm > 1e-8) & (forearm_norm > 1e-8)
    cosine = np.sum(upper[valid] * forearm[valid], axis=1) / (upper_norm[valid] * forearm_norm[valid])
    source_angles = np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))

    data = mujoco.MjData(model)
    qpos_address = int(model.jnt_qposadr[joint_id])
    joint_range = model.jnt_range[joint_id]
    target_angles = []
    for joint_position in np.linspace(joint_range[0], joint_range[1], 101):
      data.qpos[:] = model.qpos0
      data.qpos[qpos_address] = joint_position
      mujoco.mj_forward(model, data)
      target_upper = data.xpos[elbow_body] - data.xpos[shoulder_body]
      tip_position = resolve_tip_position(model, data, side, tip_body, virtual_frames)
      if tip_position is None:
        target_angles = []
        break
      target_forearm = tip_position - data.xpos[elbow_body]
      target_cosine = np.dot(target_upper, target_forearm) / (
        np.linalg.norm(target_upper) * np.linalg.norm(target_forearm)
      )
      target_angles.append(float(np.degrees(np.arccos(np.clip(target_cosine, -1.0, 1.0)))))
    if not target_angles:
      continue

    joint_values_deg = np.degrees(robot_motion[:, qpos_address])
    lower_deg, upper_deg = np.degrees(joint_range)
    summaries[side] = {
      "source_included_angle_p50_deg": float(np.percentile(source_angles, 50)),
      "source_included_angle_p95_deg": float(np.percentile(source_angles, 95)),
      "source_included_angle_max_deg": float(np.max(source_angles)),
      "target_reachable_included_angle_min_deg": float(np.min(target_angles)),
      "target_reachable_included_angle_max_deg": float(np.max(target_angles)),
      "source_frames_above_target_range": int(np.count_nonzero(source_angles > max(target_angles) + 1e-3)),
      "joint_limit_min_deg": float(lower_deg),
      "joint_limit_max_deg": float(upper_deg),
      "joint_frames_within_2deg_of_min": int(np.count_nonzero(joint_values_deg <= lower_deg + 2.0)),
      "joint_frames_within_2deg_of_max": int(np.count_nonzero(joint_values_deg >= upper_deg - 2.0)),
    }
  return summaries


def main() -> int:
  parser = argparse.ArgumentParser(description="Analyze frame-to-frame BVH and robot joint changes.")
  parser.add_argument("--source", type=Path, required=True)
  parser.add_argument("--motion", type=Path, required=True)
  parser.add_argument("--output", type=Path, required=True)
  parser.add_argument("--report", type=Path, default=None, help="重定向 report.json；用于对齐源动作航向")
  parser.add_argument("--source-unit", choices=("auto", "m", "cm", "mm"), default="auto")
  parser.add_argument("--threshold-deg", type=float, default=45.0)
  args = parser.parse_args()

  if args.source.suffix.lower() == ".bvh":
    unit = args.source_unit
    if unit == "auto":
      unit, _ = infer_bvh_source_unit(args.source)
    source_names, source_positions, source_quaternions, source_fps = _bvh_to_arrays(args.source, unit)
  elif args.source.suffix.lower() in {".glb", ".gltf"}:
    source_names, source_positions, source_quaternions, source_fps = _gltf_to_arrays(args.source, None)
  else:
    raise ValueError("源动作仅支持 BVH、GLB 与 glTF")
  source_index = {name: index for index, name in enumerate(source_names)}
  robot_motion = np.loadtxt(args.motion, delimiter=",", dtype=np.float64)
  if robot_motion.ndim != 2 or robot_motion.shape[1] < 8:
    raise ValueError("机器人动作 CSV 必须包含 7 列根位姿和至少 1 个关节")
  if len(robot_motion) != len(source_positions):
    raise ValueError(f"源动作帧数 {len(source_positions)} 与目标动作帧数 {len(robot_motion)} 不一致")
  heading_yaw_deg = 0.0
  task_report: dict = {}
  if args.report is not None:
    task_report = json.loads(args.report.read_text(encoding="utf-8"))
    heading_alignment = task_report.get("heading_alignment")
    if isinstance(heading_alignment, dict):
      heading_yaw_deg = float(heading_alignment.get("yaw_alignment_deg", 0.0))
      source_positions = Rotation.from_euler("z", heading_yaw_deg, degrees=True).apply(
        source_positions.reshape(-1, 3)
      ).reshape(source_positions.shape)

  target_config_path = Path(task_report.get("target_config", ROOT / "config/robot/roborigo.yaml"))
  virtual_frames = load_virtual_frames(target_config_path)

  model = mujoco.MjModel.from_xml_path(str(ROOT / "asset/robot/roborigo/mjcf/roborigo.xml"))
  joint_names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, index) for index in range(1, model.njnt)]
  joint_values = robot_motion[:, 7:]
  if len(joint_names) != joint_values.shape[1]:
    raise ValueError(f"目标模型关节数 {len(joint_names)} 与 CSV 关节列数 {joint_values.shape[1]} 不一致")
  joint_delta = np.abs(np.diff(joint_values, axis=0))

  source_delta = {}
  for bone_name in ARM_BONES:
    if bone_name not in source_index:
      continue
    index = source_index[bone_name]
    rotations = Rotation.from_quat(source_quaternions[:, index])
    angular = np.degrees((rotations[1:] * rotations[:-1].inv()).magnitude())
    linear = np.linalg.norm(np.diff(source_positions[:, index], axis=0), axis=1)
    source_delta[bone_name] = {"angular_deg": angular, "linear_m": linear}

  events = []
  for transition, joint_index in np.argwhere(joint_delta >= args.threshold_deg * np.pi / 180.0):
    source_snapshot = {}
    for bone_name, changes in source_delta.items():
      source_snapshot[bone_name] = {
        "angular_deg": round(float(changes["angular_deg"][transition]), 3),
        "linear_m": round(float(changes["linear_m"][transition]), 5),
      }
    events.append({
      "frame_from": int(transition),
      "frame_to": int(transition + 1),
      "time_seconds": round(float((transition + 1) / source_fps), 4),
      "joint": joint_names[int(joint_index)],
      "delta_deg": round(float(np.degrees(joint_delta[transition, joint_index])), 3),
      "source_arm_changes": source_snapshot,
    })
  events.sort(key=lambda item: item["delta_deg"], reverse=True)

  joint_summary = []
  for index, name in enumerate(joint_names):
    transition = int(np.argmax(joint_delta[:, index]))
    joint_summary.append({
      "joint": name,
      "max_delta_deg": round(float(np.degrees(joint_delta[transition, index])), 3),
      "frame_from": transition,
      "frame_to": transition + 1,
      "threshold_event_count": int(np.count_nonzero(joint_delta[:, index] >= args.threshold_deg * np.pi / 180.0)),
    })
  source_summary = {}
  for bone_name, changes in source_delta.items():
    source_summary[bone_name] = {
      "max_angular_delta_deg": round(float(np.max(changes["angular_deg"])), 3),
      "p99_angular_delta_deg": round(float(np.percentile(changes["angular_deg"], 99)), 3),
      "max_linear_delta_m": round(float(np.max(changes["linear_m"])), 5),
    }
  report = {
    "source": str(args.source.resolve()),
    "motion": str(args.motion.resolve()),
    "frame_count": int(len(source_positions)),
    "fps": float(source_fps),
    "heading_alignment_yaw_deg": float(heading_yaw_deg),
    "root_heading_alignment": analyze_root_heading(source_index, source_positions, robot_motion[:, 3:7]),
    "root_rotation_step": analyze_root_rotation_steps(robot_motion[:, 3:7]),
    "arm_limit_reachability": analyze_arm_limit_reachability(
      source_names, source_positions, robot_motion, model, virtual_frames
    ),
    "threshold_deg": float(args.threshold_deg),
    "joint_summary": joint_summary,
    "source_arm_summary": source_summary,
    "events": events[:500],
    "event_count": len(events),
  }
  args.output.parent.mkdir(parents=True, exist_ok=True)
  args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
  print(f"Analyzed {len(source_positions)} frames; found {len(events)} joint events over {args.threshold_deg:.1f} degrees.")
  print(f"Report: {args.output}")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
