# Copyright (c) 2026-2027 zh
"""
内容：
    同步录制 BVH 原始骨架与 RoboRigo 重定向动作，用于检查源动作和目标关节跳变。
    左侧显示按 BVH 层级绘制的原始人体骨架，右侧显示 MuJoCo RoboRigo 模型。

用法：
    MUJOCO_GL=egl python scripts/record_retarget_diagnostic.py \
      --source tests/fixtures/source_motions/LAFAN/dance1_subject2.bvh \
      --motion output_data/robot_motion/copied_lafan_dance1_subject2_20261021_roborigo.csv \
      --report output_data/retarget_diagnostics/copied_lafan_dance1_subject2_20261021/report.json \
      --output output_data/retarget_diagnostics/copied_lafan_dance1_subject2_20261021/diagnostic.mp4
"""

from __future__ import annotations

import argparse
import csv
import json
import pickle
import sys
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from roborigo_retarget.importers import (
  _bvh_to_arrays,
  _gltf_to_arrays,
  _parse_bvh,
  _read_gltf,
  infer_bvh_source_unit,
)


def load_robot_motion(path: Path) -> np.ndarray:
  motion = np.loadtxt(path, delimiter=",", dtype=np.float64)
  if motion.ndim != 2 or motion.shape[1] != 28:
    raise ValueError(f"目标动作列数必须是 28，实际为 {motion.shape}")
  return motion


def load_source_motion(path: Path, unit: str) -> tuple[list[str], np.ndarray, list[int], float]:
  if path.suffix.lower() == ".bvh":
    if unit == "auto":
      unit, _ = infer_bvh_source_unit(path)
    nodes, _, fps = _parse_bvh(path, unit)
    names, positions, _, parsed_fps = _bvh_to_arrays(path, unit)
    if abs(parsed_fps - fps) > 1e-8:
      raise ValueError("BVH 帧率在解析结果中不一致")
    return names, positions, [node.parent for node in nodes], fps
  if path.suffix.lower() in {".glb", ".gltf"}:
    names, positions, _, fps = _gltf_to_arrays(path, None)
    document, _ = _read_gltf(path)
    joints = list(map(int, document["skins"][0]["joints"]))
    node_to_joint = {node_index: joint_index for joint_index, node_index in enumerate(joints)}
    node_parents = [-1] * len(document["nodes"])
    for parent_index, node in enumerate(document["nodes"]):
      for child_index in node.get("children", []):
        node_parents[child_index] = parent_index
    parents = []
    for node_index in joints:
      parent = node_parents[node_index]
      while parent >= 0 and parent not in node_to_joint:
        parent = node_parents[parent]
      parents.append(node_to_joint.get(parent, -1))
    return names, positions, parents, fps
  raise ValueError("源动作仅支持 BVH、GLB 与 glTF")


def infer_source_heading_yaw(names: list[str], positions: np.ndarray) -> float:
  normalized = {"".join(character for character in name.lower() if character.isalnum()): index for index, name in enumerate(names)}
  left_index = next((normalized[name] for name in ("leftshoulder", "leftclavicle") if name in normalized), None)
  right_index = next((normalized[name] for name in ("rightshoulder", "rightclavicle") if name in normalized), None)
  if left_index is None or right_index is None:
    return 0.0
  source_lateral = positions[0, right_index, :2] - positions[0, left_index, :2]
  if np.linalg.norm(source_lateral) < 1e-8:
    return 0.0
  source_lateral /= np.linalg.norm(source_lateral)
  target_lateral = np.array([0.0, -1.0])
  signed_sine = source_lateral[0] * target_lateral[1] - source_lateral[1] * target_lateral[0]
  return float(np.degrees(np.arctan2(signed_sine, np.dot(source_lateral, target_lateral))))


def make_source_panel(
  positions: np.ndarray,
  parents: list[int],
  names: list[str],
  frame: int,
  width: int,
  height: int,
  fps: float,
  heading_yaw_deg: float,
  view_yaw_deg: float = 0.0,
  contact_text: str = "",
) -> Image.Image:
  image = Image.new("RGB", (width, height), (24, 34, 48))
  draw = ImageDraw.Draw(image)
  current = positions[frame].astype(np.float64)
  root = current[0]
  relative = current - root
  # 默认正视图只投影 Y-Z；view_yaw 把 X 深度混入横轴，便于观察前后方向。
  angle = np.radians(view_yaw_deg)
  projected_y = -np.sin(angle) * relative[:, 0] + np.cos(angle) * relative[:, 1]
  extent_y = max(float(np.ptp(projected_y)), 0.7)
  extent_z = max(float(np.ptp(relative[:, 2])), 1.5)
  scale = min((width - 100) / extent_y, (height - 170) / extent_z)
  center_x = width * 0.5
  floor_z = height - 72
  source_floor_z = float(relative[:, 2].min())
  source_origin_y = floor_z + source_floor_z * scale
  center_source_y = 0.5 * (float(projected_y.min()) + float(projected_y.max()))
  points = [
    (center_x + (y_value - center_source_y) * scale, source_origin_y - xyz[2] * scale)
    for y_value, xyz in zip(projected_y, relative)
  ]
  for index, parent in enumerate(parents):
    if parent < 0:
      continue
    name = names[index]
    color = (235, 168, 82) if any(part in name for part in ("Arm", "Hand", "Shoulder")) else (125, 200, 225)
    draw.line((points[parent], points[index]), fill=color, width=5)
  for x, y in points:
    draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=(242, 242, 232))
  draw.rectangle((0, 0, width, 54), fill=(0, 0, 0))
  draw.text(
    (12, 6),
    f"SOURCE (+X FRONT)  view_yaw={view_yaw_deg:+.1f}deg  yaw={heading_yaw_deg:+.2f}deg  frame={frame}  time={frame / fps:.2f}s  fps={fps:.3f}",
    fill=(255, 242, 80),
  )
  if contact_text:
    draw.text((12, 30), contact_text, fill=(180, 235, 180))
  draw.line((20, floor_z, width - 20, floor_z), fill=(95, 110, 125), width=1)
  return image


def main() -> int:
  parser = argparse.ArgumentParser(description="Record synchronized raw BVH and RoboRigo motion views.")
  parser.add_argument("--source", type=Path, required=True)
  parser.add_argument("--motion", type=Path, required=True)
  parser.add_argument("--output", type=Path, required=True)
  parser.add_argument("--report", type=Path, default=None, help="重定向 report.json；读取源动作航向校准角")
  parser.add_argument("--source-unit", choices=("auto", "m", "cm", "mm"), default="auto")
  parser.add_argument("--start", type=int, default=0)
  parser.add_argument("--end", type=int, default=None, help="结束帧，不包含该帧")
  parser.add_argument("--stride", type=int, default=1)
  parser.add_argument("--width", type=int, default=1280)
  parser.add_argument("--height", type=int, default=720)
  parser.add_argument("--camera-azimuth", type=float, default=180.0, help="正面视角的相机方位角（度）")
  parser.add_argument("--camera-distance", type=float, default=1.8)
  parser.add_argument("--camera-lookat-z", type=float, default=0.8, help="相机注视点高度（米）；RoboRigo 身高约 0.6 米，需相应调低")
  parser.add_argument("--camera-elevation", type=float, default=-8.0, help="相机俯仰角（度）")
  parser.add_argument("--source-view", choices=("front", "three-quarter"), default="front", help="源骨架投影视角")
  parser.add_argument("--source-view-yaw", type=float, default=None, help="源骨架投影的额外偏航（度）；默认 front=0、three-quarter=30")
  parser.add_argument("--fps", type=float, default=None)
  args = parser.parse_args()

  source_names, source_positions, parents, source_fps = load_source_motion(args.source, args.source_unit)
  robot_motion = load_robot_motion(args.motion)
  if len(robot_motion) != len(source_positions):
    raise ValueError(f"源动作帧数 {len(source_positions)} 与目标动作帧数 {len(robot_motion)} 不一致")
  fps = float(args.fps or source_fps)
  view_yaw = args.source_view_yaw if args.source_view_yaw is not None else (30.0 if args.source_view == "three-quarter" else 0.0)
  contact_names: list[str] = []
  contact_states = None
  heading_yaw_deg = infer_source_heading_yaw(source_names, source_positions)
  if args.report is not None:
    task_report = json.loads(args.report.read_text(encoding="utf-8"))
    keypoints_path = task_report.get("keypoints")
    if keypoints_path and Path(keypoints_path).is_file():
      with Path(keypoints_path).open("rb") as keypoint_file:
        keypoint_payload = pickle.load(keypoint_file)
      contact_names = [str(name) for name in keypoint_payload.get("contact_names", [])]
      contact_states = keypoint_payload.get("contact_states")
    heading_alignment = task_report.get("heading_alignment")
    if not isinstance(heading_alignment, dict) or "yaw_alignment_deg" not in heading_alignment:
      raise ValueError(f"重定向报告缺少 heading_alignment.yaw_alignment_deg：{args.report}")
    heading_yaw_deg = float(heading_alignment["yaw_alignment_deg"])
    angle = np.radians(heading_yaw_deg)
    rotation = np.array([
      [np.cos(angle), -np.sin(angle), 0.0],
      [np.sin(angle), np.cos(angle), 0.0],
      [0.0, 0.0, 1.0],
    ])
    source_positions = source_positions @ rotation.T
  end = min(len(source_positions), args.end if args.end is not None else len(source_positions))
  frames = list(range(max(0, args.start), end, max(1, args.stride)))
  if not frames:
    raise ValueError("录制帧范围为空")

  robot_xml = ROOT / "asset/robot/roborigo/mjcf/roborigo.xml"
  model = mujoco.MjModel.from_xml_path(str(robot_xml))
  model.vis.global_.offwidth = args.width // 2
  model.vis.global_.offheight = args.height
  data = mujoco.MjData(model)
  model.vis.headlight.ambient[:] = [0.45, 0.45, 0.45]
  model.vis.headlight.diffuse[:] = [0.65, 0.65, 0.65]
  renderer = mujoco.Renderer(model, height=args.height, width=args.width // 2)
  camera = mujoco.MjvCamera()
  camera.type = mujoco.mjtCamera.mjCAMERA_FREE
  camera.distance = args.camera_distance
  camera.azimuth = args.camera_azimuth
  camera.elevation = args.camera_elevation
  camera.lookat[:] = [0.0, 0.0, args.camera_lookat_z]
  scene_option = mujoco.MjvOption()
  scene_option.geomgroup[3] = 0
  panel_width = args.width // 2
  args.output.parent.mkdir(parents=True, exist_ok=True)

  writer = imageio.get_writer(str(args.output), fps=fps / max(1, args.stride), macro_block_size=2, quality=8)
  try:
    for done, frame in enumerate(frames):
      row = robot_motion[frame]
      data.qpos[:3] = row[:3]
      data.qpos[3:7] = row[[6, 3, 4, 5]]
      data.qpos[7:] = row[7:]
      mujoco.mj_forward(model, data)
      camera.lookat[:] = [float(row[0]), float(row[1]), args.camera_lookat_z]
      renderer.update_scene(data, camera=camera, scene_option=scene_option)
      robot_image = Image.fromarray(renderer.render().copy())
      contact_text = ""
      if contact_states is not None and contact_names:
        states = contact_states[frame]
        contact_text = "contact " + "  ".join(
          f"{name}:{'1' if bool(states[index]) else '0'}"
          for index, name in enumerate(contact_names)
          if "hand" not in name
        )
      source_image = make_source_panel(
        source_positions,
        parents,
        source_names,
        frame,
        panel_width,
        args.height,
        source_fps,
        heading_yaw_deg,
        view_yaw_deg=view_yaw,
        contact_text=contact_text,
      )
      draw = ImageDraw.Draw(robot_image)
      draw.rectangle((0, 0, panel_width, 34), fill=(0, 0, 0))
      draw.text((12, 10), f"ROBORIGO (+X FRONT)  frame={frame}  time={frame / fps:.2f}s  fps={fps:.3f}", fill=(255, 242, 80))
      canvas = Image.new("RGB", (panel_width * 2, args.height))
      canvas.paste(source_image, (0, 0))
      canvas.paste(robot_image, (panel_width, 0))
      writer.append_data(np.asarray(canvas))
      if done % 300 == 0:
        print(f"Recorded {done}/{len(frames)} frames.", flush=True)
  finally:
    writer.close()
    renderer.close()
  print(f"Video: {args.output} ({len(frames)} frames at {fps / max(1, args.stride):.6g} FPS)")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
